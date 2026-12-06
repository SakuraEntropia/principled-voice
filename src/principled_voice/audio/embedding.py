"""Learned timbre embeddings (Wav2Vec2) + MFCC fallback, for the studio.

Two backends behind one interface:

* ``learned``  - torchaudio WAV2VEC2_BASE layer-6 features, time-mean (768-d, L2 norm).
                 These are self-supervised speech representations: a genuinely learned
                 timbre/speaker descriptor, downloadable once (~360 MB, cached in
                 ``models/torchaudio``).
* ``mfcc``     - classic handcrafted fallback (librosa MFCC + delta) (local librosa MFCC/delta mean).

``frame_features`` exposes the same Wav2Vec2 features per frame; the voice-conversion
module reuses them for kNN frame matching.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

_TORCH_MODEL = None
_FEATURE_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}
_EMBEDDING_CACHE: dict[tuple[str, str], np.ndarray] = {}


def torch_home() -> Path:
    import os

    root = Path(os.environ.get("TORCH_HOME",
                               Path(__file__).resolve().parents[3] / "models" / "torchaudio"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def _wav2vec_model():
    global _TORCH_MODEL
    if _TORCH_MODEL is None:
        import os

        os.environ.setdefault("TORCH_HOME", str(torch_home()))
        from torchaudio.pipelines import WAV2VEC2_BASE

        model = WAV2VEC2_BASE.get_model()
        model.eval()
        _TORCH_MODEL = model
    return _TORCH_MODEL


def _load_mono_16k(path: str | Path) -> np.ndarray:
    import librosa
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        data = librosa.resample(data, orig_sr=sr, target_sr=16000)
    return np.ascontiguousarray(data.astype(np.float32))


def backend_available(backend: str) -> bool:
    if backend in ("mfcc", "auto"):
        return True
    if backend != "learned":
        return False
    try:
        _wav2vec_model()
        return True
    except Exception:  # noqa: BLE001 - no weights/network
        return False


def frame_features(path: str | Path, *, layer: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame Wav2Vec2 features (T x 768) and frame times (~20 ms hop)."""
    import torch

    key = str(Path(path).resolve())
    cached = _FEATURE_CACHE.get(key)
    if cached is not None:
        return cached
    model = _wav2vec_model()
    wave = _load_mono_16k(path)
    with torch.no_grad():
        tensor = torch.from_numpy(wave).unsqueeze(0)
        features, _lengths = model.extract_features(tensor, num_layers=layer + 1)
        hidden = features[layer][0].transpose(0, 1).cpu().numpy()
    times = np.arange(hidden.shape[0]) * 0.02
    _FEATURE_CACHE[key] = (hidden, times)
    if len(_FEATURE_CACHE) > 16:
        _FEATURE_CACHE.pop(next(iter(_FEATURE_CACHE)))
    return hidden, times


def _mfcc_frames(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    import librosa

    wave = _load_mono_16k(path)
    mfcc = librosa.feature.mfcc(y=wave, sr=16000, n_mfcc=20, hop_length=160)
    delta = librosa.feature.delta(mfcc)
    features = np.concatenate([mfcc, delta], axis=0).T
    times = np.arange(features.shape[0]) * 0.01
    return features, times


def extract(path: str | Path, backend: str = "auto") -> dict:
    """Return {"vector": list[float], "dim": int, "backend": str}."""
    chosen = backend
    if backend == "auto":
        chosen = "learned" if backend_available("learned") else "mfcc"
    key = (str(Path(path).resolve()), chosen)
    cached = _EMBEDDING_CACHE.get(key)
    if cached is None:
        if chosen == "learned":
            hidden, _times = frame_features(path)
            vector = np.mean(hidden, axis=0).astype(np.float64)
        else:
            features, _times = _mfcc_frames(path)
            vector = np.mean(features, axis=0).astype(np.float64)

            vector = np.asarray(timbre.extract(path), dtype=np.float64)
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector = vector / norm
        cached = vector.astype(np.float32)
        _EMBEDDING_CACHE[key] = cached
        if len(_EMBEDDING_CACHE) > 64:
            _EMBEDDING_CACHE.pop(next(iter(_EMBEDDING_CACHE)))
    return {"vector": [round(float(value), 6) for value in cached],
            "dim": int(cached.size), "backend": chosen}


def cosine_distance(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0:
        return 1.0
    return float(1.0 - float(np.dot(a, b)) / denominator)


def nearest(query, library: list[dict], top_k: int = 5) -> list[dict]:
    query = np.asarray(query, dtype=np.float64).reshape(-1)
    scored = []
    for item in library:
        vector = np.asarray(item["embedding"], dtype=np.float64).reshape(-1)
        if vector.size != query.size:
            continue
        scored.append({**{key: value for key, value in item.items()
                           if key != "embedding"},
                       "distance": round(cosine_distance(query, vector), 4)})
    scored.sort(key=lambda item: item["distance"])
    return scored[: max(1, int(top_k))]


def average(vectors: list) -> list[float]:
    if not vectors:
        raise ValueError("no embeddings to average")
    matrix = np.stack([np.asarray(item, dtype=np.float64).reshape(-1) for item in vectors])
    mean = matrix.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm > 0:
        mean = mean / norm
    return [round(float(value), 6) for value in mean]


def save(path: str | Path, vector, meta: dict | None = None) -> None:
    payload = {"embedding": list(map(float, np.asarray(vector).reshape(-1))),
               "meta": meta or {}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")


def load(path: str | Path) -> tuple[list[float], dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(payload["embedding"]), payload.get("meta", {})
