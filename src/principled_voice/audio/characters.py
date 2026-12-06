"""Character (role) models + persistent timbre-embedding storage.

A *character* is a reusable voice/role profile: its learned timbre embedding, the
reference performance it was extracted from, its Principled Voice parameters and its
default acting-control tokens. Characters live in a small on-disk library::

    characters/
        <id>.json            # one character profile (metadata + embedding vector + params)
        embeddings.npz       # embedding matrix index: ids / backends / L2-normalised vecs

The library supports cosine similarity search over the stored embedding vectors, so the
studio can answer "which character does this take sound like?" and the local TTS server
can condition Drama 3 generation on a stored character's reference performance.

Everything here is CPU-only (Wav2Vec2/mfcc embedding extraction) so it is safe to use
while the 35B fine-tune owns the GPU.
"""
from __future__ import annotations

import dataclasses
import json
import re
import time
import uuid
from pathlib import Path

import numpy as np

import os

CHARACTERS_ENV = "PRINCIPLED_VOICE_CHARACTERS"
DEFAULT_LIBRARY = Path(os.environ.get(CHARACTERS_ENV) or
                       Path.home() / ".principled_voice" / "characters")
CHARACTER_VERSION = 1


def slugify(text: str) -> str:
    slug = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", text.strip()).strip("_")
    return slug[:48] or "character"


# --------------------------------------------------------------------- character
@dataclasses.dataclass
class Character:
    """A reusable voice/role profile."""

    name: str
    id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex[:10])
    description: str = ""
    tags: list[str] = dataclasses.field(default_factory=list)
    embedding: list[float] = dataclasses.field(default_factory=list)
    embedding_backend: str = ""
    embedding_dim: int = 0
    reference_audio: str = ""
    reference_text: str = ""
    principled: dict = dataclasses.field(default_factory=dict)
    control: dict = dataclasses.field(default_factory=dict)
    notes: str = ""
    created: str = dataclasses.field(
        default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))
    updated: str = dataclasses.field(
        default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))
    version: int = CHARACTER_VERSION

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "tags": list(self.tags),
            "embedding": [round(float(value), 6) for value in self.embedding],
            "embedding_backend": self.embedding_backend,
            "embedding_dim": int(self.embedding_dim or len(self.embedding)),
            "reference_audio": self.reference_audio,
            "reference_text": self.reference_text,
            "principled": self.principled,
            "control": self.control,
            "notes": self.notes,
            "created": self.created,
            "updated": self.updated,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Character":
        return cls(
            name=str(data.get("name") or "character"),
            id=str(data.get("id") or uuid.uuid4().hex[:10]),
            description=str(data.get("description") or ""),
            tags=[str(tag) for tag in data.get("tags") or []],
            embedding=[float(value) for value in data.get("embedding") or []],
            embedding_backend=str(data.get("embedding_backend") or ""),
            embedding_dim=int(data.get("embedding_dim") or len(data.get("embedding") or [])),
            reference_audio=str(data.get("reference_audio") or ""),
            reference_text=str(data.get("reference_text") or ""),
            principled=dict(data.get("principled") or {}),
            control=dict(data.get("control") or {}),
            notes=str(data.get("notes") or ""),
            created=str(data.get("created") or time.strftime("%Y-%m-%dT%H:%M:%S")),
            updated=str(data.get("updated") or time.strftime("%Y-%m-%dT%H:%M:%S")),
            version=int(data.get("version") or CHARACTER_VERSION),
        )

    def touch(self) -> None:
        self.updated = time.strftime("%Y-%m-%dT%H:%M:%S")

    def has_embedding(self) -> bool:
        return bool(self.embedding)


def apply_character_to_track(character: Character, track) -> None:
    """Apply a character profile to a studio Track (mutates the track)."""
    principled = dict(track.principled or {})
    for key, value in (character.principled or {}).items():
        if key in principled or key in ("timbre_embedding", "timbre_reference"):
            principled[key] = value
    if character.embedding:
        principled["timbre_embedding"] = list(character.embedding)
        principled["timbre_reference"] = character.reference_audio or \
            principled.get("timbre_reference")
    track.principled = principled
    if character.reference_audio:
        track.vc_reference = character.reference_audio
    track.character_id = character.id
    if hasattr(track, "character_name"):
        track.character_name = character.name


# ----------------------------------------------------------------- with audio
def character_from_audio(name: str, audio_path: str | Path, *, description: str = "",
                         reference_text: str = "", tags: list[str] | None = None,
                         backend: str = "auto") -> Character:
    """Extract a character profile (embedding + Principled Voice + control defaults)."""
    from . import embedding as embedding_mod
    from . import principled
    from . import control_tokens, prosody

    audio_path = str(Path(audio_path))
    emb = embedding_mod.extract(audio_path, backend=backend)
    voice, diagnostics = principled.infer_from_audio(audio_path)
    principled_dict = voice.to_dict()
    principled_dict["timbre_embedding"] = emb["vector"]
    principled_dict["timbre_reference"] = audio_path
    default_control = {}
    try:
        wave, sr = prosody.read_audio(audio_path)
        stats = prosody.frame_stats(wave, sr)
        stats.setdefault("duration_sec", len(wave) / sr)
        default_control = control_tokens.heuristic_control_from_stats(
            stats, reference_text or "　").to_dict()
    except Exception as error:  # noqa: BLE001 - control defaults are best effort
        diagnostics["control_error"] = str(error)
    return Character(
        name=name,
        description=description,
        tags=list(tags or []),
        embedding=[float(value) for value in emb["vector"]],
        embedding_backend=str(emb["backend"]),
        embedding_dim=int(emb["dim"]),
        reference_audio=audio_path,
        reference_text=reference_text,
        principled=principled_dict,
        control=default_control,
        notes=json.dumps({key: diagnostics.get(key) for key in
                          ("f0_median_hz", "f0_spread_st", "vibrato_depth_st_raw",
                           "spectral_centroid_hz", "aperiodicity")},
                         ensure_ascii=False),
    )


# ---------------------------------------------------------------- embedding index
def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


@dataclasses.dataclass
class EmbeddingIndex:
    """ids / backends / L2-normalised vectors for fast cosine search."""

    ids: list[str] = dataclasses.field(default_factory=list)
    backends: list[str] = dataclasses.field(default_factory=list)
    vectors: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros((0, 0), dtype=np.float32))

    def __len__(self) -> int:
        return len(self.ids)

    @classmethod
    def build(cls, characters: list[Character]) -> "EmbeddingIndex":
        usable = [character for character in characters if character.embedding]
        index = cls(ids=[character.id for character in usable],
                    backends=[character.embedding_backend for character in usable])
        if usable:
            dim = max(len(character.embedding) for character in usable)
            matrix = np.zeros((len(usable), dim), dtype=np.float32)
            for row, character in enumerate(usable):
                values = np.asarray(character.embedding, dtype=np.float32)
                matrix[row, : values.size] = values
            index.vectors = _normalise(matrix)
        return index

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ids=np.asarray(self.ids, dtype=object),
                 backends=np.asarray(self.backends, dtype=object),
                 vectors=self.vectors.astype(np.float32))

    @classmethod
    def load(cls, path: str | Path) -> "EmbeddingIndex":
        with np.load(Path(path), allow_pickle=True) as data:
            return cls(ids=[str(item) for item in data["ids"]],
                       backends=[str(item) for item in data["backends"]],
                       vectors=np.asarray(data["vectors"], dtype=np.float32))

    def search(self, vector: list[float] | np.ndarray, *, top_k: int = 5,
               backend: str | None = None) -> list[tuple[str, float]]:
        if not self.ids or self.vectors.size == 0:
            return []
        query = np.asarray(vector, dtype=np.float32)
        dim = self.vectors.shape[1]
        if query.size < dim:
            query = np.pad(query, (0, dim - query.size))
        elif query.size > dim:
            query = query[:dim]
        norm = float(np.linalg.norm(query))
        if norm == 0:
            return []
        scores = self.vectors @ (query / norm)
        order = np.argsort(-scores)
        results: list[tuple[str, float]] = []
        for row in order:
            if backend and self.backends[row] and self.backends[row] != backend:
                continue
            results.append((self.ids[row], round(float(scores[row]), 4)))
            if len(results) >= top_k:
                break
        return results


# ---------------------------------------------------------------------- library
class CharacterLibrary:
    """JSON-per-character library with a cosine embedding index."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root is not None else DEFAULT_LIBRARY
        self.index_path = self.root / "embeddings.npz"

    # -- io ------------------------------------------------------------------
    def list(self) -> list[Character]:
        if not self.root.is_dir():
            return []
        characters = []
        for path in sorted(self.root.glob("*.json")):
            try:
                characters.append(Character.from_dict(
                    json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, ValueError):
                continue
        return characters

    def load(self, identifier: str) -> Character:
        """Load by id or (case-insensitive) name."""
        direct = self.root / f"{identifier}.json"
        if direct.is_file():
            return Character.from_dict(json.loads(direct.read_text(encoding="utf-8")))
        wanted = identifier.strip().lower()
        for character in self.list():
            if character.name.strip().lower() == wanted:
                return character
        raise KeyError(f"character not found: {identifier}")

    def save(self, character: Character, *, rebuild_index: bool = True) -> Character:
        character.touch()
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{character.id}.json"
        path.write_text(json.dumps(character.to_dict(), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
        if rebuild_index:
            self.rebuild_index()
        return character

    def path_for(self, character: Character) -> Path:
        return self.root / f"{character.id}.json"

    def delete(self, identifier: str) -> bool:
        character = self.load(identifier)
        path = self.root / f"{character.id}.json"
        removed = False
        if path.is_file():
            path.unlink()
            removed = True
        if removed:
            self.rebuild_index()
        return removed

    def rebuild_index(self) -> EmbeddingIndex:
        index = EmbeddingIndex.build(self.list())
        if index.ids:
            index.save(self.index_path)
        elif self.index_path.is_file():
            self.index_path.unlink()
        return index

    def index(self, *, rebuild: bool = False) -> EmbeddingIndex:
        if rebuild or not self.index_path.is_file():
            return self.rebuild_index()
        try:
            return EmbeddingIndex.load(self.index_path)
        except (OSError, ValueError, KeyError):
            return self.rebuild_index()

    # -- search --------------------------------------------------------------
    def search(self, vector: list[float] | np.ndarray, *, top_k: int = 5,
               backend: str | None = None) -> list[tuple[Character, float]]:
        index = self.index()
        results = []
        for character_id, score in index.search(vector, top_k=top_k, backend=backend):
            try:
                results.append((self.load(character_id), score))
            except KeyError:
                continue
        return results

    def search_by_character(self, character_id: str, *, top_k: int = 5,
                            backend: str | None = None) -> list[tuple[Character, float]]:
        character = self.load(character_id)
        if not character.embedding:
            return []
        return self.search(character.embedding, top_k=top_k, backend=backend)

    # -- convenience ---------------------------------------------------------
    def add_from_audio(self, name: str, audio_path: str | Path, **kwargs) -> Character:
        character = character_from_audio(name, audio_path, **kwargs)
        if kwargs.get("description"):
            character.description = kwargs["description"]
        self.save(character)
        return character

    def add_from_track(self, name: str, track, *, description: str = "",
                       tags: list[str] | None = None) -> Character:
        """Save the current track's principled voice / timbre as a character."""
        principled = dict(track.principled or {})
        embedding = principled.get("timbre_embedding") or []
        reference = principled.get("timbre_reference") or getattr(track, "vc_reference", "")
        character = Character(
            name=name,
            description=description,
            tags=list(tags or []),
            embedding=[float(value) for value in embedding],
            embedding_backend="learned" if len(embedding) > 128 else
            ("mfcc" if embedding else ""),
            embedding_dim=len(embedding),
            reference_audio=str(reference or ""),
            reference_text="",
            principled=principled,
        )
        return self.save(character)

    def stats(self) -> dict:
        characters = self.list()
        index = self.index(rebuild=True)
        backends: dict[str, int] = {}
        for character in characters:
            if character.embedding_backend:
                backends[character.embedding_backend] = \
                    backends.get(character.embedding_backend, 0) + 1
        return {
            "root": str(self.root),
            "characters": len(characters),
            "embedded": len(index),
            "dimensions": {character.name: character.embedding_dim for character in characters},
            "backends": backends,
            "index": str(self.index_path),
        }
