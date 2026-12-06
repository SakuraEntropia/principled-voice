"""Tests for the audio-side Principled Voice package (inverse, curves, tokens, render)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

pytest.importorskip("pyworld")
pytest.importorskip("librosa")

SR = 44100


def _wav(path: Path, *, f0: float = 220.0, amplitude: float = 0.2,
         seconds: float = 1.6, vibrato: float = 0.0, glide: float = 0.0) -> Path:
    import soundfile as sf

    time = np.arange(int(seconds * SR)) / SR
    frequency = f0 * (1.0 + glide * time / max(seconds, 1e-3))
    phase = 2 * np.pi * np.cumsum(frequency) / SR
    if vibrato:
        phase = phase + vibrato * np.sin(2 * np.pi * 5.0 * time)
    wave = amplitude * np.sin(phase)
    envelope = np.minimum(1.0, np.minimum(time * 25, (seconds - time) * 25))
    sf.write(str(path), (wave * envelope).astype(np.float32), SR)
    return path


def test_inverse_inference_fields() -> None:
    from principled_voice.audio import principled

    wav = _wav(Path(pytest.importorskip("tempfile").mkdtemp()) / "a.wav")
    voice, diagnostics = principled.infer_from_audio(str(wav))
    payload = voice.to_dict()
    assert -24.0 <= payload["pitch_shift_st"] <= 24.0
    assert 0.0 <= payload["pitch_range"] <= 2.5
    assert 0.0 <= payload["breathiness"] <= 1.0
    assert "f0_median_hz" in diagnostics
    assert "spectral_centroid_hz" in diagnostics
    assert "embedding_dim" in diagnostics


def test_automation_summarize_from_file(tmp_path: Path) -> None:
    from principled_voice.audio import automation

    wav = _wav(tmp_path / "v.wav", f0=200.0, glide=0.3, vibrato=0.4)
    summary = automation.summarize_from_file(str(wav))
    assert summary["frames"] > 10
    assert summary["contour"] in ("flat", "rise", "fall", "arch")
    assert summary["pitch_range_st"] >= 0
    for lane in ("pitch", "dyn", "bre", "vib"):
        assert summary["curves"][lane]
    assert set(summary["tokens"]) == {"pct", "pcr", "dyn", "bre", "vbc", "avb"}


def test_control_tokens_embedding_roundtrip() -> None:
    from principled_voice.audio import control_tokens

    tokens = control_tokens.ControlTokens("angry", "strong", 1.10, 0.30, 3.0)
    tokens = tokens.with_principled({"pitch_shift_st": -2.2, "pitch_range": 1.18,
                                     "vibrato_depth_st": 0.65, "vibrato_rate_hz": 6.1,
                                     "brightness_db": 1.7, "formant_shift_st": -1.2,
                                     "breathiness": 0.33, "dynamic_range": 1.1})
    tokens = tokens.with_automation({"contour": "arch", "pitch_range_st": 5.2,
                                     "dyn_std_db": 3.1, "breathiness_mean": 0.42,
                                     "vibrato_mean_st": 0.31, "vibrato_coverage": 0.55})
    tokens = tokens.with_timing(180.0, 0.10)
    phrase = tokens.phrase()
    assert "mrd=180" in phrase and "pct=arch" in phrase and "pch=-1.5" in phrase
    parsed, rest = control_tokens.parse_tokens(phrase + " こんにちは")
    assert parsed == tokens
    assert rest == "こんにちは"


def test_timing_plan_is_strict() -> None:
    from principled_voice.audio import timing

    plan = timing.TimingPlan.for_text("あいうえお", mora_ms=180, jitter=0.10, seed=3)
    assert timing.count_moras("あいうえお") == 5
    assert plan.total_seconds() == pytest.approx(5 * 0.180, abs=1e-6)
    assert all(0.16 < duration < 0.20 for duration in plan.durations)


def test_render_applies_pitch_shift(tmp_path: Path) -> None:
    from principled_voice.audio import principled, render

    source = _wav(tmp_path / "src.wav", f0=200.0)
    out = tmp_path / "out.wav"
    voice = principled.PrincipledVoice(pitch_shift_st=4.0, breathiness=0.2)
    report = render.render_file(str(source), str(out), voice)
    assert out.is_file()
    assert report["duration_sec"] > 1.0
    import librosa

    wave, sr = librosa.load(str(out), sr=None)
    f0, _voiced, _ = librosa.pyin(wave, fmin=80, fmax=800, sr=sr)
    median = float(np.nanmedian(f0))
    assert median > 220.0  # 200 Hz shifted +4 semitones ~ 252 Hz


def test_characters_library(tmp_path: Path) -> None:
    from principled_voice.audio import characters

    library = characters.CharacterLibrary(tmp_path / "characters")
    wav = _wav(tmp_path / "voice.wav")
    character = library.add_from_audio("Test", str(wav), reference_text="テスト")
    assert character.embedding_dim > 0
    assert len(library.list()) == 1
    results = library.search(character.embedding, top_k=1)
    assert results and results[0][0].id == character.id
    applied = characters.apply_character_to_track
    class Track:
        principled = {}
        vc_reference = ""
        character_id = ""
    track = Track()
    applied(character, track)
    assert track.character_id == character.id


def test_cli_inspect_json(tmp_path: Path, capsys) -> None:
    from principled_voice.audio import cli

    wav = _wav(tmp_path / "cli.wav")
    code = cli.main(["inspect", str(wav), "--text", "あいうえお"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["principle"]["pitch_shift_st"] is not None
    assert payload["automation"]["tokens"]["pct"] in ("flat", "rise", "fall", "arch")
    assert payload["timing"]["mora_count"] == 5
