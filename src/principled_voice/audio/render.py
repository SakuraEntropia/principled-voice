"""Apply the Principled Voice parameter object to a reference recording (WORLD render).

This is the audio-side counterpart of the parametric authoring graph: take an existing
take, inverse-infer or author Principled Voice parameters, and re-render the take with
pitch register/range/vibrato, spectral tilt/formants, breathiness and loudness/dynamics
changes. Pitch-preserving, deterministic, no neural model required (WORLD only).

    from principled_voice.audio import principled, render
    voice, diagnostics = principled.infer_from_audio("ref.wav")
    voice.pitch_shift_st += 2.0
    voice.breathiness = 0.4
    report = render.render_file("ref.wav", "out.wav", voice)
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import prosody
from .principled import PrincipledVoice

FRAME_RATE = 200.0


def _frame_rms_db(wave: np.ndarray, sr: int, frame_rate: float = FRAME_RATE) -> np.ndarray:
    import librosa

    hop = max(1, int(round(sr / frame_rate)))
    rms = librosa.feature.rms(y=np.asarray(wave, dtype=np.float32), frame_length=4 * hop,
                              hop_length=hop)[0]
    return 20.0 * np.log10(np.maximum(rms, 1e-8))


def _resample(values: np.ndarray, length: int) -> np.ndarray:
    if values.size == 0:
        return np.zeros(length)
    if values.size == length:
        return values
    grid = np.linspace(0.0, 1.0, values.size)
    target = np.linspace(0.0, 1.0, length)
    return np.interp(target, grid, values)


def render_wave(wave: np.ndarray, sr: int, voice: PrincipledVoice | None = None,
                *, timbre_reference: str | None = None) -> tuple[np.ndarray, dict]:
    """Return (rendered_wave, report) for a mono float waveform."""
    voice = voice or PrincipledVoice()
    if timbre_reference:
        voice.timbre_reference = timbre_reference
    f0, sp, ap = prosody.world_analyze(wave, sr)
    f0_out = voice.apply_f0(f0, FRAME_RATE)
    clip_median = float(np.median(f0[f0 > 0])) if (f0 > 0).any() else None
    sp_out = voice.apply_spectrum(sp, clip_median_hz=clip_median)
    ap_out = voice.apply_aperiodicity(ap, f0)
    rendered = prosody.world_synthesize(f0_out, sp_out, ap_out, sr)

    gain_db = _frame_rms_db(wave, sr)
    count = min(gain_db.size, f0.size)
    if count >= 4:
        gain = voice.apply_gain_curve(gain_db[:count], f0[:count])
        median = float(np.median(gain))
        linear = 10.0 ** ((gain - median) / 20.0)
        envelope = _resample(linear, rendered.size)
        rendered = rendered * envelope
    peak = float(np.max(np.abs(rendered))) if rendered.size else 0.0
    if peak > 0.999:
        rendered = rendered / peak * 0.999
    report = {
        "frames": int(f0.size),
        "duration_sec": round(rendered.size / float(sr), 3),
        "peak": round(peak, 4),
        "voice": voice.to_dict(),
    }
    return rendered, report


def render_file(input_path: str | Path, output_path: str | Path,
                voice: PrincipledVoice | dict | None = None,
                *, timbre_reference: str | None = None) -> dict:
    """Render ``input_path`` to ``output_path`` with the Principled Voice parameters."""
    import soundfile as sf

    if isinstance(voice, dict):
        voice = PrincipledVoice.from_dict(voice)
    wave, sr = prosody.read_audio(str(input_path))
    rendered, report = render_wave(wave, sr, voice, timbre_reference=timbre_reference)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), rendered.astype(np.float32), sr)
    report["path"] = str(output_path)
    report["sample_rate"] = sr
    return report


def energy_report(input_path: str | Path) -> dict:
    """Quick loudness/pitch summary used by the CLI's inspect command."""
    wave, sr = prosody.read_audio(str(input_path))
    stats = prosody.frame_stats(wave, sr)
    return {"sample_rate": sr, "duration_sec": round(wave.size / float(sr), 3),
            "rms_dbfs": stats.get("rms_dbfs"),
            "f0_median_hz": stats.get("f0_median_hz"),
            "dynamic_range_db": stats.get("dynamic_range_db")}
