"""Inverse-bake the studio automation curves from audio and summarize them as tokens.

The studio's automation lanes are Pitch (semitone offset curve), DYN (frame loudness dB),
BRE (breathiness 0..1 from WORLD aperiodicity) and VIB (vibrato depth envelope). For L2
fine-tuning we cannot feed full per-frame curves as prompt tokens, so this module:

1. **inverse-bakes the curves from the audio** (WORLD analysis + the same estimators the
   studio/renderer use) and returns decimated editable curves (for traceability);
2. **summarizes the curves into quantized control axes** that are appended to the acting
   token phrase, so the model is conditioned on the *actual* automation of the clip:

       pct  pitch contour shape : flat rise fall arch
       pcr  pitch curve range st: 0 2 4 6 9
       dyn  DYN volatility dB   : 1 2 4 6
       bre  BRE mean level      : 0.00 0.15 0.30 0.50 0.70
       vbc  VIB coverage        : 0.10 0.30 0.50 0.70
       avb  VIB mean depth st   : 0.00 0.20 0.40 0.70
"""
from __future__ import annotations

import numpy as np

FRAME_RATE = 200.0
_DECIMATE = 4


def _curve_points(times: np.ndarray, values: np.ndarray, *, decimate: int = _DECIMATE,
                  clamp: tuple[float, float] | None = None) -> list[list[float]]:
    values = np.asarray(values, dtype=np.float64)
    if clamp is not None:
        values = np.clip(values, clamp[0], clamp[1])
    step = max(1, int(decimate))
    indexes = list(range(0, values.size, step))
    if indexes and indexes[-1] != values.size - 1:
        indexes.append(values.size - 1)
    return [[round(float(times[i]), 4), round(float(values[i]), 4)] for i in indexes]


def automation_curves(analysis) -> dict[str, np.ndarray]:
    """Pitch / DYN / BRE / VIB curves in the renderer's units, per WORLD frame."""
    
    f0 = np.asarray(analysis.f0, dtype=np.float64)
    voiced = f0 > 0
    pitch = np.zeros(f0.size, dtype=np.float64)
    if voiced.any():
        median = float(np.median(f0[voiced]))
        if median > 0:
            pitch[voiced] = 12.0 * np.log2(f0[voiced] / median)
            pitch[~voiced] = pitch[voiced][0] if voiced.any() else 0.0
    dyn = np.asarray(analysis.frame_gain_db, dtype=np.float64)
    if dyn.size:
        dyn = dyn - float(np.median(dyn))
    bre = breathiness_curve(analysis.ap, analysis.f0)
    vib = vibrato_curve(analysis.f0)
    return {"pitch": pitch, "dyn": dyn, "bre": bre, "vib": vib}


def curve_points(curves: dict[str, np.ndarray]) -> dict[str, list[list[float]]]:
    """Decimate the curves into editable breakpoints for storage."""
    length = max((len(values) for values in curves.values()), default=0)
    times = np.arange(length) / FRAME_RATE
    return {
        "pitch": _curve_points(times[:len(curves["pitch"])], curves["pitch"],
                               clamp=(-12.0, 12.0)),
        "dyn": _curve_points(times[:len(curves["dyn"])], curves["dyn"],
                             clamp=(-24.0, 24.0)),
        "bre": _curve_points(times[:len(curves["bre"])], curves["bre"], clamp=(0.0, 1.0)),
        "vib": _curve_points(times[:len(curves["vib"])], curves["vib"], clamp=(0.0, 2.0)),
    }


def _contour(analysis, pitch: np.ndarray) -> str:
    f0 = np.asarray(analysis.f0, dtype=np.float64)
    voiced = f0 > 0
    if voiced.sum() < 6:
        return "flat"
    values = pitch[voiced]
    third = max(2, values.size // 3)
    start = float(np.median(values[:third]))
    middle = float(np.median(values[third:2 * third]))
    end = float(np.median(values[2 * third:]))
    if abs(end - start) < 0.8 and abs(middle - (start + end) / 2) < 0.8:
        return "flat"
    if end - start > 1.0:
        return "rise"
    if end - start < -1.0:
        return "fall"
    return "arch"


def summarize(analysis) -> dict:
    """Raw automation statistics + quantized buckets for the token phrase."""
    from . import control_tokens

    curves = automation_curves(analysis)
    f0 = np.asarray(analysis.f0, dtype=np.float64)
    voiced = f0 > 0
    pitch = curves["pitch"]
    dyn = curves["dyn"]
    bre = curves["bre"]
    vib = curves["vib"]
    pitch_range = 0.0
    if voiced.sum() >= 3:
        pitch_range = float(np.percentile(pitch[voiced], 90)
                            - np.percentile(pitch[voiced], 10))
    dyn_std = float(np.std(dyn)) if dyn.size else 0.0
    bre_mean = float(np.mean(bre[voiced])) if voiced.any() else 0.0
    vib_mean = float(np.mean(vib[voiced])) if voiced.any() else 0.0
    coverage = float(np.mean(vib[voiced] > 0.1)) if voiced.any() else 0.0
    contour = _contour(analysis, pitch)
    summary = {
        "contour": contour,
        "pitch_range_st": round(pitch_range, 3),
        "dyn_std_db": round(dyn_std, 3),
        "breathiness_mean": round(bre_mean, 4),
        "vibrato_mean_st": round(vib_mean, 4),
        "vibrato_coverage": round(coverage, 4),
        "frames": int(f0.size),
        "voiced_fraction": round(float(voiced.mean()) if f0.size else 0.0, 4),
        "tokens": {
            "pct": contour,
            "pcr": control_tokens.quantize_pitch_curve_range(pitch_range),
            "dyn": control_tokens.quantize_dyn_volatility(dyn_std),
            "bre": control_tokens.quantize_breathiness_mean(bre_mean),
            "vbc": control_tokens.quantize_vibrato_coverage(coverage),
            "avb": control_tokens.quantize_vibrato_mean(vib_mean),
        },
        "curves": curve_points(curves),
    }
    return summary


# ---------------------------------------------------------------------------
# Curve estimators inlined from the studio engine (WORLD aperiodicity + local F0
# modulation) so this module has no dependency on the dubbing training package.
FRAME_RATE_DEFAULT = 200.0


def breathiness_curve(ap, f0, *, smooth: int = 21):
    """Per-frame breathiness 0..1 from WORLD aperiodicity on voiced frames."""
    import numpy as np

    ap = np.asarray(ap, dtype=np.float64)
    f0 = np.asarray(f0, dtype=np.float64)
    curve = np.zeros(ap.shape[0], dtype=np.float64)
    voiced = f0 > 0
    if ap.size == 0 or voiced.sum() < 3:
        return curve
    raw = np.mean(ap, axis=1)
    curve[voiced] = np.clip(raw[voiced], 0.0, 1.0)
    if smooth > 1 and curve.size > smooth:
        pad = np.pad(curve, (smooth // 2, smooth // 2), mode="edge")
        curve = np.convolve(pad, np.ones(smooth) / smooth, mode="valid")[: curve.size]
    return curve


def vibrato_curve(f0, *, frame_rate: float = FRAME_RATE_DEFAULT,
                  window_seconds: float = 0.25):
    """Per-frame local vibrato depth (semitones) from F0 modulation strength."""
    import numpy as np

    f0 = np.asarray(f0, dtype=np.float64)
    curve = np.zeros(f0.size, dtype=np.float64)
    voiced = f0 > 0
    if voiced.sum() < 8:
        return curve
    semis = np.zeros(f0.size)
    semis[voiced] = 12.0 * np.log2(f0[voiced])
    kernel = max(5, int(0.12 * frame_rate))
    padded = np.pad(semis, (kernel // 2, kernel // 2), mode="edge")
    trend = np.convolve(padded, np.ones(kernel) / kernel, mode="valid")[: semis.size]
    residual = np.where(voiced, semis - trend, 0.0)
    window = max(3, int(window_seconds * frame_rate))
    half = window // 2
    for index in range(semis.size):
        if not voiced[index]:
            continue
        lo, hi = max(0, index - half), min(semis.size, index + half + 1)
        local = residual[lo:hi][voiced[lo:hi]]
        if local.size >= 3:
            curve[index] = float(np.std(local)) * np.sqrt(2.0)
    return np.clip(curve, 0.0, 2.0)


def _analysis_from_file(path):
    """Analyse a wav into the minimal object ``summarize`` needs (WORLD + RMS)."""
    from types import SimpleNamespace

    import librosa
    import numpy as np

    from . import prosody

    wave, sr = prosody.read_audio(path)
    f0, _sp, ap = prosody.world_analyze(wave, sr)
    hop = max(1, int(round(sr / FRAME_RATE_DEFAULT)))
    rms = librosa.feature.rms(y=np.asarray(wave, dtype=np.float32),
                              frame_length=4 * hop, hop_length=hop)[0]
    frame_gain_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    count = min(f0.size, frame_gain_db.size)
    voiced = f0[:count] > 0
    return SimpleNamespace(
        f0=f0[:count],
        ap=ap[:count],
        frame_gain_db=frame_gain_db[:count],
        duration=wave.size / float(sr),
        frames=count,
        f0_median_hz=float(np.median(f0[:count][voiced])) if voiced.any() else 0.0,
    )


def summarize_from_file(path):
    """Inverse-bake the automation curves from a wav and return their quantized summary."""
    return summarize(_analysis_from_file(path))
