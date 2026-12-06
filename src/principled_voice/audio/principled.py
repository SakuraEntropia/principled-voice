"""Principled Voice: one BSDF-style parameter object that drives the render.

Standalone audio implementation for the principled-voice repo: the Principled Voice
parameter model, its WORLD render operations, and heuristic inverse inference from a
reference recording (pitch register/range/vibrato, loudness/dynamics, spectral tilt,
formants, breathiness, learned timbre embedding).

Like Blender's Principled BSDF, a single panel of intuitive controls replaces a pile of
low-level knobs. Every field maps to an explicit operation on the WORLD parameters or
the output waveform, so the render is predictable and testable.

Fields (semantics):
    pitch_shift_st    global transpose
    pitch_range       scales the F0 movement around its median (>1 more expressive)
    vibrato_rate_hz   vibrato frequency
    vibrato_depth_st  vibrato depth (added on top of the clip VIB curve)
    energy_db         overall loudness gain
    dynamic_range     scales frame loudness deviations (compression/expansion)
    brightness_db     spectral tilt (+ brighter, - darker)
    formant_shift_st  frequency-axis warp of the spectral envelope (+ smaller tract)
    breathiness       0..1 aperiodicity/breath noise
    timbre_mix        0..1 global envelope move toward ``timbre_reference``
    timbre_embedding  learned timbre vector (informational / retrieval)
    timbre_reference  wav path used as the timbre target
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

PRINCIPLED_FIELDS = {
    "pitch_shift_st": (0.0, -24.0, 24.0, 0.1),
    "pitch_range": (1.0, 0.0, 2.5, 0.01),
    "vibrato_rate_hz": (5.5, 3.0, 9.0, 0.1),
    "vibrato_depth_st": (0.0, 0.0, 2.0, 0.01),
    "energy_db": (0.0, -24.0, 24.0, 0.5),
    "dynamic_range": (1.0, 0.0, 2.0, 0.01),
    "brightness_db": (0.0, -12.0, 12.0, 0.1),
    "formant_shift_st": (0.0, -6.0, 6.0, 0.05),
    "breathiness": (0.0, 0.0, 1.0, 0.01),
    "timbre_mix": (0.0, 0.0, 1.0, 0.01),
}


@dataclasses.dataclass
class PrincipledVoice:
    pitch_shift_st: float = 0.0
    pitch_range: float = 1.0
    vibrato_rate_hz: float = 5.5
    vibrato_depth_st: float = 0.0
    energy_db: float = 0.0
    dynamic_range: float = 1.0
    brightness_db: float = 0.0
    formant_shift_st: float = 0.0
    breathiness: float = 0.0
    timbre_mix: float = 0.0
    timbre_embedding: list | None = None
    timbre_reference: str | None = None

    # -- io -----------------------------------------------------------------
    @classmethod
    def from_dict(cls, data: dict | None) -> "PrincipledVoice":
        data = data or {}
        kwargs = {}
        for name in ("pitch_shift_st", "pitch_range", "vibrato_rate_hz",
                     "vibrato_depth_st", "energy_db", "dynamic_range",
                     "brightness_db", "formant_shift_st", "breathiness",
                     "timbre_mix"):
            value = data.get(name)
            kwargs[name] = float(value) if value is not None else _default(name)
        kwargs["timbre_embedding"] = data.get("timbre_embedding")
        kwargs["timbre_reference"] = data.get("timbre_reference")
        return cls(**kwargs)

    def to_dict(self) -> dict:
        return {field: getattr(self, field) for field in
                (list(_defaults().keys()) + ["timbre_embedding", "timbre_reference"])}

    # -- rendering ----------------------------------------------------------
    def apply_f0(self, f0: np.ndarray, frame_rate: float) -> np.ndarray:
        """Pitch shift, range scaling and vibrato on a WORLD F0 track."""
        out = np.asarray(f0, dtype=np.float64).copy()
        voiced = out > 0
        if not voiced.any():
            return out
        log_f0 = np.full(out.shape, np.nan)
        log_f0[voiced] = 12.0 * np.log2(out[voiced])
        if self.pitch_range != 1.0:
            median = float(np.median(log_f0[voiced]))
            log_f0[voiced] = median + (log_f0[voiced] - median) * self.pitch_range
        if self.pitch_shift_st:
            log_f0[voiced] += self.pitch_shift_st
        if self.vibrato_depth_st > 0:
            times = np.arange(out.size) / frame_rate
            depth = self.vibrato_depth_st * np.sin(2 * np.pi * self.vibrato_rate_hz * times)
            log_f0[voiced] += depth[voiced]
        out[voiced] = 2.0 ** (log_f0[voiced] / 12.0)
        return out

    def apply_spectrum(self, sp: np.ndarray, *, clip_median_hz: float | None = None,
                       source_reference: str | None = None) -> np.ndarray:
        """Brightness tilt, formant warp and optional global timbre move."""
        out = np.asarray(sp, dtype=np.float64).copy()
        bins = out.shape[1]
        if self.brightness_db:
            tilt = np.linspace(-0.5, 0.5, bins) * self.brightness_db
            out = out + tilt[None, :]
        if self.formant_shift_st:
            ratio = 2.0 ** (self.formant_shift_st / 12.0)
            positions = np.arange(bins) / max(ratio, 1e-3)
            positions = np.clip(positions, 0, bins - 1)
            warped = np.empty_like(out)
            for frame in range(out.shape[0]):
                warped[frame] = np.interp(positions, np.arange(bins), out[frame])
            out = warped
        if self.timbre_mix > 0 and self.timbre_reference:
            try:
                from . import prosody

                target_wave, target_sr = prosody.read_audio(self.timbre_reference)
                _f0, target_sp, _ap = prosody.world_analyze(target_wave, target_sr)
                shift = np.mean(target_sp, axis=0) - np.mean(out, axis=0)
                shift = np.clip(shift * min(self.timbre_mix, 1.0), -12.0, 12.0)
                out = out + shift[None, :]
            except Exception:  # noqa: BLE001 - timbre target is best effort
                pass
        return out

    def apply_aperiodicity(self, ap: np.ndarray, f0: np.ndarray) -> np.ndarray:
        """Raise aperiodicity (breathiness) on voiced frames."""
        if self.breathiness <= 0:
            return np.asarray(ap, dtype=np.float64)
        out = np.asarray(ap, dtype=np.float64).copy()
        voiced = f0 > 0
        amount = min(1.0, self.breathiness)
        out[voiced] = np.clip(out[voiced] + (1.0 - out[voiced]) * amount * 0.7, 0.0, 1.0)
        return out

    def apply_gain_curve(self, gain_db: np.ndarray, f0: np.ndarray) -> np.ndarray:
        """Energy / dynamic-range shaping of the frame gain curve."""
        out = np.asarray(gain_db, dtype=np.float64).copy()
        voiced = f0 > 0
        if voiced.any():
            median = float(np.median(out[voiced]))
            out[voiced] = median + (out[voiced] - median) * self.dynamic_range
        out = out + self.energy_db
        return out


# ------------------------------------------------------- inverse inference (from audio)
# Calibration: typical expressive speech reference values. Inference is a *heuristic
# estimate* meant to pre-fill the panel; the user can tweak every slider afterwards.
NEUTRAL_F0_HZ = 200.0
NEUTRAL_RANGE_ST = 12.0
NEUTRAL_CENTROID_HZ = 2000.0
NEUTRAL_FORMANT_HZ = 700.0
NEUTRAL_RMS_DBFS = -23.0
NEUTRAL_DYNAMIC_RANGE_DB = 40.0
NEUTRAL_APERIODICITY = 0.25


def _clip(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def _longest_voiced_run(f0: np.ndarray) -> tuple[int, int] | None:
    best: tuple[int, int] | None = None
    start = None
    for index, value in enumerate(f0 > 0):
        if value and start is None:
            start = index
        elif not value and start is not None:
            if best is None or index - start > best[1] - best[0]:
                best = (start, index)
            start = None
    if start is not None and (best is None or f0.size - start > best[1] - best[0]):
        best = (start, f0.size)
    return best


def estimate_vibrato(f0: np.ndarray, frame_rate: float = 200.0) -> tuple[float, float]:
    """Estimate (depth_st, rate_hz) from the F0 contour's 3-9 Hz modulation."""
    run = _longest_voiced_run(f0)
    if run is None or run[1] - run[0] < 25:
        return 0.0, 5.5
    semis = 12.0 * np.log2(np.maximum(f0[run[0]:run[1]], 1e-6))
    kernel = max(5, int(0.12 * frame_rate))
    padded = np.pad(semis, (kernel // 2, kernel // 2), mode="edge")
    trend = np.convolve(padded, np.ones(kernel) / kernel, mode="valid")[: semis.size]
    residual = semis - trend
    if residual.size < 16:
        return 0.0, 5.5
    window = np.hanning(residual.size)
    spectrum = np.abs(np.fft.rfft(residual * window))
    frequencies = np.fft.rfftfreq(residual.size, d=1.0 / frame_rate)
    band = (frequencies >= 3.0) & (frequencies <= 9.0)
    if band.sum() < 2:
        return 0.0, 5.5
    peak = int(np.argmax(spectrum[band]))
    rate = float(frequencies[band][peak])
    depth = float(np.std(residual)) * math.sqrt(2.0)
    return _clip(depth, 0.0, 2.0), _clip(rate, 3.0, 9.0)


def _spectral_reference_stats(sp: np.ndarray, sr: int) -> tuple[float, float, float]:
    """(spectral centroid Hz, formant-band weighted centre Hz, tilt dB/octave)."""
    bins = sp.shape[1]
    frequencies = np.linspace(0.0, sr / 2.0, bins)
    power = 10.0 ** (np.mean(sp, axis=0) / 10.0)
    total = float(power.sum())
    centroid = float((frequencies * power).sum() / total) if total > 0 else 0.0
    band = (frequencies >= 300.0) & (frequencies <= 3500.0)
    band_power = float(power[band].sum())
    formant = (float((frequencies[band] * power[band]).sum() / band_power)
               if band_power > 0 else NEUTRAL_FORMANT_HZ)
    tilt_band = (frequencies >= 200.0) & (frequencies <= 8000.0)
    if tilt_band.sum() > 8:
        log_f = np.log2(frequencies[tilt_band])
        log_p = np.log10(np.maximum(power[tilt_band], 1e-12))
        slope = float(np.polyfit(log_f, log_p, 1)[0])
    else:
        slope = 0.0
    return centroid, formant, slope


def infer_from_audio(path: str, *, reference_f0_hz: float = NEUTRAL_F0_HZ
                     ) -> tuple["PrincipledVoice", dict]:
    """Reverse-engineer Principled Voice parameters from a reference recording.

    Inverse of the render mapping: measures F0 register/range/vibrato and the
    spectral/aperiodicity/loudness statistics of the reference and expresses them as
    Principled Voice values (deviation from typical expressive speech). Also extracts the
    learned timbre embedding and stores the reference path for timbre mix / VC.
    """
    from . import prosody

    from . import embedding

    wave, sr = prosody.read_audio(path)
    f0, sp, ap = prosody.world_analyze(wave, sr)
    stats = prosody.frame_stats(wave, sr)
    voiced = f0 > 0
    if voiced.sum() >= 5:
        semis = 12.0 * np.log2(np.maximum(f0[voiced], 1e-6) / reference_f0_hz)
        median_semis = float(np.median(semis))
        spread_st = float(np.percentile(semis, 90) - np.percentile(semis, 10))
    else:
        median_semis, spread_st = 0.0, 0.0
    vibrato_depth, vibrato_rate = estimate_vibrato(f0)
    centroid, formant_hz, tilt = _spectral_reference_stats(sp, sr)
    breathiness_raw = float(np.mean(ap[voiced])) if voiced.any() else NEUTRAL_APERIODICITY

    voice = PrincipledVoice(
        pitch_shift_st=_clip(median_semis, -24.0, 24.0),
        pitch_range=_clip(spread_st / NEUTRAL_RANGE_ST, 0.0, 2.5),
        vibrato_rate_hz=vibrato_rate,
        vibrato_depth_st=vibrato_depth,
        energy_db=_clip(float(stats["rms_dbfs"]) - NEUTRAL_RMS_DBFS, -24.0, 24.0),
        dynamic_range=_clip(float(stats["dynamic_range_db"])
                            / NEUTRAL_DYNAMIC_RANGE_DB, 0.0, 2.0),
        brightness_db=_clip((centroid - NEUTRAL_CENTROID_HZ) / 150.0, -12.0, 12.0),
        formant_shift_st=_clip(12.0 * math.log2(max(formant_hz, 1.0) / NEUTRAL_FORMANT_HZ)
                               * 0.5, -6.0, 6.0),
        breathiness=_clip((breathiness_raw - NEUTRAL_APERIODICITY) / 0.5, 0.0, 1.0),
        timbre_mix=0.6,
        timbre_reference=str(path),
    )
    try:
        payload = embedding.extract(path, backend="auto")
        voice.timbre_embedding = payload["vector"]
        embed_backend = payload["backend"]
        embed_dim = payload["dim"]
    except Exception:  # noqa: BLE001 - embedding is optional
        voice.timbre_embedding = None
        embed_backend, embed_dim = None, 0
    diagnostics = {
        "path": str(path),
        "duration_sec": stats["duration_sec"],
        "f0_median_hz": stats["f0_median_hz"],
        "pitch_shift_st_raw": round(median_semis, 3),
        "f0_spread_st": round(spread_st, 3),
        "vibrato_depth_st_raw": round(vibrato_depth, 3),
        "vibrato_rate_hz_raw": round(vibrato_rate, 3),
        "rms_dbfs": stats["rms_dbfs"],
        "dynamic_range_db": stats["dynamic_range_db"],
        "spectral_centroid_hz": round(centroid, 1),
        "spectral_tilt": round(tilt, 3),
        "formant_centre_hz": round(formant_hz, 1),
        "aperiodicity": round(breathiness_raw, 3),
        "embedding_backend": embed_backend,
        "embedding_dim": embed_dim,
        "reference_f0_hz": reference_f0_hz,
    }
    return voice, diagnostics


def _default(name: str) -> float:
    return _defaults()[name]


def _defaults() -> dict[str, float]:
    return {name: spec[0] for name, spec in PRINCIPLED_FIELDS.items()}


def field_spec(name: str) -> tuple[float, float, float, float]:
    return PRINCIPLED_FIELDS[name]
