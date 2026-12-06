"""WORLD-based prosody analysis + editing for dubbing post-processing (L1 prototype).

The editor works on a parametric representation of speech: F0 contour, spectral
envelope and aperiodicity (pyworld = WORLD vocoder). It exposes the same kind of
controls a Vocaloid-style editor gives for *speech*:

* pitch: transpose by semitones, force a target median F0, rescale the F0 range
  (semitone spread around the median) or replace the contour with an edited curve
* dynamics: global gain, target median RMS, target dynamic range (p95-p10 of frame
  RMS in dB)
* timing: tempo change (frame-domain resynthesis, pitch preserved), insert pauses
* paralinguistics: inject breath segments (filtered noise) at given positions

Metrics are computed with the same settings as ``scripts/analyze_mia_prosody.py``
so reports are comparable to the dataset analysis. This is a *post-processing*
tool: it never touches the model.

    from principled_voice.audio.prosody import analyze_files, edit_file

    report = analyze_files("clip.wav")
    edit_file("clip.wav", "clip_edited.wav", semitones=2.0, energy_db=3.0,
              speed=1.1, pauses=[(1.2, 0.3)], breaths=[(0.4, 0.35, -15)])
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

FMIN = 65.0
FMAX = 1100.0
VOICED_DB = -45.0
PAUSE_DB = -40.0
ANALYSIS_SR = 16000
ANALYSIS_HOP = 160          # 10 ms on the 16 kHz analysis grid
WORLD_FRAME_PERIOD_MS = 5.0  # pyworld default
WORLD_FRAME_RATE = 1000.0 / WORLD_FRAME_PERIOD_MS  # 200 Hz


# --------------------------------------------------------------------------- io
def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a wav/flac as float64 mono, keeping the native sample rate."""
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float64", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return np.ascontiguousarray(data), int(sr)


def write_audio(path: str | Path, wave: np.ndarray, sr: int) -> None:
    import soundfile as sf

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(wave))) if wave.size else 0.0
    if peak > 0.999:
        wave = wave / peak * 0.999
    sf.write(str(path), wave.astype(np.float32), sr)


# --------------------------------------------------------------------- analysis
def _analysis_signal(wave: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    if sr == ANALYSIS_SR:
        return wave.astype(np.float32)
    return librosa.resample(wave.astype(np.float32), orig_sr=sr,
                            target_sr=ANALYSIS_SR).astype(np.float32)


def _frame_rms_db(wave: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    signal = _analysis_signal(wave, sr)
    rms = librosa.feature.rms(y=signal, frame_length=400, hop_length=ANALYSIS_HOP,
                              center=True)[0]
    return 20.0 * np.log10(np.maximum(rms, 1e-8))


def _f0_track(wave: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    signal = _analysis_signal(wave, sr)
    return librosa.yin(signal, fmin=FMIN, fmax=FMAX, sr=ANALYSIS_SR,
                       frame_length=1024, hop_length=ANALYSIS_HOP)


def frame_stats(wave: np.ndarray, sr: int) -> dict:
    """Frame-level F0/RMS statistics of a waveform."""
    rms_db = _frame_rms_db(wave, sr)
    f0 = _f0_track(wave, sr)
    n = min(f0.size, rms_db.size)
    rms_db, f0 = rms_db[:n], f0[:n]
    voiced_mask = rms_db > VOICED_DB
    valid = voiced_mask & np.isfinite(f0) & (f0 >= FMIN) & (f0 <= FMAX)
    if valid.sum() >= 5:
        voiced = f0[valid]
        median = float(np.median(voiced))
        p10 = float(np.percentile(voiced, 10))
        p90 = float(np.percentile(voiced, 90))
        range_st = float(12.0 * np.log2(max(p90, 1.0) / max(p10, 1.0)))
    else:
        median = p10 = p90 = range_st = float("nan")
    return {
        "duration_sec": round(wave.size / sr, 3),
        "f0_median_hz": None if median != median else round(median, 2),
        "f0_p10_hz": None if p10 != p10 else round(p10, 2),
        "f0_p90_hz": None if p90 != p90 else round(p90, 2),
        "f0_range_st": None if range_st != range_st else round(range_st, 3),
        "voiced_fraction": round(float(valid.mean()), 3),
        "rms_dbfs": round(float(np.median(rms_db)), 2),
        "dynamic_range_db": round(float(np.percentile(rms_db, 95)
                                        - np.percentile(rms_db, 10)), 2),
        "peak_dbfs": round(20.0 * np.log10(max(float(np.max(np.abs(wave))), 1e-8)), 2),
        "pause_fraction": round(float((rms_db < PAUSE_DB).mean()), 3),
    }


def analyze_files(path: str | Path) -> dict:
    wave, sr = read_audio(path)
    stats = frame_stats(wave, sr)
    stats["path"] = str(path)
    stats["sample_rate"] = sr
    return stats


def world_analyze(wave: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import pyworld

    f0, sp, ap = pyworld.wav2world(wave.astype(np.float64), int(sr))
    return f0, sp, ap


def world_synthesize(f0: np.ndarray, sp: np.ndarray, ap: np.ndarray, sr: int) -> np.ndarray:
    import pyworld

    return pyworld.synthesize(np.ascontiguousarray(f0, dtype=np.float64),
                              np.ascontiguousarray(sp, dtype=np.float64),
                              np.ascontiguousarray(ap, dtype=np.float64), int(sr))


# ------------------------------------------------------------------ edit helpers
def _shift_f0(f0: np.ndarray, semitones: float) -> np.ndarray:
    return f0 * (2.0 ** (semitones / 12.0))


def _retarget_median(f0: np.ndarray, target_hz: float) -> np.ndarray:
    voiced = f0[f0 > 0]
    if voiced.size == 0 or target_hz <= 0:
        return f0
    out = f0 * (target_hz / float(np.median(voiced)))
    return out


def _rescale_range(f0: np.ndarray, target_range_st: float) -> np.ndarray:
    """Scale the F0 spread (semitones) around the median, keeping frequencies positive."""
    voiced_mask = f0 > 0
    voiced = f0[voiced_mask]
    if voiced.size < 5 or target_range_st <= 0:
        return f0
    log_f0 = 12.0 * np.log2(voiced)
    p10, p90 = np.percentile(log_f0, 10), np.percentile(log_f0, 90)
    current_range = max(float(p90 - p10), 1e-3)
    center = float(np.median(log_f0))
    scaled = center + (log_f0 - center) * (target_range_st / current_range)
    out = f0.copy()
    out[voiced_mask] = 2.0 ** (scaled / 12.0)
    return out


def _apply_contour(f0: np.ndarray, contour: dict) -> np.ndarray:
    """Replace the F0 contour with an edited curve (times in seconds, hz values)."""
    times = np.asarray(contour.get("times", []), dtype=np.float64)
    values = np.asarray(contour.get("hz", []), dtype=np.float64)
    if times.size == 0 or values.size != times.size:
        raise ValueError("contour needs equal-length 'times' and 'hz' arrays")
    if np.any(np.diff(times) <= 0):
        raise ValueError("contour times must be strictly increasing")
    frames = np.arange(f0.size) / WORLD_FRAME_RATE
    interpolated = np.interp(frames, times, values, left=values[0], right=values[-1])
    out = f0.copy()
    voiced = f0 > 0
    out[voiced] = np.maximum(interpolated[voiced], FMIN * 0.5)
    return out


def _time_stretch_frames(f0: np.ndarray, sp: np.ndarray, ap: np.ndarray,
                         speed: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tempo change in the WORLD frame domain (pitch values preserved)."""
    if abs(speed - 1.0) < 1e-4 or f0.size < 8:
        return f0, sp, ap
    from scipy.ndimage import zoom

    new_frames = max(8, int(round(f0.size / speed)))
    ratio = new_frames / f0.size
    new_index = np.linspace(0, f0.size - 1, new_frames)
    f0_new = np.interp(new_index, np.arange(f0.size), f0)
    sp_new = zoom(sp, (ratio, 1.0), order=1)
    ap_new = zoom(ap, (ratio, 1.0), order=1)
    n = min(f0_new.size, sp_new.shape[0], ap_new.shape[0])
    return f0_new[:n], sp_new[:n], ap_new[:n]


def _gain_curve_db(rms_db: np.ndarray, *, energy_db: float,
                   target_rms_dbfs: float | None,
                   target_dynamic_range_db: float | None) -> np.ndarray:
    """Per-frame gain (dB) implementing loudness and dynamic-range targets."""
    current_median = float(np.median(rms_db))
    current_range = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10))
    offset = float(energy_db)
    if target_rms_dbfs is not None:
        offset += target_rms_dbfs - current_median
    scale = 1.0
    if target_dynamic_range_db is not None and current_range > 1e-3:
        scale = target_dynamic_range_db / current_range
    gain = offset + (rms_db - current_median) * (scale - 1.0)
    gain = np.clip(gain, -24.0, 24.0)
    kernel = max(3, int(round(0.03 * 1000.0 / (1000.0 / WORLD_FRAME_RATE))))
    if gain.size > kernel:
        pad = np.pad(gain, (kernel // 2, kernel // 2), mode="edge")
        gain = np.convolve(pad, np.ones(kernel) / kernel, mode="valid")[:gain.size]
    return gain


def _samples_from_frames(values: np.ndarray, n_samples: int, n_frames: int) -> np.ndarray:
    """Linear interpolation of a per-frame curve onto the sample timeline."""
    if n_frames <= 1 or values.size == 0:
        return np.full(n_samples, float(values[0]) if values.size else 0.0)
    frame_times = np.arange(n_frames) / WORLD_FRAME_RATE
    sample_times = np.arange(n_samples) / (n_samples / (n_frames / WORLD_FRAME_RATE))
    return np.interp(sample_times, frame_times, values[:n_frames],
                     left=values[0], right=values[-1])


def _insert_pauses(wave: np.ndarray, sr: int,
                   pauses: list[tuple[float, float]]) -> np.ndarray:
    """Insert silence at the given original-timeline positions (seconds)."""
    if not pauses:
        return wave
    out = wave
    shift = 0.0
    for start_sec, duration_sec in sorted(pauses):
        start = int(round((start_sec + shift) * sr))
        start = min(max(start, 0), out.size)
        silence = np.zeros(int(round(max(duration_sec, 0.0) * sr)))
        out = np.concatenate([out[:start], silence, out[start:]])
        shift += max(duration_sec, 0.0)
    return out


def _inject_breaths(wave: np.ndarray, sr: int,
                    breaths: list[tuple[float, float, float]]) -> np.ndarray:
    """Add band-limited noise bursts (breath/gasp) relative to the signal RMS."""
    if not breaths:
        return wave
    from scipy.signal import butter, sosfilt

    rng = np.random.default_rng(0)
    out = wave.copy()
    high = min(7000.0, sr / 2.0 - 200.0)
    sos = butter(2, [800.0, high], btype="bandpass", fs=sr, output="sos")
    level_rms = float(np.sqrt(np.mean(wave ** 2)) + 1e-9)
    for start_sec, duration_sec, level_db in breaths:
        start = min(max(int(round(start_sec * sr)), 0), out.size)
        n = max(int(round(max(duration_sec, 0.02) * sr)), 16)
        noise = sosfilt(sos, rng.normal(0.0, 1.0, n))
        peak = float(np.max(np.abs(noise))) or 1.0
        noise = noise / peak * np.hanning(n) ** 0.5
        target_rms = level_rms * 10.0 ** (level_db / 20.0)
        noise *= target_rms / (float(np.sqrt(np.mean(noise ** 2))) + 1e-9)
        if start + n > out.size:
            out = np.concatenate([out, np.zeros(start + n - out.size)])
        out[start:start + n] += noise
    return out


# ------------------------------------------------------------------------ main
@dataclasses.dataclass
class EditOptions:
    semitones: float = 0.0
    f0_median_hz: float | None = None
    f0_range_st: float | None = None
    contour: dict | None = None
    energy_db: float = 0.0
    target_rms_dbfs: float | None = None
    target_dynamic_range_db: float | None = None
    speed: float = 1.0
    pauses: list[tuple[float, float]] = dataclasses.field(default_factory=list)
    breaths: list[tuple[float, float, float]] = dataclasses.field(default_factory=list)
    sample_rate: int | None = None


def edit(wave: np.ndarray, sr: int, options: EditOptions) -> tuple[np.ndarray, dict]:
    """Apply the parametric edits; returns ``(waveform, report)``."""
    before = frame_stats(wave, sr)
    f0, sp, ap = world_analyze(wave, sr)

    if options.contour:
        f0 = _apply_contour(f0, options.contour)
    if options.semitones:
        f0 = _shift_f0(f0, options.semitones)
    if options.f0_median_hz:
        f0 = _retarget_median(f0, options.f0_median_hz)
    if options.f0_range_st:
        f0 = _rescale_range(f0, options.f0_range_st)

    f0, sp, ap = _time_stretch_frames(f0, sp, ap, options.speed)
    wave_out = world_synthesize(f0, sp, ap, sr)

    rms_db = _frame_rms_db(wave_out, sr)
    # WORLD resynthesis does not preserve absolute level: align it to the input first
    input_median_db = float(np.median(_frame_rms_db(wave, sr)))
    synth_median_db = float(np.median(rms_db))
    level_offset_db = input_median_db - synth_median_db
    gain_db = _gain_curve_db(
        rms_db,
        energy_db=options.energy_db + level_offset_db,
        target_rms_dbfs=options.target_rms_dbfs,
        target_dynamic_range_db=options.target_dynamic_range_db,
    )
    gain = _samples_from_frames(10.0 ** (gain_db / 20.0), wave_out.size, gain_db.size)
    wave_out = wave_out * gain

    wave_out = _insert_pauses(wave_out, sr, options.pauses)
    wave_out = _inject_breaths(wave_out, sr, options.breaths)
    if options.sample_rate and int(options.sample_rate) != sr:
        import librosa

        wave_out = librosa.resample(wave_out, orig_sr=sr,
                                    target_sr=int(options.sample_rate))
        sr = int(options.sample_rate)
    peak = float(np.max(np.abs(wave_out))) if wave_out.size else 0.0
    if peak > 0.999:
        wave_out = wave_out / peak * 0.999

    after = frame_stats(wave_out, sr)
    report = {
        "input": before,
        "output": after,
        "applied": {
            "semitones": options.semitones,
            "f0_median_hz": options.f0_median_hz,
            "f0_range_st": options.f0_range_st,
            "contour_points": len((options.contour or {}).get("times", [])),
            "energy_db": options.energy_db,
            "target_rms_dbfs": options.target_rms_dbfs,
            "target_dynamic_range_db": options.target_dynamic_range_db,
            "speed": options.speed,
            "pauses": [list(item) for item in options.pauses],
            "breaths": [list(item) for item in options.breaths],
            "world_frame_rate_hz": WORLD_FRAME_RATE,
        },
    }
    return wave_out, report


def edit_file(input_path: str | Path, output_path: str | Path, **kwargs) -> dict:
    wave, sr = read_audio(input_path)
    options = EditOptions(**kwargs)
    wave_out, report = edit(wave, sr, options)
    write_audio(output_path, wave_out, int(options.sample_rate or sr))
    report["input"]["path"] = str(input_path)
    report["output"]["path"] = str(output_path)
    return report


def dumps(report: dict) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2)
