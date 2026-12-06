"""Quantized acting + Principled Voice control tokens for L2 fine-tuning.

Two groups of axes are quantized into one compact ASCII token phrase that is prepended to
the transcript text. A text-conditioned AR model then sees the controls as ordinary tokens
in its prompt (no new vocabulary) and can learn to follow them:

    acting axes:
        emotion   : neutral calm happy sad angry fearful surprised disgust   (8)
        intensity : weak normal strong                                     (3)
        speed     : 0.80 0.90 1.00 1.10 1.25 (relative to the speaker norm) (5)
        pause     : 0.15 0.30 0.45 0.60 (pause ratio)                      (4)
        energy    : -6 -3 0 +3 +6 (dB relative to the speaker norm)        (5)
    Principled Voice axes (the studio's Principled Voice parameters, quantized):
        pch pitch_shift_st   : -6 -3 -1.5 0 +1.5 +3 +6
        rng pitch_range      : 0.75 0.90 1.00 1.15 1.30
        vib vibrato_depth_st : 0.00 0.20 0.40 0.70
        vrt vibrato_rate_hz  : 4.50 5.50 6.50 7.50
        brt brightness_db    : -3 -1 0 +1 +3
        frm formant_shift_st : -2 -1 0 +1 +2
        brs breathiness      : 0.00 0.20 0.40 0.70
        dyn dynamic_range    : 0.80 1.00 1.20

Token phrase example::

    [ACT emo=angry int=strong spd=1.10 pau=0.20 enr=+3 pch=-1.5 rng=1.00 vib=0.20
     vrt=5.50 brt=+0 frm=+0 brs=0.10 dyn=1.00] 誰かいるのか?

This embeds the *Principled Voice directly into the model prompt* instead of only applying
it as a post-processing renderer; ``to_principled()`` turns a parsed phrase back into the
renderer's parameter dict so the same tokens drive both training and inference.
"""
from __future__ import annotations

import dataclasses
import math
import re

EMOTIONS = ("neutral", "calm", "happy", "sad", "angry", "fearful", "surprised", "disgust")
INTENSITIES = ("weak", "normal", "strong")
SPEED_BUCKETS = (0.80, 0.90, 1.00, 1.10, 1.25)
# pause ratio (pause time / clip time), not seconds: MIA clips have naturally long pauses,
# so a ratio axis gives an even bucket distribution
PAUSE_BUCKETS = (0.15, 0.30, 0.45, 0.60)
ENERGY_BUCKETS = (-6.0, -3.0, 0.0, 3.0, 6.0)

# Principled Voice parameter quantization buckets
PITCH_SHIFT_BUCKETS = (-6.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0)
PITCH_RANGE_BUCKETS = (0.75, 0.90, 1.00, 1.15, 1.30)
VIBRATO_DEPTH_BUCKETS = (0.0, 0.20, 0.40, 0.70)
VIBRATO_RATE_BUCKETS = (4.50, 5.50, 6.50, 7.50)
BRIGHTNESS_BUCKETS = (-3.0, -1.0, 0.0, 1.0, 3.0)
FORMANT_BUCKETS = (-2.0, -1.0, 0.0, 1.0, 2.0)
BREATHINESS_BUCKETS = (0.0, 0.20, 0.40, 0.70)
DYNAMIC_RANGE_BUCKETS = (0.80, 1.00, 1.20)

PRINCIPLED_AXES = {
    "pitch_shift_st": PITCH_SHIFT_BUCKETS,
    "pitch_range": PITCH_RANGE_BUCKETS,
    "vibrato_depth_st": VIBRATO_DEPTH_BUCKETS,
    "vibrato_rate_hz": VIBRATO_RATE_BUCKETS,
    "brightness_db": BRIGHTNESS_BUCKETS,
    "formant_shift_st": FORMANT_BUCKETS,
    "breathiness": BREATHINESS_BUCKETS,
    "dynamic_range": DYNAMIC_RANGE_BUCKETS,
}
# automation curves inverse-baked from the audio (Pitch / DYN / BRE / VIB lanes)
# strict mora/character timing control (exact bucket values only)
MORA_MS_BUCKETS = (80.0, 100.0, 120.0, 150.0, 180.0, 220.0, 280.0)
MORA_JITTER_BUCKETS = (0.0, 0.05, 0.10, 0.20)

PITCH_CONTOURS = ("flat", "rise", "fall", "arch")
PITCH_CURVE_RANGE_BUCKETS = (0.0, 2.0, 4.0, 6.0, 9.0)
DYN_VOLATILITY_BUCKETS = (1.0, 2.0, 4.0, 6.0)
BREATHINESS_MEAN_BUCKETS = (0.0, 0.15, 0.30, 0.50, 0.70)
VIBRATO_COVERAGE_BUCKETS = (0.10, 0.30, 0.50, 0.70)
VIBRATO_MEAN_BUCKETS = (0.0, 0.20, 0.40, 0.70)

TIMING_AXES = {
    "mora_ms": MORA_MS_BUCKETS,
    "mora_jitter": MORA_JITTER_BUCKETS,
}

AUTOMATION_AXES = {
    "pitch_contour": PITCH_CONTOURS,
    "pitch_curve_range_st": PITCH_CURVE_RANGE_BUCKETS,
    "dyn_volatility_db": DYN_VOLATILITY_BUCKETS,
    "breathiness_mean": BREATHINESS_MEAN_BUCKETS,
    "vibrato_coverage": VIBRATO_COVERAGE_BUCKETS,
    "vibrato_mean_st": VIBRATO_MEAN_BUCKETS,
}

TOKEN_RE = re.compile(
    r"^\[ACT\s+emo=(?P<emo>[a-z]+)\s+int=(?P<int>[a-z]+)\s+"
    r"spd=(?P<spd>[0-9.]+)\s+pau=(?P<pau>[0-9.]+)\s+enr=(?P<enr>[+-]?[0-9.]+)"
    r"(?:\s+pch=(?P<pch>[+-]?[0-9.]+)\s+rng=(?P<rng>[0-9.]+)\s+"
    r"vib=(?P<vib>[0-9.]+)\s+vrt=(?P<vrt>[0-9.]+)\s+brt=(?P<brt>[+-]?[0-9.]+)\s+"
    r"frm=(?P<frm>[+-]?[0-9.]+)\s+brs=(?P<brs>[0-9.]+)\s+dyn=(?P<dyn>[0-9.]+))?"
    r"(?:\s+pct=(?P<pct>[a-z]+)\s+pcr=(?P<pcr>[0-9.]+)\s+dvl=(?P<dvl>[0-9.]+)\s+"
    r"bre=(?P<bre>[0-9.]+)\s+vbc=(?P<vbc>[0-9.]+)\s+avb=(?P<avb>[0-9.]+))?"
    r"(?:\s+mrd=(?P<mrd>[0-9.]+)\s+mjv=(?P<mjv>[0-9.]+))?\]")


@dataclasses.dataclass(frozen=True)
class ControlTokens:
    """Acting axes + embedded Principled Voice axes."""

    # acting / delivery
    emotion: str = "neutral"
    intensity: str = "normal"
    speed: float = 1.00
    pause: float = 0.30
    energy_db: float = 0.0
    # Principled Voice (embedded directly in the prompt)
    pitch_shift_st: float = 0.0
    pitch_range: float = 1.00
    vibrato_depth_st: float = 0.0
    vibrato_rate_hz: float = 5.50
    brightness_db: float = 0.0
    formant_shift_st: float = 0.0
    breathiness: float = 0.0
    dynamic_range: float = 1.00
    # automation curves inverse-baked from the clip audio (Pitch/DYN/BRE/VIB lanes)
    pitch_contour: str = "flat"
    pitch_curve_range_st: float = 0.0
    dyn_volatility_db: float = 2.0
    breathiness_mean: float = 0.0
    vibrato_coverage: float = 0.10
    vibrato_mean_st: float = 0.0
    # strict mora/character timing (target duration per character)
    mora_ms: float = 150.0
    mora_jitter: float = 0.05

    def __post_init__(self) -> None:
        if self.emotion not in EMOTIONS:
            raise ValueError(f"unknown emotion {self.emotion!r}")
        if self.intensity not in INTENSITIES:
            raise ValueError(f"unknown intensity {self.intensity!r}")
        for name, buckets, value in (
                ("speed", SPEED_BUCKETS, self.speed),
                ("pause", PAUSE_BUCKETS, self.pause),
                ("energy_db", ENERGY_BUCKETS, self.energy_db),
                ("pitch_shift_st", PITCH_SHIFT_BUCKETS, self.pitch_shift_st),
                ("pitch_range", PITCH_RANGE_BUCKETS, self.pitch_range),
                ("vibrato_depth_st", VIBRATO_DEPTH_BUCKETS, self.vibrato_depth_st),
                ("vibrato_rate_hz", VIBRATO_RATE_BUCKETS, self.vibrato_rate_hz),
                ("brightness_db", BRIGHTNESS_BUCKETS, self.brightness_db),
                ("formant_shift_st", FORMANT_BUCKETS, self.formant_shift_st),
                ("breathiness", BREATHINESS_BUCKETS, self.breathiness),
                ("dynamic_range", DYNAMIC_RANGE_BUCKETS, self.dynamic_range),
                ("pitch_curve_range_st", PITCH_CURVE_RANGE_BUCKETS,
                 self.pitch_curve_range_st),
                ("dyn_volatility_db", DYN_VOLATILITY_BUCKETS,
                 self.dyn_volatility_db),
                ("breathiness_mean", BREATHINESS_MEAN_BUCKETS,
                 self.breathiness_mean),
                ("vibrato_coverage", VIBRATO_COVERAGE_BUCKETS,
                 self.vibrato_coverage),
                ("vibrato_mean_st", VIBRATO_MEAN_BUCKETS, self.vibrato_mean_st),
                ("mora_ms", MORA_MS_BUCKETS, self.mora_ms),
                ("mora_jitter", MORA_JITTER_BUCKETS, self.mora_jitter)):
            if value not in buckets:
                raise ValueError(f"{name} must be one of {buckets}, got {value}")
        if self.pitch_contour not in PITCH_CONTOURS:
            raise ValueError(f"pitch_contour must be one of {PITCH_CONTOURS}, "
                             f"got {self.pitch_contour!r}")

    # -- formatting ---------------------------------------------------------
    def phrase(self) -> str:
        return (f"[ACT emo={self.emotion} int={self.intensity} "
                f"spd={self.speed:.2f} pau={self.pause:.2f} enr={self.energy_db:+g} "
                f"pch={self.pitch_shift_st:+g} rng={self.pitch_range:.2f} "
                f"vib={self.vibrato_depth_st:.2f} vrt={self.vibrato_rate_hz:.2f} "
                f"brt={self.brightness_db:+g} frm={self.formant_shift_st:+g} "
                f"brs={self.breathiness:.2f} dyn={self.dynamic_range:.2f} "
                f"pct={self.pitch_contour} pcr={self.pitch_curve_range_st:.2f} "
                f"dvl={self.dyn_volatility_db:.2f} bre={self.breathiness_mean:.2f} "
                f"vbc={self.vibrato_coverage:.2f} avb={self.vibrato_mean_st:.2f} "
                f"mrd={self.mora_ms:g} mjv={self.mora_jitter:.2f}]")

    def apply(self, text: str) -> str:
        return f"{self.phrase()} {text.strip()}"

    def to_dict(self) -> dict:
        payload = dataclasses.asdict(self)
        payload["phrase"] = self.phrase()
        return payload

    def to_principled(self) -> dict:
        """The renderer's Principled Voice parameter dict for this token set."""
        return {name: getattr(self, name) for name in PRINCIPLED_AXES}

    # -- principled embedding ----------------------------------------------
    def to_timing(self) -> dict:
        return {"mora_ms": self.mora_ms, "mora_jitter": self.mora_jitter}

    def with_timing(self, mora_ms: float, mora_jitter: float) -> "ControlTokens":
        return dataclasses.replace(
            self, mora_ms=quantize_mora_ms(mora_ms),
            mora_jitter=quantize_mora_jitter(mora_jitter))

    def to_automation(self) -> dict:
        return {name: getattr(self, name) for name in AUTOMATION_AXES}

    def with_automation(self, summary: dict) -> "ControlTokens":
        """Return a copy with the automation-curve axes from an automation summary."""
        overrides = quantize_automation(summary)
        return dataclasses.replace(self, **overrides)

    def with_principled(self, voice: dict) -> "ControlTokens":
        """Return a copy with the Principled Voice axes quantized from ``voice``."""
        overrides = quantize_principled(voice)
        return dataclasses.replace(self, **overrides)

    @classmethod
    def from_principled(cls, voice: dict, **acting) -> "ControlTokens":
        return cls(**acting).with_principled(voice)


def parse_tokens(text: str) -> tuple[ControlTokens | None, str]:
    """Split a ``[ACT ...]`` prefix from text; returns (tokens|None, remaining text)."""
    match = TOKEN_RE.match(text.strip())
    if not match:
        return None, text
    kwargs = dict(
        emotion=match.group("emo"),
        intensity=match.group("int"),
        speed=_closest(float(match.group("spd")), SPEED_BUCKETS),
        pause=_closest(float(match.group("pau")), PAUSE_BUCKETS),
        energy_db=_closest(float(match.group("enr")), ENERGY_BUCKETS),
    )
    if match.group("mrd") is not None:  # strict mora timing axes
        kwargs.update(mora_ms=_closest(float(match.group("mrd")), MORA_MS_BUCKETS),
                      mora_jitter=_closest(float(match.group("mjv")),
                                          MORA_JITTER_BUCKETS))
    if match.group("pct") is not None:  # embedded automation-curve axes
        kwargs.update(
            pitch_contour=match.group("pct"),
            pitch_curve_range_st=_closest(float(match.group("pcr")),
                                          PITCH_CURVE_RANGE_BUCKETS),
            dyn_volatility_db=_closest(float(match.group("dvl")),
                                       DYN_VOLATILITY_BUCKETS),
            breathiness_mean=_closest(float(match.group("bre")),
                                      BREATHINESS_MEAN_BUCKETS),
            vibrato_coverage=_closest(float(match.group("vbc")),
                                      VIBRATO_COVERAGE_BUCKETS),
            vibrato_mean_st=_closest(float(match.group("avb")),
                                     VIBRATO_MEAN_BUCKETS),
        )
    if match.group("pch") is not None:  # extended phrase with embedded principled axes
        kwargs.update(
            pitch_shift_st=_closest(float(match.group("pch")), PITCH_SHIFT_BUCKETS),
            pitch_range=_closest(float(match.group("rng")), PITCH_RANGE_BUCKETS),
            vibrato_depth_st=_closest(float(match.group("vib")), VIBRATO_DEPTH_BUCKETS),
            vibrato_rate_hz=_closest(float(match.group("vrt")), VIBRATO_RATE_BUCKETS),
            brightness_db=_closest(float(match.group("brt")), BRIGHTNESS_BUCKETS),
            formant_shift_st=_closest(float(match.group("frm")), FORMANT_BUCKETS),
            breathiness=_closest(float(match.group("brs")), BREATHINESS_BUCKETS),
            dynamic_range=_closest(float(match.group("dyn")), DYNAMIC_RANGE_BUCKETS),
        )
    return ControlTokens(**kwargs), text.strip()[match.end():].strip()


def _closest(value: float, buckets: tuple[float, ...]) -> float:
    return min(buckets, key=lambda bucket: abs(bucket - value))


def _quantize(value: float, buckets: tuple[float, ...], name: str,
              low: float, high: float) -> float:
    if not math.isfinite(float(value)):
        return buckets[len(buckets) // 2]
    clamped = max(low, min(high, float(value)))
    return _closest(clamped, buckets)


# ---------------------------------------------------------------- quantizers
def quantize_speed(chars_per_sec: float, speaker_median: float | None = None) -> float:
    ratio = 1.0
    if speaker_median and speaker_median > 0:
        ratio = chars_per_sec / speaker_median
    elif chars_per_sec > 0:
        ratio = chars_per_sec / 3.2  # 3.2 chars/s is the corpus-typical Japanese rate
    return _closest(max(0.7, min(1.35, ratio)), SPEED_BUCKETS)


def quantize_pause(pause_fraction: float) -> float:
    """Quantize the clip's pause ratio into the pause buckets."""
    return _closest(max(0.08, min(0.7, pause_fraction)), PAUSE_BUCKETS)


def quantize_energy(energy_db: float) -> float:
    return _quantize(energy_db, ENERGY_BUCKETS, "energy", -8.0, 8.0)


def quantize_pitch_shift(value: float) -> float:
    return _quantize(value, PITCH_SHIFT_BUCKETS, "pitch_shift", -7.0, 7.0)


def quantize_pitch_range(value: float) -> float:
    return _quantize(value, PITCH_RANGE_BUCKETS, "pitch_range", 0.6, 1.5)


def quantize_vibrato_depth(value: float) -> float:
    return _quantize(value, VIBRATO_DEPTH_BUCKETS, "vibrato_depth", 0.0, 2.0)


def quantize_vibrato_rate(value: float) -> float:
    return _quantize(value, VIBRATO_RATE_BUCKETS, "vibrato_rate", 3.0, 9.0)


def quantize_brightness(value: float) -> float:
    return _quantize(value, BRIGHTNESS_BUCKETS, "brightness", -6.0, 6.0)


def quantize_formant(value: float) -> float:
    return _quantize(value, FORMANT_BUCKETS, "formant", -3.0, 3.0)


def quantize_breathiness(value: float) -> float:
    return _quantize(value, BREATHINESS_BUCKETS, "breathiness", 0.0, 1.0)


def quantize_dynamic_range(value: float) -> float:
    return _quantize(value, DYNAMIC_RANGE_BUCKETS, "dynamic_range", 0.6, 1.5)


def quantize_mora_ms(value: float) -> float:
    """Strict mora duration bucket (ms); invalid values snap to the nearest bucket."""
    return _closest(max(60.0, min(320.0, float(value))), MORA_MS_BUCKETS)


def quantize_mora_jitter(value: float) -> float:
    return _closest(max(0.0, min(0.35, float(value))), MORA_JITTER_BUCKETS)


def quantize_pitch_curve_range(value: float) -> float:
    return _quantize(value, PITCH_CURVE_RANGE_BUCKETS, "pitch_curve_range", 0.0, 12.0)


def quantize_dyn_volatility(value: float) -> float:
    return _quantize(value, DYN_VOLATILITY_BUCKETS, "dyn_volatility", 0.0, 12.0)


def quantize_breathiness_mean(value: float) -> float:
    return _quantize(value, BREATHINESS_MEAN_BUCKETS, "breathiness_mean", 0.0, 1.0)


def quantize_vibrato_coverage(value: float) -> float:
    return _quantize(value, VIBRATO_COVERAGE_BUCKETS, "vibrato_coverage", 0.0, 1.0)


def quantize_vibrato_mean(value: float) -> float:
    return _quantize(value, VIBRATO_MEAN_BUCKETS, "vibrato_mean", 0.0, 2.0)


def quantize_automation(summary: dict) -> dict:
    """Quantize an automation summary (raw stats or pre-quantized ``tokens``)."""
    if "tokens" in summary:
        tokens = summary["tokens"]
        return {
            "pitch_contour": str(tokens.get("pct", "flat")),
            "pitch_curve_range_st": float(tokens.get("pcr", 0.0)),
            "dyn_volatility_db": float(tokens.get("dvl", 2.0)),
            "breathiness_mean": float(tokens.get("bre", 0.0)),
            "vibrato_coverage": float(tokens.get("vbc", 0.1)),
            "vibrato_mean_st": float(tokens.get("avb", 0.0)),
        }
    return {
        "pitch_contour": str(summary.get("contour", "flat")),
        "pitch_curve_range_st": quantize_pitch_curve_range(
            float(summary.get("pitch_range_st", 0.0))),
        "dyn_volatility_db": quantize_dyn_volatility(
            float(summary.get("dyn_std_db", 0.0))),
        "breathiness_mean": quantize_breathiness_mean(
            float(summary.get("breathiness_mean", 0.0))),
        "vibrato_coverage": quantize_vibrato_coverage(
            float(summary.get("vibrato_coverage", 0.0))),
        "vibrato_mean_st": quantize_vibrato_mean(
            float(summary.get("vibrato_mean_st", 0.0))),
    }


def quantize_principled(voice: dict) -> dict:
    """Map an (inverse-inferred) Principled Voice dict onto the token buckets."""
    return {
        "pitch_shift_st": quantize_pitch_shift(float(voice.get("pitch_shift_st", 0.0))),
        "pitch_range": quantize_pitch_range(float(voice.get("pitch_range", 1.0))),
        "vibrato_depth_st": quantize_vibrato_depth(
            float(voice.get("vibrato_depth_st", 0.0))),
        "vibrato_rate_hz": quantize_vibrato_rate(
            float(voice.get("vibrato_rate_hz", 5.5))),
        "brightness_db": quantize_brightness(float(voice.get("brightness_db", 0.0))),
        "formant_shift_st": quantize_formant(float(voice.get("formant_shift_st", 0.0))),
        "breathiness": quantize_breathiness(float(voice.get("breathiness", 0.0))),
        "dynamic_range": quantize_dynamic_range(float(voice.get("dynamic_range", 1.0))),
    }


# ------------------------------------------------------------------- labels
def quantize_intensity(arousal: float, energy_db: float) -> str:
    """arousal 0..1 (pitch/energy spread) + loudness -> weak/normal/strong."""
    score = 0.6 * max(0.0, min(1.0, arousal)) + 0.4 * max(0.0, min(1.0,
                                                                  (energy_db + 6) / 12))
    if score < 0.35:
        return "weak"
    if score > 0.65:
        return "strong"
    return "normal"


def heuristic_emotion(stats: dict, *, arousal: float) -> tuple[str, float]:
    """SER-proxy pseudo-label: (emotion, confidence) from prosody statistics."""
    f0 = float(stats.get("f0_median_hz") or 0.0)
    f0_range = float(stats.get("f0_range_st") or 0.0)
    rms = float(stats.get("rms_dbfs") or -40.0)
    pause = float(stats.get("pause_fraction") or 0.0)
    voiced = float(stats.get("voiced_fraction") or 0.0)
    loud = max(0.0, min(1.0, (rms + 45.0) / 25.0))
    wide = max(0.0, min(1.0, (f0_range - 8.0) / 16.0))
    slow = max(0.0, min(1.0, pause / 0.6))
    if voiced < 0.25:
        return "calm", 0.4
    if loud > 0.65 and wide > 0.55:
        return ("angry" if f0 < 330 else "surprised"), 0.6
    if loud > 0.6 and wide > 0.35:
        return "happy", 0.55
    if slow > 0.55 and loud < 0.45:
        return "sad", 0.5
    if wide > 0.7 and loud < 0.5:
        return "fearful", 0.45
    if wide < 0.3 and loud < 0.5:
        return "calm", 0.5
    return "neutral", 0.35


def heuristic_control_from_stats(stats: dict, transcript: str,
                                 speaker_median_rate: float | None = None,
                                 speaker_median_rms: float | None = None) -> ControlTokens:
    """Build quantized acting controls from a clip's prosody statistics + transcript."""
    chars = sum(1 for char in transcript if not char.isspace())
    duration = max(1e-3, float(stats.get("duration_sec") or 1.0))
    rate = chars / duration
    rms = float(stats.get("rms_dbfs") or -40.0)
    energy = rms - (speaker_median_rms if speaker_median_rms is not None else -40.0)
    arousal = max(0.0, min(1.0, 0.5 * ((float(stats.get("f0_range_st") or 12.0) - 8.0)
                                       / 16.0)
                                     + 0.5 * ((rms + 45.0) / 25.0)))
    emotion, _confidence = heuristic_emotion(stats, arousal=arousal)
    return ControlTokens(
        emotion=emotion,
        intensity=quantize_intensity(arousal, energy),
        speed=quantize_speed(rate, speaker_median_rate),
        pause=quantize_pause(float(stats.get("pause_fraction") or 0.2)),
        energy_db=quantize_energy(energy),
    )


def heuristic_emotion_quantile(stats: dict, arousal_quantile: float) -> tuple[str, float]:
    """Corpus-calibrated SER-proxy label from a rank-normalised arousal in 0..1.

    Ranking against the rest of the training corpus keeps the emotion classes balanced
    instead of collapsing to one class (raw prosody thresholds are speaker dependent).
    """
    pause = float(stats.get("pause_fraction") or 0.0)
    voiced = float(stats.get("voiced_fraction") or 0.5)
    f0 = float(stats.get("f0_median_hz") or 250.0)
    if voiced < 0.32 and pause > 0.45:
        return "calm", 0.45
    if arousal_quantile < 0.20:
        return ("sad" if pause > 0.5 else "calm"), 0.5
    if arousal_quantile < 0.42:
        return ("sad" if pause > 0.55 else "neutral"), 0.45
    if arousal_quantile < 0.62:
        return "neutral", 0.4
    if arousal_quantile < 0.80:
        return "happy", 0.5
    if arousal_quantile < 0.92:
        return ("angry" if f0 < 330 else "fearful"), 0.55
    return ("surprised" if f0 >= 380 else "angry"), 0.6


def heuristic_control_from_rank(stats: dict, transcript: str, *,
                                arousal_quantile: float,
                                speaker_median_rate: float | None = None,
                                speaker_median_rms: float | None = None) -> ControlTokens:
    """Calibrated SER-proxy controls (rank arousal + relative energy/speed)."""
    chars = sum(1 for char in transcript if not char.isspace())
    duration = max(1e-3, float(stats.get("duration_sec") or 1.0))
    rate = chars / duration
    rms = float(stats.get("rms_dbfs") or -40.0)
    energy = rms - (speaker_median_rms if speaker_median_rms is not None else -40.0)
    emotion, _confidence = heuristic_emotion_quantile(stats, arousal_quantile)
    if arousal_quantile < 0.33:
        intensity = "weak"
    elif arousal_quantile > 0.67:
        intensity = "strong"
    else:
        intensity = "normal"
    return ControlTokens(
        emotion=emotion,
        intensity=intensity,
        speed=quantize_speed(rate, speaker_median_rate),
        pause=quantize_pause(float(stats.get("pause_fraction") or 0.2)),
        energy_db=quantize_energy(energy),
    )


def bucket_counts() -> dict[str, int]:
    acting = (len(EMOTIONS) * len(INTENSITIES) * len(SPEED_BUCKETS)
              * len(PAUSE_BUCKETS) * len(ENERGY_BUCKETS))
    principled = 1
    for buckets in PRINCIPLED_AXES.values():
        principled *= len(buckets)
    automation = (len(PITCH_CONTOURS) * len(PITCH_CURVE_RANGE_BUCKETS)
                  * len(DYN_VOLATILITY_BUCKETS) * len(BREATHINESS_MEAN_BUCKETS)
                  * len(VIBRATO_COVERAGE_BUCKETS) * len(VIBRATO_MEAN_BUCKETS))
    return {"emotion": len(EMOTIONS), "intensity": len(INTENSITIES),
            "speed": len(SPEED_BUCKETS), "pause": len(PAUSE_BUCKETS),
            "energy": len(ENERGY_BUCKETS),
            "acting_combinations": acting,
            "principled_axes": len(PRINCIPLED_AXES),
            "principled_combinations": principled,
            "automation_axes": len(AUTOMATION_AXES),
            "automation_combinations": automation,
            "timing_combinations": len(MORA_MS_BUCKETS) * len(MORA_JITTER_BUCKETS),
            "combinations": acting * principled * automation
            * len(MORA_MS_BUCKETS) * len(MORA_JITTER_BUCKETS)}


def all_phrases() -> list[str]:
    """Every acting combination with the default Principled Voice embedded."""
    phrases = []
    for emotion in EMOTIONS:
        for intensity in INTENSITIES:
            for speed in SPEED_BUCKETS:
                for pause in PAUSE_BUCKETS:
                    for energy in ENERGY_BUCKETS:
                        phrases.append(ControlTokens(emotion, intensity, speed, pause,
                                                     energy).phrase())
    return phrases


def all_principled_phrases() -> list[str]:
    """Every Principled Voice combination (with neutral acting) as token phrases."""
    phrases = []
    for pitch in PITCH_SHIFT_BUCKETS:
        for pitch_range in PITCH_RANGE_BUCKETS:
            for vibrato in VIBRATO_DEPTH_BUCKETS:
                for rate in VIBRATO_RATE_BUCKETS:
                    for brightness in BRIGHTNESS_BUCKETS:
                        for formant in FORMANT_BUCKETS:
                            for breathiness in BREATHINESS_BUCKETS:
                                for dynamic in DYNAMIC_RANGE_BUCKETS:
                                    phrases.append(ControlTokens(
                                        pitch_shift_st=pitch, pitch_range=pitch_range,
                                        vibrato_depth_st=vibrato,
                                        vibrato_rate_hz=rate,
                                        brightness_db=brightness,
                                        formant_shift_st=formant,
                                        breathiness=breathiness,
                                        dynamic_range=dynamic).phrase())
    return phrases
