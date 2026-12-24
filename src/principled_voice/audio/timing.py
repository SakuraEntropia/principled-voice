"""Strict character (mora) timing plans for generation and rendering.

The requested control is "one duration per character" (字/モーラ duration). A timing plan is
strict: the durations are produced from the exact quantized buckets in
``control_tokens.MORA_MS_BUCKETS`` / ``MORA_JITTER_BUCKETS``, applied to every mora of a
clip, and the renderer uses those exact ``mora.target_len`` values (no proportional
re-estimation). For generated audio the same plan gives the target total duration
(count * mora_ms) used to time-stretch the generated take into exact character timing.
"""
from __future__ import annotations

import dataclasses
import re

import numpy as np

from . import control_tokens

DEFAULT_TIMING = {"mora_ms": 150.0, "jitter": 0.05, "strict": True}
# characters that carry a mora of their own (kana / kanji / latin alnum)
_MORA_CHAR = re.compile(r"[^\s、。,.!?！？…「」『』（）()\[\]{}<>:;\-–—~〜・]")


@dataclasses.dataclass
class TimingPlan:
    mora_ms: float = 150.0
    jitter: float = 0.05
    strict: bool = True
    durations: list[float] = dataclasses.field(default_factory=list)

    # -- creation -----------------------------------------------------------
    @classmethod
    def for_text(cls, text: str, *, mora_ms: float = 150.0, jitter: float = 0.05,
                 strict: bool = True, seed: int | None = None) -> "TimingPlan":
        """Build a strict per-character plan (seconds) for ``text``."""
        mora_ms = control_tokens.quantize_mora_ms(mora_ms)  # strict buckets
        jitter = control_tokens.quantize_mora_jitter(jitter)
        count = count_moras(text)
        base = mora_ms / 1000.0
        if count <= 0:
            return cls(mora_ms, jitter, strict, [])
        if jitter <= 0:
            return cls(mora_ms, jitter, strict, [base] * count)
        rng = np.random.default_rng(0 if seed is None else seed)
        raw = base * (1.0 + jitter * (2.0 * rng.random(count) - 1.0))
        if strict:  # exact total: character durations average to mora_ms
            raw = raw * (count * base / float(np.sum(raw)))
        return cls(mora_ms, jitter, strict, [round(float(value), 6) for value in raw])

    def to_dict(self) -> dict:
        return {"mora_ms": self.mora_ms, "jitter": self.jitter,
                "strict": self.strict, "count": len(self.durations),
                "durations": self.durations}

    @classmethod
    def from_dict(cls, data: dict) -> "TimingPlan":
        return cls(mora_ms=float(data.get("mora_ms", 150.0)),
                   jitter=float(data.get("jitter", 0.05)),
                   strict=bool(data.get("strict", True)),
                   durations=[float(value) for value in data.get("durations") or []])
    # -- use ---------------------------------------------------------------
    def total_seconds(self) -> float:
        return float(sum(self.durations))

    def apply_to_moras(self, moras) -> list[float]:
        """Strictly set every mora's rendered length from the plan."""
        if not self.durations:
            return []
        for index, mora in enumerate(moras):
            mora.target_len = float(self.durations[index % len(self.durations)])
        return [mora.target_len for mora in moras]


def count_moras(text: str) -> int:
    """Approximate the number of characters (mora units) in a transcript."""
    if not text:
        return 0
    stripped = control_tokens.parse_tokens(text)[1]  # drop the [ACT ...] prefix
    return sum(1 for char in stripped if _MORA_CHAR.match(char))


def plan_for_clip(text: str, mora_count: int, timing: dict | None = None,
                  *, seed: int | None = None) -> TimingPlan:
    """Build a plan from timing settings or ``ControlTokens.to_timing()``.

    The planner's explicit ``jitter`` key takes precedence over the control-token
    alias ``mora_jitter`` when both are supplied.
    """
    timing = timing or {}
    spec = {**DEFAULT_TIMING, **timing}
    if "jitter" not in timing and "mora_jitter" in timing:
        spec["jitter"] = timing["mora_jitter"]
    plan = TimingPlan.for_text(text or "あ" * max(1, mora_count),
                               mora_ms=float(spec.get("mora_ms", 150.0)),
                               jitter=float(spec.get("jitter", 0.05)),
                               strict=bool(spec.get("strict", True)),
                               seed=seed)
    if mora_count and len(plan.durations) != mora_count:
        # resize deterministically to the actual mora count
        plan = TimingPlan.for_text("あ" * mora_count, mora_ms=plan.mora_ms,
                                   jitter=plan.jitter, strict=plan.strict, seed=seed)
    return plan


def stretch_to_seconds(wave: np.ndarray, sample_rate: int, target_seconds: float,
                       *, strict: bool = True) -> np.ndarray:
    """Time-stretch audio to an exact target duration (librosa, pitch preserving)."""
    if target_seconds <= 0 or wave.size == 0:
        return wave
    current = wave.size / float(sample_rate)
    if current <= 0:
        return wave
    if abs(current - target_seconds) < 1e-3:
        return wave
    import librosa

    rate = current / target_seconds  # >1 speeds up -> shorter
    stretched = librosa.effects.time_stretch(np.asarray(wave, dtype=np.float32), rate=rate)
    if strict:  # librosa rounds frames: force the exact target length
        target_samples = int(round(target_seconds * sample_rate))
        if stretched.size != target_samples:
            indexes = np.linspace(0, stretched.size - 1, target_samples)
            stretched = np.interp(indexes, np.arange(stretched.size), stretched)
    return np.asarray(stretched, dtype=np.float32)
