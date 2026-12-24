"""Timing/token integration tests that do not require audio models or analysis extras."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from principled_voice.audio import control_tokens, timing  # noqa: E402


class TimingTokenIntegrationTests(unittest.TestCase):
    def test_token_roundtrip_preserves_all_jitter_buckets(self) -> None:
        for jitter in control_tokens.MORA_JITTER_BUCKETS:
            for mora_count in (5, 7):
                with self.subTest(jitter=jitter, mora_count=mora_count):
                    tokens = control_tokens.ControlTokens().with_timing(180, jitter)
                    parsed, text = control_tokens.parse_tokens(tokens.phrase() + " あいうえお")
                    self.assertEqual(parsed, tokens)

                    plan = timing.plan_for_clip(text, mora_count, parsed.to_timing(), seed=3)
                    expected = timing.TimingPlan.for_text(
                        "あ" * mora_count, mora_ms=180, jitter=jitter, seed=3
                    )

                    self.assertEqual(plan.jitter, jitter)
                    self.assertEqual(plan.durations, expected.durations)
                    self.assertEqual(plan.mora_ms, 180)
                    self.assertEqual(len(plan.durations), mora_count)

    def test_zero_token_jitter_produces_uniform_durations(self) -> None:
        tokens = control_tokens.ControlTokens().with_timing(150, 0)
        plan = timing.plan_for_clip("あいうえお", 5, tokens.to_timing(), seed=3)
        self.assertEqual(plan.durations, [0.15] * 5)

    def test_legacy_jitter_key_is_preserved(self) -> None:
        for jitter in control_tokens.MORA_JITTER_BUCKETS:
            with self.subTest(jitter=jitter):
                spec = {"mora_ms": 150, "jitter": jitter}
                plan = timing.plan_for_clip("あいうえお", 5, spec, seed=3)
                expected = timing.TimingPlan.for_text("あいうえお", jitter=jitter, seed=3)
                self.assertEqual(plan, expected)

    def test_explicit_jitter_takes_precedence_over_token_alias(self) -> None:
        for jitter in (0, 0.10):
            with self.subTest(jitter=jitter):
                spec = {"mora_ms": 150, "jitter": jitter, "mora_jitter": 0.20}
                plan = timing.plan_for_clip("あいうえお", 5, spec, seed=3)
                expected = timing.TimingPlan.for_text("あいうえお", jitter=jitter, seed=3)
                self.assertEqual(plan, expected)

    def test_missing_jitter_keeps_default(self) -> None:
        expected = timing.TimingPlan.for_text("あいうえお", seed=3)
        for spec in (None, {}, {"mora_ms": 150}):
            with self.subTest(spec=spec):
                self.assertEqual(timing.plan_for_clip("あいうえお", 5, spec, seed=3), expected)

    def test_token_alias_keeps_seed_and_strict_settings(self) -> None:
        spec = {"mora_ms": 180, "mora_jitter": 0.20, "strict": False}
        original = spec.copy()
        plan = timing.plan_for_clip("", 5, spec, seed=7)
        repeated = timing.plan_for_clip("", 5, spec, seed=7)
        expected = timing.TimingPlan.for_text(
            "あ" * 5, mora_ms=180, jitter=0.20, strict=False, seed=7
        )
        self.assertEqual(plan, expected)
        self.assertEqual(plan, repeated)
        self.assertEqual(spec, original)


if __name__ == "__main__":
    unittest.main()
