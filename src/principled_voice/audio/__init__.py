"""Audio-side Principled Voice: parameter model, inverse inference, curves, tokens.

This package is the audio counterpart of the coupled-graph core: it measures a reference
recording into the Principled Voice parameter object (inverse inference), inverse-bakes the
Pitch/DYN/BRE/VIB automation curves, quantizes them (plus Principled Voice axes and strict
mora timing) into control tokens, stores per-character timbre embeddings, and can render a
processed take with WORLD. Everything is optional-dependency light: the parameter model and
tokens are pure numpy; audio analysis/rendering needs ``pyworld`` + ``librosa``.

    from principled_voice.audio import principled, automation, control_tokens
    voice, diagnostics = principled.infer_from_audio("ref.wav")
    summary = automation.summarize_from_file("ref.wav")
    tokens = control_tokens.ControlTokens.from_principled(voice.to_dict())
"""

from . import automation, characters, control_tokens, principled, prosody, timing  # noqa: F401

__all__ = ["automation", "characters", "control_tokens", "principled", "prosody", "timing"]
