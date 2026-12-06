"""CLI for the audio-side Principled Voice: inverse inference, render, tokens, characters.

Run as ``python -m principled_voice.audio.cli`` (or ``pv-audio`` after install)::

    python -m principled_voice.audio.cli inspect ref.wav
    python -m principled_voice.audio.cli render ref.wav out.wav --pitch 2 --breath 0.4
    python -m principled_voice.audio.cli tokens ref.wav --text "こんにちは"
    python -m principled_voice.audio.cli characters list
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _print(payload) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _cmd_inspect(args) -> int:
    from . import automation, principled, render, timing

    voice, diagnostics = principled.infer_from_audio(args.audio)
    summary = automation.summarize_from_file(args.audio)
    moras = timing.count_moras(args.text or "")
    plan = timing.TimingPlan.for_text(args.text or "", mora_ms=args.mora_ms,
                                      jitter=0.05, strict=True)
    payload = {
        "audio": str(Path(args.audio).resolve()),
        "principle": voice.to_dict(),
        "diagnostics": diagnostics,
        "automation": {key: summary[key] for key in
                       ("contour", "pitch_range_st", "dyn_std_db", "breathiness_mean",
                        "vibrato_mean_st", "vibrato_coverage", "tokens")},
        "timing": {"mora_count": moras, "mora_ms": plan.mora_ms,
                   "jitter": plan.jitter, "strict": plan.strict,
                   "durations": plan.durations},
        "loudness": render.energy_report(args.audio),
    }
    _print(payload)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    return 0


def _cmd_render(args) -> int:
    from . import principled, render

    if args.params:
        payload = json.loads(Path(args.params).read_text(encoding="utf-8"))
        voice = principled.PrincipledVoice.from_dict(payload)
    else:
        voice = principled.PrincipledVoice()
    for name in ("pitch_shift_st", "pitch_range", "vibrato_rate_hz", "vibrato_depth_st",
                 "energy_db", "dynamic_range", "brightness_db", "formant_shift_st",
                 "breathiness", "timbre_mix"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(voice, name, float(value))
    report = render.render_file(args.input, args.out, voice)
    _print(report)
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    return 0


def _cmd_tokens(args) -> int:
    from . import automation, control_tokens, principled, timing

    voice, _diagnostics = principled.infer_from_audio(args.audio)
    summary = automation.summarize_from_file(args.audio)
    tokens = control_tokens.ControlTokens.from_principled(voice.to_dict())
    tokens = tokens.with_automation(summary)
    moras = timing.count_moras(args.text or "")
    plan = timing.TimingPlan.for_text(args.text or "", mora_ms=args.mora_ms)
    if moras:
        tokens = tokens.with_timing(plan.mora_ms, plan.jitter)
    text = tokens.apply(args.text or "あ")
    _print({"tokens": tokens.to_dict(), "phrase": tokens.phrase(),
            "text": text, "mora_count": moras, "durations": plan.durations})
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


def _cmd_characters(args) -> int:
    from . import characters

    library = characters.CharacterLibrary(args.root)
    if args.char_command == "list":
        _print(library.stats())
        for character in library.list():
            print(f"  {character.id}  {character.name}  {character.embedding_dim}d "
                  f"{character.embedding_backend}")
        return 0
    if args.char_command == "add":
        character = library.add_from_audio(args.name, args.audio,
                                           reference_text=args.text or "")
        _print(character.to_dict())
        return 0
    if args.char_command == "search":
        query = characters.character_from_audio("query", args.audio)
        results = library.search(query.embedding, top_k=5)
        _print([{"id": character.id, "name": character.name, "score": score}
                for character, score in results])
        return 0
    raise SystemExit(f"unknown characters command {args.char_command}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="pv-audio",
                                     description="Principled Voice audio tools (inverse, "
                                                 "render, tokens, characters)")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser("inspect", help="inverse-infer params/curves from audio")
    inspect.add_argument("audio")
    inspect.add_argument("--text", default="")
    inspect.add_argument("--mora-ms", type=float, default=150.0)
    inspect.add_argument("--json", default=None)
    inspect.set_defaults(func=_cmd_inspect)

    render_cmd = sub.add_parser("render", help="apply Principled Voice to a wav")
    render_cmd.add_argument("input")
    render_cmd.add_argument("out")
    render_cmd.add_argument("--params", default=None, help="JSON Principled Voice dict")
    for name, default_help in (
            ("pitch_shift_st", "semitone transpose"),
            ("pitch_range", "F0 range scaling"),
            ("vibrato_rate_hz", "vibrato rate"),
            ("vibrato_depth_st", "vibrato depth"),
            ("energy_db", "loudness gain"),
            ("dynamic_range", "dynamics scaling"),
            ("brightness_db", "spectral tilt"),
            ("formant_shift_st", "formant shift"),
            ("breathiness", "0..1 breathiness"),
            ("timbre_mix", "0..1 toward timbre reference")):
        render_cmd.add_argument("--" + name.replace("_", "-"), type=float, default=None,
                                help=default_help)
    render_cmd.add_argument("--json", default=None)
    render_cmd.set_defaults(func=_cmd_render)

    tokens_cmd = sub.add_parser("tokens", help="build quantized control tokens from audio")
    tokens_cmd.add_argument("audio")
    tokens_cmd.add_argument("--text", default="")
    tokens_cmd.add_argument("--mora-ms", type=float, default=150.0)
    tokens_cmd.add_argument("--out", default=None)
    tokens_cmd.set_defaults(func=_cmd_tokens)

    chars = sub.add_parser("characters", help="character profile + embedding storage")
    chars.add_argument("--root", default=None)
    chars_sub = chars.add_subparsers(dest="char_command", required=True)
    chars_sub.add_parser("list")
    add = chars_sub.add_parser("add")
    add.add_argument("name")
    add.add_argument("audio")
    add.add_argument("--text", default="")
    search = chars_sub.add_parser("search")
    search.add_argument("audio")
    chars.set_defaults(func=_cmd_characters, name=None)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
