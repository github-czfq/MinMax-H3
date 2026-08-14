from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Sequence


DEFAULT_PROMPT = (
    "A locked-off cinematic shot of rain falling across a quiet neon-lit street, "
    "realistic reflections, synchronized soft rain ambience, no people."
)
OUTPUT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one reproducible MiniMax H3 local benchmark")
    parser.add_argument(
        "--mode",
        choices=("text_to_video", "first_frame", "last_frame", "first_last_frame", "reference"),
        help="Generation mode. When omitted, boundary-frame arguments select the matching FL2VA mode.",
    )
    parser.add_argument("--profile", default="stable", choices=("stable", "balanced", "turbo"))
    parser.add_argument(
        "--sampling-preset",
        default="standard",
        choices=("standard", "turbo_quality", "turbo_fast"),
        help="Standard sampler, quality-oriented Turbo 8-step, or fastest Turbo 4-step.",
    )
    parser.add_argument("--frames", type=int, default=124)
    parser.add_argument(
        "--steps",
        type=int,
        help="Sampling steps. Defaults to 20/8/4 according to --sampling-preset.",
    )
    parser.add_argument(
        "--turbo-lora-strength",
        type=float,
        help="Turbo LoRA strength (0.50-1.25). Defaults to 0.85 for 8-step and 1.00 for 4-step.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=864)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "benchmarks")
    parser.add_argument(
        "--request-id",
        "--output-name",
        dest="request_id",
        metavar="NAME",
        help="Stable output identifier; generated files are named h3-NAME.mp4 and h3-NAME.wav.",
    )
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument("--prompt", help="Prompt text. Uses the built-in smoke prompt when omitted.")
    prompt_group.add_argument(
        "--prompt-file",
        type=Path,
        metavar="PATH",
        help="Read the complete prompt from a UTF-8 text file (UTF-8 BOM is accepted).",
    )
    parser.add_argument("--first-frame", type=Path, metavar="IMAGE")
    parser.add_argument("--last-frame", type=Path, metavar="IMAGE")
    return parser


def _read_prompt(args: argparse.Namespace, parser: argparse.ArgumentParser) -> str:
    if args.prompt_file is None:
        prompt = args.prompt if args.prompt is not None else DEFAULT_PROMPT
    else:
        prompt_path = args.prompt_file.expanduser()
        try:
            prompt_path = prompt_path.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            parser.error(f"--prompt-file cannot be opened: {args.prompt_file} ({error})")
        if not prompt_path.is_file():
            parser.error(f"--prompt-file must point to a file: {prompt_path}")
        try:
            prompt = prompt_path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as error:
            parser.error(f"--prompt-file must be readable UTF-8 text: {prompt_path} ({error})")

    prompt = prompt.strip()
    if not prompt:
        source = "--prompt-file" if args.prompt_file is not None else "--prompt"
        parser.error(f"{source} must not be empty")
    return prompt


def _resolve_input(path: Path | None, option: str, parser: argparse.ArgumentParser) -> Path | None:
    if path is None:
        return None
    try:
        resolved = path.expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as error:
        parser.error(f"{option} cannot be opened: {path} ({error})")
    if not resolved.is_file():
        parser.error(f"{option} must point to a file: {resolved}")
    return resolved


def _resolve_mode(
    args: argparse.Namespace,
    first_frame: Path | None,
    last_frame: Path | None,
    parser: argparse.ArgumentParser,
) -> str:
    if args.mode is None:
        if first_frame is not None and last_frame is not None:
            return "first_last_frame"
        if first_frame is not None:
            return "first_frame"
        if last_frame is not None:
            return "last_frame"
        return "text_to_video"

    expected = {
        "text_to_video": (False, False),
        "first_frame": (True, False),
        "last_frame": (False, True),
        "first_last_frame": (True, True),
        "reference": (False, False),
    }
    need_first, need_last = expected[args.mode]
    if need_first and first_frame is None:
        parser.error(f"--mode {args.mode} requires --first-frame")
    if need_last and last_frame is None:
        parser.error(f"--mode {args.mode} requires --last-frame")
    if not need_first and first_frame is not None:
        parser.error(f"--mode {args.mode} does not accept --first-frame")
    if not need_last and last_frame is not None:
        parser.error(f"--mode {args.mode} does not accept --last-frame")
    return args.mode


def build_request(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict[str, object]:
    prompt = _read_prompt(args, parser)
    first_frame = _resolve_input(args.first_frame, "--first-frame", parser)
    last_frame = _resolve_input(args.last_frame, "--last-frame", parser)
    mode = _resolve_mode(args, first_frame, last_frame, parser)

    if args.request_id is not None and not OUTPUT_NAME_PATTERN.fullmatch(args.request_id):
        parser.error(
            "--request-id/--output-name must be 1-80 ASCII letters, numbers, dots, underscores, or hyphens, "
            "and must start with a letter or number"
        )

    fixed_steps = {
        "standard": 20,
        "turbo_quality": 8,
        "turbo_fast": 4,
    }
    expected_steps = fixed_steps[args.sampling_preset]
    steps = expected_steps if args.steps is None else args.steps
    if args.sampling_preset != "standard" and steps != expected_steps:
        parser.error(f"--sampling-preset {args.sampling_preset} requires --steps {expected_steps}")
    if args.sampling_preset == "standard" and args.turbo_lora_strength is not None:
        parser.error("--turbo-lora-strength requires a Turbo sampling preset")
    if args.turbo_lora_strength is not None and not 0.5 <= args.turbo_lora_strength <= 1.25:
        parser.error("--turbo-lora-strength must be between 0.50 and 1.25")

    request: dict[str, object] = {
        "mode": mode,
        "prompt": prompt,
        "width": args.width,
        "height": args.height,
        "frame_count": args.frames,
        "steps": steps,
        "seed": args.seed,
        "profile": args.profile,
        "sampling_preset": args.sampling_preset,
        "output_dir": args.output_dir.expanduser().resolve(),
    }
    if args.turbo_lora_strength is not None:
        request["turbo_lora_strength"] = args.turbo_lora_strength
    if args.request_id is not None:
        request["request_id"] = args.request_id
    if first_frame is not None:
        request["first_frame"] = first_frame
    if last_frame is not None:
        request["last_frame"] = last_frame
    return request


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    request = build_request(args, parser)

    from h3_engine import create_engine

    engine = create_engine(
        {
            "require_verified_models": True,
            "turbo_enabled": args.profile == "turbo" or args.sampling_preset != "standard",
        }
    )
    preflight = engine.preflight(request)
    if not preflight.ready:
        print(json.dumps({"ok": False, "phase": "preflight", "report": preflight.model_dump()}, ensure_ascii=False, default=str, indent=2))
        return 2

    started = time.perf_counter()

    def progress(event: dict[str, object]) -> None:
        phase = event.get("phase") or event.get("stage") or "running"
        message = event.get("message") or event.get("status") or ""
        percent = event.get("progress")
        if percent is not None:
            print(f"[{phase}] {percent}% {message}", file=sys.stderr, flush=True)
        else:
            print(f"[{phase}] {message}", file=sys.stderr, flush=True)

    try:
        result = engine.generate(request, progress_cb=progress)
    finally:
        engine.close()
    payload = {
        "ok": result.success,
        "elapsed_seconds": time.perf_counter() - started,
        "result": result.model_dump(),
        "preflight": preflight.model_dump(),
    }
    print(json.dumps(payload, ensure_ascii=False, default=str, indent=2))
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
