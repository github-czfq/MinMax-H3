from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SCRIPT_PATH = Path(__file__).parents[1] / "benchmark-h3.py"
SPEC = importlib.util.spec_from_file_location("benchmark_h3", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
benchmark_h3 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark_h3)


def parse_request(*arguments: str) -> dict[str, object]:
    parser = benchmark_h3.build_parser()
    return benchmark_h3.build_request(parser.parse_args(arguments), parser)


def test_prompt_file_accepts_utf8_bom_and_preserves_sections(tmp_path: Path) -> None:
    prompt_file = tmp_path / "official-prompt.txt"
    prompt_file.write_bytes(
        "\ufeffintegrated_multimodal_description:\n测试场景\n\noverall_soundscape:\nRain\n".encode("utf-8")
    )

    request = parse_request("--prompt-file", str(prompt_file))

    assert request["prompt"] == "integrated_multimodal_description:\n测试场景\n\noverall_soundscape:\nRain"


def test_prompt_and_prompt_file_are_mutually_exclusive(tmp_path: Path) -> None:
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("prompt", encoding="utf-8")
    parser = benchmark_h3.build_parser()

    with pytest.raises(SystemExit) as error:
        parser.parse_args(("--prompt", "inline", "--prompt-file", str(prompt_file)))

    assert error.value.code == 2


def test_empty_prompt_file_is_rejected_before_engine_load(tmp_path: Path) -> None:
    prompt_file = tmp_path / "empty.txt"
    prompt_file.write_text(" \n\t", encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        parse_request("--prompt-file", str(prompt_file))

    assert error.value.code == 2


def test_first_frame_infers_i2v_mode_and_resolves_path(tmp_path: Path) -> None:
    first_frame = tmp_path / "first frame.png"
    first_frame.write_bytes(b"image-placeholder")

    request = parse_request("--first-frame", str(first_frame), "--output-name", "hq-i2v-5s")

    assert request["mode"] == "first_frame"
    assert request["first_frame"] == first_frame.resolve()
    assert request["request_id"] == "hq-i2v-5s"
    assert request["sampling_preset"] == "standard"
    assert request["steps"] == 20


@pytest.mark.parametrize(
    ("preset", "steps"),
    (("turbo_quality", 8), ("turbo_fast", 4)),
)
def test_turbo_sampling_presets_select_fixed_steps(preset: str, steps: int) -> None:
    request = parse_request("--sampling-preset", preset)

    assert request["sampling_preset"] == preset
    assert request["steps"] == steps


def test_turbo_sampling_preset_rejects_conflicting_steps() -> None:
    with pytest.raises(SystemExit) as error:
        parse_request("--sampling-preset", "turbo_quality", "--steps", "4")

    assert error.value.code == 2


def test_turbo_lora_strength_is_forwarded_and_validated() -> None:
    request = parse_request(
        "--sampling-preset", "turbo_quality", "--turbo-lora-strength", "0.9"
    )
    assert request["turbo_lora_strength"] == 0.9

    with pytest.raises(SystemExit):
        parse_request("--turbo-lora-strength", "0.9")
    with pytest.raises(SystemExit):
        parse_request("--sampling-preset", "turbo_fast", "--turbo-lora-strength", "1.5")

def test_explicit_text_to_video_rejects_boundary_frame(tmp_path: Path) -> None:
    first_frame = tmp_path / "first.png"
    first_frame.write_bytes(b"image-placeholder")

    with pytest.raises(SystemExit) as error:
        parse_request("--mode", "text_to_video", "--first-frame", str(first_frame))

    assert error.value.code == 2


def test_missing_first_frame_is_rejected_before_engine_load(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as error:
        parse_request("--first-frame", str(tmp_path / "missing.png"))

    assert error.value.code == 2


def test_invalid_output_name_is_rejected() -> None:
    with pytest.raises(SystemExit) as error:
        parse_request("--output-name", "bad/name")

    assert error.value.code == 2
