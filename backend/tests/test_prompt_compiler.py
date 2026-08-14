from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from h3studio_backend.prompt_compiler import FIRST_FRAME_INSTRUCTION, PromptCompiler
from h3studio_backend.schemas import PromptCompileRequest


OFFICIAL_SKILL_DIR = (
    Path(__file__).resolve().parents[2] / "config" / "prompts" / "official" / "minimax-h3"
)


def compile_offline_result(
    mode: str,
    prompt: str = "A slow cinematic push toward a lighthouse.",
    **values,
):
    request = PromptCompileRequest(mode=mode, prompt=prompt, **values)
    compiler = PromptCompiler(
        Path(__file__).with_name("missing-template.md"),
        official_skill_dir=OFFICIAL_SKILL_DIR,
    )
    return asyncio.run(compiler.compile(request))


def compile_offline(mode: str, prompt: str = "A slow cinematic push toward a lighthouse.", **values):
    return compile_offline_result(mode, prompt, **values)["compiled_prompt"]


def assert_base_sections(prompt: str) -> None:
    headers = (
        "integrated_multimodal_description:",
        "overall_soundscape:",
        "non_diegetic_music:",
    )
    positions = [prompt.index(header) for header in headers]
    assert positions == sorted(positions)
    assert all(prompt.count(header) == 1 for header in headers)


def test_t2v_uses_official_three_section_structure():
    compiled = compile_offline("t2v")
    assert compiled.startswith("integrated_multimodal_description: [Shot 1]")
    assert_base_sections(compiled)


def test_i2v_uses_exact_official_first_frame_instruction():
    compiled = compile_offline("first_frame")
    assert compiled.startswith(f"{FIRST_FRAME_INSTRUCTION}\n\n")
    assert_base_sections(compiled)


def test_l2v_uses_effective_duration_and_actual_final_shot():
    compiled = compile_offline(
        "last_frame",
        "[Shot 1] Establish the room. [Shot 2] At 00:03.000, converge on the supplied frame.",
        frame_count=124,
    )
    assert compiled.startswith(
        "How the reference pictures align with the target video \N{EM DASH} "
        "<Picture 1> (from [Shot 2]) aligns with the 5.17-second mark of the target video.\n\n"
    )
    assert_base_sections(compiled)


def test_fl2v_uses_both_official_alignment_points():
    compiled = compile_offline("first_last_frame", frame_count=124)
    assert compiled.startswith(
        "How the reference pictures align with the target video \N{EM DASH} "
        "Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; "
        "Picture 2 (from Shot 1) aligns with the 5.17-second mark of the target video.\n\n"
    )
    assert_base_sections(compiled)


def test_recompiling_official_i2v_prompt_does_not_duplicate_structure():
    source = (
        f"{FIRST_FRAME_INSTRUCTION}\n\n"
        "integrated_multimodal_description: [Shot 1] Rain falls on an empty alley.\n\n"
        "overall_soundscape: Synchronized rain and distant traffic.\n\n"
        "non_diegetic_music: N/A"
    )
    compiled = compile_offline("first_frame", source)
    assert compiled == source
    assert compiled.count(FIRST_FRAME_INSTRUCTION) == 1
    assert_base_sections(compiled)


def test_prompt_compile_frame_count_must_follow_h3_alignment():
    with pytest.raises(ValidationError, match=r"5 \+ 17\*n"):
        PromptCompileRequest(mode="last_frame", prompt="test", frame_count=120)


def test_prompt_compile_accepts_the_60_second_aligned_frame_limit():
    request = PromptCompileRequest(mode="t2v", prompt="test", frame_count=1450)
    assert request.frame_count == 1450


def test_base_mode_loads_pinned_official_skill_and_guide():
    result = compile_offline_result("t2v")
    official = result["official_prompt_skill"]
    assert official["commit"] == "8d8824efaf94586c0cc9ac7ad8d0723d4d6420ea"
    assert official["guide"] == "references/base-en.txt"
    assert official["skill_sha256"] == "3c0d6e13f8f608e0ec4e0ad566521ea0dc64e80d16b5f5df3dea28e0d56a0697"
    assert official["guide_sha256"] == "088fb632fa3cbb18c9821024fb689e6f0f356f824c8f2e6b8e43a33239b137c7"
    assert len(result["prompt_context_sha256"]) == 64


def test_ref2va_loads_ref_official_guide():
    result = compile_offline_result(
        "ref2va",
        "Keep the portrait identity stable.",
        assets=[{"id": "portrait", "kind": "picture", "description": "the portrait person"}],
    )
    official = result["official_prompt_skill"]
    assert official["guide"] == "references/ref-en.txt"
    assert official["guide_sha256"] == "b621067b41988c4d92be715b7a98ba48338f4076ab6041d95fcf463ea7c8ccdd"
    assert result["compiled_prompt"].startswith("subject_definitions:")


def test_fingerprint_includes_local_template_and_official_context(tmp_path: Path):
    template = tmp_path / "prompt-template.md"
    template.write_text("Prefer a single continuous shot.", encoding="utf-8")
    compiler = PromptCompiler(template, official_skill_dir=OFFICIAL_SKILL_DIR)
    request = PromptCompileRequest(mode="t2v", prompt="A lighthouse at dawn.")
    first = asyncio.run(compiler.compile(request))
    template.write_text("Prefer two clearly timed shots.", encoding="utf-8")
    second = asyncio.run(compiler.compile(request))
    assert first["compiled_prompt"] == second["compiled_prompt"]
    assert first["prompt_context_sha256"] != second["prompt_context_sha256"]
    assert first["fingerprint"] != second["fingerprint"]


def test_modified_official_snapshot_is_rejected(tmp_path: Path):
    snapshot = tmp_path / "minimax-h3"
    shutil.copytree(OFFICIAL_SKILL_DIR, snapshot)
    base_guide = snapshot / "references" / "base-en.txt"
    base_guide.write_text(base_guide.read_text(encoding="utf-8") + "\nmodified\n", encoding="utf-8")
    compiler = PromptCompiler(
        Path(__file__).with_name("missing-template.md"),
        official_skill_dir=snapshot,
    )
    request = PromptCompileRequest(mode="t2v", prompt="A lighthouse at dawn.")
    with pytest.raises(ValueError, match="snapshot hash mismatch"):
        asyncio.run(compiler.compile(request))
