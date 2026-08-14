from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from h3_engine.direct_runtime import DirectH3Runtime
from h3_engine.engine import H3Engine
from h3_engine.types import EngineConfig, GenerationRequest


def _write_header(path: Path, tensor_names: tuple[str, ...]) -> Path:
    payload = {
        name: {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}
        for name in tensor_names
    }
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\0\0")
    return path


def test_engine_config_accepts_logical_cuda_device():
    assert EngineConfig.from_value({"cuda_device": "cuda:2"}).cuda_device == "cuda:2"


def test_rank20_lora_path_can_be_configured_from_environment(tmp_path, monkeypatch):
    lora_path = tmp_path / "rank20.safetensors"
    monkeypatch.setenv("H3_TURBO_LIGHTX2V_REF_LORA_PATH", str(lora_path))

    engine = H3Engine({
        "data_dir": tmp_path / "data",
        "output_dir": tmp_path / "output",
    })

    assert engine.config.turbo_lightx2v_ref_lora_path == lora_path.resolve()


def test_direct_runtime_activates_configured_logical_device(tmp_path):
    selected: list[str] = []
    fake_torch = SimpleNamespace(
        device=lambda value: str(value),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            set_device=lambda value: selected.append(str(value)),
        ),
    )
    runtime = DirectH3Runtime(
        root=tmp_path,
        model_module=SimpleNamespace(),
        attention_module=SimpleNamespace(),
        files_locator=SimpleNamespace(),
        cuda_device="cuda:2",
    )

    assert runtime._activate_cuda_device(fake_torch) == "cuda:2"
    assert selected == ["cuda:2"]


def test_generation_request_accepts_absolute_custom_model_paths(tmp_path):
    request = GenerationRequest.from_value({
        "mode": "text_to_video",
        "prompt": "test",
        "model_path": str(tmp_path / "dit.safetensors"),
        "video_vae_path": str(tmp_path / "video.safetensors"),
        "audio_vae_path": str(tmp_path / "audio.safetensors"),
    })

    assert request.model_path == tmp_path / "dit.safetensors"
    assert request.video_vae_path == tmp_path / "video.safetensors"
    assert request.audio_vae_path == tmp_path / "audio.safetensors"


def test_generation_request_rejects_relative_custom_model_path():
    request = GenerationRequest.from_value({
        "mode": "text_to_video",
        "prompt": "test",
        "model_path": "relative/dit.safetensors",
    })

    with pytest.raises(Exception, match="model_path must be an absolute path"):
        request.validate()


def test_custom_model_role_probe_accepts_h3_transformer_and_vaes(tmp_path):
    transformer = _write_header(
        tmp_path / "dit.safetensors",
        ("audio_patch_proj.weight", "video_patch_proj.weight", "blocks.0.attn.q_proj.weight"),
    )
    video_vae = _write_header(
        tmp_path / "video.safetensors",
        ("post_quant_conv.weight", "quant_conv.weight"),
    )
    audio_vae = _write_header(
        tmp_path / "audio.safetensors",
        ("mean_proj.weight", "logs_proj.weight"),
    )

    assert H3Engine._custom_model_issue("model_path", transformer, "transformer") is None
    assert H3Engine._custom_model_issue("video_vae_path", video_vae, "video_vae") is None
    assert H3Engine._custom_model_issue("audio_vae_path", audio_vae, "audio_vae") is None
    mismatch = H3Engine._custom_model_issue("video_vae_path", transformer, "video_vae")
    assert mismatch is not None
    assert mismatch.code == "custom_model_role_mismatch"


def test_custom_model_role_probe_rejects_unhandled_w4a8_layout(tmp_path):
    transformer = _write_header(
        tmp_path / "minimax_h3_fl2va_pruned_w4a8_mixed.safetensors",
        (
            "audio_patch_proj.weight",
            "video_patch_proj.weight",
            "blocks.0.attn.q_proj.weight",
            "blocks.0.attn.q_proj.weight_codebook",
            "blocks.0.attn.q_proj.weight_s_channel",
            "blocks.0.attn.q_proj.weight_s_rel",
        ),
    )

    issue = H3Engine._custom_model_issue("model_path", transformer, "transformer")

    assert issue is not None
    assert issue.code == "custom_model_quantization_unsupported"
    assert issue.details["quantization"] == "w4a8_mixed"


def test_build_model_files_uses_custom_main_and_vae_paths(tmp_path, monkeypatch):
    custom_main = _write_header(
        tmp_path / "dit.safetensors",
        ("audio_patch_proj.weight", "video_patch_proj.weight", "blocks.0.attn.q_proj.weight"),
    )
    custom_video = _write_header(
        tmp_path / "video.safetensors",
        ("post_quant_conv.weight", "quant_conv.weight"),
    )
    custom_audio = _write_header(
        tmp_path / "audio.safetensors",
        ("mean_proj.weight", "logs_proj.weight"),
    )
    text_encoder = _write_header(tmp_path / "qwen.safetensors", ("model.embed_tokens.weight",))
    engine = H3Engine({
        "data_dir": tmp_path / "data",
        "output_dir": tmp_path / "output",
        "model_roots": [tmp_path],
        "strict_runtime_commit": False,
        "require_verified_models": False,
    })
    monkeypatch.setattr(engine, "_turbo_lora_selection", lambda *args: (None, None, None))
    report = SimpleNamespace(selected={"qwen_nvfp4": SimpleNamespace(path=text_encoder)})
    request = GenerationRequest.from_value({
        "mode": "text_to_video",
        "prompt": "test",
        "model_path": str(custom_main),
        "video_vae_path": str(custom_video),
        "audio_vae_path": str(custom_audio),
    })

    files = engine._build_model_files(
        report,
        ("fl2va_pruned_int8", "qwen_nvfp4", "video_vae", "audio_vae"),
        request,
    )

    assert files.transformer == custom_main.resolve()
    assert files.text_encoder == text_encoder
    assert files.video_vae == custom_video.resolve()
    assert files.audio_vae == custom_audio.resolve()
