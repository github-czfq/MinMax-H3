from __future__ import annotations

import importlib
import json
import os
import struct
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import h3_engine.turbo_lora as turbo_lora
from h3_engine.turbo_lora import (
    TURBO_GRID_SHAPE,
    TURBO_GRID_SHA256,
    TURBO_LORA_CKPT500_SPEC,
    TURBO_LORA_CKPT850_EMA_SPEC,
    TURBO_LORA_CKPT850_T8_SPEC,
    TURBO_LORA_LIGHTX2V_RANK21_SPEC,
    TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC,
    TURBO_LORA_FILENAME,
    TURBO_LORA_SHA256,
    TURBO_LORA_SIZE,
    TurboLoraInspection,
    TurboLoraSpec,
    _TurboAdalnProj,
    _TurboTimeState,
    _backbone_only,
    _comfy_string_to_seed,
    _load_grid,
    clear_turbo_lora_validation_cache,
    inspect_turbo_lora,
    install_turbo_lora_adapters,
    merge_turbo_lora_into_int8_convrot,
    select_turbo_lora_spec,
    sha256_file,
    validate_turbo_lora,
)


@contextmanager
def _dual_schedule_builder() -> Iterator[Callable[..., tuple[torch.Tensor, torch.Tensor]]]:
    vendor_root = Path(__file__).resolve().parents[1] / "h3_engine" / "vendor_wangp_h3"
    top_level = ("models", "shared")
    saved_modules = {
        name: module
        for name, module in sys.modules.items()
        if name in top_level or name.startswith(tuple(f"{package}." for package in top_level))
    }
    for name in saved_modules:
        sys.modules.pop(name, None)
    sys.path.insert(0, str(vendor_root))
    try:
        pipeline = importlib.import_module("models.minimax_h3.pipeline")
        yield pipeline.build_dual_schedule
    finally:
        try:
            sys.path.remove(str(vendor_root))
        except ValueError:
            pass
        for name in tuple(sys.modules):
            if name in top_level or name.startswith(tuple(f"{package}." for package in top_level)):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


def _write_fake_turbo_header(
    path: Path,
    *,
    prefix: str = "",
    metadata: dict[str, str] | None = None,
) -> Path:
    payload: dict[str, object] = {
        "__metadata__": dict(turbo_lora._REQUIRED_METADATA if metadata is None else metadata)
    }
    for key, shape in turbo_lora._EXPECTED_TENSOR_SHAPES.items():
        payload[prefix + key] = {
            "dtype": "BF16",
            "shape": list(shape),
            "data_offsets": [0, 0],
        }
    header = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header)
    return path


def _write_fake_lightx2v_header(
    path: Path,
    *,
    prefix: str = "diffusion_model.",
    baked_scale: str = "0.125",
) -> Path:
    payload: dict[str, object] = {
        "__metadata__": {
            "converted_layout": "comfyui_minimax_h3",
            "floating_dtype": "bfloat16",
            "ss_network_dim": "Dynamic",
            "ss_network_alpha": "Dynamic",
            "baked_scale": baked_scale,
        }
    }
    for index, (base, (input_size, output_size)) in enumerate(
        turbo_lora._EXPECTED_BACKBONE_IO_SHAPES.items()
    ):
        rank = index % 5 + 1
        payload[prefix + base + ".lora_A.weight"] = {
            "dtype": "BF16",
            "shape": [rank, input_size],
            "data_offsets": [0, 0],
        }
        payload[prefix + base + ".lora_B.weight"] = {
            "dtype": "BF16",
            "shape": [output_size, rank],
            "data_offsets": [0, 0],
        }
    header = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header)
    return path


def test_four_and_eight_step_dual_schedules_are_exact_and_monotonic():
    with _dual_schedule_builder() as build_dual_schedule:
        video, audio = build_dual_schedule(4, 12.0, 3.0)
        assert video.tolist() == pytest.approx([1.0, 36 / 37, 12 / 13, 4 / 5, 0.0])
        assert audio.tolist() == pytest.approx([1.0, 0.9, 0.75, 0.5, 0.0])
        video_8, audio_8 = build_dual_schedule(8, 12.0, 3.0)
        assert torch.all(video_8[:-1] > video_8[1:])
        assert torch.all(audio_8[:-1] > audio_8[1:])
        assert (video_8[0], video_8[-1], audio_8[0], audio_8[-1]) == (1, 0, 1, 0)


@pytest.mark.parametrize("steps,video_shift,audio_shift", [(0, 12, 3), (4, 0, 3), (4, 12, float("nan"))])
def test_dual_schedule_rejects_invalid_inputs(steps, video_shift, audio_shift):
    with _dual_schedule_builder() as build_dual_schedule:
        with pytest.raises(ValueError):
            build_dual_schedule(steps, video_shift, audio_shift)


def test_bundled_pruned_time_grid_is_pinned():
    path = Path(__file__).resolve().parents[1] / "h3_engine" / "assets" / "h3_silu_temb_grid.safetensors"
    assert sha256_file(path) == TURBO_GRID_SHA256
    assert tuple(_load_grid(path).shape) == TURBO_GRID_SHAPE


def test_legacy_constants_remain_pinned_to_ckpt500():
    assert TURBO_LORA_FILENAME == TURBO_LORA_CKPT500_SPEC.filename
    assert TURBO_LORA_SIZE == TURBO_LORA_CKPT500_SPEC.size
    assert TURBO_LORA_SHA256 == TURBO_LORA_CKPT500_SPEC.sha256


def test_ema_ckpt850_file_identity_is_pinned_to_the_lfs_object():
    assert TURBO_LORA_CKPT850_EMA_SPEC.filename == "minimax_h3_turbo_4step_ema_ckpt850.safetensors"
    assert TURBO_LORA_CKPT850_EMA_SPEC.size == 779_849_816
    assert TURBO_LORA_CKPT850_EMA_SPEC.sha256 == "5a6eeba171cf183020a4ad48774bb2968f29f8168afd6ec17a04987f3528b4ea"
    assert TURBO_LORA_CKPT850_EMA_SPEC.repository_commit == "7a44622816e16032cb0b6d044d8820da39a1dfdc"
    assert TURBO_LORA_CKPT850_EMA_SPEC.ema is True


def test_lightx2v_rank21_file_identity_is_pinned_to_the_lfs_object():
    assert TURBO_LORA_LIGHTX2V_RANK21_SPEC.size == 314_878_200
    assert TURBO_LORA_LIGHTX2V_RANK21_SPEC.sha256 == (
        "3a069f26fbc33f377a60dc72dd9e15f2aa42aa1d1b44915fded835716672dd36"
    )
    assert TURBO_LORA_LIGHTX2V_RANK21_SPEC.repository_commit == (
        "d5bc686ca41f22f03d26c707fffeab1d6c9ffa34"
    )
    assert TURBO_LORA_LIGHTX2V_RANK21_SPEC.recommended_strength == 0.75
    assert TURBO_LORA_LIGHTX2V_RANK21_SPEC.baked_scale == "0.125"


def test_lightx2v_ref_rank20_file_identity_is_pinned_to_the_lfs_object():
    assert TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC.filename == (
        "minimax_h3_ref2v_lightx2v_turbo_4step_v0.1_resized_avg_rank_20_bf16.safetensors"
    )
    assert TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC.size == 306_731_560
    assert TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC.sha256 == (
        "9ea3bd3a6aac22994153e294cf1ecab0a8766fc0f8d056ace645a01d1a6a4daf"
    )
    assert TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC.repository_commit == (
        "7167edf89070b17177befb072f540ab368dfb91a"
    )
    assert TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC.recommended_strength == 0.75
    assert TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC.baked_scale == "0.0625"


def test_sampling_presets_choose_a_conservative_quality_adapter():
    assert select_turbo_lora_spec("standard") is None
    assert select_turbo_lora_spec("turbo_quality") is TURBO_LORA_CKPT500_SPEC
    assert select_turbo_lora_spec("turbo_fast") is TURBO_LORA_CKPT850_EMA_SPEC
    assert select_turbo_lora_spec("turbo_quality", preferred="ckpt850_t8") is TURBO_LORA_CKPT850_T8_SPEC
    assert select_turbo_lora_spec("turbo_fast", preferred="lightx2v_rank21") is TURBO_LORA_LIGHTX2V_RANK21_SPEC
    assert (
        select_turbo_lora_spec("turbo_fast", preferred="lightx2v_ref_rank20")
        is TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC
    )
    with pytest.raises(ValueError, match="Unknown MiniMax H3 sampling preset"):
        select_turbo_lora_spec("turbo_unknown")


def test_prefixed_checkpoint_inspection_uses_normalized_tensor_keys(tmp_path: Path):
    path = _write_fake_turbo_header(tmp_path / "prefixed.safetensors", prefix="diffusion_model.")
    inspection = inspect_turbo_lora(path)
    assert inspection.tensor_count == 518
    assert inspection.pair_count == 259
    assert inspection.adaln_pair_count == 51
    assert inspection.key_prefix == "diffusion_model."


def test_ema_ckpt850_accepts_the_exact_minimal_upstream_metadata(tmp_path: Path):
    path = _write_fake_turbo_header(
        tmp_path / "ema-minimal.safetensors",
        metadata={
            "application": "W_eff = W + lora_B @ lora_A",
            "base_model": "MiniMax-H3",
        },
    )
    spec = replace(
        TURBO_LORA_CKPT850_EMA_SPEC,
        size=path.stat().st_size,
        sha256=sha256_file(path),
    )
    inspection = validate_turbo_lora(path, spec=spec)
    assert inspection.spec == spec


def test_lightx2v_dynamic_rank_structure_and_metadata_are_validated(tmp_path: Path):
    path = _write_fake_lightx2v_header(tmp_path / "lightx2v.safetensors")
    spec = replace(
        TURBO_LORA_LIGHTX2V_RANK21_SPEC,
        size=path.stat().st_size,
        sha256=sha256_file(path),
    )
    inspection = validate_turbo_lora(path, spec=spec)
    assert inspection.spec == spec
    assert inspection.tensor_count == 416
    assert inspection.pair_count == 208
    assert inspection.adaln_pair_count == 0


def test_lightx2v_ref_rank20_uses_its_pinned_baked_scale(tmp_path: Path):
    path = _write_fake_lightx2v_header(
        tmp_path / "lightx2v-ref.safetensors",
        baked_scale="0.0625",
    )
    spec = replace(
        TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC,
        size=path.stat().st_size,
        sha256=sha256_file(path),
    )

    inspection = validate_turbo_lora(path, spec=spec)

    assert inspection.spec == spec
    wrong_scale = replace(spec, baked_scale="0.125")
    with pytest.raises(ValueError, match="baked_scale"):
        validate_turbo_lora(path, spec=wrong_scale)


def test_non_ema_specs_still_require_sampler_and_dtype_metadata(tmp_path: Path):
    path = _write_fake_turbo_header(
        tmp_path / "non-ema-minimal.safetensors",
        metadata={
            "application": "W_eff = W + lora_B @ lora_A",
            "base_model": "MiniMax-H3",
        },
    )
    spec = TurboLoraSpec(
        key="strict-test",
        filename=path.name,
        workspace_relative_path=path.name,
        size=path.stat().st_size,
        sha256=sha256_file(path),
    )
    with pytest.raises(ValueError, match="sampler_steps"):
        validate_turbo_lora(path, spec=spec)


def test_validation_is_cached_by_file_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = _write_fake_turbo_header(tmp_path / "cached.safetensors", prefix="diffusion_model.")
    spec = TurboLoraSpec(
        key="test",
        filename=path.name,
        workspace_relative_path=path.name,
        size=path.stat().st_size,
        sha256=sha256_file(path),
    )
    original_sha256_file = turbo_lora.sha256_file
    calls: list[Path] = []

    def counted_sha256_file(candidate: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
        calls.append(candidate)
        return original_sha256_file(candidate, chunk_size)

    clear_turbo_lora_validation_cache()
    monkeypatch.setattr(turbo_lora, "sha256_file", counted_sha256_file)
    first = validate_turbo_lora(path, spec=spec)
    second = validate_turbo_lora(path, spec=spec)
    assert first.spec is spec
    assert second.sha256 == spec.sha256
    assert len(calls) == 1

    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    validate_turbo_lora(path, spec=spec)
    assert len(calls) == 2


def test_backbone_preprocessor_removes_only_adaln_pairs():
    state = {
        "diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight": torch.zeros(1, 1),
        "diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight": torch.zeros(1, 1),
        "diffusion_model.blocks.0.attn.out_proj.lora_A.weight": torch.zeros(1, 1),
        "diffusion_model.blocks.0.attn.out_proj.lora_B.weight": torch.zeros(1, 1),
    }
    filtered = _backbone_only(state)
    assert set(filtered) == {
        "blocks.0.attn.out_proj.lora_A.weight",
        "blocks.0.attn.out_proj.lora_B.weight",
    }


def test_pruned_install_reads_prefixed_adaln_tensors(monkeypatch: pytest.MonkeyPatch):
    class AdaLN(nn.Module):
        def __init__(self):
            super().__init__()
            self.apply_silu = False
            self.modalities = 1
            self.expand = 2
            self.hidden = 2
            self.linear = nn.Linear(3, 4, bias=False)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.adaln_proj = AdaLN()

    class Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_adaln_curves = True
            self.blocks = nn.ModuleList([Block()])

        def _time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
            return timesteps

    tensors = {
        "diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight": torch.ones(1, 3),
        "diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight": torch.ones(4, 1),
    }

    class FakeSafeOpen:
        def __init__(self):
            self.requested: list[str] = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def keys(self):
            return tensors.keys()

        def get_tensor(self, key: str):
            self.requested.append(key)
            return tensors[key]

    handle = FakeSafeOpen()
    inspection = TurboLoraInspection(Path("turbo.safetensors"), 1, 2, 1, 1, {})
    monkeypatch.setattr(turbo_lora, "inspect_turbo_lora", lambda path: inspection)
    monkeypatch.setattr(turbo_lora, "_load_grid", lambda path=None: torch.zeros(2, 3))
    monkeypatch.setattr(turbo_lora, "safe_open", lambda *args, **kwargs: handle)
    monkeypatch.setattr(turbo_lora, "TURBO_LORA_ADALN_PAIR_COUNT", 1)

    transformer = Transformer()
    install = install_turbo_lora_adapters(transformer, Path("turbo.safetensors"))
    assert isinstance(transformer.blocks[0].adaln_proj, _TurboAdalnProj)
    assert handle.requested == list(tensors)
    assert install.adaln_pairs == 1
    assert install.preprocess_state_dict is _backbone_only


def test_pruned_install_accepts_backbone_only_dynamic_rank_adapter(monkeypatch: pytest.MonkeyPatch):
    class Transformer(nn.Module):
        use_adaln_curves = True

    inspection = TurboLoraInspection(Path("lightx2v.safetensors"), 1, 416, 208, 0, {})
    monkeypatch.setattr(turbo_lora, "inspect_turbo_lora", lambda path: inspection)

    install = install_turbo_lora_adapters(Transformer(), Path("lightx2v.safetensors"), strength=0.75)
    assert install.pruned is True
    assert install.adapter_pairs == 208
    assert install.backbone_pairs == 208
    assert install.adaln_pairs == 0
    assert install.preprocess_state_dict is turbo_lora._normalize_state_dict_keys


def test_full_model_lightx2v_still_reports_mergeable_backbone(monkeypatch: pytest.MonkeyPatch):
    class Transformer(nn.Module):
        use_adaln_curves = False

    inspection = TurboLoraInspection(Path("lightx2v.safetensors"), 1, 416, 208, 0, {})
    monkeypatch.setattr(turbo_lora, "inspect_turbo_lora", lambda path: inspection)

    install = install_turbo_lora_adapters(Transformer(), Path("lightx2v.safetensors"), strength=0.75)

    assert install.pruned is False
    assert install.adapter_pairs == 208
    assert install.backbone_pairs == 208
    assert install.adaln_pairs == 0
    assert install.preprocess_state_dict is turbo_lora._normalize_state_dict_keys


def test_full_model_unpruned_adapter_keeps_adaln_pairs_for_mmgp(monkeypatch: pytest.MonkeyPatch):
    class Transformer(nn.Module):
        use_adaln_curves = False

    inspection = TurboLoraInspection(Path("turbo.safetensors"), 1, 518, 259, 51, {})
    monkeypatch.setattr(turbo_lora, "inspect_turbo_lora", lambda path: inspection)

    install = install_turbo_lora_adapters(Transformer(), Path("turbo.safetensors"))

    assert install.backbone_pairs == 208
    assert install.adaln_pairs == 51


def test_mixed_quantized_and_bfloat16_merge_matches_comfy_layout_and_caches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    pytest.importorskip("comfy_kitchen")
    from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout
    from h3_engine.vendor_wangp_h3.shared.qtypes import int8_convrot

    base_name = "blocks.0.attn.qkv_proj"
    float_base_name = "token_refiner.proj"
    raw_a = "diffusion_model." + base_name + ".lora_A.weight"
    raw_b = "diffusion_model." + base_name + ".lora_B.weight"
    float_raw_a = "diffusion_model." + float_base_name + ".lora_A.weight"
    float_raw_b = "diffusion_model." + float_base_name + ".lora_B.weight"
    lora_a = torch.tensor([[1.0, -0.5, 0.25, 0.75], [-0.25, 0.5, 1.0, -1.0]], dtype=torch.bfloat16)
    lora_b = torch.tensor([[0.5, 0.25], [1.0, -0.5], [-0.75, 0.5]], dtype=torch.bfloat16)
    float_lora_a = torch.tensor([[0.25, -0.5, 1.0, 0.75], [1.0, 0.5, -0.25, 0.5]], dtype=torch.bfloat16)
    float_lora_b = torch.tensor([[0.5, -0.25], [0.75, 1.0], [-1.0, 0.5]], dtype=torch.bfloat16)
    tensors = {
        raw_a: lora_a,
        raw_b: lora_b,
        float_raw_a: float_lora_a,
        float_raw_b: float_lora_b,
    }

    class FakeSlice:
        def __init__(self, tensor):
            self.tensor = tensor

        def get_shape(self):
            return self.tensor.shape

    class FakeSafeOpen:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def keys(self):
            return tensors.keys()

        def get_slice(self, key):
            return FakeSlice(tensors[key])

        def get_tensor(self, key):
            return tensors[key]

    logical_base = torch.tensor(
        [[0.25, -0.5, 0.75, 1.0], [-1.0, 0.5, 0.25, -0.75], [0.75, 0.25, -0.5, 1.0]],
        dtype=torch.bfloat16,
    )
    qdata, params = TensorWiseINT8Layout.quantize(
        logical_base,
        stochastic_rounding=7,
        is_weight=True,
        per_channel=True,
        convrot=True,
        convrot_groupsize=4,
    )
    qweight = int8_convrot.Int8ConvRotWeightTensor.create(
        int8_convrot._QINT8_CONVROT_QTYPE,
        0,
        logical_base.shape,
        logical_base.stride(),
        qdata,
        params.scale.to(torch.float32),
        compute_dtype=torch.bfloat16,
    )
    linear = int8_convrot.QLinearInt8ConvRot(
        4,
        3,
        bias=False,
        dtype=torch.bfloat16,
        weights=int8_convrot._QINT8_CONVROT_QTYPE,
        activations=None,
        optimizer=None,
        quantize_input=True,
    )
    linear.weight = nn.Parameter(qweight, requires_grad=False)
    linear._convrot_group_size = 4
    float_linear = nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
    float_linear.weight = nn.Parameter(
        torch.tensor(
            [[0.5, -0.25, 0.75, 1.0], [-1.0, 0.25, 0.5, -0.5], [0.75, 1.0, -0.25, 0.5]],
            dtype=torch.bfloat16,
        ),
        requires_grad=False,
    )

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = linear

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = Attention()

    class Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([Block()])
            self.token_refiner = nn.Module()
            self.token_refiner.proj = float_linear

    transformer = Transformer()
    lora_path = tmp_path / "lightx2v.safetensors"
    lora_path.write_bytes(b"synthetic")
    monkeypatch.setattr(turbo_lora, "safe_open", lambda *args, **kwargs: FakeSafeOpen())
    monkeypatch.setattr(turbo_lora, "_quantized_merge_device", lambda: torch.device("cpu"))

    logical_before = linear.qweight.dequantize_logical(4, dtype=torch.float32)
    expected_logical = logical_before + 0.75 * torch.mm(lora_b.float(), lora_a.float())
    expected_data, expected_params = TensorWiseINT8Layout.quantize(
        expected_logical.contiguous(),
        stochastic_rounding=_comfy_string_to_seed("diffusion_model." + base_name),
        is_weight=True,
        per_channel=True,
        convrot=True,
        convrot_groupsize=4,
    )
    expected_float = (
        float_linear.weight.detach().float()
        + 0.75 * torch.mm(float_lora_b.float(), float_lora_a.float())
    ).to(torch.bfloat16)

    first = merge_turbo_lora_into_int8_convrot(
        transformer,
        lora_path,
        strength=0.75,
        expected_pairs=2,
    )
    second = merge_turbo_lora_into_int8_convrot(
        transformer,
        lora_path,
        strength=0.75,
        expected_pairs=2,
    )

    assert first.applied is True
    assert first.merged_pairs == 2
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert torch.equal(linear.qweight._data, expected_data)
    assert torch.equal(linear.qweight._scale, expected_params.scale.to(torch.float32))
    assert torch.equal(float_linear.weight, expected_float)
    assert float_linear.weight.dtype == torch.bfloat16
    assert not hasattr(linear, "_mm_lora_data")
    with pytest.raises(RuntimeError, match="different merged Turbo LoRA"):
        merge_turbo_lora_into_int8_convrot(
            transformer,
            lora_path,
            strength=0.5,
            expected_pairs=2,
        )


def test_static_merge_uses_comfy_temporary_weight_dtypes():
    assert turbo_lora._comfy_lora_compute_dtype(torch.device("cuda")) == torch.float16
    assert turbo_lora._comfy_lora_compute_dtype(torch.device("cpu")) == torch.float32


def test_pruned_adaln_runtime_delta_matches_explicit_lora_math():
    class Base(nn.Module):
        def __init__(self):
            super().__init__()
            self.apply_silu = False
            self.modalities = 1
            self.expand = 2
            self.hidden = 2
            self.linear = nn.Linear(3, 4, bias=False)
            nn.init.zeros_(self.linear.weight)

    state = _TurboTimeState(torch.zeros(2, 3))
    state.current = torch.tensor([[1.0, 2.0, 3.0]])
    lora_a = torch.tensor([[1.0, 0.0, -1.0]])
    lora_b = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    module = _TurboAdalnProj(Base(), lora_a, lora_b, state, 0.5)
    result = torch.cat(module(torch.zeros(1, 3)), dim=-1)
    hidden = state.current @ lora_a.T
    expected = 0.5 * hidden @ lora_b.T
    assert torch.equal(result, expected)
