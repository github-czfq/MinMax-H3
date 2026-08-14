from __future__ import annotations

import hashlib
import math
import os
import time
import types
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from .safetensors_header import read_safetensors_header


@dataclass(frozen=True)
class TurboLoraSpec:
    key: str
    filename: str
    workspace_relative_path: str
    size: int
    sha256: str
    repository_commit: str | None = None
    source_sha256: str | None = None
    ema: bool = False
    quality_warning: str | None = None
    allow_minimal_metadata: bool = False
    validation_profile: str = "fixed_adaln"
    recommended_strength: float = 0.85
    baked_scale: str | None = None


TURBO_LORA_CKPT500_SPEC = TurboLoraSpec(
    key="ckpt500",
    filename="minimax_h3_turbo_4step_ckpt500.safetensors",
    workspace_relative_path="data/models/loras/minimax_h3_turbo_4step_ckpt500.safetensors",
    size=779_849_872,
    sha256="82d0acff583b04ad9a4238a7440b584b56094bfb7c4fdb2981f67c7a4784b62d",
    repository_commit="c842a8f9a4043d7a8d0c0b495e20417fa10e5d62",
)
TURBO_LORA_CKPT850_EMA_SPEC = TurboLoraSpec(
    key="ckpt850_ema",
    filename="minimax_h3_turbo_4step_ema_ckpt850.safetensors",
    workspace_relative_path="data/models/loras/minimax_h3_turbo_4step_ema_ckpt850.safetensors",
    size=779_849_816,
    sha256="5a6eeba171cf183020a4ad48774bb2968f29f8168afd6ec17a04987f3528b4ea",
    repository_commit="7a44622816e16032cb0b6d044d8820da39a1dfdc",
    ema=True,
    allow_minimal_metadata=True,
)
TURBO_LORA_CKPT850_T8_SPEC = TurboLoraSpec(
    key="ckpt850_t8",
    filename="minimax_h3_turbo_4step_ckpt850_T8_comfyui.safetensors",
    workspace_relative_path="minimax_h3_turbo_4step_ckpt850_T8_comfyui.safetensors",
    size=779_858_904,
    sha256="f99fd07f78b3c62ad40d46252bc7caed5ea5fff78460d7014a949c2bfba766c4",
    source_sha256="86c912dd81b87b57eb7433eb95320908e12a7e35964356c1db12a13f13b7219f",
    quality_warning=(
        "The non-EMA ckpt850 fallback can over-sharpen skin and introduce high-frequency grain. "
        "Use the EMA ckpt850 checkpoint when available."
    ),
)
TURBO_LORA_LIGHTX2V_RANK21_SPEC = TurboLoraSpec(
    key="lightx2v_rank21",
    filename="minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy_resized_avg_rank_21_bf16.safetensors",
    workspace_relative_path=(
        "data/models/loras/"
        "minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy_resized_avg_rank_21_bf16.safetensors"
    ),
    size=314_878_200,
    sha256="3a069f26fbc33f377a60dc72dd9e15f2aa42aa1d1b44915fded835716672dd36",
    repository_commit="d5bc686ca41f22f03d26c707fffeab1d6c9ffa34",
    quality_warning=(
        "The LightX2V v0.1 preview was trained for FL2VA. Ref2VA use is limited "
        "to the explicitly selected ComfyUI compatibility path with the full Ref2VA checkpoint. "
        "The source notes that alpha and optimal settings remain under evaluation."
    ),
    validation_profile="lightx2v_dynamic",
    recommended_strength=0.75,
    baked_scale="0.125",
)
TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC = TurboLoraSpec(
    key="lightx2v_ref_rank20",
    filename="minimax_h3_ref2v_lightx2v_turbo_4step_v0.1_resized_avg_rank_20_bf16.safetensors",
    workspace_relative_path=(
        "data/models/loras/"
        "minimax_h3_ref2v_lightx2v_turbo_4step_v0.1_resized_avg_rank_20_bf16.safetensors"
    ),
    size=306_731_560,
    sha256="9ea3bd3a6aac22994153e294cf1ecab0a8766fc0f8d056ace645a01d1a6a4daf",
    repository_commit="7167edf89070b17177befb072f540ab368dfb91a",
    quality_warning=(
        "The LightX2V v0.1 rank-20 adapter is dedicated to the Ref2VA compatibility path. "
        "Do not use it with FL2VA or the native execution policy."
    ),
    validation_profile="lightx2v_dynamic",
    recommended_strength=0.75,
    baked_scale="0.0625",
)
TURBO_LORA_SPECS = (
    TURBO_LORA_CKPT500_SPEC,
    TURBO_LORA_CKPT850_EMA_SPEC,
    TURBO_LORA_CKPT850_T8_SPEC,
    TURBO_LORA_LIGHTX2V_RANK21_SPEC,
    TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC,
)
TURBO_LORA_SPEC_BY_KEY = {spec.key: spec for spec in TURBO_LORA_SPECS}
TURBO_LORA_SPEC_BY_FILENAME = {spec.filename.casefold(): spec for spec in TURBO_LORA_SPECS}

# Backwards-compatible aliases remain pinned to the previously shipped ckpt500.
TURBO_LORA_FILENAME = TURBO_LORA_CKPT500_SPEC.filename
TURBO_LORA_SIZE = TURBO_LORA_CKPT500_SPEC.size
TURBO_LORA_SHA256 = TURBO_LORA_CKPT500_SPEC.sha256
TURBO_LORA_REPOSITORY_COMMIT = TURBO_LORA_CKPT500_SPEC.repository_commit
TURBO_LORA_TENSOR_COUNT = 518
TURBO_LORA_PAIR_COUNT = 259
TURBO_LORA_ADALN_PAIR_COUNT = 51
TURBO_GRID_SHA256 = "30eb3c2cc7fb6b470d9717ff840d359313ac27cd64b705e32da1baa10f72d6a8"
TURBO_GRID_SHAPE = (1025, 2688)

_ADALN_MARKER = ".adaln_proj.linear."
_LORA_A_SUFFIX = ".lora_A.weight"
_LORA_B_SUFFIX = ".lora_B.weight"
_KEY_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")
_REQUIRED_METADATA = {
    "base_model": "MiniMax-H3",
    "sampler_steps": "4",
    "dtype": "bfloat16",
    "application": "W_eff = W + lora_B @ lora_A",
}


def _expected_tensor_shapes() -> dict[str, tuple[int, ...]]:
    main_shapes = {
        "adaln_proj.linear": ((16, 2688), (96768, 16)),
        "attn.qkv_proj": ((64, 5376), (21504, 64)),
        "attn.out_proj": ((64, 7168), (5376, 64)),
        "mlp.fc1": ((64, 5376), (28672, 64)),
        "mlp.fc2": ((64, 14336), (5376, 64)),
    }
    tensors: dict[str, tuple[int, ...]] = {}
    for block in range(50):
        for module, (shape_a, shape_b) in main_shapes.items():
            base = f"blocks.{block}.{module}"
            tensors[base + _LORA_A_SUFFIX] = shape_a
            tensors[base + _LORA_B_SUFFIX] = shape_b
    for block in range(2):
        for module, (shape_a, shape_b) in main_shapes.items():
            if module == "adaln_proj.linear":
                continue
            base = f"token_refiner.blocks.{block}.{module}"
            tensors[base + _LORA_A_SUFFIX] = shape_a
            tensors[base + _LORA_B_SUFFIX] = shape_b
    final = "final_layer.adaln_proj.linear"
    tensors[final + _LORA_A_SUFFIX] = (16, 2688)
    tensors[final + _LORA_B_SUFFIX] = (10752, 16)
    return tensors


def _expected_backbone_io_shapes() -> dict[str, tuple[int, int]]:
    modules = {
        "attn.qkv_proj": (5376, 21504),
        "attn.out_proj": (7168, 5376),
        "mlp.fc1": (5376, 28672),
        "mlp.fc2": (14336, 5376),
    }
    result: dict[str, tuple[int, int]] = {}
    for block in range(50):
        for module, (input_size, output_size) in modules.items():
            result[f"blocks.{block}.{module}"] = (input_size, output_size)
    for block in range(2):
        for module, (input_size, output_size) in modules.items():
            result[f"token_refiner.blocks.{block}.{module}"] = (input_size, output_size)
    return result


_EXPECTED_TENSOR_SHAPES = _expected_tensor_shapes()
_EXPECTED_BACKBONE_IO_SHAPES = _expected_backbone_io_shapes()


@dataclass(frozen=True)
class TurboLoraInspection:
    path: Path
    size: int
    tensor_count: int
    pair_count: int
    adaln_pair_count: int
    metadata: dict[str, str]
    spec: TurboLoraSpec | None = None
    sha256: str | None = None
    key_prefix: str = ""


@dataclass(frozen=True)
class TurboLoraInstall:
    pruned: bool
    adapter_pairs: int
    backbone_pairs: int
    adaln_pairs: int
    preprocess_state_dict: Callable[[Mapping[str, torch.Tensor]], dict[str, torch.Tensor]] | None


@dataclass(frozen=True)
class TurboLoraQuantizedMerge:
    applied: bool
    merged_pairs: int
    expected_pairs: int
    cache_key: tuple[object, ...]
    cache_hit: bool = False
    device: str | None = None
    seconds: float = 0.0
    reason: str | None = None


@dataclass(frozen=True)
class _TurboLoraFileState:
    path: Path
    size: int
    modified_ns: int
    changed_ns: int
    device: int
    inode: int


@dataclass(frozen=True)
class _TurboLoraTensor:
    raw_key: str
    key: str
    dtype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class _TurboLoraCacheEntry:
    inspection: TurboLoraInspection
    tensors: tuple[_TurboLoraTensor, ...]


@dataclass(frozen=True)
class _TurboLoraMergeTarget:
    base: str
    module: nn.Module
    weight: torch.Tensor
    kind: str
    group_size: int
    raw_a: str
    raw_b: str
    raw_alpha: str | None


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def select_turbo_lora_spec(
    sampling_preset: str,
    *,
    preferred: str | None = None,
) -> TurboLoraSpec | None:
    preset = str(getattr(sampling_preset, "value", sampling_preset)).strip().casefold()
    if preset == "standard":
        return None
    if preset not in {"turbo_fast", "turbo_quality"}:
        raise ValueError(f"Unknown MiniMax H3 sampling preset: {sampling_preset}")
    key = preferred or ("ckpt850_ema" if preset == "turbo_fast" else "ckpt500")
    try:
        return TURBO_LORA_SPEC_BY_KEY[key]
    except KeyError as error:
        raise ValueError(f"Unknown MiniMax H3 Turbo LoRA variant: {key}") from error


def _capture_file_state(path: Path) -> _TurboLoraFileState:
    resolved = path.expanduser().resolve()
    stat = resolved.stat()
    return _TurboLoraFileState(
        path=resolved,
        size=stat.st_size,
        modified_ns=stat.st_mtime_ns,
        changed_ns=stat.st_ctime_ns,
        device=stat.st_dev,
        inode=stat.st_ino,
    )


def _assert_file_state(state: _TurboLoraFileState) -> None:
    current = _capture_file_state(state.path)
    if current != state:
        raise ValueError(f"Turbo LoRA changed while it was being inspected: {state.path}")


def _key_prefix(key: str) -> str:
    for prefix in _KEY_PREFIXES:
        if key.startswith(prefix):
            return prefix
    return ""


def _normalized_key(key: str) -> str:
    prefix = _key_prefix(key)
    return key[len(prefix) :] if prefix else key


def _raw_key_by_normalized_key(keys: Iterable[str]) -> dict[str, str]:
    normalized: dict[str, str] = {}
    for raw_key in keys:
        raw_key = str(raw_key)
        key = _normalized_key(raw_key)
        previous = normalized.get(key)
        if previous is not None and previous != raw_key:
            raise ValueError(f"Turbo LoRA contains colliding prefixed keys: {previous}, {raw_key}")
        normalized[key] = raw_key
    return normalized


def _comfy_string_to_seed(data: str) -> int:
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= ord(byte)
        for _ in range(8):
            crc = (crc >> 1) ^ 0xEDB88320 if crc & 1 else crc >> 1
    return crc ^ 0xFFFFFFFF


def _quantized_merge_cache_key(path: Path, strength: float) -> tuple[object, ...]:
    resolved = path.expanduser().resolve()
    stat = resolved.stat()
    return (str(resolved).casefold(), stat.st_size, stat.st_mtime_ns, float(strength))


def _quantized_merge_device() -> torch.device:
    requested = str(os.environ.get("H3_LORA_MERGE_DEVICE") or "").strip()
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _comfy_lora_compute_dtype(device: torch.device) -> torch.dtype:
    # ComfyUI uses FP16 temporary model weights on CUDA and FP32 on CPU.
    return torch.float16 if device.type == "cuda" else torch.float32


def _comfy_lora_delta(
    handle: object,
    target: _TurboLoraMergeTarget,
    *,
    device: torch.device,
    output_dtype: torch.dtype,
    strength: float,
) -> torch.Tensor:
    lora_a = handle.get_tensor(target.raw_a).to(device=device, dtype=torch.float32)
    lora_b = handle.get_tensor(target.raw_b).to(device=device, dtype=torch.float32)
    alpha = 1.0
    if target.raw_alpha is not None:
        alpha = float(handle.get_tensor(target.raw_alpha).item()) / int(lora_a.shape[0])
    delta = torch.mm(lora_b, lora_a)
    return ((float(strength) * alpha) * delta).to(dtype=output_dtype)


def merge_turbo_lora_into_int8_convrot(
    transformer: nn.Module,
    lora_path: Path,
    *,
    strength: float,
    expected_pairs: int,
) -> TurboLoraQuantizedMerge:
    """Merge backbone LoRA weights before MMGP profiles the transformer."""
    cache_key = _quantized_merge_cache_key(lora_path, strength)
    cached = getattr(transformer, "_h3_quantized_lora_merge", None)
    if isinstance(cached, TurboLoraQuantizedMerge):
        if cached.cache_key != cache_key:
            raise RuntimeError("The transformer already contains a different merged Turbo LoRA; reload the base model")
        return replace(cached, cache_hit=True)

    modules = dict(transformer.named_modules())
    with safe_open(str(lora_path), framework="pt", device="cpu") as handle:
        raw_keys = _raw_key_by_normalized_key(tuple(handle.keys()))
        bases_a = {
            key[: -len(_LORA_A_SUFFIX)]
            for key in raw_keys
            if key.endswith(_LORA_A_SUFFIX) and _ADALN_MARKER not in key
        }
        bases_b = {
            key[: -len(_LORA_B_SUFFIX)]
            for key in raw_keys
            if key.endswith(_LORA_B_SUFFIX) and _ADALN_MARKER not in key
        }
        if bases_a != bases_b:
            missing_a = sorted(bases_b - bases_a)
            missing_b = sorted(bases_a - bases_b)
            raise ValueError(f"Turbo LoRA backbone pairs are incomplete; missing A={missing_a[:3]}, missing B={missing_b[:3]}")
        bases = sorted(bases_a)
        if len(bases) != int(expected_pairs):
            raise ValueError(f"Turbo LoRA exposes {len(bases)} backbone pairs; expected {expected_pairs}")

        targets: list[_TurboLoraMergeTarget] = []
        unsupported: list[str] = []
        for base in bases:
            module = modules.get(base)
            if module is None:
                unsupported.append(f"{base}:module_missing")
                continue
            try:
                qweight = module.qweight
            except Exception:
                qweight = None
            float_weight = getattr(module, "weight", None)
            group_size = int(getattr(module, "_convrot_group_size", 0) or 0)
            data = getattr(qweight, "_data", None)
            scale = getattr(qweight, "_scale", None)
            quantized = (
                qweight is not None
                and group_size > 0
                and callable(getattr(qweight, "dequantize_logical", None))
                and callable(getattr(qweight, "requantize_logical", None))
                and torch.is_tensor(data)
                and data.dtype == torch.int8
                and torch.is_tensor(scale)
            )
            floating = (
                isinstance(module, nn.Linear)
                and torch.is_tensor(float_weight)
                and bool(float_weight.dtype.is_floating_point)
            )
            if quantized:
                target_weight = qweight
                target_kind = "int8_convrot"
            elif floating:
                target_weight = float_weight
                target_kind = "floating"
                group_size = 0
            else:
                unsupported.append(f"{base}:unsupported_weight")
                continue
            raw_a = raw_keys[base + _LORA_A_SUFFIX]
            raw_b = raw_keys[base + _LORA_B_SUFFIX]
            raw_alpha = raw_keys.get(base + ".alpha")
            shape_a = tuple(handle.get_slice(raw_a).get_shape())
            shape_b = tuple(handle.get_slice(raw_b).get_shape())
            if len(shape_a) != 2 or len(shape_b) != 2 or shape_b[1] != shape_a[0]:
                raise ValueError(f"Turbo LoRA pair for {base} has invalid shapes {shape_a}/{shape_b}")
            if tuple(target_weight.shape) != (shape_b[0], shape_a[1]):
                raise ValueError(
                    f"Turbo LoRA pair for {base} does not match model weight "
                    f"{shape_a}/{shape_b} vs {tuple(target_weight.shape)}"
                )
            targets.append(
                _TurboLoraMergeTarget(
                    base=base,
                    module=module,
                    weight=target_weight,
                    kind=target_kind,
                    group_size=group_size,
                    raw_a=raw_a,
                    raw_b=raw_b,
                    raw_alpha=raw_alpha,
                )
            )

        if unsupported:
            return TurboLoraQuantizedMerge(
                applied=False,
                merged_pairs=0,
                expected_pairs=int(expected_pairs),
                cache_key=cache_key,
                reason="; ".join(unsupported[:4]),
            )

        device = _quantized_merge_device()
        compute_dtype = _comfy_lora_compute_dtype(device)
        started = time.perf_counter()
        int8_pairs = sum(target.kind == "int8_convrot" for target in targets)
        floating_pairs = len(targets) - int8_pairs
        print(
            f"Merging {len(targets)} Turbo LoRA pairs into model weights on {device} "
            f"({int8_pairs} INT8 ConvRot, {floating_pairs} floating)"
        )
        with torch.inference_mode():
            for index, target in enumerate(targets, start=1):
                if target.kind == "int8_convrot":
                    qweight = target.weight
                    original_device = qweight._data.device
                    working_weight = qweight.to(device=device)
                    logical_weight = working_weight.dequantize_logical(
                        target.group_size,
                        dtype=compute_dtype,
                    )
                    logical_weight.add_(
                        _comfy_lora_delta(
                            handle,
                            target,
                            device=device,
                            output_dtype=logical_weight.dtype,
                            strength=strength,
                        )
                    )
                    merged_weight = working_weight.requantize_logical(
                        logical_weight,
                        target.group_size,
                        stochastic_rounding=_comfy_string_to_seed("diffusion_model." + target.base),
                    ).to(device=original_device)
                    target.module.weight = nn.Parameter(merged_weight, requires_grad=False)
                    del working_weight, logical_weight, merged_weight
                else:
                    original_weight = target.weight
                    working_weight = original_weight.to(
                        device=device,
                        dtype=compute_dtype,
                        copy=True,
                    )
                    working_weight.add_(
                        _comfy_lora_delta(
                            handle,
                            target,
                            device=device,
                            output_dtype=working_weight.dtype,
                            strength=strength,
                        )
                    )
                    merged_weight = working_weight.to(
                        device=original_weight.device,
                        dtype=original_weight.dtype,
                    )
                    target.module.weight = nn.Parameter(merged_weight, requires_grad=False)
                    del working_weight, merged_weight
                if index % 16 == 0 or index == len(targets):
                    print(f"Merged Turbo LoRA weights: {index}/{len(targets)}")

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()

    report = TurboLoraQuantizedMerge(
        applied=True,
        merged_pairs=len(targets),
        expected_pairs=int(expected_pairs),
        cache_key=cache_key,
        device=str(device),
        seconds=time.perf_counter() - started,
    )
    transformer._h3_quantized_lora_merge = report
    return report


@lru_cache(maxsize=16)
def _inspect_turbo_lora_state(state: _TurboLoraFileState) -> _TurboLoraCacheEntry:
    _assert_file_state(state)
    header = read_safetensors_header(state.path)
    raw_keys = tuple(header.tensors)
    key_map = _raw_key_by_normalized_key(raw_keys)
    prefixes = {_key_prefix(key) for key in raw_keys}
    key_prefix = next(iter(prefixes)) if len(prefixes) == 1 else "<mixed>"
    tensors = tuple(
        _TurboLoraTensor(
            raw_key=raw_key,
            key=key,
            dtype=str(header.tensors[raw_key].get("dtype", "")),
            shape=tuple(int(item) for item in header.tensors[raw_key].get("shape", ())),
        )
        for key, raw_key in key_map.items()
    )
    keys = tuple(item.key for item in tensors)
    bases_a = {key[: -len(_LORA_A_SUFFIX)] for key in keys if key.endswith(_LORA_A_SUFFIX)}
    bases_b = {key[: -len(_LORA_B_SUFFIX)] for key in keys if key.endswith(_LORA_B_SUFFIX)}
    pairs = bases_a & bases_b
    adaln_pairs = {name for name in pairs if name.endswith(".adaln_proj.linear")}
    _assert_file_state(state)
    return _TurboLoraCacheEntry(
        inspection=TurboLoraInspection(
            path=state.path,
            size=state.size,
            tensor_count=len(keys),
            pair_count=len(pairs),
            adaln_pair_count=len(adaln_pairs),
            metadata=dict(header.metadata),
            key_prefix=key_prefix,
        ),
        tensors=tensors,
    )


def _copy_inspection(inspection: TurboLoraInspection) -> TurboLoraInspection:
    return replace(inspection, metadata=dict(inspection.metadata))


def inspect_turbo_lora(path: Path) -> TurboLoraInspection:
    entry = _inspect_turbo_lora_state(_capture_file_state(path))
    return _copy_inspection(entry.inspection)


@lru_cache(maxsize=16)
def _sha256_for_file_state(state: _TurboLoraFileState) -> str:
    _assert_file_state(state)
    digest = sha256_file(state.path)
    _assert_file_state(state)
    return digest


def _resolve_requested_spec(spec: TurboLoraSpec | str | None) -> TurboLoraSpec | None:
    if spec is None or isinstance(spec, TurboLoraSpec):
        return spec
    try:
        return TURBO_LORA_SPEC_BY_KEY[str(spec)]
    except KeyError as error:
        raise ValueError(f"Unknown MiniMax H3 Turbo LoRA variant: {spec}") from error


def _lightx2v_structure_errors(entry: _TurboLoraCacheEntry) -> list[str]:
    inspection = entry.inspection
    errors: list[str] = []
    if inspection.tensor_count != 416:
        errors.append(f"tensor count {inspection.tensor_count} != 416")
    if inspection.pair_count != 208:
        errors.append(f"adapter pair count {inspection.pair_count} != 208")
    if inspection.adaln_pair_count:
        errors.append(f"LightX2V adapter unexpectedly contains {inspection.adaln_pair_count} AdaLN pairs")
    if inspection.key_prefix == "<mixed>":
        errors.append("tensor keys use mixed model prefixes")

    actual = {tensor.key: tensor for tensor in entry.tensors}
    expected_keys = {
        f"{base}{suffix}"
        for base in _EXPECTED_BACKBONE_IO_SHAPES
        for suffix in (_LORA_A_SUFFIX, _LORA_B_SUFFIX)
    }
    missing = sorted(expected_keys - set(actual))
    unexpected = sorted(set(actual) - expected_keys)
    if missing:
        errors.append(f"missing tensor keys: {missing[:3]}")
    if unexpected:
        errors.append(f"unexpected tensor keys: {unexpected[:3]}")
    for base, (input_size, output_size) in _EXPECTED_BACKBONE_IO_SHAPES.items():
        tensor_a = actual.get(base + _LORA_A_SUFFIX)
        tensor_b = actual.get(base + _LORA_B_SUFFIX)
        if tensor_a is None or tensor_b is None:
            continue
        if tensor_a.dtype.upper() != "BF16" or tensor_b.dtype.upper() != "BF16":
            errors.append(f"{base} must use BF16 tensors")
            continue
        if len(tensor_a.shape) != 2 or len(tensor_b.shape) != 2:
            errors.append(f"{base} tensors must be matrices")
            continue
        rank = tensor_a.shape[0]
        if rank < 1 or rank > min(input_size, output_size) or tensor_b.shape[1] != rank:
            errors.append(f"{base} has an invalid dynamic rank: {tensor_a.shape}/{tensor_b.shape}")
        if tensor_a.shape[1] != input_size or tensor_b.shape[0] != output_size:
            errors.append(
                f"{base} has incompatible dimensions: {tensor_a.shape}/{tensor_b.shape}; "
                f"expected *x{input_size}/{output_size}x*"
            )
    return errors


def _structure_errors(entry: _TurboLoraCacheEntry, spec: TurboLoraSpec | None = None) -> list[str]:
    if spec is not None and spec.validation_profile == "lightx2v_dynamic":
        return _lightx2v_structure_errors(entry)
    inspection = entry.inspection
    errors: list[str] = []
    if inspection.tensor_count != TURBO_LORA_TENSOR_COUNT:
        errors.append(f"tensor count {inspection.tensor_count} != {TURBO_LORA_TENSOR_COUNT}")
    if inspection.pair_count != TURBO_LORA_PAIR_COUNT:
        errors.append(f"adapter pair count {inspection.pair_count} != {TURBO_LORA_PAIR_COUNT}")
    if inspection.adaln_pair_count != TURBO_LORA_ADALN_PAIR_COUNT:
        errors.append(f"AdaLN pair count {inspection.adaln_pair_count} != {TURBO_LORA_ADALN_PAIR_COUNT}")
    if inspection.key_prefix == "<mixed>":
        errors.append("tensor keys use mixed model prefixes")

    actual = {tensor.key: tensor for tensor in entry.tensors}
    missing = sorted(set(_EXPECTED_TENSOR_SHAPES) - set(actual))
    unexpected = sorted(set(actual) - set(_EXPECTED_TENSOR_SHAPES))
    if missing:
        errors.append(f"missing tensor keys: {missing[:3]}")
    if unexpected:
        errors.append(f"unexpected tensor keys: {unexpected[:3]}")
    mismatches = []
    for key, expected_shape in _EXPECTED_TENSOR_SHAPES.items():
        tensor = actual.get(key)
        if tensor is None:
            continue
        if tensor.dtype.upper() != "BF16" or tensor.shape != expected_shape:
            mismatches.append(
                f"{key}={tensor.dtype}{tensor.shape}, expected BF16{expected_shape}"
            )
    if mismatches:
        errors.append(f"tensor dtype/shape mismatch: {mismatches[:3]}")

    return errors


def _metadata_errors(inspection: TurboLoraInspection, spec: TurboLoraSpec | None) -> list[str]:
    if spec is not None and spec.validation_profile == "lightx2v_dynamic":
        required = {
            "converted_layout": "comfyui_minimax_h3",
            "floating_dtype": "bfloat16",
            "ss_network_dim": "Dynamic",
            "ss_network_alpha": "Dynamic",
            "baked_scale": spec.baked_scale or "0.125",
        }
        return [
            f"metadata {key}={inspection.metadata.get(key)!r}, expected {expected!r}"
            for key, expected in required.items()
            if inspection.metadata.get(key) != expected
        ]
    required = (
        {"base_model": _REQUIRED_METADATA["base_model"], "application": _REQUIRED_METADATA["application"]}
        if spec is not None and spec.allow_minimal_metadata
        else _REQUIRED_METADATA
    )
    errors = []
    for key, expected in required.items():
        actual_value = inspection.metadata.get(key)
        if actual_value != expected:
            errors.append(f"metadata {key}={actual_value!r}, expected {expected!r}")
    if spec is not None and spec.allow_minimal_metadata:
        for key in ("sampler_steps", "dtype"):
            actual_value = inspection.metadata.get(key)
            expected = _REQUIRED_METADATA[key]
            if actual_value is not None and actual_value != expected:
                errors.append(f"metadata {key}={actual_value!r}, expected {expected!r} when present")
    return errors


@lru_cache(maxsize=16)
def _validate_turbo_lora_state(
    state: _TurboLoraFileState,
    verify_hash: bool,
    requested_spec: TurboLoraSpec | None,
) -> TurboLoraInspection:
    entry = _inspect_turbo_lora_state(state)
    inspection = entry.inspection
    candidates = (
        (requested_spec,)
        if requested_spec is not None
        else tuple(spec for spec in TURBO_LORA_SPECS if spec.size == inspection.size)
    )
    errors: list[str] = []
    if requested_spec is not None and inspection.size != requested_spec.size:
        errors.append(f"size {inspection.size} != {requested_spec.size} for {requested_spec.key}")
    elif not candidates:
        supported = ", ".join(f"{spec.key}={spec.size}" for spec in TURBO_LORA_SPECS)
        errors.append(f"size {inspection.size} does not match a supported Turbo LoRA ({supported})")

    digest = None
    matched_spec = (
        requested_spec
        if requested_spec is not None
        else (candidates[0] if len(candidates) == 1 else None)
    )
    errors.extend(_structure_errors(entry, matched_spec))
    errors.extend(_metadata_errors(inspection, matched_spec))
    if verify_hash and not errors:
        digest = _sha256_for_file_state(state)
        digest_matches = tuple(spec for spec in candidates if digest.casefold() == spec.sha256.casefold())
        if len(digest_matches) == 1:
            matched_spec = digest_matches[0]
        else:
            expected = ", ".join(f"{spec.key}={spec.sha256}" for spec in candidates)
            errors.append(f"SHA256 {digest} does not match a supported Turbo LoRA ({expected})")
    if matched_spec is not None and matched_spec.source_sha256 is not None:
        source_digest = inspection.metadata.get("conversion_source_sha256")
        if source_digest != matched_spec.source_sha256:
            errors.append(
                f"conversion source SHA256 {source_digest!r} != {matched_spec.source_sha256}"
            )
    if errors:
        raise ValueError("MiniMax H3 Turbo LoRA validation failed: " + "; ".join(errors))
    return replace(inspection, spec=matched_spec, sha256=digest)


def validate_turbo_lora(
    path: Path,
    *,
    verify_hash: bool = True,
    spec: TurboLoraSpec | str | None = None,
) -> TurboLoraInspection:
    inspection = _validate_turbo_lora_state(
        _capture_file_state(path),
        bool(verify_hash),
        _resolve_requested_spec(spec),
    )
    return _copy_inspection(inspection)


def clear_turbo_lora_validation_cache() -> None:
    _inspect_turbo_lora_state.cache_clear()
    _sha256_for_file_state.cache_clear()
    _validate_turbo_lora_state.cache_clear()


def _grid_path() -> Path:
    return Path(__file__).resolve().parent / "assets" / "h3_silu_temb_grid.safetensors"


def _load_grid(path: Path | None = None) -> torch.Tensor:
    path = (path or _grid_path()).expanduser().resolve()
    if sha256_file(path).casefold() != TURBO_GRID_SHA256:
        raise ValueError(f"Turbo time-embedding grid failed SHA256 verification: {path}")
    with safe_open(path, framework="pt", device="cpu") as handle:
        grid = handle.get_tensor("silu_t_emb_grid").float().contiguous()
    if tuple(grid.shape) != TURBO_GRID_SHAPE:
        raise ValueError(f"Unexpected Turbo time-embedding grid shape: {tuple(grid.shape)}")
    return grid


class _TurboTimeState:
    def __init__(self, grid: torch.Tensor) -> None:
        self.grid = grid
        self.current: torch.Tensor | None = None
        self._device_grids: dict[tuple[str, int | None], torch.Tensor] = {}

    def update(self, timesteps: torch.Tensor) -> None:
        key = (timesteps.device.type, timesteps.device.index)
        grid = self._device_grids.get(key)
        if grid is None:
            grid = self.grid.to(device=timesteps.device, dtype=torch.float32, non_blocking=True)
            self._device_grids[key] = grid
        position = timesteps.float().clamp(0.0, 1.0) * (grid.shape[0] - 1)
        lower = position.floor().long().clamp(max=grid.shape[0] - 2)
        fraction = (position - lower).unsqueeze(1)
        self.current = torch.lerp(grid[lower], grid[lower + 1], fraction)


class _TurboAdalnProj(nn.Module):
    def __init__(
        self,
        base: nn.Module,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        state: _TurboTimeState,
        strength: float,
    ) -> None:
        super().__init__()
        self.base = base
        self.state = state
        self.strength = float(strength)
        self.register_buffer("lora_a", lora_a.contiguous(), persistent=False)
        self.register_buffer("lora_b", lora_b.contiguous(), persistent=False)

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        base = self.base
        value = F.silu(temb) if base.apply_silu else temb
        output = base.linear(value.to(base.linear.weight.dtype))
        full_silu_temb = self.state.current
        if full_silu_temb is None:
            raise RuntimeError("Turbo AdaLN update requested before the H3 time grid was prepared")
        if self.lora_a.device != output.device or self.lora_b.device != output.device:
            raise RuntimeError("MMGP did not co-locate the Turbo AdaLN adapter with its H3 block")
        hidden = F.linear(full_silu_temb.to(dtype=self.lora_a.dtype), self.lora_a)
        delta = F.linear(hidden, self.lora_b).to(dtype=output.dtype)
        output.add_(delta, alpha=self.strength)
        output = output.view(output.shape[0] * base.modalities, base.expand * base.hidden)
        return output.chunk(base.expand, dim=-1)


def _patch_time_embedding(transformer: nn.Module, state: _TurboTimeState) -> None:
    original = transformer._time_embedding

    def turbo_time_embedding(_self: nn.Module, timesteps: torch.Tensor) -> torch.Tensor:
        state.update(timesteps)
        return original(timesteps)

    transformer._time_embedding = types.MethodType(turbo_time_embedding, transformer)
    transformer._h3_turbo_time_state = state


def _normalize_state_dict_keys(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    raw_keys = _raw_key_by_normalized_key(tuple(state_dict))
    return {key: state_dict[raw_key] for key, raw_key in raw_keys.items()}


def _backbone_only(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    normalized = _normalize_state_dict_keys(state_dict)
    return {key: value for key, value in normalized.items() if _ADALN_MARKER not in key}


def install_turbo_lora_adapters(
    transformer: nn.Module,
    lora_path: Path,
    *,
    strength: float = 1.0,
    grid_path: Path | None = None,
) -> TurboLoraInstall:
    inspection = inspect_turbo_lora(lora_path)
    pruned = bool(getattr(transformer, "use_adaln_curves", False))
    if not pruned:
        return TurboLoraInstall(
            False,
            inspection.pair_count,
            inspection.pair_count - inspection.adaln_pair_count,
            inspection.adaln_pair_count,
            _normalize_state_dict_keys,
        )

    # LightX2V v0.1 contains backbone-only dynamic-rank adapters. Pruned H3
    # transformers can load those adapters without replacing their AdaLN curves.
    if inspection.adaln_pair_count == 0:
        return TurboLoraInstall(
            True,
            inspection.pair_count,
            inspection.pair_count,
            0,
            _normalize_state_dict_keys,
        )

    state = _TurboTimeState(_load_grid(grid_path))
    _patch_time_embedding(transformer, state)
    installed = 0
    with safe_open(str(lora_path), framework="pt", device="cpu") as handle:
        raw_keys = _raw_key_by_normalized_key(tuple(handle.keys()))
        for name, module in tuple(transformer.named_modules()):
            if not name.endswith("adaln_proj"):
                continue
            base_name = name + ".linear"
            key_a = base_name + _LORA_A_SUFFIX
            key_b = base_name + _LORA_B_SUFFIX
            raw_key_a = raw_keys.get(key_a)
            raw_key_b = raw_keys.get(key_b)
            if raw_key_a is None or raw_key_b is None:
                raise ValueError(f"Turbo LoRA is missing the pruned AdaLN adapter for {base_name}")
            parent_name, attribute = name.rsplit(".", 1)
            parent = transformer.get_submodule(parent_name)
            setattr(
                parent,
                attribute,
                _TurboAdalnProj(
                    module,
                    handle.get_tensor(raw_key_a),
                    handle.get_tensor(raw_key_b),
                    state,
                    strength,
                ),
            )
            installed += 1

    if installed != TURBO_LORA_ADALN_PAIR_COUNT:
        raise ValueError(f"Installed {installed} Turbo AdaLN adapters; expected {TURBO_LORA_ADALN_PAIR_COUNT}")
    return TurboLoraInstall(
        True,
        inspection.pair_count,
        inspection.pair_count - installed,
        installed,
        _backbone_only,
    )


__all__ = [
    "TURBO_GRID_SHA256",
    "TURBO_LORA_CKPT500_SPEC",
    "TURBO_LORA_CKPT850_EMA_SPEC",
    "TURBO_LORA_CKPT850_T8_SPEC",
    "TURBO_LORA_LIGHTX2V_RANK21_SPEC",
    "TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC",
    "TURBO_LORA_FILENAME",
    "TURBO_LORA_REPOSITORY_COMMIT",
    "TURBO_LORA_SHA256",
    "TURBO_LORA_SIZE",
    "TURBO_LORA_SPECS",
    "TURBO_LORA_SPEC_BY_FILENAME",
    "TURBO_LORA_SPEC_BY_KEY",
    "TurboLoraInspection",
    "TurboLoraInstall",
    "TurboLoraSpec",
    "clear_turbo_lora_validation_cache",
    "inspect_turbo_lora",
    "install_turbo_lora_adapters",
    "select_turbo_lora_spec",
    "sha256_file",
    "validate_turbo_lora",
]
