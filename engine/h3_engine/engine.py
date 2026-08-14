from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .compiler import compile_wangp_settings
from .attention_policy import SageSm120PvDecision, resolve_sage_sm120_pv_backend
from .direct_runtime import DirectModelFiles
from .errors import ModelCompatibilityError
from .manifest import SPEC_BY_KEY, required_model_keys
from .model_resolver import ModelResolver, ModelScanReport
from .profiles import resolve_profile
from .runtime import DirectH3RuntimeLoader, bundled_runtime_root
from .safetensors_header import read_safetensors_header
from .turbo_lora import (
    TURBO_LORA_CKPT500_SPEC,
    TURBO_LORA_CKPT850_EMA_SPEC,
    TURBO_LORA_CKPT850_T8_SPEC,
    TURBO_LORA_LIGHTX2V_RANK21_SPEC,
    TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC,
    TURBO_LORA_FILENAME,
    TURBO_LORA_REPOSITORY_COMMIT,
    TURBO_LORA_SHA256,
    TURBO_LORA_SIZE,
    TurboLoraSpec,
    select_turbo_lora_spec,
    validate_turbo_lora,
)
from .types import (
    HIGH_VRAM_CANVAS_HEIGHT,
    HIGH_VRAM_CANVAS_PIXELS,
    HIGH_VRAM_CANVAS_WIDTH,
    GENERATION_FRAME_COUNT_MAX,
    GENERATION_FRAME_COUNT_MIN,
    GENERATION_STEPS_MAX,
    AccelerationMode,
    AttentionMode,
    DeliveryPreset,
    EngineConfig,
    GenerationMode,
    GenerationRequest,
    GenerationResult,
    GenerationStatus,
    ModelVariant,
    PerformanceProfile,
    PreflightIssue,
    PreflightReport,
    ProgressCallback,
    ProgressEvent,
    SamplingPreset,
    TurboLoraVariant,
    TURBO_LORA_MAX_STRENGTH,
    TURBO_LORA_MIN_STRENGTH,
    canvas_pixel_count,
    canvas_policy_payload,
)


ENGINE_VERSION = "0.5.1"
OFFICIAL_H3_COMMIT = "8d8824efaf94586c0cc9ac7ad8d0723d4d6420ea"


def _deduplicate_paths(paths: Sequence[Path]) -> tuple[Path, ...]:
    result: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        resolved = path.expanduser().resolve()
        key = str(resolved).casefold()
        if key not in seen:
            seen.add(key)
            result.append(resolved)
    return tuple(result)


def _normalize_cuda_device(value: object) -> str:
    raw = str(value or "cuda:0").strip().casefold()
    if raw in {"cuda", "auto"}:
        return "cuda:0"
    if raw.isdigit():
        return f"cuda:{int(raw)}"
    if raw.startswith("cuda:") and raw.split(":", 1)[1].isdigit():
        return f"cuda:{int(raw.split(':', 1)[1])}"
    raise ValueError("cuda_device must be 'cuda', 'cuda:N', or a logical CUDA device index")


def _default_config(config: EngineConfig) -> EngineConfig:
    engine_root = Path(__file__).resolve().parents[1]
    workspace_root = engine_root.parent
    data_dir = (config.data_dir or workspace_root / "data").resolve()
    output_dir = (config.output_dir or data_dir / "outputs").resolve()
    runtime_env = os.environ.get("H3_DIRECT_RUNTIME_ROOT", "").strip()
    runtime_root = config.runtime_root or (Path(runtime_env) if runtime_env else bundled_runtime_root())
    turbo_lora_env = os.environ.get("H3_TURBO_LORA_PATH", "").strip()
    turbo_lora_path = config.turbo_lora_path or (
        Path(turbo_lora_env) if turbo_lora_env else data_dir / "models" / "loras" / TURBO_LORA_FILENAME
    )
    turbo_fast_ema_lora_env = os.environ.get("H3_TURBO_FAST_EMA_LORA_PATH", "").strip()
    turbo_fast_ema_lora_path = config.turbo_fast_ema_lora_path or (
        Path(turbo_fast_ema_lora_env)
        if turbo_fast_ema_lora_env
        else data_dir / "models" / "loras" / TURBO_LORA_CKPT850_EMA_SPEC.filename
    )
    turbo_fast_lora_env = os.environ.get("H3_TURBO_FAST_LORA_PATH", "").strip()
    turbo_fast_lora_path = config.turbo_fast_lora_path or (
        Path(turbo_fast_lora_env)
        if turbo_fast_lora_env
        else data_dir / "models" / "loras" / TURBO_LORA_CKPT850_T8_SPEC.filename
    )
    lightx2v_lora_env = os.environ.get("H3_TURBO_LIGHTX2V_LORA_PATH", "").strip()
    lightx2v_lora_path = config.turbo_lightx2v_lora_path or (
        Path(lightx2v_lora_env)
        if lightx2v_lora_env
        else data_dir / "models" / "loras" / TURBO_LORA_LIGHTX2V_RANK21_SPEC.filename
    )
    lightx2v_ref_lora_env = os.environ.get("H3_TURBO_LIGHTX2V_REF_LORA_PATH", "").strip()
    lightx2v_ref_lora_path = config.turbo_lightx2v_ref_lora_path or (
        Path(lightx2v_ref_lora_env)
        if lightx2v_ref_lora_env
        else data_dir / "models" / "loras" / TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC.filename
    )
    cuda_device = _normalize_cuda_device(
        os.environ.get("H3_ENGINE_CUDA_DEVICE", "").strip() or config.cuda_device
    )

    env_roots = [Path(item) for item in os.environ.get("H3_MODEL_ROOTS", "").split(os.pathsep) if item.strip()]
    roots = list(config.model_roots) or [data_dir / "models"]
    roots.extend(env_roots)
    return EngineConfig(
        runtime_root=runtime_root.resolve(),
        data_dir=data_dir,
        output_dir=output_dir,
        model_roots=_deduplicate_paths(roots),
        cuda_device=cuda_device,
        expected_runtime_commit=config.expected_runtime_commit,
        runtime_commit_override=config.runtime_commit_override,
        strict_runtime_commit=config.strict_runtime_commit,
        require_verified_models=config.require_verified_models,
        auto_prepare_model_links=config.auto_prepare_model_links,
        turbo_enabled=config.turbo_enabled,
        turbo_lora_path=turbo_lora_path.resolve(),
        turbo_fast_ema_lora_path=turbo_fast_ema_lora_path.resolve(),
        turbo_fast_lora_path=turbo_fast_lora_path.resolve(),
        turbo_lightx2v_lora_path=lightx2v_lora_path.resolve(),
        turbo_lightx2v_ref_lora_path=lightx2v_ref_lora_path.resolve(),
        console_output=config.console_output,
    )


def _is_cancelled(cancel_event: Any) -> bool:
    if cancel_event is None:
        return False
    method = getattr(cancel_event, "is_set", None)
    if callable(method):
        return bool(method())
    if callable(cancel_event):
        return bool(cancel_event())
    return bool(cancel_event)


class H3Engine:
    """Stable facade around the isolated, direct MiniMax H3 runtime."""

    def __init__(self, config: EngineConfig | Mapping[str, Any] | None = None) -> None:
        self.config = _default_config(EngineConfig.from_value(config))
        assert self.config.data_dir is not None
        assert self.config.output_dir is not None
        assert self.config.runtime_root is not None
        self._model_view = self.config.data_dir / "models"
        self._resolver = ModelResolver(
            self.config.model_roots,
            hash_cache_path=self.config.data_dir / "cache" / "model_hashes.json",
        )
        self._loader = DirectH3RuntimeLoader(
            self.config.runtime_root,
            expected_commit=self.config.expected_runtime_commit,
            commit_override=self.config.runtime_commit_override,
            strict_commit=self.config.strict_runtime_commit,
            cuda_device=self.config.cuda_device,
        )
        self._generation_lock = threading.RLock()
        self._model_path_lock = threading.RLock()
        self._active_runtime: Any = None
        self._attention_probe_cache: dict[tuple[Any, ...], tuple[bool, str | None]] = {}
        self._turbo_lora_paths: dict[str, Path | None] | None = None
        self._turbo_lora_discovery_errors: dict[str, str] = {}

    def capabilities(self) -> dict[str, Any]:
        profile_records = {}
        for name in PerformanceProfile:
            profile = resolve_profile(name, turbo_enabled=self.config.turbo_enabled)
            profile_records[name.value] = profile.model_dump()
        sage_profile = resolve_profile(
            PerformanceProfile.BALANCED,
            turbo_enabled=self.config.turbo_enabled,
            attention_mode=AttentionMode.SAGE2,
        )
        configured_turbo_loras = self._configured_turbo_loras()
        turbo_variants = {
            spec.key: self._turbo_lora_capability(spec, path)
            for spec, path in configured_turbo_loras
        }
        turbo_lora_path = dict((spec.key, path) for spec, path in configured_turbo_loras).get(
            TURBO_LORA_CKPT500_SPEC.key
        )
        turbo_lora_installed = any(bool(item["installed"]) for item in turbo_variants.values())
        return {
            "engine": "h3-studio-direct-runtime",
            "engine_version": ENGINE_VERSION,
            "comfyui_dependency": False,
            "gpu_execution": {
                "logical_device": self.config.cuda_device,
                "policy": "one_gpu_per_process",
                "tensor_parallel": False,
                "physical_selection": "CUDA_VISIBLE_DEVICES before PyTorch import",
            },
            "official_baseline": {
                "repository": "https://github.com/MiniMax-AI/MiniMax-H3",
                "commit": OFFICIAL_H3_COMMIT,
            },
            "runtime": {
                "name": "Vendored WanGP MiniMax H3 subset",
                "repository": "https://github.com/deepbeepmeep/Wan2GP",
                "pinned_commit": self.config.expected_runtime_commit,
                "api": "model_factory / MiniMaxH3Pipeline.generate / MMGP offload.profile",
                "isolation": "no wgp.py, shared.api, Gradio, or ComfyUI",
            },
            "acceleration_modes": {
                AccelerationMode.NATIVE.value: {
                    "label": "Native direct runtime",
                    "default": True,
                    "features": ["mmgp_offload", "dual_clock", "qkv_split", "selectable_attention"],
                },
                AccelerationMode.COMFYUI_COMPAT.value: {
                    "label": "ComfyUI-compatible H3 fast path",
                    "default": False,
                    "features": ["dual_clock_12_3", "selectable_attention", "mmgp_offload", "tiled_vae"],
                    "unsupported_features": ["model_patcher", "easy_cache", "t8_block_cache", "uni_block_swap"],
                    "note": "Only portable ComfyUI behavior is enabled; ComfyUI-only wrappers remain disabled.",
                },
            },
            "attention_modes": {
                AttentionMode.AUTO.value: {
                    "label": "Automatic",
                    "default": True,
                    "policy": "stable uses SDPA; balanced/turbo use Sage2 only when installed",
                    "available": True,
                },
                AttentionMode.SDPA.value: {
                    "label": "PyTorch SDPA",
                    "default": False,
                    "available": True,
                    "quality_policy": "stable",
                },
                AttentionMode.SAGE2.value: {
                    "label": "SageAttention 2",
                    "default": False,
                    "available": sage_profile.attention_available,
                    "quality_policy": "experimental",
                },
            },
            "attention_policy": {
                "runtime_capability_check": True,
                "sm120_kernel_smoke_probe": True,
                "sm120_probe_shape": [1, 128, 56, 128],
                "automatic_retry": False,
                "auto_can_select_sdpa_before_generation": True,
            },
            "delivery_presets": {
                DeliveryPreset.AUTO.value: {
                    "label": "Native canvas / standard 720p normalization",
                    "default": True,
                    "internal_canvases": "any valid H3 canvas",
                    "standard_720p_mappings": {
                        "1280x704": "1280x720",
                        "704x1280": "720x1280",
                    },
                },
                DeliveryPreset.COVER_720P.value: {
                    "label": "Fast 720p Lanczos cover delivery",
                    "default": False,
                    "internal_canvases": [
                        [960, 544],
                        [1024, 576],
                        [864, 480],
                        [544, 960],
                        [576, 1024],
                        [480, 864],
                    ],
                    "delivery_canvases": [[1280, 720], [720, 1280]],
                    "resize": "lanczos_cover_center_crop",
                },
            },
            "modes": [item.value for item in GenerationMode],
            "mode_aliases": {"text_to_video": "t2v", "reference": "ref2va"},
            "model_variants": [item.value for item in ModelVariant],
            "sampling_presets": {
                SamplingPreset.STANDARD.value: {"steps": None, "turbo_lora": False, "status": "stable"},
                SamplingPreset.TURBO_QUALITY.value: {
                    "steps": 8,
                    "turbo_lora": True,
                    "lora_variant": TURBO_LORA_CKPT500_SPEC.key,
                    "default_strength": 0.85,
                    "strength_range": [TURBO_LORA_MIN_STRENGTH, TURBO_LORA_MAX_STRENGTH],
                    "status": "experimental",
                },
                SamplingPreset.TURBO_FAST.value: {
                    "steps": 4,
                    "turbo_lora": True,
                    "lora_variant": TURBO_LORA_CKPT850_EMA_SPEC.key,
                    "selectable_variants": [
                        TURBO_LORA_CKPT850_EMA_SPEC.key,
                        TURBO_LORA_LIGHTX2V_RANK21_SPEC.key,
                        TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC.key,
                    ],
                    "fallback_variants": [TURBO_LORA_CKPT850_T8_SPEC.key, TURBO_LORA_CKPT500_SPEC.key],
                    "default_strength": 0.85,
                    "strength_range": [TURBO_LORA_MIN_STRENGTH, TURBO_LORA_MAX_STRENGTH],
                    "status": "experimental",
                },
            },
            "turbo_lora": {
                "installed": turbo_lora_installed,
                "path": str(turbo_lora_path) if turbo_lora_path else None,
                "filename": TURBO_LORA_FILENAME,
                "size": TURBO_LORA_SIZE,
                "sha256": TURBO_LORA_SHA256,
                "repository_commit": TURBO_LORA_REPOSITORY_COMMIT,
                "pruned_checkpoint_support": True,
                "strength_range": [TURBO_LORA_MIN_STRENGTH, TURBO_LORA_MAX_STRENGTH],
                "preset_selection": {
                    SamplingPreset.TURBO_QUALITY.value: TURBO_LORA_CKPT500_SPEC.key,
                    SamplingPreset.TURBO_FAST.value: TURBO_LORA_CKPT850_EMA_SPEC.key,
                },
                "variants": turbo_variants,
            },
            "profiles": profile_records,
            "output": {"fps": 24, "audio_sample_rate": 32000, "audio_channels": 2},
            "duration_seconds": {"minimum": 4, "maximum": 60},
            "sampling_steps": {"minimum": 1, "maximum": GENERATION_STEPS_MAX},
            "hardware_tiers": {
                "full_720p": {"vram_gib": 16, "ram_gib": 96, "status": "supported"},
                "stable_480p": {"vram_gib": 12, "status": "supported"},
                "experimental": {"vram_gib": 8, "status": "experimental"},
            },
            "unavailable_local_features": {
                "h3_context_ir": "hosted_only",
                "official_sparse_attention": "not_in_initial_open_source_release",
                "h3_regenerate_2k": "not_in_local_open_source_release",
            },
            "dimensions": {**canvas_policy_payload(), "baseline": [864, 480]},
            "frames": {
                "minimum": GENERATION_FRAME_COUNT_MIN,
                "maximum": GENERATION_FRAME_COUNT_MAX,
                "alignment": "5 + 17*n",
                "baseline": 124,
            },
            "references": {
                "official_model_limit": {"images": 9, "videos": 3, "audio": 3, "files": 12},
                "patched_runtime_limit": {"images": 9, "videos": 3, "audio": 3, "files": 12},
                "audio_requires_visual": True,
                "third_video_audio_status": "enabled by the audited H3 Studio vendor patch",
                "deferred_media_materialization": {
                    "submission": "absolute paths and plain JSON metadata",
                    "execution": "FFmpeg decode/extract/normalize in the worker",
                    "embedded_video_audio": True,
                    "comfyui_vhs_mapping_dependency": False,
                },
                "vae_detection": {
                    "priority": "safetensors latent structure before filename fallback",
                    "video": {"latent_channels": 24, "dimensionality": "3D"},
                    "audio": {"latent_channels": 32, "dimensionality": "2D"},
                },
            },
            "effective_reference_limits": {"images": 9, "videos": 3, "audio": 3, "files": 12},
        }

    def scan_models(
        self,
        paths: Sequence[str | os.PathLike[str]] | None = None,
        *,
        hash_policy: str = "cached",
        verify: bool | None = None,
    ) -> ModelScanReport:
        if verify is True:
            hash_policy = "matching"
        with self._model_path_lock:
            if paths is None:
                self._refresh_turbo_lora_paths()
                resolver = self._resolver
            else:
                resolver = ModelResolver(
                    [Path(item) for item in paths],
                    hash_cache_path=self.config.data_dir / "cache" / "model_hashes.json",
                )
            return resolver.scan(hash_policy=hash_policy)

    def register_verified_model_hashes(
        self,
        records: Iterable[Mapping[str, Any]],
    ) -> dict[str, int]:
        with self._model_path_lock:
            return self._resolver.register_verified_hashes(records)

    def set_model_roots(
        self,
        paths: Sequence[str | os.PathLike[str]],
    ) -> dict[str, Any]:
        roots = _deduplicate_paths(tuple(Path(item) for item in paths))
        if not roots:
            roots = (self._model_view.resolve(),)
        with self._generation_lock:
            with self._model_path_lock:
                self.config.model_roots = roots
                self._resolver = ModelResolver(
                    roots,
                    hash_cache_path=self.config.data_dir / "cache" / "model_hashes.json",
                )
                self._turbo_lora_paths = None
                self._turbo_lora_discovery_errors = {}
        return {"updated": True, "roots": [str(path) for path in roots]}

    def _cuda_diagnostics(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "requested_logical_device": self.config.cuda_device,
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "policy": "one_gpu_per_process",
            "tensor_parallel": False,
        }
        try:
            import torch

            result.update({
                "available": bool(torch.cuda.is_available()),
                "device_count": int(torch.cuda.device_count()),
            })
            if not result["available"]:
                return result
            device = torch.device(self.config.cuda_device)
            index = int(torch.cuda.current_device() if device.index is None else device.index)
            if index < 0 or index >= int(result["device_count"]):
                result["reason"] = (
                    f"Logical CUDA device {index} is outside the visible range 0.."
                    f"{max(int(result['device_count']) - 1, 0)}"
                )
                return result
            properties = torch.cuda.get_device_properties(index)
            result.update({
                "logical_index": index,
                "name": str(properties.name),
                "memory_total_bytes": int(properties.total_memory),
                "compute_capability": list(torch.cuda.get_device_capability(index)),
            })
        except (ImportError, RuntimeError, TypeError, ValueError) as error:
            result.update({
                "available": False,
                "reason": f"{type(error).__name__}: {error}",
            })
        return result

    def diagnostics(self) -> dict[str, Any]:
        runtime = self._loader.diagnostic()
        models = self.scan_models(hash_policy="cached")
        turbo_loras = {spec.key: path for spec, path in self._configured_turbo_loras()}
        return {
            "engine_version": ENGINE_VERSION,
            "comfyui_dependency": False,
            "gpu": self._cuda_diagnostics(),
            "runtime": runtime.model_dump(),
            "models": models.model_dump(),
            "paths": {
                "data_dir": str(self.config.data_dir),
                "output_dir": str(self.config.output_dir),
                "runtime_root": str(self.config.runtime_root),
                "model_view": str(self._model_view),
                "model_roots": [str(path) for path in self.config.model_roots],
                "turbo_quality_lora": (
                    str(turbo_loras[TURBO_LORA_CKPT500_SPEC.key])
                    if turbo_loras.get(TURBO_LORA_CKPT500_SPEC.key)
                    else None
                ),
                "turbo_fast_ema_lora": (
                    str(turbo_loras[TURBO_LORA_CKPT850_EMA_SPEC.key])
                    if turbo_loras.get(TURBO_LORA_CKPT850_EMA_SPEC.key)
                    else None
                ),
                "turbo_fast_non_ema_lora": (
                    str(turbo_loras[TURBO_LORA_CKPT850_T8_SPEC.key])
                    if turbo_loras.get(TURBO_LORA_CKPT850_T8_SPEC.key)
                    else None
                ),
                "turbo_lightx2v_lora": (
                    str(turbo_loras[TURBO_LORA_LIGHTX2V_RANK21_SPEC.key])
                    if turbo_loras.get(TURBO_LORA_LIGHTX2V_RANK21_SPEC.key)
                    else None
                ),
                "turbo_lightx2v_ref_lora": (
                    str(turbo_loras[TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC.key])
                    if turbo_loras.get(TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC.key)
                    else None
                ),
            },
            "executables": {"ffmpeg": shutil.which("ffmpeg"), "git": shutil.which("git")},
            "python": {
                "supported": "3.11.x",
                "current": f"{os.sys.version_info.major}.{os.sys.version_info.minor}.{os.sys.version_info.micro}",
            },
            "reference_limit_evidence": {
                "pipeline": "the audited vendor patch adds explicit video_guide3/audio_guide3 inputs and validates the official 3/3 limits",
                "tensor_layout": "the pinned transformer and packing layers already consume a variable-length refs list",
                "media": "reference files remain paths until the worker decodes video and extracts/normalizes audio with FFmpeg",
            },
        }

    @staticmethod
    def _has_tensor_suffix(tensors: Mapping[str, Any], suffix: str) -> bool:
        return any(key == suffix or key.endswith(f".{suffix}") for key in tensors)

    @staticmethod
    def _has_w4a8_layout(tensors: Mapping[str, Any]) -> bool:
        bases = {
            key.removesuffix(".weight_codebook")
            for key in tensors
            if key.endswith(".weight_codebook")
        }
        return any(
            all(
                f"{base}.{suffix}" in tensors
                for suffix in ("weight", "weight_s_channel", "weight_s_rel")
            )
            for base in bases
        )

    @classmethod
    def _custom_model_issue(
        cls,
        label: str,
        path: Path,
        role: str,
    ) -> PreflightIssue | None:
        resolved = path.expanduser()
        if not resolved.is_file():
            return PreflightIssue(
                "error",
                "custom_model_missing",
                f"Selected {label} does not exist: {resolved}",
                "Choose an existing .safetensors file from an enabled model library.",
                {"field": label, "path": str(resolved), "role": role},
            )
        if resolved.suffix.casefold() != ".safetensors":
            return PreflightIssue(
                "error",
                "custom_model_format_unsupported",
                f"Selected {label} is not a Safetensors checkpoint: {resolved.name}",
                "Choose a MiniMax H3 .safetensors checkpoint supported by the direct runtime.",
                {"field": label, "path": str(resolved), "role": role},
            )
        try:
            tensors = read_safetensors_header(resolved).tensors
        except (OSError, ValueError) as error:
            return PreflightIssue(
                "error",
                "custom_model_header_invalid",
                f"Selected {label} has an unreadable Safetensors header: {error}",
                "Restore the checkpoint or choose another file.",
                {"field": label, "path": str(resolved), "role": role},
            )

        if role == "transformer" and cls._has_w4a8_layout(tensors):
            return PreflightIssue(
                "error",
                "custom_model_quantization_unsupported",
                f"Selected {label} uses the experimental W4A8 mixed layout, which this direct runtime cannot load.",
                "Choose an INT8 ConvRot or FP8 scaled MiniMax H3 checkpoint until W4A8 runtime support is installed.",
                {
                    "field": label,
                    "path": str(resolved),
                    "role": role,
                    "quantization": "w4a8_mixed",
                },
            )

        if role == "transformer":
            compatible = (
                cls._has_tensor_suffix(tensors, "audio_patch_proj.weight")
                and cls._has_tensor_suffix(tensors, "video_patch_proj.weight")
                and any(key.startswith("blocks.") or ".blocks." in key for key in tensors)
            )
        elif role == "video_vae":
            compatible = all(
                cls._has_tensor_suffix(tensors, suffix)
                for suffix in ("post_quant_conv.weight", "quant_conv.weight")
            )
        elif role == "audio_vae":
            compatible = all(
                cls._has_tensor_suffix(tensors, suffix)
                for suffix in ("mean_proj.weight", "logs_proj.weight")
            )
        else:
            compatible = False
        if compatible:
            return None
        return PreflightIssue(
            "error",
            "custom_model_role_mismatch",
            f"Selected {label} does not look like a MiniMax H3 {role} checkpoint.",
            "Choose a checkpoint with the matching model role.",
            {
                "field": label,
                "path": str(resolved),
                "role": role,
                "tensor_count": len(tensors),
            },
        )

    def preflight(self, request: GenerationRequest | Mapping[str, Any]) -> PreflightReport:
        request = GenerationRequest.from_value(request)
        request.validate()
        issues: list[PreflightIssue] = []
        pixels = canvas_pixel_count(request.width, request.height)
        if pixels > HIGH_VRAM_CANVAS_PIXELS:
            issues.append(PreflightIssue(
                "warning",
                "high_vram_canvas",
                (
                    f"Canvas {request.width}x{request.height} ({pixels} pixels) exceeds the "
                    f"{HIGH_VRAM_CANVAS_WIDTH}x{HIGH_VRAM_CANVAS_HEIGHT} reliable-memory tier."
                ),
                "Use 1344x768 or a smaller canvas if generation runs out of VRAM.",
                {
                    "width": request.width,
                    "height": request.height,
                    "pixels": pixels,
                    "warning_pixels": HIGH_VRAM_CANVAS_PIXELS,
                },
            ))
        for label, path in (("first_frame", request.first_frame), ("last_frame", request.last_frame)):
            if path is None:
                continue
            if not path.is_file():
                issues.append(PreflightIssue("error", "input_missing", f"{label} does not exist: {path}"))
                continue
            image_issue = self._inspect_boundary_image(path, request.width, request.height, label)
            if image_issue is not None:
                issues.append(image_issue)
        for asset in request.references:
            if not asset.path.is_file():
                issues.append(PreflightIssue("error", "reference_missing", f"{asset.label} does not exist: {asset.path}"))

        profile = resolve_profile(
            request.profile,
            turbo_enabled=self.config.turbo_enabled,
            acceleration_mode=request.acceleration_mode,
            attention_mode=request.attention_mode,
        )
        for warning in profile.warnings:
            issues.append(PreflightIssue("warning", "profile_fallback", warning))
        if request.attention_mode == AttentionMode.SAGE2 and not profile.attention_available:
            issues.append(PreflightIssue(
                "error",
                "attention_backend_unavailable",
                "SageAttention 2 was explicitly requested but the package is unavailable.",
                "Select SDPA for the stable path, or install and validate SageAttention 2 before retrying.",
                {"requested": request.attention_mode.value, "automatic_retry": False},
            ))
        if request.sampling_preset != SamplingPreset.STANDARD:
            lora_path, lora_spec, fallback_reason = self._turbo_lora_selection(
                request.sampling_preset,
                request.turbo_lora_variant,
            )
            assert lora_spec is not None
            if (
                request.turbo_lora_variant == TurboLoraVariant.LIGHTX2V_RANK21
                and request.mode != GenerationMode.FIRST_FRAME
                and not (
                    request.mode == GenerationMode.REFERENCE
                    and request.acceleration_mode == AccelerationMode.COMFYUI_COMPAT
                )
            ):
                issues.append(PreflightIssue(
                    "warning",
                    "lightx2v_first_frame_recommended",
                    "LightX2V rank-21 is most strongly validated on the FL2VA first-frame image-to-video path.",
                    "For an image-driven clip, choose first_frame instead of Ref2VA or another boundary mode.",
                    {"mode": request.mode.value, "recommended_mode": GenerationMode.FIRST_FRAME.value},
                ))
            if fallback_reason:
                issues.append(PreflightIssue(
                    "warning",
                    "turbo_lora_fallback",
                    fallback_reason,
                    (
                        f"Place the verified {TURBO_LORA_CKPT850_EMA_SPEC.filename} in "
                        "data/models/loras to restore the preferred four-step quality path."
                    ),
                    {
                        "requested_variant": TURBO_LORA_CKPT850_EMA_SPEC.key,
                        "selected_variant": lora_spec.key,
                        "selected_path": str(lora_path) if lora_path else None,
                    },
                ))
            if lora_path is None or not lora_path.is_file():
                issues.append(PreflightIssue(
                    "error",
                    "turbo_lora_missing",
                    f"{request.sampling_preset.value} requires {lora_spec.filename}",
                    "Place the pinned checkpoint at the configured path, without renaming or modifying it.",
                    {
                        "variant": lora_spec.key,
                        "path": str(lora_path) if lora_path else None,
                        "sha256": lora_spec.sha256,
                    },
                ))
            else:
                try:
                    validate_turbo_lora(lora_path, verify_hash=True, spec=lora_spec)
                except (OSError, ValueError) as error:
                    issues.append(PreflightIssue(
                        "error",
                        "turbo_lora_incompatible",
                        str(error),
                        f"Restore the pinned {lora_spec.key} file and verify its SHA256.",
                        {"variant": lora_spec.key, "path": str(lora_path), "sha256": lora_spec.sha256},
                    ))
            if request.profile == PerformanceProfile.TURBO:
                issues.append(PreflightIssue(
                    "warning",
                    "turbo_cache_disabled",
                    "Spectrum is disabled while the Turbo LoRA quality gate is being evaluated.",
                ))
        runtime = self._loader.diagnostic()
        if not runtime.available:
            issues.append(PreflightIssue(
                "error",
                "runtime_missing",
                "Bundled direct H3 runtime is not installed",
                f"Place commit {self.config.expected_runtime_commit} at {self.config.runtime_root}",
            ))
        elif runtime.missing_files:
            issues.append(PreflightIssue("error", "runtime_incomplete", "Direct runtime is missing required H3 source files", details={"missing": runtime.missing_files}))
        elif runtime.unexpected_files:
            issues.append(PreflightIssue("error", "runtime_not_whitelisted", "Direct runtime contains Python files outside the audited whitelist", details={"files": runtime.unexpected_files}))
        elif runtime.forbidden_imports:
            issues.append(PreflightIssue("error", "forbidden_runtime_import", "The direct runtime imports a forbidden application or UI module", details={"imports": runtime.forbidden_imports}))
        elif runtime.forbidden_packages:
            issues.append(PreflightIssue("error", "forbidden_runtime_package", "The dedicated H3 sidecar contains Gradio or ComfyUI packages", details={"packages": runtime.forbidden_packages}))
        elif runtime.missing_local_patches:
            issues.append(PreflightIssue(
                "error",
                "runtime_patch_missing",
                "Direct H3 runtime is missing a required audited adapter patch",
                details={"patches": runtime.missing_local_patches},
            ))
        elif runtime.missing_packages:
            issues.append(PreflightIssue("error", "runtime_dependency_missing", "Direct H3 runtime dependencies are incomplete", details={"packages": runtime.missing_packages}))
        elif runtime.incompatible_package_versions:
            issues.append(PreflightIssue(
                "error",
                "runtime_dependency_version_mismatch",
                "Direct H3 runtime dependency versions do not match the release contract",
                details={
                    "actual": runtime.incompatible_package_versions,
                    "expected": runtime.required_package_versions,
                },
            ))
        elif not runtime.python_supported:
            issues.append(PreflightIssue("error", "runtime_python_unsupported", "Direct H3 runtime requires CPython 3.11"))
        elif self.config.strict_runtime_commit and runtime.detected_commit != self.config.expected_runtime_commit:
            issues.append(PreflightIssue(
                "error",
                "runtime_commit_mismatch",
                f"Expected WanGP {self.config.expected_runtime_commit}, found {runtime.detected_commit or 'unverified snapshot'}",
                "Use the pinned git commit or include a .h3-studio-wangp-commit marker in the portable snapshot.",
            ))
        missing_media_tools = tuple(name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None)
        if missing_media_tools:
            issues.append(PreflightIssue(
                "error",
                "media_tool_missing",
                "Direct H3 preprocessing and muxing require FFmpeg and ffprobe",
                details={"executables": missing_media_tools},
            ))

        full = request.effective_model_variant == ModelVariant.FULL_INT8
        required = required_model_keys(request.mode == GenerationMode.REFERENCE, full)
        if (
            request.turbo_lora_variant == TurboLoraVariant.LIGHTX2V_RANK21
            and request.mode == GenerationMode.REFERENCE
            and request.acceleration_mode != AccelerationMode.COMFYUI_COMPAT
        ):
            issues.append(PreflightIssue(
                "error",
                "lightx2v_model_mismatch",
                "LightX2V rank-21 with Ref2VA requires the ComfyUI compatibility policy.",
                "Select ComfyUI parity, or use the LightX2V adapter only with an FL2VA mode.",
                {"selected_transformer": required[0]},
            ))
        models = self.scan_models(hash_policy="cached")
        custom_models = {
            required[0]: ("model_path", request.model_path, "transformer"),
            "video_vae": ("video_vae_path", request.video_vae_path, "video_vae"),
            "audio_vae": ("audio_vae_path", request.audio_vae_path, "audio_vae"),
        }
        for key in required:
            custom = custom_models.get(key)
            if custom is not None and custom[1] is not None:
                issue = self._custom_model_issue(custom[0], custom[1], custom[2])
                if issue is not None:
                    issues.append(issue)
                continue
            candidate = models.candidate_for(key)
            spec = SPEC_BY_KEY[key]
            if candidate is None:
                issues.append(PreflightIssue(
                    "error",
                    "model_missing",
                    f"Missing {spec.role}: {spec.canonical_path}",
                    "Download the exact pinned WanGP artifact into data/models.",
                    {"model_key": key, "sha256": spec.sha256, "size": spec.size},
                ))
            elif candidate.status not in {"verified", "size_match"}:
                issues.append(PreflightIssue(
                    "error",
                    "model_incompatible",
                    f"{candidate.path.name} is not compatible with the pinned WanGP artifact: {candidate.message}",
                    "Keep the existing file untouched and download the exact artifact into data/models.",
                    candidate.model_dump(),
                ))
            elif self.config.require_verified_models and not candidate.verified:
                issues.append(PreflightIssue(
                    "error",
                    "model_hash_required",
                    f"{candidate.path.name} matches size/header but has not passed SHA256 verification",
                    "Run scan_models(verify=True) once; the result is cached by path, size and modification time.",
                    {"model_key": key, "expected_sha256": spec.sha256},
                ))
        for auxiliary in models.auxiliary:
            if auxiliary.status != "available":
                issues.append(PreflightIssue(
                    "error",
                    "text_encoder_asset_missing",
                    f"Missing or incompatible Qwen asset: {auxiliary.canonical_path}",
                    "Download the small tokenizer/config files from the pinned MiniMax-H3 model repository.",
                    auxiliary.model_dump(),
                ))

        return PreflightReport(
            ready=not any(issue.severity == "error" for issue in issues),
            request_id=request.request_id,
            issues=tuple(issues),
            effective_profile=profile.model_dump(),
            required_models=required,
            runtime=runtime.model_dump(),
        )

    def generate(
        self,
        request: GenerationRequest | Mapping[str, Any],
        progress_cb: ProgressCallback | None = None,
        cancel_event: Any = None,
    ) -> GenerationResult:
        request = GenerationRequest.from_value(request)
        started = time.perf_counter()
        if _is_cancelled(cancel_event):
            return GenerationResult(
                request_id=request.request_id,
                status=GenerationStatus.CANCELLED,
                success=False,
                errors=({"code": "generation_cancelled", "message": "generation was cancelled before submission"},),
                elapsed_seconds=0.0,
                canceled=True,
            )

        with self._generation_lock:
            report = self.preflight(request)
            if not report.ready:
                raise ModelCompatibilityError("H3 generation preflight failed", details=report.model_dump())
            profile = resolve_profile(
                request.profile,
                turbo_enabled=self.config.turbo_enabled,
                acceleration_mode=request.acceleration_mode,
                attention_mode=request.attention_mode,
            )
            models = self.scan_models(hash_policy="cached")
            required = report.required_models
            if self.config.auto_prepare_model_links:
                transformer_key = required[0] if required else None
                overridden_keys = {
                    key
                    for key, path in (
                        (transformer_key, request.model_path),
                        ("video_vae", request.video_vae_path),
                        ("audio_vae", request.audio_vae_path),
                    )
                    if key is not None and path is not None
                }
                try:
                    self._resolver.prepare_runtime_view(
                        models,
                        self._model_view,
                        required_keys=tuple(key for key in required if key not in overridden_keys),
                    )
                except OSError as error:
                    raise ModelCompatibilityError(str(error)) from error

            output_dir = (request.output_dir or self.config.output_dir).expanduser().resolve()
            output_dir.mkdir(parents=True, exist_ok=True)
            runtime = self._loader.load()
            self._active_runtime = runtime
            settings = compile_wangp_settings(
                request,
                defaults=None,
                profile_settings=profile.settings,
            )
            model_files = self._build_model_files(models, required, request)
            effective_profile = profile.model_dump()
            requested_attention = profile.attention
            effective_attention, attention_preflight_reason = self._resolve_runtime_attention(
                runtime,
                requested_attention,
                request.attention_mode,
            )
            if effective_attention != requested_attention:
                settings = {**settings, "override_attention": effective_attention}
                effective_profile["attention"] = effective_attention
                effective_profile["warnings"] = [
                    *effective_profile.get("warnings", []),
                    (
                        "Automatic attention selected SDPA before generation because SageAttention 2 "
                        f"is unsupported by the active runtime: {attention_preflight_reason}"
                    ),
                ]
            attention_failure_reason: str | None = None
            effective_profile.update({
                "requested_attention_mode": request.attention_mode.value,
                "requested_attention": requested_attention,
                "effective_attention": effective_attention,
                "attention_fallback_reason": None,
                "attention_preflight_reason": attention_preflight_reason,
                "attention_failure_reason": None,
                "attention_retry_performed": False,
            })
            source_result = runtime.generate(
                settings=settings,
                model_files=model_files,
                output_dir=output_dir,
                request_id=request.request_id,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )
            if effective_attention == "sage2":
                attention_failure_reason = self._attention_fallback_reason(source_result)
            if attention_failure_reason is not None:
                effective_profile["attention_failure_reason"] = attention_failure_reason
                effective_profile["warnings"] = [
                    *effective_profile.get("warnings", []),
                    (
                        "SageAttention 2 failed at runtime and the generation was not retried automatically; "
                        f"select SDPA before the next run: {attention_failure_reason}"
                    ),
                ]

            errors = tuple(self._serialize_error(item) for item in getattr(source_result, "errors", ()))
            cancelled = bool(getattr(source_result, "cancelled", False)) or any(item.get("stage") == "cancelled" for item in errors)
            success = bool(getattr(source_result, "success", False)) and not cancelled
            status = GenerationStatus.SUCCEEDED if success else GenerationStatus.CANCELLED if cancelled else GenerationStatus.FAILED
            elapsed = time.perf_counter() - started
            custom_paths = {
                key: path
                for key, path in (
                    (required[0] if required else None, request.model_path),
                    ("video_vae", request.video_vae_path),
                    ("audio_vae", request.audio_vae_path),
                )
                if key is not None
            }
            fingerprints: dict[str, Any] = {}
            for key in required:
                custom_path = custom_paths.get(key)
                if custom_path is not None:
                    resolved = custom_path.expanduser().resolve()
                    fingerprints[key] = {
                        "path": str(resolved),
                        "sha256": None,
                        "size": resolved.stat().st_size,
                        "status": "custom_selected",
                    }
                elif key in models.selected:
                    fingerprints[key] = {
                        "path": str(models.selected[key].path),
                        "sha256": models.selected[key].sha256,
                        "size": models.selected[key].size,
                        "status": models.selected[key].status,
                    }
            lora_path, lora_spec, lora_fallback = self._turbo_lora_selection(
                request.sampling_preset,
                request.turbo_lora_variant,
            )
            if lora_path is not None and lora_spec is not None:
                fingerprints["turbo_lora"] = {
                    "variant": lora_spec.key,
                    "path": str(lora_path),
                    "sha256": lora_spec.sha256,
                    "size": lora_spec.size,
                    "repository_commit": lora_spec.repository_commit,
                    "source_sha256": lora_spec.source_sha256,
                    "ema": lora_spec.ema,
                    "variant_type": "ema" if lora_spec.ema else "non_ema",
                    "quality_warning": lora_spec.quality_warning,
                    "fallback_reason": lora_fallback,
                }
            result = GenerationResult(
                request_id=request.request_id,
                status=status,
                success=success,
                generated_files=tuple(str(item) for item in getattr(source_result, "generated_files", ())),
                errors=errors,
                elapsed_seconds=elapsed,
                effective_profile=effective_profile,
                runtime_settings=self._public_settings(settings),
                metrics={
                    **dict(getattr(source_result, "metrics", {}) or {}),
                    "total_seconds": elapsed,
                    "requested_attention": requested_attention,
                    "effective_attention": effective_attention,
                    "attention_fallback_reason": None,
                    "attention_preflight_reason": attention_preflight_reason,
                    "attention_failure_reason": attention_failure_reason,
                    "attention_retry_performed": False,
                    "attention_mode": request.attention_mode.value,
                    "width": request.width,
                    "height": request.height,
                    "frames": request.frame_count,
                    "fps": request.fps,
                    "steps": request.steps,
                    "turbo_lora_strength": request.effective_turbo_lora_strength,
                    "turbo_lora_variant": lora_spec.key if lora_spec is not None else None,
                    "turbo_lora_fallback_reason": lora_fallback,
                    "acceleration_mode": request.acceleration_mode.value,
                    "delivery_preset": request.delivery_preset.value,
                    "effective_model_variant": request.effective_model_variant.value,
                    "reference_image_size": settings.get("reference_image_size"),
                    "qkv_splitting": settings.get("qkv_splitting"),
                },
                model_fingerprints=fingerprints,
                canceled=cancelled,
            )
            self._emit_callback(progress_cb, ProgressEvent(
                request.request_id,
                "completed",
                stage="completed",
                phase="completed",
                status=status.value,
                progress=100 if success else None,
            ).model_dump())
            return result

    def cancel(self) -> None:
        runtime = self._active_runtime
        if runtime is not None:
            runtime.cancel()

    def close(self) -> None:
        # Interrupt an in-flight runtime first, then take the same lock used by
        # generate().  This lets the generation unwind before its pipeline and
        # MMGP offload state are released, even when callers bypass the
        # backend JobManager and invoke close() directly.
        self.cancel()
        with self._generation_lock:
            runtime = self._active_runtime
            if runtime is None:
                return
            close = getattr(runtime, "close", None)
            if callable(close):
                close()
            # Keep the runtime reference if close() raised so a later shutdown
            # attempt can retry the release instead of losing the handle.
            self._active_runtime = None

    def _build_model_files(
        self,
        models: ModelScanReport,
        required: Sequence[str],
        request: GenerationRequest,
    ) -> DirectModelFiles:
        if len(required) != 4:
            raise ModelCompatibilityError("Direct H3 runtime requires transformer, text encoder, video VAE, and audio VAE")
        transformer_key, text_encoder_key, video_vae_key, audio_vae_key = required
        try:
            turbo_lora, _, _ = self._turbo_lora_selection(
                request.sampling_preset,
                request.turbo_lora_variant,
            )
            return DirectModelFiles(
                transformer=(
                    getattr(request, "model_path", None).expanduser().resolve()
                    if getattr(request, "model_path", None) is not None
                    else models.selected[transformer_key].path
                ),
                text_encoder=models.selected[text_encoder_key].path,
                video_vae=(
                    getattr(request, "video_vae_path", None).expanduser().resolve()
                    if getattr(request, "video_vae_path", None) is not None
                    else models.selected[video_vae_key].path
                ),
                audio_vae=(
                    getattr(request, "audio_vae_path", None).expanduser().resolve()
                    if getattr(request, "audio_vae_path", None) is not None
                    else models.selected[audio_vae_key].path
                ),
                checkpoint_roots=_deduplicate_paths(self.config.model_roots),
                reference_mode=request.mode == GenerationMode.REFERENCE,
                turbo_lora=turbo_lora,
                turbo_lora_strength=request.effective_turbo_lora_strength,
            )
        except KeyError as error:
            raise ModelCompatibilityError(f"Direct H3 model selection is incomplete: {error}") from error

    def _configured_turbo_loras(self) -> tuple[tuple[TurboLoraSpec, Path | None], ...]:
        paths = self._turbo_lora_paths or self._refresh_turbo_lora_paths()
        return (
            (TURBO_LORA_CKPT500_SPEC, paths.get(TURBO_LORA_CKPT500_SPEC.key)),
            (TURBO_LORA_CKPT850_EMA_SPEC, paths.get(TURBO_LORA_CKPT850_EMA_SPEC.key)),
            (TURBO_LORA_CKPT850_T8_SPEC, paths.get(TURBO_LORA_CKPT850_T8_SPEC.key)),
            (TURBO_LORA_LIGHTX2V_RANK21_SPEC, paths.get(TURBO_LORA_LIGHTX2V_RANK21_SPEC.key)),
            (
                TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC,
                paths.get(TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC.key),
            ),
        )

    def _configured_turbo_lora_path(self, spec: TurboLoraSpec) -> Path | None:
        return {
            TURBO_LORA_CKPT500_SPEC.key: self.config.turbo_lora_path,
            TURBO_LORA_CKPT850_EMA_SPEC.key: self.config.turbo_fast_ema_lora_path,
            TURBO_LORA_CKPT850_T8_SPEC.key: self.config.turbo_fast_lora_path,
            TURBO_LORA_LIGHTX2V_RANK21_SPEC.key: self.config.turbo_lightx2v_lora_path,
            TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC.key: self.config.turbo_lightx2v_ref_lora_path,
        }.get(spec.key)

    def _refresh_turbo_lora_paths(self) -> dict[str, Path | None]:
        with self._model_path_lock:
            return self._refresh_turbo_lora_paths_unlocked()

    def _refresh_turbo_lora_paths_unlocked(self) -> dict[str, Path | None]:
        specs = (
            TURBO_LORA_CKPT500_SPEC,
            TURBO_LORA_CKPT850_EMA_SPEC,
            TURBO_LORA_CKPT850_T8_SPEC,
            TURBO_LORA_LIGHTX2V_RANK21_SPEC,
            TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC,
        )
        resolved: dict[str, Path | None] = {spec.key: None for spec in specs}
        errors: dict[str, str] = {}

        for spec in specs:
            configured = self._configured_turbo_lora_path(spec)
            if configured is None or not configured.is_file():
                continue
            try:
                validate_turbo_lora(configured, verify_hash=True, spec=spec)
            except (OSError, ValueError) as error:
                errors[spec.key] = str(error)
                continue
            resolved[spec.key] = configured.resolve()

        pending = {
            spec.filename.casefold(): spec
            for spec in specs
            if resolved[spec.key] is None
        }
        for root in self.config.model_roots:
            if not pending or not root.is_dir():
                continue
            for directory, _, filenames in os.walk(root, followlinks=False):
                for filename in filenames:
                    spec = pending.get(filename.casefold())
                    if spec is None:
                        continue
                    candidate = Path(directory, filename)
                    try:
                        actual_size = candidate.stat().st_size
                    except OSError as error:
                        errors[spec.key] = f"{candidate}: {error}"
                        continue
                    if actual_size != spec.size:
                        errors[spec.key] = (
                            f"{candidate}: expected {spec.size} bytes, found {actual_size}"
                        )
                        continue
                    try:
                        validate_turbo_lora(candidate, verify_hash=True, spec=spec)
                    except (OSError, ValueError) as error:
                        errors[spec.key] = f"{candidate}: {error}"
                        continue
                    resolved[spec.key] = candidate.resolve()
                    errors.pop(spec.key, None)
                    pending.pop(filename.casefold(), None)
                    if not pending:
                        break
                if not pending:
                    break

        self._turbo_lora_paths = resolved
        self._turbo_lora_discovery_errors = errors
        return resolved

    def _turbo_lora_capability(self, spec: TurboLoraSpec, path: Path | None) -> dict[str, Any]:
        present = bool(path and path.is_file())
        actual_size = path.stat().st_size if present and path is not None else None
        validation_error = self._turbo_lora_discovery_errors.get(spec.key)
        configured = self._configured_turbo_lora_path(spec)
        source = None
        if path is not None:
            source = (
                "configured"
                if configured is not None and str(path).casefold() == str(configured.resolve()).casefold()
                else "external_model_root"
            )
        return {
            "key": spec.key,
            "filename": spec.filename,
            "path": str(path) if path else None,
            "present": present,
            "installed": bool(present and actual_size == spec.size and validation_error is None),
            "source": source,
            "validation_error": validation_error,
            "size": spec.size,
            "actual_size": actual_size,
            "sha256": spec.sha256,
            "repository_commit": spec.repository_commit,
            "source_sha256": spec.source_sha256,
            "ema": spec.ema,
            "variant_type": "ema" if spec.ema else "non_ema",
            "quality_warning": spec.quality_warning,
            "recommended_strength": spec.recommended_strength,
            "validation_profile": spec.validation_profile,
        }

    def _turbo_lora_selection(
        self,
        sampling_preset: SamplingPreset | str,
        preferred: TurboLoraVariant | str = TurboLoraVariant.AUTO,
    ) -> tuple[Path | None, TurboLoraSpec | None, str | None]:
        preset = SamplingPreset(str(getattr(sampling_preset, "value", sampling_preset)))
        preferred_key = str(getattr(preferred, "value", preferred)).strip().casefold()
        spec = select_turbo_lora_spec(preset)
        if spec is None:
            return None, None, None
        if preferred_key != TurboLoraVariant.AUTO.value:
            selected = select_turbo_lora_spec(preset, preferred=preferred_key)
            paths = {item.key: path for item, path in self._configured_turbo_loras()}
            return paths.get(selected.key), selected, None
        paths = {item.key: path for item, path in self._configured_turbo_loras()}
        if preset == SamplingPreset.TURBO_QUALITY:
            return paths.get(TURBO_LORA_CKPT500_SPEC.key), TURBO_LORA_CKPT500_SPEC, None

        ema_path = paths.get(TURBO_LORA_CKPT850_EMA_SPEC.key)
        if ema_path is not None and ema_path.is_file():
            return ema_path, TURBO_LORA_CKPT850_EMA_SPEC, None

        non_ema_path = paths.get(TURBO_LORA_CKPT850_T8_SPEC.key)
        if non_ema_path is not None and non_ema_path.is_file():
            warning = TURBO_LORA_CKPT850_T8_SPEC.quality_warning or "The non-EMA ckpt850 fallback may add grain."
            return (
                non_ema_path,
                TURBO_LORA_CKPT850_T8_SPEC,
                f"{TURBO_LORA_CKPT850_EMA_SPEC.filename} is missing; using the non-EMA T8 ckpt850 fallback. {warning}",
            )

        quality_path = paths.get(TURBO_LORA_CKPT500_SPEC.key)
        if quality_path is not None and quality_path.is_file():
            return (
                quality_path,
                TURBO_LORA_CKPT500_SPEC,
                (
                    f"Both ckpt850 fast adapters are missing; four-step sampling is falling back to "
                    f"{TURBO_LORA_CKPT500_SPEC.filename}."
                ),
            )
        return ema_path, TURBO_LORA_CKPT850_EMA_SPEC, None

    @classmethod
    def _attention_fallback_reason(cls, result: Any) -> str | None:
        if bool(getattr(result, "success", False)) or bool(getattr(result, "cancelled", False)):
            return None
        errors = tuple(cls._serialize_error(item) for item in getattr(result, "errors", ()))
        if any(
            str(item.get("code") or "").casefold() == "generation_cancelled"
            or str(item.get("stage") or "").casefold() == "cancelled"
            for item in errors
        ):
            return None
        for item in errors:
            stage = str(item.get("stage") or "").casefold()
            code = str(item.get("code") or "direct_generation_failed")
            message = str(item.get("message") or code)
            text = f"{code} {message}".casefold()
            if stage in {"loading_model", "preprocessing", "muxing", "cancelled"}:
                continue
            if stage in {"inference", "generation", "sampling", "attention"} or any(
                token in text for token in ("sage", "attention", "triton", "sm120", "compute capability", "non-finite")
            ):
                return f"{code}: {message}"
        if not errors:
            return "SageAttention 2 returned an unsuccessful inference result"
        return None

    @classmethod
    def _is_attention_failure(cls, result: Any) -> bool:
        return cls._attention_fallback_reason(result) is not None

    def _resolve_runtime_attention(
        self,
        runtime: Any,
        requested_attention: str,
        attention_mode: AttentionMode,
    ) -> tuple[str, str | None]:
        attention_module = getattr(runtime, "_attention_module", None)
        resolver = getattr(attention_module, "resolve_attention_mode", None)
        if not callable(resolver):
            return requested_attention, None
        try:
            resolved_attention = str(resolver(requested_attention))
        except Exception as error:
            reason = f"{type(error).__name__}: {str(error) or type(error).__name__}"
            if attention_mode == AttentionMode.AUTO and requested_attention == "sage2":
                return self._resolve_sdpa_before_generation(resolver, requested_attention, reason)
            raise ModelCompatibilityError(
                f"The requested attention backend {requested_attention!r} is unavailable in the active runtime",
                details={
                    "requested_attention": requested_attention,
                    "attention_mode": attention_mode.value,
                    "reason": reason,
                    "automatic_retry": False,
                },
            ) from error

        if resolved_attention != "sage2" or self._attention_cuda_architecture(attention_module) != 120:
            return resolved_attention, None

        pv_decision = resolve_sage_sm120_pv_backend()
        probe_ok, probe_reason = self._sage2_sm120_smoke_probe(runtime, pv_decision)
        if probe_ok:
            return resolved_attention, None
        reason = probe_reason or "SM120 SageAttention 2 kernel smoke probe did not complete"
        if attention_mode == AttentionMode.AUTO:
            return self._resolve_sdpa_before_generation(resolver, requested_attention, reason)
        raise ModelCompatibilityError(
            "SageAttention 2 failed the SM120 kernel preflight; generation was not started",
            details={
                "requested_attention": requested_attention,
                "attention_mode": attention_mode.value,
                "cuda_architecture": "sm120",
                "sage_sm120_pv_backend": pv_decision.backend,
                "sage_sm120_pv_backend_source": pv_decision.source,
                "sageattention_version": pv_decision.sageattention_version,
                "reason": reason,
                "remediation": "Select SDPA, or install a SageAttention 2 build with a working SM120 kernel.",
                "automatic_retry": False,
            },
        )

    @staticmethod
    def _resolve_sdpa_before_generation(
        resolver: Any,
        requested_attention: str,
        reason: str,
    ) -> tuple[str, str]:
        try:
            return str(resolver("sdpa")), reason
        except Exception as sdpa_error:
            raise ModelCompatibilityError(
                "The active runtime cannot initialize SDPA or SageAttention 2",
                details={
                    "requested_attention": requested_attention,
                    "sage_error": reason,
                    "sdpa_error": f"{type(sdpa_error).__name__}: {sdpa_error}",
                    "automatic_retry": False,
                },
            ) from sdpa_error

    @staticmethod
    def _attention_cuda_architecture(attention_module: Any) -> int | None:
        helper = getattr(attention_module, "get_current_cuda_architecture", None)
        if callable(helper):
            try:
                architecture = helper()
                if architecture is not None:
                    return int(architecture)
            except (RuntimeError, TypeError, ValueError):
                pass
        try:
            import torch

            if not torch.cuda.is_available():
                return None
            major, minor = torch.cuda.get_device_capability()
            return int(major) * 10 + int(minor)
        except (ImportError, RuntimeError, TypeError, ValueError):
            return None

    def _sage2_sm120_smoke_probe(
        self,
        runtime: Any,
        pv_decision: SageSm120PvDecision | None = None,
    ) -> tuple[bool, str | None]:
        attention_module = getattr(runtime, "_attention_module", None)
        pay_attention = getattr(attention_module, "pay_attention", None)
        if not callable(pay_attention):
            return False, "SM120 SageAttention preflight cannot access the vendor pay_attention kernel path"
        try:
            import torch

            if not torch.cuda.is_available():
                return False, "CUDA is unavailable during the SM120 SageAttention preflight"
            device_index = int(torch.cuda.current_device())
            capability = tuple(int(value) for value in torch.cuda.get_device_capability(device_index))
            if capability != (12, 0):
                return True, None
            device_name = str(torch.cuda.get_device_name(device_index))
            decision = pv_decision or resolve_sage_sm120_pv_backend()
            cache_key = (
                device_index,
                capability,
                device_name,
                str(getattr(torch, "__version__", "unknown")),
                decision.sageattention_version,
                decision.backend,
            )
            cached = self._attention_probe_cache.get(cache_key)
            if cached is not None:
                return cached

            expected_shape = (1, 128, 56, 128)
            output: Any = None
            qkv: list[Any] = []
            try:
                device = torch.device("cuda", device_index)
                with torch.inference_mode():
                    qkv = [
                        torch.randn(expected_shape, device=device, dtype=torch.bfloat16)
                        for _ in range(3)
                    ]
                    output = pay_attention(qkv, force_attention="sage2", recycle_q=True)
                    if isinstance(output, tuple):
                        output = output[0]
                    torch.cuda.synchronize(device)
                    if not torch.is_tensor(output):
                        raise TypeError(f"SageAttention returned {type(output).__name__}, expected a tensor")
                    if tuple(int(value) for value in output.shape) != expected_shape:
                        raise ValueError(
                            f"SageAttention returned shape {tuple(output.shape)}, expected {expected_shape}"
                        )
                    if not bool(torch.isfinite(output).all().item()):
                        raise FloatingPointError("SageAttention smoke output contains non-finite values")
                result = (True, None)
            except Exception as error:
                result = (
                    False,
                    (
                        f"SM120 SageAttention 2 {decision.backend} kernel smoke probe failed on {device_name} "
                        f"({decision.source}, SageAttention {decision.sageattention_version}): "
                        f"{type(error).__name__}: {str(error) or type(error).__name__}"
                    ),
                )
            finally:
                qkv.clear()
                output = None
            self._attention_probe_cache[cache_key] = result
            return result
        except (ImportError, RuntimeError, TypeError, ValueError) as error:
            return False, f"SM120 SageAttention preflight could not initialize: {type(error).__name__}: {error}"

    @staticmethod
    def _inspect_boundary_image(
        path: Path,
        target_width: int,
        target_height: int,
        label: str,
    ) -> PreflightIssue | None:
        try:
            from PIL import Image, ImageOps

            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source)
                image.load()
                source_width, source_height = image.size
        except Exception as error:
            return PreflightIssue(
                "error",
                "image_decode_failed",
                f"{label} cannot be decoded as an image: {path}",
                "Replace it with a readable PNG, JPEG, or WebP image.",
                {"path": str(path), "error": f"{type(error).__name__}: {error}"},
            )

        if source_width <= 0 or source_height <= 0:
            return PreflightIssue(
                "error",
                "image_decode_failed",
                f"{label} has invalid dimensions: {source_width}x{source_height}",
                "Replace it with a readable image that has non-zero dimensions.",
                {"path": str(path), "source_size": [source_width, source_height]},
            )

        source_ratio = source_width / source_height
        target_ratio = target_width / target_height
        if source_ratio > target_ratio:
            crop_width = source_height * target_ratio
            crop_height = float(source_height)
            left = (source_width - crop_width) / 2
            top = 0.0
        else:
            crop_width = float(source_width)
            crop_height = source_width / target_ratio
            left = 0.0
            top = (source_height - crop_height) / 2
        retained_ratio = (crop_width * crop_height) / (source_width * source_height)
        max_axis_crop = max(1 - crop_width / source_width, 1 - crop_height / source_height)
        if max_axis_crop <= 0.20 and retained_ratio >= 0.70:
            return None
        crop_box = [left, top, left + crop_width, top + crop_height]
        return PreflightIssue(
            "warning",
            "boundary_image_severe_crop",
            (
                f"{label} will keep only {retained_ratio:.0%} of the source image when center-cropped "
                f"to {target_width}x{target_height}."
            ),
            "Pre-crop to the target aspect ratio and keep the face or main subject inside the center safe area.",
            {
                "path": str(path),
                "source_size": [source_width, source_height],
                "target_size": [target_width, target_height],
                "crop_box": [round(value, 2) for value in crop_box],
                "retained_ratio": round(retained_ratio, 4),
                "maximum_axis_crop": round(max_axis_crop, 4),
            },
        )

    @staticmethod
    def _exception_is_cancelled(error: BaseException) -> bool:
        return (
            type(error).__name__ in {"GenerationCancelled", "GenerationInterrupted"}
            or str(getattr(error, "code", "")).casefold() == "generation_cancelled"
        )

    @staticmethod
    def _serialize_error(error: Any) -> dict[str, Any]:
        if isinstance(error, dict):
            return dict(error)
        return {
            "message": str(getattr(error, "message", error)),
            "stage": getattr(error, "stage", None),
            "task_index": getattr(error, "task_index", None),
            "task_id": getattr(error, "task_id", None),
        }

    @staticmethod
    def _public_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
        allowed = {
            "model_type", "resolution", "video_length", "duration_seconds", "force_fps",
            "num_inference_steps", "seed", "flow_shift", "sample_solver", "config",
            "override_attention", "override_profile", "skip_steps_cache_type",
            "skip_steps_start_step_perc", "image_prompt_type", "video_prompt_type", "audio_prompt_type",
            "sampling_preset", "turbo_lora_variant", "turbo_lora_enabled", "turbo_lora_strength",
            "model_variant", "effective_model_variant",
            "acceleration_mode", "comfyui_compat", "vae_tile_size",
            "attention_mode",
            "delivery_preset",
            "reference_image_size",
            "qkv_splitting",
            "dual_clock_video_shift", "dual_clock_audio_shift",
        }
        return {key: value for key, value in settings.items() if key in allowed}

    @staticmethod
    def _emit_callback(callback: ProgressCallback | None, payload: dict[str, Any]) -> None:
        if callback is None:
            return
        try:
            callback(payload)
        except BaseException:
            # UI callback failures must never terminate a multi-minute GPU job.
            return


def create_engine(config: EngineConfig | Mapping[str, Any] | None = None) -> H3Engine:
    return H3Engine(config)
