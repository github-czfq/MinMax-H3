from __future__ import annotations

import dataclasses
import os
import re
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .errors import RequestValidationError


CANVAS_ALIGNMENT = 32
HIGH_VRAM_CANVAS_WIDTH = 1344
HIGH_VRAM_CANVAS_HEIGHT = 768
HIGH_VRAM_CANVAS_PIXELS = HIGH_VRAM_CANVAS_WIDTH * HIGH_VRAM_CANVAS_HEIGHT
MAX_CANVAS_WIDTH = 1920
MAX_CANVAS_HEIGHT = 1088
MAX_CANVAS_PIXELS = MAX_CANVAS_WIDTH * MAX_CANVAS_HEIGHT
GENERATION_FRAME_COUNT_MIN = 107
GENERATION_FRAME_COUNT_MAX = 1450
GENERATION_STEPS_MAX = 30


def canvas_pixel_count(width: int, height: int) -> int:
    return int(width) * int(height)


def canvas_policy_payload() -> dict[str, Any]:
    return {
        "policy": "area",
        "multiple": CANVAS_ALIGNMENT,
        "high_vram_warning": {
            "width": HIGH_VRAM_CANVAS_WIDTH,
            "height": HIGH_VRAM_CANVAS_HEIGHT,
            "pixels": HIGH_VRAM_CANVAS_PIXELS,
        },
        "maximum": {
            "width": MAX_CANVAS_WIDTH,
            "height": MAX_CANVAS_HEIGHT,
            "pixels": MAX_CANVAS_PIXELS,
        },
    }


def _json_value(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {item.name: _json_value(getattr(value, item.name)) for item in dataclasses.fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_value(item) for item in value]
    return value


class JsonModel:
    def model_dump(self, **_: Any) -> dict[str, Any]:
        return _json_value(self)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


class GenerationMode(str, Enum):
    T2V = "t2v"
    TEXT_TO_VIDEO = "t2v"
    FIRST_FRAME = "first_frame"
    LAST_FRAME = "last_frame"
    FIRST_LAST_FRAME = "first_last_frame"
    REF2VA = "ref2va"
    REFERENCE = "ref2va"

    @classmethod
    def _missing_(cls, value: object) -> "GenerationMode | None":
        legacy = {
            "text_to_video": cls.T2V,
            "reference": cls.REF2VA,
        }
        return legacy.get(str(value).strip().casefold())


class PerformanceProfile(str, Enum):
    STABLE = "stable"
    BALANCED = "balanced"
    TURBO = "turbo"


class AccelerationMode(str, Enum):
    """Execution policy for the native runtime.

    ``comfyui_compat`` names the subset of ComfyUI's H3 path that can be
    reproduced without importing ComfyUI itself.  It is deliberately an
    explicit request option so benchmark results cannot be confused with the
    stable native baseline.
    """

    NATIVE = "native"
    COMFYUI_COMPAT = "comfyui_compat"


class AttentionMode(str, Enum):
    AUTO = "auto"
    SDPA = "sdpa"
    SAGE2 = "sage2"


class DeliveryPreset(str, Enum):
    AUTO = "auto"
    COVER_720P = "720p_cover"


DELIVERY_720P_INTERNAL_CANVASES = {
    (544, 960),
    (576, 1024),
    (480, 864),
    (960, 544),
    (1024, 576),
    (864, 480),
}


class SamplingPreset(str, Enum):
    STANDARD = "standard"
    TURBO_QUALITY = "turbo_quality"
    TURBO_FAST = "turbo_fast"


class TurboLoraVariant(str, Enum):
    AUTO = "auto"
    CKPT500 = "ckpt500"
    CKPT850_EMA = "ckpt850_ema"
    LIGHTX2V_RANK21 = "lightx2v_rank21"
    LIGHTX2V_REF_RANK20 = "lightx2v_ref_rank20"


# The pinned ckpt500 Turbo adapter is trained around four Euler evaluations.
# Eight evaluations are a useful sharpness setting, but a full-strength adapter
# can overcook skin and cloth on the early preview checkpoint. Keep these defaults
# explicit and overridable so A/B tests remain reproducible.
TURBO_LORA_DEFAULT_STRENGTHS = {
    SamplingPreset.TURBO_QUALITY: 0.85,
    SamplingPreset.TURBO_FAST: 0.85,
}
TURBO_LORA_MIN_STRENGTH = 0.50
TURBO_LORA_MAX_STRENGTH = 0.95


class ReferenceKind(str, Enum):
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"


class ModelVariant(str, Enum):
    PRUNED_INT8 = "pruned_int8"
    FULL_INT8 = "full_int8"


class GenerationStatus(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


_LABEL_PREFIX = {
    ReferenceKind.IMAGE: "Picture",
    ReferenceKind.VIDEO: "Video",
    ReferenceKind.AUDIO: "Audio",
}
_LABEL_RE = re.compile(r"^<(Picture|Video|Audio) ([1-9][0-9]*)>$")


@dataclass(frozen=True)
class ReferenceAsset(JsonModel):
    kind: ReferenceKind
    path: Path
    label: str
    use_embedded_audio: bool = False

    @classmethod
    def from_value(cls, value: "ReferenceAsset | Mapping[str, Any]") -> "ReferenceAsset":
        if isinstance(value, cls):
            return value
        kind = ReferenceKind(str(value["kind"]))
        return cls(
            kind=kind,
            path=Path(os.fspath(value["path"])),
            label=str(value.get("label") or ""),
            use_embedded_audio=bool(value.get("use_embedded_audio", False)),
        )


@dataclass(frozen=True)
class GenerationOptions(JsonModel):
    model_variant: ModelVariant = ModelVariant.PRUNED_INT8
    spectrum_start_percent: int = 25
    return_media_tensors: bool = False

    @classmethod
    def from_value(cls, value: "GenerationOptions | Mapping[str, Any] | None") -> "GenerationOptions":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        return cls(
            model_variant=ModelVariant(str(value.get("model_variant", ModelVariant.PRUNED_INT8.value))),
            spectrum_start_percent=int(value.get("spectrum_start_percent", 25)),
            return_media_tensors=bool(value.get("return_media_tensors", False)),
        )


@dataclass(frozen=True)
class GenerationRequest(JsonModel):
    mode: GenerationMode
    prompt: str
    width: int = 864
    height: int = 480
    frame_count: int = 124
    steps: int = 20
    seed: int = 0
    fps: int = 24
    profile: PerformanceProfile = PerformanceProfile.BALANCED
    acceleration_mode: AccelerationMode = AccelerationMode.NATIVE
    attention_mode: AttentionMode = AttentionMode.AUTO
    delivery_preset: DeliveryPreset = DeliveryPreset.AUTO
    sampling_preset: SamplingPreset = SamplingPreset.STANDARD
    turbo_lora_variant: TurboLoraVariant = TurboLoraVariant.AUTO
    turbo_lora_strength: float | None = None
    first_frame: Path | None = None
    last_frame: Path | None = None
    model_path: Path | None = None
    video_vae_path: Path | None = None
    audio_vae_path: Path | None = None
    references: tuple[ReferenceAsset, ...] = ()
    options: GenerationOptions = field(default_factory=GenerationOptions)
    output_dir: Path | None = None
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    @classmethod
    def from_value(cls, value: "GenerationRequest | Mapping[str, Any]") -> "GenerationRequest":
        if isinstance(value, cls):
            return value
        references = tuple(ReferenceAsset.from_value(item) for item in value.get("references", ()))
        return cls(
            mode=GenerationMode(str(value["mode"])),
            prompt=str(value.get("prompt") or ""),
            width=int(value.get("width", 864)),
            height=int(value.get("height", 480)),
            frame_count=int(value.get("frame_count", value.get("frames", 124))),
            steps=int(value.get("steps", 20)),
            seed=int(value.get("seed", 0)),
            fps=int(value.get("fps", 24)),
            profile=PerformanceProfile(str(value.get("profile", PerformanceProfile.BALANCED.value))),
            acceleration_mode=AccelerationMode(
                str(value.get("acceleration_mode", AccelerationMode.NATIVE.value))
            ),
            attention_mode=AttentionMode(
                str(value.get("attention_mode", AttentionMode.AUTO.value))
            ),
            delivery_preset=DeliveryPreset(
                str(value.get("delivery_preset", DeliveryPreset.AUTO.value))
            ),
            sampling_preset=SamplingPreset(str(value.get("sampling_preset", SamplingPreset.STANDARD.value))),
            turbo_lora_variant=TurboLoraVariant(
                str(value.get("turbo_lora_variant", TurboLoraVariant.AUTO.value))
            ),
            turbo_lora_strength=(
                None
                if value.get("turbo_lora_strength") is None
                else float(value.get("turbo_lora_strength"))
            ),
            first_frame=Path(os.fspath(value["first_frame"])) if value.get("first_frame") else None,
            last_frame=Path(os.fspath(value["last_frame"])) if value.get("last_frame") else None,
            model_path=Path(os.fspath(value["model_path"])) if value.get("model_path") else None,
            video_vae_path=(
                Path(os.fspath(value["video_vae_path"]))
                if value.get("video_vae_path")
                else None
            ),
            audio_vae_path=(
                Path(os.fspath(value["audio_vae_path"]))
                if value.get("audio_vae_path")
                else None
            ),
            references=references,
            options=GenerationOptions.from_value(value.get("options")),
            output_dir=Path(os.fspath(value["output_dir"])) if value.get("output_dir") else None,
            request_id=str(value.get("request_id") or uuid.uuid4().hex),
        )

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.fps

    @property
    def effective_turbo_lora_strength(self) -> float:
        if self.sampling_preset == SamplingPreset.STANDARD:
            return 0.0
        if self.turbo_lora_strength is not None:
            return float(self.turbo_lora_strength)
        if self.turbo_lora_variant in {
            TurboLoraVariant.LIGHTX2V_RANK21,
            TurboLoraVariant.LIGHTX2V_REF_RANK20,
        }:
            return 0.75
        return float(TURBO_LORA_DEFAULT_STRENGTHS[self.sampling_preset])

    @property
    def effective_model_variant(self) -> ModelVariant:
        """Resolve the checkpoint family for the requested execution policy.

        ComfyUI's reference workflow loads the complete Ref2VA DiT.  The
        native Studio path keeps the smaller pruned checkpoint as its default,
        while the explicit compatibility policy opts into the full checkpoint
        so a parity run cannot silently compare different AdaLN capacities.
        """
        if self.acceleration_mode == AccelerationMode.COMFYUI_COMPAT:
            return ModelVariant.FULL_INT8
        return self.options.model_variant

    def validate(self, *, runtime_video_limit: int = 3, runtime_audio_limit: int = 3) -> None:
        errors: list[str] = []
        if not self.prompt.strip():
            errors.append("prompt must not be empty")
        if self.width < 256 or self.height < 256:
            errors.append("width and height must be at least 256")
        if self.width % CANVAS_ALIGNMENT or self.height % CANVAS_ALIGNMENT:
            errors.append(f"width and height must be divisible by {CANVAS_ALIGNMENT}")
        pixels = canvas_pixel_count(self.width, self.height)
        if pixels > MAX_CANVAS_PIXELS:
            errors.append(
                "canvas area must not exceed "
                f"{MAX_CANVAS_PIXELS} pixels ({MAX_CANVAS_WIDTH}x{MAX_CANVAS_HEIGHT} reference); "
                f"got {self.width}x{self.height} ({pixels} pixels)"
            )
        if self.fps != 24:
            errors.append("MiniMax H3 requires exactly 24 fps")
        if (
            self.frame_count < GENERATION_FRAME_COUNT_MIN
            or self.frame_count > GENERATION_FRAME_COUNT_MAX
            or (self.frame_count - 5) % 17
        ):
            errors.append(
                "frame_count must be "
                f"{GENERATION_FRAME_COUNT_MIN}..{GENERATION_FRAME_COUNT_MAX} "
                "and follow H3's 5 + 17*n alignment"
            )
        if self.steps < 1 or self.steps > GENERATION_STEPS_MAX:
            errors.append(f"steps must be between 1 and {GENERATION_STEPS_MAX}")
        if self.acceleration_mode == AccelerationMode.COMFYUI_COMPAT and self.sampling_preset == SamplingPreset.STANDARD:
            errors.append("comfyui_compat acceleration requires a Turbo sampling preset")
        if (
            self.delivery_preset == DeliveryPreset.COVER_720P
            and (self.width, self.height) not in DELIVERY_720P_INTERNAL_CANVASES
        ):
            supported = ", ".join(f"{width}x{height}" for width, height in sorted(DELIVERY_720P_INTERNAL_CANVASES))
            errors.append(f"720p_cover requires one of these internal canvases: {supported}")
        if (
            self.turbo_lora_strength is not None
            and not TURBO_LORA_MIN_STRENGTH <= self.turbo_lora_strength <= TURBO_LORA_MAX_STRENGTH
        ):
            errors.append("turbo_lora_strength must be between 0.50 and 0.95")
        if self.sampling_preset == SamplingPreset.STANDARD and self.turbo_lora_strength is not None:
            errors.append("turbo_lora_strength is only valid for Turbo sampling presets")
        if self.sampling_preset == SamplingPreset.STANDARD and self.turbo_lora_variant != TurboLoraVariant.AUTO:
            errors.append("turbo_lora_variant is only valid for Turbo sampling presets")
        variant_presets = {
            TurboLoraVariant.CKPT500: SamplingPreset.TURBO_QUALITY,
            TurboLoraVariant.CKPT850_EMA: SamplingPreset.TURBO_FAST,
            TurboLoraVariant.LIGHTX2V_RANK21: SamplingPreset.TURBO_FAST,
            TurboLoraVariant.LIGHTX2V_REF_RANK20: SamplingPreset.TURBO_FAST,
        }
        required_preset = variant_presets.get(self.turbo_lora_variant)
        if required_preset is not None and self.sampling_preset != required_preset:
            errors.append(f"{self.turbo_lora_variant.value} requires {required_preset.value}")
        if (
            self.turbo_lora_variant == TurboLoraVariant.LIGHTX2V_RANK21
            and self.mode == GenerationMode.REFERENCE
            and self.acceleration_mode != AccelerationMode.COMFYUI_COMPAT
        ):
            errors.append(
                "lightx2v_rank21 with ref2va requires acceleration_mode=comfyui_compat"
            )
        if self.turbo_lora_variant == TurboLoraVariant.LIGHTX2V_REF_RANK20:
            if self.mode != GenerationMode.REFERENCE:
                errors.append("lightx2v_ref_rank20 only supports mode=ref2va")
            if self.acceleration_mode != AccelerationMode.COMFYUI_COMPAT:
                errors.append(
                    "lightx2v_ref_rank20 requires acceleration_mode=comfyui_compat"
                )
        if self.seed < 0 or self.seed > (2**63 - 1):
            errors.append("seed must be between 0 and 2^63-1")
        if not 0 <= self.options.spectrum_start_percent <= 100:
            errors.append("spectrum_start_percent must be between 0 and 100")
        for label, path in (
            ("model_path", self.model_path),
            ("video_vae_path", self.video_vae_path),
            ("audio_vae_path", self.audio_vae_path),
        ):
            if path is not None and not path.expanduser().is_absolute():
                errors.append(f"{label} must be an absolute path")

        required_frames = {
            GenerationMode.FIRST_FRAME: (True, False),
            GenerationMode.LAST_FRAME: (False, True),
            GenerationMode.FIRST_LAST_FRAME: (True, True),
        }
        if self.mode in required_frames:
            need_first, need_last = required_frames[self.mode]
            if need_first and self.first_frame is None:
                errors.append(f"{self.mode.value} requires first_frame")
            if need_last and self.last_frame is None:
                errors.append(f"{self.mode.value} requires last_frame")
        if self.mode == GenerationMode.TEXT_TO_VIDEO and (self.first_frame or self.last_frame):
            errors.append("t2v does not accept boundary frames")
        if self.mode != GenerationMode.REFERENCE and self.references:
            errors.append("multimodal references require mode=ref2va")
        if self.mode == GenerationMode.REFERENCE and (self.first_frame or self.last_frame):
            errors.append("ref2va mode cannot use first_frame or last_frame")
        if self.mode == GenerationMode.REFERENCE and not self.references:
            errors.append("ref2va mode requires at least one reference asset")

        counts = {kind: 0 for kind in ReferenceKind}
        labels: set[str] = set()
        embedded_audio_count = 0
        for asset in self.references:
            counts[asset.kind] += 1
            expected = f"<{_LABEL_PREFIX[asset.kind]} {counts[asset.kind]}>"
            if not _LABEL_RE.fullmatch(asset.label):
                errors.append(f"invalid reference label: {asset.label!r}")
            elif asset.label != expected:
                errors.append(f"reference labels must be contiguous; expected {expected}, got {asset.label}")
            if asset.label in labels:
                errors.append(f"duplicate reference label: {asset.label}")
            labels.add(asset.label)
            if asset.use_embedded_audio:
                if asset.kind != ReferenceKind.VIDEO:
                    errors.append("use_embedded_audio is valid only for video references")
                embedded_audio_count += 1

        audio_count = embedded_audio_count or counts[ReferenceKind.AUDIO]
        if embedded_audio_count and counts[ReferenceKind.AUDIO]:
            errors.append("embedded video audio and standalone audio references cannot be mixed in the pinned runtime")
        if counts[ReferenceKind.IMAGE] > 9:
            errors.append("the pinned runtime supports at most 9 image references")
        if counts[ReferenceKind.VIDEO] > runtime_video_limit:
            errors.append(f"the pinned runtime supports at most {runtime_video_limit} video references")
        if audio_count > runtime_audio_limit:
            errors.append(f"the pinned runtime supports at most {runtime_audio_limit} audio references")
        if audio_count > counts[ReferenceKind.IMAGE] + counts[ReferenceKind.VIDEO]:
            errors.append("audio references require at least the same number of visual references")
        if len(self.references) > 12:
            errors.append("MiniMax H3 accepts at most 12 reference files")
        if (
            self.mode == GenerationMode.REFERENCE
            and self.frame_count > 481
            and (counts[ReferenceKind.VIDEO] > 2 or len(self.references) > 11)
        ):
            errors.append(
                "long Ref2VA generation reserves one video reference slot for continuation; "
                "use at most 2 video references and 11 references total"
            )

        if errors:
            raise RequestValidationError("; ".join(errors), details={"errors": errors})


@dataclass(frozen=True)
class ProgressEvent(JsonModel):
    request_id: str
    kind: str
    stage: str = ""
    phase: str = ""
    status: str = ""
    progress: int | None = None
    current_step: int | None = None
    total_steps: int | None = None
    message: str = ""


@dataclass(frozen=True)
class PreflightIssue(JsonModel):
    severity: str
    code: str
    message: str
    remediation: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PreflightReport(JsonModel):
    ready: bool
    request_id: str
    issues: tuple[PreflightIssue, ...]
    effective_profile: dict[str, Any]
    required_models: tuple[str, ...]
    runtime: dict[str, Any]


@dataclass(frozen=True)
class GenerationResult(JsonModel):
    request_id: str
    status: GenerationStatus
    success: bool
    generated_files: tuple[str, ...] = ()
    errors: tuple[dict[str, Any], ...] = ()
    elapsed_seconds: float = 0.0
    effective_profile: dict[str, Any] = field(default_factory=dict)
    runtime_settings: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    model_fingerprints: dict[str, Any] = field(default_factory=dict)
    canceled: bool = False

    @property
    def cancelled(self) -> bool:
        return self.canceled or self.status == GenerationStatus.CANCELLED


ProgressCallback = Callable[[dict[str, Any]], None]


@dataclass
class EngineConfig(JsonModel):
    runtime_root: Path | None = None
    data_dir: Path | None = None
    output_dir: Path | None = None
    model_roots: tuple[Path, ...] = ()
    cuda_device: str = "cuda:0"
    expected_runtime_commit: str = "82d70aba1fba90f4abb3f410146594ac8aa28e60"
    runtime_commit_override: str | None = None
    strict_runtime_commit: bool = True
    require_verified_models: bool = True
    auto_prepare_model_links: bool = False
    turbo_enabled: bool = False
    turbo_lora_path: Path | None = None
    turbo_fast_ema_lora_path: Path | None = None
    turbo_fast_lora_path: Path | None = None
    turbo_lightx2v_lora_path: Path | None = None
    turbo_lightx2v_ref_lora_path: Path | None = None
    console_output: bool = False

    @classmethod
    def from_value(cls, value: "EngineConfig | Mapping[str, Any] | None") -> "EngineConfig":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        roots = value.get("model_roots") or ()
        return cls(
            runtime_root=Path(os.fspath(value["runtime_root"])) if value.get("runtime_root") else None,
            data_dir=Path(os.fspath(value["data_dir"])) if value.get("data_dir") else None,
            output_dir=Path(os.fspath(value["output_dir"])) if value.get("output_dir") else None,
            model_roots=tuple(Path(os.fspath(item)) for item in roots),
            cuda_device=str(value.get("cuda_device", "cuda:0") or "cuda:0"),
            expected_runtime_commit=str(value.get("expected_runtime_commit", cls.expected_runtime_commit)),
            runtime_commit_override=value.get("runtime_commit_override"),
            strict_runtime_commit=bool(value.get("strict_runtime_commit", True)),
            require_verified_models=bool(value.get("require_verified_models", True)),
            auto_prepare_model_links=bool(value.get("auto_prepare_model_links", False)),
            turbo_enabled=bool(value.get("turbo_enabled", False)),
            turbo_lora_path=Path(os.fspath(value["turbo_lora_path"])) if value.get("turbo_lora_path") else None,
            turbo_fast_ema_lora_path=(
                Path(os.fspath(value["turbo_fast_ema_lora_path"]))
                if value.get("turbo_fast_ema_lora_path")
                else None
            ),
            turbo_fast_lora_path=(
                Path(os.fspath(value["turbo_fast_lora_path"]))
                if value.get("turbo_fast_lora_path")
                else None
            ),
            turbo_lightx2v_lora_path=(
                Path(os.fspath(value["turbo_lightx2v_lora_path"]))
                if value.get("turbo_lightx2v_lora_path")
                else None
            ),
            turbo_lightx2v_ref_lora_path=(
                Path(os.fspath(value["turbo_lightx2v_ref_lora_path"]))
                if value.get("turbo_lightx2v_ref_lora_path")
                else None
            ),
            console_output=bool(value.get("console_output", False)),
        )
