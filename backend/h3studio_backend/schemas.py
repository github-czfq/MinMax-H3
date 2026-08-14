from __future__ import annotations

import re
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .canvas import MAX_CANVAS_HEIGHT, MAX_CANVAS_PIXELS, MAX_CANVAS_WIDTH, canvas_pixel_count


GENERATION_FRAME_COUNT_MIN = 107
GENERATION_FRAME_COUNT_MAX = 1450
GENERATION_STEPS_MAX = 30
GENERATION_DURATION_SECONDS_MIN = 4
GENERATION_DURATION_SECONDS_MAX = 60


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class GenerationMode(StrEnum):
    T2V = "t2v"
    FIRST_FRAME = "first_frame"
    LAST_FRAME = "last_frame"
    FIRST_LAST_FRAME = "first_last_frame"
    REF2VA = "ref2va"


class PerformanceProfile(StrEnum):
    STABLE = "stable"
    BALANCED = "balanced"
    TURBO = "turbo"


class AttentionMode(StrEnum):
    AUTO = "auto"
    SDPA = "sdpa"
    SAGE2 = "sage2"


class AccelerationMode(StrEnum):
    NATIVE = "native"
    COMFYUI_COMPAT = "comfyui_compat"


class DeliveryPreset(StrEnum):
    AUTO = "auto"
    COVER_720P = "720p_cover"


class SamplingPreset(StrEnum):
    STANDARD = "standard"
    TURBO_QUALITY = "turbo_quality"
    TURBO_FAST = "turbo_fast"


class TurboLoraVariant(StrEnum):
    AUTO = "auto"
    CKPT500 = "ckpt500"
    CKPT850_EMA = "ckpt850_ema"
    LIGHTX2V_RANK21 = "lightx2v_rank21"
    LIGHTX2V_REF_RANK20 = "lightx2v_ref_rank20"


class AssetKind(StrEnum):
    PICTURE = "picture"
    VIDEO = "video"
    AUDIO = "audio"


AssetRole = Literal[
    "subject", "scene", "wardrobe", "action", "style", "composition", "camera",
    "edit", "continuation", "voice", "rhythm", "original_audio",
]


LABEL_PREFIX = {
    AssetKind.PICTURE: "Picture",
    AssetKind.VIDEO: "Video",
    AssetKind.AUDIO: "Audio",
}
TURBO_LORA_MIN_STRENGTH = 0.50
TURBO_LORA_MAX_STRENGTH = 0.95
DELIVERY_720P_INTERNAL_CANVASES = {
    (544, 960),
    (576, 1024),
    (480, 864),
    (960, 544),
    (1024, 576),
    (864, 480),
}


class ReferenceAsset(ApiModel):
    id: str = Field(min_length=1, max_length=128)
    kind: AssetKind
    path: str = Field(min_length=1)
    label: str | None = None
    role: AssetRole | None = None
    description: str | None = Field(default=None, max_length=1000)
    use_embedded_audio: bool = False

    @field_validator("path")
    @classmethod
    def absolute_path(cls, value: str) -> str:
        if not Path(value).is_absolute():
            raise ValueError("reference asset paths must be absolute")
        return value

    @model_validator(mode="after")
    def label_matches_kind(self) -> "ReferenceAsset":
        if self.use_embedded_audio and self.kind != AssetKind.VIDEO:
            raise ValueError("use_embedded_audio is only valid for video references")
        if self.label:
            expected = LABEL_PREFIX[self.kind]
            if not re.fullmatch(rf"<{expected} [1-9][0-9]*>", self.label):
                raise ValueError(f"label for {self.kind.value} must look like <{expected} N>")
        return self


class GenerationRequest(ApiModel):
    mode: GenerationMode
    prompt: str = Field(min_length=1, max_length=30000)
    negative_prompt: str = Field(default="", max_length=10000)
    width: Annotated[int, Field(ge=256, le=2048, multiple_of=32)] = 864
    height: Annotated[int, Field(ge=256, le=2048, multiple_of=32)] = 480
    frame_count: int = Field(default=124, ge=GENERATION_FRAME_COUNT_MIN, le=GENERATION_FRAME_COUNT_MAX)
    fps: Literal[24] = 24
    steps: int = Field(default=20, ge=1, le=GENERATION_STEPS_MAX)
    sampling_preset: SamplingPreset = SamplingPreset.STANDARD
    acceleration_mode: AccelerationMode = AccelerationMode.NATIVE
    delivery_preset: DeliveryPreset = DeliveryPreset.AUTO
    turbo_lora_variant: TurboLoraVariant = TurboLoraVariant.AUTO
    turbo_lora_strength: float | None = Field(
        default=None,
        ge=TURBO_LORA_MIN_STRENGTH,
        le=TURBO_LORA_MAX_STRENGTH,
    )
    attention_mode: AttentionMode = AttentionMode.AUTO
    model_path: str | None = Field(default=None, max_length=32767)
    video_vae_path: str | None = Field(default=None, max_length=32767)
    audio_vae_path: str | None = Field(default=None, max_length=32767)
    seed: int = Field(default=-1, ge=-1, le=2**63 - 1)
    first_frame: str | None = None
    last_frame: str | None = None
    references: list[ReferenceAsset] = Field(default_factory=list, max_length=12)
    performance_profile: PerformanceProfile = PerformanceProfile.BALANCED
    batch_count: int = Field(default=1, ge=1, le=64)
    project_id: str | None = Field(default=None, max_length=128, pattern=r"^[A-Za-z0-9._-]+$")
    shot_id: str | None = Field(default=None, max_length=128, pattern=r"^[A-Za-z0-9._-]+$")
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("first_frame", "last_frame")
    @classmethod
    def optional_paths_are_absolute(cls, value: str | None) -> str | None:
        if value and not Path(value).is_absolute():
            raise ValueError("keyframe paths must be absolute")
        return value

    @field_validator("model_path", "video_vae_path", "audio_vae_path")
    @classmethod
    def optional_model_paths_are_absolute(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        path = Path(cleaned).expanduser()
        if not path.is_absolute():
            raise ValueError("custom model paths must be absolute")
        return str(path.resolve(strict=False))

    @model_validator(mode="after")
    def validate_mode_and_references(self) -> "GenerationRequest":
        pixels = canvas_pixel_count(self.width, self.height)
        if pixels > MAX_CANVAS_PIXELS:
            raise ValueError(
                "canvas area must not exceed "
                f"{MAX_CANVAS_PIXELS} pixels ({MAX_CANVAS_WIDTH}x{MAX_CANVAS_HEIGHT} reference); "
                f"got {self.width}x{self.height} ({pixels} pixels)"
            )
        if (self.frame_count - 5) % 17:
            raise ValueError(
                "frame_count must follow H3 alignment: 5 + 17*n "
                f"({GENERATION_FRAME_COUNT_MIN}..{GENERATION_FRAME_COUNT_MAX})"
            )
        if self.acceleration_mode == AccelerationMode.COMFYUI_COMPAT and self.sampling_preset == SamplingPreset.STANDARD:
            raise ValueError("comfyui_compat acceleration requires a Turbo sampling preset")
        if (
            self.delivery_preset == DeliveryPreset.COVER_720P
            and (self.width, self.height) not in DELIVERY_720P_INTERNAL_CANVASES
        ):
            supported = ", ".join(f"{width}x{height}" for width, height in sorted(DELIVERY_720P_INTERNAL_CANVASES))
            raise ValueError(f"720p_cover requires one of these internal canvases: {supported}")
        if self.sampling_preset == SamplingPreset.STANDARD and self.turbo_lora_strength is not None:
            raise ValueError("turbo_lora_strength is only valid for Turbo sampling presets")
        if self.sampling_preset == SamplingPreset.STANDARD and self.turbo_lora_variant != TurboLoraVariant.AUTO:
            raise ValueError("turbo_lora_variant is only valid for Turbo sampling presets")
        variant_presets = {
            TurboLoraVariant.CKPT500: SamplingPreset.TURBO_QUALITY,
            TurboLoraVariant.CKPT850_EMA: SamplingPreset.TURBO_FAST,
            TurboLoraVariant.LIGHTX2V_RANK21: SamplingPreset.TURBO_FAST,
            TurboLoraVariant.LIGHTX2V_REF_RANK20: SamplingPreset.TURBO_FAST,
        }
        required_preset = variant_presets.get(self.turbo_lora_variant)
        if required_preset is not None and self.sampling_preset != required_preset:
            raise ValueError(f"{self.turbo_lora_variant.value} requires {required_preset.value}")
        if (
            self.turbo_lora_variant == TurboLoraVariant.LIGHTX2V_RANK21
            and self.mode == GenerationMode.REF2VA
            and self.acceleration_mode != AccelerationMode.COMFYUI_COMPAT
        ):
            raise ValueError(
                "lightx2v_rank21 with ref2va requires acceleration_mode=comfyui_compat"
            )
        if self.turbo_lora_variant == TurboLoraVariant.LIGHTX2V_REF_RANK20:
            if self.mode != GenerationMode.REF2VA:
                raise ValueError("lightx2v_ref_rank20 only supports mode=ref2va")
            if self.acceleration_mode != AccelerationMode.COMFYUI_COMPAT:
                raise ValueError(
                    "lightx2v_ref_rank20 requires acceleration_mode=comfyui_compat"
                )
        pictures = sum(ref.kind == AssetKind.PICTURE for ref in self.references)
        videos = sum(ref.kind == AssetKind.VIDEO for ref in self.references)
        audio = sum(ref.kind == AssetKind.AUDIO for ref in self.references)
        if pictures > 9 or videos > 3 or audio > 3:
            raise ValueError("Ref2VA supports at most 9 pictures, 3 videos, and 3 audio clips")
        labels = [ref.label for ref in self.references if ref.label]
        if len(labels) != len(set(labels)):
            raise ValueError("reference labels must be unique")
        counters = {kind: 0 for kind in AssetKind}
        for reference in self.references:
            counters[reference.kind] += 1
            if reference.label:
                expected = f"<{LABEL_PREFIX[reference.kind]} {counters[reference.kind]}>"
                if reference.label != expected:
                    raise ValueError(f"reference labels must be contiguous; expected {expected}")
        if self.mode == GenerationMode.FIRST_FRAME and not self.first_frame:
            raise ValueError("first_frame mode requires first_frame")
        if self.mode == GenerationMode.LAST_FRAME and not self.last_frame:
            raise ValueError("last_frame mode requires last_frame")
        if self.mode == GenerationMode.FIRST_LAST_FRAME and not (self.first_frame and self.last_frame):
            raise ValueError("first_last_frame mode requires both first_frame and last_frame")
        if self.mode == GenerationMode.REF2VA:
            if not self.references:
                raise ValueError("ref2va mode requires at least one reference")
            if audio and not (pictures or videos):
                raise ValueError("audio cannot be the sole Ref2VA reference")
            if self.frame_count > 481 and (videos > 2 or len(self.references) > 11):
                raise ValueError(
                    "long Ref2VA generation reserves one video reference slot for continuation; "
                    "use at most 2 video references and 11 references total"
                )
        elif self.references:
            raise ValueError("reference assets are only valid in ref2va mode")
        if self.mode == GenerationMode.T2V and (self.first_frame or self.last_frame):
            raise ValueError("t2v mode does not accept keyframes")
        if self.mode == GenerationMode.FIRST_FRAME and self.last_frame:
            raise ValueError("first_frame mode does not accept last_frame")
        if self.mode == GenerationMode.LAST_FRAME and self.first_frame:
            raise ValueError("last_frame mode does not accept first_frame")
        if self.mode == GenerationMode.REF2VA and (self.first_frame or self.last_frame):
            raise ValueError("ref2va key images must be supplied as labeled references")
        return self


class PromptAsset(ApiModel):
    id: str = Field(min_length=1, max_length=128)
    kind: AssetKind
    label: str | None = None
    role: AssetRole | None = None
    description: str | None = Field(default=None, max_length=1000)


class PromptProvider(ApiModel):
    type: Literal["offline", "openai_compatible"] = "offline"
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = Field(default=None, exclude=True)
    timeout_seconds: float = Field(default=60.0, ge=1, le=300)

    @field_validator("base_url")
    @classmethod
    def valid_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return value
        normalized = value.strip().rstrip("/")
        parsed = urlsplit(normalized)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must be an absolute HTTP(S) URL")
        return normalized


class PromptCompileRequest(ApiModel):
    mode: GenerationMode
    prompt: str = Field(min_length=1, max_length=30000)
    frame_count: int = Field(default=124, ge=GENERATION_FRAME_COUNT_MIN, le=GENERATION_FRAME_COUNT_MAX)
    project_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9._-]+$",
    )
    assets: list[PromptAsset] = Field(default_factory=list, max_length=12)
    provider: PromptProvider = Field(default_factory=PromptProvider)
    expand: bool = False
    language: str = Field(default="auto", max_length=32)
    style_skill: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-z0-9][a-z0-9-]*$",
    )
    custom_skill_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[a-z0-9][a-z0-9-]*$",
    )
    remote_image_asset_ids: list[str] = Field(default_factory=list, max_length=4)

    @field_validator("frame_count")
    @classmethod
    def aligned_frame_count(cls, value: int) -> int:
        if (value - 5) % 17:
            raise ValueError(
                "frame_count must follow H3 alignment: 5 + 17*n "
                f"({GENERATION_FRAME_COUNT_MIN}..{GENERATION_FRAME_COUNT_MAX})"
            )
        return value

    @model_validator(mode="after")
    def validate_remote_image_selection(self) -> "PromptCompileRequest":
        if not self.remote_image_asset_ids:
            return self
        if not self.project_id:
            raise ValueError("project_id is required for remote image analysis")
        if self.provider.type != "openai_compatible":
            raise ValueError("remote image analysis requires an OpenAI-compatible prompt provider")
        if len(self.remote_image_asset_ids) != len(set(self.remote_image_asset_ids)):
            raise ValueError("remote_image_asset_ids must be unique")
        if any(
            not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", asset_id)
            for asset_id in self.remote_image_asset_ids
        ):
            raise ValueError("remote image asset ids contain unsupported characters")
        declared = {asset.id: asset for asset in self.assets}
        for asset_id in self.remote_image_asset_ids:
            asset = declared.get(asset_id)
            if asset is None:
                raise ValueError(
                    f"remote image asset {asset_id} must also be declared in assets"
                )
            if asset.kind != AssetKind.PICTURE:
                raise ValueError(f"remote image asset {asset_id} must be declared as a picture")
        return self


class DirectorSettingsUpdate(ApiModel):
    enabled: bool = False
    base_url: str = Field(default="", max_length=2048)
    model: str = Field(default="", max_length=256)
    api_key: str | None = Field(default=None, exclude=True)

    @field_validator("base_url")
    @classmethod
    def valid_base_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        if not normalized:
            return ""
        parsed = urlsplit(normalized)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must be an absolute HTTP(S) URL")
        return normalized


class RunningHubSettingsUpdate(ApiModel):
    enabled: bool = False
    api_key: str | None = Field(default=None, exclude=True)


class GpuSettingsUpdate(ApiModel):
    selector: str = Field(default="auto", min_length=1, max_length=160)

    @field_validator("selector")
    @classmethod
    def clean_selector(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("GPU selector cannot be blank")
        return cleaned


class DirectorProviderTestRequest(ApiModel):
    base_url: str | None = Field(default=None, max_length=2048)
    model: str | None = Field(default=None, max_length=256)
    api_key: str | None = Field(default=None, exclude=True)
    timeout_seconds: float = Field(default=30.0, ge=1, le=300)

    @field_validator("base_url")
    @classmethod
    def valid_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().rstrip("/")
        if not normalized:
            return None
        parsed = urlsplit(normalized)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must be an absolute HTTP(S) URL")
        return normalized


class ModelScanRequest(ApiModel):
    paths: list[str] | None = None
    hash_mode: Literal["none", "quick", "sha256"] = "quick"

    @field_validator("paths")
    @classmethod
    def absolute_paths(cls, value: list[str] | None) -> list[str] | None:
        if value and any(not Path(path).is_absolute() for path in value):
            raise ValueError("model scan paths must be absolute")
        return value


class ModelLibraryCreate(ApiModel):
    path: str = Field(min_length=1, max_length=32767)
    name: str | None = Field(default=None, min_length=1, max_length=160)
    layout: Literal["auto", "comfyui", "flat"] = "auto"
    enabled: bool = True
    priority: int = Field(default=100, ge=-1000, le=1000)

    @field_validator("path")
    @classmethod
    def absolute_path(cls, value: str) -> str:
        cleaned = value.strip()
        if not Path(cleaned).expanduser().is_absolute():
            raise ValueError("model library path must be absolute")
        return cleaned

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("model library name cannot be blank")
        return cleaned


class ModelLibraryUpdate(ApiModel):
    name: str | None = Field(default=None, min_length=1, max_length=160)
    layout: Literal["auto", "comfyui", "flat"] | None = None
    enabled: bool | None = None
    priority: int | None = Field(default=None, ge=-1000, le=1000)

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("model library name cannot be blank")
        return cleaned

    @model_validator(mode="after")
    def at_least_one_change(self) -> "ModelLibraryUpdate":
        if not self.model_fields_set:
            raise ValueError("at least one model library field is required")
        return self


class ModelLibraryScanRequest(ApiModel):
    hash_mode: Literal["none", "quick", "sha256"] = "quick"


class ModelLibraryDirectories(ApiModel):
    directories: list[str] = Field(
        default_factory=lambda: [
            "diffusion_models",
            "vae",
            "loras",
            "text_encoders",
        ],
        min_length=1,
        max_length=8,
    )

    @field_validator("directories")
    @classmethod
    def allowed_directories(cls, value: list[str]) -> list[str]:
        allowed = {
            "diffusion_models",
            "unet",
            "checkpoints",
            "vae",
            "loras",
            "Lora",
            "text_encoders",
            "clip",
        }
        if any(item not in allowed for item in value):
            raise ValueError("model directory is not in the ComfyUI scaffold allowlist")
        if len(set(value)) != len(value):
            raise ValueError("model directories must be unique")
        return value


class ModelDownloadCreate(ApiModel):
    artifact_ids: list[str] | None = Field(default=None, max_length=64)
    pack_id: str | None = Field(default=None, min_length=1, max_length=128)
    mode: GenerationMode | None = None
    endpoint: str | None = Field(default=None, max_length=2048)

    @field_validator("artifact_ids")
    @classmethod
    def unique_artifact_ids(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned = list(dict.fromkeys(item.strip() for item in value if item.strip()))
        if len(cleaned) != len(value):
            raise ValueError("artifact_ids must be non-empty and unique")
        if any(not re.fullmatch(r"[A-Za-z0-9._-]+", item) for item in cleaned):
            raise ValueError("artifact ids contain unsupported characters")
        return cleaned

    @field_validator("endpoint")
    @classmethod
    def valid_endpoint(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().rstrip("/")
        parsed = urlsplit(normalized)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("endpoint must be an absolute HTTP(S) URL")
        return normalized


class FirstRunAcceptance(ApiModel):
    accept_eula: bool
    accept_region: bool
    region: str = Field(default="CN", min_length=2, max_length=32)

    @model_validator(mode="after")
    def required_confirmations_are_present(self) -> "FirstRunAcceptance":
        if not self.accept_eula or not self.accept_region:
            raise ValueError("the EULA and applicable-region confirmations are required")
        return self


class GridSplitRequest(ApiModel):
    input_path: str = Field(min_length=1)
    project_id: str = Field(default="default", min_length=1, max_length=80, pattern=r"^[A-Za-z0-9._-]+$")

    @field_validator("input_path")
    @classmethod
    def input_is_absolute(cls, value: str) -> str:
        if not Path(value).is_absolute():
            raise ValueError("input_path must be absolute")
        return value


class LocalAssetImport(ApiModel):
    source_path: str = Field(min_length=1, max_length=4096)
    project_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9._-]+$",
    )
    shot_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9._-]+$",
    )
    kind: AssetKind | None = None

    @field_validator("source_path")
    @classmethod
    def source_is_absolute(cls, value: str) -> str:
        if not Path(value).expanduser().is_absolute():
            raise ValueError("source_path must be absolute")
        return value

    @model_validator(mode="after")
    def shot_belongs_to_project_scope(self) -> "LocalAssetImport":
        if self.shot_id and not self.project_id:
            raise ValueError("shot_id requires project_id")
        return self


class ProjectCreate(ApiModel):
    id: str | None = Field(default=None, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._-]+$")
    name: str = Field(min_length=1, max_length=500)
    description: str = Field(default="", max_length=5000)
    settings: dict[str, Any] = Field(default_factory=dict)


class ProjectPatch(ApiModel):
    name: str | None = Field(default=None, min_length=1, max_length=500)
    description: str | None = Field(default=None, max_length=5000)
    settings: dict[str, Any] | None = None
    archived: bool | None = None


class ShotCreate(ApiModel):
    id: str | None = Field(default=None, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._-]+$")
    position: int | None = Field(default=None, ge=0, le=9999)
    title: str = Field(min_length=1, max_length=500)
    prompt: str = Field(default="", max_length=30000)
    mode: GenerationMode = GenerationMode.T2V
    duration: float = Field(
        default=5,
        ge=GENERATION_DURATION_SECONDS_MIN,
        le=GENERATION_DURATION_SECONDS_MAX,
    )
    status: Literal["draft", "queued", "running", "done", "failed"] = "draft"
    seed: int = Field(default=-1, ge=-1, le=2**63 - 1)
    settings: dict[str, Any] = Field(default_factory=dict)


class ShotPatch(ApiModel):
    position: int | None = Field(default=None, ge=0, le=9999)
    title: str | None = Field(default=None, min_length=1, max_length=500)
    prompt: str | None = Field(default=None, max_length=30000)
    mode: GenerationMode | None = None
    duration: float | None = Field(
        default=None,
        ge=GENERATION_DURATION_SECONDS_MIN,
        le=GENERATION_DURATION_SECONDS_MAX,
    )
    status: Literal["draft", "queued", "running", "done", "failed"] | None = None
    seed: int | None = Field(default=None, ge=-1, le=2**63 - 1)
    settings: dict[str, Any] | None = None


class OutputLibraryPatch(ApiModel):
    favorite: bool | None = None
    rating: int | None = Field(default=None, ge=1, le=5)
    clear_rating: bool = False
    tags: list[str] | None = Field(default=None, max_length=50)

    @field_validator("tags")
    @classmethod
    def clean_tags(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned = list(dict.fromkeys(item.strip() for item in value if item.strip()))
        if any(len(item) > 80 for item in cleaned):
            raise ValueError("tags must not exceed 80 characters")
        return cleaned

    @model_validator(mode="after")
    def rating_action_is_unambiguous(self) -> "OutputLibraryPatch":
        if self.clear_rating and self.rating is not None:
            raise ValueError("rating and clear_rating cannot be used together")
        return self


class AssetPatch(ApiModel):
    position: int | None = Field(default=None, ge=0, le=9999)
    role: AssetRole | None = None
    label: str | None = Field(default=None, max_length=80)
    description: str | None = Field(default=None, max_length=1000)
    use_embedded_audio: bool | None = None
    shot_id: str | None = Field(default=None, max_length=128)
    metadata: dict[str, Any] | None = None

    @field_validator("role", mode="before")
    @classmethod
    def normalize_legacy_role(cls, value: Any) -> Any:
        return {
            "character": "subject",
            "edit_source": "edit",
            "continuation_source": "continuation",
        }.get(value, value)

    @field_validator("label")
    @classmethod
    def valid_optional_label(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return value
        if not re.fullmatch(r"<(Picture|Video|Audio) [1-9][0-9]*>", value):
            raise ValueError("asset labels must look like <Picture N>, <Video N>, or <Audio N>")
        return value


class StorageMigrationPreflight(ApiModel):
    target_root: str = Field(min_length=1, max_length=4096)
    required_bytes: int = Field(default=0, ge=0)

    @field_validator("target_root")
    @classmethod
    def target_is_absolute(cls, value: str) -> str:
        if not Path(value).expanduser().is_absolute():
            raise ValueError("target_root must be absolute")
        return value


class StorageMigrationRequest(StorageMigrationPreflight):
    verify_hashes: bool = True


class RecoveryAdoptRequest(ApiModel):
    paths: list[str] = Field(min_length=1, max_length=500)
    project_id: str | None = Field(default=None, max_length=128)

    @field_validator("paths")
    @classmethod
    def paths_are_absolute(cls, value: list[str]) -> list[str]:
        if any(not Path(item).expanduser().is_absolute() for item in value):
            raise ValueError("recovery paths must be absolute")
        return value


class JobPatch(ApiModel):
    request: GenerationRequest | None = None
    priority: int | None = Field(default=None, ge=-100, le=100)


class ProjectShot(ApiModel):
    id: str = Field(min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=500)
    prompt: str = Field(default="", max_length=30000)
    duration: float = Field(default=5, ge=1, le=60)
    status: Literal["draft", "queued", "running", "done", "failed"] = "draft"
    seed: int = Field(default=-1, ge=-1, le=2**63 - 1)


class ProjectAsset(ApiModel):
    id: str = Field(min_length=1, max_length=128)
    kind: AssetKind
    label: str
    name: str = Field(min_length=1, max_length=1000)
    size: int = Field(default=0, ge=0)
    path: str | None = None
    description: str | None = Field(default=None, max_length=1000)
    use_embedded_audio: bool = False

    @field_validator("path")
    @classmethod
    def optional_path_is_absolute(cls, value: str | None) -> str | None:
        if value and not Path(value).is_absolute():
            raise ValueError("project asset paths must be absolute")
        return value

    @model_validator(mode="after")
    def validate_asset(self) -> "ProjectAsset":
        expected = LABEL_PREFIX[self.kind]
        if not re.fullmatch(rf"<{expected} [1-9][0-9]*>", self.label):
            raise ValueError(f"label for {self.kind.value} must look like <{expected} N>")
        if self.use_embedded_audio and self.kind != AssetKind.VIDEO:
            raise ValueError("use_embedded_audio is only valid for video assets")
        return self


class ProjectState(ApiModel):
    id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._-]+$")
    name: str = Field(min_length=1, max_length=500)
    selected_shot_id: str | None = Field(default=None, max_length=128)
    mode: GenerationMode = GenerationMode.T2V
    performance_profile: PerformanceProfile = PerformanceProfile.BALANCED
    resolution: str = Field(default="864x480", pattern=r"^[0-9]{3,4}x[0-9]{3,4}$")
    duration: float = Field(default=5, ge=1, le=60)
    steps: int = Field(default=20, ge=1, le=GENERATION_STEPS_MAX)
    seed: int = Field(default=-1, ge=-1, le=2**63 - 1)
    seed_locked: bool = True
    shots: list[ProjectShot] = Field(default_factory=list, max_length=500)
    assets: list[ProjectAsset] = Field(default_factory=list, max_length=12)
    created_at: str | None = None
    updated_at: str | None = None

    @model_validator(mode="after")
    def validate_project_state(self) -> "ProjectState":
        shot_ids = [shot.id for shot in self.shots]
        if len(shot_ids) != len(set(shot_ids)):
            raise ValueError("shot ids must be unique within a project")
        if self.selected_shot_id and self.selected_shot_id not in shot_ids:
            raise ValueError("selected_shot_id must identify a project shot")
        asset_ids = [asset.id for asset in self.assets]
        if len(asset_ids) != len(set(asset_ids)):
            raise ValueError("asset ids must be unique within a project")
        counters = {kind: 0 for kind in AssetKind}
        for asset in self.assets:
            counters[asset.kind] += 1
            expected = f"<{LABEL_PREFIX[asset.kind]} {counters[asset.kind]}>"
            if asset.label != expected:
                raise ValueError(f"project asset labels must be contiguous; expected {expected}")
        return self


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"
    INTERRUPTED = "interrupted"


TERMINAL_JOB_STATES = {
    JobStatus.COMPLETED,
    JobStatus.FAILED,
    JobStatus.CANCELED,
    JobStatus.INTERRUPTED,
}
