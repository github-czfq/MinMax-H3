from __future__ import annotations

import os
import secrets
import sys
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .gpu_settings import (
    GPU_SETTINGS_FILENAME,
    configure_cuda_visibility,
    persist_gpu_selector,
    public_gpu_settings,
    read_persisted_gpu_selector,
)
from .model_libraries import MODEL_LIBRARY_DIRECTORIES


StorageMode = Literal["development", "installed", "portable"]


def _nonnegative_float_from_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) and value >= 0 else default


def _default_workspace() -> Path:
    configured = os.getenv("H3_STUDIO_ROOT")
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parents[2]


def _default_storage_mode() -> StorageMode:
    configured = (
        os.getenv("H3_STUDIO_DISTRIBUTION")
        or os.getenv("H3_STORAGE_MODE", "")
    ).strip().casefold()
    if configured in {"development", "installed", "portable"}:
        return configured  # type: ignore[return-value]
    if os.getenv("H3_PORTABLE_ROOT"):
        return "portable"
    return "development"


def _model_roots_from_env() -> tuple[Path, ...]:
    raw = os.getenv("H3_MODEL_ROOTS", "")
    return tuple(Path(part).expanduser() for part in raw.split(";") if part.strip())


def _local_app_data() -> Path:
    configured = os.getenv("LOCALAPPDATA")
    if configured:
        return Path(configured)
    return Path.home() / "AppData" / "Local"


def _videos_dir() -> Path:
    configured = os.getenv("H3_VIDEOS_DIR")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / "Videos"


@dataclass(slots=True)
class BackendSettings:
    workspace_root: Path = field(default_factory=_default_workspace)
    storage_mode: StorageMode = field(default_factory=_default_storage_mode)
    portable_root: Path | None = None
    data_dir: Path | None = None
    library_dir: Path | None = None
    token: str = field(default_factory=lambda: os.getenv("H3_STUDIO_TOKEN") or secrets.token_urlsafe(32))
    model_roots: tuple[Path, ...] = field(default_factory=_model_roots_from_env)
    prompt_template: Path | None = None
    official_prompt_skill: Path | None = None
    custom_prompt_catalog: Path | None = None
    model_catalog_path: Path | None = None
    ffmpeg_path: Path | None = None
    ffprobe_path: Path | None = None
    engine_adapter: str = field(
        default_factory=lambda: os.getenv("H3_ENGINE_ADAPTER", "h3_engine:create_engine")
    )
    engine_config: dict[str, object] = field(default_factory=dict)
    cuda_device: str | None = None
    cuda_visibility: dict[str, object] = field(default_factory=dict, init=False)
    scan_hash_mode: str = "quick"
    job_poll_seconds: float = 0.25
    engine_idle_release_seconds: float | None = None

    def __post_init__(self) -> None:
        self.workspace_root = Path(self.workspace_root).expanduser().resolve()
        if self.storage_mode not in {"development", "installed", "portable"}:
            raise ValueError(f"unsupported storage mode: {self.storage_mode}")

        idle_release_default = 15.0 if self.storage_mode == "portable" else 300.0
        if self.engine_idle_release_seconds is not None:
            try:
                configured_idle_release = float(self.engine_idle_release_seconds)
            except (TypeError, ValueError):
                configured_idle_release = idle_release_default
            if math.isfinite(configured_idle_release) and configured_idle_release >= 0:
                idle_release_default = configured_idle_release
        self.engine_idle_release_seconds = _nonnegative_float_from_env(
            "H3_ENGINE_IDLE_RELEASE_SECONDS",
            idle_release_default,
        )

        configured_portable = self.portable_root or os.getenv("H3_PORTABLE_ROOT")
        if configured_portable:
            self.portable_root = Path(configured_portable).expanduser().resolve()
        elif self.storage_mode == "portable":
            executable = Path(sys.executable).resolve()
            self.portable_root = executable.parent if getattr(sys, "frozen", False) else self.workspace_root

        configured_data = self.data_dir or os.getenv("H3_STUDIO_DATA_DIR")
        if configured_data:
            self.data_dir = Path(configured_data).expanduser().resolve()
        elif self.storage_mode == "installed":
            self.data_dir = (_local_app_data() / "MiniMax H3 Studio").resolve()
        elif self.storage_mode == "portable":
            assert self.portable_root is not None
            self.data_dir = (self.portable_root / "data").resolve()
        else:
            self.data_dir = (self.workspace_root / "data").resolve()

        self.cuda_visibility = configure_cuda_visibility(
            self.gpu_settings_path,
            explicit_selector=self.cuda_device,
        )
        self.cuda_device = str(self.cuda_visibility.get("selector") or "auto")
        self.engine_config.setdefault(
            "cuda_device",
            str(self.cuda_visibility.get("logical_device") or "cuda:0"),
        )

        persisted_library: str | None = None
        storage_config = self.data_dir / "config" / "storage.json"
        if storage_config.is_file():
            try:
                stored = json.loads(storage_config.read_text(encoding="utf-8"))
                candidate = stored.get("library_root") if isinstance(stored, dict) else None
                if candidate and Path(str(candidate)).expanduser().is_absolute():
                    persisted_library = str(candidate)
            except (OSError, ValueError, json.JSONDecodeError):
                persisted_library = None
        configured_library = (
            self.library_dir
            or os.getenv("H3_STUDIO_LIBRARY_DIR_OVERRIDE")
            or persisted_library
            or os.getenv("H3_STUDIO_LIBRARY_DIR")
            or os.getenv("H3_LIBRARY_DIR")
        )
        if configured_library:
            self.library_dir = Path(configured_library).expanduser().resolve()
        elif self.storage_mode == "installed":
            self.library_dir = (_videos_dir() / "MiniMax H3 Studio" / "Library").resolve()
        else:
            self.library_dir = (self.data_dir / "library").resolve()

        configured_template = self.prompt_template or os.getenv("H3_PROMPT_TEMPLATE")
        if configured_template:
            self.prompt_template = Path(configured_template).expanduser().resolve()
        else:
            source_template = (
                self.workspace_root
                / "config"
                / "prompts"
                / "templates"
                / "full-reference-rewrite.txt"
            )
            self.prompt_template = (
                source_template
                if source_template.is_file()
                else self.workspace_root / "prompt-template.md"
            )
        configured_skill = self.official_prompt_skill or os.getenv("H3_OFFICIAL_PROMPT_SKILL")
        self.official_prompt_skill = (
            Path(configured_skill).expanduser().resolve()
            if configured_skill
            else self.workspace_root / "config" / "prompts" / "official" / "minimax-h3"
        )
        configured_custom_catalog = self.custom_prompt_catalog or os.getenv(
            "H3_CUSTOM_PROMPT_CATALOG"
        )
        self.custom_prompt_catalog = (
            Path(configured_custom_catalog).expanduser().resolve()
            if configured_custom_catalog
            else self.workspace_root / "config" / "prompts" / "custom" / "catalog.json"
        )
        configured_catalog = self.model_catalog_path or os.getenv("H3_MODEL_CATALOG")
        self.model_catalog_path = (
            Path(configured_catalog).expanduser().resolve()
            if configured_catalog
            else self.workspace_root / "config" / "models.json"
        )
        self.model_roots = tuple(Path(path).expanduser().resolve() for path in self.model_roots)
        if self.ffmpeg_path:
            self.ffmpeg_path = Path(self.ffmpeg_path).expanduser().resolve()
        if self.ffprobe_path:
            self.ffprobe_path = Path(self.ffprobe_path).expanduser().resolve()

    @property
    def state_dir(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "state"

    @property
    def database_path(self) -> Path:
        assert self.data_dir is not None
        legacy = self.data_dir / "h3_studio.sqlite3"
        if legacy.exists():
            return legacy
        return self.state_dir / "library.sqlite3"

    @property
    def output_dir(self) -> Path:
        assert self.library_dir is not None
        return self.library_dir / "projects" / "legacy-import" / "shots" / "unassigned" / "jobs"

    @property
    def managed_model_dir(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "models"

    @property
    def cache_dir(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "cache"

    @property
    def log_dir(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "logs"

    @property
    def backup_dir(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "backups"

    @property
    def crash_report_dir(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "crash-reports"

    @property
    def asset_dir(self) -> Path:
        assert self.library_dir is not None
        return self.library_dir / "projects"

    @property
    def trash_dir(self) -> Path:
        assert self.library_dir is not None
        return self.library_dir / ".trash"

    @property
    def director_settings_path(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "config" / "director_api.json"

    @property
    def runninghub_settings_path(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "config" / "runninghub_api.json"

    @property
    def model_libraries_path(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "config" / "model-libraries.json"

    @property
    def gpu_settings_path(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "config" / GPU_SETTINGS_FILENAME

    def ensure_directories(self) -> None:
        assert self.data_dir is not None
        assert self.library_dir is not None
        for path in (
            self.state_dir,
            self.library_dir,
            self.output_dir,
            self.managed_model_dir,
            self.cache_dir,
            self.log_dir,
            self.backup_dir,
            self.crash_report_dir,
            self.trash_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
        for directory in MODEL_LIBRARY_DIRECTORIES:
            (self.managed_model_dir / directory).mkdir(parents=True, exist_ok=True)

    def persist_library_dir(self, path: Path) -> Path:
        assert self.data_dir is not None
        target = Path(path).expanduser().resolve()
        config_dir = self.data_dir / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        destination = config_dir / "storage.json"
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(
                {"version": 1, "library_root": str(target)},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        temporary.replace(destination)
        self.library_dir = target
        return target

    def gpu_settings(self) -> dict[str, object]:
        persisted = read_persisted_gpu_selector(self.gpu_settings_path)
        return public_gpu_settings(
            self.cuda_visibility,
            persisted_selector=persisted or self.cuda_device,
            restart_required=bool(persisted and persisted != self.cuda_device),
        )

    def persist_cuda_device(self, selector: object) -> dict[str, object]:
        normalized = persist_gpu_selector(self.gpu_settings_path, selector)
        restart_required = normalized != self.cuda_device
        return public_gpu_settings(
            self.cuda_visibility,
            persisted_selector=normalized,
            restart_required=restart_required,
        )
