from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import httpx
from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import ValidationError
from .asset_tools import AssetProcessingError, import_asset_bytes, import_asset_path, split_image_grid
from .auth import authenticate_websocket, require_bearer, require_query_token
from .canvas import canvas_policy_payload
from .config import BackendSettings
from .database import Database
from .director_settings import (
    CredentialStore,
    DirectorCredentialError,
    DirectorSettingsError,
    DirectorSettingsStore,
)
from .engine_adapter import EngineFacade
from .events import EventHub
from .hardware import HardwareMonitor
from .jobs import JobConflictError, JobManager, _migrate_legacy_retry_request
from .library import LibraryError, LibraryService
from .model_downloads import ModelDownloadError, ModelDownloadManager
from .model_libraries import ModelLibraryRegistry, is_within_root
from .model_resolver import ModelResolver, cached_model_record_matches_file
from .prompt_compiler import PromptCompilationError, PromptCompiler
from .runninghub import (
    CredentialStore as RunningHubCredentialStore,
    RunningHubCredentialError,
    RunningHubImageService,
    RunningHubSettingsError,
    RunningHubSettingsStore,
    RunningHubUploadError,
)
from .schemas import (
    AccelerationMode,
    AssetKind,
    AssetPatch,
    DirectorProviderTestRequest,
    DirectorSettingsUpdate,
    FirstRunAcceptance,
    GENERATION_DURATION_SECONDS_MAX,
    GENERATION_DURATION_SECONDS_MIN,
    GENERATION_FRAME_COUNT_MAX,
    GENERATION_FRAME_COUNT_MIN,
    GENERATION_STEPS_MAX,
    GenerationMode,
    GenerationRequest,
    GpuSettingsUpdate,
    GridSplitRequest,
    JobPatch,
    JobStatus,
    LocalAssetImport,
    ModelDownloadCreate,
    ModelLibraryCreate,
    ModelLibraryDirectories,
    ModelLibraryScanRequest,
    ModelLibraryUpdate,
    ModelScanRequest,
    OutputLibraryPatch,
    ProjectCreate,
    ProjectPatch,
    PromptCompileRequest,
    RecoveryAdoptRequest,
    RunningHubSettingsUpdate,
    SamplingPreset,
    ShotCreate,
    ShotPatch,
    StorageMigrationPreflight,
    StorageMigrationRequest,
    TERMINAL_JOB_STATES,
    TurboLoraVariant,
)
from .storage import StorageError, StorageLayout


LOGGER = logging.getLogger(__name__)
FIRST_RUN_EULA_VERSION = "1"

STUDIO_COMMON_MODEL_KEYS = (
    "video_vae",
    "audio_vae",
    "qwen_nvfp4",
    "qwen_config",
    "qwen_tokenizer",
    "qwen_tokenizer_config",
    "qwen_preprocessor_config",
    "qwen_vocab",
)
STUDIO_MODE_MODEL_POLICY = {
    GenerationMode.T2V: (AccelerationMode.NATIVE, "fl2va_pruned_int8"),
    GenerationMode.FIRST_FRAME: (AccelerationMode.NATIVE, "fl2va_pruned_int8"),
    GenerationMode.LAST_FRAME: (AccelerationMode.NATIVE, "fl2va_pruned_int8"),
    GenerationMode.FIRST_LAST_FRAME: (AccelerationMode.NATIVE, "fl2va_pruned_int8"),
    GenerationMode.REF2VA: (AccelerationMode.COMFYUI_COMPAT, "ref2va_full_int8"),
}
STUDIO_LORA_MODEL_POLICY = {
    TurboLoraVariant.LIGHTX2V_RANK21: (SamplingPreset.TURBO_FAST, "turbo_lightx2v_rank21"),
    TurboLoraVariant.LIGHTX2V_REF_RANK20: (
        SamplingPreset.TURBO_FAST,
        "turbo_lightx2v_ref_rank20",
    ),
    TurboLoraVariant.CKPT850_EMA: (SamplingPreset.TURBO_FAST, "turbo_ema_ckpt850"),
    TurboLoraVariant.CKPT500: (SamplingPreset.TURBO_QUALITY, "turbo_ckpt500"),
}
PREVIEW_MEDIA_TYPES = {
    ".avif": "image/avif",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".webp": "image/webp",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
}


def _log_event(level: int, event: str, **fields: Any) -> None:
    LOGGER.log(
        level,
        "%s",
        json.dumps(
            {"event": event, **fields},
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ),
    )


def _preview_file_response(path_value: str | None, *, missing_detail: str) -> FileResponse:
    path = Path(path_value).expanduser().resolve() if path_value else None
    if not path or not path.is_file():
        raise HTTPException(status_code=404, detail=missing_detail)
    media_type = PREVIEW_MEDIA_TYPES.get(path.suffix.casefold())
    if media_type is None:
        raise HTTPException(status_code=415, detail="media type is not previewable")
    return FileResponse(
        path,
        media_type=media_type,
        filename=None,
        headers={"Cache-Control": "private, max-age=31536000, immutable"},
    )


def _validate_input_files(generation: GenerationRequest) -> None:
    paths: list[tuple[str, str | None]] = [
        ("first_frame", generation.first_frame),
        ("last_frame", generation.last_frame),
    ]
    paths.extend((f"references[{index}].path", asset.path) for index, asset in enumerate(generation.references))
    missing = [name for name, value in paths if value and not Path(value).is_file()]
    if missing:
        raise HTTPException(
            status_code=422,
            detail={"code": "missing_input_files", "fields": missing},
        )


def _validate_studio_policy(generation: GenerationRequest) -> tuple[str, ...]:
    mode_policy = STUDIO_MODE_MODEL_POLICY.get(generation.mode)
    if mode_policy is None:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "unsupported_generation_mode",
                "message": f"Unsupported Studio generation mode: {generation.mode}",
            },
        )
    expected_acceleration, dit_key = mode_policy
    if generation.acceleration_mode != expected_acceleration:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "studio_execution_policy_mismatch",
                "field": "acceleration_mode",
                "mode": generation.mode.value,
                "expected": expected_acceleration.value,
                "actual": generation.acceleration_mode.value,
                "message": (
                    f"{generation.mode.value} requires acceleration_mode="
                    f"{expected_acceleration.value}"
                ),
            },
        )

    lora_policy = STUDIO_LORA_MODEL_POLICY.get(generation.turbo_lora_variant)
    if lora_policy is None:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "studio_lora_required",
                "field": "turbo_lora_variant",
                "allowed": [variant.value for variant in STUDIO_LORA_MODEL_POLICY],
                "message": "Select an explicit supported Studio LoRA before generation.",
            },
        )
    expected_preset, lora_key = lora_policy
    if generation.sampling_preset != expected_preset:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "studio_lora_policy_mismatch",
                "field": "sampling_preset",
                "lora": generation.turbo_lora_variant.value,
                "expected": expected_preset.value,
                "actual": generation.sampling_preset.value,
                "message": (
                    f"{generation.turbo_lora_variant.value} requires sampling_preset="
                    f"{expected_preset.value}"
                ),
            },
        )
    if generation.turbo_lora_strength is None:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "studio_lora_strength_required",
                "field": "turbo_lora_strength",
                "lora": generation.turbo_lora_variant.value,
                "message": "An explicit LoRA strength is required; no default will be inferred.",
            },
        )
    return (dit_key, *STUDIO_COMMON_MODEL_KEYS, lora_key)


def _path_identity(value: str) -> str:
    return os.path.normcase(str(Path(value).expanduser().resolve()))


def _gpu_diagnostics() -> dict[str, Any]:
    command = shutil.which("nvidia-smi")
    if not command:
        return {"available": False, "reason": "nvidia-smi not found"}
    try:
        completed = subprocess.run(
            [
                command,
                "--query-gpu=name,driver_version,memory.total,memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        devices = []
        for index, line in enumerate(completed.stdout.splitlines()):
            fields = [field.strip() for field in line.split(",")]
            if len(fields) >= 5:
                devices.append(
                    {
                        "index": index,
                        "name": fields[0],
                        "driver_version": fields[1],
                        "memory_total_mib": int(fields[2]),
                        "memory_free_mib": int(fields[3]),
                        "compute_capability": fields[4],
                    }
                )
        return {"available": bool(devices), "devices": devices}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}


def _turbo_is_enabled(engine_capabilities: dict[str, Any]) -> bool:
    explicit = engine_capabilities.get("turbo_enabled")
    if explicit is not None:
        return bool(explicit)
    turbo = engine_capabilities.get("profiles", {}).get("turbo", {})
    return bool(turbo.get("enabled", False)) if isinstance(turbo, dict) else False


def create_app(
    settings: BackendSettings | None = None,
    *,
    engine: Any | None = None,
    credential_store: CredentialStore | None = None,
    runninghub_credential_store: RunningHubCredentialStore | None = None,
) -> FastAPI:
    settings = settings or BackendSettings()
    settings.ensure_directories()
    model_libraries = ModelLibraryRegistry(
        settings.model_libraries_path,
        settings.managed_model_dir,
        settings.model_roots,
    )
    settings.model_roots = model_libraries.external_enabled_paths()
    engine_config = dict(settings.engine_config)
    engine_config.setdefault("require_verified_models", settings.storage_mode == "installed")
    settings.engine_config = {
        **engine_config,
        "data_dir": str(settings.data_dir),
        "output_dir": str(settings.output_dir),
        "model_roots": [str(path) for path in model_libraries.enabled_paths()],
    }
    ready_model_installation_statuses = frozenset(
        {"verified"}
        if bool(settings.engine_config.get("require_verified_models"))
        else {"verified", "size_match"}
    )
    storage_layout = StorageLayout(
        settings.data_dir,
        settings.library_dir,
        settings.trash_dir,
        settings.storage_mode,
    )
    database = Database(settings.database_path, storage_layout)
    event_hub = EventHub()
    engine_facade = EngineFacade(settings, engine)
    resolver = ModelResolver(
        database,
        model_libraries.enabled_paths(),
        catalog_path=settings.model_catalog_path,
    )
    catalog_engine_root = settings.workspace_root / "engine"
    if not catalog_engine_root.is_dir():
        catalog_engine_root = Path(__file__).resolve().parents[2] / "engine"
    model_downloads = ModelDownloadManager(
        database,
        resolver,
        engine_facade,
        event_hub,
        manifest_path=settings.model_catalog_path,
        managed_model_dir=settings.managed_model_dir,
        engine_root=catalog_engine_root,
        model_libraries=model_libraries,
        poll_seconds=settings.job_poll_seconds,
    )
    director_settings = DirectorSettingsStore(settings.director_settings_path, credential_store)
    runninghub_settings = RunningHubSettingsStore(
        settings.runninghub_settings_path,
        runninghub_credential_store,
    )
    compiler = PromptCompiler(
        settings.prompt_template,
        director_settings,
        official_skill_dir=settings.official_prompt_skill,
        custom_skill_catalog=settings.custom_prompt_catalog,
        workspace_root=settings.workspace_root,
    )
    runninghub_images = RunningHubImageService(runninghub_settings, database, storage_layout)
    manager = JobManager(
        database,
        engine_facade,
        event_hub,
        str(settings.library_dir),
        poll_seconds=settings.job_poll_seconds,
        engine_idle_release_seconds=settings.engine_idle_release_seconds,
    )
    hardware_monitor = HardwareMonitor(settings.data_dir)
    library = LibraryService(database, storage_layout, settings.cache_dir / "project-packages")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        startup_started = time.perf_counter()
        _log_event(
            logging.INFO,
            "backend_startup_started",
            model_root_count=len(model_libraries.enabled_paths()),
            storage_mode=settings.storage_mode,
        )
        try:
            needs_migration = await asyncio.to_thread(database.needs_product_migration)
            if needs_migration:
                stamp = settings.database_path.stat().st_mtime_ns
                await asyncio.to_thread(
                    database.backup_to,
                    settings.backup_dir / f"library-pre-product-{stamp}.sqlite3",
                )
            recovered = await asyncio.to_thread(database.initialize)
            indexed_legacy_outputs = await asyncio.to_thread(database.migrate_legacy_history)
            engine_load_started = time.perf_counter()
            await asyncio.to_thread(engine_facade.load)
            engine_load_ms = round((time.perf_counter() - engine_load_started) * 1000, 1)
            _log_event(
                logging.INFO if engine_facade.available else logging.WARNING,
                "engine_readiness",
                elapsed_ms=engine_load_ms,
                ready=engine_facade.available,
            )
            app.state.recovered_jobs = recovered
            app.state.indexed_legacy_outputs = indexed_legacy_outputs
            await manager.start()
            await model_downloads.start()
            _log_event(
                logging.INFO,
                "backend_startup_completed",
                elapsed_ms=round((time.perf_counter() - startup_started) * 1000, 1),
                engine_ready=engine_facade.available,
                indexed_legacy_outputs=int(indexed_legacy_outputs),
                recovered_jobs=int(recovered),
            )
            yield
        except Exception as exc:
            _log_event(
                logging.ERROR,
                "backend_startup_failed",
                elapsed_ms=round((time.perf_counter() - startup_started) * 1000, 1),
                error_type=type(exc).__name__,
            )
            raise
        finally:
            shutdown_started = time.perf_counter()
            _log_event(logging.INFO, "backend_shutdown_started")
            try:
                await model_downloads.stop()
            finally:
                try:
                    await manager.stop()
                finally:
                    try:
                        # H3Engine.close releases the resident pipeline and
                        # MMGP cache after all background workers have stopped.
                        await asyncio.to_thread(engine_facade.close)
                    finally:
                        database.close()
            _log_event(
                logging.INFO,
                "backend_shutdown_completed",
                elapsed_ms=round((time.perf_counter() - shutdown_started) * 1000, 1),
            )

    app = FastAPI(
        title="MiniMax H3 Studio local API",
        version="0.5.0-beta.1",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "tauri://localhost",
            "http://tauri.localhost",
            "http://localhost:1420",
            "http://127.0.0.1:1420",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=[
            "Authorization", "Content-Type", "X-H3-Filename", "X-H3-Project-Id",
            "X-H3-Shot-Id", "X-H3-Asset-Kind",
        ],
    )
    app.state.settings = settings
    app.state.database = database
    app.state.events = event_hub
    app.state.engine = engine_facade
    app.state.model_libraries = model_libraries
    app.state.model_resolver = resolver
    app.state.model_downloads = model_downloads
    app.state.director_settings = director_settings
    app.state.runninghub_settings = runninghub_settings
    app.state.runninghub_images = runninghub_images
    app.state.prompt_compiler = compiler
    app.state.job_manager = manager
    app.state.hardware_monitor = hardware_monitor
    app.state.storage = storage_layout
    app.state.library = library

    router = APIRouter(prefix="/v1", dependencies=[Depends(require_bearer)])

    async def require_model_library_idle() -> None:
        running = await asyncio.to_thread(
            database.list_jobs,
            status=JobStatus.RUNNING,
            limit=1,
        )
        if running:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "model_roots_busy",
                    "message": "Model libraries cannot change while a generation job is running.",
                    "job_id": running[0]["id"],
                },
            )

    async def sync_model_library_roots() -> dict[str, Any]:
        paths = model_libraries.enabled_paths()
        settings.model_roots = model_libraries.external_enabled_paths()
        await asyncio.to_thread(resolver.set_default_roots, paths)
        return await asyncio.to_thread(
            engine_facade.set_model_roots,
            [str(path) for path in paths],
        )

    def _record_is_under_root(record: dict[str, Any], root: Path) -> bool:
        try:
            Path(str(record["path"])).resolve().relative_to(root.resolve())
            return True
        except (KeyError, OSError, ValueError):
            return False

    async def record_library_scan_counts(result: dict[str, Any], roots: list[Path]) -> None:
        records = result.get("models", []) if isinstance(result, dict) else []
        for root in roots:
            library_id = model_libraries.library_id_for_path(root)
            if library_id is None:
                continue
            count = sum(
                1
                for record in records
                if isinstance(record, dict) and _record_is_under_root(record, root)
            )
            await asyncio.to_thread(model_libraries.record_scan, library_id, count)

    async def run_model_scan(
        roots: list[Path],
        hash_mode: str,
        *,
        scope: str,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        _log_event(
            logging.INFO,
            "model_scan_started",
            hash_mode=hash_mode,
            root_count=len(roots),
            scope=scope,
        )
        paths = [str(path) for path in roots]
        try:
            local_result = await asyncio.to_thread(resolver.scan, roots, hash_mode)
            await record_library_scan_counts(local_result, roots)
            engine_validation = await asyncio.to_thread(
                engine_facade.scan_models,
                paths,
                verified_records=(
                    local_result.get("models", [])
                    if hash_mode == "sha256"
                    else None
                ),
            )
        except Exception as exc:
            _log_event(
                logging.ERROR,
                "model_scan_failed",
                elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
                error_type=type(exc).__name__,
                hash_mode=hash_mode,
                root_count=len(roots),
                scope=scope,
            )
            raise
        models = local_result.get("models", []) if isinstance(local_result, dict) else []
        missing_roots = (
            local_result.get("missing_roots", [])
            if isinstance(local_result, dict)
            else []
        )
        _log_event(
            logging.INFO,
            "model_scan_completed",
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
            engine_ready=engine_facade.available,
            hash_mode=hash_mode,
            missing_root_count=len(missing_roots) if isinstance(missing_roots, list) else 0,
            model_count=len(models) if isinstance(models, list) else 0,
            root_count=len(roots),
            scanned_file_count=int(local_result.get("scanned", 0)),
            scope=scope,
            skipped_partial_count=int(local_result.get("skipped_partial", 0)),
        )
        return {**local_result, "engine_validation": engine_validation}

    def first_run_acceptance() -> dict[str, Any]:
        required = settings.storage_mode in {"installed", "portable"}
        stored = database.get_setting("first_run.acceptance", {})
        if not isinstance(stored, dict):
            stored = {}
        accepted = (not required) or (
            stored.get("eula_version") == FIRST_RUN_EULA_VERSION
            and bool(stored.get("accept_eula"))
            and bool(stored.get("accept_region"))
        )
        return {
            "required": required,
            "accepted": accepted,
            "eula_version": FIRST_RUN_EULA_VERSION,
            "acceptance": stored if required else None,
        }

    def require_first_run_acceptance() -> None:
        if not first_run_acceptance()["accepted"]:
            raise HTTPException(
                status_code=status.HTTP_428_PRECONDITION_REQUIRED,
                detail={
                    "code": "first_run_acceptance_required",
                    "message": "accept the EULA and applicable-region notice before downloading models or generating video",
                },
            )

    async def first_run_report() -> dict[str, Any]:
        acceptance = await asyncio.to_thread(first_run_acceptance)
        hardware, gpu = await asyncio.gather(
            asyncio.to_thread(hardware_monitor.snapshot),
            asyncio.to_thread(_gpu_diagnostics),
        )
        try:
            catalog = await asyncio.to_thread(model_downloads.catalog_summary)
        except ModelDownloadError as exc:
            catalog = {"available": False, "artifacts": [], "error": str(exc)}

        artifacts = catalog.get("artifacts", []) if isinstance(catalog, dict) else []
        installed_artifacts = sum(
            1
            for artifact in artifacts
            if isinstance(artifact, dict)
            and isinstance(artifact.get("installation"), dict)
            and artifact["installation"].get("status") in ready_model_installation_statuses
        )
        memory = hardware.get("memory", {}) if isinstance(hardware, dict) else {}
        devices = gpu.get("devices", []) if isinstance(gpu, dict) else []
        primary_gpu = devices[0] if devices else {}
        total_memory = int(memory.get("total_bytes") or 0)
        total_vram_mib = int(primary_gpu.get("memory_total_mib") or 0)
        disk = shutil.disk_usage(settings.data_dir)
        ffmpeg = settings.ffmpeg_path or shutil.which("ffmpeg.exe") or shutil.which("ffmpeg")
        ffprobe = settings.ffprobe_path or shutil.which("ffprobe.exe") or shutil.which("ffprobe")
        release_required = settings.storage_mode in {"installed", "portable"}
        try:
            python_bundled = Path(sys.executable).resolve().is_relative_to(settings.workspace_root.resolve())
        except (OSError, ValueError):
            python_bundled = False
        if not release_required:
            python_bundled = True

        if total_vram_mib >= 16000 and total_memory >= 96 * 1024**3:
            hardware_tier = "full_720p"
        elif total_vram_mib >= 11800:
            hardware_tier = "stable_480p"
        else:
            hardware_tier = "experimental"

        return {
            **acceptance,
            "storage_mode": settings.storage_mode,
            "checks": {
                "runtime": {
                    "ok": python_bundled and bool(ffmpeg) and bool(ffprobe),
                    "python": sys.version.split()[0],
                    "python_bundled": python_bundled,
                    "ffmpeg": str(ffmpeg) if ffmpeg else None,
                    "ffprobe": str(ffprobe) if ffprobe else None,
                    "system_fallback_allowed": not release_required,
                },
                "webview2": {
                    "ok": os.name == "nt",
                    "active": True,
                    "message": "The Windows UI is active; the installer also carries the offline WebView2 runtime.",
                },
                "hardware": {
                    "ok": bool(devices) and total_memory > 0,
                    "tier": hardware_tier,
                    "gpu": primary_gpu,
                    "memory_total_bytes": total_memory,
                    "disk_free_bytes": disk.free,
                    "disk_total_bytes": disk.total,
                    "recommended_720p": hardware_tier == "full_720p",
                },
                "models": {
                    "ok": bool(artifacts) and installed_artifacts == len(artifacts),
                    "installed": installed_artifacts,
                    "total": len(artifacts),
                    "managed_model_dir": str(settings.managed_model_dir),
                    "error": catalog.get("error") if isinstance(catalog, dict) else None,
                },
            },
        }

    async def validate_project_scope(generation: GenerationRequest) -> None:
        if generation.shot_id and not generation.project_id:
            raise HTTPException(status_code=422, detail="shot_id requires project_id")
        if generation.project_id:
            project = await asyncio.to_thread(database.get_project, generation.project_id)
            if not project:
                raise HTTPException(status_code=404, detail="generation project not found")
        if generation.shot_id:
            shot = await asyncio.to_thread(
                database.get_shot,
                generation.project_id,
                generation.shot_id,
            )
            if not shot:
                raise HTTPException(status_code=404, detail="generation shot not found")

    async def validate_registered_inputs(generation: GenerationRequest) -> None:
        keyed_inputs = (
            ("first_frame", generation.first_frame),
            ("last_frame", generation.last_frame),
        )
        if not any(path for _, path in keyed_inputs) and not generation.references:
            return
        if not generation.project_id:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "generation_project_scope_required",
                    "message": "Keyframes and references must belong to an explicit project.",
                },
            )

        project_assets = await asyncio.to_thread(database.list_assets, generation.project_id)
        project_assets_by_path = {
            _path_identity(str(asset["path"])): asset
            for asset in project_assets
            if asset.get("path")
        }
        for field, path in keyed_inputs:
            if not path:
                continue
            record = project_assets_by_path.get(_path_identity(path))
            if not record:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "asset_project_mismatch",
                        "field": field,
                        "project_id": generation.project_id,
                        "message": f"{field} is not a registered asset of this project.",
                    },
                )
            if record.get("kind") != AssetKind.PICTURE.value:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "asset_kind_mismatch",
                        "field": field,
                        "asset_id": record.get("id"),
                        "expected": AssetKind.PICTURE.value,
                        "actual": record.get("kind"),
                    },
                )

        if not generation.references:
            return
        reference_records = await asyncio.gather(
            *(asyncio.to_thread(database.get_asset, reference.id) for reference in generation.references)
        )
        for index, (reference, record) in enumerate(zip(generation.references, reference_records, strict=True)):
            field = f"references[{index}]"
            if not record:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "asset_not_registered",
                        "field": field,
                        "asset_id": reference.id,
                        "message": "Reference asset is not registered in the backend library.",
                    },
                )
            if record.get("project_id") != generation.project_id:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "asset_project_mismatch",
                        "field": field,
                        "asset_id": reference.id,
                        "project_id": generation.project_id,
                        "message": "Reference asset belongs to a different project.",
                    },
                )
            if record.get("kind") != reference.kind.value:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "asset_kind_mismatch",
                        "field": field,
                        "asset_id": reference.id,
                        "expected": record.get("kind"),
                        "actual": reference.kind.value,
                    },
                )
            record_path = str(record.get("path") or "")
            if not record_path or _path_identity(record_path) != _path_identity(reference.path):
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "asset_path_mismatch",
                        "field": f"{field}.path",
                        "asset_id": reference.id,
                        "message": "Reference path does not match the registered backend asset.",
                    },
                )

    async def validate_selected_models(
        generation: GenerationRequest,
        required: tuple[str, ...],
    ) -> set[str]:
        selections = (
            (
                "model_path",
                generation.model_path,
                "dit",
                "ref2va" if generation.mode == GenerationMode.REF2VA else "fl2va",
                required[0],
            ),
            ("video_vae_path", generation.video_vae_path, "vae_video", "h3_video_vae", "video_vae"),
            ("audio_vae_path", generation.audio_vae_path, "vae_audio", "h3_audio_vae", "audio_vae"),
        )
        requested = [selection for selection in selections if selection[1]]
        if not requested:
            return set()

        records = await asyncio.to_thread(database.list_models)
        records_by_path = {
            _path_identity(str(record["path"])): record
            for record in records
            if record.get("path")
        }
        enabled_roots = tuple(model_libraries.enabled_paths())
        overridden: set[str] = set()
        for field, raw_path, expected_role, expected_family, artifact_id in requested:
            assert raw_path is not None
            try:
                path = Path(raw_path).expanduser().resolve(strict=True)
                stat_result = path.stat()
            except (OSError, RuntimeError) as exc:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "selected_model_missing",
                        "field": field,
                        "path": raw_path,
                        "message": f"The selected model file is unavailable: {raw_path}",
                    },
                ) from exc
            if not path.is_file():
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "selected_model_missing",
                        "field": field,
                        "path": str(path),
                        "message": "The selected model path is not a file.",
                    },
                )
            if not any(is_within_root(path, root) for root in enabled_roots):
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "selected_model_library_disabled",
                        "field": field,
                        "path": str(path),
                        "message": "Select a model from an enabled registered model library.",
                        "action": "open_models",
                    },
                )

            record = records_by_path.get(_path_identity(str(path)))
            if record is None:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "selected_model_not_scanned",
                        "field": field,
                        "path": str(path),
                        "message": "Scan this model library before selecting the file.",
                        "action": "scan_models",
                    },
                )
            if not cached_model_record_matches_file(record, stat_result):
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "selected_model_scan_stale",
                        "field": field,
                        "path": str(path),
                        "message": "The selected model changed after its last scan. Scan the library again.",
                        "action": "scan_models",
                    },
                )
            if record.get("error") or record.get("compatibility") == "invalid":
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "selected_model_invalid",
                        "field": field,
                        "path": str(path),
                        "message": str(record.get("error") or "The selected model could not be inspected."),
                        "model": record,
                    },
                )
            quantization = (record.get("metadata") or {}).get("quantization")
            if record.get("compatibility") == "unsupported" or (
                isinstance(quantization, dict)
                and quantization.get("runtime_supported") is False
            ):
                reason = (
                    quantization.get("reason")
                    if isinstance(quantization, dict)
                    else None
                )
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "selected_model_runtime_unsupported",
                        "field": field,
                        "path": str(path),
                        "formats": (
                            quantization.get("unsupported_formats", [])
                            if isinstance(quantization, dict)
                            else []
                        ),
                        "message": str(
                            reason
                            or "The selected model format is not supported by the direct runtime."
                        ),
                        "action": "open_models",
                    },
                )
            if record.get("role") != expected_role or record.get("family") != expected_family:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "selected_model_role_mismatch",
                        "field": field,
                        "path": str(path),
                        "expected_role": expected_role,
                        "actual_role": record.get("role"),
                        "expected_family": expected_family,
                        "actual_family": record.get("family"),
                        "mode": generation.mode.value,
                        "message": "The selected model does not match this generation role or mode.",
                    },
                )
            overridden.add(artifact_id)
        return overridden

    async def validate_model_readiness(
        required: tuple[str, ...],
        overridden: set[str] | None = None,
    ) -> None:
        try:
            catalog = await asyncio.to_thread(model_downloads.catalog_summary)
        except ModelDownloadError as exc:
            # Development tests and queue-only development sessions may use a
            # deliberately missing engine/catalog. Keep those jobs queueable;
            # release distributions and a live engine remain strict below.
            if settings.storage_mode == "development" and not engine_facade.available:
                return
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "studio_model_catalog_unavailable",
                    "message": str(exc),
                    "action": "open_models",
                },
            ) from exc
        artifacts = catalog.get("artifacts", []) if isinstance(catalog, dict) else []
        installed = {
            str(artifact.get("id"))
            for artifact in artifacts
            if isinstance(artifact, dict)
            and isinstance(artifact.get("installation"), dict)
            and artifact["installation"].get("status") in ready_model_installation_statuses
        }
        selected_overrides = overridden or set()
        missing = [
            artifact_id
            for artifact_id in required
            if artifact_id not in installed and artifact_id not in selected_overrides
        ]
        if missing:
            # A development-only queue test may intentionally omit both the
            # catalog scan and the GPU adapter. Keep that lightweight workflow
            # queueable; real engines and all release distributions stay strict.
            if settings.storage_mode == "development" and not engine_facade.available:
                return
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "studio_models_not_ready",
                    "message": "Install the exact model files required by this mode and LoRA.",
                    "required": list(required),
                    "missing": missing,
                    "action": "open_models",
                },
            )

    async def validate_generation_submission(generation: GenerationRequest) -> None:
        required_models = _validate_studio_policy(generation)
        _validate_input_files(generation)
        await validate_project_scope(generation)
        await validate_registered_inputs(generation)
        selected_overrides = await validate_selected_models(generation, required_models)
        await validate_model_readiness(required_models, selected_overrides)
        if generation.performance_profile.value == "turbo":
            engine_caps = await asyncio.to_thread(engine_facade.capabilities)
            if not _turbo_is_enabled(engine_caps):
                raise HTTPException(
                    status_code=409,
                    detail={
                        "code": "turbo_not_qualified",
                        "message": "Turbo is locked until the local benchmark and quality gate pass.",
                    },
                )

    @router.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        db = await asyncio.to_thread(database.diagnostics)
        return {
            "status": "ok" if db["integrity"] == "ok" else "degraded",
            "version": app.version,
            "database": "ready" if db["integrity"] == "ok" else "error",
            "engine": "ready" if engine_facade.available else "unavailable",
            "recovered_jobs": getattr(request.app.state, "recovered_jobs", 0),
            "indexed_legacy_outputs": getattr(request.app.state, "indexed_legacy_outputs", 0),
        }

    @router.get("/first-run")
    async def get_first_run() -> dict[str, Any]:
        return await first_run_report()

    @router.post("/first-run/check")
    async def check_first_run() -> dict[str, Any]:
        return await first_run_report()

    @router.post("/first-run/accept")
    async def accept_first_run(payload: FirstRunAcceptance) -> dict[str, Any]:
        record = {
            "eula_version": FIRST_RUN_EULA_VERSION,
            "accept_eula": payload.accept_eula,
            "accept_region": payload.accept_region,
            "region": payload.region,
            "accepted_at": datetime.now(timezone.utc).isoformat(),
            "application_version": app.version,
        }
        await asyncio.to_thread(database.set_setting, "first_run.acceptance", record)
        return await first_run_report()

    @router.get("/capabilities")
    async def capabilities() -> dict[str, Any]:
        engine_caps = await asyncio.to_thread(engine_facade.capabilities)
        turbo_enabled = _turbo_is_enabled(engine_caps)
        return {
            "modes": ["t2v", "first_frame", "last_frame", "first_last_frame", "ref2va"],
            "native_output": {"fps": 24, "audio_hz": 32000, "audio_channels": 2},
            "duration_seconds": {
                "minimum": GENERATION_DURATION_SECONDS_MIN,
                "maximum": GENERATION_DURATION_SECONDS_MAX,
            },
            "frame_alignment": {
                "minimum": GENERATION_FRAME_COUNT_MIN,
                "maximum": GENERATION_FRAME_COUNT_MAX,
                "formula": "5 + 17*n",
            },
            "sampling_steps": {"minimum": 1, "maximum": GENERATION_STEPS_MAX},
            "dimensions": engine_caps.get(
                "dimensions",
                {**canvas_policy_payload(), "baseline": [864, 480]},
            ),
            "delivery_presets": engine_caps.get(
                "delivery_presets",
                {
                    "auto": {"default": True},
                    "720p_cover": {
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
            ),
            "reference_limits": {"pictures": 9, "videos": 3, "audio": 3, "total": 12},
            "effective_reference_limits": engine_caps.get(
                "effective_reference_limits",
                {"images": 9, "videos": 3, "audio": 3, "files": 12},
            ),
            "audio_only_reference": False,
            "profiles": {
                "stable": {"enabled": True},
                "balanced": {"enabled": True, "default": True},
                "turbo": {"enabled": turbo_enabled, "requires_benchmark": True},
            },
            "engine": engine_caps,
        }

    @router.get("/model-libraries")
    async def list_model_libraries() -> dict[str, Any]:
        items = await asyncio.to_thread(model_libraries.list)
        return {
            "items": items,
            "total": len(items),
            "config_error": model_libraries.load_error,
        }

    @router.post("/model-libraries", status_code=status.HTTP_201_CREATED)
    async def create_model_library(payload: ModelLibraryCreate) -> dict[str, Any]:
        await require_model_library_idle()
        try:
            item = await asyncio.to_thread(
                model_libraries.add,
                payload.path,
                name=payload.name,
                layout=payload.layout,
                enabled=payload.enabled,
                priority=payload.priority,
            )
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        engine_sync = await sync_model_library_roots()
        return {**item, "engine_sync": engine_sync}

    @router.patch("/model-libraries/{library_id}")
    async def update_model_library(
        library_id: str,
        payload: ModelLibraryUpdate,
    ) -> dict[str, Any]:
        await require_model_library_idle()
        changes = payload.model_dump(exclude_unset=True, exclude_none=True)
        try:
            item = await asyncio.to_thread(model_libraries.update, library_id, **changes)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="model library not found") from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        engine_sync = await sync_model_library_roots()
        return {**item, "engine_sync": engine_sync}

    @router.delete(
        "/model-libraries/{library_id}",
        status_code=status.HTTP_204_NO_CONTENT,
    )
    async def delete_model_library(library_id: str) -> None:
        await require_model_library_idle()
        try:
            removed = await asyncio.to_thread(model_libraries.remove, library_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="model library not found") from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        root = Path(str(removed["path"]))
        records = await asyncio.to_thread(database.list_models)
        stale_paths = [
            str(record["path"])
            for record in records
            if _record_is_under_root(record, root)
        ]
        await asyncio.to_thread(database.delete_models, stale_paths)
        await sync_model_library_roots()

    @router.post("/model-libraries/{library_id}/scan")
    async def scan_model_library(
        library_id: str,
        payload: ModelLibraryScanRequest,
    ) -> dict[str, Any]:
        item = await asyncio.to_thread(model_libraries.get, library_id)
        if item is None:
            raise HTTPException(status_code=404, detail="model library not found")
        return await run_model_scan(
            [Path(str(item["path"]))],
            payload.hash_mode,
            scope="library",
        )

    @router.post("/model-libraries/{library_id}/directories")
    async def create_model_library_directories(
        library_id: str,
        payload: ModelLibraryDirectories,
    ) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                model_libraries.scaffold,
                library_id,
                payload.directories,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="model library not found") from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.get("/models")
    async def models() -> dict[str, Any]:
        records = await asyncio.to_thread(database.list_models)
        return {"items": records, "total": len(records)}

    @router.post("/models/scan")
    async def scan_models(payload: ModelScanRequest) -> dict[str, Any]:
        try:
            roots = (
                await asyncio.to_thread(model_libraries.require_registered_paths, payload.paths)
                if payload.paths is not None
                else model_libraries.enabled_paths()
            )
        except (PermissionError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return await run_model_scan(
            list(roots),
            payload.hash_mode,
            scope="all" if payload.paths is None else "selection",
        )

    @router.get("/models/catalog")
    async def model_catalog() -> dict[str, Any]:
        try:
            return await asyncio.to_thread(model_downloads.catalog_summary)
        except ModelDownloadError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @router.post("/models/downloads", status_code=status.HTTP_202_ACCEPTED)
    async def create_model_download(payload: ModelDownloadCreate) -> dict[str, Any]:
        require_first_run_acceptance()
        try:
            return await asyncio.to_thread(
                model_downloads.create,
                payload.model_dump(mode="json", exclude_none=True),
            )
        except ModelDownloadError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.get("/models/downloads")
    async def list_model_downloads(
        download_status: str | None = Query(
            default=None,
            alias="status",
            pattern="^(queued|running|completed|failed|canceled)$",
        ),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        items, total = await asyncio.to_thread(
            model_downloads.list,
            status=download_status,
            limit=limit,
            offset=offset,
        )
        return {"items": items, "count": len(items), "total": total, "limit": limit, "offset": offset}

    @router.get("/models/downloads/{download_id}")
    async def get_model_download(download_id: str) -> dict[str, Any]:
        record = await asyncio.to_thread(model_downloads.get, download_id)
        if not record:
            raise HTTPException(status_code=404, detail="model download not found")
        return record

    @router.post("/models/downloads/{download_id}/cancel")
    async def cancel_model_download(download_id: str) -> dict[str, Any]:
        record = await asyncio.to_thread(model_downloads.cancel, download_id)
        if not record:
            raise HTTPException(status_code=404, detail="model download not found")
        return record

    @router.get("/diagnostics")
    async def diagnostics() -> dict[str, Any]:
        disk = shutil.disk_usage(settings.data_dir)
        database_info, engine_info, gpu = await asyncio.gather(
            asyncio.to_thread(database.diagnostics),
            asyncio.to_thread(engine_facade.diagnostics),
            asyncio.to_thread(_gpu_diagnostics),
        )
        return {
            "backend": {
                "version": app.version,
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "pid": os.getpid(),
                "loopback_only": True,
            },
            "database": database_info,
            "engine": engine_info,
            "gpu": gpu,
            "queue": await asyncio.to_thread(database.state_counts),
            "storage": {
                "data_dir": str(settings.data_dir),
                "library_dir": str(settings.library_dir),
                "mode": settings.storage_mode,
                "free_bytes": disk.free,
                "total_bytes": disk.total,
            },
            "model_roots": [
                {"path": str(path), "exists": path.is_dir(), "managed": path == settings.managed_model_dir}
                for path in (*settings.model_roots, settings.managed_model_dir)
            ],
        }

    @router.get("/storage")
    async def storage_info() -> dict[str, Any]:
        info = await asyncio.to_thread(storage_layout.public_info)
        managed_model_dir = str(settings.managed_model_dir)
        info.update(
            {
                "database_path": str(settings.database_path),
                "managed_model_dir": managed_model_dir,
                "model_root": managed_model_dir,
                "cache_root": str(settings.cache_dir),
                "logs_root": str(settings.log_dir),
                "backup_root": str(settings.backup_dir),
                "free_bytes": info["library_free_bytes"],
                "total_bytes": info["library_total_bytes"],
            }
        )
        return info

    @router.post("/storage/migration/preflight")
    async def storage_migration_preflight(payload: StorageMigrationPreflight) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                storage_layout.migration_preflight,
                payload.target_root,
                payload.required_bytes,
            )
        except StorageError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/storage/migrate")
    async def migrate_storage(payload: StorageMigrationRequest) -> dict[str, Any]:
        counts = await asyncio.to_thread(database.state_counts)
        if counts.get("running", 0) or counts.get("queued", 0):
            raise HTTPException(status_code=409, detail="storage migration requires an idle generation queue")
        try:
            result = await asyncio.to_thread(
                storage_layout.migrate_library,
                payload.target_root,
                verify_hashes=payload.verify_hashes,
            )
            await asyncio.to_thread(settings.persist_library_dir, Path(payload.target_root))
            manager.output_dir = str(storage_layout.library_root)
            settings.engine_config["output_dir"] = str(settings.output_dir)
            await asyncio.to_thread(
                database.set_setting,
                "storage.last_migration",
                result,
            )
            return {**result, "active_library_root": str(storage_layout.library_root)}
        except StorageError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.get("/backups")
    async def list_backups() -> dict[str, Any]:
        items = []
        for path in sorted(settings.backup_dir.glob("*.sqlite3"), key=lambda item: item.stat().st_mtime_ns, reverse=True):
            items.append(
                {
                    "id": path.name,
                    "size_bytes": path.stat().st_size,
                    "modified_ns": path.stat().st_mtime_ns,
                }
            )
        return {"items": items, "count": len(items)}

    @router.post("/backups", status_code=status.HTTP_201_CREATED)
    async def create_backup() -> dict[str, Any]:
        backup_id = f"library-{uuid.uuid4().hex}.sqlite3"
        target = await asyncio.to_thread(database.backup_to, settings.backup_dir / backup_id)
        return {"id": backup_id, "path": str(target), "size_bytes": target.stat().st_size}

    @router.post("/backups/{backup_id}/restore")
    async def restore_backup(backup_id: str) -> dict[str, Any]:
        if Path(backup_id).name != backup_id or not backup_id.endswith(".sqlite3"):
            raise HTTPException(status_code=422, detail="invalid backup id")
        source = settings.backup_dir / backup_id
        if not source.is_file():
            raise HTTPException(status_code=404, detail="backup not found")
        counts = await asyncio.to_thread(database.state_counts)
        if counts.get("running", 0) or counts.get("queued", 0):
            raise HTTPException(status_code=409, detail="backup restore requires an idle generation queue")
        safety_id = f"library-pre-restore-{uuid.uuid4().hex}.sqlite3"
        await asyncio.to_thread(database.backup_to, settings.backup_dir / safety_id)
        try:
            await asyncio.to_thread(database.restore_from, source)
            await asyncio.to_thread(database.initialize)
        except (OSError, ValueError, sqlite3.DatabaseError) as exc:
            raise HTTPException(status_code=422, detail=f"backup restore failed: {exc}") from exc
        return {"restored": backup_id, "safety_backup": safety_id, "restart_required": False}

    @router.get("/system/metrics")
    async def system_metrics() -> dict[str, Any]:
        return await asyncio.to_thread(hardware_monitor.snapshot)

    @router.get("/settings/gpu")
    async def get_gpu_settings() -> dict[str, object]:
        return await asyncio.to_thread(settings.gpu_settings)

    @router.put("/settings/gpu")
    async def put_gpu_settings(payload: GpuSettingsUpdate) -> dict[str, object]:
        try:
            return await asyncio.to_thread(settings.persist_cuda_device, payload.selector)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.get("/settings/director")
    async def get_director_settings() -> dict[str, object]:
        try:
            return await asyncio.to_thread(director_settings.public)
        except DirectorCredentialError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except DirectorSettingsError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @router.put("/settings/director")
    async def put_director_settings(payload: DirectorSettingsUpdate) -> dict[str, object]:
        try:
            return await asyncio.to_thread(
                director_settings.save,
                enabled=payload.enabled,
                base_url=payload.base_url,
                model=payload.model,
                api_key=payload.api_key,
            )
        except DirectorCredentialError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except DirectorSettingsError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.delete("/settings/director")
    async def delete_director_settings() -> dict[str, object]:
        try:
            return await asyncio.to_thread(director_settings.delete)
        except DirectorCredentialError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except DirectorSettingsError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @router.get("/settings/runninghub")
    async def get_runninghub_settings() -> dict[str, object]:
        try:
            return await asyncio.to_thread(runninghub_settings.public)
        except RunningHubCredentialError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except RunningHubSettingsError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @router.put("/settings/runninghub")
    async def put_runninghub_settings(
        payload: RunningHubSettingsUpdate,
    ) -> dict[str, object]:
        try:
            return await asyncio.to_thread(
                runninghub_settings.save,
                enabled=payload.enabled,
                api_key=payload.api_key,
            )
        except RunningHubCredentialError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except RunningHubSettingsError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.delete("/settings/runninghub")
    async def delete_runninghub_settings() -> dict[str, object]:
        try:
            return await asyncio.to_thread(runninghub_settings.delete)
        except RunningHubCredentialError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except RunningHubSettingsError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @router.post("/settings/director/test")
    async def test_director_settings(payload: DirectorProviderTestRequest) -> dict[str, Any]:
        try:
            provider = await asyncio.to_thread(
                director_settings.resolve,
                base_url=payload.base_url,
                model=payload.model,
                api_key=payload.api_key,
                timeout_seconds=payload.timeout_seconds,
            )
            return await compiler.test_provider(provider)
        except DirectorCredentialError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except DirectorSettingsError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except PromptCompilationError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"prompt provider failed: {exc}") from exc

    @router.post("/prompts/compile")
    async def compile_prompt(payload: PromptCompileRequest) -> dict[str, Any]:
        try:
            return await compiler.compile(
                payload,
                remote_image_resolver=runninghub_images.upload_assets,
            )
        except RunningHubCredentialError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (RunningHubSettingsError, RunningHubUploadError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except PromptCompilationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"prompt provider failed: {exc}") from exc

    @router.get("/prompts/styles")
    async def prompt_styles() -> dict[str, Any]:
        try:
            return await asyncio.to_thread(compiler.styles)
        except PromptCompilationError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @router.get("/prompts/custom-skills")
    async def prompt_custom_skills() -> dict[str, Any]:
        try:
            return await asyncio.to_thread(compiler.custom_skills)
        except PromptCompilationError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @router.post("/assets/grid-split")
    async def grid_split(payload: GridSplitRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                split_image_grid,
                payload.input_path,
                settings.data_dir / "assets",
                payload.project_id,
            )
        except AssetProcessingError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/assets/import")
    async def import_browser_asset(request: Request) -> dict[str, Any]:
        payload = await request.body()
        content_type = request.headers.get("content-type", "application/octet-stream")
        original_name = Path(unquote(request.headers.get("x-h3-filename", "asset"))).name
        project_id = request.headers.get("x-h3-project-id") or None
        shot_id = request.headers.get("x-h3-shot-id") or None
        requested_kind = request.headers.get("x-h3-asset-kind") or None
        if project_id and not await asyncio.to_thread(database.get_project, project_id):
            raise HTTPException(status_code=404, detail="project not found")
        if shot_id and (not project_id or not await asyncio.to_thread(database.get_shot, project_id, shot_id)):
            raise HTTPException(status_code=404, detail="shot not found")
        try:
            asset_root = (
                settings.library_dir / "projects"
                if project_id
                else settings.data_dir / "assets"
            )
            imported = await asyncio.to_thread(
                import_asset_bytes,
                payload,
                filename=original_name,
                content_type=content_type,
                asset_root=asset_root,
                project_id=project_id,
                shot_id=shot_id,
                requested_kind=requested_kind,
                ffprobe_path=settings.ffprobe_path,
            )
            record = await asyncio.to_thread(
                database.create_asset,
                {
                    **imported,
                    "storage_uri": storage_layout.to_uri(imported["path"]),
                    "size_bytes": imported["size"],
                },
            )
            return {**record, "size": record["size_bytes"], "format": imported.get("format")}
        except AssetProcessingError as exc:
            message = str(exc)
            status_code = 413 if "exceeds" in message else 422
            raise HTTPException(status_code=status_code, detail=message) from exc

    @router.post("/assets/import-local")
    async def import_local_asset(payload: LocalAssetImport) -> dict[str, Any]:
        project_id = payload.project_id
        shot_id = payload.shot_id
        if project_id and not await asyncio.to_thread(database.get_project, project_id):
            raise HTTPException(status_code=404, detail="project not found")
        if shot_id and not await asyncio.to_thread(database.get_shot, project_id, shot_id):
            raise HTTPException(status_code=404, detail="shot not found")
        try:
            asset_root = (
                settings.library_dir / "projects"
                if project_id
                else settings.data_dir / "assets"
            )
            imported = await asyncio.to_thread(
                import_asset_path,
                payload.source_path,
                asset_root=asset_root,
                project_id=project_id,
                shot_id=shot_id,
                requested_kind=payload.kind.value if payload.kind else None,
                ffprobe_path=settings.ffprobe_path,
            )
            try:
                record = await asyncio.to_thread(
                    database.create_asset,
                    {
                        **imported,
                        "storage_uri": storage_layout.to_uri(imported["path"]),
                        "size_bytes": imported["size"],
                    },
                )
            except Exception:
                await asyncio.to_thread(Path(imported["path"]).unlink, missing_ok=True)
                raise
            return {**record, "size": record["size_bytes"], "format": imported.get("format")}
        except AssetProcessingError as exc:
            message = str(exc)
            status_code = 413 if "exceeds" in message else 422
            raise HTTPException(status_code=status_code, detail=message) from exc

    @router.get("/assets")
    async def list_assets(project_id: str | None = Query(default=None)) -> dict[str, Any]:
        items = await asyncio.to_thread(database.list_assets, project_id)
        return {"items": items, "count": len(items)}

    @router.patch("/assets/{asset_id}")
    async def patch_asset(asset_id: str, payload: AssetPatch) -> dict[str, Any]:
        current = await asyncio.to_thread(database.get_asset, asset_id)
        if not current:
            raise HTTPException(status_code=404, detail="asset not found")
        updates = payload.model_dump(exclude_unset=True, mode="json")
        if updates.get("use_embedded_audio") and current["kind"] != "video":
            raise HTTPException(status_code=422, detail="embedded audio can only be enabled for video assets")
        label = updates.get("label")
        expected = {"picture": "Picture", "video": "Video", "audio": "Audio"}[current["kind"]]
        if label and not label.startswith(f"<{expected} "):
            raise HTTPException(status_code=422, detail=f"{current['kind']} assets require a <{expected} N> label")
        shot_id = updates.get("shot_id")
        if shot_id and (
            not current.get("project_id")
            or not await asyncio.to_thread(database.get_shot, current["project_id"], shot_id)
        ):
            raise HTTPException(status_code=404, detail="shot not found in the asset project")
        asset = await asyncio.to_thread(database.update_asset, asset_id, **updates)
        assert asset is not None
        return asset

    @router.delete("/assets/{asset_id}")
    async def delete_asset(asset_id: str, delete_file: bool = Query(default=False)) -> dict[str, Any]:
        asset = await asyncio.to_thread(database.get_asset, asset_id)
        if not asset:
            raise HTTPException(status_code=404, detail="asset not found")
        removed_file = False
        if delete_file:
            storage_uri = str(asset.get("storage_uri") or "")
            if not storage_uri.startswith(("data://", "library://")):
                raise HTTPException(status_code=409, detail="external source files cannot be deleted by H3 Studio")
            path = storage_layout.resolve(storage_uri)
            if path and path.is_file():
                await asyncio.to_thread(path.unlink)
                removed_file = True
        await asyncio.to_thread(database.delete_asset, asset_id)
        return {"id": asset_id, "record_removed": True, "file_removed": removed_file}

    @router.get("/projects")
    async def list_projects(
        include_archived: bool = Query(default=False),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        items = await asyncio.to_thread(
            database.list_projects,
            include_archived=include_archived,
            limit=limit,
            offset=offset,
        )
        return {"items": items, "count": len(items), "limit": limit, "offset": offset}

    @router.post("/projects", status_code=status.HTTP_201_CREATED)
    async def create_project(payload: ProjectCreate) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                database.create_project,
                project_id=payload.id,
                name=payload.name,
                description=payload.description,
                settings=payload.settings,
            )
        except Exception as exc:
            if "UNIQUE constraint failed" in str(exc):
                raise HTTPException(status_code=409, detail="project id already exists") from exc
            raise

    @router.get("/projects/{project_id}")
    async def get_project(project_id: str) -> dict[str, Any]:
        project = await asyncio.to_thread(database.get_project, project_id)
        if not project:
            raise HTTPException(status_code=404, detail="project not found")
        shots, assets = await asyncio.gather(
            asyncio.to_thread(database.list_shots, project_id),
            asyncio.to_thread(database.list_assets, project_id),
        )
        return {**project, "shots": shots, "assets": assets}

    @router.patch("/projects/{project_id}")
    async def patch_project(project_id: str, payload: ProjectPatch) -> dict[str, Any]:
        updates = payload.model_dump(exclude_unset=True, mode="json")
        project = await asyncio.to_thread(database.update_project, project_id, **updates)
        if not project:
            raise HTTPException(status_code=404, detail="project not found")
        return project

    @router.delete("/projects/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def delete_project(project_id: str) -> None:
        if not await asyncio.to_thread(database.delete_project, project_id):
            raise HTTPException(status_code=404, detail="project not found")

    @router.get("/projects/{project_id}/shots")
    async def list_project_shots(project_id: str) -> dict[str, Any]:
        if not await asyncio.to_thread(database.get_project, project_id):
            raise HTTPException(status_code=404, detail="project not found")
        items = await asyncio.to_thread(database.list_shots, project_id)
        return {"items": items, "count": len(items)}

    @router.get("/projects/{project_id}/assets")
    async def list_project_assets(project_id: str) -> dict[str, Any]:
        if not await asyncio.to_thread(database.get_project, project_id):
            raise HTTPException(status_code=404, detail="project not found")
        items = await asyncio.to_thread(database.list_assets, project_id)
        return {"items": items, "count": len(items)}

    @router.post("/projects/{project_id}/shots", status_code=status.HTTP_201_CREATED)
    async def create_project_shot(project_id: str, payload: ShotCreate) -> dict[str, Any]:
        if not await asyncio.to_thread(database.get_project, project_id):
            raise HTTPException(status_code=404, detail="project not found")
        values = payload.model_dump(exclude={"id"}, mode="json")
        try:
            return await asyncio.to_thread(
                database.create_shot,
                project_id,
                shot_id=payload.id,
                **values,
            )
        except Exception as exc:
            if "UNIQUE constraint failed" in str(exc):
                raise HTTPException(status_code=409, detail="shot id or position already exists") from exc
            raise

    @router.get("/projects/{project_id}/shots/{shot_id}")
    async def get_project_shot(project_id: str, shot_id: str) -> dict[str, Any]:
        shot = await asyncio.to_thread(database.get_shot, project_id, shot_id)
        if not shot:
            raise HTTPException(status_code=404, detail="shot not found")
        return shot

    @router.patch("/projects/{project_id}/shots/{shot_id}")
    async def patch_project_shot(project_id: str, shot_id: str, payload: ShotPatch) -> dict[str, Any]:
        updates = payload.model_dump(exclude_unset=True, mode="json")
        try:
            shot = await asyncio.to_thread(database.update_shot, project_id, shot_id, **updates)
        except Exception as exc:
            if "UNIQUE constraint failed" in str(exc):
                raise HTTPException(status_code=409, detail="shot position already exists") from exc
            raise
        if not shot:
            raise HTTPException(status_code=404, detail="shot not found")
        return shot

    @router.delete("/projects/{project_id}/shots/{shot_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def delete_project_shot(project_id: str, shot_id: str) -> None:
        if not await asyncio.to_thread(database.delete_shot, project_id, shot_id):
            raise HTTPException(status_code=404, detail="shot not found")

    @router.get("/projects/{project_id}/export")
    async def export_project(project_id: str) -> FileResponse:
        try:
            path = await asyncio.to_thread(library.export_project, project_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="project not found") from exc
        return FileResponse(
            path,
            media_type="application/vnd.h3studio.project+zip",
            filename=f"{project_id}.h3proj",
        )

    @router.post("/projects/import", status_code=status.HTTP_201_CREATED)
    async def import_project(request: Request) -> dict[str, Any]:
        payload = await request.body()
        if len(payload) > 2 * 1024 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="project package exceeds the 2 GiB import limit")
        try:
            return await asyncio.to_thread(library.import_project, payload)
        except LibraryError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.get("/library/outputs")
    async def list_library_outputs(
        q: str | None = Query(default=None, max_length=500),
        favorite: bool | None = Query(default=None),
        rating_min: int | None = Query(default=None, ge=1, le=5),
        tag: str | None = Query(default=None, max_length=80),
        qa_status: str | None = Query(default=None, max_length=80),
        project_id: str | None = Query(default=None, max_length=128),
        include_deleted: bool = Query(default=False),
        sort: str = Query(
            default="favorite_created_desc",
            pattern="^(favorite_created_desc|created_desc)$",
        ),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        items, total = await asyncio.to_thread(
            database.list_outputs,
            query=q,
            favorite=favorite,
            rating_min=rating_min,
            tag=tag,
            qa_status=qa_status,
            project_id=project_id,
            include_deleted=include_deleted,
            sort=sort,
            limit=limit,
            offset=offset,
        )
        return {
            "items": items,
            "count": len(items),
            "total": total,
            "sort": sort,
            "limit": limit,
            "offset": offset,
        }

    @router.get("/library/outputs/{output_id}")
    async def get_library_output(output_id: str) -> dict[str, Any]:
        output = await asyncio.to_thread(database.get_output, output_id)
        if not output:
            raise HTTPException(status_code=404, detail="output not found")
        return output

    @router.patch("/library/outputs/{output_id}")
    async def patch_library_output(output_id: str, payload: OutputLibraryPatch) -> dict[str, Any]:
        rating: object = ...
        if payload.clear_rating:
            rating = None
        elif "rating" in payload.model_fields_set:
            rating = payload.rating
        output = await asyncio.to_thread(
            database.update_output,
            output_id,
            favorite=payload.favorite,
            rating=rating,
            tags=payload.tags,
        )
        if not output:
            raise HTTPException(status_code=404, detail="output not found")
        return output

    @router.delete("/library/outputs/{output_id}")
    async def delete_library_output(
        output_id: str,
        strategy: str = Query(default="record", pattern="^(record|trash|permanent)$"),
    ) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(library.delete_output, output_id, strategy)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="output not found") from exc
        except LibraryError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.get("/recovery/scan")
    async def recovery_scan(max_items: int = Query(default=2000, ge=1, le=10000)) -> dict[str, Any]:
        return await asyncio.to_thread(library.scan_recovery, max_items)

    @router.post("/recovery/adopt")
    async def recovery_adopt(payload: RecoveryAdoptRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(library.adopt_orphans, payload.paths, payload.project_id)
        except LibraryError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/jobs", status_code=status.HTTP_201_CREATED)
    async def create_job(payload: GenerationRequest, priority: int = Query(default=0, ge=-100, le=100)):
        require_first_run_acceptance()
        await validate_generation_submission(payload)
        return await manager.create(payload, priority)

    @router.get("/jobs")
    async def list_jobs(
        job_status: JobStatus | None = Query(default=None, alias="status"),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        items = await asyncio.to_thread(
            database.list_jobs, status=job_status, limit=limit, offset=offset
        )
        return {"items": items, "count": len(items), "limit": limit, "offset": offset}

    @router.get("/events/history")
    async def event_history(
        after_sequence: int = Query(default=0, ge=0),
        limit: int = Query(default=300, ge=1, le=1000),
        job_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        items = await asyncio.to_thread(
            database.list_events,
            after_sequence=after_sequence,
            limit=limit,
            job_id=job_id,
        )
        return {
            "items": items,
            "count": len(items),
            "last_sequence": items[-1]["sequence"] if items else after_sequence,
        }

    @router.get("/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, Any]:
        job = await asyncio.to_thread(database.get_job, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="job not found")
        return job

    @router.patch("/jobs/{job_id}")
    async def patch_job(job_id: str, payload: JobPatch) -> dict[str, Any]:
        if payload.request:
            await validate_generation_submission(payload.request)
        try:
            return await manager.patch(job_id, payload.request, payload.priority)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="job not found") from exc
        except JobConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> dict[str, Any]:
        try:
            return await manager.cancel(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="job not found") from exc
        except JobConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/jobs/{job_id}/retry", status_code=status.HTTP_201_CREATED)
    async def retry_job(job_id: str) -> dict[str, Any]:
        require_first_run_acceptance()
        job = await asyncio.to_thread(database.get_job, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="job not found")
        if JobStatus(job["status"]) not in TERMINAL_JOB_STATES:
            raise HTTPException(status_code=409, detail="only terminal jobs can be retried")
        try:
            retry_request = GenerationRequest.model_validate(
                _migrate_legacy_retry_request(job["request"])
            )
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "stored_generation_request_invalid",
                    "message": "The stored request must be reviewed before it can be retried.",
                    "errors": exc.errors(include_url=False),
                },
            ) from exc
        await validate_generation_submission(retry_request)
        try:
            return await manager.retry(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="job not found") from exc
        except JobConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def delete_job(job_id: str) -> None:
        job = await asyncio.to_thread(database.get_job, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="job not found")
        if JobStatus(job["status"]) not in TERMINAL_JOB_STATES:
            raise HTTPException(status_code=409, detail="only terminal jobs can be deleted")
        await asyncio.to_thread(database.delete_job, job_id)

    app.include_router(router)

    @app.get(
        "/v1/assets/{asset_id}/media",
        dependencies=[Depends(require_query_token)],
    )
    async def asset_media(asset_id: str) -> FileResponse:
        asset = await asyncio.to_thread(database.get_asset, asset_id)
        if not asset:
            raise HTTPException(status_code=404, detail="asset not found")
        return _preview_file_response(
            asset.get("path"),
            missing_detail="asset media file is missing",
        )

    @app.get(
        "/v1/jobs/{job_id}/media/{media_index}",
        dependencies=[Depends(require_query_token)],
    )
    async def job_media(job_id: str, media_index: int) -> FileResponse:
        job = await asyncio.to_thread(database.get_job, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="job not found")
        output = job.get("output") or {}
        generated_files = output.get("generated_files") or []
        if not isinstance(generated_files, list) or not 0 <= media_index < len(generated_files):
            raise HTTPException(status_code=404, detail="job media not found")
        return _preview_file_response(
            str(generated_files[media_index]),
            missing_detail="generated media file is missing",
        )

    @app.get(
        "/v1/library/outputs/{output_id}/media",
        dependencies=[Depends(require_query_token)],
    )
    async def library_output_media(output_id: str) -> FileResponse:
        output = await asyncio.to_thread(database.get_output, output_id)
        if not output:
            raise HTTPException(status_code=404, detail="output not found")
        return _preview_file_response(
            output.get("path"),
            missing_detail="output media file is missing",
        )

    @app.get(
        "/v1/library/outputs/{output_id}/thumbnail",
        dependencies=[Depends(require_query_token)],
    )
    async def library_output_thumbnail(output_id: str) -> FileResponse:
        output = await asyncio.to_thread(database.get_output, output_id)
        if not output:
            raise HTTPException(status_code=404, detail="output not found")
        return _preview_file_response(
            output.get("thumbnail_path"),
            missing_detail="output thumbnail file is missing",
        )

    @app.websocket("/v1/events")
    async def websocket_events(websocket: WebSocket) -> None:
        if not await authenticate_websocket(websocket):
            return
        await websocket.accept()
        await websocket.send_json(
            {
                "type": "session.connected",
                "payload": {"queue": await asyncio.to_thread(database.state_counts)},
            }
        )
        try:
            async with event_hub.subscribe() as queue:
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=20)
                        await websocket.send_json(event)
                    except TimeoutError:
                        await websocket.send_json({"type": "session.heartbeat", "payload": {}})
        except WebSocketDisconnect:
            return

    return app
