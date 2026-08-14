from __future__ import annotations

import gc
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .attention_policy import SageSm120PvDecision, resolve_sage_sm120_pv_backend
from .errors import RuntimeUnavailableError
from .turbo_lora import install_turbo_lora_adapters, merge_turbo_lora_into_int8_convrot


EventCallback = Callable[[dict[str, Any]], None]
LOGGER = logging.getLogger(__name__)
COMFYUI_REFERENCE_MAX_PIXELS = 1920 * 1088
MIB = 1024 * 1024
H3_FPS = 24
H3_AUDIO_SAMPLE_RATE = 32000
H3_FRAME_BASE = 5
H3_FRAME_STRIDE = 17
H3_SINGLE_PASS_MAX_FRAMES = 481
H3_SEGMENT_MIN_STEPS = 6
H3_SEGMENT_MAX_STEPS = 28
H3_SEGMENT_OVERLAP_FRAMES = 5
COMPAT_TRANSFORMER_DOUBLE_BUFFER_FLOOR_MB = 1408
COMPAT_TRANSFORMER_USEFUL_FLOOR_MB = 2048
COMPAT_TRANSFORMER_FALLBACK_MB = 1200
COMPAT_TRANSFORMER_MAX_MB = 6144
COMPAT_VRAM_HEADROOM_MB = 2560
FFMPEG_LOG_TAIL_LINES = 80
FFMPEG_LOG_TAIL_CHARS = 6000


_SECRET_LOG_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|token|authorization)\b\s*[:=]\s*([^\s,;]+)"
)
_PROMPT_LOG_PATTERN = re.compile(
    r"(?i)\b(prompt)\b\s*[:=]\s*(?:\"[^\"]*\"|'[^']*'|[^\r\n,;]+)"
)
_WINDOWS_QUOTED_PATH_PATTERN = re.compile(r"(?i)(?:\"(?:[a-z]:[\\/]|\\\\)[^\"\r\n]+\"|'(?:[a-z]:[\\/]|\\\\)[^'\r\n]+')")
_WINDOWS_PATH_PATTERN = re.compile(
    r"(?i)(?:[a-z]:[\\/]|\\\\)[^\r\n]*?(?=(?::\s)|(?:[,;\]\)])|$)"
)
_FILE_URL_PATTERN = re.compile(r"(?i)file:///[^\s,;\]\)]+")
_POSIX_USER_PATH_PATTERN = re.compile(r"(?i)/(?:users|home)/[^\s,;\]\)]+")


def _safe_log_text(value: Any, *, path_redactions: Sequence[tuple[str, str]] = ()) -> str:
    """Keep operational diagnostics while removing secrets and personal paths."""
    text = str(value).replace("\r", " ").replace("\n", " ").strip()
    for raw, replacement in sorted(path_redactions, key=lambda item: len(item[0]), reverse=True):
        if raw:
            text = text.replace(raw, replacement)
            text = text.replace(raw.replace("\\", "/"), replacement)
    text = _SECRET_LOG_PATTERN.sub(lambda match: f"{match.group(1)}=<redacted>", text)
    text = _PROMPT_LOG_PATTERN.sub(lambda match: f"{match.group(1)}=<redacted>", text)
    text = _WINDOWS_QUOTED_PATH_PATTERN.sub("<path>", text)
    text = _WINDOWS_PATH_PATTERN.sub("<path>", text)
    text = _FILE_URL_PATTERN.sub("<path>", text)
    text = _POSIX_USER_PATH_PATTERN.sub("<path>", text)
    return text[:2000]


def _command_path_redactions(command: Sequence[str]) -> tuple[tuple[str, str], ...]:
    redactions: list[tuple[str, str]] = []
    for value in command:
        argument = os.fspath(value)
        if not (
            re.match(r"(?i)^[a-z]:[\\/]", argument)
            or argument.startswith("\\\\")
            or argument.startswith("file:///")
            or argument.startswith("/Users/")
            or argument.startswith("/home/")
        ):
            continue
        name = Path(argument.replace("file:///", "", 1)).name
        redactions.append((argument, name or "<path>"))
    return tuple(redactions)


def _ffmpeg_progress_command(command: Sequence[str]) -> list[str]:
    resolved = list(command)
    if "-progress" not in resolved:
        resolved[1:1] = ["-progress", "pipe:2", "-nostats"]
    return resolved


class _FfmpegStderrMonitor:
    """Continuously drains FFmpeg stderr and retains a bounded, sanitized tail."""

    _PROGRESS_FIELDS = {
        "frame",
        "fps",
        "out_time",
        "out_time_ms",
        "out_time_us",
        "speed",
        "total_size",
        "dup_frames",
        "drop_frames",
    }

    def __init__(
        self,
        process: subprocess.Popen[bytes],
        command: Sequence[str],
        *,
        operation: str,
        request_id: str | None = None,
    ) -> None:
        self._stream = getattr(process, "stderr", None)
        self._operation = _safe_log_text(operation)
        self._job = _safe_request_name(request_id or "media")
        self._path_redactions = _command_path_redactions(command)
        self._tail: deque[str] = deque(maxlen=FFMPEG_LOG_TAIL_LINES)
        self._progress: dict[str, str] = {}
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._stream is None:
            return
        self._thread = threading.Thread(
            target=self._read,
            name=f"h3-ffmpeg-{self._operation}",
            daemon=True,
        )
        self._thread.start()

    def finish(self) -> None:
        thread = self._thread
        if thread is None:
            return
        thread.join(timeout=5)
        if thread.is_alive():
            try:
                self._stream.close()
            except (AttributeError, OSError):
                pass
            thread.join(timeout=1)
        if thread.is_alive():
            LOGGER.warning(
                "FFmpeg log reader did not stop operation=%s job=%s",
                self._operation,
                self._job,
            )

    def tail_text(self) -> str:
        text = " | ".join(self._tail)
        return text[-FFMPEG_LOG_TAIL_CHARS:]

    def _read(self) -> None:
        try:
            while True:
                raw = self._stream.readline()
                if not raw:
                    break
                if isinstance(raw, bytes):
                    line = raw.decode("utf-8", errors="replace")
                else:
                    line = str(raw)
                line = _safe_log_text(line, path_redactions=self._path_redactions)
                if not line:
                    continue
                self._tail.append(line)
                key, separator, value = line.partition("=")
                if separator and key in self._PROGRESS_FIELDS:
                    self._progress[key] = value
                    continue
                if separator and key == "progress":
                    fields = " ".join(
                        f"{name}={self._progress[name]}"
                        for name in ("frame", "fps", "out_time", "speed", "total_size", "dup_frames", "drop_frames")
                        if self._progress.get(name)
                    )
                    LOGGER.info(
                        "FFmpeg progress operation=%s job=%s state=%s%s",
                        self._operation,
                        self._job,
                        _safe_log_text(value),
                        f" {fields}" if fields else "",
                    )
                    continue
                if not separator:
                    LOGGER.info(
                        "FFmpeg detail operation=%s job=%s message=%s",
                        self._operation,
                        self._job,
                        line,
                    )
        except Exception as error:
            LOGGER.warning(
                "FFmpeg log reader failed operation=%s job=%s error_type=%s detail=%s",
                self._operation,
                self._job,
                type(error).__name__,
                _safe_log_text(error, path_redactions=self._path_redactions),
            )


def _quantization_backend_metrics() -> dict[str, Any]:
    """Snapshot already-loaded quantization backends without importing UI runtimes."""
    metrics: dict[str, Any] = {}
    probes = (
        (
            "int8_convrot_backend_status",
            "shared.qtypes.int8_convrot",
            "int8_convrot_backend_status",
        ),
        (
            "nvfp4_backend_status",
            "shared.qtypes.nvfp4",
            "nvfp4_backend_status",
        ),
        (
            "minimax_h3_attention_backend_status",
            "models.minimax_h3.transformer",
            "minimax_h3_attention_backend_status",
        ),
    )
    for metric_name, module_name, probe_name in probes:
        module = sys.modules.get(module_name)
        probe = getattr(module, probe_name, None) if module is not None else None
        if not callable(probe):
            continue
        try:
            status = probe()
        except Exception as error:
            metrics[f"{metric_name}_error"] = f"{type(error).__name__}: {error}"
            continue
        if isinstance(status, Mapping):
            metrics[metric_name] = dict(status)
    return metrics


def _reset_quantization_backend_metrics() -> None:
    """Reset per-job observations without importing or reconfiguring backends."""
    resets = (
        (
            "shared.qtypes.int8_convrot",
            "reset_int8_convrot_job_metrics",
        ),
        (
            "shared.qtypes.nvfp4",
            "reset_nvfp4_job_metrics",
        ),
    )
    for module_name, reset_name in resets:
        module = sys.modules.get(module_name)
        reset = getattr(module, reset_name, None) if module is not None else None
        if not callable(reset):
            continue
        try:
            reset()
        except Exception as error:
            LOGGER.warning(
                "Quantization backend job-metric reset failed module=%s error_type=%s detail=%s",
                module_name,
                type(error).__name__,
                _safe_log_text(error),
            )


@dataclass(frozen=True)
class DirectModelFiles:
    transformer: Path
    text_encoder: Path
    video_vae: Path
    audio_vae: Path
    checkpoint_roots: tuple[Path, ...] = ()
    reference_mode: bool = False
    turbo_lora: Path | None = None
    turbo_lora_strength: float = 0.85

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "DirectModelFiles":
        return cls(
            transformer=Path(os.fspath(value["transformer"])).expanduser().resolve(),
            text_encoder=Path(os.fspath(value["text_encoder"])).expanduser().resolve(),
            video_vae=Path(os.fspath(value["video_vae"])).expanduser().resolve(),
            audio_vae=Path(os.fspath(value["audio_vae"])).expanduser().resolve(),
            checkpoint_roots=tuple(Path(os.fspath(item)).expanduser().resolve() for item in value.get("checkpoint_roots", ())),
            reference_mode=bool(value.get("reference_mode", False)),
            turbo_lora=Path(os.fspath(value["turbo_lora"])).expanduser().resolve() if value.get("turbo_lora") else None,
            turbo_lora_strength=float(value.get("turbo_lora_strength", 0.85)),
        )

    def validate(self) -> None:
        required = [self.transformer, self.text_encoder, self.video_vae, self.audio_vae]
        if self.turbo_lora is not None:
            required.append(self.turbo_lora)
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Direct H3 model files are missing: {missing}")

    def checkpoint_search_roots(self) -> tuple[Path, ...]:
        roots = (
            *self.checkpoint_roots,
            self.transformer.parent,
            self.video_vae.parent,
            self.audio_vae.parent,
            self.text_encoder.parent,
            self.text_encoder.parent.parent,
        )
        deduplicated: list[Path] = []
        seen: set[str] = set()
        for path in roots:
            resolved = path.expanduser().resolve()
            key = str(resolved).casefold()
            if resolved.is_dir() and key not in seen:
                seen.add(key)
                deduplicated.append(resolved)
        return tuple(deduplicated)

    def cache_key(self) -> tuple[Any, ...]:
        records: list[Any] = [self.reference_mode, float(self.turbo_lora_strength)]
        for path in (self.transformer, self.text_encoder, self.video_vae, self.audio_vae):
            stat = path.stat()
            records.extend((str(path).casefold(), stat.st_size, stat.st_mtime_ns))
        if self.turbo_lora is not None:
            stat = self.turbo_lora.stat()
            records.extend((str(self.turbo_lora).casefold(), stat.st_size, stat.st_mtime_ns))
        return tuple(records)


@dataclass(frozen=True)
class DirectGenerationOutcome:
    success: bool
    cancelled: bool = False
    generated_files: tuple[str, ...] = ()
    errors: tuple[dict[str, Any], ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _GenerationSegment:
    frame_count: int
    drop_frames: int
    keep_frames: int


class _SpectrumCache:
    def __init__(self, start_step: int) -> None:
        self.cache_type = "spectrum"
        self.start_step = int(start_step)
        self.num_steps = 0
        self.skipped_steps = 0
        self.previous_residual = None
        self.previous_modulated_input = None


class _ResourceSampler:
    def __init__(self) -> None:
        self.peak_rss_bytes = 0
        self.min_cuda_free_bytes: int | None = None
        self.cuda_total_bytes: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._sample()
        self._thread = threading.Thread(target=self._run, name="h3-resource-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, int]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._sample()
        metrics: dict[str, int] = {}
        if self.peak_rss_bytes:
            metrics["peak_ram_bytes"] = self.peak_rss_bytes
        if self.min_cuda_free_bytes is not None and self.cuda_total_bytes is not None:
            metrics["min_free_vram_bytes"] = self.min_cuda_free_bytes
            metrics["peak_device_vram_bytes"] = self.cuda_total_bytes - self.min_cuda_free_bytes
        return metrics

    def _run(self) -> None:
        while not self._stop.wait(0.2):
            self._sample()

    def _sample(self) -> None:
        try:
            import psutil

            rss = int(psutil.Process(os.getpid()).memory_info().rss)
            self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
        except (ImportError, OSError):
            pass
        try:
            import torch

            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                self.cuda_total_bytes = int(total)
                free = int(free)
                self.min_cuda_free_bytes = free if self.min_cuda_free_bytes is None else min(self.min_cuda_free_bytes, free)
        except (ImportError, RuntimeError):
            pass


def _external_cancelled(cancel_event: Any) -> bool:
    if cancel_event is None:
        return False
    is_set = getattr(cancel_event, "is_set", None)
    if callable(is_set):
        return bool(is_set())
    if callable(cancel_event):
        return bool(cancel_event())
    return bool(cancel_event)


def _safe_request_name(request_id: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", request_id).strip("._")
    return value[:80] or "generation"


def _plan_generation_segments(frame_count: int) -> tuple[_GenerationSegment, ...]:
    total_frames = int(frame_count)
    if total_frames <= H3_SINGLE_PASS_MAX_FRAMES:
        return (_GenerationSegment(total_frames, 0, total_frames),)
    if total_frames < 107 or (total_frames - H3_FRAME_BASE) % H3_FRAME_STRIDE:
        raise ValueError("Long-video frame_count must follow H3's 5 + 17*n alignment")

    latent_steps = (total_frames - H3_FRAME_BASE) // H3_FRAME_STRIDE
    segment_count = math.ceil(latent_steps / H3_SEGMENT_MAX_STEPS)
    base_steps, extra = divmod(latent_steps, segment_count)
    step_counts = tuple(base_steps + (1 if index < extra else 0) for index in range(segment_count))
    if min(step_counts) < H3_SEGMENT_MIN_STEPS:
        raise ValueError("Long-video segments would be shorter than the H3 minimum duration")

    segments = tuple(
        _GenerationSegment(
            frame_count=H3_FRAME_BASE + H3_FRAME_STRIDE * steps,
            drop_frames=0 if index == 0 else H3_SEGMENT_OVERLAP_FRAMES,
            keep_frames=(
                H3_FRAME_BASE + H3_FRAME_STRIDE * steps
                if index == 0
                else H3_FRAME_STRIDE * steps
            ),
        )
        for index, steps in enumerate(step_counts)
    )
    if any(segment.frame_count > H3_SINGLE_PASS_MAX_FRAMES for segment in segments):
        raise ValueError("Long-video segment planner exceeded the single-pass H3 limit")
    if sum(segment.keep_frames for segment in segments) != total_frames:
        raise RuntimeError("Long-video segment planner did not preserve the requested frame count")
    return segments


class DirectH3Runtime:
    """Direct MiniMax H3 model loader and generator, without WanGP's app layer."""

    def __init__(
        self,
        *,
        root: Path,
        model_module: Any,
        attention_module: Any,
        files_locator: Any,
        import_guard: Callable[[], Any] | None = None,
        cuda_device: str = "cuda:0",
    ) -> None:
        self.root = root
        self._model_module = model_module
        self._attention_module = attention_module
        self._files_locator = files_locator
        self._import_guard = import_guard or nullcontext
        self.cuda_device = str(cuda_device or "cuda:0")
        self._pipeline: Any = None
        self._offload_object: Any = None
        self._loaded_key: tuple[Any, ...] | None = None
        self._loaded_policy_key: tuple[Any, ...] | None = None
        self._loaded_runtime_policy: dict[str, Any] | None = None
        self._last_pipeline_cache_hit = False
        self._cancel_requested = threading.Event()
        self._active_process: subprocess.Popen[bytes] | None = None
        self._process_lock = threading.RLock()

    def cancel(self) -> None:
        self._cancel_requested.set()
        pipeline = self._pipeline
        if pipeline is not None:
            pipeline._interrupt = True
        with self._process_lock:
            process = self._active_process
            if process is not None and process.poll() is None:
                process.terminate()

    def close(self) -> None:
        self.cancel()
        self._release_pipeline()

    def generate(
        self,
        *,
        settings: Mapping[str, Any],
        model_files: DirectModelFiles | Mapping[str, Any],
        output_dir: Path,
        request_id: str,
        progress_cb: EventCallback | None = None,
        cancel_event: Any = None,
    ) -> DirectGenerationOutcome:
        with self._import_guard():
            return self._generate_impl(
                settings=settings,
                model_files=model_files,
                output_dir=output_dir,
                request_id=request_id,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )

    def _generate_impl(
        self,
        *,
        settings: Mapping[str, Any],
        model_files: DirectModelFiles | Mapping[str, Any],
        output_dir: Path,
        request_id: str,
        progress_cb: EventCallback | None = None,
        cancel_event: Any = None,
    ) -> DirectGenerationOutcome:
        model_files = model_files if isinstance(model_files, DirectModelFiles) else DirectModelFiles.from_mapping(model_files)
        output_dir = output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        self._cancel_requested.clear()
        _reset_quantization_backend_metrics()
        started = time.perf_counter()
        requested_attention = str(settings.get("override_attention") or "sdpa")
        delivery_preset = str(settings.get("delivery_preset") or "auto")
        safe_request_id = _safe_request_name(request_id)
        LOGGER.info(
            "H3 generation started job=%s mode=%s frames=%s resolution=%s steps=%s acceleration=%s attention=%s",
            safe_request_id,
            _safe_log_text(settings.get("mode") or settings.get("generation_mode") or "unknown"),
            int(settings.get("video_length") or 0),
            _safe_log_text(settings.get("resolution") or "unknown"),
            int(settings.get("num_inference_steps") or 0),
            _safe_log_text(settings.get("acceleration_mode") or "native"),
            _safe_log_text(requested_attention),
        )
        metrics: dict[str, Any] = {
            "requested_attention": requested_attention,
            "effective_attention": requested_attention,
            "acceleration_mode": str(settings.get("acceleration_mode") or "native"),
            "comfyui_compat": bool(settings.get("comfyui_compat", False)),
            "dual_clock_video_shift": float(settings.get("dual_clock_video_shift", 12.0)),
            "dual_clock_audio_shift": float(settings.get("dual_clock_audio_shift", 3.0)),
            "delivery_preset": delivery_preset,
            "effective_model_variant": str(settings.get("effective_model_variant") or settings.get("model_variant") or "pruned_int8"),
            "reference_image_size": str(settings.get("reference_image_size") or "legacy"),
            "qkv_splitting": bool(settings.get("qkv_splitting", True)),
            "pipeline_cache_hit": False,
        }
        sage_pv_decision = self._sage_sm120_pv_decision(requested_attention)
        if sage_pv_decision is not None:
            metrics["sage_sm120_pv_backend"] = sage_pv_decision.backend
            metrics["sage_sm120_pv_backend_source"] = sage_pv_decision.source
            metrics["sageattention_version"] = sage_pv_decision.sageattention_version
        stage = "loading_model"
        work_parent = output_dir / ".h3_work"
        work_parent.mkdir(parents=True, exist_ok=True)
        resources = _ResourceSampler()
        resources.start()
        torch_module: Any = None
        try:
            import torch as torch_module

            if torch_module.cuda.is_available():
                active_device = self._activate_cuda_device(torch_module)
                metrics["cuda_device"] = str(active_device or self.cuda_device)
                try:
                    torch_module.cuda.reset_peak_memory_stats(active_device)
                except TypeError:
                    torch_module.cuda.reset_peak_memory_stats()
        except (ImportError, RuntimeError):
            torch_module = None
        try:
            policy_key, runtime_policy = self._runtime_policy(
                settings,
                cuda_memory=self._cuda_memory_snapshot(torch_module),
            )
            metrics.update({
                "qkv_splitting": runtime_policy["qkv_splitting"],
                "runtime_policy": dict(runtime_policy),
                "mmgp_budgets": self._runtime_budgets(runtime_policy),
            })
            self._check_cancel(cancel_event)
            load_started = time.perf_counter()
            self._emit(progress_cb, request_id, "loading_model", "Loading direct MiniMax H3 model", 1)
            pipeline = self._load_pipeline(
                model_files,
                int(settings.get("override_profile", 4)),
                settings=settings,
                runtime_policy=runtime_policy,
                policy_key=policy_key,
                request_id=request_id,
            )
            if self._last_pipeline_cache_hit and self._loaded_runtime_policy is not None:
                runtime_policy = dict(self._loaded_runtime_policy)
                metrics.update({
                    "qkv_splitting": runtime_policy["qkv_splitting"],
                    "runtime_policy": dict(runtime_policy),
                    "mmgp_budgets": self._runtime_budgets(runtime_policy),
                })
            metrics["pipeline_cache_hit"] = bool(self._last_pipeline_cache_hit)
            metrics["load_seconds"] = time.perf_counter() - load_started
            metrics.update(self._mmgp_residency_metrics(self._offload_object))
            LOGGER.info(
                "H3 model ready job=%s cache_hit=%s load_seconds=%.3f variant=%s reference_mode=%s",
                safe_request_id,
                bool(self._last_pipeline_cache_hit),
                metrics["load_seconds"],
                _safe_log_text(metrics["effective_model_variant"]),
                bool(model_files.reference_mode),
            )
            turbo_install = getattr(pipeline, "_h3_turbo_install", None)
            if turbo_install is not None:
                metrics.update({
                    "turbo_lora": True,
                    "turbo_lora_pruned_adapter": bool(turbo_install.pruned),
                    "turbo_lora_backbone_pairs": int(turbo_install.backbone_pairs),
                    "turbo_lora_adaln_pairs": int(turbo_install.adaln_pairs),
                })
            turbo_merge = getattr(pipeline, "_h3_turbo_quantized_merge", None)
            if turbo_merge is not None:
                merge_cache_hit = bool(turbo_merge.cache_hit or self._last_pipeline_cache_hit)
                metrics.update({
                    "turbo_lora_quantized_merge": bool(turbo_merge.applied),
                    "turbo_lora_quantized_merge_pairs": int(turbo_merge.merged_pairs),
                    "turbo_lora_quantized_merge_cache_hit": merge_cache_hit,
                    "turbo_lora_quantized_merge_pipeline_cache_hit": bool(self._last_pipeline_cache_hit),
                    "turbo_lora_quantized_merge_device": turbo_merge.device,
                    "turbo_lora_quantized_merge_seconds": 0.0 if merge_cache_hit else float(turbo_merge.seconds),
                    "turbo_lora_quantized_merge_fallback": turbo_merge.reason,
                })
            self._check_cancel(cancel_event)

            with tempfile.TemporaryDirectory(prefix=f"{_safe_request_name(request_id)}-", dir=work_parent) as temp_name:
                temp_dir = Path(temp_name)
                stage = "preprocessing"
                preprocess_started = time.perf_counter()
                inputs = self._prepare_inputs(settings, temp_dir, cancel_event, progress_cb, request_id)
                metrics["preprocess_seconds"] = time.perf_counter() - preprocess_started
                LOGGER.info(
                    "H3 preprocessing complete job=%s seconds=%.3f canvas=%sx%s image_refs=%s video_refs=%s audio_refs=%s",
                    safe_request_id,
                    metrics["preprocess_seconds"],
                    inputs["width"],
                    inputs["height"],
                    len(inputs.get("image_refs") or ()),
                    sum(inputs.get(name) is not None for name in ("video_guide", "video_guide2", "video_guide3")),
                    sum(inputs.get(name) is not None for name in ("audio_guide", "audio_guide2", "audio_guide3")),
                )
                self._check_cancel(cancel_event)

                stage = "inference"
                inference_started = time.perf_counter()
                pipeline._interrupt = False
                cache_type = str(settings.get("skip_steps_cache_type") or "")
                if cache_type == "spectrum":
                    start_percent = int(settings.get("skip_steps_start_step_perc", 25))
                    start_step = max(5, math.ceil(int(settings["num_inference_steps"]) * start_percent / 100))
                    pipeline.transformer.cache = _SpectrumCache(start_step)
                else:
                    pipeline.transformer.cache = None

                segments = _plan_generation_segments(int(settings["video_length"]))
                metrics["segment_count"] = len(segments)
                metrics["segment_frame_counts"] = [segment.frame_count for segment in segments]
                metrics["segment_kept_frames"] = [segment.keep_frames for segment in segments]
                LOGGER.info(
                    "H3 inference configured job=%s segments=%s frames=%s cache=%s delivery=%s",
                    safe_request_id,
                    len(segments),
                    int(settings["video_length"]),
                    _safe_log_text(cache_type or "disabled"),
                    _safe_log_text(delivery_preset),
                )
                if len(segments) > 1:
                    vae_tile_size = self._validated_vae_tile_size(settings.get("vae_tile_size", 256))
                    comfyui_compat = bool(settings.get("comfyui_compat", False))
                    metrics["vae_tile_size"] = vae_tile_size
                    metrics.update(self._attention_scope_metrics(requested_attention, comfyui_compat))
                    with self._pipeline_attention_scope(pipeline, requested_attention, comfyui_compat):
                        generated, segment_metrics = self._generate_segmented_video(
                            pipeline=pipeline,
                            settings=settings,
                            inputs=inputs,
                            segments=segments,
                            temp_dir=temp_dir,
                            output_dir=output_dir,
                            request_id=request_id,
                            progress_cb=progress_cb,
                            cancel_event=cancel_event,
                            delivery_preset=delivery_preset,
                            vae_tile_size=vae_tile_size,
                            comfyui_compat=comfyui_compat,
                        )
                    metrics.update(segment_metrics)
                    metrics["inference_seconds"] = time.perf_counter() - inference_started
                    output_width, output_height = self._delivery_resolution(
                        inputs["width"],
                        inputs["height"],
                        delivery_preset,
                    )
                    metrics["internal_width"] = inputs["width"]
                    metrics["internal_height"] = inputs["height"]
                    metrics["output_width"] = output_width
                    metrics["output_height"] = output_height
                    metrics["total_seconds"] = time.perf_counter() - started
                    cache = getattr(pipeline.transformer, "cache", None)
                    if cache is not None:
                        metrics["spectrum_skipped_steps"] = int(getattr(cache, "skipped_steps", 0))
                    self._emit(progress_cb, request_id, "muxing", "Output finalized", 99)
                    LOGGER.info(
                        "H3 generation completed job=%s seconds=%.3f outputs=%s",
                        safe_request_id,
                        metrics["total_seconds"],
                        ",".join(Path(path).name for path in generated),
                    )
                    return DirectGenerationOutcome(True, generated_files=generated, metrics=metrics)

                total_steps = int(settings["num_inference_steps"])
                callback_state = {"total": total_steps}
                phase_times: dict[str, float | None] = {
                    "prompt_started": None,
                    "sampling_started": None,
                    "decode_started": None,
                }

                def status_callback(text: Any) -> None:
                    now = time.perf_counter()
                    message = str(text)
                    if message.startswith("Encoding H3"):
                        phase_times["prompt_started"] = now
                    elif message.startswith("Decoding H3"):
                        sampling_started = phase_times["sampling_started"]
                        if sampling_started is not None:
                            metrics["sampling_seconds"] = now - sampling_started
                        phase_times["decode_started"] = now
                    self._emit(progress_cb, request_id, "inference", message, None)

                def model_callback(step: int, latent: Any, _force: bool, **kwargs: Any) -> None:
                    if "override_num_inference_steps" in kwargs:
                        callback_state["total"] = int(kwargs["override_num_inference_steps"])
                    self._check_cancel(cancel_event)
                    self._require_step_finite(
                        latent,
                        f"H3 latent at step {step + 1}",
                        finite=kwargs.get("latent_is_finite"),
                    )
                    if step < 0 and phase_times["sampling_started"] is None:
                        now = time.perf_counter()
                        prompt_started = phase_times["prompt_started"]
                        if prompt_started is not None:
                            metrics["prompt_encode_seconds"] = now - prompt_started
                        phase_times["sampling_started"] = now
                    if step >= 0:
                        total = max(1, callback_state["total"])
                        progress = 10 + round(82 * (step + 1) / total)
                        self._emit(
                            progress_cb,
                            request_id,
                            "inference",
                            f"H3 denoising {step + 1}/{total}",
                            min(progress, 92),
                            current_step=step + 1,
                            total_steps=total,
                        )

                vae_tile_size = self._validated_vae_tile_size(settings.get("vae_tile_size", 256))
                metrics["vae_tile_size"] = vae_tile_size
                comfyui_compat = bool(settings.get("comfyui_compat", False))
                metrics.update(self._attention_scope_metrics(requested_attention, comfyui_compat))
                LOGGER.info(
                    "H3 sampling started job=%s steps=%s vae_tile=%s comfyui_compat=%s",
                    safe_request_id,
                    total_steps,
                    vae_tile_size,
                    comfyui_compat,
                )
                with self._pipeline_attention_scope(pipeline, requested_attention, comfyui_compat):
                    samples = pipeline.generate(
                        input_prompt=str(settings["prompt"]),
                        image_start=inputs["image_start"],
                        image_end=inputs["image_end"],
                        input_ref_images=inputs["image_refs"],
                        video_guide=inputs["video_guide"],
                        video_guide2=inputs["video_guide2"],
                        video_guide3=inputs["video_guide3"],
                        audio_guide=inputs["audio_guide"],
                        audio_guide2=inputs["audio_guide2"],
                        audio_guide3=inputs["audio_guide3"],
                        frame_num=int(settings["video_length"]),
                        height=inputs["height"],
                        width=inputs["width"],
                        shift=float(settings.get("flow_shift", 12.0)),
                        sampling_steps=total_steps,
                        seed=int(settings["seed"]),
                        callback=model_callback,
                        VAE_tile_size=vae_tile_size,
                        reference_image_size=str(settings.get("reference_image_size") or "legacy"),
                        comfyui_compat=comfyui_compat,
                        audio_prompt_type=str(settings.get("audio_prompt_type") or ""),
                        video_prompt_type=str(settings.get("video_prompt_type") or ""),
                        fps=int(settings.get("force_fps", 24)),
                        sample_solver=str(settings.get("sample_solver") or "euler"),
                        set_progress_status=status_callback,
                    )
                metrics["inference_seconds"] = time.perf_counter() - inference_started
                if phase_times["decode_started"] is not None:
                    metrics["vae_decode_seconds"] = time.perf_counter() - float(phase_times["decode_started"])
                    LOGGER.info(
                        "H3 VAE decode complete job=%s seconds=%.3f tile=%s",
                        safe_request_id,
                        metrics["vae_decode_seconds"],
                        vae_tile_size,
                    )
                if samples is None:
                    self._check_cancel(cancel_event)
                    raise RuntimeError("MiniMax H3 pipeline returned no media")
                self._check_cancel(cancel_event)
                self._require_finite_samples(samples)

                stage = "muxing"
                mux_started = time.perf_counter()
                self._emit(progress_cb, request_id, "muxing", "Encoding H.264 video and 32 kHz stereo audio", 94)
                generated = self._write_outputs(
                    samples,
                    output_dir,
                    request_id,
                    inputs["width"],
                    inputs["height"],
                    int(settings["video_length"]),
                    cancel_event,
                    delivery_preset,
                    comfyui_compat=bool(settings.get("comfyui_compat", False)),
                )
                output_width, output_height = self._delivery_resolution(
                    inputs["width"],
                    inputs["height"],
                    delivery_preset,
                )
                metrics["internal_width"] = inputs["width"]
                metrics["internal_height"] = inputs["height"]
                metrics["output_width"] = output_width
                metrics["output_height"] = output_height
                metrics["mux_seconds"] = time.perf_counter() - mux_started
                metrics["total_seconds"] = time.perf_counter() - started
                cache = getattr(pipeline.transformer, "cache", None)
                if cache is not None:
                    metrics["spectrum_skipped_steps"] = int(getattr(cache, "skipped_steps", 0))
                self._emit(progress_cb, request_id, "muxing", "Output finalized", 99)
                LOGGER.info(
                    "H3 generation completed job=%s seconds=%.3f outputs=%s",
                    safe_request_id,
                    metrics["total_seconds"],
                    ",".join(Path(path).name for path in generated),
                )
                return DirectGenerationOutcome(True, generated_files=generated, metrics=metrics)
        except BaseException as error:
            cancelled = self._is_cancelled(cancel_event) or type(error).__name__ == "GenerationInterrupted"
            metrics["total_seconds"] = time.perf_counter() - started
            code = (
                "generation_cancelled"
                if cancelled
                else "non_finite_inference"
                if isinstance(error, FloatingPointError)
                else "direct_generation_failed"
            )
            LOGGER.error(
                "H3 generation stopped job=%s stage=%s cancelled=%s error_type=%s detail=%s",
                safe_request_id,
                "cancelled" if cancelled else _safe_log_text(stage),
                cancelled,
                type(error).__name__,
                _safe_log_text(error),
            )
            return DirectGenerationOutcome(
                success=False,
                cancelled=cancelled,
                errors=({"code": code, "stage": "cancelled" if cancelled else stage, "message": str(error) or type(error).__name__},),
                metrics=metrics,
            )
        finally:
            metrics.update(_quantization_backend_metrics())
            if torch_module is not None and torch_module.cuda.is_available():
                try:
                    metrics["peak_torch_allocated_vram_bytes"] = int(torch_module.cuda.max_memory_allocated())
                    metrics["peak_torch_reserved_vram_bytes"] = int(torch_module.cuda.max_memory_reserved())
                except RuntimeError:
                    pass
            metrics.update(resources.stop())
            if self._pipeline is not None:
                self._pipeline.transformer.cache = None
                self._pipeline._interrupt = False
            self._cancel_requested.clear()
            LOGGER.info(
                "H3 per-job resources released job=%s peak_ram_mb=%s peak_vram_mb=%s pipeline_cached=%s",
                safe_request_id,
                round(int(metrics.get("peak_ram_bytes") or 0) / MIB, 1),
                round(int(metrics.get("peak_device_vram_bytes") or 0) / MIB, 1),
                self._pipeline is not None,
            )

    def _generate_segmented_video(
        self,
        *,
        pipeline: Any,
        settings: Mapping[str, Any],
        inputs: Mapping[str, Any],
        segments: Sequence[_GenerationSegment],
        temp_dir: Path,
        output_dir: Path,
        request_id: str,
        progress_cb: EventCallback | None,
        cancel_event: Any,
        delivery_preset: str,
        vae_tile_size: int,
        comfyui_compat: bool,
    ) -> tuple[tuple[str, ...], dict[str, Any]]:
        import numpy as np

        reference_mode = bool(getattr(pipeline, "reference_mode", False))
        self._validate_segmented_reference_capacity(inputs, settings, reference_mode=reference_mode)
        segment_dir = temp_dir / "segments"
        segment_dir.mkdir(parents=True, exist_ok=True)

        requested_steps = int(settings["num_inference_steps"])
        base_seed = int(settings["seed"])
        segment_outputs: list[tuple[str, ...]] = []
        segment_seconds: list[float] = []
        segment_seeds: list[int] = []
        continuation_video: Any = None
        continuation_audio: Any = None
        cumulative_frames = 0
        prompt_encode_seconds = 0.0
        sampling_seconds = 0.0
        decode_seconds = 0.0
        segment_mux_seconds = 0.0

        for segment_index, segment in enumerate(segments):
            self._check_cancel(cancel_event)
            pipeline._interrupt = False
            segment_started = time.perf_counter()
            segment_seed = (base_seed + segment_index) % (2**63)
            segment_seeds.append(segment_seed)
            LOGGER.info(
                "H3 segment started job=%s segment=%s/%s frames=%s keep_frames=%s",
                _safe_request_name(request_id),
                segment_index + 1,
                len(segments),
                segment.frame_count,
                segment.keep_frames,
            )
            callback_state = {"total": requested_steps}
            phase_times: dict[str, float | None] = {
                "prompt_started": None,
                "sampling_started": None,
                "decode_started": None,
            }

            def status_callback(text: Any, *, _segment_index: int = segment_index) -> None:
                nonlocal sampling_seconds
                now = time.perf_counter()
                message = str(text)
                if message.startswith("Encoding H3"):
                    phase_times["prompt_started"] = now
                elif message.startswith("Decoding H3"):
                    sampling_started = phase_times["sampling_started"]
                    if sampling_started is not None:
                        sampling_seconds += now - sampling_started
                    phase_times["decode_started"] = now
                self._emit(
                    progress_cb,
                    request_id,
                    "inference",
                    f"Segment {_segment_index + 1}/{len(segments)}: {message}",
                    None,
                )

            def model_callback(
                step: int,
                latent: Any,
                _force: bool,
                *,
                _segment_index: int = segment_index,
                **kwargs: Any,
            ) -> None:
                nonlocal prompt_encode_seconds
                if "override_num_inference_steps" in kwargs:
                    callback_state["total"] = int(kwargs["override_num_inference_steps"])
                self._check_cancel(cancel_event)
                self._require_step_finite(
                    latent,
                    f"H3 latent at segment {_segment_index + 1}, step {step + 1}",
                    finite=kwargs.get("latent_is_finite"),
                )
                if step < 0 and phase_times["sampling_started"] is None:
                    now = time.perf_counter()
                    prompt_started = phase_times["prompt_started"]
                    if prompt_started is not None:
                        prompt_encode_seconds += now - prompt_started
                    phase_times["sampling_started"] = now
                    return
                if step >= 0:
                    steps_per_segment = max(1, callback_state["total"])
                    current_step = _segment_index * steps_per_segment + step + 1
                    global_steps = len(segments) * steps_per_segment
                    progress = 10 + round(82 * current_step / global_steps)
                    self._emit(
                        progress_cb,
                        request_id,
                        "inference",
                        (
                            f"Segment {_segment_index + 1}/{len(segments)} "
                            f"H3 denoising {step + 1}/{steps_per_segment}"
                        ),
                        min(progress, 92),
                        current_step=current_step,
                        total_steps=global_steps,
                    )

            samples = pipeline.generate(
                input_prompt=str(settings["prompt"]),
                image_start=inputs["image_start"] if segment_index == 0 else None,
                image_end=inputs["image_end"] if segment_index == len(segments) - 1 else None,
                input_ref_images=inputs["image_refs"],
                input_video=continuation_video,
                input_waveform=continuation_audio,
                input_waveform_sample_rate=H3_AUDIO_SAMPLE_RATE if continuation_audio is not None else None,
                prefix_frames_count=H3_SEGMENT_OVERLAP_FRAMES if segment_index else 0,
                video_guide=inputs["video_guide"],
                video_guide2=inputs["video_guide2"],
                video_guide3=inputs["video_guide3"],
                audio_guide=inputs["audio_guide"],
                audio_guide2=inputs["audio_guide2"],
                audio_guide3=inputs["audio_guide3"],
                frame_num=segment.frame_count,
                height=inputs["height"],
                width=inputs["width"],
                shift=float(settings.get("flow_shift", 12.0)),
                sampling_steps=requested_steps,
                seed=segment_seed,
                callback=model_callback,
                VAE_tile_size=vae_tile_size,
                reference_image_size=str(settings.get("reference_image_size") or "legacy"),
                comfyui_compat=comfyui_compat,
                audio_prompt_type=str(settings.get("audio_prompt_type") or ""),
                video_prompt_type=str(settings.get("video_prompt_type") or ""),
                fps=int(settings.get("force_fps", H3_FPS)),
                sample_solver=str(settings.get("sample_solver") or "euler"),
                set_progress_status=status_callback,
            )
            if phase_times["decode_started"] is not None:
                decode_seconds += time.perf_counter() - float(phase_times["decode_started"])
            if samples is None:
                self._check_cancel(cancel_event)
                raise RuntimeError(f"MiniMax H3 pipeline returned no media for segment {segment_index + 1}")
            self._check_cancel(cancel_event)
            self._require_finite_samples(samples)

            video = samples.get("x")
            audio = np.asarray(samples.get("audio"), dtype=np.float32)
            sample_rate = int(samples.get("audio_sampling_rate", H3_AUDIO_SAMPLE_RATE))
            if getattr(video, "ndim", None) != 4 or int(video.shape[1]) < segment.drop_frames + segment.keep_frames - 1:
                raise RuntimeError(
                    f"MiniMax H3 returned too few frames for segment {segment_index + 1}: "
                    f"{getattr(video, 'shape', None)}"
                )
            if sample_rate != H3_AUDIO_SAMPLE_RATE:
                raise RuntimeError(f"MiniMax H3 returned unexpected audio sample rate {sample_rate}")

            tail_start = max(0, int(video.shape[1]) - H3_SEGMENT_OVERLAP_FRAMES)
            continuation_video = video[:, tail_start:].detach().to(device="cpu").clone()
            continuation_sample_count = round(H3_SEGMENT_OVERLAP_FRAMES * sample_rate / H3_FPS)
            continuation_audio = audio[-continuation_sample_count:].copy()

            next_cumulative_frames = cumulative_frames + segment.keep_frames
            target_audio_start = round(cumulative_frames * sample_rate / H3_FPS)
            target_audio_end = round(next_cumulative_frames * sample_rate / H3_FPS)
            keep_audio_samples = target_audio_end - target_audio_start
            source_audio_start = round(segment.drop_frames * sample_rate / H3_FPS)
            kept_samples = {
                "x": video[:, segment.drop_frames:segment.drop_frames + segment.keep_frames],
                "audio": self._audio_window(audio, source_audio_start, keep_audio_samples),
                "audio_sampling_rate": sample_rate,
            }
            mux_started = time.perf_counter()
            segment_outputs.append(self._write_outputs(
                kept_samples,
                segment_dir,
                f"{request_id}-segment-{segment_index + 1:02d}",
                inputs["width"],
                inputs["height"],
                segment.keep_frames,
                cancel_event,
                delivery_preset,
                comfyui_compat=comfyui_compat,
            ))
            segment_mux_seconds += time.perf_counter() - mux_started
            cumulative_frames = next_cumulative_frames
            segment_seconds.append(time.perf_counter() - segment_started)
            LOGGER.info(
                "H3 segment completed job=%s segment=%s/%s seconds=%.3f outputs=%s",
                _safe_request_name(request_id),
                segment_index + 1,
                len(segments),
                segment_seconds[-1],
                ",".join(Path(path).name for path in segment_outputs[-1]),
            )
            samples = video = audio = kept_samples = None

        mux_started = time.perf_counter()
        self._emit(progress_cb, request_id, "muxing", "Joining generated video segments", 94)
        generated = self._concat_segment_outputs(
            segment_outputs,
            output_dir,
            temp_dir,
            request_id,
            cumulative_frames,
            cancel_event,
        )
        segment_mux_seconds += time.perf_counter() - mux_started
        return generated, {
            "segment_seconds": segment_seconds,
            "segment_seeds": segment_seeds,
            "segment_mux_seconds": segment_mux_seconds,
            "mux_seconds": segment_mux_seconds,
            "prompt_encode_seconds": prompt_encode_seconds,
            "sampling_seconds": sampling_seconds,
            "vae_decode_seconds": decode_seconds,
            "continuity_strategy": "ref2va_five_frame_prefix" if reference_mode else "fl2va_last_frame_warmup",
            "boundary_warmup_trim_frames": H3_SEGMENT_OVERLAP_FRAMES,
            "audio_strategy": "segment_pcm_global_frame_clock",
        }

    @staticmethod
    def _validate_segmented_reference_capacity(
        inputs: Mapping[str, Any],
        settings: Mapping[str, Any],
        *,
        reference_mode: bool,
    ) -> None:
        if not reference_mode:
            return
        image_count = len(inputs.get("image_refs") or ())
        video_count = sum(inputs.get(key) is not None for key in ("video_guide", "video_guide2", "video_guide3"))
        audio_prompt_type = str(settings.get("audio_prompt_type") or "")
        standalone_audio_count = 0 if "K" in audio_prompt_type else sum(
            inputs.get(key) is not None for key in ("audio_guide", "audio_guide2", "audio_guide3")
        )
        reference_slots = image_count + video_count + standalone_audio_count
        if video_count > 2 or reference_slots > 11:
            raise ValueError(
                "Long Ref2VA generation needs one free video reference slot and one free total reference slot "
                "for five-frame continuation; use at most 2 video references and 11 references total"
            )

    @staticmethod
    def _audio_window(audio: Any, start: int, sample_count: int) -> Any:
        import numpy as np

        array = np.asarray(audio, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != 2:
            raise RuntimeError(f"MiniMax H3 returned invalid stereo audio shape {array.shape}")
        start = max(0, int(start))
        sample_count = max(0, int(sample_count))
        window = array[start:start + sample_count]
        if len(window) == sample_count:
            return window.copy()
        return np.pad(window, ((0, sample_count - len(window)), (0, 0)))

    def _concat_segment_outputs(
        self,
        segment_outputs: Sequence[Sequence[str]],
        output_dir: Path,
        temp_dir: Path,
        request_id: str,
        expected_frames: int,
        cancel_event: Any,
    ) -> tuple[str, ...]:
        import numpy as np
        import soundfile as sf

        pairs: list[tuple[Path, Path]] = []
        for generated in segment_outputs:
            mp4 = next((Path(path) for path in generated if str(path).lower().endswith(".mp4")), None)
            wav = next((Path(path) for path in generated if str(path).lower().endswith(".wav")), None)
            if mp4 is None or wav is None:
                raise RuntimeError("Segment generation did not return both MP4 and WAV outputs")
            pairs.append((mp4, wav))

        name = f"h3-{_safe_request_name(request_id)}"
        wav_path = output_dir / f"{name}.wav"
        mp4_path = output_dir / f"{name}.mp4"
        temp_wav = output_dir / f".{name}.tmp.wav"
        temp_mp4 = output_dir / f".{name}.tmp.mp4"
        concat_list = temp_dir / "segments.ffconcat"
        expected_samples = round(expected_frames * H3_AUDIO_SAMPLE_RATE / H3_FPS)

        try:
            written_samples = 0
            with sf.SoundFile(
                temp_wav,
                mode="w",
                samplerate=H3_AUDIO_SAMPLE_RATE,
                channels=2,
                subtype="FLOAT",
                format="WAV",
            ) as destination:
                for _mp4, wav in pairs:
                    self._check_cancel(cancel_event)
                    with sf.SoundFile(wav, mode="r") as source:
                        if source.samplerate != H3_AUDIO_SAMPLE_RATE or source.channels != 2:
                            raise RuntimeError(f"Segment audio has an unexpected format: {wav.name}")
                        while written_samples < expected_samples:
                            block = source.read(min(65536, expected_samples - written_samples), dtype="float32", always_2d=True)
                            if not len(block):
                                break
                            destination.write(block)
                            written_samples += len(block)
                if written_samples < expected_samples:
                    destination.write(np.zeros((expected_samples - written_samples, 2), dtype=np.float32))

            concat_lines = []
            for mp4, _wav in pairs:
                escaped = mp4.resolve().as_posix().replace("'", "'\\''")
                concat_lines.append(f"file '{escaped}'")
            concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

            ffmpeg, _ = self._ffmpeg_tools()
            command = [
                ffmpeg,
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-i",
                str(temp_wav),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                str(H3_AUDIO_SAMPLE_RATE),
                "-ac",
                "2",
                "-af",
                "apad",
                "-t",
                f"{expected_frames / H3_FPS:.9f}",
                "-movflags",
                "+faststart",
                str(temp_mp4),
            ]
            self._run_process(command, cancel_event, operation="segment-concat", request_id=request_id)
            os.replace(temp_mp4, mp4_path)
            os.replace(temp_wav, wav_path)
            return str(mp4_path), str(wav_path)
        except BaseException:
            temp_mp4.unlink(missing_ok=True)
            temp_wav.unlink(missing_ok=True)
            raise

    @staticmethod
    def _require_finite(value: Any, label: str) -> None:
        import numpy as np
        import torch

        if torch.is_tensor(value):
            if not bool(torch.isfinite(value).all().item()):
                raise FloatingPointError(f"{label} contains non-finite values")
            return
        array = np.asarray(value)
        if array.dtype.kind in {"f", "c"} and not bool(np.isfinite(array).all()):
            raise FloatingPointError(f"{label} contains non-finite values")

    @staticmethod
    def _sage_sm120_pv_decision(requested_attention: str) -> SageSm120PvDecision | None:
        if requested_attention != "sage2":
            return None
        try:
            import torch

            if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
                return None
        except (ImportError, RuntimeError):
            return None
        return resolve_sage_sm120_pv_backend()

    @classmethod
    def _sage_sm120_pv_backend(cls, requested_attention: str) -> str | None:
        decision = cls._sage_sm120_pv_decision(requested_attention)
        return None if decision is None else decision.backend

    @classmethod
    def _require_step_finite(cls, value: Any, label: str, *, finite: Any = None) -> None:
        if finite is not None:
            if not bool(finite):
                raise FloatingPointError(f"{label} contains non-finite values")
            return
        if value is not None:
            cls._require_finite(value, label)

    @classmethod
    def _require_finite_samples(cls, samples: Any) -> None:
        if not isinstance(samples, Mapping):
            return
        cls._require_finite(samples.get("x"), "H3 decoded video")
        cls._require_finite(samples.get("audio"), "H3 decoded audio")

    @staticmethod
    def _validated_vae_tile_size(value: Any) -> int:
        try:
            tile = int(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid H3 VAE tile size: {value!r}") from error
        if tile < 128 or tile > 1024 or tile % 32:
            raise ValueError("H3 VAE tile size must be a multiple of 32 between 128 and 1024")
        return tile

    def _activate_cuda_device(self, torch_module: Any) -> Any | None:
        if torch_module is None:
            return None
        try:
            if not torch_module.cuda.is_available():
                return None
            configured = torch_module.device(self.cuda_device)
            setter = getattr(torch_module.cuda, "set_device", None)
            if callable(setter):
                setter(configured)
            return configured
        except (AttributeError, RuntimeError, TypeError, ValueError) as error:
            raise RuntimeUnavailableError(
                f"Configured CUDA device {self.cuda_device!r} is unavailable: "
                f"{type(error).__name__}: {error}"
            ) from error

    @staticmethod
    def _cuda_memory_snapshot(torch_module: Any) -> dict[str, int] | None:
        if torch_module is None:
            return None
        try:
            if not torch_module.cuda.is_available():
                return None
            free_bytes, total_bytes = torch_module.cuda.mem_get_info()
            reserved_bytes = int(torch_module.cuda.memory_reserved())
            allocated_bytes = int(torch_module.cuda.memory_allocated())
        except (AttributeError, RuntimeError):
            return None
        reclaimable_bytes = max(reserved_bytes - allocated_bytes, 0)
        effective_free_bytes = min(int(total_bytes), int(free_bytes) + reclaimable_bytes)
        return {
            "free_mb": int(free_bytes) // MIB,
            "effective_free_mb": effective_free_bytes // MIB,
            "total_mb": int(total_bytes) // MIB,
            "torch_reserved_mb": reserved_bytes // MIB,
            "torch_allocated_mb": allocated_bytes // MIB,
            "torch_reclaimable_reserved_mb": reclaimable_bytes // MIB,
        }

    @staticmethod
    def _adaptive_transformer_budget(cuda_memory: Mapping[str, Any] | None) -> tuple[int, dict[str, Any]]:
        if not cuda_memory:
            return COMPAT_TRANSFORMER_USEFUL_FLOOR_MB, {
                "transformer_budget_source": "compat_default_no_cuda_snapshot",
                "transformer_budget_reason": "no_cuda_memory_snapshot",
                "cuda_free_mb_at_policy": None,
                "cuda_effective_free_mb_at_policy": None,
                "cuda_total_mb_at_policy": None,
                "cuda_torch_reserved_mb_at_policy": None,
                "cuda_torch_allocated_mb_at_policy": None,
                "cuda_torch_reclaimable_reserved_mb_at_policy": None,
                "vram_working_reserve_mb": None,
                "vram_headroom_mb": COMPAT_VRAM_HEADROOM_MB,
            }

        free_mb = max(0, int(cuda_memory.get("free_mb") or 0))
        effective_free_mb = max(free_mb, int(cuda_memory.get("effective_free_mb") or free_mb))
        total_mb = max(effective_free_mb, int(cuda_memory.get("total_mb") or effective_free_mb))
        torch_reserved_mb = max(0, int(cuda_memory.get("torch_reserved_mb") or 0))
        torch_allocated_mb = max(0, int(cuda_memory.get("torch_allocated_mb") or 0))
        torch_reclaimable_reserved_mb = max(
            0,
            int(cuda_memory.get("torch_reclaimable_reserved_mb") or max(torch_reserved_mb - torch_allocated_mb, 0)),
        )
        working_reserve_mb = max(5500, int(total_mb * 0.35))
        available_mb = max(0, effective_free_mb - working_reserve_mb - COMPAT_VRAM_HEADROOM_MB)
        adaptive_cap_mb = min(COMPAT_TRANSFORMER_MAX_MB, max(COMPAT_TRANSFORMER_USEFUL_FLOOR_MB, int(total_mb * 0.38)))
        candidate_mb = min(available_mb, adaptive_cap_mb)
        if candidate_mb >= COMPAT_TRANSFORMER_USEFUL_FLOOR_MB:
            budget_mb = max(COMPAT_TRANSFORMER_USEFUL_FLOOR_MB, (candidate_mb // 256) * 256)
            reason = "free_vram_supports_recurrent_block_preload"
        else:
            budget_mb = COMPAT_TRANSFORMER_FALLBACK_MB
            reason = "low_free_vram_safe_fallback"
        return budget_mb, {
            "transformer_budget_source": "adaptive_cuda_free_vram",
            "transformer_budget_reason": reason,
            "cuda_free_mb_at_policy": free_mb,
            "cuda_effective_free_mb_at_policy": effective_free_mb,
            "cuda_total_mb_at_policy": total_mb,
            "cuda_torch_reserved_mb_at_policy": torch_reserved_mb,
            "cuda_torch_allocated_mb_at_policy": torch_allocated_mb,
            "cuda_torch_reclaimable_reserved_mb_at_policy": torch_reclaimable_reserved_mb,
            "vram_working_reserve_mb": working_reserve_mb,
            "vram_headroom_mb": COMPAT_VRAM_HEADROOM_MB,
        }

    @classmethod
    def _runtime_policy(
        cls,
        settings: Mapping[str, Any],
        *,
        cuda_memory: Mapping[str, Any] | None = None,
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        mode = str(settings.get("acceleration_mode") or "native")
        compat = mode == "comfyui_compat" or bool(settings.get("comfyui_compat", False))
        adaptive_transformer_budget, budget_diagnostics = cls._adaptive_transformer_budget(cuda_memory)
        transformer_budget_explicit = "mmgp_transformer_budget" in settings
        transformer_budget = (
            int(settings["mmgp_transformer_budget"])
            if transformer_budget_explicit
            else adaptive_transformer_budget
            if compat
            else 100
        )
        if transformer_budget_explicit:
            budget_diagnostics = {
                **budget_diagnostics,
                "transformer_budget_source": "explicit_setting",
                "transformer_budget_reason": "mmgp_transformer_budget_override",
            }
        # The compatibility mode mirrors the portable part of the ComfyUI
        # path: more resident DiT/text-encoder budget and tiled VAE.  It does
        # not enable ComfyUI-only EasyCache, wrappers, or block swap.
        defaults = {
            "profile_no": int(settings.get("override_profile", 4)),
            "transformer_budget": transformer_budget,
            "text_encoder_budget": 1536 if compat else 100,
            "other_budget": 3000,
            "perc_reserved_mem_max": 0,
            "vram_safety_coefficient": 0.85 if compat else 0.8,
            "compile": False,
            "quantize_transformer": False,
            "qkv_splitting": not compat,
        }
        policy = {
            "acceleration_mode": mode,
            "profile_no": int(settings.get("mmgp_profile", defaults["profile_no"])),
            "transformer_budget": int(settings.get("mmgp_transformer_budget", defaults["transformer_budget"])),
            "text_encoder_budget": int(settings.get("mmgp_text_encoder_budget", defaults["text_encoder_budget"])),
            "other_budget": int(settings.get("mmgp_other_budget", defaults["other_budget"])),
            "perc_reserved_mem_max": float(settings.get("mmgp_perc_reserved_mem_max", defaults["perc_reserved_mem_max"])),
            "vram_safety_coefficient": float(settings.get("mmgp_vram_safety_coefficient", defaults["vram_safety_coefficient"])),
            "compile": bool(settings.get("mmgp_compile", defaults["compile"])),
            "quantize_transformer": bool(settings.get("mmgp_quantize_transformer", defaults["quantize_transformer"])),
            "qkv_splitting": bool(settings.get("qkv_splitting", defaults["qkv_splitting"])),
            "transformer_double_buffer_floor_mb": COMPAT_TRANSFORMER_DOUBLE_BUFFER_FLOOR_MB if compat else None,
            **budget_diagnostics,
        }
        key_fields = (
            "acceleration_mode",
            "profile_no",
            "transformer_budget",
            "text_encoder_budget",
            "other_budget",
            "perc_reserved_mem_max",
            "vram_safety_coefficient",
            "compile",
            "quantize_transformer",
            "qkv_splitting",
        )
        key = tuple((name, policy[name]) for name in key_fields)
        return key, policy

    @staticmethod
    def _runtime_budgets(policy: Mapping[str, Any]) -> dict[str, int]:
        return {
            "transformer": int(policy["transformer_budget"]),
            "text_encoder": int(policy["text_encoder_budget"]),
            "*": int(policy["other_budget"]),
        }

    def _load_pipeline(
        self,
        files: DirectModelFiles,
        profile_no: int,
        *,
        settings: Mapping[str, Any] | None = None,
        runtime_policy: Mapping[str, Any] | None = None,
        policy_key: tuple[Any, ...] | None = None,
        request_id: str | None = None,
    ) -> Any:
        safe_request_id = _safe_request_name(request_id or "model-load")
        self._last_pipeline_cache_hit = False
        LOGGER.info(
            "H3 model validation started job=%s transformer=%s text_encoder=%s video_vae=%s audio_vae=%s turbo_lora=%s",
            safe_request_id,
            files.transformer.name,
            files.text_encoder.name,
            files.video_vae.name,
            files.audio_vae.name,
            files.turbo_lora.name if files.turbo_lora is not None else "disabled",
        )
        files.validate()
        cache_key = files.cache_key()
        if runtime_policy is None or policy_key is None:
            policy_key, resolved_policy = self._runtime_policy(settings or {"override_profile": profile_no})
            policy = resolved_policy
        else:
            policy = dict(runtime_policy)
        if self._pipeline is not None and cache_key == self._loaded_key:
            exact_policy_hit = policy_key == self._loaded_policy_key
            adaptive_policy_hit = self._adaptive_policy_cache_compatible(policy, policy_key)
            if exact_policy_hit or adaptive_policy_hit:
                self._last_pipeline_cache_hit = True
                LOGGER.info(
                    "H3 model cache hit job=%s policy=%s",
                    safe_request_id,
                    "exact" if exact_policy_hit else "adaptive",
                )
                return self._pipeline
        if self._pipeline is not None:
            LOGGER.info("H3 model cache miss job=%s releasing_previous_pipeline=true", safe_request_id)
        self._release_pipeline()

        self._files_locator.set_checkpoints_paths(
            [str(path) for path in files.checkpoint_search_roots()]
        )

        import torch
        from mmgp import offload

        self._activate_cuda_device(torch)
        previous_device = torch.get_default_device() if hasattr(torch, "get_default_device") else torch.device("cpu")
        try:
            torch.set_default_device("cpu")
            LOGGER.info(
                "H3 model factory started job=%s profile=%s reference_mode=%s qkv_splitting=%s",
                safe_request_id,
                policy["profile_no"],
                files.reference_mode,
                policy["qkv_splitting"],
            )
            pipeline = self._model_module.model_factory(
                str(files.transformer),
                str(files.text_encoder),
                qkv_splitting=policy["qkv_splitting"],
                dtype=torch.bfloat16,
                VAE_dtype=torch.float16,
                save_quantized=False,
                reference_mode=files.reference_mode,
                video_vae_filename=str(files.video_vae),
                audio_vae_filename=str(files.audio_vae),
            )
            turbo_install = None
            turbo_merge = None
            if files.turbo_lora is not None:
                LOGGER.info(
                    "H3 Turbo LoRA adapter install started job=%s file=%s strength=%.3f",
                    safe_request_id,
                    files.turbo_lora.name,
                    files.turbo_lora_strength,
                )
                turbo_install = install_turbo_lora_adapters(
                    pipeline.transformer,
                    files.turbo_lora,
                    strength=files.turbo_lora_strength,
                )
                LOGGER.info(
                    "H3 Turbo LoRA adapters installed job=%s pruned=%s backbone_pairs=%s adaln_pairs=%s",
                    safe_request_id,
                    bool(turbo_install.pruned),
                    int(turbo_install.backbone_pairs),
                    int(turbo_install.adaln_pairs),
                )
                can_merge_backbone = turbo_install.backbone_pairs and (
                    turbo_install.pruned or turbo_install.adaln_pairs == 0
                )
                if can_merge_backbone:
                    LOGGER.info("H3 Turbo LoRA quantized merge started job=%s", safe_request_id)
                    turbo_merge = merge_turbo_lora_into_int8_convrot(
                        pipeline.transformer,
                        files.turbo_lora,
                        strength=files.turbo_lora_strength,
                        expected_pairs=turbo_install.backbone_pairs,
                    )
                    LOGGER.info(
                        "H3 Turbo LoRA quantized merge finished job=%s applied=%s pairs=%s cache_hit=%s seconds=%.3f fallback=%s",
                        safe_request_id,
                        bool(turbo_merge.applied),
                        int(turbo_merge.merged_pairs),
                        bool(turbo_merge.cache_hit),
                        float(turbo_merge.seconds),
                        _safe_log_text(turbo_merge.reason or "none"),
                    )
            use_mmgp_lora = files.turbo_lora is not None and not bool(turbo_merge and turbo_merge.applied)
            pipe = {
                "transformer": pipeline.transformer,
                "text_encoder": pipeline.text_encoder.language_model,
                "vision_encoder": pipeline.text_encoder.visual,
                "vae": pipeline.video_decoder,
                "video_encoder": pipeline.video_encoder,
                "audio_vae": pipeline.audio_vae,
            }
            budgets = self._runtime_budgets(policy)
            LOGGER.info(
                "H3 MMGP profile started job=%s profile=%s transformer_budget_mb=%s text_encoder_budget_mb=%s other_budget_mb=%s",
                safe_request_id,
                policy["profile_no"],
                budgets["transformer"],
                budgets["text_encoder"],
                budgets["*"],
            )
            offload_object = offload.profile(
                pipe,
                profile_no=policy["profile_no"],
                compile=policy["compile"],
                quantizeTransformer=policy["quantize_transformer"],
                loras=["transformer"] if use_mmgp_lora else [],
                perc_reserved_mem_max=policy["perc_reserved_mem_max"],
                vram_safety_coefficient=policy["vram_safety_coefficient"],
                convertWeightsFloatTo=torch.bfloat16,
                coTenantsMap={},
                extraModelsToQuantize=None,
                budgets=budgets,
            )
            if use_mmgp_lora:
                LOGGER.info("H3 Turbo LoRA MMGP load started job=%s file=%s", safe_request_id, files.turbo_lora.name)
                offload.load_loras_into_model(
                    pipeline.transformer,
                    [str(files.turbo_lora)],
                    [float(files.turbo_lora_strength)],
                    activate_all_loras=True,
                    preprocess_sd=turbo_install.preprocess_state_dict,
                    pinnedLora=True,
                    split_linear_modules_map=getattr(pipeline.transformer, "split_linear_modules_map", None),
                )
                errors = tuple(getattr(pipeline.transformer, "_loras_errors", ()) or ())
                if errors:
                    messages = "; ".join(str(item[1] if isinstance(item, tuple) and len(item) > 1 else item) for item in errors)
                    raise RuntimeError(f"MiniMax H3 Turbo LoRA could not be loaded: {messages}")
                LOGGER.info("H3 Turbo LoRA MMGP load completed job=%s", safe_request_id)
            if files.turbo_lora is not None:
                pipeline._h3_turbo_install = turbo_install
                pipeline._h3_turbo_quantized_merge = turbo_merge
        except BaseException:
            self._release_pipeline()
            raise
        finally:
            torch.set_default_device(previous_device)
        self._pipeline = pipeline
        self._offload_object = offload_object
        self._loaded_key = cache_key
        self._loaded_policy_key = policy_key
        self._loaded_runtime_policy = dict(policy)
        LOGGER.info(
            "H3 pipeline load completed job=%s turbo_lora=%s mmgp_lora=%s",
            safe_request_id,
            files.turbo_lora is not None,
            use_mmgp_lora,
        )
        return pipeline

    def _adaptive_policy_cache_compatible(
        self,
        policy: Mapping[str, Any],
        policy_key: tuple[Any, ...],
    ) -> bool:
        loaded_policy = self._loaded_runtime_policy
        loaded_key = self._loaded_policy_key
        if loaded_policy is None or loaded_key is None:
            return False
        adaptive_sources = {
            "adaptive_cuda_free_vram",
            "compat_default_no_cuda_snapshot",
        }
        if policy.get("transformer_budget_source") not in adaptive_sources:
            return False
        if loaded_policy.get("transformer_budget_source") not in adaptive_sources:
            return False
        requested_items = dict(policy_key)
        loaded_items = dict(loaded_key)
        requested_items.pop("transformer_budget", None)
        loaded_items.pop("transformer_budget", None)
        return requested_items == loaded_items

    @staticmethod
    def _attention_scope_metrics(requested_attention: str, comfyui_compat: bool) -> dict[str, Any]:
        if not comfyui_compat:
            return {
                "attention_scope": "pipeline_global",
                "dit_attention": requested_attention,
                "non_dit_attention": requested_attention,
                "dit_fused_rms_rope": False,
            }
        return {
            "attention_scope": "main_dit_blocks_only",
            "dit_attention": requested_attention,
            "non_dit_attention": "sdpa",
            "dit_fused_rms_rope": True,
        }

    @contextmanager
    def _pipeline_attention_scope(self, pipeline: Any, requested_attention: str, comfyui_compat: bool):
        transformer = pipeline.transformer
        attributes = {
            "_h3_main_attention_mode": requested_attention if comfyui_compat else None,
            "_h3_comfyui_fused_rms_rope": bool(comfyui_compat),
        }
        previous = {name: getattr(transformer, name, None) for name in attributes}
        transformer_module = sys.modules.get("models.minimax_h3.transformer")
        reset_status = getattr(transformer_module, "reset_minimax_h3_attention_backend_status", None)
        if callable(reset_status):
            reset_status()
        for name, value in attributes.items():
            setattr(transformer, name, value)
        global_attention = "sdpa" if comfyui_compat else requested_attention
        try:
            with self._attention_module.attention_config_shared_state(global_attention):
                yield
        finally:
            for name, value in previous.items():
                setattr(transformer, name, value)

    @staticmethod
    def _mmgp_residency_metrics(offload_object: Any) -> dict[str, Any]:
        if offload_object is None:
            return {}
        sizes = getattr(offload_object, "blocks_of_modules_sizes", {}) or {}
        preloaded_by_model = getattr(offload_object, "preloaded_blocks_per_model", {}) or {}
        metrics: dict[str, Any] = {}
        for model_id in ("transformer", "text_encoder"):
            base_bytes = int(sizes.get(model_id, 0) or 0)
            recurrent_prefix = f"{model_id}/blocks" if model_id == "transformer" else f"{model_id}/"
            block_sizes = [
                int(size)
                for name, size in sizes.items()
                if str(name).startswith(recurrent_prefix)
            ]
            preloaded = preloaded_by_model.get(model_id, {}) or {}
            preloaded_bytes = sum(int(size) for size in preloaded.values())
            metrics[f"mmgp_{model_id}_base_mb"] = round(base_bytes / MIB, 2)
            metrics[f"mmgp_{model_id}_preloaded_blocks"] = len(preloaded)
            metrics[f"mmgp_{model_id}_preloaded_mb"] = round(preloaded_bytes / MIB, 2)
            metrics[f"mmgp_{model_id}_max_shuttle_mb"] = round(max(block_sizes, default=0) / MIB, 2)
        return metrics

    def _release_pipeline(self) -> None:
        offload_object = self._offload_object
        had_pipeline = self._pipeline is not None
        if had_pipeline or offload_object is not None:
            LOGGER.info(
                "H3 pipeline release started pipeline_loaded=%s offload_loaded=%s",
                had_pipeline,
                offload_object is not None,
            )
        self._pipeline = None
        self._offload_object = None
        self._loaded_key = None
        self._loaded_policy_key = None
        self._loaded_runtime_policy = None
        self._last_pipeline_cache_hit = False
        if offload_object is not None:
            release = getattr(offload_object, "release", None)
            if callable(release):
                try:
                    release()
                except Exception as error:
                    # Continue to the global MMGP/Torch flush even when a
                    # model-specific release hook is imperfect.
                    LOGGER.warning(
                        "MMGP model release failed error_type=%s detail=%s",
                        type(error).__name__,
                        _safe_log_text(error),
                    )
        try:
            from mmgp import offload

            try:
                offload.shared_state.pop("_cache", None)
                offload.flush_torch_caches()
            except Exception as error:
                LOGGER.warning(
                    "MMGP global cache flush failed error_type=%s detail=%s",
                    type(error).__name__,
                    _safe_log_text(error),
                )
        except ImportError:
            pass
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        except Exception as error:
            LOGGER.warning(
                "Torch CUDA cache flush failed error_type=%s detail=%s",
                type(error).__name__,
                _safe_log_text(error),
            )
        if had_pipeline or offload_object is not None:
            LOGGER.info("H3 pipeline release completed cuda_cache_flushed=true")

    def _prepare_inputs(
        self,
        settings: Mapping[str, Any],
        temp_dir: Path,
        cancel_event: Any,
        progress_cb: EventCallback | None,
        request_id: str,
    ) -> dict[str, Any]:
        try:
            width_text, height_text = str(settings["resolution"]).lower().split("x", 1)
            width, height = int(width_text), int(height_text)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid direct H3 resolution: {settings.get('resolution')!r}") from error

        self._emit(progress_cb, request_id, "preprocessing", "Normalizing images and references", 4)
        image_start = self._load_boundary_image(settings.get("image_start"), width, height)
        image_end = self._load_boundary_image(settings.get("image_end"), width, height)
        image_refs = [self._load_reference_image(path) for path in settings.get("image_refs") or []]

        decoded_videos: dict[str, Any] = {}
        total_video_duration = 0.0
        video_paths = [settings.get("video_guide"), settings.get("video_guide2"), settings.get("video_guide3")]
        comfyui_compat = bool(settings.get("comfyui_compat", False))
        reference_frame_limit = 15 * 24
        if comfyui_compat:
            reference_frame_limit = max(1, min(reference_frame_limit, int(settings.get("video_length") or reference_frame_limit)))
        for index, source in enumerate(video_paths, start=1):
            if not source:
                continue
            source_path = Path(os.fspath(source)).expanduser().resolve()
            key = str(source_path).casefold()
            self._emit(progress_cb, request_id, "preprocessing", f"Decoding reference video {index}", 5 + index)
            decoded, duration = self._decode_reference_video(
                source_path,
                cancel_event,
                comfyui_compat=comfyui_compat,
                max_frames=reference_frame_limit,
            )
            decoded_videos[key] = decoded
            total_video_duration += duration
        if total_video_duration > 15.001:
            raise ValueError(f"MiniMax H3 reference videos must total at most 15 seconds, got {total_video_duration:.2f}")

        audio_paths: list[str | None] = [None, None, None]
        audio_type = str(settings.get("audio_prompt_type") or "")
        total_audio_duration = 0.0
        for index, source in enumerate((settings.get("audio_guide"), settings.get("audio_guide2"), settings.get("audio_guide3"))):
            if not source:
                continue
            source_path = Path(os.fspath(source)).expanduser().resolve()
            target = temp_dir / f"reference-audio-{index + 1}.wav"
            self._emit(progress_cb, request_id, "preprocessing", f"Normalizing reference audio {index + 1}", 8 + index)
            total_audio_duration += self._normalize_audio(source_path, target, cancel_event)
            audio_paths[index] = str(target)
        if total_audio_duration > 15.001:
            raise ValueError(f"MiniMax H3 reference audio must total at most 15 seconds, got {total_audio_duration:.2f}")

        return {
            "width": width,
            "height": height,
            "image_start": image_start,
            "image_end": image_end,
            "image_refs": image_refs or None,
            "video_guide": decoded_videos.get(str(Path(os.fspath(video_paths[0])).expanduser().resolve()).casefold()) if video_paths[0] else None,
            "video_guide2": decoded_videos.get(str(Path(os.fspath(video_paths[1])).expanduser().resolve()).casefold()) if video_paths[1] else None,
            "video_guide3": decoded_videos.get(str(Path(os.fspath(video_paths[2])).expanduser().resolve()).casefold()) if video_paths[2] else None,
            "audio_guide": audio_paths[0],
            "audio_guide2": audio_paths[1],
            "audio_guide3": audio_paths[2],
            "audio_prompt_type": audio_type,
        }

    @staticmethod
    def _load_boundary_image(value: Any, width: int, height: int) -> Any:
        if not value:
            return None
        import numpy as np
        import torch
        from PIL import Image, ImageOps

        path = Path(os.fspath(value)).expanduser().resolve()
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image = ImageOps.fit(image, (width, height), method=Image.Resampling.LANCZOS)
            array = np.asarray(image).copy()
        return torch.from_numpy(array).permute(2, 0, 1).float().div_(127.5).sub_(1.0).unsqueeze(1)

    @staticmethod
    def _load_reference_image(value: Any) -> Any:
        from PIL import Image, ImageOps

        path = Path(os.fspath(value)).expanduser().resolve()
        with Image.open(path) as source:
            return ImageOps.exif_transpose(source).convert("RGB").copy()

    def _decode_reference_video(
        self,
        path: Path,
        cancel_event: Any,
        *,
        comfyui_compat: bool = False,
        max_frames: int = 15 * 24,
    ) -> tuple[Any, float]:
        import numpy as np
        import torch

        ffmpeg, ffprobe = self._ffmpeg_tools()
        probe = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,duration:format=duration", "-of", "json", str(path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if probe.returncode:
            raise RuntimeError(f"ffprobe could not inspect {path.name}: {probe.stderr.strip()}")
        try:
            payload = json.loads(probe.stdout)
            stream = payload["streams"][0]
            source_w, source_h = int(stream["width"]), int(stream["height"])
            duration = float(stream.get("duration") or payload.get("format", {}).get("duration"))
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise RuntimeError(f"ffprobe returned incomplete video metadata for {path.name}") from error
        if not 2.0 <= duration <= 15.001:
            raise ValueError(f"Reference video {path.name} must be between 2 and 15 seconds, got {duration:.2f}")
        target_h, target_w = self._reference_canvas(
            source_w,
            source_h,
            comfyui_compat=comfyui_compat,
        )
        frame_bytes = target_w * target_h * 3
        command = [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-an",
            "-vf",
            f"fps=24,scale={target_w}:{target_h}:flags=lanczos",
            "-frames:v",
            str(max(1, min(15 * 24, int(max_frames)))),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        command = _ffmpeg_progress_command(command)
        raw = bytearray()
        LOGGER.info(
            "FFmpeg reference decode started input=%s duration_seconds=%.3f target=%sx%s max_frames=%s",
            path.name,
            duration,
            target_w,
            target_h,
            max(1, min(15 * 24, int(max_frames))),
        )
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        monitor = _FfmpegStderrMonitor(process, command, operation="reference-decode", request_id=path.name)
        monitor.start()
        self._set_active_process(process)
        try:
            assert process.stdout is not None
            while True:
                self._check_cancel(cancel_event)
                chunk = process.stdout.read(frame_bytes)
                if not chunk:
                    break
                raw.extend(chunk)
            return_code = process.wait()
        finally:
            monitor.finish()
            self._clear_active_process(process)
        if return_code:
            tail = monitor.tail_text() or "no diagnostic output"
            LOGGER.error(
                "FFmpeg reference decode failed input=%s return_code=%s detail=%s",
                path.name,
                return_code,
                tail,
            )
            raise RuntimeError(f"ffmpeg could not decode {path.name}: {tail}")
        frame_count = len(raw) // frame_bytes
        if frame_count == 0:
            raise RuntimeError(f"Reference video has no decodable frames: {path.name}")
        usable = frame_count * frame_bytes
        array = np.frombuffer(memoryview(raw)[:usable], dtype=np.uint8).reshape(frame_count, target_h, target_w, 3).copy()
        LOGGER.info(
            "FFmpeg reference decode completed input=%s frames=%s return_code=0",
            path.name,
            frame_count,
        )
        return torch.from_numpy(array).permute(3, 0, 1, 2).float().div_(127.5).sub_(1.0), duration

    def _normalize_audio(self, source: Path, target: Path, cancel_event: Any) -> float:
        ffmpeg, ffprobe = self._ffmpeg_tools()
        probe = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(source)],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        try:
            duration = float(probe.stdout.strip()) if probe.returncode == 0 else float("nan")
        except ValueError:
            duration = float("nan")
        if not math.isfinite(duration):
            raise RuntimeError(f"ffprobe could not read audio duration for {source.name}: {probe.stderr.strip()}")
        if not 2.0 <= duration <= 15.001:
            raise ValueError(f"Reference audio {source.name} must be between 2 and 15 seconds, got {duration:.2f}")
        command = [
            ffmpeg,
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-i",
            str(source),
            "-vn",
            "-t",
            "15",
            "-ar",
            "32000",
            "-ac",
            "2",
            "-c:a",
            "pcm_f32le",
            str(target),
        ]
        self._run_process(command, cancel_event, operation="audio-normalize", request_id=source.name)
        return duration

    def _write_outputs(
        self,
        samples: Mapping[str, Any],
        output_dir: Path,
        request_id: str,
        expected_width: int,
        expected_height: int,
        expected_frames: int,
        cancel_event: Any,
        delivery_preset: str = "auto",
        *,
        comfyui_compat: bool = False,
    ) -> tuple[str, ...]:
        import numpy as np
        import soundfile as sf
        import torch

        video = samples.get("x")
        audio = np.asarray(samples.get("audio"), dtype=np.float32)
        sample_rate = int(samples.get("audio_sampling_rate", 32000))
        if not torch.is_tensor(video) or video.ndim != 4:
            raise RuntimeError("MiniMax H3 returned an invalid CTHW video tensor")
        if audio.ndim != 2 or audio.shape[1] != 2:
            raise RuntimeError(f"MiniMax H3 returned invalid stereo audio shape {audio.shape}")
        channels, frames, height, width = video.shape
        if channels != 3 or (width, height) != (expected_width, expected_height):
            raise RuntimeError(f"MiniMax H3 returned unexpected video shape {tuple(video.shape)}")
        if frames not in {expected_frames, expected_frames - 1}:
            raise RuntimeError(f"MiniMax H3 returned {frames} frames; expected {expected_frames}")
        if sample_rate != 32000:
            raise RuntimeError(f"MiniMax H3 returned unexpected audio sample rate {sample_rate}")

        name = f"h3-{_safe_request_name(request_id)}"
        wav_path = output_dir / f"{name}.wav"
        mp4_path = output_dir / f"{name}.mp4"
        temp_wav = output_dir / f".{name}.tmp.wav"
        temp_mp4 = output_dir / f".{name}.tmp.mp4"
        sf.write(temp_wav, audio, sample_rate, subtype="FLOAT", format="WAV")

        ffmpeg, _ = self._ffmpeg_tools()
        command = [
            ffmpeg,
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{width}x{height}",
            "-r",
            "24",
            "-i",
            "pipe:0",
            "-i",
            str(temp_wav),
        ]
        delivery_filter = self._delivery_filter(width, height, delivery_preset)
        if delivery_filter is not None:
            command.extend(["-vf", delivery_filter])
        command.extend([
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "19" if comfyui_compat else "16",
            "-tune",
            "film",
            "-pix_fmt",
            "yuv420p",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "32000",
            "-ac",
            "2",
            "-af",
            "apad",
            "-t",
            f"{expected_frames / 24:.9f}",
            "-frames:v",
            str(expected_frames),
            "-movflags",
            "+faststart",
            str(temp_mp4),
        ])
        command = _ffmpeg_progress_command(command)
        LOGGER.info(
            "FFmpeg mux started job=%s frames=%s canvas=%sx%s output=%s",
            _safe_request_name(request_id),
            expected_frames,
            width,
            height,
            mp4_path.name,
        )
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        monitor = _FfmpegStderrMonitor(process, command, operation="mux", request_id=request_id)
        monitor.start()
        self._set_active_process(process)
        try:
            assert process.stdin is not None
            for index in range(expected_frames):
                self._check_cancel(cancel_event)
                # Pipeline outputs are inference tensors. Clone into a normal
                # tensor before the in-place pixel conversion used for FFmpeg.
                source_index = min(index, frames - 1)
                frame = video[:, source_index].detach().to(device="cpu", dtype=torch.float32).clone()
                frame = frame.permute(1, 2, 0).add_(1.0).mul_(127.5).round_().clamp_(0, 255).byte().contiguous()
                process.stdin.write(frame.numpy().tobytes())
            process.stdin.close()
            return_code = process.wait()
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            temp_mp4.unlink(missing_ok=True)
            temp_wav.unlink(missing_ok=True)
            raise
        finally:
            monitor.finish()
            self._clear_active_process(process)
        if return_code:
            temp_mp4.unlink(missing_ok=True)
            temp_wav.unlink(missing_ok=True)
            tail = monitor.tail_text() or "no diagnostic output"
            LOGGER.error(
                "FFmpeg mux failed job=%s return_code=%s detail=%s",
                _safe_request_name(request_id),
                return_code,
                tail,
            )
            raise RuntimeError(f"ffmpeg failed to mux generated media: {tail}")
        os.replace(temp_mp4, mp4_path)
        os.replace(temp_wav, wav_path)
        LOGGER.info(
            "FFmpeg mux completed job=%s output=%s return_code=0",
            _safe_request_name(request_id),
            mp4_path.name,
        )
        return str(mp4_path), str(wav_path)

    @staticmethod
    def _delivery_resolution(width: int, height: int, delivery_preset: str = "auto") -> tuple[int, int]:
        if delivery_preset == "720p_cover":
            supported = {
                (544, 960),
                (576, 1024),
                (480, 864),
                (960, 544),
                (1024, 576),
                (864, 480),
            }
            if (width, height) not in supported:
                raise ValueError(
                    "720p_cover requires an internal canvas of "
                    "544x960, 576x1024, 480x864, 960x544, 1024x576, or 864x480"
                )
            return (1280, 720) if width > height else (720, 1280)
        if delivery_preset != "auto":
            raise ValueError(f"Unsupported delivery preset: {delivery_preset}")
        return {
            (1280, 704): (1280, 720),
            (704, 1280): (720, 1280),
        }.get((width, height), (width, height))

    @classmethod
    def _delivery_filter(cls, width: int, height: int, delivery_preset: str = "auto") -> str | None:
        output_width, output_height = cls._delivery_resolution(width, height, delivery_preset)
        if (output_width, output_height) == (width, height):
            return None
        if delivery_preset == "720p_cover":
            return (
                f"scale={output_width}:{output_height}:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop={output_width}:{output_height}"
            )
        return f"scale={output_width}:{output_height}:flags=lanczos"

    @staticmethod
    def _reference_canvas(
        width: int,
        height: int,
        *,
        comfyui_compat: bool = False,
    ) -> tuple[int, int]:
        ratio = width / height
        if not 0.25 <= ratio <= 4.0:
            raise ValueError(f"MiniMax H3 references require aspect ratio 1:4 to 4:1, got {width}x{height}")
        if comfyui_compat:
            target_w, target_h = float(width), float(height)
            max_pixels = COMFYUI_REFERENCE_MAX_PIXELS
        else:
            if ratio >= 1.0:
                target_w, target_h = 768 * ratio, 768.0
            else:
                target_w, target_h = 768.0, 768 / ratio
            max_pixels = 768 * 1344
        if target_w * target_h > max_pixels:
            scale = math.sqrt(max_pixels / (target_w * target_h))
            target_w *= scale
            target_h *= scale
        return max(32, round(target_h / 32) * 32), max(32, round(target_w / 32) * 32)

    @staticmethod
    def _ffmpeg_tools() -> tuple[str, str]:
        ffmpeg = shutil.which("ffmpeg")
        ffprobe = shutil.which("ffprobe")
        if not ffmpeg or not ffprobe:
            raise RuntimeUnavailableError("FFmpeg and ffprobe are required by the direct H3 runtime")
        return ffmpeg, ffprobe

    def _run_process(
        self,
        command: Sequence[str],
        cancel_event: Any,
        *,
        operation: str = "media",
        request_id: str | None = None,
    ) -> None:
        command = _ffmpeg_progress_command(command)
        LOGGER.info("FFmpeg process started operation=%s job=%s", _safe_log_text(operation), _safe_request_name(request_id or "media"))
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        monitor = _FfmpegStderrMonitor(process, command, operation=operation, request_id=request_id)
        monitor.start()
        self._set_active_process(process)
        try:
            while process.poll() is None:
                self._check_cancel(cancel_event)
                time.sleep(0.05)
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            raise
        finally:
            monitor.finish()
            self._clear_active_process(process)
        if process.returncode:
            tail = monitor.tail_text() or "no diagnostic output"
            LOGGER.error(
                "FFmpeg process failed operation=%s job=%s return_code=%s detail=%s",
                _safe_log_text(operation),
                _safe_request_name(request_id or "media"),
                process.returncode,
                tail,
            )
            raise RuntimeError(f"External media command failed: {tail}")
        LOGGER.info(
            "FFmpeg process completed operation=%s job=%s return_code=0",
            _safe_log_text(operation),
            _safe_request_name(request_id or "media"),
        )

    def _is_cancelled(self, cancel_event: Any) -> bool:
        return self._cancel_requested.is_set() or _external_cancelled(cancel_event)

    def _check_cancel(self, cancel_event: Any) -> None:
        if self._is_cancelled(cancel_event):
            pipeline = self._pipeline
            if pipeline is not None:
                pipeline._interrupt = True
            with self._process_lock:
                process = self._active_process
                if process is not None and process.poll() is None:
                    process.terminate()
            raise InterruptedError("MiniMax H3 generation was cancelled")

    def _set_active_process(self, process: subprocess.Popen[bytes]) -> None:
        with self._process_lock:
            self._active_process = process

    def _clear_active_process(self, process: subprocess.Popen[bytes]) -> None:
        with self._process_lock:
            if self._active_process is process:
                self._active_process = None

    @staticmethod
    def _emit(
        callback: EventCallback | None,
        request_id: str,
        stage: str,
        message: str,
        progress: int | None,
        *,
        current_step: int | None = None,
        total_steps: int | None = None,
    ) -> None:
        LOGGER.info(
            "H3 progress job=%s stage=%s progress=%s step=%s/%s message=%s",
            _safe_request_name(request_id),
            _safe_log_text(stage),
            progress if progress is not None else "-",
            current_step if current_step is not None else "-",
            total_steps if total_steps is not None else "-",
            _safe_log_text(message),
        )
        if callback is None:
            return
        payload = {
            "request_id": request_id,
            "kind": "progress",
            "stage": stage,
            "phase": stage,
            "status": message,
            "message": message,
            "progress": progress,
            "current_step": current_step,
            "total_steps": total_steps,
        }
        try:
            callback(payload)
        except BaseException:
            return


__all__ = ["DirectGenerationOutcome", "DirectH3Runtime", "DirectModelFiles"]
