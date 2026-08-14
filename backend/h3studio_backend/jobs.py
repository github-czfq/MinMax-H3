from __future__ import annotations

import asyncio
import json
import logging
import secrets
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .database import Database, utc_now
from .engine_adapter import EngineFacade
from .events import EventHub
from .schemas import (
    GenerationRequest,
    JobStatus,
    SamplingPreset,
    TERMINAL_JOB_STATES,
    TURBO_LORA_MAX_STRENGTH,
)


_TURBO_LORA_RETRY_SAFE_STRENGTH = 0.85
LOGGER = logging.getLogger(__name__)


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


def _resource_snapshot() -> dict[str, int | float]:
    """Collect lightweight process/GPU counters without importing Torch."""
    snapshot: dict[str, int | float] = {}
    try:
        import psutil

        process = psutil.Process()
        memory = process.memory_info()
        cpu = process.cpu_times()
        snapshot["process_rss_bytes"] = int(memory.rss)
        private_bytes = getattr(memory, "private", None)
        if private_bytes is None:
            private_bytes = getattr(process.memory_full_info(), "uss", None)
        if private_bytes is not None:
            snapshot["process_private_bytes"] = int(private_bytes)
        snapshot["process_cpu_time_seconds"] = round(float(cpu.user) + float(cpu.system), 6)
    except Exception:
        # Resource telemetry must never prevent or change cleanup behavior.
        pass

    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None) if torch is not None else None
    try:
        if cuda is not None and bool(cuda.is_available()):
            snapshot["torch_cuda_allocated_bytes"] = int(cuda.memory_allocated())
            snapshot["torch_cuda_reserved_bytes"] = int(cuda.memory_reserved())
    except Exception:
        pass
    return snapshot


def _resource_delta(before: dict[str, int | float], after: dict[str, int | float]) -> dict[str, int | float]:
    return {
        f"{name}_delta": round(float(after[name]) - float(value), 6)
        for name, value in before.items()
        if name in after
    }


def _resource_transition(
    before: dict[str, int | float],
    after: dict[str, int | float],
) -> dict[str, int | float]:
    return {
        **{f"before_{name}": value for name, value in before.items()},
        **{f"after_{name}": value for name, value in after.items()},
        **_resource_delta(before, after),
    }


def _request_summary(request: GenerationRequest | dict[str, Any]) -> dict[str, Any]:
    def value(name: str, default: Any = None) -> Any:
        current = request.get(name, default) if isinstance(request, dict) else getattr(request, name, default)
        return getattr(current, "value", current)

    references = value("references", []) or []
    return {
        "acceleration_mode": str(value("acceleration_mode", "unknown")),
        "frame_count": int(value("frame_count", 0) or 0),
        "height": int(value("height", 0) or 0),
        "mode": str(value("mode", "unknown")),
        "reference_count": len(references) if isinstance(references, (list, tuple)) else 0,
        "sampling_preset": str(value("sampling_preset", "unknown")),
        "steps": int(value("steps", 0) or 0),
        "turbo_lora_variant": str(value("turbo_lora_variant", "unknown")),
        "width": int(value("width", 0) or 0),
    }


def _safe_stage(value: Any) -> str:
    stage = str(value or "running").strip().casefold()
    if stage and len(stage) <= 64 and all(character.isalnum() or character in "._-" for character in stage):
        return stage
    return "running"


def _migrate_legacy_retry_request(value: dict[str, Any]) -> dict[str, Any]:
    request = dict(value)
    preset = str(request.get("sampling_preset", ""))
    if preset not in {SamplingPreset.TURBO_QUALITY.value, SamplingPreset.TURBO_FAST.value}:
        return request

    try:
        legacy_strength = float(request.get("turbo_lora_strength"))
    except (TypeError, ValueError):
        return request
    if legacy_strength <= TURBO_LORA_MAX_STRENGTH:
        return request

    metadata = dict(request.get("metadata") or {})
    metadata["migrated_turbo_lora_strength_from"] = legacy_strength
    metadata["migrated_turbo_lora_strength_to"] = _TURBO_LORA_RETRY_SAFE_STRENGTH
    request["metadata"] = metadata
    request["turbo_lora_strength"] = _TURBO_LORA_RETRY_SAFE_STRENGTH
    return request


class JobConflictError(RuntimeError):
    pass


class JobManager:
    def __init__(
        self,
        database: Database,
        engine: EngineFacade,
        events: EventHub,
        output_dir: str,
        poll_seconds: float = 0.25,
        engine_idle_release_seconds: float = 300.0,
    ):
        self.database = database
        self.engine = engine
        self.events = events
        self.output_dir = output_dir
        self.poll_seconds = poll_seconds
        self.engine_idle_release_seconds = max(0.0, float(engine_idle_release_seconds))
        self._worker: asyncio.Task[None] | None = None
        self._idle_release_task: asyncio.Task[None] | None = None
        self._stopping = asyncio.Event()
        self._active_cancel: dict[str, threading.Event] = {}
        self._job_started_at: dict[str, float] = {}
        self._loop: asyncio.AbstractEventLoop | None = None

    async def start(self) -> None:
        if self._worker is None:
            await self._cancel_idle_release()
            self._stopping.clear()
            self._loop = asyncio.get_running_loop()
            self._worker = asyncio.create_task(self._worker_loop(), name="h3-job-worker")
            _log_event(logging.INFO, "job_worker_started")

    async def stop(self) -> None:
        self._stopping.set()
        await self._cancel_idle_release()
        for cancel_event in self._active_cancel.values():
            cancel_event.set()
        if self._worker:
            # Do not cancel the asyncio worker while it is awaiting
            # ``asyncio.to_thread(engine.generate, ...)``.  Cancelling that
            # await only detaches the coroutine; the underlying generation
            # thread keeps running and a later engine.close() could release
            # its pipeline concurrently.  The cancellation events above let
            # the engine unwind, after which _run_job performs its cleanup.
            worker = self._worker
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                # Keep the worker alive long enough for its to_thread call and
                # finally block to finish before propagating shutdown cancel.
                await asyncio.shield(worker)
                raise
            finally:
                self._worker = None
                _log_event(logging.INFO, "job_worker_stopped")

    async def create(self, request: GenerationRequest, priority: int = 0) -> dict[str, Any]:
        await self._cancel_idle_release()
        request = self._normalized_request(request)
        job = self.database.create_job(request, priority=priority)
        _log_event(
            logging.INFO,
            "job_submitted",
            job_id=job["id"],
            priority=int(priority),
            **_request_summary(request),
        )
        self._broadcast_latest(job["id"], "job.created", {"job": job})
        return job

    async def patch(self, job_id: str, request: GenerationRequest | None, priority: int | None) -> dict[str, Any]:
        job = self.database.get_job(job_id)
        if not job:
            raise KeyError(job_id)
        if JobStatus(job["status"]) not in {
            JobStatus.QUEUED,
            JobStatus.FAILED,
            JobStatus.CANCELED,
            JobStatus.INTERRUPTED,
        }:
            raise JobConflictError("running or completed jobs cannot be edited")
        fields: dict[str, object] = {}
        if request is not None:
            request = self._normalized_request(request)
            fields["request_json"] = json.dumps(
                request.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"), sort_keys=True
            )
        if priority is not None:
            fields["priority"] = priority
        updated = self.database.update_job_fields(job_id, **fields)
        assert updated is not None
        self._record_and_broadcast(job_id, "job.updated", {"job": updated})
        return updated

    async def cancel(self, job_id: str) -> dict[str, Any]:
        job = self.database.get_job(job_id)
        if not job:
            raise KeyError(job_id)
        status = JobStatus(job["status"])
        if status in TERMINAL_JOB_STATES:
            if status == JobStatus.CANCELED:
                return job
            raise JobConflictError(f"cannot cancel a {status.value} job")
        if status == JobStatus.QUEUED:
            updated = self.database.update_job_fields(
                job_id,
                status=JobStatus.CANCELED.value,
                stage="canceled",
                progress=job["progress"],
                cancel_requested=1,
                finished_at=utc_now(),
            )
        else:
            updated = self.database.update_job_fields(job_id, cancel_requested=1, stage="canceling")
            cancel_event = self._active_cancel.get(job_id)
            if cancel_event:
                cancel_event.set()
        assert updated is not None
        self._record_and_broadcast(job_id, "job.cancel_requested", {"job": updated})
        if status == JobStatus.QUEUED:
            await self._schedule_engine_release_if_idle()
        return updated

    async def retry(self, job_id: str) -> dict[str, Any]:
        job = self.database.get_job(job_id)
        if not job:
            raise KeyError(job_id)
        if JobStatus(job["status"]) not in TERMINAL_JOB_STATES:
            raise JobConflictError("only terminal jobs can be retried")
        await self._cancel_idle_release()
        request = GenerationRequest.model_validate(_migrate_legacy_retry_request(job["request"]))
        retried = self.database.create_job(
            request,
            priority=job["priority"],
            retry_of=job["retry_of"] or job["id"],
            attempt=job["attempt"] + 1,
        )
        _log_event(
            logging.INFO,
            "job_retry_submitted",
            attempt=int(retried["attempt"]),
            job_id=retried["id"],
            retry_of=str(retried["retry_of"] or job_id),
            **_request_summary(request),
        )
        self._broadcast_latest(retried["id"], "job.created", {"job": retried})
        return retried

    async def _worker_loop(self) -> None:
        while not self._stopping.is_set():
            if not self.engine.available:
                await asyncio.sleep(max(1.0, self.poll_seconds))
                continue
            job = self.database.claim_next_job()
            if not job:
                await asyncio.sleep(self.poll_seconds)
                continue
            try:
                await self._run_job(job)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._fail(job["id"], "worker_failed", f"{type(exc).__name__}: {exc}")

    async def _run_job(self, job: dict[str, Any]) -> None:
        await self._cancel_idle_release()
        job_id = job["id"]
        self._job_started_at[job_id] = time.perf_counter()
        request = dict(job["request"])
        project_id = str(request.get("project_id") or "legacy-import")
        shot_id = str(request.get("shot_id") or "unassigned")
        job_output_dir = (
            Path(self.output_dir)
            / "projects"
            / project_id
            / "shots"
            / shot_id
            / "jobs"
            / job_id
        )
        job_output_dir.mkdir(parents=True, exist_ok=True)
        request["output_dir"] = str(job_output_dir)
        request["request_id"] = job_id
        cancel_event = threading.Event()
        self._active_cancel[job_id] = cancel_event
        _log_event(logging.INFO, "job_started", job_id=job_id, **_request_summary(request))
        self._record_and_broadcast(job_id, "job.started", {"job": job})
        last_logged_stage: str | None = "preflight"
        _log_event(logging.INFO, "job_stage", job_id=job_id, progress_percent=0.0, stage="preflight")

        def progress_callback(payload: dict[str, Any]) -> None:
            nonlocal last_logged_stage
            progress_payload = dict(payload or {})
            progress = progress_payload.get("progress")
            if progress is None and progress_payload.get("total"):
                progress = progress_payload.get("current", 0) / progress_payload["total"]
            if progress is None and progress_payload.get("total_steps"):
                progress = progress_payload.get("current_step", 0) / progress_payload["total_steps"]
            if progress is not None and float(progress) > 1 and float(progress) <= 100:
                progress = float(progress) / 100
            progress = max(0.0, min(1.0, float(progress or 0.0)))
            stage = str(progress_payload.get("stage") or "running")
            self.database.update_job_fields(job_id, progress=progress, stage=stage)
            log_stage = _safe_stage(stage)
            if log_stage != last_logged_stage:
                last_logged_stage = log_stage
                _log_event(
                    logging.INFO,
                    "job_stage",
                    job_id=job_id,
                    progress_percent=round(progress * 100, 1),
                    stage=log_stage,
                )
            event = self.database.add_event(
                job_id, "job.progress", {"progress": progress, "stage": stage, **progress_payload}
            )
            if self._loop:
                self._loop.call_soon_threadsafe(self.events.publish_nowait, event)

        try:
            try:
                preflight = await self._await_engine_call(
                    self.engine.preflight,
                    request,
                    cancel_event=cancel_event,
                )
            except Exception as exc:
                await self._fail(job_id, "preflight_exception", f"{type(exc).__name__}: {exc}")
                return
            current = self.database.get_job(job_id)
            if current and current["cancel_requested"]:
                cancel_event.set()
            if not preflight.get("ok", True):
                issue_messages = [
                    str(issue.get("message", issue)) if isinstance(issue, dict) else str(issue)
                    for issue in preflight.get("issues", [])
                ]
                message = preflight.get("message") or "; ".join(issue_messages) or str(preflight)
                await self._fail(job_id, "preflight_failed", message)
                return
            if cancel_event.is_set():
                canceled = self.database.update_job_fields(
                    job_id,
                    status=JobStatus.CANCELED.value,
                    stage="canceled",
                    finished_at=utc_now(),
                )
                self._record_and_broadcast(job_id, "job.canceled", {"job": canceled})
                _log_event(logging.INFO, "job_canceled", job_id=job_id, stage="preflight")
                return
            _log_event(logging.INFO, "job_stage", job_id=job_id, progress_percent=0.0, stage="generation")
            last_logged_stage = "generation"
            result = await self._await_engine_call(
                self.engine.generate,
                request,
                progress_callback,
                cancel_event,
                cancel_event=cancel_event,
            )
            current = self.database.get_job(job_id)
            result_status = str(result.get("status", "")).lower()
            canceled = (
                cancel_event.is_set()
                or (current and current["cancel_requested"])
                or result.get("canceled")
                or result.get("cancelled")
                or result_status in {"canceled", "cancelled"}
            )
            if canceled:
                completed = self.database.update_job_fields(
                    job_id,
                    status=JobStatus.CANCELED.value,
                    stage="canceled",
                    finished_at=utc_now(),
                    output_json=json.dumps(result, ensure_ascii=False, default=str),
                )
                self._record_and_broadcast(job_id, "job.canceled", {"job": completed})
                _log_event(
                    logging.INFO,
                    "job_canceled",
                    elapsed_seconds=round(time.perf_counter() - self._job_started_at[job_id], 3),
                    job_id=job_id,
                    stage=_safe_stage(last_logged_stage),
                )
            elif result.get("success") is False or result_status == "failed":
                errors = result.get("errors") or []
                message = "; ".join(
                    str(item.get("message", item)) if isinstance(item, dict) else str(item)
                    for item in errors
                ) or "The engine returned an unsuccessful result."
                await self._fail(job_id, "engine_result_failed", message)
            else:
                completed = self.database.update_job_fields(
                    job_id,
                    status=JobStatus.COMPLETED.value,
                    stage="completed",
                    progress=1.0,
                    output_json=json.dumps(result, ensure_ascii=False, default=str),
                    finished_at=utc_now(),
                )
                metrics = result.get("metrics")
                if isinstance(metrics, dict):
                    self.database.record_benchmark(
                        job_id,
                        str(job["request"].get("performance_profile", "balanced")),
                        result.get("model_fingerprints", {}),
                        metrics,
                    )
                self.database.register_job_outputs(job_id, result)
                self._record_and_broadcast(job_id, "job.completed", {"job": completed})
                generated_files = result.get("generated_files", [])
                _log_event(
                    logging.INFO,
                    "job_completed",
                    elapsed_seconds=round(time.perf_counter() - self._job_started_at[job_id], 3),
                    job_id=job_id,
                    output_count=len(generated_files) if isinstance(generated_files, list) else 0,
                )
        except asyncio.CancelledError:
            cancel_event.set()
            raise
        except Exception as exc:
            await self._fail(job_id, "generation_failed", f"{type(exc).__name__}: {exc}")
        finally:
            self._active_cancel.pop(job_id, None)
            await self._schedule_engine_release()
            self._job_started_at.pop(job_id, None)

    async def _schedule_engine_release(self) -> None:
        await self._cancel_idle_release()
        if self._stopping.is_set():
            _log_event(
                logging.INFO,
                "engine_resources_release_schedule_skipped",
                reason="worker_stopping",
            )
            return
        self._idle_release_task = asyncio.create_task(
            self._release_engine_after_idle(),
            name="h3-engine-idle-release",
        )
        _log_event(
            logging.INFO,
            "engine_resources_release_scheduled",
            idle_seconds=self.engine_idle_release_seconds,
        )

    async def _schedule_engine_release_if_idle(self) -> None:
        if self._active_cancel:
            _log_event(
                logging.INFO,
                "engine_resources_release_schedule_skipped",
                active_job_count=len(self._active_cancel),
                reason="active_job",
            )
            return
        if self.database.list_jobs(status=JobStatus.RUNNING, limit=1):
            _log_event(
                logging.INFO,
                "engine_resources_release_schedule_skipped",
                reason="running_job",
            )
            return
        if self.database.list_jobs(status=JobStatus.QUEUED, limit=1):
            _log_event(
                logging.INFO,
                "engine_resources_release_schedule_skipped",
                reason="queued_job",
            )
            return
        await self._schedule_engine_release()

    async def _cancel_idle_release(self) -> None:
        task = self._idle_release_task
        if task is None:
            return
        self._idle_release_task = None
        if task is asyncio.current_task():
            _log_event(
                logging.INFO,
                "engine_resources_release_cancel_skipped",
                reason="current_task",
            )
            return
        if not task.done():
            _log_event(logging.INFO, "engine_resources_release_cancel_requested")
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            _log_event(logging.INFO, "engine_resources_release_canceled")
        else:
            _log_event(logging.INFO, "engine_resources_release_cancel_skipped", reason="already_finished")

    async def _release_engine_after_idle(self) -> None:
        task = asyncio.current_task()
        try:
            if self.engine_idle_release_seconds > 0:
                _log_event(
                    logging.INFO,
                    "engine_resources_release_wait_started",
                    idle_seconds=self.engine_idle_release_seconds,
                )
                await asyncio.sleep(self.engine_idle_release_seconds)
                _log_event(
                    logging.INFO,
                    "engine_resources_release_wait_completed",
                    idle_seconds=self.engine_idle_release_seconds,
                )
            if self._active_cancel:
                _log_event(
                    logging.INFO,
                    "engine_resources_release_skipped",
                    active_job_count=len(self._active_cancel),
                    reason="active_job",
                )
                return
            if self.database.list_jobs(status=JobStatus.RUNNING, limit=1):
                _log_event(
                    logging.INFO,
                    "engine_resources_release_skipped",
                    reason="running_job",
                )
                return
            if self.database.list_jobs(status=JobStatus.QUEUED, limit=1):
                _log_event(
                    logging.INFO,
                    "engine_resources_release_skipped",
                    reason="queued_job",
                )
                return
            await self._release_engine()
        finally:
            if self._idle_release_task is task:
                self._idle_release_task = None

    async def _release_engine(self) -> None:
        """Release resident model state without affecting job bookkeeping.

        ``EngineFacade.close`` is deliberately best-effort, but retaining the
        attribute lookup here keeps ``JobManager`` compatible with lightweight
        injectable engines used by older callers and tests.
        """
        started: float | None = None
        before: dict[str, int | float] = {}
        try:
            close = getattr(self.engine, "close", None)
            if not callable(close):
                _log_event(logging.INFO, "engine_resources_release_skipped", reason="unsupported")
                return
            started = time.perf_counter()
            before = _resource_snapshot()
            _log_event(logging.INFO, "engine_resources_release_started", **before)
            result = await self._await_engine_call(close)
            after = _resource_snapshot()
            if isinstance(result, dict) and result.get("success") is False:
                _log_event(
                    logging.WARNING,
                    "engine_resources_release_failed",
                    elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
                    error_type=str(result.get("error_type") or "EngineCleanupError"),
                    **_resource_transition(before, after),
                )
                return
            _log_event(
                logging.INFO,
                "engine_resources_release_completed",
                elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
                **_resource_transition(before, after),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Resource cleanup should not rewrite a terminal job state.
            after = _resource_snapshot()
            _log_event(
                logging.WARNING,
                "engine_resources_release_failed",
                elapsed_ms=round((time.perf_counter() - started) * 1000, 1) if started is not None else 0.0,
                error_type=type(exc).__name__,
                **_resource_transition(before, after),
            )
            return

    @staticmethod
    async def _await_engine_call(
        method: Any,
        *args: Any,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        """Run an engine call without detaching its worker thread on cancel.

        ``asyncio.to_thread`` cannot stop a running thread when its awaiting
        task is cancelled.  Shielding a task around it lets us propagate the
        cancellation to the engine, wait for the thread to unwind, and only
        then let the caller's ``finally`` release model resources.
        """
        task = asyncio.create_task(asyncio.to_thread(method, *args))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if cancel_event is not None:
                cancel_event.set()
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    # A second cancellation must not detach the thread.
                    continue
                except BaseException:
                    # The task is done; consume its exception below while
                    # preserving the cancellation that interrupted the call.
                    break
            try:
                task.result()
            except BaseException:
                pass
            raise

    async def _fail(self, job_id: str, code: str, message: str) -> None:
        error = {"code": code, "message": message}
        failed = self.database.update_job_fields(
            job_id,
            status=JobStatus.FAILED.value,
            stage="failed",
            error_json=json.dumps(error, ensure_ascii=False),
            finished_at=utc_now(),
        )
        self._record_and_broadcast(job_id, "job.failed", {"job": failed, "error": error})
        started = self._job_started_at.get(job_id)
        _log_event(
            logging.ERROR,
            "job_failed",
            code=code,
            elapsed_seconds=round(time.perf_counter() - started, 3) if started is not None else None,
            job_id=job_id,
        )

    def _record_and_broadcast(self, job_id: str, event_type: str, payload: dict[str, Any]) -> None:
        event = self.database.add_event(job_id, event_type, payload)
        self.events.publish_nowait(event)

    def _broadcast_latest(self, job_id: str, event_type: str, payload: dict[str, Any]) -> None:
        # create_job records the durable event itself; this avoids a duplicate row.
        self.events.publish_nowait(
            {
                "sequence": None,
                "job_id": job_id,
                "type": event_type,
                "payload": payload,
                "created_at": utc_now(),
            }
        )

    @staticmethod
    def _normalized_request(request: GenerationRequest) -> GenerationRequest:
        updates: dict[str, Any] = {}
        if request.seed == -1:
            updates["seed"] = secrets.randbits(63)
        references = []
        kind_counts: dict[str, int] = {"picture": 0, "video": 0, "audio": 0}
        prefixes = {"picture": "Picture", "video": "Video", "audio": "Audio"}
        changed = False
        for reference in request.references:
            kind = reference.kind.value
            kind_counts[kind] += 1
            label = reference.label or f"<{prefixes[kind]} {kind_counts[kind]}>"
            if label != reference.label:
                changed = True
                reference = reference.model_copy(update={"label": label})
            references.append(reference)
        if changed:
            updates["references"] = references
        return request.model_copy(update=updates) if updates else request
