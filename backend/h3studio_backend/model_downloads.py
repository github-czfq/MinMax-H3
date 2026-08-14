from __future__ import annotations

import asyncio
import importlib
import shutil
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

from .database import Database, utc_now
from .events import EventHub
from .model_libraries import is_reparse_point, is_within_root, normalize_absolute_path, path_identity
from .model_resolver import cached_model_record_matches_file


class ModelDownloadError(ValueError):
    pass


_CATALOG_MODULE_NAME = "_h3studio_engine_catalog.model_catalog"
_CATALOG_LOAD_LOCK = threading.Lock()


def _load_catalog_module(engine_root: Path):
    """Load the engine catalog without executing h3_engine/__init__.py or importing Torch."""
    engine_package = (Path(engine_root) / "h3_engine").resolve()
    if not (engine_package / "model_catalog.py").is_file():
        raise FileNotFoundError(f"H3 engine model catalog is missing: {engine_package}")
    with _CATALOG_LOAD_LOCK:
        existing = sys.modules.get(_CATALOG_MODULE_NAME)
        if existing is not None:
            return existing
        package_name = _CATALOG_MODULE_NAME.partition(".")[0]
        package = types.ModuleType(package_name)
        package.__path__ = [str(engine_package)]
        package.__package__ = package_name
        sys.modules[package_name] = package
        return importlib.import_module(_CATALOG_MODULE_NAME)


class ModelDownloadManager:
    def __init__(
        self,
        database: Database,
        resolver: Any,
        engine: Any,
        events: EventHub,
        *,
        manifest_path: Path,
        managed_model_dir: Path,
        engine_root: Path,
        model_libraries: Any | None = None,
        poll_seconds: float = 0.25,
    ) -> None:
        self.database = database
        self.resolver = resolver
        self.engine = engine
        self.events = events
        self.manifest_path = Path(manifest_path).resolve()
        self.managed_model_dir = Path(managed_model_dir).resolve()
        self.engine_root = Path(engine_root).resolve()
        self.model_libraries = model_libraries
        self.poll_seconds = poll_seconds
        self.catalog_module: Any | None = None
        self.catalog: Any | None = None
        self.load_error: str | None = None
        self._worker: asyncio.Task[None] | None = None
        self._stopping = asyncio.Event()
        self._cancel_events: dict[str, threading.Event] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self.reload_catalog()

    @property
    def available(self) -> bool:
        return self.catalog is not None and self.catalog_module is not None and self.load_error is None

    def reload_catalog(self) -> None:
        try:
            self.catalog_module = _load_catalog_module(self.engine_root)
            self.catalog = self.catalog_module.ModelCatalog.load(self.manifest_path)
            self.load_error = None
        except Exception as exc:
            self.catalog_module = None
            self.catalog = None
            self.load_error = f"{type(exc).__name__}: {exc}"

    async def start(self) -> None:
        if self._worker is None:
            self._loop = asyncio.get_running_loop()
            self._stopping.clear()
            self._worker = asyncio.create_task(self._worker_loop(), name="h3-model-download-worker")

    async def stop(self) -> None:
        self._stopping.set()
        for cancel_event in self._cancel_events.values():
            cancel_event.set()
        if self._worker:
            # Let the worker unwind its cancellable download before the
            # application closes the database or engine.  Cancelling this
            # task directly would detach an in-flight to_thread download.
            try:
                await self._worker
            except asyncio.CancelledError:
                # Preserve compatibility if a caller canceled the worker
                # externally; its shielded thread call has already drained.
                pass
            self._worker = None

    def catalog_summary(self) -> dict[str, Any]:
        catalog = self._require_catalog()
        summary = catalog.summary()
        scanned = {
            path_identity(record["path"]): record
            for record in self.database.list_models()
            if record.get("path")
        }
        installed_bytes = 0
        artifacts = []
        for artifact in catalog.artifacts:
            state = self._catalog_installation(artifact, scanned)
            if state["status"] == "verified":
                installed_bytes += int(state["size"])
            artifacts.append({**artifact.model_dump(), "installation": state})
        return {
            **summary,
            "artifacts": artifacts,
            "managed_model_dir": str(self.managed_model_dir),
            "model_libraries": self._library_roots(),
            "installed_bytes": installed_bytes,
            "available": True,
        }

    def _library_roots(self) -> list[dict[str, Any]]:
        if self.model_libraries is None:
            return [
                {
                    "id": "managed",
                    "path": str(self.managed_model_dir),
                    "layout": "comfyui",
                    "enabled": True,
                    "priority": 0,
                    "source": "managed",
                }
            ]
        roots = [item for item in self.model_libraries.list() if item.get("enabled")]
        roots.sort(
            key=lambda item: (
                -int(item.get("priority", 0)),
                0 if item.get("source") != "managed" else 1,
                str(item.get("path", "")).casefold(),
            )
        )
        return roots

    @staticmethod
    def _artifact_subdirectories(kind: str) -> tuple[str, ...]:
        normalized = kind.casefold()
        if normalized == "diffusion_model" or "diffusion" in normalized:
            return "diffusion_models", "unet", "checkpoints"
        if normalized == "vae" or normalized.endswith("_vae"):
            return ("vae",)
        if "lora" in normalized:
            return "loras", "Lora"
        if normalized.startswith("text_encoder"):
            return "text_encoders", "clip"
        return ()

    def _candidate_paths(
        self,
        root: dict[str, Any],
        artifact: Any,
        scanned: dict[str, dict[str, Any]],
    ) -> tuple[Path, ...]:
        root_path = normalize_absolute_path(str(root["path"]))
        relative_values = (artifact.canonical_path, *artifact.aliases)
        candidates: list[Path] = []
        for value in relative_values:
            relative = Path(*str(value).replace("\\", "/").split("/"))
            candidates.append(root_path / relative)
            if str(root.get("layout") or "auto") != "flat":
                for directory in self._artifact_subdirectories(str(artifact.kind)):
                    candidates.append(root_path / directory / relative)
                    candidates.append(root_path / directory / relative.name)
        allowed_names = {
            Path(*str(value).replace("\\", "/").split("/")).name.casefold()
            for value in relative_values
        }
        for record in scanned.values():
            record_path_value = record.get("path")
            if not record_path_value:
                continue
            record_path = Path(str(record_path_value))
            if record_path.name.casefold() not in allowed_names:
                continue
            if is_within_root(record_path, root_path):
                candidates.append(record_path)
        result: list[Path] = []
        seen: set[str] = set()
        for candidate in candidates:
            try:
                identity = path_identity(candidate)
            except (OSError, ValueError):
                continue
            if identity in seen:
                continue
            seen.add(identity)
            result.append(candidate)
        return tuple(result)

    @staticmethod
    def _safe_candidate(path: Path, root: Path) -> Path | None:
        if not root.is_dir() or is_reparse_point(root) or is_reparse_point(path):
            return None
        try:
            relative = path.relative_to(root)
        except ValueError:
            return None
        current = root
        for part in relative.parts[:-1]:
            current /= part
            if current.exists() and is_reparse_point(current):
                return None
        try:
            resolved = path.resolve(strict=True)
        except OSError:
            return None
        if not resolved.is_file() or not is_within_root(resolved, root):
            return None
        return resolved

    def _inspect_candidate(
        self,
        artifact: Any,
        root: dict[str, Any],
        path: Path,
        scanned: dict[str, dict[str, Any]],
    ) -> dict[str, Any] | None:
        root_path = normalize_absolute_path(str(root["path"]))
        safe_path = self._safe_candidate(path, root_path)
        if safe_path is None:
            return None
        try:
            stat = safe_path.stat()
            size = stat.st_size
        except OSError:
            return None
        accepted_hashes = artifact.accepted_hashes_for_size(size)
        cached_record = scanned.get(path_identity(safe_path), {})
        scan_record_matches = cached_model_record_matches_file(cached_record, stat)
        scanned_record = cached_record if scan_record_matches else {}
        fingerprint = str(scanned_record.get("fingerprint") or "")
        digest = fingerprint.removeprefix("sha256:") if fingerprint.startswith("sha256:") else None
        quick_match = (
            fingerprint.startswith("quick:")
            and scanned_record.get("hash_mode") == "quick"
            and scanned_record.get("compatibility") == "candidate"
            and not scanned_record.get("error")
        )
        if not accepted_hashes:
            status = "size_mismatch"
        elif cached_record and not scan_record_matches:
            status = "unverified"
        elif scanned_record.get("compatibility") == "invalid" or scanned_record.get("error"):
            status = "unverified"
        elif digest is None:
            status = "size_match" if root["source"] == "managed" or quick_match else "unverified"
        elif digest in accepted_hashes:
            status = "verified"
        else:
            status = "hash_mismatch"
        try:
            relative_path = str(safe_path.relative_to(root_path))
        except ValueError:
            relative_path = safe_path.name
        return {
            "artifact_id": artifact.id,
            "path": str(safe_path),
            "status": status,
            "size": int(size),
            "expected_size": int(artifact.size),
            "sha256": digest,
            "expected_sha256": accepted_hashes[0] if accepted_hashes else artifact.sha256,
            "source_root_id": str(root["id"]),
            "source_kind": str(root["source"]),
            "source_priority": int(root.get("priority", 0)),
            "relative_path": relative_path,
            "direct_load": True,
        }

    def _catalog_installation(
        self,
        artifact: Any,
        scanned: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        candidates: list[dict[str, Any]] = []
        status_rank = {
            "verified": 4,
            "size_match": 3,
            "unverified": 2,
            "hash_mismatch": 1,
            "size_mismatch": 0,
        }
        for root in self._library_roots():
            root_candidates = [
                candidate
                for path in self._candidate_paths(root, artifact, scanned)
                if (candidate := self._inspect_candidate(artifact, root, path, scanned)) is not None
            ]
            if not root_candidates:
                continue
            candidates.extend(root_candidates)

        candidates.sort(
            key=lambda candidate: (
                -status_rank.get(str(candidate["status"]), -1),
                -int(candidate.get("source_priority", 0)),
                str(candidate.get("source_root_id", "")).casefold(),
                str(candidate["relative_path"]).casefold(),
            )
        )
        selected = candidates[0] if candidates else None

        if selected is None:
            target = self.managed_model_dir / Path(
                *str(artifact.canonical_path).replace("\\", "/").split("/")
            )
            selected = {
                "artifact_id": artifact.id,
                "path": str(target),
                "status": "missing",
                "size": 0,
                "expected_size": int(artifact.size),
                "sha256": None,
                "expected_sha256": artifact.sha256,
                "source_root_id": "managed",
                "source_kind": "managed",
                "source_priority": 0,
                "relative_path": artifact.canonical_path,
                "direct_load": True,
            }
        return {
            **selected,
            "candidates": [str(candidate["path"]) for candidate in candidates],
            "candidate_details": candidates,
        }

    def create(self, request: dict[str, Any]) -> dict[str, Any]:
        catalog = self._require_catalog()
        try:
            artifacts = catalog.select(
                artifact_ids=request.get("artifact_ids"),
                pack_id=request.get("pack_id"),
                mode=request.get("mode"),
            )
        except KeyError as exc:
            raise ModelDownloadError(str(exc)) from exc
        downloader = self.catalog_module.ModelDownloader(
            catalog,
            self.managed_model_dir,
            layout="comfyui",
            endpoint=request.get("endpoint"),
            chunk_bytes=int(catalog.payload.get("download", {}).get("chunk_bytes", 4 * 1024 * 1024)),
            attempts=int(catalog.payload.get("download", {}).get("attempts", 20)),
        )
        required_bytes = 0
        selected = []
        for artifact in artifacts:
            state = downloader.inspect(artifact, verify_hash=False)
            if state.status not in {"size_match", "verified"}:
                required_bytes += artifact.size
            selected.append(artifact.model_dump())
        self.managed_model_dir.mkdir(parents=True, exist_ok=True)
        free_bytes = shutil.disk_usage(self.managed_model_dir).free
        safety_bytes = 1024 * 1024 * 1024
        if free_bytes < required_bytes + safety_bytes:
            raise ModelDownloadError(
                f"insufficient model disk space: need {required_bytes + safety_bytes} bytes including safety reserve, "
                f"have {free_bytes}"
            )
        return self.database.create_model_download(
            request,
            selected,
            sum(int(artifact.size) for artifact in artifacts),
        )

    def get(self, download_id: str) -> dict[str, Any] | None:
        return self.database.get_model_download(download_id)

    def list(
        self,
        *,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        return self.database.list_model_downloads(status=status, limit=limit, offset=offset)

    def cancel(self, download_id: str) -> dict[str, Any] | None:
        record = self.database.request_model_download_cancel(download_id)
        cancel_event = self._cancel_events.get(download_id)
        if cancel_event:
            cancel_event.set()
        if record:
            self._publish("model_download.cancel_requested", record)
        return record

    def _require_catalog(self):
        if not self.available:
            raise ModelDownloadError(self.load_error or "model catalog is unavailable")
        return self.catalog

    async def _worker_loop(self) -> None:
        while not self._stopping.is_set():
            record = await self._await_thread_call(self.database.claim_next_model_download)
            if not record:
                await asyncio.sleep(self.poll_seconds)
                continue
            cancel_event = threading.Event()
            self._cancel_events[record["id"]] = cancel_event
            self._publish("model_download.started", record)
            try:
                await self._await_thread_call(
                    self._run_download,
                    record,
                    cancel_event,
                    cancel_event=cancel_event,
                )
            except asyncio.CancelledError:
                cancel_event.set()
                raise
            finally:
                self._cancel_events.pop(record["id"], None)

    @staticmethod
    async def _await_thread_call(
        method: Any,
        *args: Any,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        """Wait for a worker thread to finish even if its task is canceled."""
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
                    continue
                except BaseException:
                    break
            try:
                task.result()
            except BaseException:
                pass
            raise

    def _run_download(self, record: dict[str, Any], cancel_event: threading.Event) -> None:
        download_id = record["id"]
        catalog = self._require_catalog()
        selected_ids = [item["id"] for item in record["selected"]]
        artifacts = catalog.select(artifact_ids=selected_ids)
        request = record["request"]
        downloader = self.catalog_module.ModelDownloader(
            catalog,
            self.managed_model_dir,
            layout="comfyui",
            endpoint=request.get("endpoint"),
            chunk_bytes=int(catalog.payload.get("download", {}).get("chunk_bytes", 4 * 1024 * 1024)),
            attempts=int(catalog.payload.get("download", {}).get("attempts", 20)),
        )
        bytes_by_artifact = {artifact.id: 0 for artifact in artifacts}
        total_bytes = sum(artifact.size for artifact in artifacts)
        last_update = 0.0
        last_status: tuple[str, str] | None = None

        def progress(payload: dict[str, Any]) -> None:
            nonlocal last_update, last_status
            current = self.database.get_model_download(download_id)
            if current and current["cancel_requested"]:
                cancel_event.set()
            artifact_id = str(payload.get("artifact_id") or "")
            bytes_by_artifact[artifact_id] = int(payload.get("downloaded_bytes") or 0)
            downloaded = sum(bytes_by_artifact.values())
            status_key = (artifact_id, str(payload.get("status") or ""))
            now = time.monotonic()
            if now - last_update < 0.25 and status_key == last_status:
                return
            last_update = now
            last_status = status_key
            updated = self.database.update_model_download(
                download_id,
                progress=min(1.0, downloaded / total_bytes) if total_bytes else 1.0,
                downloaded_bytes=downloaded,
                current_artifact=artifact_id or None,
                artifact_states=[payload],
            )
            if updated:
                self._publish("model_download.progress", updated)

        try:
            states = downloader.download_many(artifacts, progress=progress, cancel_event=cancel_event)
            if cancel_event.is_set():
                raise InterruptedError(f"model download cancelled: {download_id}")
            artifact_states = [state.model_dump() for state in states]
            backend_scan = self.resolver.scan([str(self.managed_model_dir)], "sha256")
            engine_scan = self.engine.scan_models(
                [str(self.managed_model_dir)],
                verified_records=backend_scan.get("models", []),
            )
            completed = self.database.update_model_download(
                download_id,
                status="completed",
                progress=1.0,
                downloaded_bytes=total_bytes,
                current_artifact=None,
                artifact_states=artifact_states,
                validation={"backend": backend_scan, "engine": engine_scan},
                finished_at=utc_now(),
            )
            if completed:
                self._publish("model_download.completed", completed)
        except InterruptedError as exc:
            canceled = self.database.update_model_download(
                download_id,
                status="canceled",
                current_artifact=None,
                error={"code": "download_canceled", "message": str(exc)},
                finished_at=utc_now(),
            )
            if canceled:
                self._publish("model_download.canceled", canceled)
        except Exception as exc:
            failed = self.database.update_model_download(
                download_id,
                status="failed",
                current_artifact=None,
                error={"code": "download_failed", "message": f"{type(exc).__name__}: {exc}"},
                finished_at=utc_now(),
            )
            if failed:
                self._publish("model_download.failed", failed)

    def _publish(self, event_type: str, record: dict[str, Any]) -> None:
        event = {
            "sequence": None,
            "job_id": None,
            "type": event_type,
            "payload": {"download": record},
            "created_at": utc_now(),
        }
        if self._loop and self._loop.is_running():
            self._loop.call_soon_threadsafe(self.events.publish_nowait, event)
