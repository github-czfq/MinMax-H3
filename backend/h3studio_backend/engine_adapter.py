from __future__ import annotations

import importlib
import inspect
import logging
import sys
import threading
from pathlib import Path
from typing import Any, Callable

from .config import BackendSettings


LOGGER = logging.getLogger(__name__)


def _serializable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return value
    if value is None or isinstance(value, (str, int, float, bool, list)):
        return value
    return {"value": str(value)}


class EngineFacade:
    """Late-bound boundary to the standalone GPU runtime.

    The backend deliberately depends on this small behavioral interface instead
    of importing implementation modules from the engine package.
    """

    def __init__(self, settings: BackendSettings, engine: Any | None = None):
        self.settings = settings
        self.engine = engine
        self.load_error: str | None = None
        self.factory_spec = settings.engine_adapter
        # Generation cleanup can be requested by both the job worker and the
        # application lifespan.  Keep calls serialized so an engine's release
        # routine never races with itself during shutdown.
        self._close_lock = threading.RLock()

    @property
    def available(self) -> bool:
        return self.engine is not None and self.load_error is None

    def load(self) -> None:
        if self.engine is not None:
            return
        try:
            sibling_engine = self.settings.workspace_root / "engine"
            if sibling_engine.is_dir() and str(sibling_engine) not in sys.path:
                sys.path.insert(0, str(sibling_engine))
            module_name, separator, attribute = self.factory_spec.partition(":")
            if not separator:
                attribute = "create_engine"
            module = importlib.import_module(module_name)
            factory = getattr(module, attribute)
            self.engine = factory(self.settings.engine_config or None)
            self.load_error = None
        except Exception as exc:  # Engine imports are optional during UI/backend development.
            self.engine = None
            self.load_error = f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _engine_request(request: dict[str, Any]) -> dict[str, Any]:
        mode_map = {"t2v": "text_to_video", "ref2va": "reference"}
        kind_map = {"picture": "image"}
        payload = dict(request)
        payload["mode"] = mode_map.get(str(payload.get("mode")), payload.get("mode"))
        payload["profile"] = payload.get("performance_profile", payload.get("profile", "balanced"))
        payload["request_id"] = str(payload.get("request_id") or payload.get("job_id") or "") or None
        counters = {"image": 0, "video": 0, "audio": 0}
        references = []
        for reference in payload.get("references", ()):  # Assign labels before crossing the engine boundary.
            item = dict(reference)
            item["kind"] = kind_map.get(str(item.get("kind")), item.get("kind"))
            kind = str(item["kind"])
            counters[kind] += 1
            prefix = {"image": "Picture", "video": "Video", "audio": "Audio"}[kind]
            item["label"] = item.get("label") or f"<{prefix} {counters[kind]}>"
            references.append(item)
        payload["references"] = references
        if not payload["request_id"]:
            payload.pop("request_id", None)
        return payload

    def capabilities(self) -> dict[str, Any]:
        if not self.available:
            return {"available": False, "reason": self.load_error or "engine not loaded"}
        method = getattr(self.engine, "capabilities", None)
        result = method() if callable(method) else {}
        return {"available": True, **dict(_serializable(result) or {})}

    def diagnostics(self) -> dict[str, Any]:
        if not self.available:
            return {
                "available": False,
                "adapter": self.factory_spec,
                "load_error": self.load_error or "engine not loaded",
            }
        method = getattr(self.engine, "diagnostics", None)
        try:
            result = method() if callable(method) else {}
            return {"available": True, "adapter": self.factory_spec, **dict(_serializable(result) or {})}
        except Exception as exc:
            return {
                "available": True,
                "adapter": self.factory_spec,
                "diagnostics_error": f"{type(exc).__name__}: {exc}",
            }

    def scan_models(
        self,
        paths: list[str],
        *,
        verified_records: list[dict[str, Any]] | None = None,
    ) -> Any:
        if not self.available:
            return {"available": False, "reason": self.load_error or "engine not loaded"}
        method = getattr(self.engine, "scan_models", None)
        if not callable(method):
            return {"available": True, "supported": False}
        try:
            if verified_records:
                register = getattr(self.engine, "register_verified_model_hashes", None)
                if callable(register):
                    register(verified_records)
            return _serializable(method(paths))
        except Exception as exc:
            return {
                "available": True,
                "supported": True,
                "error": f"{type(exc).__name__}: {exc}",
            }

    def set_model_roots(self, paths: list[str]) -> dict[str, Any]:
        normalized = list(dict.fromkeys(str(Path(path).expanduser().resolve()) for path in paths))
        self.settings.engine_config["model_roots"] = normalized
        if not self.available:
            return {
                "available": False,
                "supported": False,
                "applied": False,
                "restart_required": True,
                "reason": self.load_error or "engine not loaded",
                "model_roots": normalized,
            }
        method = getattr(self.engine, "set_model_roots", None)
        if not callable(method):
            return {
                "available": True,
                "supported": False,
                "applied": False,
                "restart_required": True,
                "model_roots": normalized,
            }
        try:
            result = _serializable(method(normalized))
            payload = dict(result) if isinstance(result, dict) else {}
            return {
                "available": True,
                "supported": True,
                "applied": True,
                "restart_required": False,
                "model_roots": normalized,
                **payload,
            }
        except Exception as exc:
            return {
                "available": True,
                "supported": True,
                "applied": False,
                "restart_required": True,
                "model_roots": normalized,
                "error": f"{type(exc).__name__}: {exc}",
            }

    def preflight(self, request: dict[str, Any]) -> dict[str, Any]:
        if not self.available:
            return {"ok": False, "code": "engine_unavailable", "message": self.load_error}
        method = getattr(self.engine, "preflight", None)
        if not callable(method):
            return {"ok": True}
        result = _serializable(method(self._engine_request(request)))
        if isinstance(result, dict):
            normalized = dict(result)
            normalized["ok"] = bool(normalized.get("ready", normalized.get("ok", True)))
            return normalized
        return {"ok": bool(result)}

    def generate(
        self,
        request: dict[str, Any],
        progress_cb: Callable[[dict[str, Any]], None] | None,
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        if not self.available:
            raise RuntimeError(self.load_error or "engine unavailable")
        method = getattr(self.engine, "generate", None)
        if not callable(method):
            raise RuntimeError("engine does not expose generate()")
        parameters = inspect.signature(method).parameters
        kwargs: dict[str, Any] = {}
        if "progress_cb" in parameters:
            kwargs["progress_cb"] = progress_cb
        if "cancel_event" in parameters:
            kwargs["cancel_event"] = cancel_event
        return dict(_serializable(method(self._engine_request(request), **kwargs)) or {})

    def close(self) -> dict[str, Any]:
        """Release any resident model/runtime state held by the engine.

        The production H3 engine exposes ``close()`` to release its direct
        pipeline and MMGP offload cache.  Test and development engines are
        intentionally lightweight and may not expose that method, so cleanup
        remains an optional, best-effort operation at this boundary.
        """
        try:
            method = getattr(self.engine, "close", None)
            if not callable(method):
                return {"supported": False, "success": True}
            with self._close_lock:
                method()
            return {"supported": True, "success": True}
        except Exception as exc:
            # Cleanup must never turn a completed/failed job into a different
            # failure, nor prevent FastAPI from shutting down cleanly.
            LOGGER.warning("H3 engine cleanup failed (%s)", type(exc).__name__)
            return {
                "supported": True,
                "success": False,
                "error_type": type(exc).__name__,
            }


class TestEngine:
    """Small injectable engine used by API tests; never selected in production."""

    def capabilities(self) -> dict[str, Any]:
        return {"profiles": ["stable", "balanced"], "turbo_enabled": False}

    def diagnostics(self) -> dict[str, Any]:
        return {"device": "test-cpu"}

    def preflight(self, request: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}

    def generate(self, request, progress_cb=None, cancel_event=None):
        if progress_cb:
            progress_cb({"progress": 0.5, "stage": "sampling"})
        if cancel_event and cancel_event.is_set():
            return {"canceled": True}
        return {
            "output_path": str(Path(request.get("output_dir", ".")) / "test.mp4"),
            "metrics": {"total_seconds": 0.01, "peak_vram_bytes": 0},
            "model_fingerprints": {},
        }
