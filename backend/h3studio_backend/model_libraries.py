from __future__ import annotations

import json
import os
import stat
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


MODEL_LIBRARY_SCHEMA_VERSION = 1
MODEL_LIBRARY_LAYOUTS = frozenset({"auto", "comfyui", "flat"})
MODEL_LIBRARY_DIRECTORIES = (
    "diffusion_models",
    "vae",
    "loras",
    "text_encoders",
)
MODEL_LIBRARY_COMPAT_DIRECTORIES = frozenset(
    (*MODEL_LIBRARY_DIRECTORIES, "unet", "checkpoints", "Lora", "clip")
)
_REPARSE_POINT_FLAG = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_reparse_point(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    return path.is_symlink() or bool(
        int(getattr(info, "st_file_attributes", 0)) & _REPARSE_POINT_FLAG
    )


def normalize_absolute_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("model library path must be absolute")
    try:
        return path.resolve(strict=False)
    except OSError:
        return path.absolute()


def path_identity(value: str | Path) -> str:
    path = normalize_absolute_path(value)
    return os.path.normcase(os.path.normpath(str(path)))


def is_within_root(path: Path, root: Path) -> bool:
    try:
        return os.path.commonpath((path_identity(path), path_identity(root))) == path_identity(root)
    except (OSError, ValueError):
        return False


class ModelLibraryRegistry:
    def __init__(
        self,
        config_path: Path,
        managed_model_dir: Path,
        bootstrap_roots: Iterable[Path] = (),
    ) -> None:
        self.config_path = normalize_absolute_path(config_path)
        self.managed_model_dir = normalize_absolute_path(managed_model_dir)
        self._lock = threading.RLock()
        self._items: list[dict[str, Any]] = []
        self._managed_scan: dict[str, Any] = {
            "last_scan_at": None,
            "last_scan_count": 0,
        }
        self.load_error: str | None = None
        self._load(tuple(bootstrap_roots))

    def _load(self, bootstrap_roots: tuple[Path, ...]) -> None:
        config_exists = self.config_path.is_file()
        raw_items: list[Any] = []
        if config_exists:
            try:
                payload = json.loads(self.config_path.read_text(encoding="utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("model library config root must be an object")
                raw_items = payload.get("roots", [])
                if not isinstance(raw_items, list):
                    raise ValueError("model library roots must be a list")
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                self.load_error = f"{type(exc).__name__}: {exc}"
                raw_items = []

        seen = {path_identity(self.managed_model_dir)}
        items: list[dict[str, Any]] = []
        for raw in raw_items:
            try:
                item = self._validated_record(raw)
                identity = path_identity(item["path"])
            except (KeyError, TypeError, ValueError, OSError):
                continue
            if identity in seen:
                continue
            seen.add(identity)
            items.append(item)

        if not config_exists:
            for root in bootstrap_roots:
                try:
                    path = normalize_absolute_path(root)
                    identity = path_identity(path)
                except (OSError, ValueError):
                    continue
                if identity in seen:
                    continue
                seen.add(identity)
                now = utc_now()
                items.append(
                    {
                        "id": str(uuid.uuid4()),
                        "path": str(path),
                        "name": path.name or str(path),
                        "layout": "auto",
                        "enabled": True,
                        "priority": 50,
                        "source": "environment",
                        "created_at": now,
                        "updated_at": now,
                        "last_scan_at": None,
                        "last_scan_count": 0,
                    }
                )

        self._items = items
        if not config_exists:
            self._persist()

    @staticmethod
    def _validated_record(raw: Any) -> dict[str, Any]:
        if not isinstance(raw, dict):
            raise TypeError("model library record must be an object")
        original = Path(str(raw["path"])).expanduser()
        if not original.is_absolute():
            raise ValueError("model library path must be absolute")
        if original.exists() and is_reparse_point(original):
            raise ValueError("model library root cannot be a symlink, junction, or reparse point")
        path = normalize_absolute_path(original)
        layout = str(raw.get("layout") or "auto")
        if layout not in MODEL_LIBRARY_LAYOUTS:
            raise ValueError(f"unsupported model library layout: {layout}")
        source = str(raw.get("source") or "user")
        if source not in {"environment", "user"}:
            source = "user"
        name = str(raw.get("name") or path.name or path).strip()
        if not name:
            name = path.name or str(path)
        created_at = str(raw.get("created_at") or utc_now())
        return {
            "id": str(raw.get("id") or uuid.uuid4()),
            "path": str(path),
            "name": name,
            "layout": layout,
            "enabled": bool(raw.get("enabled", True)),
            "priority": int(raw.get("priority", 100)),
            "source": source,
            "created_at": created_at,
            "updated_at": str(raw.get("updated_at") or created_at),
            "last_scan_at": raw.get("last_scan_at"),
            "last_scan_count": max(0, int(raw.get("last_scan_count", 0))),
        }

    def _persist(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.config_path.with_suffix(self.config_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "schema_version": MODEL_LIBRARY_SCHEMA_VERSION,
                    "roots": self._items,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(temporary, self.config_path)

    @staticmethod
    def _directory_state(path: Path) -> tuple[bool, bool]:
        exists = path.is_dir() and not is_reparse_point(path)
        writable = exists and os.access(path, os.W_OK)
        return exists, writable

    def _public_record(self, item: dict[str, Any]) -> dict[str, Any]:
        path = normalize_absolute_path(item["path"])
        exists, writable = self._directory_state(path)
        count = max(0, int(item.get("last_scan_count", 0)))
        has_entries = False
        if exists:
            try:
                has_entries = next(path.iterdir(), None) is not None
            except OSError:
                has_entries = False
        status = "missing" if not exists else "ready" if count or has_entries else "empty"
        source = str(item["source"])
        can_manage = source == "user"
        return {
            **item,
            "path": str(path),
            "read_only": not writable,
            "exists": exists,
            "status": status,
            "model_count": count,
            "can_update": can_manage,
            "can_remove": can_manage,
            "can_scaffold": source == "user" and writable,
        }

    def _managed_record(self) -> dict[str, Any]:
        now = utc_now()
        return self._public_record(
            {
                "id": "managed",
                "path": str(self.managed_model_dir),
                "name": "Managed models",
                "layout": "comfyui",
                "enabled": True,
                "priority": 0,
                "source": "managed",
                "created_at": now,
                "updated_at": now,
                **self._managed_scan,
            }
        )

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            managed = self._managed_record()
            externals = [self._public_record(dict(item)) for item in self._items]
        externals.sort(key=lambda item: (-int(item["priority"]), str(item["name"]).casefold()))
        return [managed, *externals]

    def get(self, library_id: str) -> dict[str, Any] | None:
        if library_id == "managed":
            return self._managed_record()
        with self._lock:
            item = next((item for item in self._items if item["id"] == library_id), None)
            return self._public_record(dict(item)) if item else None

    def add(
        self,
        path_value: str,
        *,
        name: str | None = None,
        layout: str = "auto",
        enabled: bool = True,
        priority: int = 100,
    ) -> dict[str, Any]:
        original = Path(path_value).expanduser()
        if not original.is_absolute():
            raise ValueError("model library path must be absolute")
        if not original.is_dir():
            raise ValueError("model library path must be an existing directory")
        if is_reparse_point(original):
            raise ValueError("model library root cannot be a symlink, junction, or reparse point")
        path = normalize_absolute_path(original)
        if layout not in MODEL_LIBRARY_LAYOUTS:
            raise ValueError(f"unsupported model library layout: {layout}")
        identity = path_identity(path)
        with self._lock:
            existing = {path_identity(self.managed_model_dir)}
            existing.update(path_identity(item["path"]) for item in self._items)
            if identity in existing:
                raise FileExistsError("model library path is already registered")
            now = utc_now()
            cleaned_name = (name or path.name or str(path)).strip()
            item = {
                "id": str(uuid.uuid4()),
                "path": str(path),
                "name": cleaned_name or path.name or str(path),
                "layout": layout,
                "enabled": bool(enabled),
                "priority": int(priority),
                "source": "user",
                "created_at": now,
                "updated_at": now,
                "last_scan_at": None,
                "last_scan_count": 0,
            }
            self._items.append(item)
            self._persist()
            return self._public_record(dict(item))

    def update(self, library_id: str, **changes: Any) -> dict[str, Any]:
        if library_id == "managed":
            raise PermissionError("the managed model library cannot be updated")
        with self._lock:
            item = next((item for item in self._items if item["id"] == library_id), None)
            if item is None:
                raise KeyError(library_id)
            if item["source"] != "user":
                raise PermissionError("only user model libraries can be updated")
            if "layout" in changes and changes["layout"] not in MODEL_LIBRARY_LAYOUTS:
                raise ValueError(f"unsupported model library layout: {changes['layout']}")
            for field in ("name", "layout", "enabled", "priority"):
                if field in changes:
                    item[field] = changes[field]
            item["updated_at"] = utc_now()
            self._persist()
            return self._public_record(dict(item))

    def remove(self, library_id: str) -> dict[str, Any]:
        if library_id == "managed":
            raise PermissionError("the managed model library cannot be removed")
        with self._lock:
            index = next(
                (index for index, item in enumerate(self._items) if item["id"] == library_id),
                None,
            )
            if index is None:
                raise KeyError(library_id)
            if self._items[index]["source"] != "user":
                raise PermissionError("only user model libraries can be removed")
            item = self._items.pop(index)
            self._persist()
            return self._public_record(dict(item))

    def enabled_paths(self) -> tuple[Path, ...]:
        with self._lock:
            items = [dict(item) for item in self._items if item["enabled"]]
        items.sort(key=lambda item: (-int(item["priority"]), str(item["path"]).casefold()))
        paths = [normalize_absolute_path(item["path"]) for item in items]
        paths.append(self.managed_model_dir)
        return tuple(paths)

    def external_enabled_paths(self) -> tuple[Path, ...]:
        with self._lock:
            items = [dict(item) for item in self._items if item["enabled"]]
        items.sort(key=lambda item: (-int(item["priority"]), str(item["path"]).casefold()))
        return tuple(normalize_absolute_path(item["path"]) for item in items)

    def require_registered_paths(self, paths: Iterable[str | Path]) -> tuple[Path, ...]:
        registered = {path_identity(item["path"]): item for item in self.list()}
        result: list[Path] = []
        seen: set[str] = set()
        for raw in paths:
            path = normalize_absolute_path(raw)
            identity = path_identity(path)
            if identity not in registered:
                raise PermissionError(f"model scan path is not a registered library: {path}")
            if identity not in seen:
                seen.add(identity)
                result.append(path)
        return tuple(result)

    def record_scan(self, library_id: str, count: int) -> dict[str, Any]:
        now = utc_now()
        if library_id == "managed":
            with self._lock:
                self._managed_scan = {
                    "last_scan_at": now,
                    "last_scan_count": max(0, int(count)),
                }
            return self._managed_record()
        with self._lock:
            item = next((item for item in self._items if item["id"] == library_id), None)
            if item is None:
                raise KeyError(library_id)
            item["last_scan_at"] = now
            item["last_scan_count"] = max(0, int(count))
            item["updated_at"] = now
            self._persist()
            return self._public_record(dict(item))

    def library_id_for_path(self, path: str | Path) -> str | None:
        identity = path_identity(path)
        for item in self.list():
            if path_identity(item["path"]) == identity:
                return str(item["id"])
        return None

    def scaffold(self, library_id: str, directories: Iterable[str]) -> dict[str, Any]:
        item = self.get(library_id)
        if item is None:
            raise KeyError(library_id)
        if item["source"] != "user":
            raise PermissionError("only user model libraries can create model directories")
        root = normalize_absolute_path(item["path"])
        if not root.is_dir() or is_reparse_point(root):
            raise ValueError("model library root is unavailable or is a reparse point")

        created: list[str] = []
        existing: list[str] = []
        failed: list[str] = []
        for name in directories:
            if name not in MODEL_LIBRARY_COMPAT_DIRECTORIES:
                failed.append(f"{name}: directory is not allowed")
                continue
            target = root / name
            if target.parent != root or not is_within_root(target, root):
                failed.append(f"{name}: directory escapes the model library")
                continue
            try:
                if target.exists() or is_reparse_point(target):
                    if target.is_dir() and not is_reparse_point(target):
                        existing.append(name)
                    else:
                        failed.append(f"{name}: path is not a normal directory")
                    continue
                target.mkdir()
                created.append(name)
            except OSError as exc:
                failed.append(f"{name}: {type(exc).__name__}: {exc}")
        return {
            "library_id": library_id,
            "root": str(root),
            "created": created,
            "existing": existing,
            "failed": failed,
        }


__all__ = [
    "MODEL_LIBRARY_COMPAT_DIRECTORIES",
    "MODEL_LIBRARY_DIRECTORIES",
    "MODEL_LIBRARY_LAYOUTS",
    "ModelLibraryRegistry",
    "is_reparse_point",
    "is_within_root",
    "normalize_absolute_path",
    "path_identity",
]
