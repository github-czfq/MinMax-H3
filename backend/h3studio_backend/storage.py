from __future__ import annotations

import os
import hashlib
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class StorageError(ValueError):
    pass


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


@dataclass(slots=True)
class StorageLayout:
    data_root: Path
    library_root: Path
    trash_root: Path
    mode: str = "development"

    def __post_init__(self) -> None:
        self.data_root = Path(self.data_root).resolve()
        self.library_root = Path(self.library_root).resolve()
        self.trash_root = Path(self.trash_root).resolve()

    def to_uri(self, value: str | Path) -> str:
        path = Path(value).expanduser().resolve()
        if _inside(path, self.library_root):
            return f"library://{path.relative_to(self.library_root).as_posix()}"
        if _inside(path, self.data_root):
            return f"data://{path.relative_to(self.data_root).as_posix()}"
        # External assets are intentionally retained as absolute legacy paths.
        return str(path)

    def resolve(self, value: str | Path | None) -> Path | None:
        if value is None:
            return None
        raw = str(value)
        if raw.startswith("library://"):
            return self._resolve_relative(self.library_root, raw.removeprefix("library://"))
        if raw.startswith("data://"):
            return self._resolve_relative(self.data_root, raw.removeprefix("data://"))
        return Path(raw).expanduser().resolve()

    @staticmethod
    def _resolve_relative(root: Path, raw: str) -> Path:
        relative = Path(raw.replace("/", os.sep))
        if relative.is_absolute() or ".." in relative.parts:
            raise StorageError("storage URI escapes its configured root")
        resolved = (root / relative).resolve()
        if not _inside(resolved, root):
            raise StorageError("storage URI escapes its configured root")
        return resolved

    def public_info(self) -> dict[str, Any]:
        data_disk = shutil.disk_usage(self.data_root)
        library_disk = shutil.disk_usage(self.library_root)
        return {
            "mode": self.mode,
            "data_root": str(self.data_root),
            "library_root": str(self.library_root),
            "trash_root": str(self.trash_root),
            "data_free_bytes": data_disk.free,
            "data_total_bytes": data_disk.total,
            "library_free_bytes": library_disk.free,
            "library_total_bytes": library_disk.total,
            "portable": self.mode == "portable",
        }

    def migration_preflight(self, target_root: str | Path, required_bytes: int = 0) -> dict[str, Any]:
        target = Path(target_root).expanduser().resolve()
        probe = target if target.exists() else next((parent for parent in target.parents if parent.exists()), None)
        if probe is None:
            raise StorageError("target root has no existing parent")
        if target == self.library_root:
            raise StorageError("target root is already the active library")
        if _inside(target, self.library_root) or _inside(self.library_root, target):
            raise StorageError("target root must not contain or be contained by the active library")
        usage = shutil.disk_usage(probe)
        writable = os.access(probe, os.W_OK)
        return {
            "ok": writable and usage.free >= required_bytes,
            "target_root": str(target),
            "existing_parent": str(probe),
            "required_bytes": max(0, int(required_bytes)),
            "free_bytes": usage.free,
            "writable": writable,
            "same_volume": target.drive.casefold() == self.library_root.drive.casefold(),
            "action": "copy_then_verify_then_switch",
        }

    def migrate_library(self, target_root: str | Path, *, verify_hashes: bool = True) -> dict[str, Any]:
        source = self.library_root.resolve()
        target = Path(target_root).expanduser().resolve()
        files = [path for path in source.rglob("*") if path.is_file()]
        required_bytes = sum(path.stat().st_size for path in files)
        preflight = self.migration_preflight(target, required_bytes)
        if not preflight["ok"]:
            raise StorageError("target library is not writable or does not have enough free space")
        if target.exists() and any(target.iterdir()):
            raise StorageError("target library must not exist or must be empty")
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.parent / f".{target.name}.h3-migrating-{uuid.uuid4().hex}"
        copied_bytes = 0
        try:
            shutil.copytree(source, staging)
            staged_files = [path for path in staging.rglob("*") if path.is_file()]
            if len(staged_files) != len(files):
                raise StorageError("library verification failed: file count changed during copy")
            for source_path in files:
                relative = source_path.relative_to(source)
                copied = staging / relative
                if not copied.is_file() or copied.stat().st_size != source_path.stat().st_size:
                    raise StorageError(f"library verification failed for {relative.as_posix()}")
                if verify_hashes and self._sha256(source_path) != self._sha256(copied):
                    raise StorageError(f"library hash verification failed for {relative.as_posix()}")
                copied_bytes += copied.stat().st_size
            if target.exists():
                target.rmdir()
            staging.replace(target)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging)
            raise
        self.library_root = target
        self.trash_root = target / ".trash"
        self.trash_root.mkdir(parents=True, exist_ok=True)
        return {
            "ok": True,
            "source_root": str(source),
            "target_root": str(target),
            "file_count": len(files),
            "copied_bytes": copied_bytes,
            "verified_hashes": verify_hashes,
            "source_retained": True,
        }

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
