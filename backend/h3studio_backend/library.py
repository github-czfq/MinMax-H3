from __future__ import annotations

import json
import shutil
import uuid
import zipfile
from pathlib import Path
from typing import Any

from .database import Database, utc_now
from .storage import StorageLayout


class LibraryError(ValueError):
    pass


class LibraryService:
    def __init__(self, database: Database, storage: StorageLayout, cache_dir: Path):
        self.database = database
        self.storage = storage
        self.cache_dir = Path(cache_dir)

    def delete_output(self, output_id: str, strategy: str) -> dict[str, Any]:
        output = self.database.get_output(output_id)
        if not output:
            raise KeyError(output_id)
        if strategy == "record":
            self.database.remove_output_record(output_id)
            return {"id": output_id, "strategy": strategy, "files_removed": 0}
        paths = self._managed_output_paths(output)
        removed = 0
        if strategy == "trash":
            destination = self.storage.trash_root / output_id
            moved: dict[str, str] = {}
            for path in paths:
                if not path.is_file():
                    continue
                destination.mkdir(parents=True, exist_ok=True)
                target = destination / path.name
                if target.exists():
                    target = destination / f"{uuid.uuid4().hex[:8]}-{path.name}"
                shutil.move(str(path), str(target))
                moved[str(path)] = str(target)
                removed += 1
            self.database.remove_output_record(output_id, soft=True)
            return {"id": output_id, "strategy": strategy, "files_removed": removed, "moved": moved}
        if strategy == "permanent":
            for path in paths:
                if path.is_file():
                    path.unlink()
                    removed += 1
            self.database.remove_output_record(output_id)
            return {"id": output_id, "strategy": strategy, "files_removed": removed}
        raise LibraryError("delete strategy must be record, trash, or permanent")

    def _output_paths(self, output: dict[str, Any]) -> list[Path]:
        result: list[Path] = []
        for name in (
            "path", "audio_path", "thumbnail_path", "qa_path", "prompt_path", "manifest_path",
        ):
            value = output.get(name)
            if value:
                path = Path(value).resolve()
                if path not in result:
                    result.append(path)
        return result

    def _managed_output_paths(self, output: dict[str, Any]) -> list[Path]:
        roots = (self.storage.library_root, self.storage.data_root)
        return [
            path
            for path in self._output_paths(output)
            if any(self._is_within(path, root) for root in roots)
        ]

    @staticmethod
    def _is_within(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    def scan_recovery(self, max_items: int = 2000) -> dict[str, Any]:
        known = self.database.known_storage_paths()
        candidates: set[Path] = set()
        roots = [self.storage.data_root / "outputs", self.storage.data_root / "assets", self.storage.library_root / "projects"]
        extensions = {".mp4", ".webm", ".mov", ".mkv", ".wav", ".mp3", ".m4a", ".png", ".jpg", ".jpeg", ".webp"}
        for root in roots:
            if not root.is_dir():
                continue
            for path in root.rglob("*"):
                if len(candidates) >= max_items:
                    break
                if path.is_file() and path.suffix.casefold() in extensions:
                    candidates.add(path.resolve())
        orphaned = sorted(str(path) for path in candidates - known)
        missing = sorted(str(path) for path in known if not path.is_file())
        return {
            "orphaned": orphaned,
            "missing": missing,
            "orphan_count": len(orphaned),
            "missing_count": len(missing),
            "truncated": len(candidates) >= max_items,
            "scanned_roots": [str(root) for root in roots],
        }

    def adopt_orphans(self, paths: list[str], project_id: str | None = None) -> dict[str, Any]:
        if project_id and not self.database.get_project(project_id):
            raise LibraryError("project not found")
        if not project_id:
            existing = self.database.get_project("legacy-import")
            if not existing:
                self.database.create_project(
                    project_id="legacy-import",
                    name="Legacy import",
                    description="Recovered media from an earlier H3 Studio data directory.",
                )
            project_id = "legacy-import"
        known = self.database.known_storage_paths()
        imported: list[dict[str, Any]] = []
        skipped: list[dict[str, str]] = []
        for raw in paths:
            path = Path(raw).expanduser().resolve()
            if not path.is_file():
                skipped.append({"path": str(path), "reason": "missing"})
                continue
            if path in known:
                skipped.append({"path": str(path), "reason": "already indexed"})
                continue
            if path.suffix.casefold() not in {".mp4", ".webm", ".mov", ".mkv"}:
                skipped.append({"path": str(path), "reason": "not a video output"})
                continue
            imported.append(
                self.database.import_output(
                    project_id=project_id,
                    storage_uri=self.storage.to_uri(path),
                    metadata={"recovered": True, "recovered_at": utc_now()},
                )
            )
        return {"project_id": project_id, "imported": imported, "skipped": skipped}

    def export_project(self, project_id: str) -> Path:
        project = self.database.get_project(project_id)
        if not project:
            raise KeyError(project_id)
        shots = self.database.list_shots(project_id)
        assets = self.database.list_assets(project_id)
        outputs, _ = self.database.list_outputs(project_id=project_id, include_deleted=False, limit=10000)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target = self.cache_dir / f"{project_id}-{uuid.uuid4().hex[:8]}.h3proj"
        manifest = {
            "format": "h3proj",
            "version": 1,
            "exported_at": utc_now(),
            "project": project,
            "shots": shots,
            "assets": [],
            "outputs": [],
        }
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for index, asset in enumerate(assets):
                source = Path(asset["path"]) if asset.get("path") else None
                entry = dict(asset)
                if source and source.is_file():
                    archive_name = f"media/assets/{index:04d}-{source.name}"
                    archive.write(source, archive_name)
                    entry["package_path"] = archive_name
                manifest["assets"].append(entry)
            for index, output in enumerate(outputs):
                source = Path(output["path"]) if output.get("path") else None
                entry = dict(output)
                if source and source.is_file():
                    archive_name = f"media/outputs/{index:04d}-{source.name}"
                    archive.write(source, archive_name)
                    entry["package_path"] = archive_name
                manifest["outputs"].append(entry)
            archive.writestr("project.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        return target

    def import_project(self, payload: bytes) -> dict[str, Any]:
        if not payload:
            raise LibraryError("project package is empty")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.cache_dir / f"import-{uuid.uuid4().hex}.h3proj"
        temporary.write_bytes(payload)
        try:
            with zipfile.ZipFile(temporary) as archive:
                self._validate_archive(archive)
                try:
                    manifest = json.loads(archive.read("project.json"))
                except (KeyError, ValueError, json.JSONDecodeError) as exc:
                    raise LibraryError("project package has no valid project.json") from exc
                if manifest.get("format") != "h3proj" or manifest.get("version") != 1:
                    raise LibraryError("unsupported project package version")
                source_project = manifest.get("project") or {}
                new_project_id = str(uuid.uuid4())
                project = self.database.create_project(
                    project_id=new_project_id,
                    name=str(source_project.get("name") or "Imported project"),
                    description=str(source_project.get("description") or ""),
                    settings=dict(source_project.get("settings") or {}),
                )
                shot_map: dict[str, str] = {}
                for item in manifest.get("shots") or []:
                    new_id = str(uuid.uuid4())
                    shot_map[str(item.get("id"))] = new_id
                    self.database.create_shot(
                        new_project_id,
                        shot_id=new_id,
                        position=int(item.get("position", len(shot_map) - 1)),
                        title=str(item.get("title") or "Shot"),
                        prompt=str(item.get("prompt") or ""),
                        mode=str(item.get("mode") or "t2v"),
                        duration=float(item.get("duration", 5)),
                        status=str(item.get("status") or "draft"),
                        seed=int(item.get("seed", -1)),
                        settings=dict(item.get("settings") or {}),
                    )
                destination = self.storage.library_root / "projects" / new_project_id / "imported"
                for collection in ("assets", "outputs"):
                    for item in manifest.get(collection) or []:
                        package_path = item.get("package_path")
                        if not package_path:
                            continue
                        member = archive.getinfo(package_path)
                        destination.mkdir(parents=True, exist_ok=True)
                        target = destination / f"{uuid.uuid4().hex[:8]}-{Path(member.filename).name}"
                        with archive.open(member) as source, target.open("wb") as handle:
                            shutil.copyfileobj(source, handle)
                        if collection == "assets":
                            self.database.create_asset(
                                {
                                    "project_id": new_project_id,
                                    "shot_id": shot_map.get(str(item.get("shot_id"))),
                                    "kind": item.get("kind", "picture"),
                                    "label": item.get("label"),
                                    "name": item.get("name") or target.name,
                                    "storage_uri": self.storage.to_uri(target),
                                    "mime_type": item.get("mime_type"),
                                    "size_bytes": target.stat().st_size,
                                    "sha256": item.get("sha256"),
                                    "duration_seconds": item.get("duration_seconds"),
                                    "width": item.get("width"),
                                    "height": item.get("height"),
                                    "metadata": {**dict(item.get("metadata") or {}), "imported_from_package": True},
                                }
                            )
                        else:
                            self.database.import_output(
                                project_id=new_project_id,
                                shot_id=shot_map.get(str(item.get("shot_id"))),
                                storage_uri=self.storage.to_uri(target),
                                metadata={**dict(item.get("metadata") or {}), "imported_from_package": True},
                            )
                return {
                    "project": project,
                    "shots": self.database.list_shots(new_project_id),
                    "assets": self.database.list_assets(new_project_id),
                    "outputs": self.database.list_outputs(project_id=new_project_id, limit=10000)[0],
                }
        except zipfile.BadZipFile as exc:
            raise LibraryError("project package is not a valid ZIP archive") from exc
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _validate_archive(archive: zipfile.ZipFile) -> None:
        total = 0
        for member in archive.infolist():
            path = Path(member.filename)
            if path.is_absolute() or ".." in path.parts:
                raise LibraryError("project package contains an unsafe path")
            total += member.file_size
            if total > 20 * 1024 * 1024 * 1024:
                raise LibraryError("project package expands beyond the 20 GiB safety limit")
