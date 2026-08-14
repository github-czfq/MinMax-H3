from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from .schemas import GenerationRequest, JobStatus
from .storage import StorageLayout


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, default=str)


class Database:
    def __init__(self, path: Path, storage: StorageLayout | None = None):
        self.path = Path(path)
        self.storage = storage
        self._write_lock = threading.RLock()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    def initialize(self) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._write_lock, self.connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS models (
                    path TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    family TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    modified_ns INTEGER NOT NULL,
                    fingerprint TEXT,
                    hash_mode TEXT NOT NULL,
                    tensor_count INTEGER,
                    metadata_json TEXT NOT NULL,
                    compatibility TEXT NOT NULL,
                    error TEXT,
                    scanned_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_downloads (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    selected_json TEXT NOT NULL,
                    progress REAL NOT NULL DEFAULT 0,
                    downloaded_bytes INTEGER NOT NULL DEFAULT 0,
                    total_bytes INTEGER NOT NULL DEFAULT 0,
                    current_artifact TEXT,
                    artifact_states_json TEXT NOT NULL DEFAULT '[]',
                    validation_json TEXT,
                    error_json TEXT,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_model_downloads_queue
                    ON model_downloads(status, created_at);

                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    priority INTEGER NOT NULL DEFAULT 0,
                    progress REAL NOT NULL DEFAULT 0,
                    stage TEXT,
                    output_json TEXT,
                    error_json TEXT,
                    retry_of TEXT REFERENCES jobs(id) ON DELETE SET NULL,
                    attempt INTEGER NOT NULL DEFAULT 1,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_jobs_queue
                    ON jobs(status, priority DESC, created_at ASC);

                CREATE TABLE IF NOT EXISTS job_events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT REFERENCES jobs(id) ON DELETE CASCADE,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_job_events_job
                    ON job_events(job_id, sequence);

                CREATE TABLE IF NOT EXISTS benchmark_records (
                    id TEXT PRIMARY KEY,
                    job_id TEXT REFERENCES jobs(id) ON DELETE SET NULL,
                    profile TEXT NOT NULL,
                    model_fingerprints_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    settings_json TEXT NOT NULL DEFAULT '{}',
                    archived INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_projects_updated
                    ON projects(archived, updated_at DESC);

                CREATE TABLE IF NOT EXISTS shots (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    position INTEGER NOT NULL DEFAULT 0,
                    title TEXT NOT NULL,
                    prompt TEXT NOT NULL DEFAULT '',
                    mode TEXT NOT NULL DEFAULT 't2v',
                    duration REAL NOT NULL DEFAULT 5,
                    status TEXT NOT NULL DEFAULT 'draft',
                    seed INTEGER NOT NULL DEFAULT -1,
                    settings_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(project_id, position)
                );
                CREATE INDEX IF NOT EXISTS idx_shots_project
                    ON shots(project_id, position);

                CREATE TABLE IF NOT EXISTS assets (
                    id TEXT PRIMARY KEY,
                    project_id TEXT REFERENCES projects(id) ON DELETE CASCADE,
                    shot_id TEXT REFERENCES shots(id) ON DELETE SET NULL,
                    position INTEGER NOT NULL DEFAULT 0,
                    kind TEXT NOT NULL,
                    label TEXT,
                    role TEXT,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    use_embedded_audio INTEGER NOT NULL DEFAULT 0,
                    storage_uri TEXT NOT NULL,
                    mime_type TEXT,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    sha256 TEXT,
                    duration_seconds REAL,
                    width INTEGER,
                    height INTEGER,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_assets_project
                    ON assets(project_id, position, created_at);

                CREATE TABLE IF NOT EXISTS outputs (
                    id TEXT PRIMARY KEY,
                    job_id TEXT REFERENCES jobs(id) ON DELETE SET NULL,
                    media_index INTEGER NOT NULL DEFAULT 0,
                    project_id TEXT REFERENCES projects(id) ON DELETE SET NULL,
                    shot_id TEXT REFERENCES shots(id) ON DELETE SET NULL,
                    storage_uri TEXT NOT NULL,
                    audio_uri TEXT,
                    thumbnail_uri TEXT,
                    qa_uri TEXT,
                    prompt_uri TEXT,
                    manifest_uri TEXT,
                    qa_status TEXT NOT NULL DEFAULT 'unknown',
                    favorite INTEGER NOT NULL DEFAULT 0,
                    rating INTEGER,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    deleted_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(job_id, media_index)
                );
                CREATE INDEX IF NOT EXISTS idx_outputs_library
                    ON outputs(deleted_at, favorite DESC, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_outputs_created
                    ON outputs(deleted_at, project_id, created_at DESC, id DESC);

                CREATE TABLE IF NOT EXISTS tags (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    normalized_name TEXT NOT NULL UNIQUE,
                    color TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS output_tags (
                    output_id TEXT NOT NULL REFERENCES outputs(id) ON DELETE CASCADE,
                    tag_id TEXT NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
                    PRIMARY KEY(output_id, tag_id)
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            asset_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(assets)").fetchall()
            }
            for column, definition in (
                ("position", "INTEGER NOT NULL DEFAULT 0"),
                ("role", "TEXT"),
                ("description", "TEXT NOT NULL DEFAULT ''"),
                ("use_embedded_audio", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if column not in asset_columns:
                    connection.execute(f"ALTER TABLE assets ADD COLUMN {column} {definition}")
            connection.execute(
                "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
                (1, "product_library", utc_now()),
            )
            connection.execute(
                """
                UPDATE model_downloads
                SET status='queued',progress=CASE WHEN progress >= 1 THEN 0 ELSE progress END,
                    current_artifact=NULL,cancel_requested=0,updated_at=?,started_at=NULL,
                    finished_at=NULL,error_json=NULL
                WHERE status='running'
                """,
                (utc_now(),),
            )
            now = utc_now()
            cursor = connection.execute(
                """
                UPDATE jobs
                SET status=?, stage='interrupted', updated_at=?, finished_at=?,
                    error_json=?
                WHERE status=?
                """,
                (
                    JobStatus.INTERRUPTED.value,
                    now,
                    now,
                    _json({"code": "process_interrupted", "message": "Backend stopped while the job was running"}),
                    JobStatus.RUNNING.value,
                ),
            )
            return cursor.rowcount

    def needs_product_migration(self) -> bool:
        if not self.path.is_file():
            return False
        with self.connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
            ).fetchone()
            if not row:
                return True
            version = connection.execute(
                "SELECT COALESCE(MAX(version),0) FROM schema_migrations"
            ).fetchone()[0]
        return int(version) < 1

    def backup_to(self, destination: Path) -> Path:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as source, sqlite3.connect(destination) as target:
            source.backup(target)
        return destination

    def restore_from(self, source_path: Path) -> None:
        source_path = Path(source_path)
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        with sqlite3.connect(source_path) as source:
            integrity = source.execute("PRAGMA quick_check").fetchone()[0]
            if integrity != "ok":
                raise ValueError(f"backup integrity check failed: {integrity}")
            with self._write_lock, self.connect() as target:
                source.backup(target)

    def migrate_legacy_history(self) -> int:
        if self.get_setting("migration.legacy_history_indexed", False):
            return 0
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT id,output_json,created_at FROM jobs WHERE output_json IS NOT NULL ORDER BY created_at"
            ).fetchall()
        candidates: list[tuple[str, int, Path, str]] = []
        for row in rows:
            try:
                output = json.loads(row["output_json"])
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            generated = output.get("generated_files") or []
            if not generated and output.get("output_path"):
                generated = [output["output_path"]]
            for media_index, raw in enumerate(generated if isinstance(generated, list) else []):
                path = Path(str(raw)).expanduser().resolve()
                if path.suffix.casefold() in {".mp4", ".webm", ".mov", ".mkv"}:
                    candidates.append((row["id"], media_index, path, row["created_at"]))
        if not candidates:
            self.set_setting("migration.legacy_history_indexed", True)
            return 0
        if not self.get_project("legacy-import"):
            self.create_project(
                project_id="legacy-import",
                name="Legacy import",
                description="Existing H3 Studio history indexed during the product library migration.",
            )
        imported = 0
        with self._write_lock, self.connect() as connection:
            for job_id, media_index, path, created_at in candidates:
                output_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"h3-output:{job_id}:{media_index}"))
                storage_uri = self.storage.to_uri(path) if self.storage else str(path)
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO outputs(
                        id,job_id,media_index,project_id,storage_uri,metadata_json,created_at,updated_at
                    ) VALUES(?,?,?,?,?,?,?,?)
                    """,
                    (
                        output_id, job_id, media_index, "legacy-import", storage_uri,
                        _json({"legacy_indexed": True, "missing": not path.is_file()}),
                        created_at, utc_now(),
                    ),
                )
                imported += cursor.rowcount
        self.set_setting("migration.legacy_history_indexed", True)
        return imported

    def close(self) -> None:
        # Connections are intentionally short-lived and closed by context managers.
        return None

    def upsert_models(self, records: Iterable[dict[str, Any]]) -> int:
        rows = list(records)
        if not rows:
            return 0
        with self._write_lock, self.connect() as connection:
            connection.executemany(
                """
                INSERT INTO models (
                    path, name, role, family, size_bytes, modified_ns,
                    fingerprint, hash_mode, tensor_count, metadata_json,
                    compatibility, error, scanned_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    name=excluded.name,
                    role=excluded.role,
                    family=excluded.family,
                    size_bytes=excluded.size_bytes,
                    modified_ns=excluded.modified_ns,
                    fingerprint=excluded.fingerprint,
                    hash_mode=excluded.hash_mode,
                    tensor_count=excluded.tensor_count,
                    metadata_json=excluded.metadata_json,
                    compatibility=excluded.compatibility,
                    error=excluded.error,
                    scanned_at=excluded.scanned_at
                """,
                [
                    (
                        row["path"], row["name"], row["role"], row["family"],
                        row["size_bytes"], row["modified_ns"], row.get("fingerprint"),
                        row["hash_mode"], row.get("tensor_count"), _json(row.get("metadata", {})),
                        row["compatibility"], row.get("error"), row["scanned_at"],
                    )
                    for row in rows
                ],
            )
        return len(rows)

    def list_models(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM models ORDER BY role, family, name"
            ).fetchall()
        return [self._model_dict(row) for row in rows]

    def delete_models(self, paths: Iterable[str]) -> int:
        selected = list(dict.fromkeys(str(path) for path in paths))
        if not selected:
            return 0
        with self._write_lock, self.connect() as connection:
            before = connection.total_changes
            connection.executemany("DELETE FROM models WHERE path=?", ((path,) for path in selected))
            return connection.total_changes - before

    def create_model_download(
        self,
        request: dict[str, Any],
        selected: list[dict[str, Any]],
        total_bytes: int,
    ) -> dict[str, Any]:
        download_id = str(uuid.uuid4())
        now = utc_now()
        with self._write_lock, self.connect() as connection:
            connection.execute(
                """
                INSERT INTO model_downloads(
                    id,status,request_json,selected_json,total_bytes,created_at,updated_at
                ) VALUES(?,?,?,?,?,?,?)
                """,
                (
                    download_id, "queued", _json(request), _json(selected),
                    int(total_bytes), now, now,
                ),
            )
        result = self.get_model_download(download_id)
        assert result is not None
        return result

    def get_model_download(self, download_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM model_downloads WHERE id=?", (download_id,)
            ).fetchone()
        return self._model_download_dict(row) if row else None

    def list_model_downloads(
        self,
        *,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        where = " WHERE status=?" if status else ""
        params: list[object] = [status] if status else []
        with self.connect() as connection:
            total = int(
                connection.execute(
                    f"SELECT COUNT(*) FROM model_downloads{where}", params
                ).fetchone()[0]
            )
            rows = connection.execute(
                f"SELECT * FROM model_downloads{where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
        return [self._model_download_dict(row) for row in rows], total

    def claim_next_model_download(self) -> dict[str, Any] | None:
        now = utc_now()
        with self._write_lock, self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM model_downloads WHERE status='queued' ORDER BY created_at LIMIT 1"
            ).fetchone()
            if not row:
                return None
            cursor = connection.execute(
                """
                UPDATE model_downloads
                SET status='running',started_at=?,updated_at=?,finished_at=NULL,error_json=NULL
                WHERE id=? AND status='queued'
                """,
                (now, now, row["id"]),
            )
            if cursor.rowcount != 1:
                return None
            claimed = connection.execute(
                "SELECT * FROM model_downloads WHERE id=?", (row["id"],)
            ).fetchone()
        return self._model_download_dict(claimed) if claimed else None

    def update_model_download(self, download_id: str, **fields: Any) -> dict[str, Any] | None:
        json_fields = {"artifact_states", "validation", "error"}
        allowed = {
            "status", "progress", "downloaded_bytes", "total_bytes", "current_artifact",
            "artifact_states", "validation", "error", "cancel_requested", "started_at", "finished_at",
        }
        invalid = set(fields) - allowed
        if invalid:
            raise ValueError(f"unsupported model download fields: {sorted(invalid)}")
        for field in tuple(json_fields & fields.keys()):
            value = fields.pop(field)
            fields[f"{field}_json"] = _json(value) if value is not None else None
        if "cancel_requested" in fields:
            fields["cancel_requested"] = int(bool(fields["cancel_requested"]))
        fields["updated_at"] = utc_now()
        assignments = ",".join(f"{key}=?" for key in fields)
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute(
                f"UPDATE model_downloads SET {assignments} WHERE id=?",
                (*fields.values(), download_id),
            )
            if cursor.rowcount == 0:
                return None
        return self.get_model_download(download_id)

    def request_model_download_cancel(self, download_id: str) -> dict[str, Any] | None:
        record = self.get_model_download(download_id)
        if not record:
            return None
        if record["status"] == "queued":
            return self.update_model_download(
                download_id,
                status="canceled",
                cancel_requested=True,
                finished_at=utc_now(),
            )
        if record["status"] == "running":
            return self.update_model_download(download_id, cancel_requested=True)
        return record

    @staticmethod
    def _model_dict(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["metadata"] = json.loads(result.pop("metadata_json"))
        return result

    @staticmethod
    def _model_download_dict(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        for field in ("request", "selected", "artifact_states", "validation", "error"):
            raw = result.pop(f"{field}_json")
            result[field] = json.loads(raw) if raw else None
        result["cancel_requested"] = bool(result["cancel_requested"])
        return result

    def create_job(
        self,
        request: GenerationRequest,
        *,
        priority: int = 0,
        retry_of: str | None = None,
        attempt: int = 1,
    ) -> dict[str, Any]:
        job_id = str(uuid.uuid4())
        now = utc_now()
        with self._write_lock, self.connect() as connection:
            connection.execute(
                """
                INSERT INTO jobs (
                    id, status, request_json, priority, retry_of, attempt,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    JobStatus.QUEUED.value,
                    _json(request.model_dump(mode="json")),
                    priority,
                    retry_of,
                    attempt,
                    now,
                    now,
                ),
            )
        self.add_event(job_id, "job.created", {"status": JobStatus.QUEUED.value})
        job = self.get_job(job_id)
        assert job is not None
        return job

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._job_dict(row) if row else None

    def list_jobs(
        self,
        *,
        status: JobStatus | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM jobs"
        params: list[object] = []
        if status:
            sql += " WHERE status=?"
            params.append(status.value)
        sql += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend((limit, offset))
        with self.connect() as connection:
            rows = connection.execute(sql, params).fetchall()
        return [self._job_dict(row) for row in rows]

    def claim_next_job(self) -> dict[str, Any] | None:
        now = utc_now()
        with self._write_lock, self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT * FROM jobs WHERE status=?
                ORDER BY priority DESC, created_at ASC LIMIT 1
                """,
                (JobStatus.QUEUED.value,),
            ).fetchone()
            if not row:
                return None
            cursor = connection.execute(
                """
                UPDATE jobs
                SET status=?, stage='starting', progress=0, started_at=?,
                    updated_at=?, finished_at=NULL, output_json=NULL,
                    error_json=NULL, cancel_requested=0
                WHERE id=? AND status=?
                """,
                (
                    JobStatus.RUNNING.value,
                    now,
                    now,
                    row["id"],
                    JobStatus.QUEUED.value,
                ),
            )
            if cursor.rowcount != 1:
                return None
            claimed = connection.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone()
        return self._job_dict(claimed) if claimed else None

    def update_job_fields(self, job_id: str, **fields: object) -> dict[str, Any] | None:
        allowed = {
            "status", "request_json", "priority", "progress", "stage", "output_json",
            "error_json", "cancel_requested", "updated_at", "started_at", "finished_at",
        }
        invalid = set(fields) - allowed
        if invalid:
            raise ValueError(f"unsupported job fields: {sorted(invalid)}")
        if not fields:
            return self.get_job(job_id)
        fields.setdefault("updated_at", utc_now())
        assignments = ", ".join(f"{key}=?" for key in fields)
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute(
                f"UPDATE jobs SET {assignments} WHERE id=?",
                (*fields.values(), job_id),
            )
            if cursor.rowcount == 0:
                return None
        return self.get_job(job_id)

    def delete_job(self, job_id: str) -> bool:
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute("DELETE FROM jobs WHERE id=?", (job_id,))
            return cursor.rowcount > 0

    def add_event(self, job_id: str | None, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO job_events(job_id,event_type,payload_json,created_at) VALUES(?,?,?,?)",
                (job_id, event_type, _json(payload), now),
            )
            sequence = cursor.lastrowid
        return {
            "sequence": sequence,
            "job_id": job_id,
            "type": event_type,
            "payload": payload,
            "created_at": now,
        }

    def list_events(
        self,
        *,
        after_sequence: int = 0,
        limit: int = 300,
        job_id: str | None = None,
    ) -> list[dict[str, Any]]:
        where: list[str] = []
        params: list[object] = []
        if after_sequence > 0:
            where.append("sequence > ?")
            params.append(after_sequence)
        if job_id:
            where.append("job_id = ?")
            params.append(job_id)
        clause = f" WHERE {' AND '.join(where)}" if where else ""
        direction = "ASC" if after_sequence > 0 else "DESC"
        with self.connect() as connection:
            rows = connection.execute(
                f"SELECT sequence,job_id,event_type,payload_json,created_at "
                f"FROM job_events{clause} ORDER BY sequence {direction} LIMIT ?",
                (*params, limit),
            ).fetchall()
        if after_sequence <= 0:
            rows = list(reversed(rows))
        return [
            {
                "sequence": row["sequence"],
                "job_id": row["job_id"],
                "type": row["event_type"],
                "payload": json.loads(row["payload_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def create_project(
        self,
        *,
        name: str,
        description: str = "",
        settings: dict[str, Any] | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        project_id = project_id or str(uuid.uuid4())
        now = utc_now()
        with self._write_lock, self.connect() as connection:
            connection.execute(
                """
                INSERT INTO projects(id,name,description,settings_json,created_at,updated_at)
                VALUES(?,?,?,?,?,?)
                """,
                (project_id, name, description, _json(settings or {}), now, now),
            )
        project = self.get_project(project_id)
        assert project is not None
        return project

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
        return self._project_dict(row) if row else None

    def list_projects(
        self,
        *,
        include_archived: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        where = "" if include_archived else "WHERE archived=0"
        with self.connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM projects {where} ORDER BY updated_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [self._project_dict(row) for row in rows]

    def update_project(self, project_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {"name", "description", "settings", "archived"}
        invalid = set(fields) - allowed
        if invalid:
            raise ValueError(f"unsupported project fields: {sorted(invalid)}")
        if "settings" in fields:
            fields["settings_json"] = _json(fields.pop("settings"))
        if "archived" in fields:
            fields["archived"] = int(bool(fields["archived"]))
        fields["updated_at"] = utc_now()
        assignments = ", ".join(f"{key}=?" for key in fields)
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute(
                f"UPDATE projects SET {assignments} WHERE id=?",
                (*fields.values(), project_id),
            )
            if cursor.rowcount == 0:
                return None
        return self.get_project(project_id)

    def delete_project(self, project_id: str) -> bool:
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute("DELETE FROM projects WHERE id=?", (project_id,))
            return cursor.rowcount > 0

    def create_shot(
        self,
        project_id: str,
        *,
        title: str,
        prompt: str = "",
        mode: str = "t2v",
        duration: float = 5.0,
        status: str = "draft",
        seed: int = -1,
        settings: dict[str, Any] | None = None,
        position: int | None = None,
        shot_id: str | None = None,
    ) -> dict[str, Any]:
        shot_id = shot_id or str(uuid.uuid4())
        now = utc_now()
        with self._write_lock, self.connect() as connection:
            if position is None:
                position = int(
                    connection.execute(
                        "SELECT COALESCE(MAX(position), -1) + 1 FROM shots WHERE project_id=?",
                        (project_id,),
                    ).fetchone()[0]
                )
            connection.execute(
                """
                INSERT INTO shots(
                    id,project_id,position,title,prompt,mode,duration,status,seed,
                    settings_json,created_at,updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    shot_id, project_id, position, title, prompt, mode, duration,
                    status, seed, _json(settings or {}), now, now,
                ),
            )
        shot = self.get_shot(project_id, shot_id)
        assert shot is not None
        return shot

    def get_shot(self, project_id: str, shot_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM shots WHERE id=? AND project_id=?", (shot_id, project_id)
            ).fetchone()
        return self._shot_dict(row) if row else None

    def list_shots(self, project_id: str) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM shots WHERE project_id=? ORDER BY position,created_at", (project_id,)
            ).fetchall()
        return [self._shot_dict(row) for row in rows]

    def update_shot(self, project_id: str, shot_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {"position", "title", "prompt", "mode", "duration", "status", "seed", "settings"}
        invalid = set(fields) - allowed
        if invalid:
            raise ValueError(f"unsupported shot fields: {sorted(invalid)}")
        if "settings" in fields:
            fields["settings_json"] = _json(fields.pop("settings"))
        fields["updated_at"] = utc_now()
        assignments = ", ".join(f"{key}=?" for key in fields)
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute(
                f"UPDATE shots SET {assignments} WHERE id=? AND project_id=?",
                (*fields.values(), shot_id, project_id),
            )
            if cursor.rowcount == 0:
                return None
            connection.execute("UPDATE projects SET updated_at=? WHERE id=?", (utc_now(), project_id))
        return self.get_shot(project_id, shot_id)

    def delete_shot(self, project_id: str, shot_id: str) -> bool:
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute(
                "DELETE FROM shots WHERE id=? AND project_id=?", (shot_id, project_id)
            )
            if cursor.rowcount:
                connection.execute("UPDATE projects SET updated_at=? WHERE id=?", (utc_now(), project_id))
            return cursor.rowcount > 0

    def create_asset(self, record: dict[str, Any]) -> dict[str, Any]:
        asset_id = str(record.get("id") or uuid.uuid4())
        now = utc_now()
        with self._write_lock, self.connect() as connection:
            position = record.get("position")
            if position is None:
                position = int(
                    connection.execute(
                        "SELECT COALESCE(MAX(position), -1) + 1 FROM assets WHERE project_id IS ?",
                        (record.get("project_id"),),
                    ).fetchone()[0]
                )
            connection.execute(
                """
                INSERT INTO assets(
                    id,project_id,shot_id,position,kind,label,role,name,description,
                    use_embedded_audio,storage_uri,mime_type,
                    size_bytes,sha256,duration_seconds,width,height,metadata_json,
                    created_at,updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    asset_id, record.get("project_id"), record.get("shot_id"), position,
                    record["kind"], record.get("label"), record.get("role"), record["name"],
                    record.get("description", ""), int(bool(record.get("use_embedded_audio", False))),
                    record["storage_uri"],
                    record.get("mime_type"), int(record.get("size_bytes", 0)), record.get("sha256"),
                    record.get("duration_seconds"), record.get("width"), record.get("height"),
                    _json(record.get("metadata", {})), now, now,
                ),
            )
        asset = self.get_asset(asset_id)
        assert asset is not None
        return asset

    def get_asset(self, asset_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM assets WHERE id=?", (asset_id,)).fetchone()
        return self._asset_dict(row) if row else None

    def list_assets(self, project_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM assets"
        params: tuple[object, ...] = ()
        if project_id:
            sql += " WHERE project_id=?"
            params = (project_id,)
        sql += " ORDER BY position,created_at"
        with self.connect() as connection:
            rows = connection.execute(sql, params).fetchall()
        return [self._asset_dict(row) for row in rows]

    def update_asset(self, asset_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {"position", "role", "label", "description", "use_embedded_audio", "shot_id", "metadata"}
        invalid = set(fields) - allowed
        if invalid:
            raise ValueError(f"unsupported asset fields: {sorted(invalid)}")
        if "metadata" in fields:
            fields["metadata_json"] = _json(fields.pop("metadata"))
        if "use_embedded_audio" in fields:
            fields["use_embedded_audio"] = int(bool(fields["use_embedded_audio"]))
        fields["updated_at"] = utc_now()
        assignments = ",".join(f"{key}=?" for key in fields)
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute(
                f"UPDATE assets SET {assignments} WHERE id=?", (*fields.values(), asset_id)
            )
            if cursor.rowcount == 0:
                return None
        return self.get_asset(asset_id)

    def delete_asset(self, asset_id: str) -> bool:
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute("DELETE FROM assets WHERE id=?", (asset_id,))
            return cursor.rowcount > 0

    def register_job_outputs(self, job_id: str, result: dict[str, Any]) -> list[dict[str, Any]]:
        job = self.get_job(job_id)
        if not job:
            return []
        generated = result.get("generated_files") or []
        if not isinstance(generated, list):
            return []
        videos = [Path(str(item)).resolve() for item in generated if Path(str(item)).suffix.casefold() in {".mp4", ".webm", ".mov", ".mkv"}]
        audios = [Path(str(item)).resolve() for item in generated if Path(str(item)).suffix.casefold() in {".wav", ".mp3", ".m4a", ".flac"}]
        request = job["request"]
        project_id = request.get("project_id")
        shot_id = request.get("shot_id")
        if project_id and not self.get_project(str(project_id)):
            project_id = None
            shot_id = None
        elif shot_id and not self.get_shot(str(project_id), str(shot_id)):
            shot_id = None
        records: list[dict[str, Any]] = []
        now = utc_now()
        with self._write_lock, self.connect() as connection:
            for media_index, video in enumerate(videos):
                output_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"h3-output:{job_id}:{media_index}"))
                uri = self.storage.to_uri(video) if self.storage else str(video)
                audio_uri = self.storage.to_uri(audios[0]) if self.storage and audios else (str(audios[0]) if audios else None)
                sidecars = {
                    "thumbnail_uri": video.with_name(f"{video.stem}-thumbnail.webp"),
                    "qa_uri": video.with_name(f"{video.stem}-qa.json"),
                    "prompt_uri": video.with_name(f"{video.stem}-prompt.txt"),
                    "manifest_uri": video.with_name(f"{video.stem}-manifest.json"),
                }
                sidecar_uris = {
                    key: (self.storage.to_uri(path) if self.storage else str(path)) if path.exists() else None
                    for key, path in sidecars.items()
                }
                connection.execute(
                    """
                    INSERT INTO outputs(
                        id,job_id,media_index,project_id,shot_id,storage_uri,audio_uri,
                        thumbnail_uri,qa_uri,prompt_uri,manifest_uri,qa_status,metadata_json,
                        created_at,updated_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(job_id,media_index) DO UPDATE SET
                        storage_uri=excluded.storage_uri,audio_uri=excluded.audio_uri,
                        metadata_json=excluded.metadata_json,updated_at=excluded.updated_at
                    """,
                    (
                        output_id, job_id, media_index, project_id, shot_id, uri, audio_uri,
                        sidecar_uris["thumbnail_uri"], sidecar_uris["qa_uri"],
                        sidecar_uris["prompt_uri"], sidecar_uris["manifest_uri"],
                        str(result.get("qa_status") or "unknown"),
                        _json(
                            {
                                "metrics": result.get("metrics", {}),
                                "model_fingerprints": result.get("model_fingerprints", {}),
                                "request": request,
                            }
                        ),
                        now, now,
                    ),
                )
                row = connection.execute("SELECT * FROM outputs WHERE id=?", (output_id,)).fetchone()
                records.append(self._output_dict(row, connection=connection))
        return records

    def import_output(
        self,
        *,
        storage_uri: str,
        project_id: str | None = None,
        shot_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        output_id: str | None = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        output_id = output_id or str(uuid.uuid4())
        now = created_at or utc_now()
        with self._write_lock, self.connect() as connection:
            connection.execute(
                """
                INSERT INTO outputs(
                    id,project_id,shot_id,storage_uri,metadata_json,created_at,updated_at
                ) VALUES(?,?,?,?,?,?,?)
                """,
                (output_id, project_id, shot_id, storage_uri, _json(metadata or {}), now, now),
            )
            row = connection.execute("SELECT * FROM outputs WHERE id=?", (output_id,)).fetchone()
            return self._output_dict(row, connection=connection)

    def list_outputs(
        self,
        *,
        query: str | None = None,
        favorite: bool | None = None,
        rating_min: int | None = None,
        tag: str | None = None,
        qa_status: str | None = None,
        project_id: str | None = None,
        include_deleted: bool = False,
        sort: str = "favorite_created_desc",
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        order_by = {
            "favorite_created_desc": "o.favorite DESC,o.created_at DESC,o.id DESC",
            "created_desc": "o.created_at DESC,o.id DESC",
        }.get(sort)
        if order_by is None:
            raise ValueError(f"unsupported output sort: {sort}")
        where = [] if include_deleted else ["o.deleted_at IS NULL"]
        params: list[object] = []
        joins = ""
        if favorite is not None:
            where.append("o.favorite=?")
            params.append(int(favorite))
        if rating_min is not None:
            where.append("COALESCE(o.rating,0)>=?")
            params.append(rating_min)
        if qa_status:
            where.append("o.qa_status=?")
            params.append(qa_status)
        if project_id:
            where.append("o.project_id=?")
            params.append(project_id)
        if query:
            where.append("(o.storage_uri LIKE ? OR j.request_json LIKE ?)")
            params.extend((f"%{query}%", f"%{query}%"))
        if tag:
            joins += " JOIN output_tags otf ON otf.output_id=o.id JOIN tags tf ON tf.id=otf.tag_id"
            where.append("tf.normalized_name=?")
            params.append(tag.strip().casefold())
        clause = f" WHERE {' AND '.join(where)}" if where else ""
        base = f"FROM outputs o LEFT JOIN jobs j ON j.id=o.job_id{joins}{clause}"
        with self.connect() as connection:
            total = int(connection.execute(f"SELECT COUNT(DISTINCT o.id) {base}", params).fetchone()[0])
            rows = connection.execute(
                f"SELECT DISTINCT o.* {base} ORDER BY {order_by} LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
            items = [self._output_dict(row, connection=connection) for row in rows]
        return items, total

    def get_output(self, output_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM outputs WHERE id=?", (output_id,)).fetchone()
            return self._output_dict(row, connection=connection) if row else None

    def update_output(
        self,
        output_id: str,
        *,
        favorite: bool | None = None,
        rating: int | None | object = ...,
        tags: list[str] | None = None,
    ) -> dict[str, Any] | None:
        with self._write_lock, self.connect() as connection:
            if not connection.execute("SELECT 1 FROM outputs WHERE id=?", (output_id,)).fetchone():
                return None
            fields: dict[str, object] = {"updated_at": utc_now()}
            if favorite is not None:
                fields["favorite"] = int(favorite)
            if rating is not ...:
                fields["rating"] = rating
            assignments = ",".join(f"{key}=?" for key in fields)
            connection.execute(f"UPDATE outputs SET {assignments} WHERE id=?", (*fields.values(), output_id))
            if tags is not None:
                connection.execute("DELETE FROM output_tags WHERE output_id=?", (output_id,))
                for name in dict.fromkeys(tag.strip() for tag in tags if tag.strip()):
                    normalized = name.casefold()
                    tag_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"h3-tag:{normalized}"))
                    connection.execute(
                        "INSERT OR IGNORE INTO tags(id,name,normalized_name,created_at) VALUES(?,?,?,?)",
                        (tag_id, name, normalized, utc_now()),
                    )
                    connection.execute(
                        "INSERT OR IGNORE INTO output_tags(output_id,tag_id) VALUES(?,?)",
                        (output_id, tag_id),
                    )
            row = connection.execute("SELECT * FROM outputs WHERE id=?", (output_id,)).fetchone()
            return self._output_dict(row, connection=connection)

    def remove_output_record(self, output_id: str, *, soft: bool = False) -> bool:
        with self._write_lock, self.connect() as connection:
            if soft:
                cursor = connection.execute(
                    "UPDATE outputs SET deleted_at=?,updated_at=? WHERE id=?",
                    (utc_now(), utc_now(), output_id),
                )
            else:
                cursor = connection.execute("DELETE FROM outputs WHERE id=?", (output_id,))
            return cursor.rowcount > 0

    def known_storage_paths(self) -> set[Path]:
        values: list[str] = []
        with self.connect() as connection:
            for table, columns in (
                ("assets", ("storage_uri",)),
                ("outputs", ("storage_uri", "audio_uri", "thumbnail_uri", "qa_uri", "prompt_uri", "manifest_uri")),
            ):
                rows = connection.execute(f"SELECT {','.join(columns)} FROM {table}").fetchall()
                for row in rows:
                    values.extend(str(row[column]) for column in columns if row[column])
        paths: set[Path] = set()
        for value in values:
            try:
                path = self.storage.resolve(value) if self.storage else Path(value).resolve()
            except (OSError, ValueError):
                continue
            if path:
                paths.add(path)
        return paths

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.connect() as connection:
            row = connection.execute("SELECT value_json FROM settings WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_setting(self, key: str, value: Any) -> Any:
        with self._write_lock, self.connect() as connection:
            connection.execute(
                """
                INSERT INTO settings(key,value_json,updated_at) VALUES(?,?,?)
                ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json,updated_at=excluded.updated_at
                """,
                (key, _json(value), utc_now()),
            )
        return value

    def record_benchmark(
        self,
        job_id: str,
        profile: str,
        model_fingerprints: dict[str, str],
        metrics: dict[str, Any],
    ) -> None:
        with self._write_lock, self.connect() as connection:
            connection.execute(
                """
                INSERT INTO benchmark_records(
                    id,job_id,profile,model_fingerprints_json,metrics_json,created_at
                ) VALUES(?,?,?,?,?,?)
                """,
                (str(uuid.uuid4()), job_id, profile, _json(model_fingerprints), _json(metrics), utc_now()),
            )

    def state_counts(self) -> dict[str, int]:
        with self.connect() as connection:
            rows = connection.execute("SELECT status, COUNT(*) count FROM jobs GROUP BY status").fetchall()
        result = {status.value: 0 for status in JobStatus}
        result.update({row["status"]: row["count"] for row in rows})
        return result

    def diagnostics(self) -> dict[str, Any]:
        with self.connect() as connection:
            journal = connection.execute("PRAGMA journal_mode").fetchone()[0]
            integrity = connection.execute("PRAGMA quick_check").fetchone()[0]
        return {
            "path": str(self.path),
            "journal_mode": journal,
            "integrity": integrity,
            "size_bytes": self.path.stat().st_size if self.path.exists() else 0,
            "schema_version": self.schema_version(),
        }

    def schema_version(self) -> int:
        with self.connect() as connection:
            row = connection.execute("SELECT COALESCE(MAX(version),0) FROM schema_migrations").fetchone()
        return int(row[0])

    def _resolve_uri(self, value: str | None) -> str | None:
        if not value:
            return None
        try:
            path = self.storage.resolve(value) if self.storage else Path(value).expanduser().resolve()
        except (OSError, ValueError):
            return None
        return str(path) if path else None

    @staticmethod
    def _project_dict(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["settings"] = json.loads(result.pop("settings_json"))
        result["archived"] = bool(result["archived"])
        return result

    @staticmethod
    def _shot_dict(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["settings"] = json.loads(result.pop("settings_json"))
        return result

    def _asset_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["metadata"] = json.loads(result.pop("metadata_json"))
        result["path"] = self._resolve_uri(result["storage_uri"])
        result["use_embedded_audio"] = bool(result["use_embedded_audio"])
        return result

    def _output_dict(
        self,
        row: sqlite3.Row,
        *,
        connection: sqlite3.Connection,
    ) -> dict[str, Any]:
        result = dict(row)
        result["metadata"] = json.loads(result.pop("metadata_json"))
        result["favorite"] = bool(result["favorite"])
        request = result["metadata"].get("request")
        if not isinstance(request, dict) and result.get("job_id"):
            job_row = connection.execute(
                "SELECT request_json FROM jobs WHERE id=?",
                (result["job_id"],),
            ).fetchone()
            if job_row and job_row["request_json"]:
                try:
                    request = json.loads(job_row["request_json"])
                except (TypeError, ValueError, json.JSONDecodeError):
                    pass
        result["request"] = request if isinstance(request, dict) else None
        result["tags"] = [
            item[0]
            for item in connection.execute(
                """
                SELECT t.name FROM tags t JOIN output_tags ot ON ot.tag_id=t.id
                WHERE ot.output_id=? ORDER BY t.normalized_name
                """,
                (result["id"],),
            ).fetchall()
        ]
        for uri_name, path_name in (
            ("storage_uri", "path"),
            ("audio_uri", "audio_path"),
            ("thumbnail_uri", "thumbnail_path"),
            ("qa_uri", "qa_path"),
            ("prompt_uri", "prompt_path"),
            ("manifest_uri", "manifest_path"),
        ):
            result[path_name] = self._resolve_uri(result.get(uri_name))
        return result

    @staticmethod
    def _job_dict(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["request"] = json.loads(result.pop("request_json"))
        output_json = result.pop("output_json")
        error_json = result.pop("error_json")
        result["output"] = json.loads(output_json) if output_json else None
        result["error"] = json.loads(error_json) if error_json else None
        result["cancel_requested"] = bool(result["cancel_requested"])
        return result
