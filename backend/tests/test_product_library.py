from __future__ import annotations

import io
import hashlib
import json
import sqlite3
import time
from pathlib import Path

from PIL import Image
from fastapi.testclient import TestClient

from h3studio_backend.app import create_app
from h3studio_backend.config import BackendSettings
from h3studio_backend.database import Database
from h3studio_backend.engine_adapter import TestEngine
from h3studio_backend.storage import StorageLayout


def test_config_modes_have_portable_roots_and_no_machine_specific_models(tmp_path, monkeypatch):
    monkeypatch.delenv("H3_MODEL_ROOTS", raising=False)
    portable = BackendSettings(
        workspace_root=tmp_path / "workspace",
        portable_root=tmp_path / "portable",
        storage_mode="portable",
    )
    assert portable.data_dir == (tmp_path / "portable" / "data").resolve()
    assert portable.library_dir == (tmp_path / "portable" / "data" / "library").resolve()
    assert portable.database_path == (portable.data_dir / "state" / "library.sqlite3")
    assert portable.model_roots == ()
    assert portable.prompt_template.name == "prompt-template.md"

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("H3_VIDEOS_DIR", str(tmp_path / "videos"))
    installed = BackendSettings(workspace_root=tmp_path, storage_mode="installed")
    assert installed.data_dir == (tmp_path / "local" / "MiniMax H3 Studio").resolve()
    assert installed.library_dir == (tmp_path / "videos" / "MiniMax H3 Studio" / "Library").resolve()

    desktop_library = tmp_path / "desktop-library"
    monkeypatch.setenv("H3_STUDIO_DISTRIBUTION", "installed")
    monkeypatch.setenv("H3_STUDIO_LIBRARY_DIR", str(desktop_library))
    desktop = BackendSettings(workspace_root=tmp_path)
    assert desktop.storage_mode == "installed"
    assert desktop.library_dir == desktop_library.resolve()


def test_engine_idle_release_defaults_follow_storage_mode_and_allow_env_override(tmp_path, monkeypatch):
    monkeypatch.delenv("H3_ENGINE_IDLE_RELEASE_SECONDS", raising=False)
    assert BackendSettings(workspace_root=tmp_path, storage_mode="development").engine_idle_release_seconds == 300.0
    assert BackendSettings(workspace_root=tmp_path, storage_mode="installed").engine_idle_release_seconds == 300.0
    assert BackendSettings(
        workspace_root=tmp_path,
        portable_root=tmp_path / "portable",
        storage_mode="portable",
    ).engine_idle_release_seconds == 15.0

    monkeypatch.setenv("H3_ENGINE_IDLE_RELEASE_SECONDS", "42.5")
    assert BackendSettings(
        workspace_root=tmp_path,
        portable_root=tmp_path / "portable",
        storage_mode="portable",
        engine_idle_release_seconds=99.0,
    ).engine_idle_release_seconds == 42.5

    monkeypatch.setenv("H3_ENGINE_IDLE_RELEASE_SECONDS", "0")
    assert BackendSettings(workspace_root=tmp_path).engine_idle_release_seconds == 0.0

    for invalid in ("invalid", "-1", "inf"):
        monkeypatch.setenv("H3_ENGINE_IDLE_RELEASE_SECONDS", invalid)
        assert BackendSettings(
            workspace_root=tmp_path,
            portable_root=tmp_path / "portable",
            storage_mode="portable",
        ).engine_idle_release_seconds == 15.0


def test_storage_uri_is_portable_and_legacy_absolute_paths_still_resolve(tmp_path):
    data = tmp_path / "portable" / "data"
    library = data / "library"
    storage = StorageLayout(data, library, library / ".trash", "portable")
    video = library / "projects" / "p1" / "video.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"video")

    uri = storage.to_uri(video)
    assert uri == "library://projects/p1/video.mp4"
    assert storage.resolve(uri) == video.resolve()
    external = tmp_path / "external.mp4"
    assert storage.resolve(str(external)) == external.resolve()


def test_database_migration_adds_product_tables_without_breaking_legacy_jobs(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY,status TEXT NOT NULL,request_json TEXT NOT NULL,
                priority INTEGER NOT NULL DEFAULT 0,progress REAL NOT NULL DEFAULT 0,
                stage TEXT,output_json TEXT,error_json TEXT,retry_of TEXT,attempt INTEGER NOT NULL DEFAULT 1,
                cancel_requested INTEGER NOT NULL DEFAULT 0,created_at TEXT NOT NULL,updated_at TEXT NOT NULL,
                started_at TEXT,finished_at TEXT
            )
            """
        )
    database = Database(path)
    database.initialize()
    with database.connect() as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {
        "schema_migrations", "projects", "shots", "assets", "outputs", "tags",
        "output_tags", "settings", "jobs",
    } <= tables
    assert database.schema_version() == 1


def test_app_startup_backs_up_and_indexes_legacy_job_history(settings, auth):
    settings.ensure_directories()
    legacy_video = settings.data_dir / "outputs" / "legacy.mp4"
    legacy_video.parent.mkdir(parents=True, exist_ok=True)
    legacy_video.write_bytes(b"legacy-video")
    with sqlite3.connect(settings.database_path) as connection:
        connection.execute(
            """
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY,status TEXT NOT NULL,request_json TEXT NOT NULL,
                priority INTEGER NOT NULL DEFAULT 0,progress REAL NOT NULL DEFAULT 0,
                stage TEXT,output_json TEXT,error_json TEXT,retry_of TEXT,attempt INTEGER NOT NULL DEFAULT 1,
                cancel_requested INTEGER NOT NULL DEFAULT 0,created_at TEXT NOT NULL,updated_at TEXT NOT NULL,
                started_at TEXT,finished_at TEXT
            )
            """
        )
        connection.execute(
            """
            INSERT INTO jobs(
                id,status,request_json,output_json,created_at,updated_at
            ) VALUES(?,?,?,?,?,?)
            """,
            (
                "legacy-job", "completed", json.dumps({"mode": "t2v", "prompt": "legacy"}),
                json.dumps({"generated_files": [str(legacy_video)]}),
                "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z",
            ),
        )
    with TestClient(create_app(settings)) as legacy_client:
        health = legacy_client.get("/v1/health", headers=auth).json()
        assert health["indexed_legacy_outputs"] == 1
        outputs = legacy_client.get("/v1/library/outputs?project_id=legacy-import", headers=auth).json()
        assert outputs["total"] == 1
        assert outputs["items"][0]["path"] == str(legacy_video.resolve())
    assert list(settings.backup_dir.glob("library-pre-product-*.sqlite3"))


def test_project_and_shot_crud_api(client, auth):
    created = client.post(
        "/v1/projects",
        headers=auth,
        json={"id": "project-one", "name": "Wuxia reel", "description": "Opening sequence"},
    )
    assert created.status_code == 201
    project = created.json()
    assert project["id"] == "project-one"

    shot = client.post(
        "/v1/projects/project-one/shots",
        headers=auth,
        json={"id": "shot-one", "title": "Courtyard", "mode": "first_last_frame", "duration": 10},
    )
    assert shot.status_code == 201
    assert shot.json()["position"] == 0
    assert shot.json()["mode"] == "first_last_frame"

    patched = client.patch(
        "/v1/projects/project-one/shots/shot-one",
        headers=auth,
        json={"prompt": "A clean crane move.", "status": "done", "seed": 42},
    )
    assert patched.status_code == 200
    assert patched.json()["seed"] == 42
    detail = client.get("/v1/projects/project-one", headers=auth).json()
    assert detail["shots"][0]["prompt"] == "A clean crane move."


def test_browser_import_accepts_video_and_audio_with_preflight(client, auth, monkeypatch):
    def fake_probe(path, ffprobe_path=None):
        is_audio = path.name.startswith("audio-")
        return {
            "duration_seconds": 10.0,
            "width": None if is_audio else 720,
            "height": None if is_audio else 1280,
            "has_video": not is_audio,
            "has_audio": True,
            "sample_rate": 32000,
            "channels": 2,
        }

    monkeypatch.setattr("h3studio_backend.asset_tools._probe_media", fake_probe)
    video = client.post(
        "/v1/assets/import",
        headers={**auth, "Content-Type": "video/mp4", "X-H3-Filename": "clip.mp4"},
        content=b"fake-video",
    )
    assert video.status_code == 200
    assert video.json()["kind"] == "video"
    assert video.json()["duration_seconds"] == 10.0
    assert video.json()["storage_uri"].startswith("data://")

    audio = client.post(
        "/v1/assets/import",
        headers={
            **auth,
            "Content-Type": "audio/wav",
            "X-H3-Filename": "audio-voice.wav",
            "X-H3-Asset-Kind": "audio",
        },
        content=b"fake-audio",
    )
    assert audio.status_code == 200
    assert audio.json()["kind"] == "audio"
    assert audio.json()["metadata"]["sample_rate"] == 32000


def test_video_library_metadata_filters_and_delete_policies(client, auth, settings):
    database = client.app.state.database
    storage = client.app.state.storage
    media_root = settings.library_dir / "projects" / "project-library"
    media_root.mkdir(parents=True)

    output_paths = []
    output_ids = []
    for index in range(3):
        path = media_root / f"result-{index}.mp4"
        path.write_bytes(bytes([index]) * 16)
        output_paths.append(path)
        output_ids.append(
            database.import_output(storage_uri=storage.to_uri(path), metadata={"index": index})["id"]
        )

    patched = client.patch(
        f"/v1/library/outputs/{output_ids[0]}",
        headers=auth,
        json={"favorite": True, "rating": 5, "tags": ["Wuxia", "Dialogue"]},
    )
    assert patched.status_code == 200
    assert patched.json()["tags"] == ["Dialogue", "Wuxia"]
    media = client.get(f"/v1/library/outputs/{output_ids[0]}/media?token={settings.token}")
    assert media.status_code == 200
    assert media.content == bytes([0]) * 16
    assert media.headers["content-type"] == "video/mp4"
    filtered = client.get("/v1/library/outputs?favorite=true&tag=wuxia&rating_min=5", headers=auth)
    assert filtered.json()["total"] == 1

    record = client.delete(f"/v1/library/outputs/{output_ids[0]}?strategy=record", headers=auth)
    assert record.status_code == 200
    assert record.json()["files_removed"] == 0
    assert output_paths[0].is_file()
    assert database.get_output(output_ids[0]) is None

    trashed = client.delete(f"/v1/library/outputs/{output_ids[1]}?strategy=trash", headers=auth)
    assert trashed.status_code == 200
    assert not output_paths[1].exists()
    assert trashed.json()["files_removed"] == 1
    assert (storage.trash_root / output_ids[1] / output_paths[1].name).is_file()
    assert database.get_output(output_ids[1])["deleted_at"] is not None

    permanent = client.delete(f"/v1/library/outputs/{output_ids[2]}?strategy=permanent", headers=auth)
    assert permanent.status_code == 200
    assert not output_paths[2].exists()
    assert permanent.json()["files_removed"] == 1
    assert database.get_output(output_ids[2]) is None


def test_external_library_outputs_never_move_or_unlink_original_files(client, auth, settings):
    database = client.app.state.database
    storage = client.app.state.storage
    external_root = settings.workspace_root / "external-originals"
    external_root.mkdir(parents=True)

    for strategy in ("record", "trash", "permanent"):
        path = external_root / f"{strategy}.mp4"
        payload = f"external-{strategy}".encode()
        path.write_bytes(payload)
        output = database.import_output(storage_uri=storage.to_uri(path))

        response = client.delete(
            f"/v1/library/outputs/{output['id']}?strategy={strategy}",
            headers=auth,
        )

        assert response.status_code == 200
        assert response.json()["files_removed"] == 0
        assert path.read_bytes() == payload
        assert not (storage.trash_root / output["id"]).exists()
        remaining = database.get_output(output["id"])
        if strategy == "trash":
            assert remaining is not None
            assert remaining["deleted_at"] is not None
        else:
            assert remaining is None


def test_project_package_round_trip_and_recovery_scan(client, auth, settings):
    project = client.post(
        "/v1/projects",
        headers=auth,
        json={"id": "portable-project", "name": "Portable project"},
    ).json()
    client.post(
        f"/v1/projects/{project['id']}/shots",
        headers=auth,
        json={"id": "portable-shot", "title": "Shot", "duration": 5},
    )
    image = io.BytesIO()
    Image.new("RGB", (64, 64), (1, 2, 3)).save(image, "PNG")
    imported_asset = client.post(
        "/v1/assets/import",
        headers={
            **auth,
            "Content-Type": "image/png",
            "X-H3-Filename": "reference.png",
            "X-H3-Project-Id": project["id"],
            "X-H3-Shot-Id": "portable-shot",
        },
        content=image.getvalue(),
    )
    assert imported_asset.status_code == 200
    assert imported_asset.json()["storage_uri"].startswith("library://projects/portable-project/assets/")
    patched_asset = client.patch(
        f"/v1/assets/{imported_asset.json()['id']}",
        headers=auth,
        json={
            "position": 3,
            "role": "character",
            "description": "Main character identity reference",
            "label": "<Picture 1>",
        },
    )
    assert patched_asset.status_code == 200
    assert patched_asset.json()["role"] == "subject"
    project_assets = client.get("/v1/projects/portable-project/assets", headers=auth).json()
    assert project_assets["items"][0]["position"] == 3

    exported = client.get(f"/v1/projects/{project['id']}/export", headers=auth)
    assert exported.status_code == 200
    assert exported.content.startswith(b"PK")
    restored = client.post(
        "/v1/projects/import",
        headers={**auth, "Content-Type": "application/vnd.h3studio.project+zip"},
        content=exported.content,
    )
    assert restored.status_code == 201
    assert restored.json()["project"]["id"] != project["id"]
    assert len(restored.json()["assets"]) == 1

    legacy_root = settings.data_dir / "outputs"
    legacy_root.mkdir(parents=True, exist_ok=True)
    orphan = legacy_root / "orphan.mp4"
    orphan.write_bytes(b"legacy")
    scan = client.get("/v1/recovery/scan", headers=auth).json()
    assert str(orphan.resolve()) in scan["orphaned"]
    adopted = client.post(
        "/v1/recovery/adopt",
        headers=auth,
        json={"paths": [str(orphan.resolve())]},
    )
    assert adopted.status_code == 200
    assert len(adopted.json()["imported"]) == 1


def test_storage_info_and_migration_preflight(client, auth, settings, tmp_path):
    info = client.get("/v1/storage", headers=auth)
    assert info.status_code == 200
    storage = info.json()
    assert storage["database_path"] == str(settings.database_path)
    assert storage["managed_model_dir"] == str(settings.managed_model_dir)
    assert storage["model_root"] == str(settings.managed_model_dir)
    assert storage["cache_root"] == str(settings.cache_dir)
    assert storage["logs_root"] == str(settings.log_dir)
    assert storage["backup_root"] == str(settings.backup_dir)
    assert storage["free_bytes"] == storage["library_free_bytes"]
    assert storage["total_bytes"] == storage["library_total_bytes"]
    target = tmp_path / "moved-library"
    preflight = client.post(
        "/v1/storage/migration/preflight",
        headers=auth,
        json={"target_root": str(target.resolve()), "required_bytes": 1},
    )
    assert preflight.status_code == 200
    assert preflight.json()["action"] == "copy_then_verify_then_switch"

    migrated = client.post(
        "/v1/storage/migrate",
        headers=auth,
        json={"target_root": str(target.resolve()), "verify_hashes": True},
    )
    assert migrated.status_code == 200
    assert migrated.json()["active_library_root"] == str(target.resolve())
    assert settings.library_dir == target.resolve()
    assert (settings.data_dir / "config" / "storage.json").is_file()


def test_database_backup_restore_api(client, auth):
    created = client.post(
        "/v1/projects",
        headers=auth,
        json={"id": "backup-project", "name": "Before backup"},
    )
    assert created.status_code == 201
    backup = client.post("/v1/backups", headers=auth)
    assert backup.status_code == 201
    backup_id = backup.json()["id"]
    client.patch(
        "/v1/projects/backup-project",
        headers=auth,
        json={"name": "After backup"},
    )
    restored = client.post(f"/v1/backups/{backup_id}/restore", headers=auth)
    assert restored.status_code == 200
    assert client.get("/v1/projects/backup-project", headers=auth).json()["name"] == "Before backup"
    assert client.get("/v1/backups", headers=auth).json()["count"] >= 2


def test_project_job_output_directory_follows_project_shot_and_job(settings, auth):
    captured: dict[str, str] = {}

    class CaptureEngine:
        def capabilities(self):
            return {}

        def diagnostics(self):
            return {}

        def preflight(self, request):
            return {"ok": True}

        def generate(self, request, progress_cb=None, cancel_event=None):
            captured["output_dir"] = request["output_dir"]
            output = Path(request["output_dir"]) / "final.mp4"
            output.write_bytes(b"video")
            return {"success": True, "generated_files": [str(output)]}

    with TestClient(create_app(settings, engine=CaptureEngine())) as scoped_client:
        verified = scoped_client.post(
            "/v1/model-libraries/managed/scan",
            headers=auth,
            json={"hash_mode": "sha256"},
        )
        assert verified.status_code == 200
        scoped_client.post(
            "/v1/projects",
            headers=auth,
            json={"id": "film", "name": "Film"},
        )
        scoped_client.post(
            "/v1/projects/film/shots",
            headers=auth,
            json={"id": "opening", "title": "Opening", "duration": 5},
        )
        response = scoped_client.post(
            "/v1/jobs",
            headers=auth,
            json={
                "mode": "t2v",
                "prompt": "A shot",
                "steps": 4,
                "sampling_preset": "turbo_fast",
                "turbo_lora_variant": "lightx2v_rank21",
                "turbo_lora_strength": 0.75,
                "project_id": "film",
                "shot_id": "opening",
            },
        )
        assert response.status_code == 201
        job_id = response.json()["id"]
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            job = scoped_client.get(f"/v1/jobs/{job_id}", headers=auth).json()
            if job["status"] == "completed":
                break
            time.sleep(0.01)
        expected = settings.library_dir / "projects" / "film" / "shots" / "opening" / "jobs" / job_id
        assert Path(captured["output_dir"]) == expected
        library = scoped_client.get("/v1/library/outputs?project_id=film", headers=auth).json()
        assert library["total"] == 1
        assert library["items"][0]["storage_uri"].startswith("library://projects/film/shots/opening/jobs/")


def test_official_style_skill_catalog_and_compile_api(client, auth):
    catalog = client.get("/v1/prompts/styles", headers=auth)
    assert catalog.status_code == 200
    assert catalog.json()["commit"] == "8d8824efaf94586c0cc9ac7ad8d0723d4d6420ea"
    assert len(catalog.json()["items"]) == 8
    style_id = catalog.json()["items"][0]["id"]
    compiled = client.post(
        "/v1/prompts/compile",
        headers=auth,
        json={"mode": "t2v", "prompt": "A perfume bottle turns.", "style_skill": style_id},
    )
    assert compiled.status_code == 200
    assert compiled.json()["style_skill"]["id"] == style_id
    assert "Directing style:" in compiled.json()["compiled_prompt"]
    rejected = client.post(
        "/v1/prompts/compile",
        headers=auth,
        json={"mode": "t2v", "prompt": "A scene.", "style_skill": "not-a-real-style"},
    )
    assert rejected.status_code == 422


def _write_tiny_model_catalog(tmp_path: Path) -> tuple[Path, bytes]:
    payload = (b"H3-model-download-test\n" * 4096)[:96_000]
    source = tmp_path / "source-model.bin"
    source.write_bytes(payload)
    manifest = tmp_path / "models-v2.json"
    manifest.write_text(
        json.dumps(
            {
                "manifest_version": 2,
                "product_version": "test",
                "packs": [
                    {"id": "tiny-pack", "version": "1", "description": "test", "files": ["tiny"]}
                ],
                "models": [
                    {
                        "id": "tiny",
                        "kind": "test_model",
                        "canonical_path": "nested/tiny-model.bin",
                        "size": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "urls": [source.as_uri()],
                        "required_by": ["all"],
                    }
                ],
                "auxiliary": [],
                "download": {"chunk_bytes": 65536, "attempts": 2},
            }
        ),
        encoding="utf-8",
    )
    return manifest, payload


def test_model_download_catalog_and_local_file_task(settings, auth, tmp_path):
    manifest, expected = _write_tiny_model_catalog(tmp_path)
    settings.model_catalog_path = manifest
    with TestClient(create_app(settings, engine=TestEngine())) as download_client:
        catalog = download_client.get("/v1/models/catalog", headers=auth)
        assert catalog.status_code == 200
        assert catalog.json()["manifest_version"] == 2
        assert catalog.json()["artifacts"][0]["installation"]["status"] == "missing"

        created = download_client.post(
            "/v1/models/downloads",
            headers=auth,
            json={"pack_id": "tiny-pack"},
        )
        assert created.status_code == 202
        download_id = created.json()["id"]
        deadline = time.monotonic() + 5
        record = created.json()
        while time.monotonic() < deadline:
            record = download_client.get(f"/v1/models/downloads/{download_id}", headers=auth).json()
            if record["status"] in {"completed", "failed", "canceled"}:
                break
            time.sleep(0.02)
        assert record["status"] == "completed", record
        assert record["progress"] == 1.0
        assert record["validation"]["backend"]["roots"]
        target = settings.managed_model_dir / "nested" / "tiny-model.bin"
        assert target.read_bytes() == expected
        assert Path(record["artifact_states"][0]["path"]).resolve() == target.resolve()
        listed = download_client.get(
            "/v1/models/downloads?status=completed&limit=1&offset=0",
            headers=auth,
        )
        assert listed.status_code == 200
        assert listed.json()["total"] == 1
        assert listed.json()["items"][0]["id"] == download_id

        installed = download_client.get("/v1/models/catalog", headers=auth).json()
        assert installed["artifacts"][0]["installation"]["status"] == "verified"
        unknown = download_client.post(
            "/v1/models/downloads",
            headers=auth,
            json={"artifact_ids": ["unknown"]},
        )
        assert unknown.status_code == 422

    # Download history is durable, so a new UI session can rebuild its queue view.
    with TestClient(create_app(settings, engine=TestEngine())) as restarted_client:
        restored = restarted_client.get("/v1/models/downloads?limit=10", headers=auth)
        assert restored.status_code == 200
        assert restored.json()["total"] == 1
        assert restored.json()["items"][0]["status"] == "completed"


def test_official_catalog_exposes_all_mode_default_and_ref2va_parity_pack(settings, auth):
    settings.model_catalog_path = (
        Path(__file__).resolve().parents[2] / "config" / "models.json"
    )
    with TestClient(create_app(settings, engine=TestEngine())) as catalog_client:
        response = catalog_client.get("/v1/models/catalog", headers=auth)
        assert response.status_code == 200
        payload = response.json()
        assert len(payload["artifacts"]) == 16
        assert payload["default_pack_id"] == "h3-all-modes"
        default_pack = next(item for item in payload["packs"] if item["id"] == "h3-all-modes")
        assert default_pack["files"] == [
            "ref2va_full_int8",
            "fl2va_pruned_int8",
            "video_vae",
            "audio_vae",
            "qwen_nvfp4",
            "qwen_config",
            "qwen_tokenizer",
            "qwen_tokenizer_config",
            "qwen_preprocessor_config",
            "qwen_vocab",
            "turbo_lightx2v_rank21",
            "turbo_lightx2v_ref_rank20",
            "turbo_ema_ckpt850",
            "turbo_ckpt500",
        ]
        assert {"ref2va_pruned_int8", "fl2va_full_int8", "ckpt850_t8"}.isdisjoint(
            default_pack["files"]
        )
        legacy_pack = next(item for item in payload["packs"] if item["id"] == "h3-pruned")
        assert len(legacy_pack["files"]) == 13
        parity_pack = next(
            item for item in payload["packs"] if item["id"] == "h3-ref2va-full-parity"
        )
        assert parity_pack["files"] == [
            "ref2va_full_int8",
            "video_vae",
            "audio_vae",
            "qwen_nvfp4",
            "qwen_config",
            "qwen_tokenizer",
            "qwen_tokenizer_config",
            "qwen_preprocessor_config",
            "qwen_vocab",
            "turbo_lightx2v_ref_rank20",
        ]
        full_ref2va = next(
            item for item in payload["artifacts"] if item["id"] == "ref2va_full_int8"
        )
        assert full_ref2va["canonical_path"] == "MiniMax-H3-Ref2VA_int8_convrot.safetensors"
        assert full_ref2va["aliases"] == ["minimax_h3_ref2va_int8_convrot.safetensors"]
        assert full_ref2va["size"] == 34038903008
        assert full_ref2va["sha256"] == (
            "d9ba725b2920bb5ffb4ab8e2514f77264df59a5f05513613513f6fb5d9d6f749"
        )
        assert full_ref2va["alternate_artifacts"] == [[
            34038894550,
            "9eef934046a0671bc8a5daf87100705e1478419c574cfde70c50fbe6885f76a9",
        ]]
        full_fl2va = next(
            item for item in payload["artifacts"] if item["id"] == "fl2va_full_int8"
        )
        assert full_fl2va["aliases"] == ["minimax_h3_fl2va_int8_convrot.safetensors"]
        assert full_fl2va["alternate_artifacts"] == [[
            34038892334,
            "7ad4c73e6e378b822ffd1629f27f632d3787d95f5e468e3af958f98c58df96a5",
        ]]
        accelerator_ids = {
            item["id"] for item in payload["artifacts"] if item["kind"] == "turbo_lora"
        }
        assert accelerator_ids == {
            "turbo_ckpt500",
            "turbo_ema_ckpt850",
            "turbo_lightx2v_rank21",
            "turbo_lightx2v_ref_rank20",
        }
        lightx2v = next(item for item in payload["artifacts"] if item["id"] == "turbo_lightx2v_rank21")
        assert lightx2v["recommended_strength"] == 0.75
        assert lightx2v["supported_modes"] == [
            "t2v",
            "first_frame",
            "last_frame",
            "first_last_frame",
            "ref2va",
        ]
        ref_lightx2v = next(
            item for item in payload["artifacts"] if item["id"] == "turbo_lightx2v_ref_rank20"
        )
        assert ref_lightx2v["recommended_strength"] == 0.75
        assert ref_lightx2v["supported_modes"] == ["ref2va"]


def test_model_download_cancel_stops_background_worker(settings, auth, tmp_path, monkeypatch):
    manifest, _ = _write_tiny_model_catalog(tmp_path)
    settings.model_catalog_path = manifest
    with TestClient(create_app(settings, engine=TestEngine())) as download_client:
        manager = download_client.app.state.model_downloads

        def blocking_download_many(self, artifacts, *, progress=None, cancel_event=None):
            artifact = artifacts[0]
            while not cancel_event.is_set():
                if progress:
                    progress(
                        {
                            "artifact_id": artifact.id,
                            "path": str(self.target_for(artifact).with_suffix(".part")),
                            "status": "downloading",
                            "downloaded_bytes": 1,
                            "total_bytes": artifact.size,
                            "progress": 1 / artifact.size,
                            "bytes_per_second": 1.0,
                        }
                    )
                time.sleep(0.01)
            raise InterruptedError("cancelled by unit test")

        monkeypatch.setattr(manager.catalog_module.ModelDownloader, "download_many", blocking_download_many)
        created = download_client.post(
            "/v1/models/downloads",
            headers=auth,
            json={"artifact_ids": ["tiny"]},
        ).json()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            current = download_client.get(f"/v1/models/downloads/{created['id']}", headers=auth).json()
            if current["status"] == "running":
                break
            time.sleep(0.01)
        canceled = download_client.post(
            f"/v1/models/downloads/{created['id']}/cancel",
            headers=auth,
        )
        assert canceled.status_code == 200
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            current = download_client.get(f"/v1/models/downloads/{created['id']}", headers=auth).json()
            if current["status"] == "canceled":
                break
            time.sleep(0.01)
        assert current["status"] == "canceled"
        assert current["error"]["code"] == "download_canceled"


def test_running_model_download_is_requeued_for_range_resume(tmp_path):
    database = Database(tmp_path / "downloads.sqlite3")
    database.initialize()
    created = database.create_model_download(
        {"artifact_ids": ["tiny"]},
        [{"id": "tiny", "size": 100, "canonical_path": "tiny.bin"}],
        100,
    )
    database.update_model_download(
        created["id"],
        status="running",
        progress=0.4,
        downloaded_bytes=40,
        current_artifact="tiny",
        started_at="2026-08-07T00:00:00Z",
    )
    database.initialize()
    resumed = database.get_model_download(created["id"])
    assert resumed["status"] == "queued"
    assert resumed["progress"] == 0.4
    assert resumed["downloaded_bytes"] == 40
    assert resumed["current_artifact"] is None
