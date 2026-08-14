from __future__ import annotations

import json
import uuid
from pathlib import Path

from PIL import Image

from h3studio_backend.schemas import GenerationRequest


def test_local_path_import_copies_selected_file_into_project_storage(
    client,
    auth,
    settings,
):
    project = client.post(
        "/v1/projects",
        headers=auth,
        json={"id": "local-import", "name": "Local import"},
    )
    assert project.status_code == 201

    source = settings.workspace_root / "selected-outside-library.png"
    Image.new("RGB", (80, 120), (12, 34, 56)).save(source, "PNG")
    expected_payload = source.read_bytes()

    response = client.post(
        "/v1/assets/import-local",
        headers=auth,
        json={"source_path": str(source), "project_id": "local-import", "kind": "picture"},
    )

    assert response.status_code == 200
    asset = response.json()
    managed_path = Path(asset["path"])
    expected_root = (
        settings.library_dir / "projects" / "local-import" / "assets" / "imports"
    ).resolve()
    assert managed_path.parent == expected_root
    assert managed_path != source.resolve()
    assert managed_path.read_bytes() == expected_payload
    assert asset["storage_uri"].startswith("library://projects/local-import/assets/imports/")
    assert asset["width"] == 80
    assert asset["height"] == 120

    patched = client.patch(
        f"/v1/assets/{asset['id']}",
        headers=auth,
        json={"role": "subject", "label": "<Picture 1>", "description": "Main subject"},
    )
    assert patched.status_code == 200
    assert patched.json()["role"] == "subject"

    legacy_role = client.patch(
        f"/v1/assets/{asset['id']}",
        headers=auth,
        json={"role": "edit_source"},
    )
    assert legacy_role.status_code == 200
    assert legacy_role.json()["role"] == "edit"

    source.unlink()
    media = client.get(f"/v1/assets/{asset['id']}/media?token={settings.token}")
    assert media.status_code == 200
    assert media.content == expected_payload


def test_local_path_import_rejects_relative_and_missing_sources(client, auth):
    relative = client.post(
        "/v1/assets/import-local",
        headers=auth,
        json={"source_path": "relative.png"},
    )
    assert relative.status_code == 422

    missing = client.post(
        "/v1/assets/import-local",
        headers=auth,
        json={"source_path": str(Path.cwd() / "does-not-exist.png")},
    )
    assert missing.status_code == 422
    assert "does not exist" in missing.json()["detail"]


def test_local_video_import_probes_the_managed_copy(client, auth, settings, monkeypatch):
    client.post(
        "/v1/projects",
        headers=auth,
        json={"id": "local-video", "name": "Local video"},
    )
    source = settings.workspace_root / "selected-video.mp4"
    source.write_bytes(b"selected-video")
    observed: dict[str, Path] = {}

    def fake_probe(path: Path, ffprobe_path=None):
        observed["path"] = path
        return {
            "duration_seconds": 8.0,
            "width": 720,
            "height": 1280,
            "has_video": True,
            "has_audio": True,
            "sample_rate": 32000,
            "channels": 2,
        }

    monkeypatch.setattr("h3studio_backend.asset_tools._probe_media", fake_probe)
    response = client.post(
        "/v1/assets/import-local",
        headers=auth,
        json={"source_path": str(source), "project_id": "local-video"},
    )

    assert response.status_code == 200
    asset = response.json()
    managed_root = (
        settings.library_dir / "projects" / "local-video" / "assets" / "imports"
    ).resolve()
    assert observed["path"].parent == managed_root
    assert observed["path"] != source.resolve()
    assert Path(asset["path"]).parent == managed_root
    assert asset["kind"] == "video"
    assert asset["duration_seconds"] == 8.0


def test_created_desc_library_sort_ignores_favorite_priority(client, auth, settings):
    database = client.app.state.database
    storage = client.app.state.storage
    database.create_project(project_id="latest-project", name="Latest project")
    media_root = settings.library_dir / "projects" / "latest-project"
    media_root.mkdir(parents=True)

    older_path = media_root / "older.mp4"
    newer_path = media_root / "newer.mp4"
    older_path.write_bytes(b"older")
    newer_path.write_bytes(b"newer")
    older = database.import_output(
        storage_uri=storage.to_uri(older_path),
        project_id="latest-project",
        created_at="2026-08-10T01:00:00.000Z",
    )
    newer = database.import_output(
        storage_uri=storage.to_uri(newer_path),
        project_id="latest-project",
        created_at="2026-08-10T02:00:00.000Z",
    )
    database.update_output(older["id"], favorite=True)

    default_items = client.get(
        "/v1/library/outputs?project_id=latest-project&limit=1",
        headers=auth,
    ).json()["items"]
    assert default_items[0]["id"] == older["id"]

    latest_items = client.get(
        "/v1/library/outputs?project_id=latest-project&sort=created_desc&limit=1",
        headers=auth,
    ).json()["items"]
    assert latest_items[0]["id"] == newer["id"]
    assert latest_items[0]["request"] is None


def test_output_keeps_generation_request_snapshot_after_job_deletion(client, settings):
    database = client.app.state.database
    database.create_project(project_id="snapshot-project", name="Snapshot project")
    request = GenerationRequest(
        mode="t2v",
        prompt="A request snapshot that survives job cleanup.",
        project_id="snapshot-project",
    )
    job_id = str(uuid.uuid4())
    now = "2026-08-10T03:00:00.000Z"
    with database.connect() as connection:
        connection.execute(
            """
            INSERT INTO jobs(id,status,request_json,created_at,updated_at,finished_at)
            VALUES(?,?,?,?,?,?)
            """,
            (
                job_id,
                "completed",
                json.dumps(request.model_dump(mode="json"), ensure_ascii=False),
                now,
                now,
                now,
            ),
        )
    output_path = settings.library_dir / "projects" / "snapshot-project" / "snapshot.mp4"
    output_path.parent.mkdir(parents=True)
    output_path.write_bytes(b"video")
    output = database.register_job_outputs(
        job_id,
        {"success": True, "generated_files": [str(output_path)]},
    )[0]

    assert output["request"]["prompt"] == request.prompt
    changed_request = request.model_copy(update={"prompt": "A later job mutation."})
    with database.connect() as connection:
        connection.execute(
            "UPDATE jobs SET request_json=? WHERE id=?",
            (
                json.dumps(changed_request.model_dump(mode="json"), ensure_ascii=False),
                job_id,
            ),
        )
    assert database.get_output(output["id"])["request"]["prompt"] == request.prompt
    assert database.delete_job(job_id) is True

    retained = database.get_output(output["id"])
    assert retained is not None
    assert retained["job_id"] is None
    assert retained["request"]["prompt"] == request.prompt
