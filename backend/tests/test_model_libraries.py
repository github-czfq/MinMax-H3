from __future__ import annotations

import json
import struct
from pathlib import Path

from fastapi.testclient import TestClient

from conftest import MemoryCredentialStore
from h3studio_backend.app import create_app
from h3studio_backend.engine_adapter import TestEngine
from h3studio_backend.model_libraries import MODEL_LIBRARY_DIRECTORIES, ModelLibraryRegistry


def _fake_safetensors(path: Path) -> bytes:
    header = json.dumps(
        {
            "weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "__metadata__": {"source": "model-library-test"},
        },
        separators=(",", ":"),
    ).encode("utf-8")
    payload = struct.pack("<Q", len(header)) + header + b"\x00\x00\x00\x00"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return payload


def _generation_request() -> dict[str, object]:
    return {
        "mode": "t2v",
        "prompt": "external model readiness",
        "width": 864,
        "height": 480,
        "frame_count": 124,
        "fps": 24,
        "steps": 4,
        "sampling_preset": "turbo_fast",
        "acceleration_mode": "native",
        "turbo_lora_variant": "lightx2v_rank21",
        "turbo_lora_strength": 0.75,
        "seed": 42,
        "performance_profile": "balanced",
    }


def test_model_library_api_persists_normalizes_and_deduplicates(
    client: TestClient,
    auth: dict[str, str],
    settings,
    tmp_path: Path,
):
    external = tmp_path / "Comfy models"
    external.mkdir()

    response = client.post(
        "/v1/model-libraries",
        headers=auth,
        json={"path": str(external), "layout": "comfyui", "priority": 120},
    )
    assert response.status_code == 201
    created = response.json()
    assert created["path"] == str(external.resolve())
    assert created["source"] == "user"
    assert created["layout"] == "comfyui"
    assert created["enabled"] is True
    assert created["read_only"] is False
    assert created["status"] == "empty"
    assert created["engine_sync"]["restart_required"] is True

    equivalent = external / ".." / external.name
    duplicate = client.post(
        "/v1/model-libraries",
        headers=auth,
        json={"path": str(equivalent)},
    )
    assert duplicate.status_code == 409

    payload = json.loads(settings.model_libraries_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert any(item["id"] == created["id"] for item in payload["roots"])

    restored = ModelLibraryRegistry(
        settings.model_libraries_path,
        settings.managed_model_dir,
    )
    assert restored.get(created["id"])["path"] == str(external.resolve())

    disabled = client.patch(
        f"/v1/model-libraries/{created['id']}",
        headers=auth,
        json={"enabled": False},
    )
    assert disabled.status_code == 200
    assert disabled.json()["enabled"] is False

    deleted = client.delete(f"/v1/model-libraries/{created['id']}", headers=auth)
    assert deleted.status_code == 204
    assert external.is_dir()
    assert not any(
        item["id"] == created["id"]
        for item in client.get("/v1/model-libraries", headers=auth).json()["items"]
    )


def test_user_model_library_scaffold_is_explicit_and_allowlisted(
    client: TestClient,
    auth: dict[str, str],
    tmp_path: Path,
):
    external = tmp_path / "empty-model-root"
    external.mkdir()
    created = client.post(
        "/v1/model-libraries",
        headers=auth,
        json={"path": str(external), "layout": "comfyui"},
    ).json()

    scaffold = client.post(
        f"/v1/model-libraries/{created['id']}/directories",
        headers=auth,
        json={},
    )
    assert scaffold.status_code == 200
    result = scaffold.json()
    assert result["created"] == list(MODEL_LIBRARY_DIRECTORIES)
    assert result["existing"] == []
    assert result["failed"] == []
    assert all((external / name).is_dir() for name in MODEL_LIBRARY_DIRECTORIES)

    repeated = client.post(
        f"/v1/model-libraries/{created['id']}/directories",
        headers=auth,
        json={},
    ).json()
    assert repeated["created"] == []
    assert repeated["existing"] == list(MODEL_LIBRARY_DIRECTORIES)
    assert repeated["failed"] == []

    escaped = client.post(
        f"/v1/model-libraries/{created['id']}/directories",
        headers=auth,
        json={"directories": ["../outside"]},
    )
    assert escaped.status_code == 422


def test_managed_model_library_uses_four_comfyui_categories(settings):
    settings.ensure_directories()

    assert tuple(MODEL_LIBRARY_DIRECTORIES) == (
        "diffusion_models",
        "vae",
        "loras",
        "text_encoders",
    )
    assert all((settings.managed_model_dir / name).is_dir() for name in MODEL_LIBRARY_DIRECTORIES)


def test_qwen_auxiliary_json_is_sha256_scanned(
    client: TestClient,
    auth: dict[str, str],
    tmp_path: Path,
):
    external = tmp_path / "qwen-models"
    config = external / "text_encoders" / "Qwen3-VL-32B-Instruct" / "config.json"
    config.parent.mkdir(parents=True)
    config.write_text('{"model_type":"qwen3_vl"}', encoding="utf-8")
    created = client.post(
        "/v1/model-libraries",
        headers=auth,
        json={"path": str(external), "layout": "comfyui"},
    ).json()

    scan = client.post(
        f"/v1/model-libraries/{created['id']}/scan",
        headers=auth,
        json={"hash_mode": "sha256"},
    ).json()

    record = next(item for item in scan["models"] if item["path"] == str(config.resolve()))
    assert record["role"] == "text_encoder"
    assert record["family"] == "qwen"
    assert record["fingerprint"].startswith("sha256:")
    assert not (tmp_path / "outside").exists()

    managed = client.post(
        "/v1/model-libraries/managed/directories",
        headers=auth,
        json={},
    )
    assert managed.status_code == 403


def test_quick_scan_rejects_invalid_qwen_auxiliary_json(
    client: TestClient,
    auth: dict[str, str],
    tmp_path: Path,
):
    external = tmp_path / "qwen-models"
    config = external / "text_encoders" / "Qwen3-VL-32B-Instruct" / "config.json"
    config.parent.mkdir(parents=True)
    config.write_text('{"model_type":', encoding="utf-8")
    created = client.post(
        "/v1/model-libraries",
        headers=auth,
        json={"path": str(external), "layout": "comfyui"},
    ).json()

    scan = client.post(
        f"/v1/model-libraries/{created['id']}/scan",
        headers=auth,
        json={"hash_mode": "quick"},
    ).json()

    record = next(item for item in scan["models"] if item["path"] == str(config.resolve()))
    assert record["compatibility"] == "invalid"
    assert record["fingerprint"] is None
    assert record["error"]


def test_quick_scan_rejects_non_qwen_config_structure(
    client: TestClient,
    auth: dict[str, str],
    tmp_path: Path,
):
    external = tmp_path / "qwen-models"
    config = external / "text_encoders" / "Qwen3-VL-32B-Instruct" / "config.json"
    config.parent.mkdir(parents=True)
    config.write_text('{"model_type":"llama"}', encoding="utf-8")
    created = client.post(
        "/v1/model-libraries",
        headers=auth,
        json={"path": str(external), "layout": "comfyui"},
    ).json()

    scan = client.post(
        f"/v1/model-libraries/{created['id']}/scan",
        headers=auth,
        json={"hash_mode": "quick"},
    ).json()

    record = next(item for item in scan["models"] if item["path"] == str(config.resolve()))
    assert record["compatibility"] == "invalid"
    assert record["fingerprint"] is None
    assert "Qwen3 model_type" in record["error"]


def test_registered_library_scan_is_read_only_and_unregistered_paths_are_rejected(
    client: TestClient,
    auth: dict[str, str],
    tmp_path: Path,
):
    external = tmp_path / "registered-models"
    external.mkdir()
    model = external / "diffusion_models" / "MiniMax-H3-FL2VA-test.safetensors"
    before = _fake_safetensors(model)
    partial = external / "diffusion_models" / "download.safetensors.part"
    partial.write_bytes(b"partial")
    created = client.post(
        "/v1/model-libraries",
        headers=auth,
        json={"path": str(external), "layout": "comfyui"},
    ).json()

    response = client.post(
        f"/v1/model-libraries/{created['id']}/scan",
        headers=auth,
        json={"hash_mode": "quick"},
    )
    assert response.status_code == 200
    result = response.json()
    assert result["roots"] == [str(external.resolve())]
    assert result["missing_roots"] == []
    assert result["scanned"] == 1
    assert result["skipped_partial"] == 1
    assert result["hash_mode"] == "quick"
    assert len(result["models"]) == 1
    assert model.read_bytes() == before
    assert partial.read_bytes() == b"partial"

    listed = client.get("/v1/model-libraries", headers=auth).json()["items"]
    library = next(item for item in listed if item["id"] == created["id"])
    assert library["model_count"] == 1
    assert library["status"] == "ready"

    unregistered = tmp_path / "unregistered-models"
    unregistered.mkdir()
    rejected = client.post(
        "/v1/models/scan",
        headers=auth,
        json={"paths": [str(unregistered)], "hash_mode": "none"},
    )
    assert rejected.status_code == 422
    assert "not a registered library" in str(rejected.json()["detail"])

    removed = client.delete(f"/v1/model-libraries/{created['id']}", headers=auth)
    assert removed.status_code == 204
    assert all(
        not str(item["path"]).startswith(str(external.resolve()))
        for item in client.get("/v1/models", headers=auth).json()["items"]
    )


def test_scan_prunes_reparse_directories(
    client: TestClient,
    auth: dict[str, str],
    tmp_path: Path,
    monkeypatch,
):
    import h3studio_backend.model_resolver as resolver_module

    external = tmp_path / "safe-root"
    linked = external / "linked"
    linked.mkdir(parents=True)
    _fake_safetensors(linked / "MiniMax-H3-FL2VA-test.safetensors")
    created = client.post(
        "/v1/model-libraries",
        headers=auth,
        json={"path": str(external)},
    ).json()
    original = resolver_module.is_reparse_point
    monkeypatch.setattr(
        resolver_module,
        "is_reparse_point",
        lambda path: Path(path).name == "linked" or original(Path(path)),
    )

    result = client.post(
        f"/v1/model-libraries/{created['id']}/scan",
        headers=auth,
        json={"hash_mode": "none"},
    ).json()
    assert result["scanned"] == 0
    assert result["skipped_links"] == 1


def test_quick_scanned_external_catalog_candidate_satisfies_model_readiness(
    client: TestClient,
    auth: dict[str, str],
    settings,
    tmp_path: Path,
):
    artifact_id = "fl2va_pruned_int8"
    managed = settings.managed_model_dir / "studio-ready" / f"{artifact_id}.bin"
    payload = managed.read_bytes()
    managed.unlink()

    external = tmp_path / "external-catalog"
    external_artifact = external / "studio-ready" / f"{artifact_id}.bin"
    external_artifact.parent.mkdir(parents=True)
    external_artifact.write_bytes(payload)
    created = client.post(
        "/v1/model-libraries",
        headers=auth,
        json={"path": str(external), "priority": 200},
    ).json()
    quick_scan = client.post(
        f"/v1/model-libraries/{created['id']}/scan",
        headers=auth,
        json={"hash_mode": "quick"},
    )
    assert quick_scan.status_code == 200
    quick_catalog = client.get("/v1/models/catalog", headers=auth).json()
    quick_artifact = next(
        item for item in quick_catalog["artifacts"] if item["id"] == artifact_id
    )
    assert quick_artifact["installation"]["status"] == "size_match"
    accepted = client.post("/v1/jobs", headers=auth, json=_generation_request())
    assert accepted.status_code == 201

    scan = client.post(
        f"/v1/model-libraries/{created['id']}/scan",
        headers=auth,
        json={"hash_mode": "sha256"},
    )
    assert scan.status_code == 200

    catalog = client.get("/v1/models/catalog", headers=auth)
    assert catalog.status_code == 200
    artifact = next(item for item in catalog.json()["artifacts"] if item["id"] == artifact_id)
    installation = artifact["installation"]
    assert installation["status"] == "verified"
    assert installation["path"] == str(external_artifact.resolve())
    assert installation["source_kind"] == "user"
    assert installation["source_root_id"] == created["id"]
    assert installation["direct_load"] is True
    assert installation["candidates"] == [str(external_artifact.resolve())]

    generation = client.post("/v1/jobs", headers=auth, json=_generation_request())
    assert generation.status_code == 201


def test_strict_verification_mode_still_rejects_quick_external_candidate(
    settings,
    auth: dict[str, str],
    tmp_path: Path,
):
    settings.engine_config["require_verified_models"] = True
    credentials = MemoryCredentialStore()
    app = create_app(
        settings,
        engine=TestEngine(),
        credential_store=credentials,
        runninghub_credential_store=MemoryCredentialStore(),
    )
    with TestClient(app) as strict_client:
        ready = strict_client.post(
            "/v1/model-libraries/managed/scan",
            headers=auth,
            json={"hash_mode": "sha256"},
        )
        assert ready.status_code == 200

        artifact_id = "fl2va_pruned_int8"
        managed = settings.managed_model_dir / "studio-ready" / f"{artifact_id}.bin"
        payload = managed.read_bytes()
        managed.unlink()
        external = tmp_path / "strict-external"
        external_artifact = external / "studio-ready" / f"{artifact_id}.bin"
        external_artifact.parent.mkdir(parents=True)
        external_artifact.write_bytes(payload)
        library = strict_client.post(
            "/v1/model-libraries",
            headers=auth,
            json={"path": str(external), "priority": 200},
        ).json()
        scanned = strict_client.post(
            f"/v1/model-libraries/{library['id']}/scan",
            headers=auth,
            json={"hash_mode": "quick"},
        )
        assert scanned.status_code == 200
        artifact = next(
            item
            for item in strict_client.get("/v1/models/catalog", headers=auth).json()["artifacts"]
            if item["id"] == artifact_id
        )
        assert artifact["installation"]["status"] == "size_match"

        rejected = strict_client.post("/v1/jobs", headers=auth, json=_generation_request())
        assert rejected.status_code == 422
        assert artifact_id in rejected.json()["detail"]["missing"]


def test_verified_candidate_beats_higher_priority_hash_mismatch(
    client: TestClient,
    auth: dict[str, str],
    settings,
    tmp_path: Path,
):
    artifact_id = "fl2va_pruned_int8"
    managed = settings.managed_model_dir / "studio-ready" / f"{artifact_id}.bin"
    payload = managed.read_bytes()
    managed.unlink()

    bad_root = tmp_path / "bad-high-priority"
    good_root = tmp_path / "good-low-priority"
    relative = Path("studio-ready") / f"{artifact_id}.bin"
    bad = bad_root / relative
    good = good_root / relative
    bad.parent.mkdir(parents=True)
    good.parent.mkdir(parents=True)
    bad.write_bytes(b"y" * len(payload))
    good.write_bytes(payload)

    bad_library = client.post(
        "/v1/model-libraries",
        headers=auth,
        json={"path": str(bad_root), "priority": 900},
    ).json()
    good_library = client.post(
        "/v1/model-libraries",
        headers=auth,
        json={"path": str(good_root), "priority": -900},
    ).json()
    for library in (bad_library, good_library):
        response = client.post(
            f"/v1/model-libraries/{library['id']}/scan",
            headers=auth,
            json={"hash_mode": "sha256"},
        )
        assert response.status_code == 200

    artifact = next(
        item
        for item in client.get("/v1/models/catalog", headers=auth).json()["artifacts"]
        if item["id"] == artifact_id
    )
    installation = artifact["installation"]
    assert installation["status"] == "verified"
    assert installation["path"] == str(good.resolve())
    assert installation["candidate_details"][0]["path"] == str(good.resolve())
    assert any(
        item["path"] == str(bad.resolve()) and item["status"] == "hash_mismatch"
        for item in installation["candidate_details"]
    )
