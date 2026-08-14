from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from conftest import MemoryCredentialStore, install_ready_studio_catalog, scan_ready_models
from h3studio_backend.app import create_app
from h3studio_backend.config import BackendSettings
from h3studio_backend.engine_adapter import TestEngine


def _generation() -> dict[str, object]:
    return {
        "mode": "t2v",
        "prompt": "A quiet cinematic dolly shot through morning light.",
        "width": 864,
        "height": 480,
        "frame_count": 124,
        "fps": 24,
        "steps": 8,
        "sampling_preset": "turbo_quality",
        "turbo_lora_variant": "ckpt500",
        "turbo_lora_strength": 0.85,
        "seed": 7,
        "performance_profile": "balanced",
    }


def _installed_settings(tmp_path: Path) -> BackendSettings:
    models = tmp_path / "models"
    models.mkdir()
    prompt = tmp_path / "prompt-template.md"
    prompt.write_text("Return a deterministic H3 prompt.", encoding="utf-8")
    official = (
        Path(__file__).resolve().parents[2]
        / "config"
        / "prompts"
        / "official"
        / "minimax-h3"
    )
    settings = BackendSettings(
        workspace_root=tmp_path,
        storage_mode="installed",
        data_dir=tmp_path / "data",
        library_dir=tmp_path / "library",
        token="first-run-token",
        model_roots=(models,),
        prompt_template=prompt,
        official_prompt_skill=official,
        engine_adapter="missing_engine:create_engine",
        job_poll_seconds=0.01,
    )
    return install_ready_studio_catalog(settings)


def test_release_first_run_blocks_downloads_and_generation_until_accepted(tmp_path: Path):
    settings = _installed_settings(tmp_path)
    auth = {"Authorization": "Bearer first-run-token"}
    app = create_app(settings, engine=TestEngine(), credential_store=MemoryCredentialStore())

    with TestClient(app) as client:
        initial = client.get("/v1/first-run", headers=auth)
        assert initial.status_code == 200
        assert initial.json()["required"] is True
        assert initial.json()["accepted"] is False
        assert set(initial.json()["checks"]) == {"runtime", "webview2", "hardware", "models"}

        blocked_job = client.post("/v1/jobs", headers=auth, json=_generation())
        assert blocked_job.status_code == 428
        assert blocked_job.json()["detail"]["code"] == "first_run_acceptance_required"

        blocked_download = client.post(
            "/v1/models/downloads",
            headers=auth,
            json={"pack_id": "h3-pruned"},
        )
        assert blocked_download.status_code == 428

        invalid = client.post(
            "/v1/first-run/accept",
            headers=auth,
            json={"accept_eula": True, "accept_region": False, "region": "CN"},
        )
        assert invalid.status_code == 422

        accepted = client.post(
            "/v1/first-run/accept",
            headers=auth,
            json={"accept_eula": True, "accept_region": True, "region": "CN"},
        )
        assert accepted.status_code == 200
        assert accepted.json()["accepted"] is True
        assert accepted.json()["acceptance"]["eula_version"] == "1"
        assert accepted.json()["acceptance"]["region"] == "CN"

        # Release builds must still require a verified catalog after first-run
        # acceptance; accepting the EULA never acts as a model-readiness bypass.
        unscanned = client.post("/v1/jobs", headers=auth, json=_generation())
        assert unscanned.status_code == 422
        assert unscanned.json()["detail"]["code"] == "studio_models_not_ready"

        scan_ready_models(client, auth)
        created = client.post("/v1/jobs", headers=auth, json=_generation())
        assert created.status_code == 201

    restarted = create_app(settings, engine=TestEngine(), credential_store=MemoryCredentialStore())
    with TestClient(restarted) as client:
        persisted = client.get("/v1/first-run", headers=auth)
        assert persisted.status_code == 200
        assert persisted.json()["accepted"] is True


def test_development_mode_does_not_require_first_run_acceptance(client: TestClient, auth: dict[str, str]):
    status = client.get("/v1/first-run", headers=auth)
    assert status.status_code == 200
    assert status.json()["required"] is False
    assert status.json()["accepted"] is True
