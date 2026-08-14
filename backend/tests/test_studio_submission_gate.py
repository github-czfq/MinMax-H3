from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient


def _request(**overrides):
    payload = {
        "mode": "t2v",
        "prompt": "A precise Studio policy test.",
        "steps": 4,
        "sampling_preset": "turbo_fast",
        "turbo_lora_variant": "lightx2v_rank21",
        "turbo_lora_strength": 0.75,
        "acceleration_mode": "native",
    }
    payload.update(overrides)
    return payload


def _create_project(client: TestClient, auth: dict[str, str], project_id: str) -> None:
    response = client.post(
        "/v1/projects",
        headers=auth,
        json={"id": project_id, "name": project_id},
    )
    assert response.status_code == 201


def _create_asset(
    client: TestClient,
    *,
    asset_id: str,
    project_id: str,
    kind: str,
    path: Path,
) -> dict:
    return client.app.state.database.create_asset(
        {
            "id": asset_id,
            "project_id": project_id,
            "kind": kind,
            "name": path.name,
            "storage_uri": str(path.resolve()),
        }
    )


def test_submission_rejects_implicit_lora_and_wrong_acceleration(client, auth):
    implicit_lora = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(turbo_lora_variant="auto"),
    )
    assert implicit_lora.status_code == 422
    assert implicit_lora.json()["detail"]["code"] == "studio_lora_required"

    wrong_acceleration = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(acceleration_mode="comfyui_compat"),
    )
    assert wrong_acceleration.status_code == 422
    assert wrong_acceleration.json()["detail"] == {
        "code": "studio_execution_policy_mismatch",
        "field": "acceleration_mode",
        "mode": "t2v",
        "expected": "native",
        "actual": "comfyui_compat",
        "message": "t2v requires acceleration_mode=native",
    }

    unsupported_mode = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(mode="text_to_video"),
    )
    assert unsupported_mode.status_code == 422


def test_submission_requires_exact_mode_and_lora_artifacts(client, auth, settings):
    fl2va = settings.managed_model_dir / "studio-ready/fl2va_pruned_int8.bin"
    fl2va.unlink()
    wrong_family = settings.managed_model_dir / "studio-ready/ref2va_pruned_int8.bin"
    wrong_family.write_bytes(b"x")

    missing_mode_model = client.post("/v1/jobs", headers=auth, json=_request())
    assert missing_mode_model.status_code == 422
    assert missing_mode_model.json()["detail"]["code"] == "studio_models_not_ready"
    assert missing_mode_model.json()["detail"]["missing"] == ["fl2va_pruned_int8"]
    assert missing_mode_model.json()["detail"]["action"] == "open_models"


def test_selected_lora_never_falls_back_to_another_installed_lora(client, auth, settings):
    ema = settings.managed_model_dir / "studio-ready/turbo_ema_ckpt850.bin"
    ema.unlink()

    response = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(
            sampling_preset="turbo_fast",
            turbo_lora_variant="ckpt850_ema",
            turbo_lora_strength=0.85,
        ),
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "studio_models_not_ready"
    assert detail["missing"] == ["turbo_ema_ckpt850"]
    assert "turbo_ckpt500" not in detail["missing"]


def test_keyframes_must_be_registered_to_the_generation_project(client, auth, tmp_path):
    _create_project(client, auth, "project-a")
    _create_project(client, auth, "project-b")
    first_a = tmp_path / "first-a.png"
    first_b = tmp_path / "first-b.png"
    first_a.write_bytes(b"a")
    first_b.write_bytes(b"b")
    _create_asset(
        client,
        asset_id="first-a",
        project_id="project-a",
        kind="picture",
        path=first_a,
    )
    _create_asset(
        client,
        asset_id="first-b",
        project_id="project-b",
        kind="picture",
        path=first_b,
    )

    unscoped = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(mode="first_frame", first_frame=str(first_a.resolve())),
    )
    assert unscoped.status_code == 422
    assert unscoped.json()["detail"]["code"] == "generation_project_scope_required"

    cross_project = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(
            mode="first_frame",
            project_id="project-b",
            first_frame=str(first_a.resolve()),
        ),
    )
    assert cross_project.status_code == 422
    assert cross_project.json()["detail"]["code"] == "asset_project_mismatch"

    owned = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(
            mode="first_frame",
            project_id="project-b",
            first_frame=str(first_b.resolve()),
        ),
    )
    assert owned.status_code == 201


def test_references_require_matching_id_kind_path_and_project(client, auth, tmp_path):
    _create_project(client, auth, "reference-a")
    _create_project(client, auth, "reference-b")
    picture_a = tmp_path / "picture-a.png"
    picture_b = tmp_path / "picture-b.png"
    picture_a.write_bytes(b"a")
    picture_b.write_bytes(b"b")
    _create_asset(
        client,
        asset_id="picture-a",
        project_id="reference-a",
        kind="picture",
        path=picture_a,
    )
    _create_asset(
        client,
        asset_id="picture-b",
        project_id="reference-b",
        kind="picture",
        path=picture_b,
    )

    def ref_request(asset_id: str, path: Path):
        return _request(
            mode="ref2va",
            project_id="reference-b",
            acceleration_mode="comfyui_compat",
            references=[
                {
                    "id": asset_id,
                    "kind": "picture",
                    "path": str(path.resolve()),
                    "label": "<Picture 1>",
                }
            ],
        )

    cross_project = client.post(
        "/v1/jobs",
        headers=auth,
        json=ref_request("picture-a", picture_a),
    )
    assert cross_project.status_code == 422
    assert cross_project.json()["detail"]["code"] == "asset_project_mismatch"

    tampered_path = client.post(
        "/v1/jobs",
        headers=auth,
        json=ref_request("picture-b", picture_a),
    )
    assert tampered_path.status_code == 422
    assert tampered_path.json()["detail"]["code"] == "asset_path_mismatch"

    owned = client.post(
        "/v1/jobs",
        headers=auth,
        json=ref_request("picture-b", picture_b),
    )
    assert owned.status_code == 201
