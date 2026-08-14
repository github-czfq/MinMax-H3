from __future__ import annotations

import json
import struct
from pathlib import Path

from fastapi.testclient import TestClient


def _write_safetensors(
    path: Path,
    tensors: dict[str, dict] | None = None,
    metadata: dict[str, str] | None = None,
) -> Path:
    header = json.dumps(
        {
            **(tensors or {
                "weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            }),
            "__metadata__": metadata or {"source": "custom-model-selection-test"},
        },
        separators=(",", ":"),
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00\x00\x00\x00")
    return path.resolve()


def _register_and_scan_library(
    client: TestClient,
    auth: dict[str, str],
    root: Path,
) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    created = client.post(
        "/v1/model-libraries",
        headers=auth,
        json={"path": str(root.resolve()), "layout": "comfyui"},
    )
    assert created.status_code == 201, created.text
    scanned = client.post(
        f"/v1/model-libraries/{created.json()['id']}/scan",
        headers=auth,
        json={"hash_mode": "quick"},
    )
    assert scanned.status_code == 200, scanned.text
    return created.json()


def _h3_transformer_tensors() -> dict[str, dict]:
    return {
        "audio_patch_proj.weight": {
            "dtype": "F16",
            "shape": [1, 1],
            "data_offsets": [0, 2],
        },
        "video_patch_proj.weight": {
            "dtype": "F16",
            "shape": [1, 1],
            "data_offsets": [2, 4],
        },
        "blocks.0.attention.to_q.weight": {
            "dtype": "F16",
            "shape": [1, 1],
            "data_offsets": [4, 6],
        },
    }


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


def test_submission_accepts_scanned_custom_main_and_vae_models(client, auth, settings, tmp_path):
    custom_root = tmp_path / "custom-models"
    model = _write_safetensors(
        custom_root / "diffusion_models" / "custom_minimax_h3_fl2va_pruned_int8.safetensors",
        _h3_transformer_tensors(),
    )
    video_vae = _write_safetensors(
        custom_root / "vae" / "custom-video.safetensors",
        {
            "latents_mean": {"dtype": "F32", "shape": [24], "data_offsets": [0, 96]},
            "latents_std": {"dtype": "F32", "shape": [24], "data_offsets": [96, 192]},
            "post_quant_conv.weight": {
                "dtype": "F16",
                "shape": [24, 24, 1, 1, 1],
                "data_offsets": [192, 1344],
            },
            "quant_conv.weight": {
                "dtype": "F16",
                "shape": [48, 48, 1, 1, 1],
                "data_offsets": [1344, 5952],
            },
        },
    )
    audio_vae = _write_safetensors(
        custom_root / "vae" / "custom-audio.safetensors",
        {
            "mean_proj.weight": {
                "dtype": "F32",
                "shape": [32, 32, 1],
                "data_offsets": [0, 4096],
            },
            "logs_proj.weight": {
                "dtype": "F32",
                "shape": [32, 32, 1],
                "data_offsets": [4096, 8192],
            },
            "dec_in_proj.weight": {
                "dtype": "F32",
                "shape": [2048, 32, 1],
                "data_offsets": [8192, 270336],
            },
        },
    )
    _register_and_scan_library(client, auth, custom_root)

    for artifact_id in ("fl2va_pruned_int8", "video_vae", "audio_vae"):
        (settings.managed_model_dir / "studio-ready" / f"{artifact_id}.bin").unlink()

    response = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(
            model_path=str(model),
            video_vae_path=str(video_vae),
            audio_vae_path=str(audio_vae),
        ),
    )
    assert response.status_code == 201, response.text
    stored = response.json()["request"]
    assert stored["model_path"] == str(model)
    assert stored["video_vae_path"] == str(video_vae)
    assert stored["audio_vae_path"] == str(audio_vae)


def test_submission_rejects_custom_model_from_wrong_h3_family(client, auth, tmp_path):
    custom_root = tmp_path / "wrong-family-models"
    model = _write_safetensors(
        custom_root / "diffusion_models" / "custom_minimax_h3_ref2va_int8.safetensors",
        _h3_transformer_tensors(),
    )
    _register_and_scan_library(client, auth, custom_root)

    response = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(model_path=str(model)),
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "selected_model_role_mismatch"
    assert detail["field"] == "model_path"
    assert detail["expected_family"] == "fl2va"
    assert detail["actual_family"] == "ref2va"


def test_submission_requires_custom_model_scan_and_rescan_after_change(client, auth, tmp_path):
    custom_root = tmp_path / "scan-required-models"
    model = _write_safetensors(
        custom_root / "diffusion_models" / "custom_minimax_h3_fl2va_int8.safetensors",
        _h3_transformer_tensors(),
    )
    library = client.post(
        "/v1/model-libraries",
        headers=auth,
        json={"path": str(custom_root.resolve()), "layout": "comfyui"},
    ).json()

    unscanned = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(model_path=str(model)),
    )
    assert unscanned.status_code == 422
    assert unscanned.json()["detail"]["code"] == "selected_model_not_scanned"

    scanned = client.post(
        f"/v1/model-libraries/{library['id']}/scan",
        headers=auth,
        json={"hash_mode": "quick"},
    )
    assert scanned.status_code == 200
    model.write_bytes(model.read_bytes() + b"changed")

    stale = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(model_path=str(model)),
    )
    assert stale.status_code == 422
    assert stale.json()["detail"]["code"] == "selected_model_scan_stale"


def test_submission_rejects_discovered_w4a8_model_as_runtime_unsupported(
    client,
    auth,
    tmp_path,
):
    custom_root = tmp_path / "w4a8-models"
    model = _write_safetensors(
        custom_root / "diffusion_models" / "minimax_h3_fl2va_pruned_w4a8_mixed.safetensors",
        {
            **_h3_transformer_tensors(),
            "blocks.0.attn.out_proj.weight_s_rel": {
                "dtype": "F8_E4M3",
                "shape": [1, 1],
                "data_offsets": [6, 7],
            },
            "blocks.0.attn.out_proj.weight_s_channel": {
                "dtype": "F32",
                "shape": [1],
                "data_offsets": [7, 11],
            },
            "blocks.0.attn.out_proj.weight_codebook": {
                "dtype": "F32",
                "shape": [16],
                "data_offsets": [11, 75],
            },
        },
        {
            "_quantization_metadata": json.dumps(
                {
                    "layers": {
                        "blocks.0.attn.out_proj": {
                            "format": "asym_w4a8_int8",
                            "group_size": 16,
                            "convrot": True,
                            "convrot_groupsize": 256,
                        }
                    }
                }
            )
        },
    )
    _register_and_scan_library(client, auth, custom_root)

    response = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(model_path=str(model)),
    )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "selected_model_runtime_unsupported"
    assert detail["field"] == "model_path"
    assert detail["formats"] == ["asym_w4a8_int8"]
    assert "no W4A8 weight loader or offload handler" in detail["message"]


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
