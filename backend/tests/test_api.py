from __future__ import annotations

import io
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from h3studio_backend.app import create_app
from h3studio_backend.schemas import GenerationRequest
from conftest import MemoryCredentialStore, scan_ready_models


def _request(**overrides):
    payload = {
        "mode": "t2v",
        "prompt": "A slow dolly shot through a rain-lit street.",
        "width": 864,
        "height": 480,
        "frame_count": 124,
        "fps": 24,
        "steps": 4,
        "sampling_preset": "turbo_fast",
        "turbo_lora_variant": "lightx2v_rank21",
        "turbo_lora_strength": 0.75,
        "seed": 42,
        "performance_profile": "balanced",
    }
    payload.update(overrides)
    return payload


def _wait_for_status(client: TestClient, auth: dict[str, str], job_id: str, expected: set[str]):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        response = client.get(f"/v1/jobs/{job_id}", headers=auth)
        assert response.status_code == 200
        job = response.json()
        if job["status"] in expected:
            return job
        time.sleep(0.02)
    raise AssertionError(f"job did not reach {expected}")


def test_authentication_and_health(client: TestClient, auth: dict[str, str]):
    assert client.get("/v1/health").status_code == 401
    response = client.get("/v1/health", headers=auth)
    assert response.status_code == 200
    assert response.json()["database"] == "ready"
    assert response.json()["engine"] == "ready"

    capabilities = client.get("/v1/capabilities", headers=auth).json()
    assert capabilities["duration_seconds"] == {"minimum": 4, "maximum": 60}
    assert capabilities["frame_alignment"] == {
        "minimum": 107,
        "maximum": 1450,
        "formula": "5 + 17*n",
    }
    assert capabilities["sampling_steps"] == {"minimum": 1, "maximum": 30}
    assert capabilities["audio_only_reference"] is False
    assert capabilities["reference_limits"] == {"pictures": 9, "videos": 3, "audio": 3, "total": 12}
    assert capabilities["dimensions"]["high_vram_warning"] == {
        "width": 1344,
        "height": 768,
        "pixels": 1032192,
    }
    assert capabilities["dimensions"]["maximum"] == {
        "width": 1920,
        "height": 1088,
        "pixels": 2088960,
    }
    assert capabilities["delivery_presets"]["auto"]["default"] is True
    assert capabilities["delivery_presets"]["720p_cover"]["delivery_canvases"] == [
        [1280, 720],
        [720, 1280],
    ]


def test_browser_asset_import_stores_a_verified_local_image(client: TestClient, auth: dict[str, str], settings):
    image_bytes = io.BytesIO()
    Image.new("RGB", (96, 128), (220, 210, 200)).save(image_bytes, format="PNG")
    payload = image_bytes.getvalue()
    response = client.post(
        "/v1/assets/import",
        headers={
            **auth,
            "Content-Type": "image/png",
            "X-H3-Filename": "portrait%20test.png",
        },
        content=payload,
    )

    assert response.status_code == 200
    imported = response.json()
    path = Path(imported["path"])
    assert path.is_file()
    assert path.parent == (settings.data_dir / "assets" / "imports").resolve()
    assert imported["name"] == "portrait test.png"
    assert imported["width"] == 96
    assert imported["height"] == 128
    assert imported["format"] == "PNG"

    assert client.get(f"/v1/assets/{imported['id']}/media").status_code == 401
    media = client.get(f"/v1/assets/{imported['id']}/media?token={settings.token}")
    assert media.status_code == 200
    assert media.content == payload
    assert media.headers["content-type"] == "image/png"
    assert media.headers["cache-control"] == "private, max-age=31536000, immutable"


def test_job_canvas_area_accepts_new_limit_and_rejects_larger_requests(
    client: TestClient,
    auth: dict[str, str],
):
    accepted = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(width=1920, height=1088),
    )
    assert accepted.status_code == 201

    portrait = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(width=1088, height=1920),
    )
    assert portrait.status_code == 201

    rejected = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(width=1920, height=1120),
    )
    assert rejected.status_code == 422
    assert "canvas area must not exceed 2088960 pixels" in str(rejected.json())


def test_generation_accepts_60_seconds_and_30_steps_but_rejects_higher_limits(
    client: TestClient,
    auth: dict[str, str],
):
    accepted = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(frame_count=1450, steps=30),
    )
    assert accepted.status_code == 201

    too_many_steps = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(frame_count=1450, steps=31),
    )
    assert too_many_steps.status_code == 422

    too_long = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(frame_count=1467, steps=30),
    )
    assert too_long.status_code == 422


def test_long_ref2va_reserves_a_continuation_reference_slot():
    references = [
        {"id": "picture", "kind": "picture", "path": "C:/assets/person.png", "label": "<Picture 1>"},
        *[
            {
                "id": f"video-{index}",
                "kind": "video",
                "path": f"C:/assets/motion-{index}.mp4",
                "label": f"<Video {index}>",
            }
            for index in range(1, 4)
        ],
    ]
    GenerationRequest.model_validate(_request(
        mode="ref2va",
        frame_count=481,
        acceleration_mode="comfyui_compat",
        references=references,
    ))
    with pytest.raises(ValidationError, match="reserves one video reference slot"):
        GenerationRequest.model_validate(_request(
            mode="ref2va",
            frame_count=498,
            acceleration_mode="comfyui_compat",
            references=references,
        ))


def test_fast_720p_delivery_preset_is_persisted_and_canvas_gated(client: TestClient, auth: dict[str, str]):
    accepted = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(width=544, height=960, delivery_preset="720p_cover"),
    )
    assert accepted.status_code == 201
    assert accepted.json()["request"]["width"] == 544
    assert accepted.json()["request"]["height"] == 960
    assert accepted.json()["request"]["delivery_preset"] == "720p_cover"

    rejected = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(width=704, height=1280, delivery_preset="720p_cover"),
    )
    assert rejected.status_code == 422
    assert "720p_cover requires one of these internal canvases" in str(rejected.json())


def test_prompt_compiler_is_deterministic_and_labels_assets(client: TestClient, auth: dict[str, str]):
    payload = {
        "mode": "ref2va",
        "prompt": "让人物看向镜头并自然说话",
        "assets": [
            {"id": "portrait", "kind": "picture", "description": "the portrait person"},
            {"id": "voice", "kind": "audio", "description": "the voice timing reference"},
        ],
    }
    first = client.post("/v1/prompts/compile", headers=auth, json=payload)
    second = client.post("/v1/prompts/compile", headers=auth, json=payload)
    assert first.status_code == 200
    assert first.json()["fingerprint"] == second.json()["fingerprint"]
    assert first.json()["assets"][0]["label"] == "<Picture 1>"
    assert first.json()["assets"][1]["label"] == "<Audio 1>"
    assert first.json()["compiled_prompt"].startswith("subject_definitions:")
    assert first.json()["official_prompt_skill"]["guide"] == "references/ref-en.txt"
    assert first.json()["official_prompt_skill"]["commit"] == "8d8824efaf94586c0cc9ac7ad8d0723d4d6420ea"


def test_prompt_compiler_rejects_audio_only_reference(client: TestClient, auth: dict[str, str]):
    response = client.post(
        "/v1/prompts/compile",
        headers=auth,
        json={
            "mode": "ref2va",
            "prompt": "make a video",
            "assets": [{"id": "voice", "kind": "audio"}],
        },
    )
    assert response.status_code == 422
    assert "sole" in str(response.json()["detail"])


def test_director_settings_store_secret_only_in_credentials(
    client: TestClient,
    auth: dict[str, str],
    settings,
    credential_store: MemoryCredentialStore,
):
    assert client.get("/v1/settings/director").status_code == 401
    initial = client.get("/v1/settings/director", headers=auth)
    assert initial.json() == {
        "enabled": False,
        "base_url": "",
        "model": "",
        "has_api_key": False,
    }

    invalid = client.put(
        "/v1/settings/director",
        headers=auth,
        json={
            "enabled": True,
            "base_url": "not-a-url",
            "model": "director-model",
            "api_key": "must-not-be-echoed",
        },
    )
    assert invalid.status_code == 422
    assert "must-not-be-echoed" not in invalid.text

    saved = client.put(
        "/v1/settings/director",
        headers=auth,
        json={
            "enabled": True,
            "base_url": "https://director.example/v1/",
            "model": "director-model",
            "api_key": "<TEST_API_KEY>",
        },
    )
    assert saved.status_code == 200
    assert saved.json() == {
        "enabled": True,
        "base_url": "https://director.example/v1",
        "model": "director-model",
        "has_api_key": True,
    }
    assert '"api_key":' not in saved.text
    assert "<TEST_API_KEY>" not in saved.text
    assert credential_store.password == "<TEST_API_KEY>"
    config_text = settings.director_settings_path.read_text(encoding="utf-8")
    assert "<TEST_API_KEY>" not in config_text
    assert "api_key" not in config_text

    updated = client.put(
        "/v1/settings/director",
        headers=auth,
        json={
            "enabled": True,
            "base_url": "https://director.example/v1",
            "model": "director-model-v2",
        },
    )
    assert updated.status_code == 200
    assert updated.json()["has_api_key"] is True
    assert credential_store.password == "<TEST_API_KEY>"

    deleted = client.delete("/v1/settings/director", headers=auth)
    assert deleted.status_code == 200
    assert deleted.json()["has_api_key"] is False
    assert credential_store.password is None
    assert not settings.director_settings_path.exists()


def test_director_compile_and_connection_test_use_stored_key(
    client: TestClient,
    auth: dict[str, str],
    settings,
    credential_store: MemoryCredentialStore,
    monkeypatch,
):
    calls: list[dict] = []

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "compiled remote prompt"}}]}

    class FakeAsyncClient:
        def __init__(self, *, timeout):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def post(self, url, *, headers, json):
            calls.append({"url": url, "headers": headers, "json": json, "timeout": self.timeout})
            return FakeResponse()

    monkeypatch.setattr("h3studio_backend.prompt_compiler.httpx.AsyncClient", FakeAsyncClient)
    saved = client.put(
        "/v1/settings/director",
        headers=auth,
        json={
            "enabled": True,
            "base_url": "https://director.example/v1",
            "model": "director-model",
            "api_key": "test4",
        },
    )
    assert saved.status_code == 200
    assert credential_store.password == "test4"

    compiled = client.post(
        "/v1/prompts/compile",
        headers=auth,
        json={
            "mode": "t2v",
            "prompt": "A locked-off shot of a quiet room.",
            "provider": {"type": "openai_compatible"},
        },
    )
    assert compiled.status_code == 200
    assert compiled.json()["compiler"] == "openai_compatible"
    assert compiled.json()["compiled_prompt"] == "compiled remote prompt"
    assert calls[0]["headers"]["Authorization"] == "Bearer test4"
    assert calls[0]["url"] == "https://director.example/v1/chat/completions"
    system_prompt = calls[0]["json"]["messages"][0]["content"]
    assert "--- OFFICIAL SKILL ---" in system_prompt
    assert "--- OFFICIAL MODE GUIDE (references/base-en.txt) ---" in system_prompt
    assert "Return a deterministic H3 video prompt." in system_prompt
    assert str(settings.prompt_template) not in str(calls[0]["json"])
    assert str(settings.official_prompt_skill) not in str(calls[0]["json"])

    tested = client.post("/v1/settings/director/test", headers=auth, json={})
    assert tested.status_code == 200
    assert tested.json()["ok"] is True
    assert tested.json()["model"] == "director-model"
    assert "test4" not in tested.text


def test_job_lifecycle_list_and_delete(client: TestClient, auth: dict[str, str]):
    created = client.post("/v1/jobs", headers=auth, json=_request())
    assert created.status_code == 201
    job_id = created.json()["id"]
    completed = _wait_for_status(client, auth, job_id, {"completed"})
    assert completed["progress"] == 1.0
    assert completed["output"]["metrics"]["total_seconds"] == 0.01

    jobs = client.get("/v1/jobs", headers=auth).json()
    assert any(job["id"] == job_id for job in jobs["items"])

    deleted = client.delete(f"/v1/jobs/{job_id}", headers=auth)
    assert deleted.status_code == 204
    assert client.get(f"/v1/jobs/{job_id}", headers=auth).status_code == 404


def test_job_reference_validation_and_missing_path(client: TestClient, auth: dict[str, str], tmp_path: Path):
    missing = str((tmp_path / "missing.png").resolve())
    response = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(mode="first_frame", first_frame=missing),
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "missing_input_files"

    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"not-a-real-wave")
    response = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(
            mode="ref2va",
            acceleration_mode="comfyui_compat",
            references=[{"id": "voice", "kind": "audio", "path": str(audio.resolve())}],
        ),
    )
    assert response.status_code == 422
    assert "sole" in str(response.json()["detail"])


def test_turbo_is_server_gated(client: TestClient, auth: dict[str, str]):
    response = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(performance_profile="turbo"),
    )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "turbo_not_qualified"


def test_sampling_presets_are_persisted_without_overriding_steps(
    client: TestClient,
    auth: dict[str, str],
    tmp_path: Path,
):
    standard_payload = _request()
    standard_payload["sampling_preset"] = "standard"
    standard_payload["turbo_lora_variant"] = "auto"
    standard_payload.pop("turbo_lora_strength")
    standard = client.post("/v1/jobs", headers=auth, json=standard_payload)
    assert standard.status_code == 422
    assert standard.json()["detail"]["code"] == "studio_lora_required"

    for variant, preset, strength, steps, alternate_steps in (
        ("ckpt500", "turbo_quality", 0.85, 8, 4),
        ("ckpt850_ema", "turbo_fast", 0.85, 4, 8),
        ("lightx2v_rank21", "turbo_fast", 0.75, 4, 8),
    ):
        response = client.post(
            "/v1/jobs",
            headers=auth,
            json=_request(
                sampling_preset=preset,
                turbo_lora_variant=variant,
                steps=steps,
                turbo_lora_strength=strength,
            ),
        )
        assert response.status_code == 201
        assert response.json()["request"]["sampling_preset"] == preset
        assert response.json()["request"]["turbo_lora_variant"] == variant
        assert response.json()["request"]["steps"] == steps
        assert response.json()["request"]["turbo_lora_strength"] == strength

        independent = client.post(
            "/v1/jobs",
            headers=auth,
            json=_request(
                sampling_preset=preset,
                turbo_lora_variant=variant,
                steps=alternate_steps,
                turbo_lora_strength=strength,
            ),
        )
        assert independent.status_code == 201
        assert independent.json()["request"]["sampling_preset"] == preset
        assert independent.json()["request"]["steps"] == alternate_steps
        assert independent.json()["request"]["turbo_lora_strength"] == strength

    reference_path = tmp_path / "reference.png"
    Image.new("RGB", (640, 960), (120, 130, 140)).save(reference_path)
    assert client.post(
        "/v1/projects",
        headers=auth,
        json={"id": "sampling-ref2va", "name": "Sampling Ref2VA"},
    ).status_code == 201
    imported = client.post(
        "/v1/assets/import-local",
        headers=auth,
        json={
            "source_path": str(reference_path.resolve()),
            "project_id": "sampling-ref2va",
            "kind": "picture",
        },
    )
    assert imported.status_code == 200
    reference = imported.json()
    ref2va_lightx2v = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(
            mode="ref2va",
            project_id="sampling-ref2va",
            references=[
                {
                    "id": reference["id"],
                    "kind": "picture",
                    "path": reference["path"],
                    "label": "<Picture 1>",
                }
            ],
            sampling_preset="turbo_fast",
            turbo_lora_variant="lightx2v_rank21",
            turbo_lora_strength=0.75,
            acceleration_mode="comfyui_compat",
            delivery_preset="auto",
            steps=4,
        ),
    )
    assert ref2va_lightx2v.status_code == 201
    assert ref2va_lightx2v.json()["request"]["mode"] == "ref2va"
    assert ref2va_lightx2v.json()["request"]["references"][0]["label"] == "<Picture 1>"

    invalid_ref_lora_mode = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(
            sampling_preset="turbo_fast",
            turbo_lora_variant="lightx2v_ref_rank20",
            turbo_lora_strength=0.75,
            steps=4,
        ),
    )
    assert invalid_ref_lora_mode.status_code == 422
    assert "only supports mode=ref2va" in invalid_ref_lora_mode.text

    ref2va_dedicated = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(
            mode="ref2va",
            project_id="sampling-ref2va",
            references=[
                {
                    "id": reference["id"],
                    "kind": "picture",
                    "path": reference["path"],
                    "label": "<Picture 1>",
                }
            ],
            sampling_preset="turbo_fast",
            turbo_lora_variant="lightx2v_ref_rank20",
            turbo_lora_strength=0.75,
            acceleration_mode="comfyui_compat",
            delivery_preset="auto",
            steps=4,
        ),
    )
    assert ref2va_dedicated.status_code == 201
    assert ref2va_dedicated.json()["request"]["turbo_lora_variant"] == "lightx2v_ref_rank20"

    invalid_strength = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(sampling_preset="turbo_fast", steps=4, turbo_lora_strength=1.5),
    )
    assert invalid_strength.status_code == 422

    old_fast_default = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(sampling_preset="turbo_fast", steps=4, turbo_lora_strength=1.0),
    )
    assert old_fast_default.status_code == 422
    assert "0.95" in str(old_fast_default.json()["detail"])


def test_attention_mode_defaults_and_is_persisted(client: TestClient, auth: dict[str, str]):
    default = client.post("/v1/jobs", headers=auth, json=_request())
    assert default.status_code == 201
    assert default.json()["request"]["attention_mode"] == "auto"

    for attention_mode in ("sdpa", "sage2"):
        response = client.post(
            "/v1/jobs",
            headers=auth,
            json=_request(attention_mode=attention_mode),
        )
        assert response.status_code == 201
        assert response.json()["request"]["attention_mode"] == attention_mode

    invalid = client.post(
        "/v1/jobs",
        headers=auth,
        json=_request(attention_mode="flash3"),
    )
    assert invalid.status_code == 422


def test_cancel_queued_job_and_retry(settings, auth):
    app = create_app(settings)  # Missing adapter deliberately leaves work queued.
    with TestClient(app) as client:
        created = client.post("/v1/jobs", headers=auth, json=_request()).json()
        canceled = client.post(f"/v1/jobs/{created['id']}/cancel", headers=auth)
        assert canceled.status_code == 200
        assert canceled.json()["status"] == "canceled"
        retried = client.post(f"/v1/jobs/{created['id']}/retry", headers=auth)
        assert retried.status_code == 201
        assert retried.json()["status"] == "queued"
        assert retried.json()["retry_of"] == created["id"]


def test_retry_migrates_legacy_noisy_turbo_strength(settings, auth):
    app = create_app(settings)  # Missing adapter deliberately leaves work queued.
    with TestClient(app) as client:
        created = client.post(
            "/v1/jobs",
            headers=auth,
            json=_request(sampling_preset="turbo_fast", steps=4, turbo_lora_strength=0.85),
        ).json()
        legacy_request = dict(created["request"])
        legacy_request["turbo_lora_strength"] = 1.0
        legacy_request["metadata"] = {"source": "legacy-test"}
        app.state.database.update_job_fields(
            created["id"],
            status="failed",
            request_json=json.dumps(legacy_request, ensure_ascii=False),
        )

        retried = client.post(f"/v1/jobs/{created['id']}/retry", headers=auth)
        assert retried.status_code == 201
        request = retried.json()["request"]
        assert request["turbo_lora_strength"] == 0.85
        assert request["metadata"] == {
            "source": "legacy-test",
            "migrated_turbo_lora_strength_from": 1.0,
            "migrated_turbo_lora_strength_to": 0.85,
        }


def test_websocket_uses_launch_token(client: TestClient, auth: dict[str, str]):
    with client.websocket_connect("/v1/events?token=unit-test-token") as websocket:
        connected = websocket.receive_json()
        assert connected["type"] == "session.connected"
        created = client.post("/v1/jobs", headers=auth, json=_request())
        assert created.status_code == 201
        event = websocket.receive_json()
        assert event["type"] == "job.created"


def test_event_history_replays_persisted_runtime_events(client: TestClient, auth: dict[str, str]):
    assert client.get("/v1/events/history").status_code == 401
    created = client.post("/v1/jobs", headers=auth, json=_request())
    assert created.status_code == 201
    job_id = created.json()["id"]

    response = client.get("/v1/events/history?limit=100", headers=auth)
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == len(payload["items"])
    assert payload["items"] == sorted(payload["items"], key=lambda item: item["sequence"])
    created_event = next(
        item for item in payload["items"]
        if item["job_id"] == job_id and item["type"] == "job.created"
    )

    later = client.get(
        f"/v1/events/history?after_sequence={created_event['sequence']}&limit=100",
        headers=auth,
    )
    assert later.status_code == 200
    assert all(item["sequence"] > created_event["sequence"] for item in later.json()["items"])


def test_engine_contract_mapping(settings, auth, tmp_path: Path):
    class CaptureEngine:
        def __init__(self):
            self.request = None

        def capabilities(self):
            return {"turbo_enabled": True}

        def diagnostics(self):
            return {}

        def preflight(self, request):
            self.request = request
            return {"ready": True, "issues": []}

        def generate(self, request, progress_cb=None, cancel_event=None):
            self.request = request
            progress_cb({"progress": 50, "stage": "sampling"})
            return {"status": "succeeded", "success": True, "generated_files": []}

    picture = tmp_path / "person.png"
    audio = tmp_path / "voice.wav"
    picture.write_bytes(b"image")
    audio.write_bytes(b"audio")
    engine = CaptureEngine()
    with TestClient(create_app(settings, engine=engine)) as mapped_client:
        scan = mapped_client.post(
            "/v1/model-libraries/managed/scan",
            headers=auth,
            json={"hash_mode": "sha256"},
        )
        assert scan.status_code == 200
        assert mapped_client.post(
            "/v1/projects",
            headers=auth,
            json={"id": "engine-mapping", "name": "Engine mapping"},
        ).status_code == 201
        mapped_client.app.state.database.create_asset(
            {
                "id": "person",
                "project_id": "engine-mapping",
                "kind": "picture",
                "name": picture.name,
                "storage_uri": str(picture.resolve()),
            }
        )
        mapped_client.app.state.database.create_asset(
            {
                "id": "voice",
                "project_id": "engine-mapping",
                "kind": "audio",
                "name": audio.name,
                "storage_uri": str(audio.resolve()),
            }
        )
        response = mapped_client.post(
            "/v1/jobs",
            headers=auth,
            json=_request(
                mode="ref2va",
                project_id="engine-mapping",
                seed=-1,
                performance_profile="stable",
                attention_mode="sdpa",
                acceleration_mode="comfyui_compat",
                references=[
                    {"id": "person", "kind": "picture", "path": str(picture.resolve())},
                    {"id": "voice", "kind": "audio", "path": str(audio.resolve())},
                ],
            ),
        )
        assert response.status_code == 201
        job = _wait_for_status(mapped_client, auth, response.json()["id"], {"completed"})
        assert job["request"]["seed"] >= 0
        assert job["request"]["attention_mode"] == "sdpa"
        assert job["request"]["references"][0]["label"] == "<Picture 1>"
        assert engine.request["mode"] == "reference"
        assert engine.request["profile"] == "stable"
        assert engine.request["sampling_preset"] == "turbo_fast"
        assert engine.request["attention_mode"] == "sdpa"
        assert engine.request["references"][0]["kind"] == "image"
        assert engine.request["references"][1]["label"] == "<Audio 1>"
        assert engine.request["request_id"] == job["id"]


def test_preflight_ready_false_fails_job(settings, auth):
    class RejectingEngine:
        def capabilities(self):
            return {}

        def diagnostics(self):
            return {}

        def preflight(self, request):
            return {"ready": False, "issues": [{"code": "model_missing", "message": "model missing"}]}

        def generate(self, request, progress_cb=None, cancel_event=None):
            raise AssertionError("generate must not run after a failed preflight")

    with TestClient(create_app(settings, engine=RejectingEngine())) as rejected_client:
        scan_ready_models(rejected_client, auth)
        response = rejected_client.post("/v1/jobs", headers=auth, json=_request())
        assert response.status_code == 201
        job = _wait_for_status(rejected_client, auth, response.json()["id"], {"failed"})
        assert job["error"]["code"] == "preflight_failed"


def test_completed_job_media_supports_mp4_range_streaming(settings, auth):
    payload = bytes(range(64))

    class MediaEngine:
        def capabilities(self):
            return {}

        def diagnostics(self):
            return {}

        def preflight(self, request):
            return {"ready": True, "issues": []}

        def generate(self, request, progress_cb=None, cancel_event=None):
            output = Path(request["output_dir"]) / f"{request['request_id']}.mp4"
            output.write_bytes(payload)
            return {
                "status": "succeeded",
                "success": True,
                "generated_files": [str(output)],
            }

    with TestClient(create_app(settings, engine=MediaEngine())) as media_client:
        scan_ready_models(media_client, auth)
        created = media_client.post("/v1/jobs", headers=auth, json=_request())
        assert created.status_code == 201
        job_id = created.json()["id"]
        _wait_for_status(media_client, auth, job_id, {"completed"})
        media_url = f"/v1/jobs/{job_id}/media/0?token=unit-test-token"

        full = media_client.get(media_url)
        assert full.status_code == 200
        assert full.content == payload
        assert full.headers["content-type"] == "video/mp4"
        assert full.headers["accept-ranges"] == "bytes"
        assert full.headers["cache-control"] == "private, max-age=31536000, immutable"

        partial = media_client.get(media_url, headers={"Range": "bytes=8-15"})
        assert partial.status_code == 206
        assert partial.content == payload[8:16]
        assert partial.headers["content-range"] == "bytes 8-15/64"
        assert partial.headers["content-length"] == "8"
        assert partial.headers["content-type"] == "video/mp4"


def test_grid_split_creates_nine_managed_assets(client, auth, settings, tmp_path: Path):
    source = tmp_path / "storyboard.png"
    Image.new("RGB", (302, 301), (20, 40, 60)).save(source)
    original = source.read_bytes()
    response = client.post(
        "/v1/assets/grid-split",
        headers=auth,
        json={"input_path": str(source.resolve()), "project_id": "project-1"},
    )
    assert response.status_code == 200
    tiles = response.json()["items"]
    assert len(tiles) == 9
    assert tiles[0]["suggested_label"] == "<Picture 1>"
    assert tiles[-1]["suggested_label"] == "<Picture 9>"
    assert all(Path(tile["path"]).is_file() for tile in tiles)
    assert all(str(settings.data_dir / "assets") in tile["path"] for tile in tiles)
    assert source.read_bytes() == original
