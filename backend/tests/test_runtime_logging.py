from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from fastapi.testclient import TestClient

from h3studio_backend.__main__ import LOG_FORMAT, _SensitiveLogFilter, _ready_message


def _request(prompt: str) -> dict[str, object]:
    return {
        "mode": "t2v",
        "prompt": prompt,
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


def _wait_for_terminal(client: TestClient, auth: dict[str, str], job_id: str) -> dict[str, object]:
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        job = client.get(f"/v1/jobs/{job_id}", headers=auth).json()
        if job["status"] in {"completed", "failed", "canceled"}:
            return job
        time.sleep(0.02)
    raise AssertionError("job did not reach a terminal state")


def _events(caplog) -> list[dict[str, object]]:
    payloads: list[dict[str, object]] = []
    for record in caplog.records:
        if not record.name.startswith("h3studio_backend"):
            continue
        try:
            payload = json.loads(record.getMessage())
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get("event"):
            payloads.append(payload)
    return payloads


def test_ready_handshake_omits_authentication_token() -> None:
    message = _ready_message(54321)
    assert message == 'H3_STUDIO_READY {"host":"127.0.0.1","port":54321}'
    assert "token" not in message.casefold()
    assert "%(asctime)s" in LOG_FORMAT
    assert "%(levelname)s" in LOG_FORMAT
    assert "%(name)s" in LOG_FORMAT


def test_log_filter_redacts_websocket_tokens_bearer_keys_and_private_paths() -> None:
    secret = "test1"
    private_root = r"E:\Private Owner\ComfyUI\models"
    record = logging.LogRecord(
        "uvicorn.error",
        logging.INFO,
        __file__,
        1,
        (
            'WebSocket /v1/events?token=%s&api_key=%s [accepted] '
            'Authorization=Bearer %s model=%s\\diffusion_models\\model.safetensors'
        ),
        (secret, secret, secret, private_root),
        None,
    )
    redaction_filter = _SensitiveLogFilter(
        secrets=(secret,),
        path_replacements=((private_root, "<model-root-1>"),),
    )

    assert redaction_filter.filter(record)
    rendered = record.getMessage()
    assert secret not in rendered
    assert private_root not in rendered
    assert "token=[REDACTED]" in rendered
    assert "api_key=[REDACTED]" in rendered
    assert "Bearer [REDACTED]" in rendered
    assert "<model-root-1>\\diffusion_models\\model.safetensors" in rendered


def test_model_scan_logs_counts_without_private_paths_or_token(
    client: TestClient,
    auth: dict[str, str],
    settings,
    tmp_path: Path,
    caplog,
) -> None:
    private_root = tmp_path / "private-owner-models"
    (private_root / "diffusion_models").mkdir(parents=True)
    (private_root / "diffusion_models" / "sample.bin").write_bytes(b"model")
    created = client.post(
        "/v1/model-libraries",
        headers=auth,
        json={"path": str(private_root), "layout": "comfyui"},
    )
    assert created.status_code == 201

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="h3studio_backend"):
        response = client.post(
            f"/v1/model-libraries/{created.json()['id']}/scan",
            headers=auth,
            json={"hash_mode": "quick"},
        )
    assert response.status_code == 200
    events = _events(caplog)
    assert [event["event"] for event in events] == ["model_scan_started", "model_scan_completed"]
    completed = events[-1]
    assert completed["root_count"] == 1
    assert completed["model_count"] == 1
    assert completed["scanned_file_count"] == 1
    rendered = "\n".join(record.getMessage() for record in caplog.records)
    assert str(private_root) not in rendered
    assert settings.token not in rendered


def test_job_logs_lifecycle_without_prompt_token_or_paths(
    client: TestClient,
    auth: dict[str, str],
    settings,
    caplog,
) -> None:
    private_prompt = "PRIVATE PROMPT MUST NEVER BE LOGGED"
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="h3studio_backend"):
        created = client.post("/v1/jobs", headers=auth, json=_request(private_prompt))
        assert created.status_code == 201
        terminal = _wait_for_terminal(client, auth, created.json()["id"])
    assert terminal["status"] == "completed"
    events = _events(caplog)
    names = {event["event"] for event in events}
    assert {"job_submitted", "job_started", "job_stage", "job_completed"} <= names
    submitted = next(event for event in events if event["event"] == "job_submitted")
    assert submitted["mode"] == "t2v"
    assert submitted["frame_count"] == 124
    assert submitted["width"] == 864
    assert submitted["height"] == 480
    rendered = "\n".join(record.getMessage() for record in caplog.records)
    assert private_prompt not in rendered
    assert settings.token not in rendered
    assert str(settings.data_dir) not in rendered
