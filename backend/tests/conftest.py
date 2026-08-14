from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from h3studio_backend.app import create_app
from h3studio_backend.config import BackendSettings
from h3studio_backend.engine_adapter import TestEngine


READY_STUDIO_ARTIFACTS = (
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
)


def install_ready_studio_catalog(settings: BackendSettings) -> BackendSettings:
    payload = b"x"
    digest = hashlib.sha256(payload).hexdigest()
    manifest = settings.workspace_root / "test-model-catalog.json"
    artifacts = [
        {
            "id": artifact_id,
            "kind": "test",
            "canonical_path": f"studio-ready/{artifact_id}.bin",
            "size": len(payload),
            "sha256": digest,
            "urls": [],
        }
        for artifact_id in READY_STUDIO_ARTIFACTS
    ]
    manifest.write_text(
        json.dumps(
            {
                "manifest_version": 2,
                "product_version": "test",
                "default_pack_id": "h3-all-modes",
                "packs": [
                    {
                        "id": "h3-all-modes",
                        "version": "test",
                        "description": "Backend Studio readiness fixture",
                        "files": list(READY_STUDIO_ARTIFACTS),
                    }
                ],
                "models": artifacts,
                "auxiliary": [],
                "accelerators": [],
            }
        ),
        encoding="utf-8",
    )
    settings.model_catalog_path = manifest
    for artifact in artifacts:
        target = settings.managed_model_dir / artifact["canonical_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    return settings


def scan_ready_models(client: TestClient, auth: dict[str, str]) -> None:
    """Make the test catalog satisfy the same verified-model gate as Studio."""
    response = client.post(
        "/v1/model-libraries/managed/scan",
        headers=auth,
        json={"hash_mode": "sha256"},
    )
    assert response.status_code == 200, response.text


class MemoryCredentialStore:
    def __init__(self) -> None:
        self.password: str | None = None

    def get_password(self) -> str | None:
        return self.password

    def set_password(self, password: str) -> None:
        self.password = password

    def delete_password(self) -> None:
        self.password = None


@pytest.fixture
def settings(tmp_path: Path) -> BackendSettings:
    models = tmp_path / "models"
    models.mkdir()
    template = tmp_path / "提示词模板.md"
    template.write_text("Return a deterministic H3 video prompt.", encoding="utf-8")
    official_skill = (
        Path(__file__).resolve().parents[2]
        / "config"
        / "prompts"
        / "official"
        / "minimax-h3"
    )
    settings = BackendSettings(
        workspace_root=tmp_path,
        data_dir=tmp_path / "data",
        token="unit-test-token",
        model_roots=(models,),
        prompt_template=template,
        official_prompt_skill=official_skill,
        engine_adapter="missing_engine:create_engine",
        job_poll_seconds=0.01,
    )
    return install_ready_studio_catalog(settings)


@pytest.fixture
def credential_store() -> MemoryCredentialStore:
    return MemoryCredentialStore()


@pytest.fixture
def runninghub_credential_store() -> MemoryCredentialStore:
    return MemoryCredentialStore()


@pytest.fixture
def client(
    settings: BackendSettings,
    credential_store: MemoryCredentialStore,
    runninghub_credential_store: MemoryCredentialStore,
):
    app = create_app(
        settings,
        engine=TestEngine(),
        credential_store=credential_store,
        runninghub_credential_store=runninghub_credential_store,
    )
    with TestClient(app) as test_client:
        response = test_client.post(
            "/v1/model-libraries/managed/scan",
            headers={"Authorization": "Bearer unit-test-token"},
            json={"hash_mode": "sha256"},
        )
        assert response.status_code == 200
        yield test_client


@pytest.fixture
def auth() -> dict[str, str]:
    return {"Authorization": "Bearer unit-test-token"}
