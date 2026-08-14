from __future__ import annotations

import io
import json
import re
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from PIL import Image

from h3studio_backend.custom_skills import (
    MAX_CUSTOM_ASSET_TEMPLATE_BYTES,
    MAX_CUSTOM_ASSET_TEMPLATE_COUNT,
    CustomSkillCatalog,
    CustomSkillCatalogError,
)
from h3studio_backend.runninghub import RUNNINGHUB_UPLOAD_ENDPOINT, _is_safe_download_url


WINDOWS_ABSOLUTE_PATH = re.compile(
    r"(?i)(?:(?<![a-z0-9])[a-z]:[\\/]|\\\\[^\\/\s]+[\\/][^\\/\s]+)"
)
DATA_BASE64_URI = re.compile(r"(?i)\bdata:[^,\s]*;base64,")
BLOB_URI = re.compile(r"(?i)\bblob:")


def _structured_string_values(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
        stripped = value.strip()
        if stripped.startswith(("{", "[")):
            try:
                nested = json.loads(stripped)
            except json.JSONDecodeError:
                return
            yield from _structured_string_values(nested)
        return
    if isinstance(value, dict):
        for nested in value.values():
            yield from _structured_string_values(nested)
        return
    if isinstance(value, (list, tuple)):
        for nested in value:
            yield from _structured_string_values(nested)


def _database_string_values(path: Path) -> Iterator[str]:
    with sqlite3.connect(path) as connection:
        tables = connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        for (table_name,) in tables:
            quoted = str(table_name).replace('"', '""')
            for row in connection.execute(f'SELECT * FROM "{quoted}"'):
                for value in row:
                    yield from _structured_string_values(value)


def _config_string_values(config_dir: Path) -> Iterator[str]:
    if not config_dir.is_dir():
        return
    for path in sorted(config_dir.rglob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        yield from _structured_string_values(payload)


def _assert_safe_outbound_payload(payload: object, download_url: str) -> list[str]:
    values = list(_structured_string_values(payload))
    assert values.count(download_url) == 1
    for value in values:
        assert not WINDOWS_ABSOLUTE_PATH.search(value), value
        assert "localhost" not in value.casefold(), value
        assert not BLOB_URI.search(value), value
        assert not DATA_BASE64_URI.search(value), value
    return values


def _write_custom_catalog(settings, *, allowed_modes: list[str] | None = None) -> None:
    skill_root = settings.workspace_root / "skills" / "h3-personal-video-director"
    references = skill_root / "references"
    assets = skill_root / "assets"
    references.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)
    (skill_root / "SKILL.md").write_text(
        "---\nname: h3-personal-video-director\n---\n\nCUSTOM SKILL BODY\n",
        encoding="utf-8",
    )
    (references / "industry-playbooks.md").write_text(
        "INDUSTRY REFERENCE BODY\n",
        encoding="utf-8",
    )
    (references / "short-drama.md").write_text(
        "SHORT DRAMA REFERENCE BODY\n",
        encoding="utf-8",
    )
    for name, body in (
        ("character-bible.template.yaml", "CHARACTER BIBLE TEMPLATE BODY\n"),
        ("continuity-ledger.template.yaml", "CONTINUITY LEDGER TEMPLATE BODY\n"),
        ("creator-profile.template.yaml", "CREATOR PROFILE TEMPLATE BODY\n"),
        ("project-packet.template.yaml", "PROJECT PACKET TEMPLATE BODY\n"),
    ):
        (assets / name).write_text(body, encoding="utf-8")
    (assets / "project-packet.yaml").write_text(
        "must_not_be_injected: true\n",
        encoding="utf-8",
    )
    assert settings.custom_prompt_catalog is not None
    settings.custom_prompt_catalog.parent.mkdir(parents=True, exist_ok=True)
    settings.custom_prompt_catalog.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "items": [
                    {
                        "id": "h3-personal-video-director",
                        "title": "Personal video director",
                        "description": "Apply the user's multi-industry directing rules.",
                        "category": "director",
                        "entrypoint": "skills/h3-personal-video-director/SKILL.md",
                        "allowed_modes": allowed_modes
                        or ["t2v", "first_frame", "last_frame", "first_last_frame", "ref2va"],
                    }
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _create_project_picture(client, auth, project_id: str, name: str = "portrait.png") -> dict:
    created = client.post(
        "/v1/projects",
        headers=auth,
        json={"id": project_id, "name": project_id},
    )
    assert created.status_code == 201
    image = io.BytesIO()
    Image.new("RGB", (64, 96), (12, 34, 56)).save(image, "PNG")
    imported = client.post(
        "/v1/assets/import",
        headers={
            **auth,
            "Content-Type": "image/png",
            "X-H3-Filename": name,
            "X-H3-Project-Id": project_id,
        },
        content=image.getvalue(),
    )
    assert imported.status_code == 200
    return imported.json()


def _enable_director(client, auth) -> None:
    response = client.put(
        "/v1/settings/director",
        headers=auth,
        json={
            "enabled": True,
            "base_url": "https://aipai.example/v1",
            "model": "vision-director",
            "api_key": "test2",
        },
    )
    assert response.status_code == 200


def _enable_runninghub(client, auth) -> None:
    response = client.put(
        "/v1/settings/runninghub",
        headers=auth,
        json={"enabled": True, "api_key": "test3"},
    )
    assert response.status_code == 200


def test_runninghub_download_url_safety() -> None:
    assert _is_safe_download_url(
        "https://temporary.runninghub.example/download/signed-token?expires=123"
    )
    unsafe_urls = [
        "http://cdn.example/image.png",
        "https://user:password@cdn.example/image.png",
        "https://localhost/image.png",
        "https://assets.localhost/image.png",
        "https://127.0.0.1/image.png",
        "https://10.0.0.1/image.png",
        "https://169.254.10.20/image.png",
        "https://240.0.0.1/image.png",
        "https://0.0.0.0/image.png",
        "https://224.0.0.1/image.png",
        "https://[::1]/image.png",
        "https://[fd00::1]/image.png",
        "https://[fe80::1]/image.png",
    ]
    for url in unsafe_urls:
        assert not _is_safe_download_url(url), url


def test_custom_skill_catalog_is_independent_and_applies_offline(client, auth, settings):
    empty = client.get("/v1/prompts/custom-skills", headers=auth)
    assert empty.status_code == 200
    assert empty.json()["available"] is False
    assert empty.json()["items"] == []

    _write_custom_catalog(settings)
    catalog = client.get("/v1/prompts/custom-skills", headers=auth)
    assert catalog.status_code == 200
    item = catalog.json()["items"][0]
    assert item["id"] == "h3-personal-video-director"
    assert item["entrypoint"] == "skills/h3-personal-video-director/SKILL.md"
    assert [entry["name"] for entry in item["reference_files"]] == [
        "industry-playbooks.md",
        "short-drama.md",
    ]
    assert [entry["name"] for entry in item["asset_template_files"]] == [
        "character-bible.template.yaml",
        "continuity-ledger.template.yaml",
        "creator-profile.template.yaml",
        "project-packet.template.yaml",
    ]
    assert "skill_text" not in item
    assert "reference_texts" not in item
    assert "asset_template_texts" not in item

    compiled = client.post(
        "/v1/prompts/compile",
        headers=auth,
        json={
            "mode": "t2v",
            "prompt": "A product reveal.",
            "custom_skill_id": "h3-personal-video-director",
        },
    )
    assert compiled.status_code == 200
    payload = compiled.json()
    assert payload["custom_skill"]["id"] == "h3-personal-video-director"
    assert "Custom directing skill (h3-personal-video-director)" in payload["compiled_prompt"]
    assert payload["official_prompt_skill"]["skill_sha256"] == (
        "3c0d6e13f8f608e0ec4e0ad566521ea0dc64e80d16b5f5df3dea28e0d56a0697"
    )

    creator_profile = (
        settings.workspace_root
        / "skills"
        / "h3-personal-video-director"
        / "assets"
        / "creator-profile.template.yaml"
    )
    creator_profile.write_text("UPDATED CREATOR PROFILE TEMPLATE BODY\n", encoding="utf-8")
    updated = client.post(
        "/v1/prompts/compile",
        headers=auth,
        json={
            "mode": "t2v",
            "prompt": "A product reveal.",
            "custom_skill_id": "h3-personal-video-director",
        },
    )
    assert updated.status_code == 200
    assert updated.json()["prompt_context_sha256"] != payload["prompt_context_sha256"]
    assert updated.json()["fingerprint"] != payload["fingerprint"]


def test_custom_skill_rejects_unknown_or_disallowed_mode(client, auth, settings):
    _write_custom_catalog(settings, allowed_modes=["t2v"])
    unknown = client.post(
        "/v1/prompts/compile",
        headers=auth,
        json={"mode": "t2v", "prompt": "Scene", "custom_skill_id": "missing-skill"},
    )
    assert unknown.status_code == 422
    assert "unknown custom prompt skill" in unknown.json()["detail"]

    disallowed = client.post(
        "/v1/prompts/compile",
        headers=auth,
        json={
            "mode": "first_frame",
            "prompt": "Scene",
            "custom_skill_id": "h3-personal-video-director",
        },
    )
    assert disallowed.status_code == 422
    assert "does not support mode first_frame" in disallowed.json()["detail"]


def test_prompt_asset_roles_are_preserved_offline(client, auth):
    compiled = client.post(
        "/v1/prompts/compile",
        headers=auth,
        json={
            "mode": "ref2va",
            "prompt": "Preserve identity and cut to the rhythm.",
            "assets": [
                {"id": "picture-role", "kind": "picture", "role": "subject"},
                {"id": "video-role", "kind": "video", "role": "edit"},
                {"id": "audio-role", "kind": "audio", "role": "rhythm"},
            ],
        },
    )
    assert compiled.status_code == 200, compiled.text
    payload = compiled.json()
    assert [asset["role"] for asset in payload["assets"]] == [
        "subject",
        "edit",
        "rhythm",
    ]
    assert "assigned primary role is subject" in payload["compiled_prompt"]
    assert "assigned primary role is edit" in payload["compiled_prompt"]
    assert "assigned primary role is rhythm" in payload["compiled_prompt"]


def test_custom_skill_asset_template_guards(settings):
    _write_custom_catalog(settings)
    assert settings.custom_prompt_catalog is not None
    catalog = CustomSkillCatalog(settings.custom_prompt_catalog, settings.workspace_root)
    assets = (
        settings.workspace_root / "skills" / "h3-personal-video-director" / "assets"
    )

    invalid_utf8 = assets / "invalid.template.yaml"
    invalid_utf8.write_bytes(b"\xff")
    with pytest.raises(CustomSkillCatalogError, match="asset template is unreadable"):
        catalog.catalog()
    invalid_utf8.unlink()

    extras = []
    for index in range(MAX_CUSTOM_ASSET_TEMPLATE_COUNT - 3):
        extra = assets / f"extra-{index:02d}.template.yaml"
        extra.write_text("value: test\n", encoding="utf-8")
        extras.append(extra)
    with pytest.raises(CustomSkillCatalogError, match="asset template limit"):
        catalog.catalog()
    for extra in extras:
        extra.unlink()

    oversized = assets / "creator-profile.template.yaml"
    oversized.write_bytes(b"x" * (MAX_CUSTOM_ASSET_TEMPLATE_BYTES + 1))
    with pytest.raises(CustomSkillCatalogError, match="256 KiB combined limit"):
        catalog.catalog()


def test_runninghub_settings_store_secret_only_in_credentials(
    client,
    auth,
    settings,
    runninghub_credential_store,
):
    initial = client.get("/v1/settings/runninghub", headers=auth)
    assert initial.json() == {
        "enabled": False,
        "has_api_key": False,
        "upload_endpoint": RUNNINGHUB_UPLOAD_ENDPOINT,
    }
    missing_key = client.put(
        "/v1/settings/runninghub",
        headers=auth,
        json={"enabled": True},
    )
    assert missing_key.status_code == 422

    saved = client.put(
        "/v1/settings/runninghub",
        headers=auth,
        json={"enabled": True, "api_key": "test3"},
    )
    assert saved.status_code == 200
    assert saved.json()["has_api_key"] is True
    assert all(
        "test3" not in value
        for value in _structured_string_values(saved.json())
    )
    assert runninghub_credential_store.password == "test3"
    metadata = json.loads(settings.runninghub_settings_path.read_text(encoding="utf-8"))
    assert all(
        "test3" not in value
        for value in _structured_string_values(metadata)
    )
    assert "api_key" not in metadata

    deleted = client.delete("/v1/settings/runninghub", headers=auth)
    assert deleted.status_code == 200
    assert deleted.json()["has_api_key"] is False
    assert runninghub_credential_store.password is None


def test_runninghub_and_director_credentials_are_independent(
    client,
    auth,
    credential_store,
    runninghub_credential_store,
):
    _enable_director(client, auth)
    _enable_runninghub(client, auth)
    assert credential_store.password == "test2"
    assert runninghub_credential_store.password == "test3"

    deleted_runninghub = client.delete("/v1/settings/runninghub", headers=auth)
    assert deleted_runninghub.status_code == 200
    assert runninghub_credential_store.password is None
    assert credential_store.password == "test2"
    assert client.get("/v1/settings/director", headers=auth).json()["has_api_key"] is True

    _enable_runninghub(client, auth)
    deleted_director = client.delete("/v1/settings/director", headers=auth)
    assert deleted_director.status_code == 200
    assert credential_store.password is None
    assert runninghub_credential_store.password == "test3"
    runninghub = client.get("/v1/settings/runninghub", headers=auth).json()
    assert runninghub["enabled"] is True
    assert runninghub["has_api_key"] is True


def test_remote_images_upload_to_runninghub_and_feed_chat_completions(
    client,
    auth,
    settings,
    monkeypatch,
):
    _write_custom_catalog(settings)
    picture = _create_project_picture(client, auth, "remote-project", "private-name.png")
    _enable_director(client, auth)
    _enable_runninghub(client, auth)
    runninghub_calls: list[dict] = []
    director_calls: list[dict] = []
    download_url = "https://temporary.runninghub.example/download/signed-token"

    class UploadResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "code": 0,
                "message": "success",
                "data": {
                    "type": "image",
                    "download_url": download_url,
                    "fileName": "comfy/input/private-name.png",
                    "size": 123,
                },
            }

    class RoutedHttpClient:
        def __init__(self, *, timeout):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def post(self, url, *, headers, files=None, json=None):
            if url == RUNNINGHUB_UPLOAD_ENDPOINT:
                runninghub_calls.append({"url": url, "headers": headers, "files": files})
                return UploadResponse()
            director_calls.append({"url": url, "headers": headers, "json": json})
            return DirectorResponse()

    class DirectorResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "compiled with image analysis"}}]}

    monkeypatch.setattr("h3studio_backend.runninghub.httpx.AsyncClient", RoutedHttpClient)
    response = client.post(
        "/v1/prompts/compile",
        headers=auth,
        json={
            "mode": "ref2va",
            "project_id": "remote-project",
            "prompt": "Preserve the subject and use the audio rhythm.",
            "assets": [
                {
                    "id": picture["id"],
                    "kind": "picture",
                    "label": "<Picture 1>",
                    "role": "subject",
                    "description": "the portrait identity",
                },
                {
                    "id": "video-description-only",
                    "kind": "video",
                    "label": "<Video 1>",
                    "role": "camera",
                    "description": "camera timing only",
                },
                {
                    "id": "audio-description-only",
                    "kind": "audio",
                    "label": "<Audio 1>",
                    "role": "rhythm",
                    "description": "rhythm reference only",
                },
            ],
            "custom_skill_id": "h3-personal-video-director",
            "remote_image_asset_ids": [picture["id"]],
            "provider": {"type": "openai_compatible"},
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["compiled_prompt"] == "compiled with image analysis"
    assert result["remote_image_asset_ids"] == [picture["id"]]
    assert [asset["role"] for asset in result["assets"]] == [
        "subject",
        "camera",
        "rhythm",
    ]
    assert all(
        download_url not in value for value in _structured_string_values(result)
    )

    assert len(runninghub_calls) == 1
    upload = runninghub_calls[0]
    assert upload["url"] == RUNNINGHUB_UPLOAD_ENDPOINT
    assert upload["headers"]["Authorization"] == "Bearer test3"
    filename, uploaded_bytes, mime_type = upload["files"]["file"]
    assert filename == "prompt-image-1.jpg"
    assert filename != "private-name.png"
    assert mime_type == "image/jpeg"
    with Image.open(io.BytesIO(uploaded_bytes)) as normalized:
        assert normalized.size == (64, 96)

    assert len(director_calls) == 1
    director = director_calls[0]
    assert director["url"] == "https://aipai.example/v1/chat/completions"
    assert director["headers"]["Authorization"] == "Bearer test2"
    system = director["json"]["messages"][0]["content"]
    assert "CUSTOM SKILL BODY" in system
    assert "INDUSTRY REFERENCE BODY" in system
    assert "SHORT DRAMA REFERENCE BODY" in system
    assert "CHARACTER BIBLE TEMPLATE BODY" in system
    assert "CONTINUITY LEDGER TEMPLATE BODY" in system
    assert "CREATOR PROFILE TEMPLATE BODY" in system
    assert "PROJECT PACKET TEMPLATE BODY" in system
    assert "must_not_be_injected" not in system
    content = director["json"]["messages"][1]["content"]
    assert isinstance(content, list)
    assert content[-1] == {"type": "image_url", "image_url": {"url": download_url}}
    outbound_values = _assert_safe_outbound_payload(director["json"], download_url)
    assert any("camera timing only" in value for value in outbound_values)
    assert any("rhythm reference only" in value for value in outbound_values)
    assert any("role=subject" in value for value in outbound_values)
    assert any("role=camera" in value for value in outbound_values)
    assert any("role=rhythm" in value for value in outbound_values)
    assert all("private-name.png" not in value for value in outbound_values)

    persisted_values = [
        *_database_string_values(settings.database_path),
        *_config_string_values(settings.runninghub_settings_path.parent),
    ]
    assert all(download_url not in value for value in persisted_values)


def test_remote_image_requires_runninghub_and_matching_project(
    client,
    auth,
    monkeypatch,
):
    picture = _create_project_picture(client, auth, "project-a")
    created = client.post(
        "/v1/projects",
        headers=auth,
        json={"id": "project-b", "name": "project-b"},
    )
    assert created.status_code == 201
    _enable_director(client, auth)

    class UnexpectedUploadClient:
        def __init__(self, **kwargs):
            raise AssertionError("RunningHub HTTP must not start without enabled settings")

    monkeypatch.setattr(
        "h3studio_backend.runninghub.httpx.AsyncClient",
        UnexpectedUploadClient,
    )
    disabled = client.post(
        "/v1/prompts/compile",
        headers=auth,
        json={
            "mode": "ref2va",
            "project_id": "project-a",
            "prompt": "Analyze the picture.",
            "assets": [{"id": picture["id"], "kind": "picture"}],
            "remote_image_asset_ids": [picture["id"]],
            "provider": {"type": "openai_compatible"},
        },
    )
    assert disabled.status_code == 422
    assert "RunningHub image uploads are disabled" in disabled.json()["detail"]

    _enable_runninghub(client, auth)
    mismatch = client.post(
        "/v1/prompts/compile",
        headers=auth,
        json={
            "mode": "ref2va",
            "project_id": "project-b",
            "prompt": "Analyze the picture.",
            "assets": [{"id": picture["id"], "kind": "picture"}],
            "remote_image_asset_ids": [picture["id"]],
            "provider": {"type": "openai_compatible"},
        },
    )
    assert mismatch.status_code == 422
    assert "does not belong to project project-b" in mismatch.json()["detail"]


def test_runninghub_upload_failure_blocks_director_without_fallback(
    client,
    auth,
    monkeypatch,
):
    picture = _create_project_picture(client, auth, "upload-failure")
    _enable_director(client, auth)
    _enable_runninghub(client, auth)
    director_started = False

    class FailedUploadResponse:
        def raise_for_status(self):
            raise httpx.HTTPError("upload unavailable")

    class FailedUploadClient:
        def __init__(self, *, timeout):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def post(self, url, *, headers, files=None, json=None):
            nonlocal director_started
            if url != RUNNINGHUB_UPLOAD_ENDPOINT:
                director_started = True
                raise AssertionError("Director HTTP must not start after upload failure")
            return FailedUploadResponse()

    monkeypatch.setattr("h3studio_backend.runninghub.httpx.AsyncClient", FailedUploadClient)
    failed = client.post(
        "/v1/prompts/compile",
        headers=auth,
        json={
            "mode": "ref2va",
            "project_id": "upload-failure",
            "prompt": "Analyze the picture.",
            "assets": [{"id": picture["id"], "kind": "picture"}],
            "remote_image_asset_ids": [picture["id"]],
            "provider": {"type": "openai_compatible"},
        },
    )
    assert failed.status_code == 422
    assert "RunningHub upload failed" in failed.json()["detail"]
    assert director_started is False


def test_remote_image_selection_schema_is_explicit(client, auth):
    missing_project = client.post(
        "/v1/prompts/compile",
        headers=auth,
        json={
            "mode": "ref2va",
            "prompt": "Analyze.",
            "assets": [{"id": "picture-one", "kind": "picture"}],
            "remote_image_asset_ids": ["picture-one"],
            "provider": {"type": "openai_compatible"},
        },
    )
    assert missing_project.status_code == 422
    assert "project_id is required" in missing_project.text

    offline = client.post(
        "/v1/prompts/compile",
        headers=auth,
        json={
            "mode": "ref2va",
            "project_id": "project-one",
            "prompt": "Analyze.",
            "assets": [{"id": "picture-one", "kind": "picture"}],
            "remote_image_asset_ids": ["picture-one"],
            "provider": {"type": "offline"},
        },
    )
    assert offline.status_code == 422
    assert "OpenAI-compatible" in offline.text

    undeclared = client.post(
        "/v1/prompts/compile",
        headers=auth,
        json={
            "mode": "ref2va",
            "project_id": "project-one",
            "prompt": "Analyze.",
            "assets": [{"id": "picture-one", "kind": "picture"}],
            "remote_image_asset_ids": ["picture-two"],
            "provider": {"type": "openai_compatible"},
        },
    )
    assert undeclared.status_code == 422
    assert "must also be declared" in undeclared.text
