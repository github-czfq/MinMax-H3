from __future__ import annotations

import hashlib
import ipaddress
import io
import json
import os
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx
import keyring
from keyring.errors import KeyringError
from PIL import Image, ImageOps, UnidentifiedImageError

from .database import Database
from .storage import StorageError, StorageLayout


RUNNINGHUB_UPLOAD_ENDPOINT = "https://www.runninghub.cn/openapi/v2/media/upload/binary"
SERVICE_NAME = "MiniMax H3 Studio"
CREDENTIAL_USERNAME = "runninghub-api"
MAX_REMOTE_IMAGE_COUNT = 4
MAX_REMOTE_IMAGE_SOURCE_BYTES = 64 * 1024 * 1024
MAX_REMOTE_IMAGE_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_REMOTE_IMAGE_TOTAL_BYTES = 24 * 1024 * 1024
MAX_REMOTE_IMAGE_PIXELS = 40_000_000


def _is_safe_download_url(value: object) -> bool:
    if not isinstance(value, str) or "\\" in value:
        return False
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        parsed.port
    except ValueError:
        return False
    if (
        parsed.scheme.casefold() != "https"
        or not parsed.netloc
        or not hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        return False

    normalized_host = hostname.rstrip(".").casefold()
    if (
        not normalized_host
        or normalized_host == "localhost"
        or normalized_host.endswith(".localhost")
        or "%" in normalized_host
        or any(character.isspace() or ord(character) < 32 for character in normalized_host)
    ):
        return False
    try:
        address = ipaddress.ip_address(normalized_host)
    except ValueError:
        return True
    return not (
        address.is_loopback
        or address.is_private
        or address.is_link_local
        or address.is_reserved
        or address.is_unspecified
        or address.is_multicast
    )


class RunningHubSettingsError(RuntimeError):
    pass


class RunningHubCredentialError(RunningHubSettingsError):
    pass


class RunningHubUploadError(RunningHubSettingsError):
    pass


class CredentialStore(Protocol):
    def get_password(self) -> str | None: ...

    def set_password(self, password: str) -> None: ...

    def delete_password(self) -> None: ...


class RunningHubKeyringCredentialStore:
    def get_password(self) -> str | None:
        try:
            return keyring.get_password(SERVICE_NAME, CREDENTIAL_USERNAME)
        except KeyringError as exc:
            raise RunningHubCredentialError(
                f"Windows Credential Manager is unavailable: {exc}"
            ) from exc

    def set_password(self, password: str) -> None:
        try:
            keyring.set_password(SERVICE_NAME, CREDENTIAL_USERNAME, password)
        except KeyringError as exc:
            raise RunningHubCredentialError(
                f"could not save the RunningHub API key to Windows Credential Manager: {exc}"
            ) from exc

    def delete_password(self) -> None:
        try:
            keyring.delete_password(SERVICE_NAME, CREDENTIAL_USERNAME)
        except keyring.errors.PasswordDeleteError:
            return
        except KeyringError as exc:
            raise RunningHubCredentialError(
                f"could not delete the RunningHub API key from Windows Credential Manager: {exc}"
            ) from exc


class RunningHubSettingsStore:
    def __init__(self, path: Path, credentials: CredentialStore | None = None):
        self.path = Path(path)
        self.credentials = credentials or RunningHubKeyringCredentialStore()

    def _read_metadata(self) -> dict[str, object]:
        if not self.path.is_file():
            return {"enabled": False}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise RunningHubSettingsError(f"RunningHub settings could not be read: {exc}") from exc
        if not isinstance(payload, dict):
            raise RunningHubSettingsError("RunningHub settings must contain a JSON object")
        return {"enabled": bool(payload.get("enabled", False))}

    def public(self) -> dict[str, object]:
        metadata = self._read_metadata()
        return {
            **metadata,
            "has_api_key": bool(self.credentials.get_password()),
            "upload_endpoint": RUNNINGHUB_UPLOAD_ENDPOINT,
        }

    def save(self, *, enabled: bool, api_key: str | None) -> dict[str, object]:
        previous_key = self.credentials.get_password()
        next_key = api_key.strip() if api_key is not None else previous_key
        if enabled and not next_key:
            raise RunningHubSettingsError("enabled RunningHub uploads require an API key")

        key_changed = api_key is not None and api_key.strip() != previous_key
        if key_changed:
            if api_key.strip():
                self.credentials.set_password(api_key.strip())
            else:
                self.credentials.delete_password()

        temporary = self.path.with_suffix(f"{self.path.suffix}.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(
                json.dumps({"enabled": enabled}, ensure_ascii=True, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, self.path)
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            if key_changed:
                if previous_key:
                    self.credentials.set_password(previous_key)
                else:
                    self.credentials.delete_password()
            raise RunningHubSettingsError(f"RunningHub settings could not be saved: {exc}") from exc
        return self.public()

    def delete(self) -> dict[str, object]:
        self.credentials.delete_password()
        try:
            self.path.unlink(missing_ok=True)
        except OSError as exc:
            raise RunningHubSettingsError(f"RunningHub settings could not be deleted: {exc}") from exc
        return {
            "enabled": False,
            "has_api_key": False,
            "upload_endpoint": RUNNINGHUB_UPLOAD_ENDPOINT,
        }

    def resolve_api_key(self) -> str:
        metadata = self._read_metadata()
        if not metadata["enabled"]:
            raise RunningHubSettingsError("RunningHub image uploads are disabled")
        api_key = (self.credentials.get_password() or "").strip()
        if not api_key:
            raise RunningHubSettingsError("RunningHub image uploads require a saved API key")
        return api_key


class RunningHubImageService:
    def __init__(
        self,
        settings: RunningHubSettingsStore,
        database: Database,
        storage: StorageLayout,
    ):
        self.settings = settings
        self.database = database
        self.storage = storage

    @staticmethod
    def _safe_read(path: Path, limit: int) -> bytes:
        try:
            with path.open("rb") as handle:
                payload = handle.read(limit + 1)
        except OSError as exc:
            raise RunningHubUploadError(f"remote image could not be read: {exc}") from exc
        if len(payload) > limit:
            raise RunningHubUploadError(
                f"remote image source exceeds the {limit // (1024 * 1024)} MiB limit"
            )
        if not payload:
            raise RunningHubUploadError("remote image source is empty")
        return payload

    @staticmethod
    def _encode_image(payload: bytes, asset_id: str) -> tuple[bytes, str, str]:
        try:
            with Image.open(io.BytesIO(payload)) as source:
                width, height = source.size
                if width < 1 or height < 1 or width * height > MAX_REMOTE_IMAGE_PIXELS:
                    raise RunningHubUploadError(
                        f"remote image {asset_id} dimensions are invalid or exceed the 40 MP limit"
                    )
                source.load()
                image = ImageOps.exif_transpose(source)
                has_alpha = "A" in image.getbands() or "transparency" in image.info
                output = io.BytesIO()
                if has_alpha:
                    image.convert("RGBA").save(output, "PNG", optimize=True)
                    encoded = output.getvalue()
                    mime_type = "image/png"
                    extension = ".png"
                    if len(encoded) > MAX_REMOTE_IMAGE_UPLOAD_BYTES:
                        output = io.BytesIO()
                        image.convert("RGBA").save(output, "WEBP", quality=90, method=6)
                        encoded = output.getvalue()
                        mime_type = "image/webp"
                        extension = ".webp"
                else:
                    image.convert("RGB").save(
                        output,
                        "JPEG",
                        quality=92,
                        optimize=True,
                        progressive=True,
                    )
                    encoded = output.getvalue()
                    mime_type = "image/jpeg"
                    extension = ".jpg"
                    if len(encoded) > MAX_REMOTE_IMAGE_UPLOAD_BYTES:
                        output = io.BytesIO()
                        image.convert("RGB").save(
                            output,
                            "JPEG",
                            quality=84,
                            optimize=True,
                            progressive=True,
                        )
                        encoded = output.getvalue()
        except RunningHubUploadError:
            raise
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
            raise RunningHubUploadError(f"remote image {asset_id} is not decodable: {exc}") from exc
        if not encoded or len(encoded) > MAX_REMOTE_IMAGE_UPLOAD_BYTES:
            raise RunningHubUploadError(
                f"remote image {asset_id} exceeds the 8 MiB normalized upload limit"
            )
        return encoded, mime_type, extension

    def _prepare_assets(
        self,
        project_id: str,
        asset_ids: list[str],
        labeled_assets: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        if not asset_ids:
            return []
        if len(asset_ids) > MAX_REMOTE_IMAGE_COUNT:
            raise RunningHubUploadError(
                f"remote image analysis supports at most {MAX_REMOTE_IMAGE_COUNT} images"
            )
        labels = {item["id"]: item["label"] for item in labeled_assets if item["kind"] == "picture"}
        prepared: list[dict[str, Any]] = []
        total = 0
        for index, asset_id in enumerate(asset_ids, start=1):
            label = labels.get(asset_id)
            if label is None:
                raise RunningHubUploadError(
                    f"remote image asset {asset_id} is not a declared picture reference"
                )
            record = self.database.get_asset(asset_id)
            if record is None:
                raise RunningHubUploadError(f"remote image asset was not found: {asset_id}")
            if record.get("project_id") != project_id:
                raise RunningHubUploadError(
                    f"remote image asset does not belong to project {project_id}: {asset_id}"
                )
            if record.get("kind") != "picture":
                raise RunningHubUploadError(f"remote image asset is not a picture: {asset_id}")
            storage_uri = str(record.get("storage_uri") or "")
            if not storage_uri.startswith(("data://", "library://")):
                raise RunningHubUploadError(
                    f"remote image asset is not stored in managed project storage: {asset_id}"
                )
            try:
                path = self.storage.resolve(storage_uri)
            except StorageError as exc:
                raise RunningHubUploadError(
                    f"remote image asset storage URI is invalid: {asset_id}"
                ) from exc
            if path is None or not path.is_file():
                raise RunningHubUploadError(f"remote image asset file is missing: {asset_id}")
            try:
                if path.stat().st_size > MAX_REMOTE_IMAGE_SOURCE_BYTES:
                    raise RunningHubUploadError(
                        f"remote image source exceeds the 64 MiB limit: {asset_id}"
                    )
            except OSError as exc:
                raise RunningHubUploadError(
                    f"remote image asset file could not be inspected: {asset_id}"
                ) from exc
            source = self._safe_read(path, MAX_REMOTE_IMAGE_SOURCE_BYTES)
            expected_sha256 = str(record.get("sha256") or "").strip().casefold()
            actual_sha256 = hashlib.sha256(source).hexdigest()
            if expected_sha256 and expected_sha256 != actual_sha256:
                raise RunningHubUploadError(
                    f"remote image asset content no longer matches its database record: {asset_id}"
                )
            encoded, mime_type, extension = self._encode_image(source, asset_id)
            total += len(encoded)
            if total > MAX_REMOTE_IMAGE_TOTAL_BYTES:
                raise RunningHubUploadError("remote images exceed the 24 MiB combined upload limit")
            prepared.append(
                {
                    "asset_id": asset_id,
                    "label": label,
                    "payload": encoded,
                    "mime_type": mime_type,
                    "filename": f"prompt-image-{index}{extension}",
                    "size_bytes": len(encoded),
                    "sha256": hashlib.sha256(encoded).hexdigest(),
                }
            )
        return prepared

    async def upload_assets(
        self,
        project_id: str,
        asset_ids: list[str],
        labeled_assets: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        import asyncio

        api_key = await asyncio.to_thread(self.settings.resolve_api_key)
        prepared = await asyncio.to_thread(
            self._prepare_assets,
            project_id,
            asset_ids,
            labeled_assets,
        )
        uploaded: list[dict[str, Any]] = []
        async with httpx.AsyncClient(timeout=60.0) as client:
            for item in prepared:
                try:
                    response = await client.post(
                        RUNNINGHUB_UPLOAD_ENDPOINT,
                        headers={"Authorization": f"Bearer {api_key}"},
                        files={
                            "file": (
                                item["filename"],
                                item["payload"],
                                item["mime_type"],
                            )
                        },
                    )
                    response.raise_for_status()
                    payload = response.json()
                except (httpx.HTTPError, ValueError, json.JSONDecodeError) as exc:
                    raise RunningHubUploadError(
                        f"RunningHub upload failed for {item['label']}: {exc}"
                    ) from exc
                data = payload.get("data") if isinstance(payload, dict) else None
                download_url = data.get("download_url") if isinstance(data, dict) else None
                if (
                    not isinstance(payload, dict)
                    or payload.get("code") != 0
                    or not isinstance(data, dict)
                    or data.get("type") != "image"
                    or not _is_safe_download_url(download_url)
                ):
                    raise RunningHubUploadError(
                        f"RunningHub upload returned an invalid image result for {item['label']}"
                    )
                uploaded.append(
                    {
                        "asset_id": item["asset_id"],
                        "label": item["label"],
                        "image_url": str(download_url),
                        "mime_type": item["mime_type"],
                        "size_bytes": item["size_bytes"],
                        "sha256": item["sha256"],
                    }
                )
        return uploaded
