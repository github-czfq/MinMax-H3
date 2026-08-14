from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import keyring
from keyring.errors import KeyringError


SERVICE_NAME = "MiniMax H3 Studio"
CREDENTIAL_USERNAME = "director-api"


class DirectorSettingsError(RuntimeError):
    pass


class DirectorCredentialError(DirectorSettingsError):
    pass


class CredentialStore(Protocol):
    def get_password(self) -> str | None: ...

    def set_password(self, password: str) -> None: ...

    def delete_password(self) -> None: ...


class KeyringCredentialStore:
    def get_password(self) -> str | None:
        try:
            return keyring.get_password(SERVICE_NAME, CREDENTIAL_USERNAME)
        except KeyringError as exc:
            raise DirectorCredentialError(f"Windows Credential Manager is unavailable: {exc}") from exc

    def set_password(self, password: str) -> None:
        try:
            keyring.set_password(SERVICE_NAME, CREDENTIAL_USERNAME, password)
        except KeyringError as exc:
            raise DirectorCredentialError(
                f"could not save the API key to Windows Credential Manager: {exc}"
            ) from exc

    def delete_password(self) -> None:
        try:
            keyring.delete_password(SERVICE_NAME, CREDENTIAL_USERNAME)
        except keyring.errors.PasswordDeleteError:
            return
        except KeyringError as exc:
            raise DirectorCredentialError(
                f"could not delete the API key from Windows Credential Manager: {exc}"
            ) from exc


@dataclass(frozen=True, slots=True)
class DirectorProvider:
    base_url: str
    model: str
    api_key: str
    timeout_seconds: float = 60.0


class DirectorSettingsStore:
    def __init__(self, path: Path, credentials: CredentialStore | None = None):
        self.path = Path(path)
        self.credentials = credentials or KeyringCredentialStore()

    def _read_metadata(self) -> dict[str, object]:
        if not self.path.is_file():
            return {"enabled": False, "base_url": "", "model": ""}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise DirectorSettingsError(f"director settings could not be read: {exc}") from exc
        if not isinstance(payload, dict):
            raise DirectorSettingsError("director settings must contain a JSON object")
        return {
            "enabled": bool(payload.get("enabled", False)),
            "base_url": str(payload.get("base_url", "")).strip(),
            "model": str(payload.get("model", "")).strip(),
        }

    def public(self) -> dict[str, object]:
        metadata = self._read_metadata()
        return {**metadata, "has_api_key": bool(self.credentials.get_password())}

    def save(self, *, enabled: bool, base_url: str, model: str, api_key: str | None) -> dict[str, object]:
        base_url = base_url.strip().rstrip("/")
        model = model.strip()
        previous_key = self.credentials.get_password()
        next_key = api_key.strip() if api_key is not None else previous_key
        if enabled and not (base_url and model and next_key):
            raise DirectorSettingsError("enabled director API requires base_url, model, and an API key")

        key_changed = api_key is not None and api_key.strip() != previous_key
        if key_changed:
            if api_key.strip():
                self.credentials.set_password(api_key.strip())
            else:
                self.credentials.delete_password()

        payload = {"enabled": enabled, "base_url": base_url, "model": model}
        temporary = self.path.with_suffix(f"{self.path.suffix}.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(
                json.dumps(payload, ensure_ascii=True, indent=2) + "\n",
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
            raise DirectorSettingsError(f"director settings could not be saved: {exc}") from exc
        return self.public()

    def delete(self) -> dict[str, object]:
        self.credentials.delete_password()
        try:
            self.path.unlink(missing_ok=True)
        except OSError as exc:
            raise DirectorSettingsError(f"director settings could not be deleted: {exc}") from exc
        return {"enabled": False, "base_url": "", "model": "", "has_api_key": False}

    def resolve(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
        require_enabled: bool = False,
    ) -> DirectorProvider:
        metadata = self._read_metadata()
        resolved_base_url = (base_url or str(metadata["base_url"])).strip().rstrip("/")
        resolved_model = (model or str(metadata["model"])).strip()
        resolved_api_key = (api_key or self.credentials.get_password() or "").strip()
        if require_enabled and not metadata["enabled"]:
            raise DirectorSettingsError("director API is disabled")
        if not (resolved_base_url and resolved_model and resolved_api_key):
            raise DirectorSettingsError("OpenAI-compatible compilation requires base_url, model, and an API key")
        return DirectorProvider(
            base_url=resolved_base_url,
            model=resolved_model,
            api_key=resolved_api_key,
            timeout_seconds=timeout_seconds,
        )
