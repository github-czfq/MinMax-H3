from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .schemas import GenerationMode


MAX_CUSTOM_CATALOG_BYTES = 1024 * 1024
MAX_CUSTOM_SKILL_BYTES = 512 * 1024
MAX_CUSTOM_REFERENCE_COUNT = 32
MAX_CUSTOM_REFERENCE_BYTES = 1024 * 1024
MAX_CUSTOM_ASSET_TEMPLATE_COUNT = 16
MAX_CUSTOM_ASSET_TEMPLATE_BYTES = 256 * 1024
CUSTOM_SKILL_ID = re.compile(r"[a-z0-9][a-z0-9-]*")


class CustomSkillCatalogError(ValueError):
    pass


class CustomSkillCatalog:
    def __init__(self, catalog_path: Path, workspace_root: Path):
        self.catalog_path = Path(catalog_path).expanduser().resolve()
        self.workspace_root = Path(workspace_root).expanduser().resolve()

    @staticmethod
    def _sha256(payload: bytes) -> str:
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _required_string(item: dict[str, Any], key: str) -> str:
        value = item.get(key)
        if not isinstance(value, str) or not value.strip():
            raise CustomSkillCatalogError(f"custom skill {key} must be a non-empty string")
        return value.strip()

    def _entrypoint(self, raw: str) -> Path:
        relative = Path(raw)
        if relative.is_absolute() or ".." in relative.parts:
            raise CustomSkillCatalogError("custom skill entrypoint must be workspace-relative")
        resolved = (self.workspace_root / relative).resolve()
        try:
            resolved.relative_to(self.workspace_root)
        except ValueError as exc:
            raise CustomSkillCatalogError("custom skill entrypoint escapes the workspace") from exc
        if resolved.name.casefold() != "skill.md":
            raise CustomSkillCatalogError("custom skill entrypoint must point to SKILL.md")
        return resolved

    @staticmethod
    def _references(skill_path: Path, skill_id: str) -> tuple[list[dict[str, str]], int]:
        skill_root = skill_path.parent.resolve()
        references_root = (skill_root / "references").resolve()
        if not references_root.exists():
            return [], 0
        try:
            references_root.relative_to(skill_root)
        except ValueError as exc:
            raise CustomSkillCatalogError(
                f"custom skill references escape the skill directory for {skill_id}"
            ) from exc
        if not references_root.is_dir():
            raise CustomSkillCatalogError(
                f"custom skill references path is not a directory for {skill_id}"
            )
        try:
            candidates = sorted(references_root.glob("*.md"), key=lambda path: path.name.casefold())
        except OSError as exc:
            raise CustomSkillCatalogError(
                f"custom skill references could not be listed for {skill_id}: {exc}"
            ) from exc
        if len(candidates) > MAX_CUSTOM_REFERENCE_COUNT:
            raise CustomSkillCatalogError(
                f"custom skill {skill_id} exceeds the {MAX_CUSTOM_REFERENCE_COUNT} reference limit"
            )

        references: list[dict[str, str]] = []
        total_bytes = 0
        for candidate in candidates:
            resolved = candidate.resolve()
            try:
                resolved.relative_to(references_root)
            except ValueError as exc:
                raise CustomSkillCatalogError(
                    f"custom skill reference escapes the references directory for {skill_id}"
                ) from exc
            try:
                payload = resolved.read_bytes()
                text = payload.decode("utf-8")
            except (OSError, UnicodeError) as exc:
                raise CustomSkillCatalogError(
                    f"custom skill reference is unreadable for {skill_id}: {candidate.name}"
                ) from exc
            total_bytes += len(payload)
            if total_bytes > MAX_CUSTOM_REFERENCE_BYTES:
                raise CustomSkillCatalogError(
                    f"custom skill {skill_id} references exceed the 1 MiB combined limit"
                )
            if not text.strip():
                raise CustomSkillCatalogError(
                    f"custom skill reference is empty for {skill_id}: {candidate.name}"
                )
            references.append(
                {
                    "name": candidate.name,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "text": text,
                }
            )
        return references, total_bytes

    @staticmethod
    def _asset_templates(skill_path: Path, skill_id: str) -> tuple[list[dict[str, str]], int]:
        skill_root = skill_path.parent.resolve()
        assets_root = (skill_root / "assets").resolve()
        if not assets_root.exists():
            return [], 0
        try:
            assets_root.relative_to(skill_root)
        except ValueError as exc:
            raise CustomSkillCatalogError(
                f"custom skill assets escape the skill directory for {skill_id}"
            ) from exc
        if not assets_root.is_dir():
            raise CustomSkillCatalogError(
                f"custom skill assets path is not a directory for {skill_id}"
            )
        try:
            candidates = sorted(
                assets_root.glob("*.template.yaml"),
                key=lambda path: path.name.casefold(),
            )
        except OSError as exc:
            raise CustomSkillCatalogError(
                f"custom skill asset templates could not be listed for {skill_id}: {exc}"
            ) from exc
        if len(candidates) > MAX_CUSTOM_ASSET_TEMPLATE_COUNT:
            raise CustomSkillCatalogError(
                f"custom skill {skill_id} exceeds the "
                f"{MAX_CUSTOM_ASSET_TEMPLATE_COUNT} asset template limit"
            )

        templates: list[dict[str, str]] = []
        total_bytes = 0
        for candidate in candidates:
            resolved = candidate.resolve()
            try:
                resolved.relative_to(assets_root)
            except ValueError as exc:
                raise CustomSkillCatalogError(
                    f"custom skill asset template escapes the assets directory for {skill_id}"
                ) from exc
            try:
                payload = resolved.read_bytes()
                text = payload.decode("utf-8")
            except (OSError, UnicodeError) as exc:
                raise CustomSkillCatalogError(
                    f"custom skill asset template is unreadable for {skill_id}: {candidate.name}"
                ) from exc
            total_bytes += len(payload)
            if total_bytes > MAX_CUSTOM_ASSET_TEMPLATE_BYTES:
                raise CustomSkillCatalogError(
                    f"custom skill {skill_id} asset templates exceed the 256 KiB combined limit"
                )
            if not text.strip():
                raise CustomSkillCatalogError(
                    f"custom skill asset template is empty for {skill_id}: {candidate.name}"
                )
            templates.append(
                {
                    "name": candidate.name,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "text": text,
                }
            )
        return templates, total_bytes

    def _load_payload(self) -> tuple[dict[str, Any], str] | None:
        if not self.catalog_path.exists():
            return None
        if not self.catalog_path.is_file():
            raise CustomSkillCatalogError("custom skill catalog path is not a file")
        try:
            size = self.catalog_path.stat().st_size
            if size > MAX_CUSTOM_CATALOG_BYTES:
                raise CustomSkillCatalogError("custom skill catalog exceeds the 1 MiB limit")
            raw = self.catalog_path.read_bytes()
            payload = json.loads(raw.decode("utf-8"))
        except CustomSkillCatalogError:
            raise
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise CustomSkillCatalogError(f"custom skill catalog is unreadable: {exc}") from exc
        if not isinstance(payload, dict):
            raise CustomSkillCatalogError("custom skill catalog must contain a JSON object")
        return payload, self._sha256(raw)

    def catalog(self) -> dict[str, Any]:
        loaded = self._load_payload()
        if loaded is None:
            return {
                "schema_version": 1,
                "available": False,
                "catalog_sha256": None,
                "items": [],
            }
        payload, catalog_sha256 = loaded
        items = payload.get("items")
        if payload.get("schema_version") != 1 or not isinstance(items, list):
            raise CustomSkillCatalogError("custom skill catalog metadata is invalid")

        normalized: list[dict[str, Any]] = []
        seen: set[str] = set()
        valid_modes = {mode.value for mode in GenerationMode}
        for raw_item in items:
            if not isinstance(raw_item, dict):
                raise CustomSkillCatalogError("custom skill catalog contains an invalid entry")
            skill_id = self._required_string(raw_item, "id")
            if not CUSTOM_SKILL_ID.fullmatch(skill_id) or skill_id in seen:
                raise CustomSkillCatalogError("custom skill catalog contains an invalid or duplicate id")
            seen.add(skill_id)
            title = self._required_string(raw_item, "title")
            description = self._required_string(raw_item, "description")
            category = self._required_string(raw_item, "category")
            entrypoint = self._required_string(raw_item, "entrypoint")
            allowed_modes = raw_item.get("allowed_modes")
            if not isinstance(allowed_modes, list) or not allowed_modes:
                raise CustomSkillCatalogError(
                    f"custom skill {skill_id} allowed_modes must be a non-empty list"
                )
            normalized_modes = [str(mode) for mode in allowed_modes]
            if (
                len(normalized_modes) != len(set(normalized_modes))
                or any(mode not in valid_modes for mode in normalized_modes)
            ):
                raise CustomSkillCatalogError(
                    f"custom skill {skill_id} contains invalid or duplicate allowed_modes"
                )

            skill_path = self._entrypoint(entrypoint)
            try:
                if not skill_path.is_file():
                    raise CustomSkillCatalogError(
                        f"custom skill entrypoint is missing for {skill_id}: {entrypoint}"
                    )
                if skill_path.stat().st_size > MAX_CUSTOM_SKILL_BYTES:
                    raise CustomSkillCatalogError(
                        f"custom skill {skill_id} exceeds the 512 KiB limit"
                    )
                skill_payload = skill_path.read_bytes()
                skill_text = skill_payload.decode("utf-8")
            except CustomSkillCatalogError:
                raise
            except (OSError, UnicodeError) as exc:
                raise CustomSkillCatalogError(
                    f"custom skill entrypoint is unreadable for {skill_id}: {exc}"
                ) from exc
            if not skill_text.strip():
                raise CustomSkillCatalogError(f"custom skill {skill_id} is empty")

            references, reference_bytes = self._references(skill_path, skill_id)
            asset_templates, asset_template_bytes = self._asset_templates(skill_path, skill_id)

            offline_directive = str(raw_item.get("offline_directive") or description).strip()
            normalized.append(
                {
                    "id": skill_id,
                    "title": title,
                    "description": description,
                    "category": category,
                    "entrypoint": entrypoint.replace("\\", "/"),
                    "allowed_modes": normalized_modes,
                    "offline_directive": offline_directive,
                    "skill_sha256": self._sha256(skill_payload),
                    "skill_text": skill_text,
                    "reference_files": [
                        {"name": reference["name"], "sha256": reference["sha256"]}
                        for reference in references
                    ],
                    "reference_bytes": reference_bytes,
                    "reference_texts": references,
                    "asset_template_files": [
                        {"name": template["name"], "sha256": template["sha256"]}
                        for template in asset_templates
                    ],
                    "asset_template_bytes": asset_template_bytes,
                    "asset_template_texts": asset_templates,
                }
            )
        return {
            "schema_version": 1,
            "available": True,
            "catalog_sha256": catalog_sha256,
            "items": normalized,
        }

    @staticmethod
    def _public_item(item: dict[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in item.items()
            if key not in {"skill_text", "reference_texts", "asset_template_texts"}
        }

    def public_catalog(self) -> dict[str, Any]:
        catalog = self.catalog()
        return {
            **catalog,
            "items": [self._public_item(item) for item in catalog["items"]],
        }

    def select(self, skill_id: str | None, mode: GenerationMode) -> dict[str, Any] | None:
        if skill_id is None:
            return None
        catalog = self.catalog()
        selected = next((item for item in catalog["items"] if item["id"] == skill_id), None)
        if selected is None:
            raise CustomSkillCatalogError(f"unknown custom prompt skill: {skill_id}")
        if mode.value not in selected["allowed_modes"]:
            raise CustomSkillCatalogError(
                f"custom prompt skill {skill_id} does not support mode {mode.value}"
            )
        return {**selected, "catalog_sha256": catalog["catalog_sha256"]}

    def public_item(self, item: dict[str, Any] | None) -> dict[str, Any] | None:
        return self._public_item(item) if item is not None else None
