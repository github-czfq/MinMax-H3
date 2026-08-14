from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .custom_skills import CustomSkillCatalog, CustomSkillCatalogError
from .director_settings import DirectorProvider, DirectorSettingsError, DirectorSettingsStore
from .schemas import AssetKind, GenerationMode, LABEL_PREFIX, PromptCompileRequest


FIRST_FRAME_INSTRUCTION = (
    "For the target video, at 0.00 seconds into the target video, "
    "<Picture 1> (from [Shot 1]) is fully referenced."
)
ALIGNMENT_PREFIX = "How the reference pictures align with the target video \N{EM DASH} "
BASE_SECTION_HEADERS = (
    "integrated_multimodal_description:",
    "overall_soundscape:",
    "non_diegetic_music:",
)
REF_SECTION_HEADERS = (
    "subject_definitions:",
    "summary:",
    "retention_analysis:",
    "detailed_description:",
    "overall_soundscape:",
    "non_diegetic_music:",
)
OFFICIAL_PROMPT_COMMIT = "8d8824efaf94586c0cc9ac7ad8d0723d4d6420ea"
OFFICIAL_PROMPT_HASHES = {
    "SKILL.md": "3c0d6e13f8f608e0ec4e0ad566521ea0dc64e80d16b5f5df3dea28e0d56a0697",
    "references/base-en.txt": "088fb632fa3cbb18c9821024fb689e6f0f356f824c8f2e6b8e43a33239b137c7",
    "references/ref-en.txt": "b621067b41988c4d92be715b7a98ba48338f4076ab6041d95fcf463ea7c8ccdd",
}
STYLE_SKILLS_HASH = "9a42c3ecf34bd53f00587482cd3c387501b8d1be721b1d42cd0249f3ddcdac8b"
RemoteImageResolver = Callable[
    [str, list[str], list[dict[str, str]]],
    Awaitable[list[dict[str, Any]]],
]


class PromptCompilationError(ValueError):
    pass


@dataclass(frozen=True)
class OfficialPromptContext:
    commit: str
    guide_name: str
    source_path: Path
    skill_path: Path
    guide_path: Path
    skill_text: str
    guide_text: str
    skill_sha256: str
    guide_sha256: str

    def metadata(self) -> dict[str, str]:
        return {
            "commit": self.commit,
            "guide": self.guide_name,
            "source_path": str(self.source_path),
            "skill_path": str(self.skill_path),
            "guide_path": str(self.guide_path),
            "skill_sha256": self.skill_sha256,
            "guide_sha256": self.guide_sha256,
        }


class PromptCompiler:
    VERSION = "offline-v2-official-h3"

    def __init__(
        self,
        template_path: Path,
        director_settings: DirectorSettingsStore | None = None,
        *,
        official_skill_dir: Path | None = None,
        custom_skill_catalog: Path | None = None,
        workspace_root: Path | None = None,
    ):
        self.template_path = template_path
        self.director_settings = director_settings
        resolved_workspace = (
            Path(workspace_root).expanduser().resolve()
            if workspace_root is not None
            else Path(__file__).resolve().parents[2]
        )
        self.official_skill_dir = (
            official_skill_dir
            if official_skill_dir is not None
            else Path(__file__).resolve().parents[2]
            / "config"
            / "prompts"
            / "official"
            / "minimax-h3"
        ).resolve()
        self.custom_skill_catalog = CustomSkillCatalog(
            custom_skill_catalog
            if custom_skill_catalog is not None
            else resolved_workspace / "config" / "prompts" / "custom" / "catalog.json",
            resolved_workspace,
        )

    def _template(self) -> str:
        try:
            return self.template_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return ""

    @staticmethod
    def _required_text(path: Path, label: str) -> str:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise PromptCompilationError(f"Official MiniMax H3 {label} is unavailable: {path}") from exc
        if not text.strip():
            raise PromptCompilationError(f"Official MiniMax H3 {label} is empty: {path}")
        return text

    @staticmethod
    def _sha256(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        try:
            with path.open("rb") as handle:
                while block := handle.read(1024 * 1024):
                    digest.update(block)
        except OSError as exc:
            raise PromptCompilationError(f"Official MiniMax H3 prompt snapshot is unreadable: {path}") from exc
        return digest.hexdigest()

    def _official_context(self, mode: GenerationMode) -> OfficialPromptContext:
        source_path = self.official_skill_dir / "SOURCE.md"
        skill_path = self.official_skill_dir / "SKILL.md"
        guide_name = "references/ref-en.txt" if mode == GenerationMode.REF2VA else "references/base-en.txt"
        guide_path = self.official_skill_dir / Path(guide_name)

        source_text = self._required_text(source_path, "snapshot source manifest")
        skill_text = self._required_text(skill_path, "prompt-writing skill")
        guide_text = self._required_text(guide_path, guide_name)

        commit_match = re.search(r"Upstream commit:\s*`([0-9a-fA-F]{40})`", source_text)
        commit = commit_match.group(1).lower() if commit_match else ""
        if commit != OFFICIAL_PROMPT_COMMIT:
            raise PromptCompilationError(
                "Official MiniMax H3 prompt snapshot commit mismatch: "
                f"{commit or 'missing'} != {OFFICIAL_PROMPT_COMMIT}"
            )

        # Hash raw bytes so Windows newline translation cannot change the
        # fixed snapshot fingerprint while reading the text as UTF-8.
        skill_sha256 = self._file_sha256(skill_path)
        guide_sha256 = self._file_sha256(guide_path)
        for name, actual in (("SKILL.md", skill_sha256), (guide_name, guide_sha256)):
            expected = OFFICIAL_PROMPT_HASHES[name]
            if actual != expected:
                raise PromptCompilationError(
                    f"Official MiniMax H3 prompt snapshot hash mismatch for {name}: {actual} != {expected}"
                )

        required_headers = REF_SECTION_HEADERS if mode == GenerationMode.REF2VA else BASE_SECTION_HEADERS
        missing_headers = [header for header in required_headers if header not in guide_text]
        if missing_headers:
            raise PromptCompilationError(
                f"Official MiniMax H3 {guide_name} is missing required fields: {', '.join(missing_headers)}"
            )
        if mode != GenerationMode.REF2VA and FIRST_FRAME_INSTRUCTION not in guide_text:
            raise PromptCompilationError(
                f"Official MiniMax H3 {guide_name} is missing the fixed first-frame instruction"
            )

        return OfficialPromptContext(
            commit=commit,
            guide_name=guide_name,
            source_path=source_path,
            skill_path=skill_path,
            guide_path=guide_path,
            skill_text=skill_text,
            guide_text=guide_text,
            skill_sha256=skill_sha256,
            guide_sha256=guide_sha256,
        )

    def styles(self) -> dict[str, Any]:
        path = self.official_skill_dir / "style-skills.json"
        actual_hash = self._file_sha256(path)
        if actual_hash != STYLE_SKILLS_HASH:
            raise PromptCompilationError(
                f"Official MiniMax H3 style catalog hash mismatch: {actual_hash} != {STYLE_SKILLS_HASH}"
            )
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise PromptCompilationError(f"Official MiniMax H3 style catalog is unreadable: {path}") from exc
        source = payload.get("source") if isinstance(payload, dict) else None
        skills = payload.get("skills") if isinstance(payload, dict) else None
        if (
            payload.get("schema_version") != 1
            or not isinstance(source, dict)
            or source.get("commit") != OFFICIAL_PROMPT_COMMIT
            or not isinstance(skills, list)
        ):
            raise PromptCompilationError("Official MiniMax H3 style catalog metadata is invalid")
        seen: set[str] = set()
        normalized: list[dict[str, str]] = []
        for item in skills:
            if not isinstance(item, dict):
                raise PromptCompilationError("Official MiniMax H3 style catalog contains an invalid entry")
            style_id = str(item.get("id") or "")
            directive = str(item.get("offline_directive") or "").strip()
            if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", style_id) or style_id in seen or not directive:
                raise PromptCompilationError("Official MiniMax H3 style catalog contains an invalid or duplicate id")
            seen.add(style_id)
            normalized.append(
                {
                    "id": style_id,
                    "title": str(item.get("title") or style_id),
                    "upstream_path": str(item.get("upstream_path") or ""),
                    "sha256": str(item.get("sha256") or ""),
                    "offline_directive": directive,
                }
            )
        return {
            "schema_version": 1,
            "commit": OFFICIAL_PROMPT_COMMIT,
            "catalog_sha256": actual_hash,
            "notice": str(source.get("notice") or ""),
            "items": normalized,
        }

    def _selected_style(self, style_id: str | None) -> dict[str, str] | None:
        if style_id is None:
            return None
        catalog = self.styles()
        selected = next((item for item in catalog["items"] if item["id"] == style_id), None)
        if selected is None:
            raise PromptCompilationError(f"unknown official style skill: {style_id}")
        return selected

    def custom_skills(self) -> dict[str, Any]:
        try:
            return self.custom_skill_catalog.public_catalog()
        except CustomSkillCatalogError as exc:
            raise PromptCompilationError(str(exc)) from exc

    def _selected_custom_skill(
        self,
        skill_id: str | None,
        mode: GenerationMode,
    ) -> dict[str, Any] | None:
        try:
            return self.custom_skill_catalog.select(skill_id, mode)
        except CustomSkillCatalogError as exc:
            raise PromptCompilationError(str(exc)) from exc

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n").replace("\r", "\n")).strip()

    @staticmethod
    def _final_shot_index(prompt: str) -> int:
        shot_numbers = [int(value) for value in re.findall(r"\[Shot ([1-9][0-9]*)\]", prompt)]
        return max(shot_numbers, default=1)

    @classmethod
    def _base_core(cls, prompt: str) -> str:
        start = prompt.find(BASE_SECTION_HEADERS[0])
        if start >= 0:
            candidate = prompt[start:].strip()
            if all(header in candidate for header in BASE_SECTION_HEADERS):
                return candidate

        description = prompt if re.match(r"^\[Shot [1-9][0-9]*\]", prompt) else f"[Shot 1] {prompt}"
        return "\n\n".join(
            (
                f"integrated_multimodal_description: {description}",
                (
                    "overall_soundscape: Natural synchronized ambience and physical sounds "
                    "appropriate to the described timeline; preserve any sound or dialogue "
                    "explicitly requested in the integrated description."
                ),
                (
                    "non_diegetic_music: Use non-diegetic music only when it is explicitly "
                    "requested in the integrated description; otherwise N/A."
                ),
            )
        )

    @classmethod
    def _base_instruction(cls, request: PromptCompileRequest, prompt: str) -> str:
        if request.mode == GenerationMode.T2V:
            return ""
        if request.mode == GenerationMode.FIRST_FRAME:
            return FIRST_FRAME_INSTRUCTION

        final_shot = cls._final_shot_index(prompt)
        duration = request.frame_count / 24
        if request.mode == GenerationMode.FIRST_LAST_FRAME:
            return (
                f"{ALIGNMENT_PREFIX}Picture 1 (from Shot 1) aligns with the 0.00-second mark "
                f"of the target video; Picture 2 (from Shot {final_shot}) aligns with the "
                f"{duration:.2f}-second mark of the target video."
            )
        return (
            f"{ALIGNMENT_PREFIX}<Picture 1> (from [Shot {final_shot}]) aligns with the "
            f"{duration:.2f}-second mark of the target video."
        )

    @staticmethod
    def _labeled_assets(request: PromptCompileRequest) -> list[dict[str, str]]:
        counters = {kind: 0 for kind in AssetKind}
        labels_seen: set[str] = set()
        result: list[dict[str, str]] = []
        for asset in request.assets:
            counters[asset.kind] += 1
            expected = LABEL_PREFIX[asset.kind]
            label = asset.label or f"<{expected} {counters[asset.kind]}>"
            if not re.fullmatch(rf"<{expected} [1-9][0-9]*>", label):
                raise PromptCompilationError(f"invalid label {label!r} for {asset.kind.value}")
            if label in labels_seen:
                raise PromptCompilationError(f"duplicate reference label: {label}")
            labels_seen.add(label)
            result.append(
                {
                    "id": asset.id,
                    "kind": asset.kind.value,
                    "label": label,
                    "role": asset.role or "",
                    "description": asset.description or f"the supplied {asset.kind.value} reference",
                }
            )
        pictures = sum(item["kind"] == "picture" for item in result)
        videos = sum(item["kind"] == "video" for item in result)
        audio = sum(item["kind"] == "audio" for item in result)
        if pictures > 9 or videos > 3 or audio > 3 or len(result) > 12:
            raise PromptCompilationError("reference limits are 9 pictures, 3 videos, 3 audio clips, 12 total")
        if request.mode == GenerationMode.REF2VA and audio and not (pictures or videos):
            raise PromptCompilationError("audio cannot be the sole Ref2VA reference")
        return result

    async def compile(
        self,
        request: PromptCompileRequest,
        *,
        remote_image_resolver: RemoteImageResolver | None = None,
    ) -> dict[str, Any]:
        assets = self._labeled_assets(request)
        official = self._official_context(request.mode)
        style = self._selected_style(request.style_skill)
        custom_skill = self._selected_custom_skill(request.custom_skill_id, request.mode)
        template = self._template()
        template_hash = hashlib.sha256(template.encode("utf-8")).hexdigest() if template else None
        custom_reference_hashes = (
            ",".join(item["sha256"] for item in custom_skill["reference_files"])
            if custom_skill
            else ""
        )
        custom_asset_template_hashes = (
            ",".join(item["sha256"] for item in custom_skill["asset_template_files"])
            if custom_skill
            else ""
        )
        prompt_context_hash = self._sha256(
            "\n".join(
                (
                    official.commit,
                    official.skill_sha256,
                    official.guide_sha256,
                    STYLE_SKILLS_HASH if style else "",
                    style["id"] if style else "",
                    style["sha256"] if style else "",
                    custom_skill["catalog_sha256"] if custom_skill else "",
                    custom_skill["id"] if custom_skill else "",
                    custom_skill["skill_sha256"] if custom_skill else "",
                    custom_reference_hashes,
                    custom_asset_template_hashes,
                    template_hash or "",
                )
            )
        )
        remote_images: list[dict[str, Any]] = []
        if request.provider.type == "openai_compatible":
            provider = self._resolve_provider(request)
            if request.remote_image_asset_ids:
                if remote_image_resolver is None or not request.project_id:
                    raise PromptCompilationError("remote image resolver is unavailable")
                remote_images = await remote_image_resolver(
                    request.project_id,
                    request.remote_image_asset_ids,
                    assets,
                )
                returned_ids = [str(item.get("asset_id") or "") for item in remote_images]
                if returned_ids != request.remote_image_asset_ids:
                    raise PromptCompilationError(
                        "remote image resolver did not return every selected asset in request order"
                    )
            compiled = await self._compile_remote(
                request,
                assets,
                template,
                official,
                provider,
                style,
                custom_skill,
                remote_images,
            )
            compiler = "openai_compatible"
        else:
            compiled = self._compile_offline(request, assets, style, custom_skill)
            compiler = self.VERSION
        fingerprint_input = "\n".join(
            [
                request.mode.value,
                str(request.frame_count),
                request.prompt,
                compiled,
                prompt_context_hash,
                style["id"] if style else "",
                custom_skill["id"] if custom_skill else "",
                *(str(item.get("sha256") or "") for item in remote_images),
                *(item["label"] for item in assets),
            ]
        )
        return {
            "compiled_prompt": compiled,
            "mode": request.mode.value,
            "assets": assets,
            "compiler": compiler,
            "template_path": str(self.template_path),
            "template_sha256": template_hash,
            "official_prompt_skill": official.metadata(),
            "style_skill": style,
            "custom_skill": self.custom_skill_catalog.public_item(custom_skill),
            "remote_image_asset_ids": list(request.remote_image_asset_ids),
            "prompt_context_sha256": prompt_context_hash,
            "fingerprint": hashlib.sha256(fingerprint_input.encode("utf-8")).hexdigest(),
            "warnings": [] if template else ["Local prompt template was not found; built-in rules were used."],
        }

    def _resolve_provider(self, request: PromptCompileRequest) -> DirectorProvider:
        provider = request.provider
        if self.director_settings is None:
            if not (provider.base_url and provider.model and provider.api_key):
                raise PromptCompilationError(
                    "OpenAI-compatible compilation requires base_url, model, and an API key"
                )
            return DirectorProvider(
                base_url=provider.base_url,
                model=provider.model,
                api_key=provider.api_key,
                timeout_seconds=provider.timeout_seconds,
            )
        try:
            return self.director_settings.resolve(
                base_url=provider.base_url,
                model=provider.model,
                api_key=provider.api_key,
                timeout_seconds=provider.timeout_seconds,
                require_enabled=not any((provider.base_url, provider.model, provider.api_key)),
            )
        except DirectorSettingsError as exc:
            raise PromptCompilationError(str(exc)) from exc

    def _compile_offline(
        self,
        request: PromptCompileRequest,
        assets: list[dict[str, str]],
        style: dict[str, str] | None = None,
        custom_skill: dict[str, Any] | None = None,
    ) -> str:
        prompt = self._normalize(request.prompt)
        if style:
            prompt = f"{prompt}\nDirecting style: {style['offline_directive']}"
        if custom_skill:
            prompt = (
                f"{prompt}\nCustom directing skill ({custom_skill['id']}): "
                f"{custom_skill['offline_directive']}"
            )
        label_by_kind = {
            kind: [item["label"] for item in assets if item["kind"] == kind]
            for kind in ("picture", "video", "audio")
        }
        if request.mode != GenerationMode.REF2VA:
            core = self._base_core(prompt)
            instruction = self._base_instruction(request, core)
            return f"{instruction}\n\n{core}" if instruction else core

        definitions = []
        retention = []
        for item in assets:
            role = f" Its assigned primary role is {item['role']}." if item.get("role") else ""
            definitions.append(f"{item['label']} is {item['description']}.{role}")
            relationship = "reference" if item["kind"] == "audio" else "partially_preserved"
            retention.append(f"{item['label']}: {relationship} - used according to the requested shot.")
        visible = label_by_kind["picture"] + label_by_kind["video"]
        audible = label_by_kind["audio"]
        references = ", ".join(visible + audible)
        soundscape = (
            f"Use {', '.join(audible)} as synchronized audio references; preserve clear, unclipped stereo sound."
            if audible
            else "Use natural synchronized ambience and physical sounds appropriate to the scene."
        )
        music = (
            f"Follow the musical character of {', '.join(audible)} only where requested."
            if audible
            else "No additional non-diegetic music unless explicitly requested."
        )
        return "\n".join(
            (
                "subject_definitions:",
                *definitions,
                "summary:",
                f"[reference generation] Create the requested video using {references}.",
                "retention_analysis:",
                *retention,
                "detailed_description:",
                f"[Shot 1] {prompt}",
                "overall_soundscape:",
                soundscape,
                "non_diegetic_music:",
                music,
            )
        )

    async def _compile_remote(
        self,
        request: PromptCompileRequest,
        assets: list[dict[str, str]],
        template: str,
        official: OfficialPromptContext,
        provider: DirectorProvider,
        style: dict[str, str] | None = None,
        custom_skill: dict[str, Any] | None = None,
        remote_images: list[dict[str, Any]] | None = None,
    ) -> str:
        system_sections = [
            (
                "Rewrite the user's request into an executable MiniMax H3 video prompt. "
                "Follow the fixed official snapshot below as the authoritative format, "
                "preserve reference labels exactly, and return only the final prompt."
            ),
            f"Official snapshot commit: {official.commit}",
            f"--- OFFICIAL SKILL ---\n{official.skill_text.strip()}",
            f"--- OFFICIAL MODE GUIDE ({official.guide_name}) ---\n{official.guide_text.strip()}",
        ]
        if template:
            system_sections.append(
                "--- LOCAL DIRECTOR TEMPLATE ---\n"
                "Apply these additional local directing preferences without overriding the official format.\n"
                f"{template.strip()}"
            )
        if style:
            system_sections.append(
                "--- OFFICIAL STYLE DIRECTIVE ---\n"
                f"Style id: {style['id']}\n{style['offline_directive']}"
            )
        if custom_skill:
            system_sections.append(
                "--- CUSTOM DIRECTOR SKILL ---\n"
                "Apply this user-selected skill without overriding the official H3 format.\n"
                f"Skill id: {custom_skill['id']}\n{custom_skill['skill_text'].strip()}"
            )
            for reference in custom_skill["reference_texts"]:
                system_sections.append(
                    f"--- CUSTOM SKILL REFERENCE ({reference['name']}) ---\n"
                    f"{reference['text'].strip()}"
                )
            for template_asset in custom_skill["asset_template_texts"]:
                system_sections.append(
                    f"--- CUSTOM SKILL ASSET TEMPLATE ({template_asset['name']}) ---\n"
                    f"{template_asset['text'].strip()}"
                )
        system = "\n\n".join(system_sections)
        asset_text = "\n".join(
            f"{item['label']} ({item['kind']}; role={item['role'] or 'unspecified'}): "
            f"{item['description']}"
            for item in assets
        )
        user = (
            f"Mode: {request.mode.value}\n"
            f"Effective duration: {request.frame_count / 24:.2f} seconds at 24 fps\n"
            f"References:\n{asset_text or '(none)'}\nRequest:\n{request.prompt}"
        )
        user_content: str | list[dict[str, Any]] = user
        if remote_images:
            user_content = [
                {
                    "type": "text",
                    "text": (
                        f"{user}\n\nAnalyze the selected reference images below. "
                        "Each image is paired with its stable H3 reference label."
                    ),
                }
            ]
            for image in remote_images:
                user_content.extend(
                    (
                        {
                            "type": "text",
                            "text": f"Reference image {image['label']}.",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": image["image_url"]},
                        },
                    )
                )
        url = provider.base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"
        async with httpx.AsyncClient(timeout=provider.timeout_seconds) as client:
            response = await client.post(
                url,
                headers={"Authorization": f"Bearer {provider.api_key}"},
                json={
                    "model": provider.model,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user_content},
                    ],
                },
            )
            response.raise_for_status()
            payload = response.json()
        try:
            return str(payload["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise PromptCompilationError("provider response did not contain message content") from exc

    async def test_provider(self, provider: DirectorProvider) -> dict[str, Any]:
        url = provider.base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=provider.timeout_seconds) as client:
            response = await client.post(
                url,
                headers={"Authorization": f"Bearer {provider.api_key}"},
                json={
                    "model": provider.model,
                    "temperature": 0,
                    "messages": [{"role": "user", "content": "Reply with OK."}],
                },
            )
            response.raise_for_status()
            payload = response.json()
        try:
            str(payload["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise PromptCompilationError("provider response did not contain message content") from exc
        return {
            "ok": True,
            "model": provider.model,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }
