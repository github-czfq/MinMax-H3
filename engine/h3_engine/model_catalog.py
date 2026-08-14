from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Mapping, Sequence

from .types import JsonModel


DownloadProgress = Callable[[dict[str, Any]], None]


def _cancelled(cancel_event: Any) -> bool:
    if cancel_event is None:
        return False
    method = getattr(cancel_event, "is_set", None)
    if callable(method):
        return bool(method())
    if callable(cancel_event):
        return bool(cancel_event())
    return bool(cancel_event)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_relative_path(value: str) -> Path:
    normalized = PurePosixPath(value.replace("\\", "/"))
    if normalized.is_absolute() or any(part in {"", ".", ".."} for part in normalized.parts):
        raise ValueError(f"model manifest path must be a safe relative path: {value!r}")
    return Path(*normalized.parts)


@dataclass(frozen=True)
class CatalogArtifact(JsonModel):
    id: str
    kind: str
    canonical_path: str
    size: int
    sha256: str
    urls: tuple[str, ...]
    required_by: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    alternate_artifacts: tuple[tuple[int, str], ...] = ()
    source_repository: str | None = None
    source_revision: str | None = None
    source_model_repository: str | None = None
    source_model_revision: str | None = None
    recommended_strength: float | None = None
    supported_modes: tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "CatalogArtifact":
        raw_urls = value.get("urls") or ((value.get("url"),) if value.get("url") else ())
        canonical_path = str(value.get("canonical_path") or value.get("filename") or "")
        _safe_relative_path(canonical_path)
        sha256 = str(value.get("sha256") or "").strip().casefold()
        if len(sha256) != 64 or any(character not in "0123456789abcdef" for character in sha256):
            raise ValueError(f"invalid SHA256 for catalog artifact {value.get('id')!r}")
        alternate_artifacts: list[tuple[int, str]] = []
        for alternate in value.get("alternate_artifacts", ()):
            if isinstance(alternate, Mapping):
                alternate_size = int(alternate["size"])
                alternate_sha256 = str(alternate["sha256"]).strip().casefold()
            else:
                alternate_size = int(alternate[0])
                alternate_sha256 = str(alternate[1]).strip().casefold()
            if len(alternate_sha256) != 64 or any(
                character not in "0123456789abcdef" for character in alternate_sha256
            ):
                raise ValueError(f"invalid alternate SHA256 for catalog artifact {value.get('id')!r}")
            alternate_artifacts.append((alternate_size, alternate_sha256))
        aliases = tuple(str(item) for item in value.get("aliases", ()))
        for alias in aliases:
            _safe_relative_path(alias)
        return cls(
            id=str(value["id"]),
            kind=str(value.get("kind") or "unknown"),
            canonical_path=canonical_path,
            size=int(value["size"]),
            sha256=sha256,
            urls=tuple(str(url) for url in raw_urls if url),
            required_by=tuple(str(item) for item in value.get("required_by", ())),
            aliases=aliases,
            alternate_artifacts=tuple(alternate_artifacts),
            source_repository=(
                str(value["source_repository"]) if value.get("source_repository") else None
            ),
            source_revision=(str(value["source_revision"]) if value.get("source_revision") else None),
            source_model_repository=(
                str(value["source_model_repository"])
                if value.get("source_model_repository")
                else None
            ),
            source_model_revision=(
                str(value["source_model_revision"])
                if value.get("source_model_revision")
                else None
            ),
            recommended_strength=(
                float(value["recommended_strength"])
                if value.get("recommended_strength") is not None
                else None
            ),
            supported_modes=tuple(str(item) for item in value.get("supported_modes", ())),
        )

    @property
    def accepted_sizes(self) -> tuple[int, ...]:
        return (self.size, *(size for size, _ in self.alternate_artifacts))

    def accepted_hashes_for_size(self, size: int) -> tuple[str, ...]:
        hashes = [self.sha256] if size == self.size else []
        hashes.extend(digest for artifact_size, digest in self.alternate_artifacts if artifact_size == size)
        return tuple(hashes)


@dataclass(frozen=True)
class CatalogPack(JsonModel):
    id: str
    version: str
    description: str
    files: tuple[str, ...]


@dataclass(frozen=True)
class ArtifactState(JsonModel):
    artifact_id: str
    path: Path
    status: str
    size: int
    expected_size: int
    sha256: str | None = None
    expected_sha256: str = ""


class ModelCatalog:
    def __init__(self, manifest_path: Path, payload: Mapping[str, Any]) -> None:
        self.manifest_path = manifest_path.resolve()
        self.payload = dict(payload)
        records = (
            *payload.get("models", ()),
            *payload.get("auxiliary", ()),
            *payload.get("accelerators", ()),
        )
        self.artifacts = tuple(CatalogArtifact.from_mapping(item) for item in records)
        self.by_id = {item.id: item for item in self.artifacts}
        if len(self.by_id) != len(self.artifacts):
            raise ValueError("model manifest contains duplicate artifact ids")
        self.packs = tuple(
            CatalogPack(
                id=str(item["id"]),
                version=str(item.get("version") or ""),
                description=str(item.get("description") or ""),
                files=tuple(str(file_id) for file_id in item.get("files", ())),
            )
            for item in payload.get("packs", ())
        )
        self.default_pack_id = (
            str(payload["default_pack_id"]) if payload.get("default_pack_id") else None
        )
        for pack in self.packs:
            missing = [artifact_id for artifact_id in pack.files if artifact_id not in self.by_id]
            if missing:
                raise ValueError(f"model pack {pack.id!r} references unknown artifacts: {missing}")
        if self.default_pack_id and not any(
            pack.id == self.default_pack_id for pack in self.packs
        ):
            raise ValueError(f"unknown default model pack: {self.default_pack_id}")

    @classmethod
    def load(cls, manifest_path: Path | str) -> "ModelCatalog":
        path = Path(manifest_path).expanduser().resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("model manifest root must be an object")
        return cls(path, payload)

    def select(
        self,
        *,
        artifact_ids: Iterable[str] | None = None,
        pack_id: str | None = None,
        mode: str | None = None,
    ) -> tuple[CatalogArtifact, ...]:
        selected: set[str] = set(artifact_ids or ())
        if pack_id:
            pack = next((item for item in self.packs if item.id == pack_id), None)
            if pack is None:
                raise KeyError(f"unknown model pack: {pack_id}")
            selected.update(pack.files)
        if mode:
            selected.update(
                item.id for item in self.artifacts if "all" in item.required_by or mode in item.required_by
            )
        if not selected:
            selected.update(item.id for item in self.artifacts)
        unknown = selected.difference(self.by_id)
        if unknown:
            raise KeyError(f"unknown model artifacts: {sorted(unknown)}")
        return tuple(item for item in self.artifacts if item.id in selected)

    def summary(self) -> dict[str, Any]:
        return {
            "manifest_version": self.payload.get("manifest_version"),
            "product_version": self.payload.get("product_version"),
            "official_source": self.payload.get("official_source"),
            "runtime_source": self.payload.get("runtime_source"),
            "model_source": self.payload.get("model_source"),
            "default_pack_id": self.default_pack_id,
            "artifacts": [item.model_dump() for item in self.artifacts],
            "packs": [item.model_dump() for item in self.packs],
            "total_bytes": sum(item.size for item in self.artifacts),
        }


class ModelDownloader:
    """Range-resumable, hash-verified downloader for the pinned model catalog."""

    def __init__(
        self,
        catalog: ModelCatalog,
        destination: Path | str,
        *,
        layout: str = "flat",
        endpoint: str | None = None,
        chunk_bytes: int = 4 * 1024 * 1024,
        attempts: int = 20,
    ) -> None:
        self.catalog = catalog
        self.destination = Path(destination).expanduser().resolve()
        if layout not in {"flat", "comfyui"}:
            raise ValueError("layout must be flat or comfyui")
        self.layout = layout
        self.endpoint = (endpoint or os.getenv("HF_ENDPOINT") or "").rstrip("/")
        self.chunk_bytes = max(64 * 1024, int(chunk_bytes))
        self.attempts = max(1, int(attempts))

    def target_for(self, artifact: CatalogArtifact) -> Path:
        return self._target_for_relative(self._layout_path(artifact, artifact.canonical_path))

    def inspection_targets_for(self, artifact: CatalogArtifact) -> tuple[Path, ...]:
        paths = (artifact.canonical_path, *artifact.aliases)
        targets = [
            self._target_for_relative(self._layout_path(artifact, path))
            for path in paths
        ]
        if self.layout == "comfyui":
            targets.extend(self._target_for_relative(path) for path in paths)
        return tuple(dict.fromkeys(targets))

    def _layout_path(self, artifact: CatalogArtifact, path: str) -> str:
        if self.layout != "comfyui":
            return path
        normalized = str(path).replace("\\", "/").lstrip("/")
        first = normalized.split("/", 1)[0].casefold()
        if first in {
            "diffusion_models",
            "unet",
            "checkpoints",
            "vae",
            "loras",
            "lora",
            "text_encoders",
            "clip",
        }:
            return normalized
        kind = artifact.kind.casefold()
        if kind == "diffusion_model" or "diffusion" in kind:
            return f"diffusion_models/{normalized}"
        if kind == "vae" or kind.endswith("_vae"):
            return f"vae/{normalized}"
        if "lora" in kind:
            return f"loras/{normalized}"
        if kind.startswith("text_encoder"):
            return f"text_encoders/{normalized}"
        return normalized

    def _target_for_relative(self, path: str) -> Path:
        relative = _safe_relative_path(path)
        target = (self.destination / relative).resolve()
        try:
            target.relative_to(self.destination)
        except ValueError as error:
            raise ValueError(f"artifact escapes the model library: {path}") from error
        return target

    def inspect(self, artifact: CatalogArtifact, *, verify_hash: bool = False) -> ArtifactState:
        targets = self.inspection_targets_for(artifact)
        target = next((candidate for candidate in targets if candidate.is_file()), targets[0])
        if not target.is_file():
            return ArtifactState(artifact.id, target, "missing", 0, artifact.size, expected_sha256=artifact.sha256)
        size = target.stat().st_size
        accepted_hashes = artifact.accepted_hashes_for_size(size)
        if not accepted_hashes:
            return ArtifactState(
                artifact.id,
                target,
                "size_mismatch",
                size,
                artifact.size,
                expected_sha256=artifact.sha256,
            )
        digest = _sha256(target) if verify_hash else None
        status = "verified" if digest in accepted_hashes else "hash_mismatch" if digest else "size_match"
        return ArtifactState(
            artifact.id,
            target,
            status,
            size,
            artifact.size,
            sha256=digest,
            expected_sha256=accepted_hashes[0],
        )

    def download(
        self,
        artifact: CatalogArtifact | str,
        *,
        progress: DownloadProgress | None = None,
        cancel_event: Any = None,
    ) -> ArtifactState:
        record = self.catalog.by_id[artifact] if isinstance(artifact, str) else artifact
        target = self.target_for(record)
        state = self.inspect(record, verify_hash=True)
        if state.status == "verified":
            self._emit(progress, record, state.path, "verified", state.size, 0.0)
            return state
        if state.status != "missing":
            raise FileExistsError(f"unverified model target already exists: {target} ({state.status})")
        if not record.urls:
            raise ValueError(f"model artifact has no download URL: {record.id}")

        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".part")
        urls = tuple(self._rewrite_endpoint(url) for url in record.urls)
        last_error: BaseException | None = None
        for attempt in range(1, self.attempts + 1):
            if _cancelled(cancel_event):
                raise InterruptedError(f"model download cancelled: {record.id}")
            url = urls[(attempt - 1) % len(urls)]
            try:
                self._download_attempt(record, url, partial, progress, cancel_event, attempt)
            except InterruptedError:
                raise
            except (OSError, TimeoutError) as error:
                last_error = error

            current_size = partial.stat().st_size if partial.is_file() else 0
            if current_size > record.size:
                partial.unlink(missing_ok=True)
                last_error = RuntimeError(f"download exceeded expected size for {record.id}")
                continue
            if current_size != record.size:
                continue

            self._emit(progress, record, partial, "verifying", current_size, 0.0)
            digest = _sha256(partial)
            if digest != record.sha256:
                partial.unlink(missing_ok=True)
                raise RuntimeError(
                    f"SHA256 mismatch for {record.id}: expected {record.sha256}, found {digest}"
                )
            os.replace(partial, target)
            self._emit(progress, record, target, "verified", record.size, 0.0)
            return ArtifactState(
                record.id,
                target,
                "verified",
                record.size,
                record.size,
                sha256=digest,
                expected_sha256=record.sha256,
            )
        raise RuntimeError(
            f"download did not finish after {self.attempts} attempts: {partial}"
        ) from last_error

    def download_many(
        self,
        artifacts: Sequence[CatalogArtifact],
        *,
        progress: DownloadProgress | None = None,
        cancel_event: Any = None,
    ) -> tuple[ArtifactState, ...]:
        return tuple(
            self.download(artifact, progress=progress, cancel_event=cancel_event) for artifact in artifacts
        )

    def _download_attempt(
        self,
        artifact: CatalogArtifact,
        url: str,
        partial: Path,
        progress: DownloadProgress | None,
        cancel_event: Any,
        attempt: int,
    ) -> None:
        offset = partial.stat().st_size if partial.is_file() else 0
        if offset > artifact.size:
            partial.unlink(missing_ok=True)
            offset = 0
        headers = {"User-Agent": "H3-Studio/0.5.0-beta.1"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=headers)
        started = time.monotonic()
        with urllib.request.urlopen(request, timeout=120) as response:
            status = getattr(response, "status", None)
            if offset and status != 206:
                partial.unlink(missing_ok=True)
                return
            downloaded = offset
            mode = "ab" if offset else "wb"
            with partial.open(mode) as handle:
                while True:
                    if _cancelled(cancel_event):
                        raise InterruptedError(f"model download cancelled: {artifact.id}")
                    chunk = response.read(self.chunk_bytes)
                    if not chunk:
                        break
                    handle.write(chunk)
                    downloaded += len(chunk)
                    elapsed = max(time.monotonic() - started, 0.001)
                    self._emit(
                        progress,
                        artifact,
                        partial,
                        "downloading",
                        downloaded,
                        (downloaded - offset) / elapsed,
                        attempt=attempt,
                    )

    def _rewrite_endpoint(self, url: str) -> str:
        if self.endpoint and url.startswith("https://huggingface.co"):
            return self.endpoint + url[len("https://huggingface.co") :]
        return url

    @staticmethod
    def _emit(
        progress: DownloadProgress | None,
        artifact: CatalogArtifact,
        path: Path,
        status: str,
        downloaded: int,
        bytes_per_second: float,
        *,
        attempt: int | None = None,
    ) -> None:
        if progress is None:
            return
        progress({
            "artifact_id": artifact.id,
            "path": str(path),
            "status": status,
            "downloaded_bytes": int(downloaded),
            "total_bytes": artifact.size,
            "progress": min(1.0, downloaded / artifact.size) if artifact.size else 1.0,
            "bytes_per_second": float(bytes_per_second),
            "attempt": attempt,
        })


__all__ = [
    "ArtifactState",
    "CatalogArtifact",
    "CatalogPack",
    "ModelCatalog",
    "ModelDownloader",
]
