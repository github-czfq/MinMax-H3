from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat as stat_module
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .manifest import MODEL_SPECS, SPEC_BY_KEY, TEXT_ENCODER_AUXILIARY, ModelSpec, TensorSignature
from .safetensors_header import read_safetensors_header
from .types import JsonModel


PARTIAL_SUFFIXES = (".qkdownloading", ".part", ".partial", ".tmp", ".download")
SHA256_FINGERPRINT = re.compile(r"^sha256:([0-9a-fA-F]{64})$")


def _matching_tensor(tensors: Mapping[str, dict[str, Any]], key: str) -> tuple[str, dict[str, Any]] | None:
    return next(
        ((name, value) for name, value in tensors.items() if name == key or name.endswith("." + key)),
        None,
    )


def _tensor_signature_error(
    tensors: Mapping[str, dict[str, Any]],
    signature: TensorSignature,
) -> str | None:
    match = _matching_tensor(tensors, signature.key)
    if match is None:
        return f"missing required tensor key: {signature.key}"
    name, tensor = match
    dtype = str(tensor.get("dtype") or "")
    raw_shape = tensor.get("shape")
    shape = tuple(int(value) for value in raw_shape) if isinstance(raw_shape, list) else ()
    if dtype != signature.dtype or shape != signature.shape:
        return (
            f"tensor {name} expected {signature.dtype} {list(signature.shape)}, "
            f"found {dtype or 'unknown'} {list(shape)}"
        )
    return None


@dataclass(frozen=True)
class ModelCandidate(JsonModel):
    spec_key: str
    role: str
    path: Path
    size: int
    status: str
    sha256: str | None = None
    canonical_name: str = ""
    message: str = ""
    tensor_count: int | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def compatible(self) -> bool:
        return self.status in {"verified", "size_match"}

    @property
    def verified(self) -> bool:
        return self.status == "verified"


@dataclass(frozen=True)
class AuxiliaryFile(JsonModel):
    key: str
    canonical_path: str
    path: Path | None
    expected_size: int
    status: str
    expected_sha256: str = ""
    sha256: str | None = None
    message: str = ""


@dataclass(frozen=True)
class ModelScanReport(JsonModel):
    roots: tuple[Path, ...]
    candidates: tuple[ModelCandidate, ...]
    selected: dict[str, ModelCandidate]
    auxiliary: tuple[AuxiliaryFile, ...]
    scanned_files: int
    ignored_partial_files: int
    warnings: tuple[str, ...] = ()

    def candidate_for(self, spec_key: str) -> ModelCandidate | None:
        return self.selected.get(spec_key)


@dataclass(frozen=True)
class ModelViewResult(JsonModel):
    root: Path
    linked: tuple[str, ...]
    existing: tuple[str, ...]
    skipped: tuple[str, ...]
    copied: tuple[str, ...] = ()


class _HashCache:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._loaded = False
        self._dirty = False
        self._data: dict[str, dict[str, Any]] = {}

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self.path is None or not self.path.is_file():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                self._data = payload
        except (OSError, json.JSONDecodeError):
            self._data = {}

    def get(self, path: Path) -> str | None:
        self._load()
        try:
            resolved = path.resolve()
            stat = resolved.stat()
        except OSError:
            return None

        key = str(resolved).casefold()
        record = self._data.get(key)
        if self._record_matches(stat, record):
            digest = record.get("sha256")
            return str(digest) if digest else None

        # A managed model can be a hardlink to an already verified external
        # model. Reuse that digest only after confirming both paths identify
        # the same filesystem object; size/mtime alone are not sufficient.
        for cached_key, candidate in self._data.items():
            if cached_key == key or not self._record_matches(stat, candidate):
                continue
            cached_path = candidate.get("path") or cached_key
            same_file = (
                candidate.get("device") == stat.st_dev
                and candidate.get("inode") == stat.st_ino
            )
            if not same_file:
                try:
                    same_file = os.path.samefile(resolved, cached_path)
                except OSError:
                    same_file = False
            if not same_file:
                continue
            digest = candidate.get("sha256")
            if digest:
                self._put_record(resolved, stat, str(digest))
                return str(digest)
        return None

    def put(self, path: Path, digest: str) -> None:
        self._load()
        resolved = path.resolve()
        self._put_record(resolved, resolved.stat(), digest)

    @staticmethod
    def _record_matches(stat: os.stat_result, record: Any) -> bool:
        if not (
            isinstance(record, dict)
            and record.get("size") == stat.st_size
            and record.get("mtime_ns") == stat.st_mtime_ns
        ):
            return False
        if "device" not in record and "inode" not in record:
            return True
        return record.get("device") == stat.st_dev and record.get("inode") == stat.st_ino

    def _put_record(self, path: Path, stat: os.stat_result, digest: str) -> None:
        self._data[str(path).casefold()] = {
            "path": str(path),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "device": stat.st_dev,
            "inode": stat.st_ino,
            "sha256": digest,
        }
        self._dirty = True

    def save(self) -> None:
        if self.path is None or not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._data, indent=2, sort_keys=True)
        fd, temp_name = tempfile.mkstemp(prefix=self.path.name, suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(temp_name, self.path)
            self._dirty = False
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)


def sha256_file(path: Path, progress: Callable[[int, int], None] | None = None) -> str:
    digest = hashlib.sha256()
    total = path.stat().st_size
    current = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(16 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            current += len(chunk)
            if progress is not None:
                progress(current, total)
    return digest.hexdigest()


class ModelResolver:
    """Read-only model discovery plus an optional hardlink/copy runtime view."""

    def __init__(
        self,
        roots: Sequence[Path | str],
        *,
        specs: Sequence[ModelSpec] = MODEL_SPECS,
        hash_cache_path: Path | None = None,
    ) -> None:
        self.roots = tuple(Path(root).expanduser().resolve() for root in roots)
        self.specs = tuple(specs)
        self._spec_by_key = {spec.key: spec for spec in self.specs}
        self._hash_cache = _HashCache(hash_cache_path)

    def register_verified_hashes(
        self,
        records: Iterable[Mapping[str, Any]],
    ) -> dict[str, int]:
        registered = 0
        skipped = 0
        seen_paths: set[str] = set()
        self._hash_cache._load()

        for record in records:
            if not isinstance(record, Mapping):
                skipped += 1
                continue

            raw_path = record.get("path")
            expected_size = record.get("size_bytes")
            expected_mtime_ns = record.get("modified_ns")
            fingerprint = record.get("fingerprint")
            hash_mode = record.get("hash_mode")
            fingerprint_match = (
                SHA256_FINGERPRINT.fullmatch(fingerprint)
                if isinstance(fingerprint, str)
                else None
            )
            if (
                not isinstance(raw_path, (str, os.PathLike))
                or not str(raw_path).strip()
                or not Path(raw_path).expanduser().is_absolute()
                or not isinstance(expected_size, int)
                or isinstance(expected_size, bool)
                or expected_size < 0
                or not isinstance(expected_mtime_ns, int)
                or isinstance(expected_mtime_ns, bool)
                or expected_mtime_ns < 0
                or not isinstance(hash_mode, str)
                or hash_mode.casefold() != "sha256"
                or fingerprint_match is None
                or record.get("error")
            ):
                skipped += 1
                continue

            try:
                resolved = Path(raw_path).expanduser().resolve(strict=True)
                current_stat = resolved.stat()
            except (OSError, RuntimeError, TypeError, ValueError):
                skipped += 1
                continue
            if (
                not stat_module.S_ISREG(current_stat.st_mode)
                or resolved.name.casefold().endswith(PARTIAL_SUFFIXES)
                or current_stat.st_size != expected_size
                or current_stat.st_mtime_ns != expected_mtime_ns
            ):
                skipped += 1
                continue

            path_key = str(resolved).casefold()
            if path_key in seen_paths:
                skipped += 1
                continue
            seen_paths.add(path_key)
            self._hash_cache._put_record(
                resolved,
                current_stat,
                fingerprint_match.group(1).casefold(),
            )
            registered += 1

        self._hash_cache.save()
        return {"registered": registered, "skipped": skipped}

    def scan(
        self,
        *,
        hash_policy: str = "cached",
        hash_progress: Callable[[Path, int, int], None] | None = None,
    ) -> ModelScanReport:
        if hash_policy not in {"none", "cached", "matching", "all"}:
            raise ValueError("hash_policy must be one of: none, cached, matching, all")
        names: dict[str, list[ModelSpec]] = {}
        for spec in self.specs:
            spec_names: set[str] = set()
            for name in (spec.canonical_name, *spec.aliases):
                normalized = name.casefold()
                if normalized in spec_names:
                    continue
                spec_names.add(normalized)
                names.setdefault(normalized, []).append(spec)

        discovered: list[tuple[Path, ModelSpec]] = []
        file_index: dict[str, list[Path]] = {}
        scanned_files = 0
        ignored_partial = 0
        warnings: list[str] = []
        for root in self.roots:
            if not root.is_dir():
                warnings.append(f"model root does not exist: {root}")
                continue
            for directory, _, filenames in os.walk(root):
                for filename in filenames:
                    scanned_files += 1
                    lowered = filename.casefold()
                    if lowered.endswith(PARTIAL_SUFFIXES):
                        ignored_partial += 1
                        continue
                    path = Path(directory, filename)
                    file_index.setdefault(lowered, []).append(path)
                    for spec in names.get(lowered, ()):
                        discovered.append((path, spec))

        candidates: list[ModelCandidate] = []
        for path, spec in discovered:
            try:
                size = path.stat().st_size
            except OSError as error:
                candidates.append(ModelCandidate(spec.key, spec.role, path, 0, "unreadable", canonical_name=spec.canonical_name, message=str(error)))
                continue
            accepted_hashes = spec.accepted_hashes_for_size(size)
            if not accepted_hashes:
                expected_sizes = ", ".join(str(value) for value in spec.accepted_sizes)
                candidates.append(ModelCandidate(
                    spec.key,
                    spec.role,
                    path,
                    size,
                    "size_mismatch",
                    canonical_name=spec.canonical_name,
                    message=f"expected one of [{expected_sizes}] bytes, found {size}",
                ))
                continue

            cached_digest = self._hash_cache.get(path)
            should_hash = hash_policy in {"matching", "all"}
            digest = cached_digest
            if digest is None and should_hash:
                digest = sha256_file(path, None if hash_progress is None else lambda done, total: hash_progress(path, done, total))
                self._hash_cache.put(path, digest)
            if digest is not None and digest.casefold() not in {value.casefold() for value in accepted_hashes}:
                candidates.append(ModelCandidate(
                    spec.key,
                    spec.role,
                    path,
                    size,
                    "hash_mismatch",
                    sha256=digest,
                    canonical_name=spec.canonical_name,
                    message="file size matches, but SHA256 does not match the pinned WanGP artifact",
                ))
                continue

            tensor_count = None
            metadata: dict[str, str] = {}
            try:
                header = read_safetensors_header(path)
                tensor_count = len(header.tensors)
                metadata = header.metadata
                missing_keys = [key for key in spec.required_tensor_keys if _matching_tensor(header.tensors, key) is None]
                if missing_keys:
                    candidates.append(ModelCandidate(
                        spec.key,
                        spec.role,
                        path,
                        size,
                        "tensor_mismatch",
                        sha256=digest,
                        canonical_name=spec.canonical_name,
                        message=f"missing required tensor keys: {', '.join(missing_keys)}",
                        tensor_count=tensor_count,
                        metadata=metadata,
                    ))
                    continue
                signature_errors = [
                    error
                    for signature in spec.required_tensor_signatures
                    if (error := _tensor_signature_error(header.tensors, signature)) is not None
                ]
                if signature_errors:
                    candidates.append(ModelCandidate(
                        spec.key,
                        spec.role,
                        path,
                        size,
                        "tensor_mismatch",
                        sha256=digest,
                        canonical_name=spec.canonical_name,
                        message="; ".join(signature_errors),
                        tensor_count=tensor_count,
                        metadata=metadata,
                    ))
                    continue
            except ValueError as error:
                candidates.append(ModelCandidate(
                    spec.key,
                    spec.role,
                    path,
                    size,
                    "invalid_safetensors",
                    sha256=digest,
                    canonical_name=spec.canonical_name,
                    message=str(error),
                ))
                continue
            status = "verified" if digest is not None else "size_match"
            candidates.append(ModelCandidate(
                spec.key,
                spec.role,
                path,
                size,
                status,
                sha256=digest,
                canonical_name=spec.canonical_name,
                tensor_count=tensor_count,
                metadata=metadata,
                message="SHA256 verified" if digest is not None else "size and safetensors header match; SHA256 not yet verified",
            ))

        self._hash_cache.save()

        rank = {"verified": 5, "size_match": 4, "hash_mismatch": 2, "tensor_mismatch": 2, "size_mismatch": 1, "unreadable": 0}
        selected: dict[str, ModelCandidate] = {}
        for candidate in candidates:
            current = selected.get(candidate.spec_key)
            if current is None or rank.get(candidate.status, 0) > rank.get(current.status, 0):
                selected[candidate.spec_key] = candidate

        auxiliary: list[AuxiliaryFile] = []
        for spec in TEXT_ENCODER_AUXILIARY:
            basename = Path(spec.canonical_path).name.casefold()
            expected_suffix = spec.canonical_path.replace("\\", "/").casefold()
            matches = file_index.get(basename, ())
            matching_paths = tuple(
                item for item in matches
                if item.as_posix().casefold().endswith(expected_suffix)
            )
            if not matching_paths:
                auxiliary.append(AuxiliaryFile(
                    spec.key,
                    spec.canonical_path,
                    None,
                    spec.size,
                    "missing",
                    expected_sha256=spec.sha256,
                    message="required Qwen configuration file is missing",
                ))
                continue

            evaluated: list[AuxiliaryFile] = []
            for match in matching_paths:
                try:
                    size = match.stat().st_size
                except OSError as error:
                    evaluated.append(AuxiliaryFile(
                        spec.key,
                        spec.canonical_path,
                        match,
                        spec.size,
                        "unreadable",
                        expected_sha256=spec.sha256,
                        message=str(error),
                    ))
                    continue
                if size != spec.size:
                    evaluated.append(AuxiliaryFile(
                        spec.key,
                        spec.canonical_path,
                        match,
                        spec.size,
                        "size_mismatch",
                        expected_sha256=spec.sha256,
                        message=f"expected {spec.size} bytes, found {size}",
                    ))
                    continue
                digest = self._hash_cache.get(match)
                if digest is None and hash_policy in {"matching", "all"}:
                    try:
                        digest = sha256_file(
                            match,
                            None if hash_progress is None else lambda done, total: hash_progress(match, done, total),
                        )
                        self._hash_cache.put(match, digest)
                    except OSError as error:
                        evaluated.append(AuxiliaryFile(
                            spec.key,
                            spec.canonical_path,
                            match,
                            spec.size,
                            "unreadable",
                            expected_sha256=spec.sha256,
                            message=str(error),
                        ))
                        continue
                if digest is not None and digest.casefold() != spec.sha256.casefold():
                    evaluated.append(AuxiliaryFile(
                        spec.key,
                        spec.canonical_path,
                        match,
                        spec.size,
                        "hash_mismatch",
                        expected_sha256=spec.sha256,
                        sha256=digest,
                        message="file size matches, but SHA256 does not match the pinned artifact",
                    ))
                    continue
                evaluated.append(AuxiliaryFile(
                    spec.key,
                    spec.canonical_path,
                    match,
                    spec.size,
                    "available",
                    expected_sha256=spec.sha256,
                    sha256=digest,
                    message="SHA256 verified" if digest is not None else "size matches; SHA256 not yet verified",
                ))

            rank = {
                ("available", True): 4,
                ("available", False): 3,
                ("hash_mismatch", True): 2,
                ("size_mismatch", False): 1,
                ("unreadable", False): 0,
            }
            selected_auxiliary = evaluated[0]
            for candidate in evaluated[1:]:
                candidate_rank = rank.get((candidate.status, candidate.sha256 is not None), 0)
                selected_rank = rank.get(
                    (selected_auxiliary.status, selected_auxiliary.sha256 is not None),
                    0,
                )
                if candidate_rank > selected_rank:
                    selected_auxiliary = candidate
            auxiliary.append(selected_auxiliary)

        if hash_policy in {"matching", "all"}:
            self._hash_cache.save()

        return ModelScanReport(
            roots=self.roots,
            candidates=tuple(candidates),
            selected=selected,
            auxiliary=tuple(auxiliary),
            scanned_files=scanned_files,
            ignored_partial_files=ignored_partial,
            warnings=tuple(warnings),
        )

    def prepare_runtime_view(
        self,
        report: ModelScanReport,
        destination: Path,
        *,
        required_keys: Iterable[str] | None = None,
        copy_fallback: bool = False,
    ) -> ModelViewResult:
        destination = destination.resolve()
        required = tuple(required_keys or report.selected.keys())
        linked: list[str] = []
        existing: list[str] = []
        skipped: list[str] = []
        copied: list[str] = []
        for key in required:
            candidate = report.candidate_for(key)
            if candidate is None or not candidate.verified:
                skipped.append(key)
                continue
            spec = self._spec_by_key[key]
            target = destination.joinpath(*spec.canonical_path.replace("\\", "/").split("/"))
            state = self._link_file(candidate.path, target, copy_fallback=copy_fallback)
            destination_list = linked if state == "linked" else copied if state == "copied" else existing
            destination_list.append(spec.canonical_path)
        for auxiliary in report.auxiliary:
            if auxiliary.status != "available" or auxiliary.path is None:
                continue
            target = destination.joinpath(*auxiliary.canonical_path.replace("\\", "/").split("/"))
            state = self._link_file(auxiliary.path, target, copy_fallback=copy_fallback)
            destination_list = linked if state == "linked" else copied if state == "copied" else existing
            destination_list.append(auxiliary.canonical_path)
        return ModelViewResult(destination, tuple(linked), tuple(existing), tuple(skipped), tuple(copied))

    @staticmethod
    def _link_file(source: Path, target: Path, *, copy_fallback: bool = False) -> str:
        source = source.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            try:
                if target.samefile(source):
                    return "existing"
            except OSError:
                pass
            raise FileExistsError(f"runtime model target already exists and points elsewhere: {target}")
        try:
            os.link(source, target)
        except OSError as hardlink_error:
            if not copy_fallback:
                raise OSError(
                    f"unable to create a zero-copy model link from {source} to {target}; "
                    "use the external model directory directly or explicitly copy it into the managed model library"
                ) from hardlink_error
            temporary = target.with_suffix(target.suffix + ".copying")
            try:
                shutil.copy2(source, temporary)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
            return "copied"
        return "linked"
