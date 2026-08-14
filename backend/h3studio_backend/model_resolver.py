from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

from .database import utc_now
from .model_libraries import is_reparse_point, is_within_root, normalize_absolute_path, path_identity


MODEL_SUFFIXES = {".safetensors", ".gguf", ".bin", ".pt", ".pth", ".ckpt"}
PARTIAL_SUFFIXES = {".qkdownloading", ".part", ".partial", ".tmp"}
QWEN_AUXILIARY_NAMES = frozenset(
    {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "vocab.json",
    }
)
FILE_IDENTITY_METADATA_KEY = "file_identity"
QUICK_HASH_CHUNK = 4 * 1024 * 1024
FULL_HASH_CHUNK = 16 * 1024 * 1024
MAX_HASH_WORKERS = 8
TENSOR_SAMPLE_LIMIT = 32
UNSUPPORTED_DIRECT_QUANTIZATION_FORMATS = frozenset({"asym_w4a8_int8"})
TensorSpec = tuple[str, tuple[int, ...]]


def _matches_suffix(name: str, suffix: str) -> bool:
    return name == suffix or name.endswith(f".{suffix}")


def _find_tensor(tensors: dict[str, TensorSpec], suffix: str) -> TensorSpec | None:
    for name, spec in tensors.items():
        if _matches_suffix(name, suffix):
            return spec
    return None


def _quantization_summary(metadata: Any) -> dict[str, Any] | None:
    if not isinstance(metadata, dict):
        return None
    raw = metadata.get("_quantization_metadata")
    if isinstance(raw, str):
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
    elif isinstance(raw, dict):
        payload = raw
    else:
        return None
    layers = payload.get("layers")
    if not isinstance(layers, dict):
        return None
    formats = sorted(
        {
            str(config.get("format")).strip().casefold()
            for config in layers.values()
            if isinstance(config, dict) and config.get("format")
        }
    )
    if not formats:
        return None
    unsupported = sorted(set(formats).intersection(UNSUPPORTED_DIRECT_QUANTIZATION_FORMATS))
    summary: dict[str, Any] = {
        "formats": formats,
        "layer_count": len(layers),
        "runtime_supported": not unsupported,
        "unsupported_formats": unsupported,
    }
    if unsupported:
        summary["reason"] = (
            "The direct WanGP/MMGP runtime has no W4A8 weight loader or offload handler. "
            "This experimental ComfyUI format is detected but cannot be selected for generation."
        )
    return summary


def _projection_shape(shape: tuple[int, ...], channels: int) -> bool:
    return (
        2 <= len(shape) <= 4
        and shape[0] == channels
        and shape[1] == channels
        and all(size == 1 for size in shape[2:])
    )


def _detect_h3_vae(tensors: dict[str, TensorSpec]) -> dict[str, Any] | None:
    if not tensors:
        return None

    video_score = 0
    video_evidence: list[str] = []

    post_quant = _find_tensor(tensors, "post_quant_conv.weight")
    if post_quant and len(post_quant[1]) == 5 and post_quant[1] == (24, 24, 1, 1, 1):
        video_score += 5
        video_evidence.append("post_quant_conv.weight=[24,24,1,1,1]")

    quant = _find_tensor(tensors, "quant_conv.weight")
    if quant and len(quant[1]) == 5 and quant[1] == (48, 48, 1, 1, 1):
        video_score += 4
        video_evidence.append("quant_conv.weight=[48,48,1,1,1]")

    latents_mean = _find_tensor(tensors, "latents_mean")
    latents_std = _find_tensor(tensors, "latents_std")
    if latents_mean and latents_std and latents_mean[1] == (24,) and latents_std[1] == (24,):
        video_score += 2
        video_evidence.append("latents_mean/std=[24]")

    has_conv3d = any(len(shape) == 5 for _, shape in tensors.values())
    if has_conv3d:
        video_score += 1
        video_evidence.append("Conv3D weight rank=5")

    audio_score = 0
    audio_evidence: list[str] = []

    mean_proj = _find_tensor(tensors, "mean_proj.weight")
    if mean_proj and _projection_shape(mean_proj[1], 32):
        audio_score += 3
        audio_evidence.append("mean_proj.weight latent_channels=32")

    logs_proj = _find_tensor(tensors, "logs_proj.weight")
    if logs_proj and _projection_shape(logs_proj[1], 32):
        audio_score += 3
        audio_evidence.append("logs_proj.weight latent_channels=32")

    dec_in_proj = _find_tensor(tensors, "dec_in_proj.weight")
    if (
        dec_in_proj
        and 2 <= len(dec_in_proj[1]) <= 4
        and dec_in_proj[1][1] == 32
        and all(size == 1 for size in dec_in_proj[1][2:])
    ):
        audio_score += 2
        audio_evidence.append("dec_in_proj.weight input_channels=32")

    pre_block_proj = _find_tensor(tensors, "pre_block.proj.weight")
    if pre_block_proj and len(pre_block_proj[1]) == 2 and pre_block_proj[1][0] == 32:
        audio_score += 1
        audio_evidence.append("pre_block.proj.weight 2D output_channels=32")

    if video_score >= 5 and video_score > audio_score:
        return {
            "role": "vae_video",
            "family": "h3_video_vae",
            "latent_channels": 24,
            "dimensionality": "3D",
            "source": "tensor_structure",
            "evidence": video_evidence,
        }
    if audio_score >= 3 and audio_score > video_score:
        return {
            "role": "vae_audio",
            "family": "h3_audio_vae",
            "latent_channels": 32,
            "dimensionality": "2D",
            "source": "tensor_structure",
            "evidence": audio_evidence,
        }
    return None


def _classify(path: Path, tensors: dict[str, TensorSpec] | None = None) -> tuple[str, str]:
    structure = _detect_h3_vae(tensors or {})
    if structure:
        return str(structure["role"]), str(structure["family"])

    lowered = str(path).lower()
    name = path.name.lower()
    if "ref2va" in name:
        return "dit", "ref2va"
    if "fl2va" in name:
        return "dit", "fl2va"
    if "qwen" in name or "text_encoder" in lowered or "text_encoders" in lowered:
        return "text_encoder", "qwen"
    if (
        "lora" in name
        or f"{os.sep}lora{os.sep}" in lowered
        or f"{os.sep}loras{os.sep}" in lowered
    ):
        family = "minimax_h3_turbo" if any(
            marker in name for marker in ("minimax_h3", "lightx2v", "turbo")
        ) else "unknown"
        return "turbo_lora" if family != "unknown" else "lora", family
    if "audio" in name and "vae" in name:
        return "vae_audio", "h3_audio_vae"
    if "vae" in name or f"{os.sep}vae{os.sep}" in lowered:
        return "vae_video", "h3_video_vae"
    if "diffusion_models" in lowered:
        return "dit", "unknown"
    return "unknown", "unknown"


def _is_qwen_auxiliary(path: Path) -> bool:
    return (
        path.name.casefold() in QWEN_AUXILIARY_NAMES
        and path.parent.name.casefold() == "qwen3-vl-32b-instruct"
    )


def _file_identity(stat: os.stat_result) -> dict[str, int]:
    return {
        "device": int(stat.st_dev),
        "inode": int(stat.st_ino),
        "changed_ns": int(stat.st_ctime_ns),
    }


def cached_model_record_matches_file(
    cached_record: dict[str, Any] | None,
    stat: os.stat_result,
) -> bool:
    if cached_record is None:
        return False
    cached_metadata = cached_record.get("metadata")
    cached_identity = (
        cached_metadata.get(FILE_IDENTITY_METADATA_KEY)
        if isinstance(cached_metadata, dict)
        else None
    )
    if not isinstance(cached_identity, dict):
        return False
    try:
        identity_matches = all(
            int(cached_identity.get(key, -1)) == value
            for key, value in _file_identity(stat).items()
        )
    except (TypeError, ValueError):
        return False
    return (
        int(cached_record.get("size_bytes") or -1) == stat.st_size
        and int(cached_record.get("modified_ns") or -1) == stat.st_mtime_ns
        and identity_matches
    )


def _qwen_auxiliary_metadata(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"invalid Qwen auxiliary JSON object: {path.name}")
    if path.name.casefold() == "config.json":
        model_type = payload.get("model_type")
        if not isinstance(model_type, str) or "qwen3" not in model_type.casefold():
            raise ValueError("invalid Qwen config.json: expected a Qwen3 model_type")
    return {
        "format": "json",
        "json_type": path.name.casefold(),
        "top_level_keys": sorted(str(key) for key in payload)[:TENSOR_SAMPLE_LIMIT],
    }


def _quick_hash(path: Path, size: int, modified_ns: int) -> str:
    digest = hashlib.sha256()
    digest.update(f"{size}:{modified_ns}:".encode("ascii"))
    with path.open("rb") as handle:
        digest.update(handle.read(QUICK_HASH_CHUNK))
        if size > QUICK_HASH_CHUNK:
            handle.seek(max(0, size - QUICK_HASH_CHUNK))
            digest.update(handle.read(QUICK_HASH_CHUNK))
    return f"quick:{digest.hexdigest()}"


def _full_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(FULL_HASH_CHUNK):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _checked_full_hash(
    path: Path,
    expected_size: int,
    expected_mtime_ns: int,
    expected_identity: dict[str, int],
) -> tuple[str | None, str | None]:
    try:
        fingerprint = _full_hash(path)
        stat = path.stat()
        if (
            stat.st_size != expected_size
            or stat.st_mtime_ns != expected_mtime_ns
            or _file_identity(stat) != expected_identity
        ):
            raise OSError("model changed during SHA256 verification")
        return fingerprint, None
    except OSError as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _catalog_hash_candidates(path: Path | None) -> dict[str, frozenset[int]] | None:
    if path is None or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return None
        records = (
            *payload.get("models", ()),
            *payload.get("auxiliary", ()),
            *payload.get("accelerators", ()),
        )
        candidates: dict[str, set[int]] = {}
        for record in records:
            if not isinstance(record, dict):
                continue
            sizes = {int(record["size"])}
            for alternate in record.get("alternate_artifacts", ()):
                if isinstance(alternate, dict):
                    sizes.add(int(alternate["size"]))
                else:
                    sizes.add(int(alternate[0]))
            names = (
                record.get("canonical_path"),
                record.get("filename"),
                *record.get("aliases", ()),
            )
            for value in names:
                if not value:
                    continue
                name = Path(str(value).replace("\\", "/")).name.casefold()
                if name:
                    candidates.setdefault(name, set()).update(sizes)
        return {name: frozenset(sizes) for name, sizes in candidates.items()}
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        # A missing or invalid catalog must never weaken an explicit full scan.
        return None


def _default_hash_workers() -> int:
    raw = os.getenv("H3_MODEL_HASH_WORKERS", "").strip()
    try:
        requested = int(raw) if raw else min(4, os.cpu_count() or 1)
    except ValueError:
        requested = min(4, os.cpu_count() or 1)
    return max(1, min(MAX_HASH_WORKERS, requested))


def _safetensors_header(path: Path) -> tuple[int | None, dict[str, Any], dict[str, TensorSpec]]:
    if path.suffix.lower() != ".safetensors":
        return None, {}, {}
    with path.open("rb") as handle:
        raw_length = handle.read(8)
        if len(raw_length) != 8:
            raise ValueError("truncated safetensors header")
        header_length = struct.unpack("<Q", raw_length)[0]
        if header_length < 2 or header_length > 256 * 1024 * 1024:
            raise ValueError("invalid safetensors header length")
        raw_header = handle.read(header_length)
        if len(raw_header) != header_length:
            raise ValueError("truncated safetensors header")
        header = json.loads(raw_header)
    if not isinstance(header, dict):
        raise ValueError("invalid safetensors header")

    tensor_names = [name for name in header if name != "__metadata__"]
    dtypes: dict[str, int] = {}
    tensors: dict[str, TensorSpec] = {}
    for name in tensor_names:
        entry = header[name]
        if not isinstance(entry, dict):
            raise ValueError(f"invalid safetensors tensor entry: {name}")
        dtype = str(entry.get("dtype", "unknown"))
        raw_shape = entry.get("shape")
        if not isinstance(raw_shape, list) or any(
            not isinstance(size, int) or isinstance(size, bool) or size < 0 for size in raw_shape
        ):
            raise ValueError(f"invalid safetensors tensor shape: {name}")
        shape = tuple(raw_shape)
        tensors[name] = (dtype, shape)
        dtypes[dtype] = dtypes.get(dtype, 0) + 1

    metadata = header.get("__metadata__", {})
    sample_names = tensor_names[:TENSOR_SAMPLE_LIMIT]
    structure = _detect_h3_vae(tensors)
    parsed = {
        "format": "safetensors",
        "dtypes": dtypes,
        "metadata": metadata if isinstance(metadata, dict) else {},
        "tensor_name_sample": sample_names,
        "tensor_shape_sample": {name: list(tensors[name][1]) for name in sample_names},
        "tensor_dtype_sample": {name: tensors[name][0] for name in sample_names},
        "tensor_info_sample": [
            {"name": name, "dtype": tensors[name][0], "shape": list(tensors[name][1])}
            for name in sample_names
        ],
    }
    if structure:
        parsed["architecture"] = structure
    return len(tensor_names), parsed, tensors


class ModelResolver:
    def __init__(
        self,
        database,
        default_roots: Iterable[Path],
        *,
        catalog_path: Path | None = None,
        hash_workers: int | None = None,
    ):
        self.database = database
        self._roots_lock = threading.RLock()
        self.default_roots = self._normalize_roots(default_roots)
        self.catalog_path = Path(catalog_path).expanduser().resolve() if catalog_path else None
        self.hash_workers = max(1, min(MAX_HASH_WORKERS, hash_workers or _default_hash_workers()))

    @staticmethod
    def _normalize_roots(roots: Iterable[str | Path]) -> tuple[Path, ...]:
        result: list[Path] = []
        seen: set[str] = set()
        for root in roots:
            path = normalize_absolute_path(root)
            identity = path_identity(path)
            if identity in seen:
                continue
            seen.add(identity)
            result.append(path)
        return tuple(result)

    def set_default_roots(self, roots: Iterable[str | Path]) -> tuple[Path, ...]:
        normalized = self._normalize_roots(roots)
        with self._roots_lock:
            self.default_roots = normalized
        return normalized

    def scan(self, paths: Iterable[str | Path] | None = None, hash_mode: str = "quick") -> dict[str, Any]:
        if paths is None:
            with self._roots_lock:
                roots = self.default_roots
        else:
            roots = self._normalize_roots(paths)
        records: list[dict[str, Any]] = []
        cached_records = {
            path_identity(record["path"]): record
            for record in self.database.list_models()
            if record.get("path")
        }
        skipped_partial = 0
        skipped_links = 0
        scan_errors: list[str] = []
        missing_roots: list[str] = []
        successful_roots: list[Path] = []
        seen_by_root: dict[str, set[str]] = {}
        catalog_candidates = _catalog_hash_candidates(self.catalog_path) if hash_mode == "sha256" else None
        pending_hashes: list[tuple[int, Path, int, int, dict[str, int]]] = []
        catalog_skipped_hashes = 0
        reused_hashes = 0
        for root in roots:
            if not root.is_dir():
                missing_roots.append(str(root))
                continue
            if is_reparse_point(root):
                scan_errors.append(f"model root is a symlink, junction, or reparse point: {root}")
                continue

            root_identity = path_identity(root)
            root_seen: set[str] = set()
            seen_by_root[root_identity] = root_seen
            root_had_error = False

            def on_walk_error(exc: OSError) -> None:
                nonlocal root_had_error
                root_had_error = True
                scan_errors.append(f"{type(exc).__name__}: {exc}")

            for directory, dirnames, filenames in os.walk(
                root,
                topdown=True,
                followlinks=False,
                onerror=on_walk_error,
            ):
                directory_path = Path(directory)
                retained_directories: list[str] = []
                for dirname in dirnames:
                    child = directory_path / dirname
                    if is_reparse_point(child):
                        skipped_links += 1
                        continue
                    retained_directories.append(dirname)
                dirnames[:] = retained_directories
                for filename in filenames:
                    path = directory_path / filename
                    lowered = filename.lower()
                    if any(lowered.endswith(suffix) for suffix in PARTIAL_SUFFIXES):
                        skipped_partial += 1
                        continue
                    if path.suffix.lower() not in MODEL_SUFFIXES and not _is_qwen_auxiliary(path):
                        continue
                    if is_reparse_point(path):
                        skipped_links += 1
                        continue
                    try:
                        resolved = path.resolve(strict=True)
                    except OSError as exc:
                        root_had_error = True
                        scan_errors.append(f"{type(exc).__name__}: {exc}")
                        continue
                    if not is_within_root(resolved, root):
                        skipped_links += 1
                        continue
                    root_seen.add(path_identity(resolved))
                    record, needs_hash, catalog_skipped, reused_hash = self._inspect(
                        path,
                        hash_mode,
                        cached_records.get(path_identity(resolved)),
                        catalog_candidates=catalog_candidates,
                    )
                    records.append(record)
                    if needs_hash:
                        pending_hashes.append(
                            (
                                len(records) - 1,
                                path,
                                record["size_bytes"],
                                record["modified_ns"],
                                dict(record["metadata"][FILE_IDENTITY_METADATA_KEY]),
                            )
                        )
                    if catalog_skipped:
                        catalog_skipped_hashes += 1
                    if reused_hash:
                        reused_hashes += 1
            if not root_had_error:
                successful_roots.append(root)
        if pending_hashes:
            workers = min(self.hash_workers, len(pending_hashes))
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-model-hash") as pool:
                fingerprints = pool.map(
                    lambda item: _checked_full_hash(item[1], item[2], item[3], item[4]),
                    pending_hashes,
                )
                for (record_index, _, _, _, _), (fingerprint, error) in zip(
                    pending_hashes,
                    fingerprints,
                    strict=True,
                ):
                    records[record_index]["fingerprint"] = fingerprint
                    if error:
                        records[record_index]["compatibility"] = "invalid"
                        records[record_index]["error"] = error
        self.database.upsert_models(records)
        stale_paths = self._missing_cached_paths(
            cached_records.values(),
            successful_roots,
            seen_by_root,
        )
        pruned = self.database.delete_models(stale_paths)
        return {
            "roots": [str(root) for root in roots],
            "missing_roots": missing_roots,
            "scanned": len(records),
            "skipped_partial": skipped_partial,
            "skipped_links": skipped_links,
            "errors": scan_errors,
            "hash_mode": hash_mode,
            "models": records,
            "hashed": len(pending_hashes),
            "reused_hashes": reused_hashes,
            "catalog_skipped_hashes": catalog_skipped_hashes,
            "hash_workers": min(self.hash_workers, len(pending_hashes)) if pending_hashes else 0,
            "pruned": pruned,
            "pruned_paths": stale_paths,
        }

    @staticmethod
    def _missing_cached_paths(
        cached_records: Iterable[dict[str, Any]],
        successful_roots: Iterable[Path],
        seen_by_root: dict[str, set[str]],
    ) -> list[str]:
        stale: dict[str, str] = {}
        records = list(cached_records)
        for root in successful_roots:
            seen = seen_by_root.get(path_identity(root), set())
            for record in records:
                raw_path = record.get("path")
                if not raw_path:
                    continue
                try:
                    candidate = normalize_absolute_path(str(raw_path))
                    identity = path_identity(candidate)
                except (OSError, ValueError):
                    continue
                if identity in seen or not is_within_root(candidate, root):
                    continue
                try:
                    candidate.lstat()
                except (FileNotFoundError, NotADirectoryError):
                    stale.setdefault(identity, str(raw_path))
                except OSError:
                    # Permission and transient I/O failures are not proof that
                    # the model disappeared; retain the database record.
                    continue
        return sorted(stale.values(), key=str.casefold)

    def _inspect(
        self,
        path: Path,
        hash_mode: str,
        cached_record: dict[str, Any] | None = None,
        *,
        catalog_candidates: dict[str, frozenset[int]] | None = None,
    ) -> tuple[dict[str, Any], bool, bool, bool]:
        role, family = _classify(path)
        needs_hash = False
        catalog_skipped = False
        reused_hash = False
        try:
            stat = path.stat()
            cached_fingerprint = str((cached_record or {}).get("fingerprint") or "")
            cache_matches = cached_model_record_matches_file(cached_record, stat)
            if hash_mode == "sha256":
                if cache_matches and cached_fingerprint.startswith("sha256:"):
                    fingerprint = cached_fingerprint
                    record_hash_mode = "sha256"
                    reused_hash = True
                elif (
                    catalog_candidates is None
                    or _is_qwen_auxiliary(path)
                    or stat.st_size in catalog_candidates.get(path.name.casefold(), ())
                ):
                    fingerprint = None
                    record_hash_mode = "sha256"
                    needs_hash = True
                else:
                    fingerprint = (
                        cached_fingerprint
                        if cache_matches and cached_fingerprint.startswith("quick:")
                        else _quick_hash(path, stat.st_size, stat.st_mtime_ns)
                    )
                    record_hash_mode = "quick"
                    catalog_skipped = True
            elif hash_mode == "quick":
                fingerprint = (
                    cached_fingerprint
                    if cache_matches and cached_fingerprint
                    else _quick_hash(path, stat.st_size, stat.st_mtime_ns)
                )
                record_hash_mode = "sha256" if fingerprint.startswith("sha256:") else "quick"
            else:
                fingerprint = cached_fingerprint if cache_matches else None
                record_hash_mode = (
                    str(cached_record.get("hash_mode") or "none")
                    if fingerprint
                    else "none"
                )
            if cache_matches:
                tensor_count = cached_record.get("tensor_count")
                metadata = dict(cached_record.get("metadata") or {})
                cached_role = str(cached_record.get("role") or "unknown")
                if cached_role != "unknown" or role == "unknown":
                    role = cached_role
                    family = str(cached_record.get("family") or family)
                compatibility = (
                    "candidate"
                    if role != "unknown" and not cached_record.get("error")
                    else str(cached_record.get("compatibility") or "unverified")
                )
                error = cached_record.get("error")
            else:
                if _is_qwen_auxiliary(path):
                    tensor_count = None
                    metadata = _qwen_auxiliary_metadata(path)
                    tensors = {}
                else:
                    tensor_count, metadata, tensors = _safetensors_header(path)
                    role, family = _classify(path, tensors)
                compatibility = "candidate" if role != "unknown" else "unverified"
                error = None
            quantization = _quantization_summary(metadata.get("metadata"))
            if quantization is not None:
                metadata["quantization"] = quantization
                if not quantization["runtime_supported"] and not error:
                    compatibility = "unsupported"
            metadata[FILE_IDENTITY_METADATA_KEY] = _file_identity(stat)
            size = stat.st_size
            modified_ns = stat.st_mtime_ns
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            needs_hash = False
            fingerprint = None
            record_hash_mode = hash_mode
            tensor_count = None
            metadata = {}
            compatibility = "invalid"
            error = str(exc)
            size = path.stat().st_size if path.exists() else 0
            modified_ns = path.stat().st_mtime_ns if path.exists() else 0
        return {
            "path": str(path.resolve()),
            "name": path.name,
            "role": role,
            "family": family,
            "size_bytes": size,
            "modified_ns": modified_ns,
            "fingerprint": fingerprint,
            "hash_mode": record_hash_mode,
            "tensor_count": tensor_count,
            "metadata": metadata,
            "compatibility": compatibility,
            "error": error,
            "scanned_at": utc_now(),
        }, needs_hash, catalog_skipped, reused_hash
