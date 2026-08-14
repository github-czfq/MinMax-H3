from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any


MAX_HEADER_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class SafetensorsHeader:
    metadata: dict[str, str]
    tensors: dict[str, dict[str, Any]]
    header_bytes: int


def read_safetensors_header(path: Path, *, max_header_bytes: int = MAX_HEADER_BYTES) -> SafetensorsHeader:
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("file is too small to be a safetensors checkpoint")
        header_bytes = struct.unpack("<Q", prefix)[0]
        if header_bytes <= 1 or header_bytes > max_header_bytes:
            raise ValueError(f"invalid safetensors header length: {header_bytes}")
        raw_header = handle.read(header_bytes)
        if len(raw_header) != header_bytes:
            raise ValueError("truncated safetensors header")
    try:
        payload = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid safetensors JSON header: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("safetensors header must be a JSON object")
    metadata = payload.pop("__metadata__", {})
    if not isinstance(metadata, dict):
        metadata = {}
    tensors = {str(key): value for key, value in payload.items() if isinstance(value, dict)}
    return SafetensorsHeader(
        metadata={str(key): str(value) for key, value in metadata.items()},
        tensors=tensors,
        header_bytes=header_bytes,
    )

