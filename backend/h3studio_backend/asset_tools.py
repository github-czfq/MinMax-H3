from __future__ import annotations

import hashlib
import json
import mimetypes
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError


class AssetProcessingError(ValueError):
    pass


IMAGE_FORMAT_EXTENSIONS = {
    "PNG": ".png",
    "JPEG": ".jpg",
    "WEBP": ".webp",
    "BMP": ".bmp",
    "TIFF": ".tiff",
    "AVIF": ".avif",
}
VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"}
MAX_ASSET_BYTES = {
    "picture": 64 * 1024 * 1024,
    "video": 1024 * 1024 * 1024,
    "audio": 512 * 1024 * 1024,
}


def split_image_grid(input_path: str, asset_root: Path, project_id: str) -> dict[str, Any]:
    source = Path(input_path).resolve()
    if not source.is_file():
        raise AssetProcessingError("input image does not exist")
    stat = source.stat()
    identity = hashlib.sha256(
        f"{source}:{stat.st_size}:{stat.st_mtime_ns}:grid3x3-v1".encode("utf-8")
    ).hexdigest()[:20]
    destination = asset_root / project_id / "grid" / identity
    destination.mkdir(parents=True, exist_ok=True)
    try:
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened)
            image.load()
            width, height = image.size
            if width < 3 or height < 3:
                raise AssetProcessingError("input image must be at least 3x3 pixels")
            tiles: list[dict[str, Any]] = []
            for row in range(3):
                top = row * height // 3
                bottom = (row + 1) * height // 3
                for column in range(3):
                    left = column * width // 3
                    right = (column + 1) * width // 3
                    index = row * 3 + column + 1
                    output = destination / f"picture-r{row + 1}-c{column + 1}.png"
                    temporary = output.with_suffix(".png.tmp")
                    tile = image.crop((left, top, right, bottom))
                    with temporary.open("wb") as handle:
                        tile.save(handle, format="PNG")
                    temporary.replace(output)
                    tiles.append(
                        {
                            "id": f"{identity}-{index}",
                            "row": row + 1,
                            "column": column + 1,
                            "path": str(output.resolve()),
                            "width": right - left,
                            "height": bottom - top,
                            "suggested_label": f"<Picture {index}>",
                        }
                    )
    except AssetProcessingError:
        raise
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise AssetProcessingError(f"could not decode input image: {exc}") from exc
    return {
        "source_path": str(source),
        "project_id": project_id,
        "grid": {"rows": 3, "columns": 3},
        "items": tiles,
    }


def _media_kind(filename: str, content_type: str, requested_kind: str | None) -> str:
    if requested_kind in {"picture", "video", "audio"}:
        return requested_kind
    extension = Path(filename).suffix.casefold()
    normalized_type = content_type.split(";", 1)[0].strip().casefold()
    if normalized_type.startswith("image/") or extension in set(IMAGE_FORMAT_EXTENSIONS.values()):
        return "picture"
    if normalized_type.startswith("video/") or extension in VIDEO_EXTENSIONS:
        return "video"
    if normalized_type.startswith("audio/") or extension in AUDIO_EXTENSIONS:
        return "audio"
    raise AssetProcessingError("unsupported asset type; expected an image, video, or audio file")


def _probe_media(path: Path, ffprobe_path: Path | None = None) -> dict[str, Any]:
    command = str(ffprobe_path) if ffprobe_path else shutil.which("ffprobe")
    if not command:
        raise AssetProcessingError("FFprobe is required to inspect video and audio assets")
    try:
        completed = subprocess.run(
            [
                command,
                "-v", "error",
                "-show_entries", "format=duration:stream=codec_type,width,height,duration,sample_rate,channels",
                "-of", "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0,
        )
        payload = json.loads(completed.stdout)
    except (OSError, ValueError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        raise AssetProcessingError(f"could not inspect media file: {exc}") from exc
    streams = payload.get("streams") or []
    durations = [payload.get("format", {}).get("duration")]
    durations.extend(stream.get("duration") for stream in streams)
    duration = next((float(value) for value in durations if value not in {None, "N/A"}), None)
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    return {
        "duration_seconds": duration,
        "width": int(video["width"]) if video and video.get("width") else None,
        "height": int(video["height"]) if video and video.get("height") else None,
        "has_video": video is not None,
        "has_audio": audio is not None,
        "sample_rate": int(audio["sample_rate"]) if audio and audio.get("sample_rate") else None,
        "channels": int(audio["channels"]) if audio and audio.get("channels") else None,
    }


def import_asset_bytes(
    payload: bytes,
    *,
    filename: str,
    content_type: str,
    asset_root: Path,
    project_id: str | None = None,
    shot_id: str | None = None,
    requested_kind: str | None = None,
    ffprobe_path: Path | None = None,
) -> dict[str, Any]:
    safe_name = Path(filename or "asset").name
    kind = _media_kind(safe_name, content_type, requested_kind)
    if not payload:
        raise AssetProcessingError("imported asset is empty")
    if len(payload) > MAX_ASSET_BYTES[kind]:
        raise AssetProcessingError(
            f"imported {kind} exceeds the {MAX_ASSET_BYTES[kind] // (1024 * 1024)} MiB local limit"
        )
    destination = (
        asset_root / project_id / "assets" / "imports"
        if project_id
        else asset_root / "imports"
    )
    destination.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {}
    extension = Path(safe_name).suffix.casefold()

    if kind == "picture":
        try:
            from io import BytesIO

            with Image.open(BytesIO(payload)) as image:
                image_format = str(image.format or "").upper()
                width, height = image.size
                image.verify()
        except (OSError, UnidentifiedImageError) as exc:
            raise AssetProcessingError("imported file is not a readable image") from exc
        extension = IMAGE_FORMAT_EXTENSIONS.get(image_format, "")
        if not extension:
            raise AssetProcessingError(f"unsupported image format: {image_format or 'unknown'}")
        if width < 1 or height < 1 or width * height > 100_000_000:
            raise AssetProcessingError("imported image dimensions are invalid or too large")
        metadata.update({"format": image_format, "width": width, "height": height})
    elif kind == "video" and extension not in VIDEO_EXTENSIONS:
        raise AssetProcessingError("video filename must use a supported extension")
    elif kind == "audio" and extension not in AUDIO_EXTENSIONS:
        raise AssetProcessingError("audio filename must use a supported extension")

    target = (destination / f"{uuid.uuid4().hex}{extension}").resolve()
    temporary = target.with_suffix(f"{target.suffix}.upload")
    try:
        temporary.write_bytes(payload)
        if kind in {"video", "audio"}:
            probe = _probe_media(temporary, ffprobe_path)
            if kind == "video" and not probe["has_video"]:
                raise AssetProcessingError("imported video has no decodable video stream")
            if kind == "audio" and not probe["has_audio"]:
                raise AssetProcessingError("imported audio has no decodable audio stream")
            duration = probe.get("duration_seconds")
            if duration is None or not 2.0 <= duration <= 15.0:
                raise AssetProcessingError("video and audio references must be between 2 and 15 seconds")
            metadata.update(probe)
        temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        raise

    digest = hashlib.sha256(payload).hexdigest()
    mime_type = mimetypes.guess_type(safe_name)[0] or content_type.split(";", 1)[0] or None
    return {
        "id": str(uuid.uuid4()),
        "project_id": project_id,
        "shot_id": shot_id,
        "kind": kind,
        "name": safe_name,
        "path": str(target),
        "size": len(payload),
        "size_bytes": len(payload),
        "sha256": digest,
        "mime_type": mime_type,
        "duration_seconds": metadata.get("duration_seconds"),
        "width": metadata.get("width"),
        "height": metadata.get("height"),
        "format": metadata.get("format"),
        "metadata": metadata,
    }


def import_asset_path(
    source_path: str,
    *,
    asset_root: Path,
    project_id: str | None = None,
    shot_id: str | None = None,
    requested_kind: str | None = None,
    ffprobe_path: Path | None = None,
) -> dict[str, Any]:
    source_value = Path(source_path).expanduser()
    if not source_value.is_absolute():
        raise AssetProcessingError("source asset path must be absolute")
    try:
        source = source_value.resolve(strict=True)
        if not source.is_file():
            raise AssetProcessingError("source asset does not exist or is not a regular file")
        source_size = source.stat().st_size
    except AssetProcessingError:
        raise
    except (OSError, RuntimeError) as exc:
        raise AssetProcessingError("source asset does not exist or cannot be read") from exc

    safe_name = source.name
    content_type = mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
    kind = _media_kind(safe_name, content_type, requested_kind)
    if source_size < 1:
        raise AssetProcessingError("imported asset is empty")
    if source_size > MAX_ASSET_BYTES[kind]:
        raise AssetProcessingError(
            f"imported {kind} exceeds the {MAX_ASSET_BYTES[kind] // (1024 * 1024)} MiB local limit"
        )

    destination = (
        asset_root / project_id / "assets" / "imports"
        if project_id
        else asset_root / "imports"
    )
    destination.mkdir(parents=True, exist_ok=True)
    import_id = uuid.uuid4().hex
    temporary = (destination / f".{import_id}.import").resolve()
    target: Path | None = None
    metadata: dict[str, Any] = {}
    extension = source.suffix.casefold()

    try:
        shutil.copyfile(source, temporary)
        copied_size = temporary.stat().st_size
        if copied_size < 1:
            raise AssetProcessingError("imported asset is empty")
        if copied_size > MAX_ASSET_BYTES[kind]:
            raise AssetProcessingError(
                f"imported {kind} exceeds the {MAX_ASSET_BYTES[kind] // (1024 * 1024)} MiB local limit"
            )

        if kind == "picture":
            try:
                with Image.open(temporary) as image:
                    image_format = str(image.format or "").upper()
                    width, height = image.size
                    image.verify()
            except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
                raise AssetProcessingError("imported file is not a readable image") from exc
            extension = IMAGE_FORMAT_EXTENSIONS.get(image_format, "")
            if not extension:
                raise AssetProcessingError(f"unsupported image format: {image_format or 'unknown'}")
            if width < 1 or height < 1 or width * height > 100_000_000:
                raise AssetProcessingError("imported image dimensions are invalid or too large")
            metadata.update({"format": image_format, "width": width, "height": height})
        elif kind == "video" and extension not in VIDEO_EXTENSIONS:
            raise AssetProcessingError("video filename must use a supported extension")
        elif kind == "audio" and extension not in AUDIO_EXTENSIONS:
            raise AssetProcessingError("audio filename must use a supported extension")

        if kind in {"video", "audio"}:
            probe = _probe_media(temporary, ffprobe_path)
            if kind == "video" and not probe["has_video"]:
                raise AssetProcessingError("imported video has no decodable video stream")
            if kind == "audio" and not probe["has_audio"]:
                raise AssetProcessingError("imported audio has no decodable audio stream")
            duration = probe.get("duration_seconds")
            if duration is None or not 2.0 <= duration <= 15.0:
                raise AssetProcessingError("video and audio references must be between 2 and 15 seconds")
            metadata.update(probe)

        target = (destination / f"{import_id}{extension}").resolve()
        temporary.replace(target)
        digest = hashlib.sha256()
        with target.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except AssetProcessingError:
        temporary.unlink(missing_ok=True)
        if target:
            target.unlink(missing_ok=True)
        raise
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        if target:
            target.unlink(missing_ok=True)
        raise AssetProcessingError(f"could not import local asset: {exc}") from exc

    return {
        "id": str(uuid.uuid4()),
        "project_id": project_id,
        "shot_id": shot_id,
        "kind": kind,
        "name": safe_name,
        "path": str(target),
        "size": copied_size,
        "size_bytes": copied_size,
        "sha256": digest.hexdigest(),
        "mime_type": mimetypes.guess_type(safe_name)[0],
        "duration_seconds": metadata.get("duration_seconds"),
        "width": metadata.get("width"),
        "height": metadata.get("height"),
        "format": metadata.get("format"),
        "metadata": metadata,
    }
