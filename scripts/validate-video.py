from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence


DEFAULT_WIDTH = 864
DEFAULT_HEIGHT = 480
DEFAULT_FPS = 24.0
DEFAULT_FRAMES = 124

BLACK_FRAME_PATTERN = re.compile(
    r"frame:\s*(?P<frame>\d+).*?pblack:\s*(?P<pblack>[+-]?(?:\d+(?:\.\d*)?|\.\d+))",
    re.IGNORECASE,
)
FREEZE_START_PATTERN = re.compile(
    r"(?:lavfi\.freezedetect\.)?freeze_start:\s*(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+))",
    re.IGNORECASE,
)
FREEZE_DURATION_PATTERN = re.compile(
    r"(?:lavfi\.freezedetect\.)?freeze_duration:\s*(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+))",
    re.IGNORECASE,
)
FREEZE_END_PATTERN = re.compile(
    r"(?:lavfi\.freezedetect\.)?freeze_end:\s*(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+))",
    re.IGNORECASE,
)
PROGRESS_PATTERN = re.compile(r"^(?P<key>[A-Za-z0-9_]+)=(?P<value>.*)$")


@dataclass(frozen=True)
class ValidationConfig:
    input_path: Path
    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    fps: float = DEFAULT_FPS
    frames: int = DEFAULT_FRAMES
    duration: float | None = None
    fps_tolerance: float = 0.001
    duration_tolerance: float = 0.05
    max_black_frames: int = 0
    black_pixel_percent: float = 98.0
    black_luma_threshold: int = 32
    freeze_noise_db: float = -50.0
    freeze_min_duration: float = 0.2
    max_freeze_duration: float = 0.0
    max_sample_peak_dbfs: float = -0.01
    max_true_peak_dbfs: float = 0.0
    min_sample_peak_dbfs: float | None = None
    min_rms_dbfs: float | None = None
    contact_sheet: Path | None = None
    sample_count: int = 12
    sample_columns: int = 4
    sample_thumb_width: int = 180
    sample_thumb_height: int = 320
    timeout_seconds: float = 300.0
    ffmpeg: str | None = None
    ffprobe: str | None = None

    @property
    def expected_duration(self) -> float:
        return self.duration if self.duration is not None else self.frames / self.fps


@dataclass(frozen=True)
class CommandResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    launch_error: str | None = None


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than zero")
    return parsed


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be a finite number zero or greater")
    return parsed


def _percentage(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0 <= parsed <= 100:
        raise argparse.ArgumentTypeError("must be between 0 and 100")
    return parsed


def _byte_threshold(value: str) -> int:
    parsed = int(value)
    if not 0 <= parsed <= 255:
        raise argparse.ArgumentTypeError("must be between 0 and 255")
    return parsed


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("must be finite")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate a generated MP4 by probing metadata, fully decoding it, checking black frames, "
            "detecting frozen video, and measuring audio clipping and loudness indicators. "
            "The JSON report is written to stdout."
        )
    )
    parser.add_argument("input", type=Path, metavar="VIDEO", help="Generated MP4 to validate")
    parser.add_argument("--width", type=_positive_int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=_positive_int, default=DEFAULT_HEIGHT)
    parser.add_argument("--fps", type=_positive_float, default=DEFAULT_FPS)
    parser.add_argument("--frames", type=_positive_int, default=DEFAULT_FRAMES)
    parser.add_argument(
        "--duration",
        type=_positive_float,
        help="Expected video duration in seconds; defaults to frames / fps",
    )
    parser.add_argument("--fps-tolerance", type=_nonnegative_float, default=0.001)
    parser.add_argument("--duration-tolerance", type=_nonnegative_float, default=0.05)
    parser.add_argument(
        "--max-black-frames",
        type=_nonnegative_int,
        default=0,
        help="Allowed frames meeting the near-black threshold (default: 0)",
    )
    parser.add_argument(
        "--black-pixel-percent",
        type=_percentage,
        default=98.0,
        help="Minimum percentage of dark pixels that marks a frame as black (default: 98)",
    )
    parser.add_argument(
        "--black-luma-threshold",
        type=_byte_threshold,
        default=32,
        help="8-bit luma value at or below which a pixel is dark (default: 32)",
    )
    parser.add_argument(
        "--freeze-noise-db",
        type=_finite_float,
        default=-50.0,
        help="FFmpeg freezedetect noise tolerance in dB (default: -50)",
    )
    parser.add_argument(
        "--freeze-min-duration",
        type=_positive_float,
        default=0.2,
        metavar="SECONDS",
        help="Minimum still interval reported as a freeze (default: 0.2 seconds)",
    )
    parser.add_argument(
        "--max-freeze-duration",
        type=_nonnegative_float,
        default=0.0,
        metavar="SECONDS",
        help="Longest allowed detected freeze interval (default: 0 seconds)",
    )
    parser.add_argument(
        "--max-sample-peak-dbfs",
        type=_finite_float,
        default=-0.01,
        help="Decoded sample peak must remain below this value (default: -0.01 dBFS)",
    )
    parser.add_argument(
        "--max-true-peak-dbfs",
        type=_finite_float,
        default=0.0,
        help="EBU R128 true peak must not exceed this value (default: 0 dBFS)",
    )
    parser.add_argument(
        "--min-sample-peak-dbfs",
        type=_finite_float,
        help="Optional minimum sample peak for non-silent speech/audio, for example -30 dBFS",
    )
    parser.add_argument(
        "--min-rms-dbfs",
        type=_finite_float,
        help="Optional minimum overall RMS for non-silent speech/audio, for example -45 dBFS",
    )
    parser.add_argument(
        "--contact-sheet",
        type=Path,
        help="Write an evenly sampled visual contact sheet for face and temporal review",
    )
    parser.add_argument("--sample-count", type=_positive_int, default=12)
    parser.add_argument("--sample-columns", type=_positive_int, default=4)
    parser.add_argument("--sample-thumb-width", type=_positive_int, default=180)
    parser.add_argument("--sample-thumb-height", type=_positive_int, default=320)
    parser.add_argument("--timeout", type=_positive_float, default=300.0, metavar="SECONDS")
    parser.add_argument("--ffmpeg", help="FFmpeg executable path or command name")
    parser.add_argument("--ffprobe", help="FFprobe executable path or command name")
    parser.add_argument("--report", type=Path, help="Also write the JSON report to this file")
    parser.add_argument("--compact", action="store_true", help="Print compact JSON")
    return parser


def _resolve_executable(explicit: str | None, default_name: str) -> str | None:
    candidate = explicit or default_name
    resolved = shutil.which(candidate)
    if resolved:
        return str(Path(resolved).resolve())
    path = Path(candidate).expanduser()
    if path.is_file():
        return str(path.resolve())
    return None


def _run_command(arguments: list[str], timeout_seconds: float) -> CommandResult:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        completed = subprocess.run(
            arguments,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
            creationflags=creationflags,
        )
    except subprocess.TimeoutExpired as error:
        return CommandResult(
            returncode=None,
            stdout=_coerce_subprocess_text(error.stdout),
            stderr=_coerce_subprocess_text(error.stderr),
            timed_out=True,
        )
    except OSError as error:
        return CommandResult(returncode=None, stdout="", stderr="", launch_error=str(error))
    return CommandResult(completed.returncode, completed.stdout, completed.stderr)


def _coerce_subprocess_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _last_nonempty_lines(value: str, limit: int = 20) -> list[str]:
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    return lines[-limit:]


def _to_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(str(value))
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _to_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def parse_frame_rate(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text in {"0/0", "N/A"}:
        return None
    try:
        parsed = float(Fraction(text))
    except (ValueError, ZeroDivisionError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 0 else None


def parse_progress(value: str) -> dict[str, str]:
    progress: dict[str, str] = {}
    for line in value.splitlines():
        match = PROGRESS_PATTERN.match(line.strip())
        if match:
            progress[match.group("key")] = match.group("value").strip()
    return progress


def parse_black_frames(value: str) -> list[dict[str, int | float]]:
    frames: list[dict[str, int | float]] = []
    for match in BLACK_FRAME_PATTERN.finditer(value):
        frames.append({"frame": int(match.group("frame")), "pblack": float(match.group("pblack"))})
    return frames


def parse_freeze_events(
    value: str,
    *,
    media_duration: float | None = None,
) -> list[dict[str, float]]:
    events: list[dict[str, float]] = []
    current_start: float | None = None
    current_duration: float | None = None
    for line in value.splitlines():
        start_match = FREEZE_START_PATTERN.search(line)
        if start_match:
            current_start = float(start_match.group("value"))
            current_duration = None
            continue
        duration_match = FREEZE_DURATION_PATTERN.search(line)
        if duration_match:
            current_duration = float(duration_match.group("value"))
            continue
        end_match = FREEZE_END_PATTERN.search(line)
        if not end_match:
            continue
        end = float(end_match.group("value"))
        if current_start is None and current_duration is not None:
            current_start = end - current_duration
        if current_start is not None:
            duration = current_duration if current_duration is not None else end - current_start
            events.append(
                {
                    "start_seconds": max(0.0, current_start),
                    "end_seconds": max(current_start, end),
                    "duration_seconds": max(0.0, duration),
                }
            )
        current_start = None
        current_duration = None

    if current_start is not None and media_duration is not None and media_duration >= current_start:
        duration = media_duration - current_start
        events.append(
            {
                "start_seconds": max(0.0, current_start),
                "end_seconds": media_duration,
                "duration_seconds": max(0.0, duration),
            }
        )
    return events


def sample_frame_indices(total_frames: int, sample_count: int) -> list[int]:
    count = min(total_frames, sample_count)
    if count <= 1:
        return [0] if total_frames else []
    return sorted(
        {
            round(index * (total_frames - 1) / (count - 1))
            for index in range(count)
        }
    )


def build_contact_sheet_filter(config: ValidationConfig) -> tuple[str, list[int]]:
    indices = sample_frame_indices(config.frames, config.sample_count)
    columns = min(config.sample_columns, max(1, len(indices)))
    rows = max(1, math.ceil(len(indices) / columns))
    selection = "+".join(f"eq(n\\,{index})" for index in indices)
    tile_frames = max(1, len(indices))
    filter_graph = (
        f"select={selection},"
        f"scale={config.sample_thumb_width}:{config.sample_thumb_height}:"
        "force_original_aspect_ratio=decrease:flags=lanczos,"
        f"pad={config.sample_thumb_width}:{config.sample_thumb_height}:"
        "(ow-iw)/2:(oh-ih)/2:color=black,"
        f"tile={columns}x{rows}:nb_frames={tile_frames}:padding=4:margin=4:color=black"
    )
    return filter_graph, indices


def _max_consecutive_frame_run(frames: list[dict[str, int | float]]) -> int:
    indices = sorted({int(item["frame"]) for item in frames})
    longest = 0
    current = 0
    previous: int | None = None
    for index in indices:
        current = current + 1 if previous is not None and index == previous + 1 else 1
        longest = max(longest, current)
        previous = index
    return longest


def _parse_ffmpeg_number(value: str | None) -> float | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"inf", "+inf", "infinity", "+infinity"}:
        return math.inf
    if normalized in {"-inf", "-infinity"}:
        return -math.inf
    if normalized in {"nan", "+nan", "-nan"}:
        return math.nan
    try:
        return float(normalized)
    except ValueError:
        return None


def _find_metric(value: str, label: str) -> float | None:
    pattern = re.compile(rf"{re.escape(label)}:\s*([^\s]+)", re.IGNORECASE)
    match = pattern.search(value)
    return _parse_ffmpeg_number(match.group(1) if match else None)


def parse_audio_analysis(value: str) -> dict[str, float | None]:
    overall_matches = list(re.finditer(r"\]\s*Overall\s*$", value, re.IGNORECASE | re.MULTILINE))
    overall = value[overall_matches[-1].end() :] if overall_matches else ""
    true_peak_match = re.search(
        r"True peak:\s*(?:\r?\n)+\s*Peak:\s*([^\s]+)\s*dBFS",
        value,
        re.IGNORECASE,
    )
    return {
        "sample_peak_dbfs": _find_metric(overall, "Peak level dB"),
        "rms_dbfs": _find_metric(overall, "RMS level dB"),
        "abs_peak_count": _find_metric(overall, "Abs Peak count"),
        "sample_count": _find_metric(overall, "Number of samples"),
        "nan_count": _find_metric(overall, "Number of NaNs"),
        "inf_count": _find_metric(overall, "Number of Infs"),
        "denormal_count": _find_metric(overall, "Number of denormals"),
        "true_peak_dbfs": _parse_ffmpeg_number(true_peak_match.group(1) if true_peak_match else None),
    }


def _json_number(value: float | None) -> float | str | None:
    if value is None or math.isfinite(value):
        return value
    if math.isnan(value):
        return "nan"
    return "+inf" if value > 0 else "-inf"


def _add_check(
    report: dict[str, Any],
    name: str,
    ok: bool,
    *,
    expected: object = None,
    actual: object = None,
    message: str,
) -> None:
    report["checks"].append(
        {
            "name": name,
            "ok": bool(ok),
            "expected": expected,
            "actual": actual,
            "message": message,
        }
    )


def _failed_command_details(result: CommandResult) -> dict[str, object]:
    return {
        "returncode": result.returncode,
        "timed_out": result.timed_out,
        "launch_error": result.launch_error,
        "stderr_tail": _last_nonempty_lines(result.stderr),
    }


def _empty_report(config: ValidationConfig) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "ok": False,
        "input": str(config.input_path.expanduser().absolute()),
        "expected": {
            "container": "mp4",
            "video_codec": "h264",
            "pixel_format": "yuv420p",
            "width": config.width,
            "height": config.height,
            "fps": config.fps,
            "frames": config.frames,
            "duration_seconds": config.expected_duration,
            "audio_codec": "aac",
            "audio_sample_rate": 32000,
            "audio_channels": 2,
            "audio_layout": "stereo",
        },
        "thresholds": {
            "fps_tolerance": config.fps_tolerance,
            "duration_tolerance_seconds": config.duration_tolerance,
            "max_black_frames": config.max_black_frames,
            "black_pixel_percent": config.black_pixel_percent,
            "black_luma_threshold": config.black_luma_threshold,
            "freeze_noise_db": config.freeze_noise_db,
            "freeze_min_duration_seconds": config.freeze_min_duration,
            "max_freeze_duration_seconds": config.max_freeze_duration,
            "max_sample_peak_dbfs": config.max_sample_peak_dbfs,
            "max_true_peak_dbfs": config.max_true_peak_dbfs,
            "min_sample_peak_dbfs": config.min_sample_peak_dbfs,
            "min_rms_dbfs": config.min_rms_dbfs,
        },
        "tools": {},
        "observed": {},
        "checks": [],
        "errors": [],
        "warnings": [],
    }


def validate_video(config: ValidationConfig) -> dict[str, Any]:
    started = time.perf_counter()
    report = _empty_report(config)
    path = config.input_path.expanduser()
    try:
        path = path.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        _add_check(
            report,
            "input.readable",
            False,
            expected="existing readable file",
            actual=str(path),
            message=f"Input cannot be opened: {error}",
        )
        return _finish_report(report, started)

    report["input"] = str(path)
    input_ok = path.is_file()
    _add_check(
        report,
        "input.readable",
        input_ok,
        expected="existing readable file",
        actual={"path": str(path), "bytes": path.stat().st_size if input_ok else None},
        message="Input file is readable" if input_ok else "Input path is not a file",
    )
    if not input_ok:
        return _finish_report(report, started)

    ffmpeg = _resolve_executable(config.ffmpeg, "ffmpeg")
    ffprobe = _resolve_executable(config.ffprobe, "ffprobe")
    report["tools"] = {"ffmpeg": ffmpeg, "ffprobe": ffprobe}
    _add_check(
        report,
        "tools.ffmpeg",
        ffmpeg is not None,
        expected="available executable",
        actual=ffmpeg,
        message="FFmpeg is available" if ffmpeg else "FFmpeg executable was not found",
    )
    _add_check(
        report,
        "tools.ffprobe",
        ffprobe is not None,
        expected="available executable",
        actual=ffprobe,
        message="FFprobe is available" if ffprobe else "FFprobe executable was not found",
    )
    if ffmpeg is None or ffprobe is None:
        return _finish_report(report, started)

    probe_result = _run_command(
        [
            ffprobe,
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-count_frames",
            "-of",
            "json",
            str(path),
        ],
        config.timeout_seconds,
    )
    probe_data: dict[str, Any] | None = None
    if probe_result.returncode == 0 and not probe_result.timed_out and not probe_result.launch_error:
        try:
            parsed_probe = json.loads(probe_result.stdout)
            if isinstance(parsed_probe, dict):
                probe_data = parsed_probe
        except json.JSONDecodeError:
            probe_data = None
    probe_ok = probe_data is not None
    _add_check(
        report,
        "probe.completed",
        probe_ok,
        expected="valid ffprobe JSON",
        actual="valid JSON" if probe_ok else _failed_command_details(probe_result),
        message="FFprobe inspection completed" if probe_ok else "FFprobe inspection failed",
    )
    if probe_data is None:
        return _finish_report(report, started)

    streams = probe_data.get("streams") if isinstance(probe_data.get("streams"), list) else []
    format_data = probe_data.get("format") if isinstance(probe_data.get("format"), dict) else {}
    video_streams = [
        item
        for item in streams
        if isinstance(item, dict)
        and item.get("codec_type") == "video"
        and not bool((item.get("disposition") or {}).get("attached_pic"))
    ]
    audio_streams = [
        item for item in streams if isinstance(item, dict) and item.get("codec_type") == "audio"
    ]
    video = video_streams[0] if video_streams else None
    audio = audio_streams[0] if audio_streams else None

    format_names = {item.strip() for item in str(format_data.get("format_name", "")).split(",") if item.strip()}
    container_ok = path.suffix.lower() == ".mp4" and "mp4" in format_names
    _add_check(
        report,
        "container.mp4",
        container_ok,
        expected="MP4 container with .mp4 suffix",
        actual={"suffix": path.suffix.lower(), "formats": sorted(format_names)},
        message="Container is MP4" if container_ok else "Input is not an MP4 container",
    )
    _add_check(
        report,
        "video.present",
        video is not None,
        expected="at least one non-cover video stream",
        actual=len(video_streams),
        message="Video stream is present" if video else "Video stream is missing",
    )
    _add_check(
        report,
        "audio.present",
        audio is not None,
        expected="at least one audio stream",
        actual=len(audio_streams),
        message="Audio stream is present" if audio else "Audio stream is missing",
    )

    video_duration: float | None = None
    audio_duration: float | None = None
    video_start_time: float | None = None
    audio_start_time: float | None = None
    probe_frame_count: int | None = None
    if video is not None:
        video_fps = parse_frame_rate(video.get("avg_frame_rate")) or parse_frame_rate(video.get("r_frame_rate"))
        probe_frame_count = _to_int(video.get("nb_read_frames")) or _to_int(video.get("nb_frames"))
        video_duration = _to_float(video.get("duration")) or _to_float(format_data.get("duration"))
        video_start_time = _to_float(video.get("start_time"))
        report["observed"]["video"] = {
            "codec": video.get("codec_name"),
            "pixel_format": video.get("pix_fmt"),
            "width": _to_int(video.get("width")),
            "height": _to_int(video.get("height")),
            "fps": video_fps,
            "probe_frame_count": probe_frame_count,
            "start_time_seconds": video_start_time,
            "duration_seconds": video_duration,
        }
        _add_check(
            report,
            "video.codec",
            video.get("codec_name") == "h264",
            expected="h264",
            actual=video.get("codec_name"),
            message="Video codec is H.264" if video.get("codec_name") == "h264" else "Video codec must be H.264",
        )
        _add_check(
            report,
            "video.pixel_format",
            video.get("pix_fmt") == "yuv420p",
            expected="yuv420p",
            actual=video.get("pix_fmt"),
            message="Pixel format is yuv420p" if video.get("pix_fmt") == "yuv420p" else "Pixel format must be yuv420p",
        )
        dimensions = (_to_int(video.get("width")), _to_int(video.get("height")))
        expected_dimensions = (config.width, config.height)
        _add_check(
            report,
            "video.dimensions",
            dimensions == expected_dimensions,
            expected={"width": config.width, "height": config.height},
            actual={"width": dimensions[0], "height": dimensions[1]},
            message="Video dimensions match" if dimensions == expected_dimensions else "Video dimensions do not match",
        )
        fps_ok = video_fps is not None and abs(video_fps - config.fps) <= config.fps_tolerance
        _add_check(
            report,
            "video.fps",
            fps_ok,
            expected={"value": config.fps, "tolerance": config.fps_tolerance},
            actual=video_fps,
            message="Frame rate matches" if fps_ok else "Frame rate does not match",
        )
        duration_ok = (
            video_duration is not None
            and abs(video_duration - config.expected_duration) <= config.duration_tolerance
        )
        _add_check(
            report,
            "video.duration",
            duration_ok,
            expected={"seconds": config.expected_duration, "tolerance": config.duration_tolerance},
            actual=video_duration,
            message="Video duration matches" if duration_ok else "Video duration does not match",
        )

    if audio is not None:
        audio_duration = _to_float(audio.get("duration")) or _to_float(format_data.get("duration"))
        audio_start_time = _to_float(audio.get("start_time"))
        sample_rate = _to_int(audio.get("sample_rate"))
        channels = _to_int(audio.get("channels"))
        channel_layout = audio.get("channel_layout")
        report["observed"]["audio"] = {
            "codec": audio.get("codec_name"),
            "sample_rate": sample_rate,
            "channels": channels,
            "channel_layout": channel_layout,
            "start_time_seconds": audio_start_time,
            "duration_seconds": audio_duration,
        }
        _add_check(
            report,
            "audio.codec",
            audio.get("codec_name") == "aac",
            expected="aac",
            actual=audio.get("codec_name"),
            message="Audio codec is AAC" if audio.get("codec_name") == "aac" else "Audio codec must be AAC",
        )
        _add_check(
            report,
            "audio.sample_rate",
            sample_rate == 32000,
            expected=32000,
            actual=sample_rate,
            message="Audio sample rate is 32 kHz" if sample_rate == 32000 else "Audio sample rate must be 32 kHz",
        )
        stereo_ok = channels == 2 and channel_layout == "stereo"
        _add_check(
            report,
            "audio.stereo",
            stereo_ok,
            expected={"channels": 2, "layout": "stereo"},
            actual={"channels": channels, "layout": channel_layout},
            message="Audio is stereo" if stereo_ok else "Audio must be two-channel stereo",
        )
        duration_ok = (
            audio_duration is not None
            and abs(audio_duration - config.expected_duration) <= config.duration_tolerance
        )
        _add_check(
            report,
            "audio.duration",
            duration_ok,
            expected={"seconds": config.expected_duration, "tolerance": config.duration_tolerance},
            actual=audio_duration,
            message="Audio duration matches" if duration_ok else "Audio duration does not match",
        )

    if video_duration is not None and audio_duration is not None:
        duration_delta = abs(video_duration - audio_duration)
        sync_ok = duration_delta <= config.duration_tolerance
        report["observed"]["av_duration_delta_seconds"] = duration_delta
        _add_check(
            report,
            "av.duration_alignment",
            sync_ok,
            expected={"maximum_delta_seconds": config.duration_tolerance},
            actual=duration_delta,
            message="Audio and video durations align" if sync_ok else "Audio and video durations are misaligned",
        )
        effective_video_start = video_start_time if video_start_time is not None else 0.0
        effective_audio_start = audio_start_time if audio_start_time is not None else 0.0
        start_delta = abs(effective_video_start - effective_audio_start)
        end_delta = abs(
            (effective_video_start + video_duration)
            - (effective_audio_start + audio_duration)
        )
        report["observed"]["av_start_delta_seconds"] = start_delta
        report["observed"]["av_end_delta_seconds"] = end_delta
        _add_check(
            report,
            "av.start_alignment",
            start_delta <= config.duration_tolerance,
            expected={"maximum_delta_seconds": config.duration_tolerance},
            actual=start_delta,
            message=(
                "Audio and video start times align"
                if start_delta <= config.duration_tolerance
                else "Audio and video start times are misaligned"
            ),
        )
        _add_check(
            report,
            "av.end_alignment",
            end_delta <= config.duration_tolerance,
            expected={"maximum_delta_seconds": config.duration_tolerance},
            actual=end_delta,
            message=(
                "Audio and video end times align"
                if end_delta <= config.duration_tolerance
                else "Audio and video end times are misaligned"
            ),
        )

    if video is not None and audio is not None:
        decode_result = _run_command(
            [
                ffmpeg,
                "-hide_banner",
                "-nostdin",
                "-nostats",
                "-v",
                "error",
                "-xerror",
                "-err_detect",
                "explode",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                "-progress",
                "pipe:1",
                "-f",
                "null",
                "-",
            ],
            config.timeout_seconds,
        )
        progress = parse_progress(decode_result.stdout)
        decoded_frames = _to_int(progress.get("frame"))
        decode_ok = (
            decode_result.returncode == 0
            and not decode_result.timed_out
            and decode_result.launch_error is None
            and not decode_result.stderr.strip()
            and progress.get("progress") == "end"
        )
        report["observed"]["decode"] = {
            "completed": decode_ok,
            "decoded_frames": decoded_frames,
            "decoded_duration_seconds": (_to_float(progress.get("out_time_us")) or 0.0) / 1_000_000,
            "duplicated_frames": _to_int(progress.get("dup_frames")),
            "dropped_frames": _to_int(progress.get("drop_frames")),
            **(_failed_command_details(decode_result) if not decode_ok else {}),
        }
        _add_check(
            report,
            "decode.complete",
            decode_ok,
            expected="full error-free video and audio decode",
            actual=report["observed"]["decode"],
            message="Full decode completed without errors" if decode_ok else "Full decode failed or emitted decode errors",
        )
        observed_frame_count = decoded_frames if decoded_frames is not None else probe_frame_count
        frame_count_ok = observed_frame_count == config.frames and (
            probe_frame_count is None or probe_frame_count == config.frames
        )
        _add_check(
            report,
            "video.frame_count",
            frame_count_ok,
            expected=config.frames,
            actual={"decoded": decoded_frames, "probed": probe_frame_count},
            message="Frame count matches" if frame_count_ok else "Frame count does not match",
        )

        black_result = _run_command(
            [
                ffmpeg,
                "-hide_banner",
                "-nostdin",
                "-nostats",
                "-v",
                "info",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-vf",
                f"blackframe=amount={config.black_pixel_percent:g}:threshold={config.black_luma_threshold}",
                "-an",
                "-f",
                "null",
                "-",
            ],
            config.timeout_seconds,
        )
        black_analysis_ok = (
            black_result.returncode == 0
            and not black_result.timed_out
            and black_result.launch_error is None
        )
        black_frames = parse_black_frames(black_result.stderr) if black_analysis_ok else []
        black_count = len(black_frames)
        report["observed"]["black_frames"] = {
            "analysis_completed": black_analysis_ok,
            "count": black_count if black_analysis_ok else None,
            "ratio": black_count / decoded_frames if black_analysis_ok and decoded_frames else None,
            "max_consecutive": _max_consecutive_frame_run(black_frames),
            "examples": black_frames[:20],
            "examples_truncated": max(0, black_count - 20),
            **(_failed_command_details(black_result) if not black_analysis_ok else {}),
        }
        _add_check(
            report,
            "video.black_analysis",
            black_analysis_ok,
            expected="completed black-frame analysis",
            actual=report["observed"]["black_frames"],
            message="Black-frame analysis completed" if black_analysis_ok else "Black-frame analysis failed",
        )
        black_ok = black_analysis_ok and black_count <= config.max_black_frames
        _add_check(
            report,
            "video.black_frames",
            black_ok,
            expected={"maximum": config.max_black_frames},
            actual=black_count if black_analysis_ok else None,
            message="No disallowed black frames found" if black_ok else "Disallowed near-black frames were found",
        )

        freeze_result = _run_command(
            [
                ffmpeg,
                "-hide_banner",
                "-nostdin",
                "-nostats",
                "-v",
                "info",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-vf",
                f"freezedetect=n={config.freeze_noise_db:g}dB:d={config.freeze_min_duration:g}",
                "-an",
                "-f",
                "null",
                "-",
            ],
            config.timeout_seconds,
        )
        freeze_analysis_ok = (
            freeze_result.returncode == 0
            and not freeze_result.timed_out
            and freeze_result.launch_error is None
        )
        freeze_events = (
            parse_freeze_events(
                freeze_result.stderr,
                media_duration=video_duration or config.expected_duration,
            )
            if freeze_analysis_ok
            else []
        )
        longest_freeze = max(
            (item["duration_seconds"] for item in freeze_events),
            default=0.0,
        )
        total_freeze = sum(item["duration_seconds"] for item in freeze_events)
        report["observed"]["freeze_events"] = {
            "analysis_completed": freeze_analysis_ok,
            "count": len(freeze_events) if freeze_analysis_ok else None,
            "longest_seconds": longest_freeze if freeze_analysis_ok else None,
            "total_seconds": total_freeze if freeze_analysis_ok else None,
            "examples": freeze_events[:20],
            "examples_truncated": max(0, len(freeze_events) - 20),
            **(_failed_command_details(freeze_result) if not freeze_analysis_ok else {}),
        }
        _add_check(
            report,
            "video.freeze_analysis",
            freeze_analysis_ok,
            expected="completed frozen-video analysis",
            actual=report["observed"]["freeze_events"],
            message="Frozen-video analysis completed" if freeze_analysis_ok else "Frozen-video analysis failed",
        )
        freeze_ok = freeze_analysis_ok and longest_freeze <= config.max_freeze_duration
        _add_check(
            report,
            "video.freeze_duration",
            freeze_ok,
            expected={"maximum_seconds": config.max_freeze_duration},
            actual=longest_freeze if freeze_analysis_ok else None,
            message="No disallowed frozen interval found" if freeze_ok else "A frozen interval exceeds the configured limit",
        )

        audio_result = _run_command(
            [
                ffmpeg,
                "-hide_banner",
                "-nostdin",
                "-nostats",
                "-v",
                "info",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-af",
                "astats=metadata=0:reset=0,ebur128=peak=true:framelog=quiet",
                "-vn",
                "-f",
                "null",
                "-",
            ],
            config.timeout_seconds,
        )
        audio_metrics = parse_audio_analysis(audio_result.stderr)
        required_audio_metrics = (
            "sample_peak_dbfs",
            "nan_count",
            "inf_count",
            "true_peak_dbfs",
        )
        audio_analysis_ok = (
            audio_result.returncode == 0
            and not audio_result.timed_out
            and audio_result.launch_error is None
            and all(audio_metrics[key] is not None for key in required_audio_metrics)
        )
        serializable_audio_metrics = {key: _json_number(value) for key, value in audio_metrics.items()}
        report["observed"]["audio_analysis"] = {
            "analysis_completed": audio_analysis_ok,
            **serializable_audio_metrics,
            **(_failed_command_details(audio_result) if not audio_analysis_ok else {}),
        }
        _add_check(
            report,
            "audio.analysis",
            audio_analysis_ok,
            expected="completed astats and EBU R128 analysis",
            actual=report["observed"]["audio_analysis"],
            message="Audio analysis completed" if audio_analysis_ok else "Audio analysis failed",
        )

        nan_count = audio_metrics["nan_count"]
        inf_count = audio_metrics["inf_count"]
        samples_valid = (
            audio_analysis_ok
            and nan_count is not None
            and inf_count is not None
            and math.isfinite(nan_count)
            and math.isfinite(inf_count)
            and nan_count == 0
            and inf_count == 0
        )
        _add_check(
            report,
            "audio.samples_finite",
            samples_valid,
            expected={"nan_count": 0, "inf_count": 0},
            actual={"nan_count": _json_number(nan_count), "inf_count": _json_number(inf_count)},
            message="Decoded audio samples are finite" if samples_valid else "Decoded audio contains NaN or infinite samples",
        )

        sample_peak = audio_metrics["sample_peak_dbfs"]
        true_peak = audio_metrics["true_peak_dbfs"]
        sample_peak_ok = sample_peak is not None and (
            sample_peak == -math.inf
            or (math.isfinite(sample_peak) and sample_peak < config.max_sample_peak_dbfs)
        )
        true_peak_ok = true_peak is not None and (
            true_peak == -math.inf
            or (math.isfinite(true_peak) and true_peak <= config.max_true_peak_dbfs)
        )
        clipping_ok = audio_analysis_ok and samples_valid and sample_peak_ok and true_peak_ok
        _add_check(
            report,
            "audio.clipping",
            clipping_ok,
            expected={
                "sample_peak_below_dbfs": config.max_sample_peak_dbfs,
                "true_peak_at_or_below_dbfs": config.max_true_peak_dbfs,
            },
            actual={
                "sample_peak_dbfs": _json_number(sample_peak),
                "true_peak_dbfs": _json_number(true_peak),
                "abs_peak_count": _json_number(audio_metrics["abs_peak_count"]),
            },
            message="No clipping indicators found" if clipping_ok else "Audio clipping indicators exceed the configured limits",
        )

        if config.min_sample_peak_dbfs is not None:
            minimum_peak_ok = (
                sample_peak is not None
                and math.isfinite(sample_peak)
                and sample_peak >= config.min_sample_peak_dbfs
            )
            _add_check(
                report,
                "audio.minimum_sample_peak",
                minimum_peak_ok,
                expected={"at_least_dbfs": config.min_sample_peak_dbfs},
                actual=_json_number(sample_peak),
                message=(
                    "Audio sample peak is high enough for the requested content"
                    if minimum_peak_ok
                    else "Audio is quieter than the configured minimum sample peak"
                ),
            )

        if config.min_rms_dbfs is not None:
            rms_level = audio_metrics["rms_dbfs"]
            minimum_rms_ok = (
                rms_level is not None
                and math.isfinite(rms_level)
                and rms_level >= config.min_rms_dbfs
            )
            _add_check(
                report,
                "audio.minimum_rms",
                minimum_rms_ok,
                expected={"at_least_dbfs": config.min_rms_dbfs},
                actual=_json_number(rms_level),
                message=(
                    "Audio RMS is high enough for the requested content"
                    if minimum_rms_ok
                    else "Audio is quieter than the configured minimum RMS"
                ),
            )

        if config.contact_sheet is not None:
            contact_path = config.contact_sheet.expanduser().resolve()
            try:
                contact_path.parent.mkdir(parents=True, exist_ok=True)
                contact_filter, contact_indices = build_contact_sheet_filter(config)
                contact_result = _run_command(
                    [
                        ffmpeg,
                        "-hide_banner",
                        "-nostdin",
                        "-nostats",
                        "-v",
                        "error",
                        "-y",
                        "-i",
                        str(path),
                        "-map",
                        "0:v:0",
                        "-vf",
                        contact_filter,
                        "-frames:v",
                        "1",
                        "-fps_mode",
                        "vfr",
                        str(contact_path),
                    ],
                    config.timeout_seconds,
                )
                contact_ok = (
                    contact_result.returncode == 0
                    and not contact_result.timed_out
                    and contact_result.launch_error is None
                    and contact_path.is_file()
                    and contact_path.stat().st_size > 0
                )
                report["observed"]["contact_sheet"] = {
                    "path": str(contact_path),
                    "sampled_frames": contact_indices,
                    "bytes": contact_path.stat().st_size if contact_ok else None,
                    **(_failed_command_details(contact_result) if not contact_ok else {}),
                }
            except OSError as error:
                contact_ok = False
                report["observed"]["contact_sheet"] = {
                    "path": str(contact_path),
                    "sampled_frames": [],
                    "error": str(error),
                }
            _add_check(
                report,
                "video.contact_sheet",
                contact_ok,
                expected="readable evenly sampled contact sheet",
                actual=report["observed"]["contact_sheet"],
                message="Contact sheet generated" if contact_ok else "Contact sheet generation failed",
            )
    else:
        _add_check(
            report,
            "decode.complete",
            False,
            expected="video and audio streams available for full decode",
            actual={"video_present": video is not None, "audio_present": audio is not None},
            message="Full decode checks require both video and audio streams",
        )

    return _finish_report(report, started)


def _finish_report(report: dict[str, Any], started: float) -> dict[str, Any]:
    report["elapsed_seconds"] = round(time.perf_counter() - started, 6)
    report["errors"] = [
        {"check": item["name"], "message": item["message"]}
        for item in report["checks"]
        if not item["ok"]
    ]
    report["ok"] = not report["errors"]
    return report


def _write_report(report: dict[str, Any], *, compact: bool, report_path: Path | None) -> None:
    rendered = json.dumps(
        report,
        ensure_ascii=False,
        allow_nan=False,
        indent=None if compact else 2,
        separators=(",", ":") if compact else None,
    )
    if report_path is not None:
        destination = report_path.expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = ValidationConfig(
        input_path=args.input,
        width=args.width,
        height=args.height,
        fps=args.fps,
        frames=args.frames,
        duration=args.duration,
        fps_tolerance=args.fps_tolerance,
        duration_tolerance=args.duration_tolerance,
        max_black_frames=args.max_black_frames,
        black_pixel_percent=args.black_pixel_percent,
        black_luma_threshold=args.black_luma_threshold,
        freeze_noise_db=args.freeze_noise_db,
        freeze_min_duration=args.freeze_min_duration,
        max_freeze_duration=args.max_freeze_duration,
        max_sample_peak_dbfs=args.max_sample_peak_dbfs,
        max_true_peak_dbfs=args.max_true_peak_dbfs,
        min_sample_peak_dbfs=args.min_sample_peak_dbfs,
        min_rms_dbfs=args.min_rms_dbfs,
        contact_sheet=args.contact_sheet,
        sample_count=args.sample_count,
        sample_columns=args.sample_columns,
        sample_thumb_width=args.sample_thumb_width,
        sample_thumb_height=args.sample_thumb_height,
        timeout_seconds=args.timeout,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
    )
    report = validate_video(config)
    try:
        _write_report(report, compact=args.compact, report_path=args.report)
    except OSError as error:
        report["ok"] = False
        report["errors"].append({"check": "report.write", "message": str(error)})
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
        return 2
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
