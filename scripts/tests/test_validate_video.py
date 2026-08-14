from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path


SCRIPT_PATH = Path(__file__).parents[1] / "validate-video.py"
SPEC = importlib.util.spec_from_file_location("validate_video", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
validate_video = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = validate_video
SPEC.loader.exec_module(validate_video)


def test_defaults_describe_the_h3_acceptance_clip() -> None:
    parser = validate_video.build_parser()
    args = parser.parse_args(("output.mp4",))
    config = validate_video.ValidationConfig(
        input_path=args.input,
        width=args.width,
        height=args.height,
        fps=args.fps,
        frames=args.frames,
        duration=args.duration,
    )

    assert (config.width, config.height, config.frames, config.fps) == (864, 480, 124, 24.0)
    assert math.isclose(config.expected_duration, 124 / 24)


def test_parse_frame_rate_handles_ffprobe_rationals() -> None:
    assert validate_video.parse_frame_rate("24/1") == 24.0
    assert math.isclose(validate_video.parse_frame_rate("24000/1001"), 23.976023976023978)
    assert validate_video.parse_frame_rate("0/0") is None
    assert validate_video.parse_frame_rate("N/A") is None


def test_parse_progress_uses_final_ffmpeg_values() -> None:
    progress = validate_video.parse_progress(
        "frame=48\nprogress=continue\nframe=124\nout_time_us=5166667\nprogress=end\n"
    )

    assert progress["frame"] == "124"
    assert progress["out_time_us"] == "5166667"
    assert progress["progress"] == "end"


def test_parse_black_frames_and_consecutive_run() -> None:
    log = """
    [Parsed_blackframe_0] frame:0 pblack:99 pts:0 t:0.000000 type:I
    [Parsed_blackframe_0] frame:1 pblack:100 pts:512 t:0.041667 type:P
    [Parsed_blackframe_0] frame:9 pblack:98 pts:4608 t:0.375000 type:P
    """

    frames = validate_video.parse_black_frames(log)

    assert frames == [
        {"frame": 0, "pblack": 99.0},
        {"frame": 1, "pblack": 100.0},
        {"frame": 9, "pblack": 98.0},
    ]
    assert validate_video._max_consecutive_frame_run(frames) == 2


def test_parse_freeze_events_including_freeze_through_eof() -> None:
    log = """
    [freezedetect] lavfi.freezedetect.freeze_start: 1.25
    [freezedetect] lavfi.freezedetect.freeze_duration: 0.5
    [freezedetect] lavfi.freezedetect.freeze_end: 1.75
    [freezedetect] lavfi.freezedetect.freeze_start: 9.5
    """

    events = validate_video.parse_freeze_events(log, media_duration=10.125)

    assert events == [
        {"start_seconds": 1.25, "end_seconds": 1.75, "duration_seconds": 0.5},
        {"start_seconds": 9.5, "end_seconds": 10.125, "duration_seconds": 0.625},
    ]


def test_contact_sheet_samples_first_middle_and_last_frames() -> None:
    config = validate_video.ValidationConfig(
        input_path=Path("output.mp4"),
        width=720,
        height=1280,
        frames=243,
        sample_count=12,
        sample_columns=4,
    )

    filter_graph, indices = validate_video.build_contact_sheet_filter(config)

    assert indices[0] == 0
    assert indices[-1] == 242
    assert len(indices) == 12
    assert "tile=4x3:nb_frames=12" in filter_graph
    assert "eq(n\\,0)" in filter_graph
    assert "eq(n\\,242)" in filter_graph


def test_parse_audio_analysis_uses_overall_metrics_and_true_peak() -> None:
    log = """
    [Parsed_astats_0] Channel: 1
    [Parsed_astats_0] Peak level dB: -8.0
    [Parsed_astats_0] Overall
    [Parsed_astats_0] Peak level dB: -1.25
    [Parsed_astats_0] RMS level dB: -18.5
    [Parsed_astats_0] Abs Peak count: 2.0
    [Parsed_astats_0] Number of samples: 165888
    [Parsed_astats_0] Number of NaNs: 0.0
    [Parsed_astats_0] Number of Infs: 0.0
    [Parsed_astats_0] Number of denormals: 0.0
    [Parsed_ebur128_1] Summary:

      True peak:
        Peak:       -1.1 dBFS
    """

    metrics = validate_video.parse_audio_analysis(log)

    assert metrics == {
        "sample_peak_dbfs": -1.25,
        "rms_dbfs": -18.5,
        "abs_peak_count": 2.0,
        "sample_count": 165888.0,
        "nan_count": 0.0,
        "inf_count": 0.0,
        "denormal_count": 0.0,
        "true_peak_dbfs": -1.1,
    }


def test_parse_audio_analysis_preserves_silence_as_negative_infinity() -> None:
    log = """
    [Parsed_astats_0] Overall
    [Parsed_astats_0] Peak level dB: -inf
    [Parsed_astats_0] Number of NaNs: 0
    [Parsed_astats_0] Number of Infs: 0
    [Parsed_ebur128_1] Summary:
      True peak:
        Peak:       -inf dBFS
    """

    metrics = validate_video.parse_audio_analysis(log)

    assert metrics["sample_peak_dbfs"] == -math.inf
    assert metrics["true_peak_dbfs"] == -math.inf
    assert validate_video._json_number(metrics["true_peak_dbfs"]) == "-inf"
