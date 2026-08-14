from __future__ import annotations

import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from h3_engine.direct_runtime import (
    DirectH3Runtime,
    DirectModelFiles,
    _quantization_backend_metrics,
    _reset_quantization_backend_metrics,
)


def test_quantization_backend_metrics_snapshot_loaded_modules(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "shared.qtypes.int8_convrot",
        types.SimpleNamespace(
            int8_convrot_backend_status=lambda: {
                "selected_backend": "comfy-kitchen",
                "fused_path_used": True,
                "runtime_error": None,
            }
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "shared.qtypes.nvfp4",
        types.SimpleNamespace(
            nvfp4_backend_status=lambda: {
                "selected_backend": "comfy",
                "kernel_available": True,
                "fallback_reason": None,
            }
        ),
    )

    metrics = _quantization_backend_metrics()

    assert metrics["int8_convrot_backend_status"]["fused_path_used"] is True
    assert metrics["nvfp4_backend_status"]["selected_backend"] == "comfy"


def test_quantization_backend_metrics_does_not_import_missing_modules(monkeypatch):
    monkeypatch.delitem(sys.modules, "shared.qtypes.int8_convrot", raising=False)
    monkeypatch.delitem(sys.modules, "shared.qtypes.nvfp4", raising=False)
    monkeypatch.delitem(sys.modules, "models.minimax_h3.transformer", raising=False)

    assert _quantization_backend_metrics() == {}


def test_reset_quantization_backend_metrics_only_touches_loaded_modules(monkeypatch):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "shared.qtypes.int8_convrot",
        types.SimpleNamespace(reset_int8_convrot_job_metrics=lambda: calls.append("int8")),
    )
    monkeypatch.setitem(
        sys.modules,
        "shared.qtypes.nvfp4",
        types.SimpleNamespace(reset_nvfp4_job_metrics=lambda: calls.append("nvfp4")),
    )

    _reset_quantization_backend_metrics()

    assert calls == ["int8", "nvfp4"]


def test_cuda_memory_snapshot_only_counts_reclaimable_reserved_bytes():
    mib = 1024 * 1024
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda: (1000 * mib, 16000 * mib),
            memory_reserved=lambda: 4000 * mib,
            memory_allocated=lambda: 3500 * mib,
        )
    )

    snapshot = DirectH3Runtime._cuda_memory_snapshot(fake_torch)

    assert snapshot == {
        "free_mb": 1000,
        "effective_free_mb": 1500,
        "total_mb": 16000,
        "torch_reserved_mb": 4000,
        "torch_allocated_mb": 3500,
        "torch_reclaimable_reserved_mb": 500,
    }


def test_compat_runtime_policy_uses_adaptive_vram_budget_above_mmgp_double_buffer_floor():
    _, policy = DirectH3Runtime._runtime_policy(
        {"acceleration_mode": "comfyui_compat", "comfyui_compat": True},
        cuda_memory={
            "free_mb": 15174,
            "effective_free_mb": 15174,
            "total_mb": 16310,
            "torch_reserved_mb": 0,
        },
    )

    assert policy["transformer_budget"] == 6144
    assert policy["transformer_budget"] > policy["transformer_double_buffer_floor_mb"]
    assert policy["transformer_budget_source"] == "adaptive_cuda_free_vram"
    assert policy["transformer_budget_reason"] == "free_vram_supports_recurrent_block_preload"
    assert policy["vram_headroom_mb"] == 2560
    assert policy["text_encoder_budget"] == 1536


def test_compat_runtime_policy_falls_back_when_free_vram_cannot_preserve_headroom():
    _, policy = DirectH3Runtime._runtime_policy(
        {"acceleration_mode": "comfyui_compat", "comfyui_compat": True},
        cuda_memory={
            "free_mb": 7000,
            "effective_free_mb": 7000,
            "total_mb": 16310,
            "torch_reserved_mb": 0,
        },
    )

    assert policy["transformer_budget"] == 1200
    assert policy["transformer_budget_reason"] == "low_free_vram_safe_fallback"


def test_explicit_transformer_budget_wins_over_adaptive_policy():
    _, policy = DirectH3Runtime._runtime_policy(
        {
            "acceleration_mode": "comfyui_compat",
            "comfyui_compat": True,
            "mmgp_transformer_budget": 3072,
        },
        cuda_memory={"free_mb": 15174, "effective_free_mb": 15174, "total_mb": 16310},
    )

    assert policy["transformer_budget"] == 3072
    assert policy["transformer_budget_source"] == "explicit_setting"


def test_resident_pipeline_ignores_only_adaptive_free_vram_budget_drift(tmp_path):
    files_on_disk = []
    for name in ("transformer.safetensors", "text.safetensors", "video.safetensors", "audio.safetensors"):
        path = tmp_path / name
        path.write_bytes(name.encode("ascii"))
        files_on_disk.append(path)
    files = DirectModelFiles(*files_on_disk)
    settings = {"acceleration_mode": "comfyui_compat", "comfyui_compat": True}
    loaded_key, loaded_policy = DirectH3Runtime._runtime_policy(
        settings,
        cuda_memory={"free_mb": 15174, "effective_free_mb": 15174, "total_mb": 16310},
    )
    requested_key, requested_policy = DirectH3Runtime._runtime_policy(
        settings,
        cuda_memory={"free_mb": 7000, "effective_free_mb": 7000, "total_mb": 16310},
    )
    assert loaded_policy["transformer_budget"] == 6144
    assert requested_policy["transformer_budget"] == 1200

    runtime = _runtime(tmp_path)
    pipeline = types.SimpleNamespace()
    runtime._pipeline = pipeline
    runtime._loaded_key = files.cache_key()
    runtime._loaded_policy_key = loaded_key
    runtime._loaded_runtime_policy = dict(loaded_policy)

    for _ in range(2):
        result = runtime._load_pipeline(
            files,
            profile_no=4,
            settings=settings,
            runtime_policy=requested_policy,
            policy_key=requested_key,
        )
        assert result is pipeline
        assert runtime._last_pipeline_cache_hit is True
        assert runtime._loaded_runtime_policy["transformer_budget"] == 6144


def test_two_warm_jobs_report_current_pipeline_and_lora_cache_hits(tmp_path, monkeypatch):
    @contextmanager
    def attention_config_shared_state(_mode: str):
        yield

    runtime = DirectH3Runtime(
        root=tmp_path,
        model_module=types.SimpleNamespace(),
        attention_module=types.SimpleNamespace(attention_config_shared_state=attention_config_shared_state),
        files_locator=types.SimpleNamespace(),
    )
    transformer = types.SimpleNamespace(cache=None)
    pipeline = types.SimpleNamespace(
        transformer=transformer,
        _h3_turbo_quantized_merge=types.SimpleNamespace(
            applied=True,
            merged_pairs=208,
            cache_hit=False,
            device="cuda:0",
            seconds=14.519,
            reason=None,
        ),
    )
    pipeline.generate = lambda **_kwargs: {
        "x": np.zeros((1,), dtype=np.float32),
        "audio": np.zeros((1, 2), dtype=np.float32),
    }

    def load_pipeline(*_args, **kwargs):
        runtime._pipeline = pipeline
        runtime._last_pipeline_cache_hit = True
        runtime._loaded_runtime_policy = dict(kwargs["runtime_policy"])
        return pipeline

    monkeypatch.setattr(runtime, "_load_pipeline", load_pipeline)
    monkeypatch.setattr(
        runtime,
        "_prepare_inputs",
        lambda *_args: {
            "image_start": None,
            "image_end": None,
            "image_refs": None,
            "video_guide": None,
            "video_guide2": None,
            "video_guide3": None,
            "audio_guide": None,
            "audio_guide2": None,
            "audio_guide3": None,
            "width": 544,
            "height": 960,
        },
    )
    monkeypatch.setattr(runtime, "_write_outputs", lambda *_args, **_kwargs: (str(tmp_path / "warm.mp4"),))
    settings = {
        "prompt": "warm cache test",
        "num_inference_steps": 4,
        "video_length": 121,
        "seed": 1,
        "acceleration_mode": "comfyui_compat",
        "comfyui_compat": True,
        "override_attention": "sdpa",
    }
    missing = tmp_path / "unused.safetensors"

    for index in range(2):
        outcome = runtime.generate(
            settings=settings,
            model_files=DirectModelFiles(missing, missing, missing, missing),
            output_dir=tmp_path / f"output-{index}",
            request_id=f"warm-{index}",
        )
        assert outcome.success is True
        assert outcome.metrics["pipeline_cache_hit"] is True
        assert outcome.metrics["turbo_lora_quantized_merge_cache_hit"] is True
        assert outcome.metrics["turbo_lora_quantized_merge_pipeline_cache_hit"] is True
        assert outcome.metrics["turbo_lora_quantized_merge_seconds"] == 0.0


def test_comfy_attention_scope_limits_sage_to_main_dit_blocks(tmp_path):
    selected: list[str] = []

    @contextmanager
    def attention_config_shared_state(mode: str):
        selected.append(mode)
        yield mode

    runtime = DirectH3Runtime(
        root=tmp_path,
        model_module=types.SimpleNamespace(),
        attention_module=types.SimpleNamespace(attention_config_shared_state=attention_config_shared_state),
        files_locator=types.SimpleNamespace(),
    )
    transformer = types.SimpleNamespace(
        _h3_main_attention_mode=None,
        _h3_comfyui_fused_rms_rope=False,
    )
    pipeline = types.SimpleNamespace(transformer=transformer)

    with runtime._pipeline_attention_scope(pipeline, "sage2", True):
        assert transformer._h3_main_attention_mode == "sage2"
        assert transformer._h3_comfyui_fused_rms_rope is True

    assert selected == ["sdpa"]
    assert transformer._h3_main_attention_mode is None
    assert transformer._h3_comfyui_fused_rms_rope is False
    assert runtime._attention_scope_metrics("sage2", True) == {
        "attention_scope": "main_dit_blocks_only",
        "dit_attention": "sage2",
        "non_dit_attention": "sdpa",
        "dit_fused_rms_rope": True,
    }


def test_mmgp_residency_metrics_report_actual_preloaded_blocks():
    mib = 1024 * 1024
    offload_object = types.SimpleNamespace(
        blocks_of_modules_sizes={
            "transformer": 173 * mib,
            "transformer/blocks0": 616 * mib,
            "transformer/blocks1": 612 * mib,
            "text_encoder": 742 * mib,
            "text_encoder/layers0": 262 * mib,
        },
        preloaded_blocks_per_model={
            "transformer": {"blocks3": 616 * mib, "blocks11": 612 * mib},
            "text_encoder": {"layers2": 262 * mib},
        },
    )

    metrics = DirectH3Runtime._mmgp_residency_metrics(offload_object)

    assert metrics["mmgp_transformer_base_mb"] == 173.0
    assert metrics["mmgp_transformer_preloaded_blocks"] == 2
    assert metrics["mmgp_transformer_preloaded_mb"] == 1228.0
    assert metrics["mmgp_transformer_max_shuttle_mb"] == 616.0
    assert metrics["mmgp_text_encoder_preloaded_blocks"] == 1


class _FakeFrame:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def detach(self) -> "_FakeFrame":
        return self

    def to(self, **_kwargs: Any) -> "_FakeFrame":
        return self

    def clone(self) -> "_FakeFrame":
        return _FakeFrame(self.payload)

    def permute(self, *_dims: int) -> "_FakeFrame":
        return self

    def add_(self, _value: float) -> "_FakeFrame":
        return self

    def mul_(self, _value: float) -> "_FakeFrame":
        return self

    def round_(self) -> "_FakeFrame":
        return self

    def clamp_(self, _minimum: int, _maximum: int) -> "_FakeFrame":
        return self

    def byte(self) -> "_FakeFrame":
        return self

    def contiguous(self) -> "_FakeFrame":
        return self

    def numpy(self) -> np.ndarray:
        return np.frombuffer(self.payload, dtype=np.uint8)


class _FakeVideoTensor:
    ndim = 4

    def __init__(self, frames: list[bytes], *, width: int = 2, height: int = 2) -> None:
        self.frames = frames
        self.shape = (3, len(frames), height, width)

    def __getitem__(self, key: tuple[slice, int]) -> _FakeFrame:
        return _FakeFrame(self.frames[key[1]])


class _CaptureStdin:
    def __init__(self) -> None:
        self.data = bytearray()
        self.closed = False

    def write(self, payload: bytes) -> int:
        self.data.extend(payload)
        return len(payload)

    def close(self) -> None:
        self.closed = True


class _FakeMuxProcess:
    def __init__(self, command: list[str]) -> None:
        self.command = command
        self.stdin = _CaptureStdin()
        self.returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        Path(self.command[-1]).write_bytes(b"fake-mp4")
        self.returncode = 0
        return 0

    def terminate(self) -> None:
        self.returncode = -15

    def kill(self) -> None:
        self.returncode = -9


def _runtime(tmp_path: Path) -> DirectH3Runtime:
    return DirectH3Runtime(
        root=tmp_path,
        model_module=types.SimpleNamespace(),
        attention_module=types.SimpleNamespace(),
        files_locator=types.SimpleNamespace(),
    )


def _install_mux_fakes(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    captured: dict[str, Any] = {"soundfile_writes": []}

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = object()
    fake_torch.is_tensor = lambda value: isinstance(value, _FakeVideoTensor)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fake_soundfile = types.ModuleType("soundfile")

    def write(path: str | Path, audio: np.ndarray, sample_rate: int, **kwargs: Any) -> None:
        captured["soundfile_writes"].append((audio.shape, sample_rate, kwargs))
        Path(path).write_bytes(b"fake-wav")

    fake_soundfile.write = write
    monkeypatch.setitem(sys.modules, "soundfile", fake_soundfile)

    def popen(command: list[str], **_kwargs: Any) -> _FakeMuxProcess:
        process = _FakeMuxProcess(command)
        captured["process"] = process
        return process

    monkeypatch.setattr("h3_engine.direct_runtime.subprocess.Popen", popen)
    return captured


def _option(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def test_write_outputs_enforces_exact_frames_and_audio_padding(tmp_path, monkeypatch):
    captured = _install_mux_fakes(monkeypatch)
    runtime = _runtime(tmp_path)
    monkeypatch.setattr(runtime, "_ffmpeg_tools", lambda: ("ffmpeg", "ffprobe"))
    frame_payloads = [bytes([index]) * 12 for index in (1, 2, 3)]

    generated = runtime._write_outputs(
        {"x": _FakeVideoTensor(frame_payloads), "audio": np.zeros((20, 2), dtype=np.float32), "audio_sampling_rate": 32000},
        tmp_path,
        "exact",
        2,
        2,
        3,
        None,
    )

    process = captured["process"]
    assert bytes(process.stdin.data) == b"".join(frame_payloads)
    assert process.stdin.closed
    assert _option(process.command, "-af") == "apad"
    assert _option(process.command, "-t") == "0.125000000"
    assert _option(process.command, "-frames:v") == "3"
    assert _option(process.command, "-preset") == "slow"
    assert _option(process.command, "-crf") == "16"
    assert _option(process.command, "-tune") == "film"
    assert _option(process.command, "-colorspace") == "bt709"
    assert _option(process.command, "-movflags") == "+faststart"
    assert "-vf" not in process.command
    assert "-shortest" not in process.command
    assert captured["soundfile_writes"] == [((20, 2), 32000, {"subtype": "FLOAT", "format": "WAV"})]
    assert generated == (str(tmp_path / "h3-exact.mp4"), str(tmp_path / "h3-exact.wav"))
    assert all(Path(path).is_file() for path in generated)


def test_release_pipeline_releases_mmGP_state_and_clears_runtime_cache(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path)
    released = []

    class FakeOffload:
        shared_state = {"_cache": object(), "other": object()}

        @staticmethod
        def flush_torch_caches():
            released.append("flush")

    fake_mmgp = types.ModuleType("mmgp")
    fake_mmgp.offload = FakeOffload
    monkeypatch.setitem(sys.modules, "mmgp", fake_mmgp)

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    offload_object = types.SimpleNamespace(release=lambda: released.append("release"))
    runtime._pipeline = object()
    runtime._offload_object = offload_object
    runtime._loaded_key = ("loaded",)
    runtime._loaded_policy_key = ("policy",)
    runtime._loaded_runtime_policy = {"transformer_budget": 6144}
    runtime._last_pipeline_cache_hit = True

    runtime._release_pipeline()

    assert released == ["release", "flush"]
    assert runtime._pipeline is None
    assert runtime._offload_object is None
    assert runtime._loaded_key is None
    assert runtime._loaded_policy_key is None
    assert runtime._loaded_runtime_policy is None
    assert runtime._last_pipeline_cache_hit is False
    assert "_cache" not in FakeOffload.shared_state
    assert "other" in FakeOffload.shared_state

    released.clear()
    runtime._pipeline = object()
    runtime._offload_object = types.SimpleNamespace(
        release=lambda: (_ for _ in ()).throw(RuntimeError("synthetic release failure")),
    )
    runtime._release_pipeline()
    assert released == ["flush"]


def test_write_outputs_uses_comfyui_crf_without_resizing_native_canvas(tmp_path, monkeypatch):
    captured = _install_mux_fakes(monkeypatch)
    runtime = _runtime(tmp_path)
    monkeypatch.setattr(runtime, "_ffmpeg_tools", lambda: ("ffmpeg", "ffprobe"))

    runtime._write_outputs(
        {
            "x": _FakeVideoTensor([bytes([1]) * 12], width=544, height=960),
            "audio": np.zeros((4, 2), dtype=np.float32),
        },
        tmp_path,
        "comfy-native",
        544,
        960,
        1,
        None,
        "auto",
        comfyui_compat=True,
    )

    command = captured["process"].command
    assert _option(command, "-crf") == "19"
    assert "-vf" not in command


@pytest.mark.parametrize(
    ("width", "height", "expected_filter"),
    [
        (1280, 704, "scale=1280:720:flags=lanczos"),
        (704, 1280, "scale=720:1280:flags=lanczos"),
    ],
)
def test_write_outputs_delivers_standard_720p_dimensions(tmp_path, monkeypatch, width, height, expected_filter):
    captured = _install_mux_fakes(monkeypatch)
    runtime = _runtime(tmp_path)
    monkeypatch.setattr(runtime, "_ffmpeg_tools", lambda: ("ffmpeg", "ffprobe"))

    runtime._write_outputs(
        {
            "x": _FakeVideoTensor([bytes([1]) * 12], width=width, height=height),
            "audio": np.zeros((4, 2), dtype=np.float32),
        },
        tmp_path,
        "720p",
        width,
        height,
        1,
        None,
    )

    assert _option(captured["process"].command, "-vf") == expected_filter


@pytest.mark.parametrize(
    ("width", "height", "expected_filter"),
    [
        (960, 544, "scale=1280:720:force_original_aspect_ratio=increase:flags=lanczos,crop=1280:720"),
        (1024, 576, "scale=1280:720:force_original_aspect_ratio=increase:flags=lanczos,crop=1280:720"),
        (864, 480, "scale=1280:720:force_original_aspect_ratio=increase:flags=lanczos,crop=1280:720"),
        (544, 960, "scale=720:1280:force_original_aspect_ratio=increase:flags=lanczos,crop=720:1280"),
        (576, 1024, "scale=720:1280:force_original_aspect_ratio=increase:flags=lanczos,crop=720:1280"),
        (480, 864, "scale=720:1280:force_original_aspect_ratio=increase:flags=lanczos,crop=720:1280"),
    ],
)
def test_write_outputs_uses_lanczos_cover_crop_for_fast_720p_delivery(
    tmp_path,
    monkeypatch,
    width,
    height,
    expected_filter,
):
    captured = _install_mux_fakes(monkeypatch)
    runtime = _runtime(tmp_path)
    monkeypatch.setattr(runtime, "_ffmpeg_tools", lambda: ("ffmpeg", "ffprobe"))

    runtime._write_outputs(
        {
            "x": _FakeVideoTensor([bytes([1]) * 12], width=width, height=height),
            "audio": np.zeros((4, 2), dtype=np.float32),
        },
        tmp_path,
        "fast-720p",
        width,
        height,
        1,
        None,
        "720p_cover",
    )

    assert _option(captured["process"].command, "-vf") == expected_filter


def test_720p_cover_rejects_unapproved_internal_canvas():
    with pytest.raises(ValueError, match="720p_cover requires an internal canvas"):
        DirectH3Runtime._delivery_resolution(704, 1280, "720p_cover")


def test_write_outputs_repeats_last_frame_when_decoder_is_one_short(tmp_path, monkeypatch):
    captured = _install_mux_fakes(monkeypatch)
    runtime = _runtime(tmp_path)
    monkeypatch.setattr(runtime, "_ffmpeg_tools", lambda: ("ffmpeg", "ffprobe"))
    first = bytes([11]) * 12
    last = bytes([22]) * 12

    runtime._write_outputs(
        {"x": _FakeVideoTensor([first, last]), "audio": np.zeros((4, 2), dtype=np.float32)},
        tmp_path,
        "one-short",
        2,
        2,
        3,
        None,
    )

    assert bytes(captured["process"].stdin.data) == first + last + last


@pytest.mark.parametrize("actual_frames", [2, 5])
def test_write_outputs_rejects_frame_counts_outside_one_frame_tolerance(tmp_path, monkeypatch, actual_frames):
    captured = _install_mux_fakes(monkeypatch)
    runtime = _runtime(tmp_path)

    with pytest.raises(RuntimeError, match=rf"returned {actual_frames} frames; expected 4"):
        runtime._write_outputs(
            {
                "x": _FakeVideoTensor([bytes([index]) * 12 for index in range(actual_frames)]),
                "audio": np.zeros((4, 2), dtype=np.float32),
            },
            tmp_path,
            "invalid-count",
            2,
            2,
            4,
            None,
        )

    assert "process" not in captured
    assert captured["soundfile_writes"] == []
