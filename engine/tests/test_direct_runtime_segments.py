from __future__ import annotations

import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from h3_engine.direct_runtime import DirectH3Runtime, DirectModelFiles, _plan_generation_segments


VENDOR_MAX_FRAMES = 481


class _FakeVideoTensor:
    def __init__(self, frames: int, *, height: int = 2, width: int = 2) -> None:
        self._array = np.zeros((3, frames, height, width), dtype=np.float32)

    @classmethod
    def from_array(cls, value: np.ndarray) -> "_FakeVideoTensor":
        instance = cls.__new__(cls)
        instance._array = value
        return instance

    @property
    def shape(self) -> tuple[int, ...]:
        return self._array.shape

    @property
    def ndim(self) -> int:
        return self._array.ndim

    def __getitem__(self, key: Any) -> Any:
        value = self._array[key]
        return self.from_array(value) if isinstance(value, np.ndarray) and value.ndim == 4 else value

    def detach(self) -> "_FakeVideoTensor":
        return self

    def cpu(self) -> "_FakeVideoTensor":
        return self

    def contiguous(self) -> "_FakeVideoTensor":
        return self

    def clone(self) -> "_FakeVideoTensor":
        return self.from_array(self._array.copy())

    def to(self, *_args: Any, **_kwargs: Any) -> "_FakeVideoTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._array

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self._array, dtype=dtype)


class _FakePipeline:
    def __init__(self) -> None:
        self.transformer = types.SimpleNamespace(cache=None)
        self.calls: list[dict[str, Any]] = []
        self._interrupt = False

    def generate(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(dict(kwargs))
        steps = int(kwargs["sampling_steps"])
        callback = kwargs["callback"]
        callback(-1, None, True, override_num_inference_steps=steps)
        for step in range(steps):
            callback(step, None, False, latent_is_finite=True)

        frames = int(kwargs["frame_num"])
        sample_rate = 32000
        audio_samples = round(frames / int(kwargs["fps"]) * sample_rate)
        return {
            "x": _FakeVideoTensor(frames),
            "audio": np.zeros((audio_samples, 2), dtype=np.float32),
            "audio_sampling_rate": sample_rate,
        }


class _NoopResourceSampler:
    def start(self) -> None:
        pass

    def stop(self) -> dict[str, int]:
        return {}


def _install_fake_torch(monkeypatch) -> None:
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.is_tensor = lambda value: isinstance(value, _FakeVideoTensor)
    fake_torch.isfinite = lambda value: np.isfinite(value._array)

    def cat(values: Any, dim: int = 0) -> _FakeVideoTensor:
        arrays = [value._array for value in values]
        return _FakeVideoTensor.from_array(np.concatenate(arrays, axis=dim))

    fake_torch.cat = cat
    fake_torch.concat = cat
    fake_torch.concatenate = cat
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


def _runtime_harness(tmp_path: Path, monkeypatch) -> tuple[DirectH3Runtime, _FakePipeline, list[dict[str, Any]]]:
    @contextmanager
    def attention_config_shared_state(_mode: str):
        yield

    runtime = DirectH3Runtime(
        root=tmp_path,
        model_module=types.SimpleNamespace(),
        attention_module=types.SimpleNamespace(attention_config_shared_state=attention_config_shared_state),
        files_locator=types.SimpleNamespace(),
    )
    pipeline = _FakePipeline()
    written: list[dict[str, Any]] = []

    def load_pipeline(*_args: Any, **_kwargs: Any) -> _FakePipeline:
        runtime._pipeline = pipeline
        return pipeline

    def write_outputs(
        samples: dict[str, Any],
        _output_dir: Path,
        _request_id: str,
        _width: int,
        _height: int,
        expected_frames: int,
        _cancel_event: Any,
        *_args: Any,
        **_kwargs: Any,
    ) -> tuple[str, ...]:
        written.append(
            {
                "video_frames": int(samples["x"].shape[1]),
                "expected_frames": expected_frames,
            }
        )
        return (str(tmp_path / "segmented.mp4"),)

    _install_fake_torch(monkeypatch)
    monkeypatch.setattr("h3_engine.direct_runtime._ResourceSampler", _NoopResourceSampler)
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
            "width": 2,
            "height": 2,
        },
    )
    monkeypatch.setattr(runtime, "_write_outputs", write_outputs)
    monkeypatch.setattr(
        runtime,
        "_concat_segment_outputs",
        lambda outputs, _output_dir, _temp_dir, _request_id, expected_frames, _cancel_event: (
            written.append({"joined_frames": expected_frames, "segments": len(outputs)})
            or (str(tmp_path / "segmented.mp4"), str(tmp_path / "segmented.wav"))
        ),
    )
    return runtime, pipeline, written


def _settings(video_length: int, *, steps: int = 3) -> dict[str, Any]:
    return {
        "prompt": "segmented runtime test",
        "num_inference_steps": steps,
        "video_length": video_length,
        "seed": 123,
        "override_attention": "sdpa",
        "force_fps": 24,
    }


def _generate(runtime: DirectH3Runtime, tmp_path: Path, settings: dict[str, Any], progress_cb=None):
    unused = tmp_path / "unused.safetensors"
    return runtime.generate(
        settings=settings,
        model_files=DirectModelFiles(unused, unused, unused, unused),
        output_dir=tmp_path / "output",
        request_id="segments",
        progress_cb=progress_cb,
    )


def test_long_request_segments_respect_vendor_limit_and_preserve_exact_output_frames(tmp_path, monkeypatch):
    runtime, pipeline, written = _runtime_harness(tmp_path, monkeypatch)

    outcome = _generate(runtime, tmp_path, _settings(1450))

    frame_counts = [int(call["frame_num"]) for call in pipeline.calls]
    assert outcome.success is True
    assert len(frame_counts) > 1
    assert all(0 < frame_count <= VENDOR_MAX_FRAMES for frame_count in frame_counts)
    segment_writes = [record for record in written if "expected_frames" in record]
    assert sum(record["expected_frames"] for record in segment_writes) == 1450
    assert all(record["video_frames"] in {record["expected_frames"], record["expected_frames"] - 1} for record in segment_writes)
    assert written[-1] == {"joined_frames": 1450, "segments": len(frame_counts)}


def test_segment_progress_uses_one_global_step_counter(tmp_path, monkeypatch):
    runtime, pipeline, _written = _runtime_harness(tmp_path, monkeypatch)
    events: list[dict[str, Any]] = []
    steps = 3

    outcome = _generate(runtime, tmp_path, _settings(1450, steps=steps), events.append)

    denoising = [event for event in events if event["stage"] == "inference" and event["current_step"] is not None]
    total_steps = len(pipeline.calls) * steps
    assert outcome.success is True
    assert len(pipeline.calls) > 1
    assert [event["current_step"] for event in denoising] == list(range(1, total_steps + 1))
    assert {event["total_steps"] for event in denoising} == {total_steps}
    assert [event["progress"] for event in denoising] == sorted(event["progress"] for event in denoising)


def test_request_at_vendor_limit_still_uses_one_pipeline_call(tmp_path, monkeypatch):
    runtime, pipeline, written = _runtime_harness(tmp_path, monkeypatch)

    outcome = _generate(runtime, tmp_path, _settings(VENDOR_MAX_FRAMES))

    assert outcome.success is True
    assert [call["frame_num"] for call in pipeline.calls] == [VENDOR_MAX_FRAMES]
    assert written[0]["video_frames"] == VENDOR_MAX_FRAMES


def test_segment_planner_preserves_aligned_long_frame_counts():
    for total_frames in (498, 957, 974, 1433, 1450):
        segments = _plan_generation_segments(total_frames)
        assert len(segments) > 1
        assert all(107 <= segment.frame_count <= VENDOR_MAX_FRAMES for segment in segments)
        assert all((segment.frame_count - 5) % 17 == 0 for segment in segments)
        assert sum(segment.keep_frames for segment in segments) == total_frames


def test_segmented_first_last_mode_uses_outer_keyframes_and_continuation(tmp_path, monkeypatch):
    runtime, pipeline, _written = _runtime_harness(tmp_path, monkeypatch)
    first_frame = object()
    last_frame = object()
    monkeypatch.setattr(
        runtime,
        "_prepare_inputs",
        lambda *_args: {
            "image_start": first_frame,
            "image_end": last_frame,
            "image_refs": None,
            "video_guide": None,
            "video_guide2": None,
            "video_guide3": None,
            "audio_guide": None,
            "audio_guide2": None,
            "audio_guide3": None,
            "width": 2,
            "height": 2,
        },
    )

    outcome = _generate(runtime, tmp_path, _settings(1450))

    assert outcome.success is True
    assert pipeline.calls[0]["image_start"] is first_frame
    assert pipeline.calls[0]["image_end"] is None
    assert all(call["image_start"] is None for call in pipeline.calls[1:])
    assert all(call["input_video"] is not None for call in pipeline.calls[1:])
    assert all(call["image_end"] is None for call in pipeline.calls[:-1])
    assert pipeline.calls[-1]["image_end"] is last_frame


def test_long_ref2va_requires_a_free_video_and_total_reference_slot():
    common = {
        "image_refs": [object()] * 9,
        "video_guide": object(),
        "video_guide2": object(),
        "video_guide3": None,
        "audio_guide": None,
        "audio_guide2": None,
        "audio_guide3": None,
    }
    DirectH3Runtime._validate_segmented_reference_capacity(common, {}, reference_mode=True)

    with np.testing.assert_raises_regex(ValueError, "one free video reference slot"):
        DirectH3Runtime._validate_segmented_reference_capacity(
            {**common, "video_guide3": object()},
            {},
            reference_mode=True,
        )
    with np.testing.assert_raises_regex(ValueError, "one free video reference slot"):
        DirectH3Runtime._validate_segmented_reference_capacity(
            {**common, "audio_guide": object()},
            {"audio_prompt_type": "A"},
            reference_mode=True,
        )
