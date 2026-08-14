from __future__ import annotations

import io
import logging
import types

import pytest

from h3_engine.direct_runtime import (
    DirectH3Runtime,
    _FfmpegStderrMonitor,
    _ffmpeg_progress_command,
    _safe_log_text,
)


def _runtime(tmp_path):
    return DirectH3Runtime(
        root=tmp_path,
        model_module=types.SimpleNamespace(),
        attention_module=types.SimpleNamespace(),
        files_locator=types.SimpleNamespace(),
    )


def test_safe_log_text_redacts_prompt_secrets_and_personal_paths():
    sanitized = _safe_log_text(
        r'prompt="private scene" token=test-secret C:\test-fixtures\input.mp4'
    )

    assert "private scene" not in sanitized
    assert "test-secret" not in sanitized
    assert "23627" not in sanitized
    assert "prompt=<redacted>" in sanitized
    assert "token=<redacted>" in sanitized


def test_ffmpeg_monitor_logs_progress_and_keeps_sanitized_failure_tail(caplog):
    command = ["ffmpeg", "-i", r"C:\test-fixtures\input.mp4", "out.mp4"]
    process = types.SimpleNamespace(
        stderr=io.BytesIO(
            b"frame=12\nfps=24\nout_time=00:00:00.500000\nspeed=1.2x\nprogress=continue\n"
            b"Error opening C:\\test-fixtures\\input.mp4: token=test-secret\n"
        )
    )

    caplog.set_level(logging.INFO, logger="h3_engine.direct_runtime")
    monitor = _FfmpegStderrMonitor(process, command, operation="mux", request_id="job-1")
    monitor.start()
    monitor.finish()

    assert "FFmpeg progress operation=mux job=job-1 state=continue" in caplog.text
    assert "frame=12" in caplog.text
    assert "input.mp4" in monitor.tail_text()
    assert "test-fixtures" not in caplog.text
    assert "test-secret" not in caplog.text


def test_run_process_drains_progress_and_preserves_failure_tail(tmp_path, monkeypatch, caplog):
    runtime = _runtime(tmp_path)
    captured = {}

    class FakeProcess:
        def __init__(self, command, **_kwargs):
            self.command = command
            captured["process"] = self
            self.stderr = io.BytesIO(
                b"frame=1\nprogress=continue\n"
                b"fatal C:\\test-fixtures\\input.mp4 API_KEY=test-secret\n"
            )
            self.returncode = 7

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            del timeout
            return self.returncode

    monkeypatch.setattr("h3_engine.direct_runtime.subprocess.Popen", FakeProcess)
    caplog.set_level(logging.INFO, logger="h3_engine.direct_runtime")

    with pytest.raises(RuntimeError) as error:
        runtime._run_process(
            ["ffmpeg", "-i", r"C:\test-fixtures\input.mp4", "out.mp4"],
            None,
            operation="test",
            request_id="job-2",
        )

    assert "fatal input.mp4 API_KEY=<redacted>" in str(error.value)
    assert "test-fixtures" not in str(error.value)
    assert "test-secret" not in str(error.value)
    assert captured["process"].command[1:4] == ["-progress", "pipe:2", "-nostats"]


def test_ffmpeg_progress_command_is_idempotent():
    command = _ffmpeg_progress_command(["ffmpeg", "-i", "input.mp4", "output.mp4"])

    assert command[1:4] == ["-progress", "pipe:2", "-nostats"]
    assert _ffmpeg_progress_command(command) == command


def test_emit_logs_progress_without_callback(caplog):
    caplog.set_level(logging.INFO, logger="h3_engine.direct_runtime")

    DirectH3Runtime._emit(None, "job-3", "inference", "H3 denoising 2/4", 51, current_step=2, total_steps=4)

    assert "H3 progress job=job-3 stage=inference progress=51 step=2/4" in caplog.text
