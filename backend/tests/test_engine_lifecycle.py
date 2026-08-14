from __future__ import annotations

import asyncio
import json
import logging
import sys
import threading
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from h3studio_backend.app import create_app
from h3studio_backend.engine_adapter import EngineFacade, TestEngine
from h3studio_backend.schemas import GenerationRequest
from conftest import scan_ready_models


def _request(**overrides):
    payload = {
        "mode": "t2v",
        "prompt": "A slow dolly shot through a rain-lit street.",
        "width": 864,
        "height": 480,
        "frame_count": 124,
        "fps": 24,
        "steps": 4,
        "sampling_preset": "turbo_fast",
        "turbo_lora_variant": "lightx2v_rank21",
        "turbo_lora_strength": 0.75,
        "seed": 42,
        "performance_profile": "balanced",
    }
    payload.update(overrides)
    return payload


def _wait_for_status(client: TestClient, auth: dict[str, str], job_id: str, expected: set[str]):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        response = client.get(f"/v1/jobs/{job_id}", headers=auth)
        assert response.status_code == 200
        job = response.json()
        if job["status"] in expected:
            return job
        time.sleep(0.02)
    raise AssertionError(f"job did not reach {expected}")


class ClosableEngine(TestEngine):
    def __init__(self, *, fail: bool = False, wait_for_cancel: bool = False):
        self.close_calls = 0
        self.fail = fail
        self.wait_for_cancel = wait_for_cancel
        self.started = threading.Event()

    def close(self) -> None:
        self.close_calls += 1

    def preflight(self, request):
        return {"ready": True, "issues": []}

    def generate(self, request, progress_cb=None, cancel_event=None):
        if self.fail:
            raise RuntimeError("synthetic generation failure")
        if self.wait_for_cancel:
            self.started.set()
            while not cancel_event or not cancel_event.is_set():
                time.sleep(0.005)
            return {"canceled": True}
        return super().generate(request, progress_cb=progress_cb, cancel_event=cancel_event)


class ShutdownRaceEngine(TestEngine):
    """Engine that keeps its worker thread alive briefly after cancellation."""

    def __init__(self):
        self.started = threading.Event()
        self.finished = threading.Event()
        self.close_before_finished: list[bool] = []

    def preflight(self, request):
        return {"ready": True, "issues": []}

    def generate(self, request, progress_cb=None, cancel_event=None):
        self.started.set()
        while not cancel_event or not cancel_event.is_set():
            time.sleep(0.005)
        # Make a detached to_thread visible: close must wait for this work.
        time.sleep(0.1)
        self.finished.set()
        return {"canceled": True}

    def close(self) -> None:
        self.close_before_finished.append(not self.finished.is_set())


def test_engine_facade_close_is_optional_and_best_effort(settings):
    # TestEngine intentionally has no close method; the facade remains safe.
    assert EngineFacade(settings, TestEngine()).close() == {"supported": False, "success": True}

    class BrokenEngine:
        def close(self):
            raise RuntimeError("synthetic close failure")

    # A cleanup failure must not escape the adapter boundary.
    assert EngineFacade(settings, BrokenEngine()).close() == {
        "supported": True,
        "success": False,
        "error_type": "RuntimeError",
    }


def test_lifespan_closes_engine_without_jobs(settings):
    engine = ClosableEngine()
    with TestClient(create_app(settings, engine=engine)):
        pass
    assert engine.close_calls == 1


def test_completed_job_keeps_engine_pipeline_warm_until_shutdown(settings, auth):
    engine = ClosableEngine()
    with TestClient(create_app(settings, engine=engine)) as client:
        scan_ready_models(client, auth)
        created = client.post("/v1/jobs", headers=auth, json=_request())
        assert created.status_code == 201
        job = _wait_for_status(client, auth, created.json()["id"], {"completed"})
        assert job["status"] == "completed"
        assert engine.close_calls == 0
    assert engine.close_calls == 1


def test_failed_job_keeps_engine_pipeline_warm_until_shutdown(settings, auth):
    engine = ClosableEngine(fail=True)
    with TestClient(create_app(settings, engine=engine)) as client:
        scan_ready_models(client, auth)
        created = client.post("/v1/jobs", headers=auth, json=_request())
        assert created.status_code == 201
        job = _wait_for_status(client, auth, created.json()["id"], {"failed"})
        assert job["status"] == "failed"
        assert engine.close_calls == 0
    assert engine.close_calls == 1


def test_canceled_running_job_keeps_engine_pipeline_warm_until_shutdown(settings, auth):
    engine = ClosableEngine(wait_for_cancel=True)
    with TestClient(create_app(settings, engine=engine)) as client:
        scan_ready_models(client, auth)
        created = client.post("/v1/jobs", headers=auth, json=_request())
        assert created.status_code == 201
        job_id = created.json()["id"]
        assert engine.started.wait(1)

        canceled = client.post(f"/v1/jobs/{job_id}/cancel", headers=auth)
        assert canceled.status_code == 200
        job = _wait_for_status(client, auth, job_id, {"canceled"})
        assert job["status"] == "canceled"
        assert engine.close_calls == 0
    assert engine.close_calls == 1


def test_engine_pipeline_releases_after_idle_timeout(settings, auth):
    settings.engine_idle_release_seconds = 0.05
    engine = ClosableEngine()
    with TestClient(create_app(settings, engine=engine)) as client:
        scan_ready_models(client, auth)
        created = client.post("/v1/jobs", headers=auth, json=_request())
        assert created.status_code == 201
        _wait_for_status(client, auth, created.json()["id"], {"completed"})

        deadline = time.monotonic() + 1
        while engine.close_calls == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert engine.close_calls == 1
    assert engine.close_calls == 2


def test_idle_release_logs_schedule_wait_and_completion(settings, auth, caplog):
    settings.engine_idle_release_seconds = 0.02
    engine = ClosableEngine()
    with TestClient(create_app(settings, engine=engine)) as client:
        scan_ready_models(client, auth)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="h3studio_backend.jobs"):
            created = client.post("/v1/jobs", headers=auth, json=_request())
            assert created.status_code == 201
            _wait_for_status(client, auth, created.json()["id"], {"completed"})
            deadline = time.monotonic() + 1
            while engine.close_calls == 0 and time.monotonic() < deadline:
                time.sleep(0.01)
        assert engine.close_calls == 1

        events = []
        for record in caplog.records:
            try:
                payload = json.loads(record.getMessage())
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict) and payload.get("event"):
                events.append(payload["event"])
        expected = (
            "engine_resources_release_scheduled",
            "engine_resources_release_wait_started",
            "engine_resources_release_wait_completed",
            "engine_resources_release_started",
            "engine_resources_release_completed",
        )
        positions = [events.index(event) for event in expected]
        assert positions == sorted(positions)


def test_idle_release_logs_resource_snapshots_without_importing_torch(settings, auth, caplog, monkeypatch):
    settings.engine_idle_release_seconds = 0
    engine = ClosableEngine()
    imported_torch = sys.modules.pop("torch", None)
    real_import = __import__

    def guarded_import(name, *args, **kwargs):
        if name == "torch":
            raise AssertionError("resource logging imported torch")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", guarded_import)
    try:
        with TestClient(create_app(settings, engine=engine)) as client:
            scan_ready_models(client, auth)
            caplog.clear()
            with caplog.at_level(logging.INFO, logger="h3studio_backend.jobs"):
                created = client.post("/v1/jobs", headers=auth, json=_request())
                assert created.status_code == 201
                _wait_for_status(client, auth, created.json()["id"], {"completed"})
                deadline = time.monotonic() + 1
                while engine.close_calls == 0 and time.monotonic() < deadline:
                    time.sleep(0.01)
    finally:
        if imported_torch is not None:
            sys.modules["torch"] = imported_torch

    payloads = [json.loads(record.getMessage()) for record in caplog.records if record.getMessage().startswith("{")]
    started = next(payload for payload in payloads if payload.get("event") == "engine_resources_release_started")
    completed = next(payload for payload in payloads if payload.get("event") == "engine_resources_release_completed")
    assert started["process_rss_bytes"] > 0
    assert started["process_cpu_time_seconds"] >= 0
    assert completed["elapsed_ms"] >= 0
    assert completed["before_process_rss_bytes"] > 0
    assert completed["after_process_rss_bytes"] > 0
    assert "process_rss_bytes_delta" in completed
    assert "process_cpu_time_seconds_delta" in completed
    assert "torch_cuda_allocated_bytes" not in started


def test_idle_release_logs_loaded_torch_cuda_counters(settings, auth, caplog, monkeypatch):
    settings.engine_idle_release_seconds = 0
    engine = ClosableEngine()
    cuda = SimpleNamespace(
        is_available=lambda: True,
        memory_allocated=lambda: 123,
        memory_reserved=lambda: 456,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    with TestClient(create_app(settings, engine=engine)) as client:
        scan_ready_models(client, auth)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="h3studio_backend.jobs"):
            created = client.post("/v1/jobs", headers=auth, json=_request())
            assert created.status_code == 201
            _wait_for_status(client, auth, created.json()["id"], {"completed"})
            deadline = time.monotonic() + 1
            while engine.close_calls == 0 and time.monotonic() < deadline:
                time.sleep(0.01)

    payloads = [json.loads(record.getMessage()) for record in caplog.records if record.getMessage().startswith("{")]
    started = next(payload for payload in payloads if payload.get("event") == "engine_resources_release_started")
    completed = next(payload for payload in payloads if payload.get("event") == "engine_resources_release_completed")
    assert started["torch_cuda_allocated_bytes"] == 123
    assert started["torch_cuda_reserved_bytes"] == 456
    assert completed["before_torch_cuda_allocated_bytes"] == 123
    assert completed["after_torch_cuda_allocated_bytes"] == 123
    assert completed["torch_cuda_allocated_bytes_delta"] == 0
    assert completed["torch_cuda_reserved_bytes_delta"] == 0


def test_idle_release_reports_facade_cleanup_failure_without_rewriting_job(settings, auth, caplog):
    settings.engine_idle_release_seconds = 0

    class BrokenClosableEngine(ClosableEngine):
        def close(self):
            self.close_calls += 1
            raise RuntimeError("secret path or token must not enter structured event")

    engine = BrokenClosableEngine()
    with TestClient(create_app(settings, engine=engine)) as client:
        scan_ready_models(client, auth)
        caplog.clear()
        with caplog.at_level(logging.INFO):
            created = client.post("/v1/jobs", headers=auth, json=_request())
            assert created.status_code == 201
            job = _wait_for_status(client, auth, created.json()["id"], {"completed"})
            deadline = time.monotonic() + 1
            while engine.close_calls == 0 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert client.get(f"/v1/jobs/{job['id']}", headers=auth).json()["status"] == "completed"

    rendered = "\n".join(record.getMessage() for record in caplog.records)
    assert '"event":"engine_resources_release_failed"' in rendered
    assert '"error_type":"RuntimeError"' in rendered
    assert "secret path or token" not in rendered


def test_new_job_logs_idle_release_timer_cancellation(settings, auth, caplog):
    settings.engine_idle_release_seconds = 0.25
    engine = ClosableEngine()
    with TestClient(create_app(settings, engine=engine)) as client:
        scan_ready_models(client, auth)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="h3studio_backend.jobs"):
            first = client.post("/v1/jobs", headers=auth, json=_request(seed=1))
            assert first.status_code == 201
            _wait_for_status(client, auth, first.json()["id"], {"completed"})

            deadline = time.monotonic() + 1
            while not any(
                "engine_resources_release_wait_started" in record.getMessage()
                for record in caplog.records
            ) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert time.monotonic() < deadline

            second = client.post("/v1/jobs", headers=auth, json=_request(seed=2))
            assert second.status_code == 201
            _wait_for_status(client, auth, second.json()["id"], {"completed"})
        rendered = "\n".join(record.getMessage() for record in caplog.records)
        assert '"event":"engine_resources_release_cancel_requested"' in rendered
        assert '"event":"engine_resources_release_canceled"' in rendered


def test_zero_idle_timeout_releases_engine_immediately(settings, auth):
    settings.engine_idle_release_seconds = 0
    engine = ClosableEngine()
    with TestClient(create_app(settings, engine=engine)) as client:
        scan_ready_models(client, auth)
        created = client.post("/v1/jobs", headers=auth, json=_request())
        assert created.status_code == 201
        _wait_for_status(client, auth, created.json()["id"], {"completed"})

        deadline = time.monotonic() + 1
        while engine.close_calls == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert engine.close_calls == 1


def test_queued_job_cancel_rearms_idle_release(settings):
    from h3studio_backend.database import Database
    from h3studio_backend.events import EventHub
    from h3studio_backend.jobs import JobManager

    async def exercise() -> None:
        settings.engine_idle_release_seconds = 0.05
        settings.ensure_directories()
        database = Database(settings.database_path)
        database.initialize()
        engine = ClosableEngine()
        manager = JobManager(
            database,
            EngineFacade(settings, engine),
            EventHub(),
            str(settings.library_dir),
            poll_seconds=0.01,
            engine_idle_release_seconds=settings.engine_idle_release_seconds,
        )
        try:
            await manager._schedule_engine_release()
            queued = await manager.create(GenerationRequest.model_validate(_request()))
            await manager.cancel(queued["id"])
            await asyncio.sleep(0.1)
            assert engine.close_calls == 1
        finally:
            await manager.stop()
            database.close()

    asyncio.run(exercise())


def test_new_job_cancels_and_rearms_idle_release(settings, auth):
    settings.engine_idle_release_seconds = 0.15
    engine = ClosableEngine()
    with TestClient(create_app(settings, engine=engine)) as client:
        scan_ready_models(client, auth)
        first = client.post("/v1/jobs", headers=auth, json=_request(seed=1))
        assert first.status_code == 201
        _wait_for_status(client, auth, first.json()["id"], {"completed"})

        time.sleep(0.05)
        second = client.post("/v1/jobs", headers=auth, json=_request(seed=2))
        assert second.status_code == 201
        _wait_for_status(client, auth, second.json()["id"], {"completed"})
        assert engine.close_calls == 0

        deadline = time.monotonic() + 1
        while engine.close_calls == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert engine.close_calls == 1


def test_lifespan_waits_for_generation_thread_before_engine_close(settings, auth):
    engine = ShutdownRaceEngine()
    with TestClient(create_app(settings, engine=engine)) as client:
        scan_ready_models(client, auth)
        created = client.post("/v1/jobs", headers=auth, json=_request())
        assert created.status_code == 201
        assert engine.started.wait(1)

    assert engine.finished.is_set()
    assert engine.close_before_finished == [False]


@pytest.mark.asyncio
async def test_canceled_stop_still_waits_for_generation_thread(settings):
    engine = ShutdownRaceEngine()
    app = create_app(settings, engine=engine)
    async with app.router.lifespan_context(app):
        await app.state.job_manager.create(GenerationRequest(mode="t2v", prompt="x", seed=1))
        deadline = time.monotonic() + 1
        while not engine.started.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert engine.started.is_set()

        stop_task = asyncio.create_task(app.state.job_manager.stop())
        await asyncio.sleep(0.01)
        stop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stop_task

        assert engine.finished.is_set()
        assert engine.close_before_finished == []

    assert engine.close_before_finished == [False]
