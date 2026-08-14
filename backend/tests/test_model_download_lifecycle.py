from __future__ import annotations

import asyncio
import threading
import time

import pytest

from h3studio_backend.model_downloads import ModelDownloadManager


@pytest.mark.asyncio
async def test_model_download_stop_does_not_detach_thread_work():
    manager = object.__new__(ModelDownloadManager)
    manager._stopping = asyncio.Event()
    cancel_event = threading.Event()
    manager._cancel_events = {"download": cancel_event}
    started = threading.Event()
    finished = threading.Event()

    def blocking_work(event: threading.Event) -> None:
        started.set()
        while not event.is_set():
            time.sleep(0.005)
        # Keep the thread alive long enough to expose a detached worker.
        time.sleep(0.05)
        finished.set()

    manager._worker = asyncio.create_task(
        manager._await_thread_call(blocking_work, cancel_event, cancel_event=cancel_event)
    )
    deadline = time.monotonic() + 1
    while not started.is_set() and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    assert started.is_set()

    stop_task = asyncio.create_task(manager.stop())
    await asyncio.sleep(0.01)
    stop_task.cancel()
    try:
        await stop_task
    except asyncio.CancelledError:
        pass

    assert finished.is_set()
    assert manager._worker is None


@pytest.mark.asyncio
async def test_model_download_thread_helper_preserves_cancel_event():
    cancel_event = threading.Event()
    started = threading.Event()
    finished = threading.Event()

    def blocking_work(event: threading.Event) -> None:
        started.set()
        while not event.is_set():
            time.sleep(0.005)
        finished.set()

    task = asyncio.create_task(
        ModelDownloadManager._await_thread_call(blocking_work, cancel_event, cancel_event=cancel_event)
    )
    deadline = time.monotonic() + 1
    while not started.is_set() and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    assert started.is_set()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancel_event.is_set()
    assert finished.is_set()
