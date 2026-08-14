from __future__ import annotations

import threading
import time

from h3_engine.engine import H3Engine


class BlockingRuntime:
    def __init__(self) -> None:
        self.cancel_called = threading.Event()
        self.close_called = threading.Event()

    def cancel(self) -> None:
        self.cancel_called.set()

    def close(self) -> None:
        self.close_called.set()


class FailingCloseRuntime:
    def __init__(self) -> None:
        self.close_calls = 0

    def cancel(self) -> None:
        return

    def close(self) -> None:
        self.close_calls += 1
        raise RuntimeError("synthetic close failure")


def test_close_waits_for_generation_lock_before_releasing_runtime(tmp_path):
    engine = H3Engine({"data_dir": tmp_path / "data", "output_dir": tmp_path / "outputs"})
    runtime = BlockingRuntime()
    engine._active_runtime = runtime
    lock_held = threading.Event()
    release_lock = threading.Event()

    def hold_generation_lock() -> None:
        with engine._generation_lock:
            lock_held.set()
            release_lock.wait(2)

    holder = threading.Thread(target=hold_generation_lock)
    holder.start()
    assert lock_held.wait(1)

    closer = threading.Thread(target=engine.close)
    closer.start()
    assert runtime.cancel_called.wait(1)
    time.sleep(0.02)
    assert not runtime.close_called.is_set()

    release_lock.set()
    closer.join(1)
    holder.join(1)
    assert not closer.is_alive()
    assert not holder.is_alive()
    assert runtime.close_called.is_set()
    assert engine._active_runtime is None


def test_close_failure_keeps_runtime_for_retry(tmp_path):
    engine = H3Engine({"data_dir": tmp_path / "data", "output_dir": tmp_path / "outputs"})
    runtime = FailingCloseRuntime()
    engine._active_runtime = runtime

    try:
        engine.close()
    except RuntimeError:
        pass
    else:
        raise AssertionError("close failure should propagate from H3Engine")

    assert engine._active_runtime is runtime
    assert runtime.close_calls == 1
