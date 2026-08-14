from __future__ import annotations

import json

import pytest

from h3studio_backend import gpu_settings
from h3studio_backend.config import BackendSettings


def _devices() -> tuple[gpu_settings.NvidiaGpu, ...]:
    return (
        gpu_settings.NvidiaGpu(0, "GPU-zero", "GPU Zero", 16384, 2048),
        gpu_settings.NvidiaGpu(1, "GPU-one", "GPU One", 24576, 18000),
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [("auto", "auto"), ("cuda:01", "1"), (2, "2"), ("GPU-AbCd", "GPU-AbCd")],
)
def test_gpu_selector_normalization(value, expected):
    assert gpu_settings.normalize_gpu_selector(value) == expected


def test_auto_gpu_selection_maps_best_physical_gpu_to_logical_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_settings, "_cuda_is_initialized", lambda: False)
    environ: dict[str, str] = {}

    state = gpu_settings.configure_cuda_visibility(
        tmp_path / "gpu.json",
        environ=environ,
        devices=_devices(),
    )

    assert state["selector"] == "auto"
    assert state["selected_device"]["index"] == 1
    assert state["logical_device"] == "cuda:0"
    assert state["tensor_parallel"] is False
    assert environ["CUDA_VISIBLE_DEVICES"] == "GPU-one"


def test_missing_explicit_gpu_falls_back_to_automatic_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_settings, "_cuda_is_initialized", lambda: False)
    environ = {"H3_CUDA_DEVICE": "7"}

    state = gpu_settings.configure_cuda_visibility(
        tmp_path / "gpu.json",
        environ=environ,
        devices=_devices(),
    )

    assert state["selector"] == "auto"
    assert state["selected_device"]["index"] == 1
    assert "was not found" in state["reason"]
    assert environ["CUDA_VISIBLE_DEVICES"] == "GPU-one"


def test_backend_settings_loads_persisted_gpu_before_engine_configuration(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    settings_path = data_dir / "config" / "gpu.json"
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text(json.dumps({"version": 1, "selector": "1"}), encoding="utf-8")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("H3_CUDA_DEVICE", raising=False)
    monkeypatch.setattr(gpu_settings, "query_nvidia_gpus", _devices)
    monkeypatch.setattr(gpu_settings, "_cuda_is_initialized", lambda: False)

    settings = BackendSettings(workspace_root=tmp_path, data_dir=data_dir)

    assert settings.cuda_device == "1"
    assert settings.engine_config["cuda_device"] == "cuda:0"
    assert settings.cuda_visibility["source"] == "persisted"
    assert settings.cuda_visibility["selected_device"]["index"] == 1
    assert settings.cuda_visibility["effective_visible_device"] == "GPU-one"


def test_persisting_gpu_change_marks_restart_required_without_rebinding_process(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("H3_CUDA_DEVICE", raising=False)
    monkeypatch.setattr(gpu_settings, "query_nvidia_gpus", _devices)
    monkeypatch.setattr(gpu_settings, "_cuda_is_initialized", lambda: False)
    settings = BackendSettings(workspace_root=tmp_path, data_dir=tmp_path / "data")
    startup_visible = settings.cuda_visibility["effective_visible_device"]

    updated = settings.persist_cuda_device("0")

    assert updated["selector"] == "0"
    assert updated["restart_required"] is True
    assert settings.cuda_visibility["effective_visible_device"] == startup_visible
    assert json.loads(settings.gpu_settings_path.read_text(encoding="utf-8"))["selector"] == "0"


def test_gpu_settings_api_persists_selector_and_requires_restart(client, auth, settings):
    current = client.get("/v1/settings/gpu", headers=auth)
    assert current.status_code == 200
    assert current.json()["single_task_policy"] == "one_gpu_per_process"
    assert current.json()["tensor_parallel"] is False

    updated = client.put(
        "/v1/settings/gpu",
        headers=auth,
        json={"selector": "0"},
    )
    assert updated.status_code == 200
    assert updated.json()["selector"] == "0"
    assert updated.json()["restart_required"] is (settings.cuda_device != "0")
    assert json.loads(settings.gpu_settings_path.read_text(encoding="utf-8"))["selector"] == "0"

    rejected = client.put(
        "/v1/settings/gpu",
        headers=auth,
        json={"selector": "all"},
    )
    assert rejected.status_code == 422
