from __future__ import annotations

from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

from h3studio_backend import hardware


def test_gpu_metrics_parse_supported_and_unavailable_fields(monkeypatch):
    calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(
            stdout=(
                '0,"NVIDIA Test, Edition",555.42,73,16384,4096,12288,61,142.5,165.0,N/A,2685\n'
                "1,NVIDIA Secondary,555.42,0,8192,0,8192,N/A,N/A,N/A,35,210\n"
            )
        )

    monkeypatch.setattr(hardware.shutil, "which", lambda name: "C:/NVIDIA/nvidia-smi.exe")
    monkeypatch.setattr(hardware.subprocess, "run", fake_run)

    result = hardware.collect_gpu_metrics()

    assert result["available"] is True
    assert result["reason"] is None
    assert result["devices"] == [
        {
            "index": 0,
            "name": "NVIDIA Test, Edition",
            "driver_version": "555.42",
            "utilization_percent": 73.0,
            "memory_total_mib": 16384,
            "memory_used_mib": 4096,
            "memory_free_mib": 12288,
            "temperature_c": 61.0,
            "power_draw_w": 142.5,
            "power_limit_w": 165.0,
            "fan_percent": None,
            "graphics_clock_mhz": 2685,
        },
        {
            "index": 1,
            "name": "NVIDIA Secondary",
            "driver_version": "555.42",
            "utilization_percent": 0.0,
            "memory_total_mib": 8192,
            "memory_used_mib": 0,
            "memory_free_mib": 8192,
            "temperature_c": None,
            "power_draw_w": None,
            "power_limit_w": None,
            "fan_percent": 35.0,
            "graphics_clock_mhz": 210,
        },
    ]
    command, kwargs = calls[0]
    assert command[0] == "C:/NVIDIA/nvidia-smi.exe"
    assert "utilization.gpu" in command[1]
    assert "clocks.current.graphics" in command[1]
    assert kwargs["timeout"] == 3
    assert kwargs["check"] is True


def test_gpu_metrics_have_stable_unavailable_shape(monkeypatch):
    monkeypatch.setattr(hardware.shutil, "which", lambda name: None)

    assert hardware.collect_gpu_metrics() == {
        "available": False,
        "reason": "nvidia-smi not found",
        "devices": [],
    }


def test_windows_snapshot_uses_consecutive_cpu_samples(monkeypatch, tmp_path: Path):
    gib = 1024**3
    cpu_samples = iter([(100, 1000), (130, 1100)])
    disk_usage = namedtuple("DiskUsage", "total used free")

    monkeypatch.setattr(hardware, "_is_windows", lambda: True)
    monkeypatch.setattr(hardware, "_windows_cpu_times", lambda: next(cpu_samples))
    monkeypatch.setattr(hardware, "_windows_memory", lambda: (16 * gib, 6 * gib))
    monkeypatch.setattr(hardware, "_windows_uptime", lambda: 123.456)
    monkeypatch.setattr(hardware, "_cpu_name", lambda: "Test CPU")
    monkeypatch.setattr(hardware.platform_module, "platform", lambda: "Windows-Test")
    monkeypatch.setattr(hardware.os, "cpu_count", lambda: 24)
    monkeypatch.setattr(hardware, "_disk_roots", lambda path: [Path("C:/")])
    monkeypatch.setattr(
        hardware.shutil,
        "disk_usage",
        lambda path: disk_usage(total=1000, used=400, free=600),
    )
    monkeypatch.setattr(
        hardware,
        "collect_gpu_metrics",
        lambda: {"available": False, "reason": "test", "devices": []},
    )

    monitor = hardware.HardwareMonitor(tmp_path)
    first = monitor.snapshot()
    second = monitor.snapshot()

    assert first["cpu"]["usage_percent"] is None
    assert second["platform"] == "Windows-Test"
    assert second["uptime_seconds"] == 123.5
    assert second["cpu"] == {
        "name": "Test CPU",
        "usage_percent": 70.0,
        "logical_cores": 24,
    }
    assert second["memory"] == {
        "total_bytes": 16 * gib,
        "used_bytes": 10 * gib,
        "available_bytes": 6 * gib,
        "usage_percent": 62.5,
    }
    assert second["disks"] == [
        {
            "name": "C:",
            "path": "C:\\",
            "total_bytes": 1000,
            "used_bytes": 400,
            "free_bytes": 600,
            "usage_percent": 40.0,
        }
    ]
    assert second["gpu"] == {"available": False, "reason": "test", "devices": []}
    assert second["timestamp"].endswith("Z")


def test_non_windows_snapshot_degrades_to_null_metrics(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(hardware, "_is_windows", lambda: False)
    monkeypatch.setattr(hardware, "_posix_cpu_times", lambda: None)
    monkeypatch.setattr(hardware, "_posix_memory", lambda: None)
    monkeypatch.setattr(hardware, "_posix_uptime", lambda: None)
    monkeypatch.setattr(hardware, "_cpu_name", lambda: None)
    monkeypatch.setattr(hardware, "collect_disk_metrics", lambda path: [])
    monkeypatch.setattr(
        hardware,
        "collect_gpu_metrics",
        lambda: {"available": False, "reason": "nvidia-smi not found", "devices": []},
    )

    result = hardware.HardwareMonitor(tmp_path).snapshot()

    assert result["uptime_seconds"] is None
    assert result["cpu"]["name"] is None
    assert result["cpu"]["usage_percent"] is None
    assert result["memory"] == {
        "total_bytes": None,
        "used_bytes": None,
        "available_bytes": None,
        "usage_percent": None,
    }
    assert result["disks"] == []
    assert result["gpu"]["devices"] == []


def test_system_metrics_endpoint_is_authenticated(client, auth, monkeypatch):
    expected = {
        "timestamp": "2026-08-07T00:00:00Z",
        "platform": "Windows-Test",
        "uptime_seconds": 42.0,
        "cpu": {"name": "CPU", "usage_percent": 12.5, "logical_cores": 8},
        "memory": {
            "total_bytes": 100,
            "used_bytes": 40,
            "available_bytes": 60,
            "usage_percent": 40.0,
        },
        "disks": [],
        "gpu": {"available": False, "reason": "test", "devices": []},
    }
    monkeypatch.setattr(client.app.state.hardware_monitor, "snapshot", lambda: expected)

    assert client.get("/v1/system/metrics").status_code == 401
    response = client.get("/v1/system/metrics", headers=auth)

    assert response.status_code == 200
    assert response.json() == expected
