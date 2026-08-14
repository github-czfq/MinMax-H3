from __future__ import annotations

import csv
import ctypes
import os
import platform as platform_module
import shutil
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_UNAVAILABLE_TEXT = {"", "n/a", "na", "not supported", "[not supported]", "unknown"}


class _FileTime(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", ctypes.c_uint32),
        ("dwHighDateTime", ctypes.c_uint32),
    ]


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _is_windows() -> bool:
    return os.name == "nt"


def _kernel32() -> Any:
    return ctypes.WinDLL("kernel32", use_last_error=True)


def _filetime_value(value: _FileTime) -> int:
    return (int(value.dwHighDateTime) << 32) | int(value.dwLowDateTime)


def _windows_cpu_times() -> tuple[int, int]:
    idle = _FileTime()
    kernel = _FileTime()
    user = _FileTime()
    get_system_times = _kernel32().GetSystemTimes
    get_system_times.argtypes = [
        ctypes.POINTER(_FileTime),
        ctypes.POINTER(_FileTime),
        ctypes.POINTER(_FileTime),
    ]
    get_system_times.restype = ctypes.c_int
    if not get_system_times(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        raise ctypes.WinError(ctypes.get_last_error())
    idle_ticks = _filetime_value(idle)
    total_ticks = _filetime_value(kernel) + _filetime_value(user)
    return idle_ticks, total_ticks


def _windows_memory() -> tuple[int, int]:
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(status)
    global_memory_status = _kernel32().GlobalMemoryStatusEx
    global_memory_status.argtypes = [ctypes.POINTER(_MemoryStatusEx)]
    global_memory_status.restype = ctypes.c_int
    if not global_memory_status(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(status.ullTotalPhys), int(status.ullAvailPhys)


def _windows_uptime() -> float:
    get_tick_count = _kernel32().GetTickCount64
    get_tick_count.argtypes = []
    get_tick_count.restype = ctypes.c_uint64
    return float(get_tick_count()) / 1000.0


def _posix_cpu_times() -> tuple[int, int] | None:
    try:
        line = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0]
    except (OSError, IndexError):
        return None
    fields = line.split()
    if not fields or fields[0] != "cpu":
        return None
    try:
        values = [int(value) for value in fields[1:]]
    except ValueError:
        return None
    if len(values) < 4:
        return None
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return idle, sum(values)


def _posix_memory() -> tuple[int, int] | None:
    try:
        lines = Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    values: dict[str, int] = {}
    for line in lines:
        key, separator, raw_value = line.partition(":")
        if not separator:
            continue
        try:
            values[key] = int(raw_value.strip().split()[0]) * 1024
        except (IndexError, ValueError):
            continue
    total = values.get("MemTotal")
    available = values.get("MemAvailable")
    if available is None:
        available = sum(values.get(key, 0) for key in ("MemFree", "Buffers", "Cached"))
    if total is None:
        return None
    return total, min(total, available)


def _posix_uptime() -> float | None:
    try:
        return float(Path("/proc/uptime").read_text(encoding="utf-8").split()[0])
    except (OSError, IndexError, ValueError):
        return None


def _cpu_name() -> str | None:
    if _is_windows():
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            if isinstance(name, str) and name.strip():
                return name.strip()
        except (OSError, ImportError):
            pass
        name = os.environ.get("PROCESSOR_IDENTIFIER") or platform_module.processor()
        return name.strip() or None
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.partition(":")[2].strip() or None
    except OSError:
        pass
    name = platform_module.processor()
    return name.strip() or None


def _parse_text(value: str) -> str | None:
    cleaned = value.strip()
    return None if cleaned.lower() in _UNAVAILABLE_TEXT else cleaned


def _parse_float(value: str) -> float | None:
    cleaned = _parse_text(value)
    if cleaned is None:
        return None
    try:
        return float(cleaned.split()[0])
    except (ValueError, IndexError):
        return None


def _parse_int(value: str) -> int | None:
    parsed = _parse_float(value)
    return int(parsed) if parsed is not None else None


def collect_gpu_metrics() -> dict[str, Any]:
    command = shutil.which("nvidia-smi")
    if not command:
        return {"available": False, "reason": "nvidia-smi not found", "devices": []}

    query = (
        "index,name,driver_version,utilization.gpu,memory.total,memory.used,"
        "memory.free,temperature.gpu,power.draw,power.limit,fan.speed,clocks.current.graphics"
    )
    try:
        completed = subprocess.run(
            [command, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if _is_windows() else 0,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "available": False,
            "reason": f"nvidia-smi failed: {type(exc).__name__}",
            "devices": [],
        }

    devices: list[dict[str, Any]] = []
    for row_number, fields in enumerate(csv.reader(completed.stdout.splitlines())):
        if not fields or not any(field.strip() for field in fields):
            continue
        padded = [*fields, *([""] * max(0, 12 - len(fields)))]
        parsed_index = _parse_int(padded[0])
        devices.append(
            {
                "index": parsed_index if parsed_index is not None else row_number,
                "name": _parse_text(padded[1]),
                "driver_version": _parse_text(padded[2]),
                "utilization_percent": _parse_float(padded[3]),
                "memory_total_mib": _parse_int(padded[4]),
                "memory_used_mib": _parse_int(padded[5]),
                "memory_free_mib": _parse_int(padded[6]),
                "temperature_c": _parse_float(padded[7]),
                "power_draw_w": _parse_float(padded[8]),
                "power_limit_w": _parse_float(padded[9]),
                "fan_percent": _parse_float(padded[10]),
                "graphics_clock_mhz": _parse_int(padded[11]),
            }
        )
    return {
        "available": bool(devices),
        "reason": None if devices else "nvidia-smi returned no devices",
        "devices": devices,
    }


def _disk_roots(data_path: Path) -> list[Path]:
    resolved = data_path.resolve()
    data_root = Path(resolved.anchor) if resolved.anchor else resolved
    candidates = [data_root]
    if _is_windows():
        system_drive = os.environ.get("SystemDrive")
        if system_drive:
            drive = system_drive.rstrip("\\/")
            candidates.append(Path(drive + "\\"))

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = os.path.normcase(str(candidate))
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def collect_disk_metrics(data_path: Path) -> list[dict[str, Any]]:
    disks: list[dict[str, Any]] = []
    for root in _disk_roots(data_path):
        path = str(root)
        name = path.rstrip("\\/") or path
        try:
            usage = shutil.disk_usage(root)
            percent = round((usage.used / usage.total) * 100, 1) if usage.total else None
            disks.append(
                {
                    "name": name,
                    "path": path,
                    "total_bytes": int(usage.total),
                    "used_bytes": int(usage.used),
                    "free_bytes": int(usage.free),
                    "usage_percent": percent,
                }
            )
        except OSError:
            disks.append(
                {
                    "name": name,
                    "path": path,
                    "total_bytes": None,
                    "used_bytes": None,
                    "free_bytes": None,
                    "usage_percent": None,
                }
            )
    return disks


class HardwareMonitor:
    def __init__(self, data_path: str | os.PathLike[str]) -> None:
        self.data_path = Path(data_path)
        self._previous_cpu_times: tuple[int, int] | None = None
        self._cpu_lock = threading.Lock()

    def _cpu_usage_percent(self) -> float | None:
        try:
            current = _windows_cpu_times() if _is_windows() else _posix_cpu_times()
        except (AttributeError, OSError, ValueError):
            current = None
        if current is None:
            return None
        with self._cpu_lock:
            previous = self._previous_cpu_times
            self._previous_cpu_times = current
        if previous is None:
            return None
        idle_delta = current[0] - previous[0]
        total_delta = current[1] - previous[1]
        if total_delta <= 0 or idle_delta < 0:
            return None
        return round(max(0.0, min(100.0, (1.0 - idle_delta / total_delta) * 100.0)), 1)

    def _memory_metrics(self) -> dict[str, int | float | None]:
        try:
            values = _windows_memory() if _is_windows() else _posix_memory()
        except (AttributeError, OSError, ValueError):
            values = None
        if values is None:
            return {
                "total_bytes": None,
                "used_bytes": None,
                "available_bytes": None,
                "usage_percent": None,
            }
        total, available = values
        used = max(0, total - available)
        return {
            "total_bytes": total,
            "used_bytes": used,
            "available_bytes": available,
            "usage_percent": round((used / total) * 100, 1) if total else None,
        }

    def _uptime_seconds(self) -> float | None:
        try:
            value = _windows_uptime() if _is_windows() else _posix_uptime()
        except (AttributeError, OSError, ValueError):
            return None
        return round(value, 1) if value is not None else None

    def snapshot(self) -> dict[str, Any]:
        try:
            cpu_name = _cpu_name()
        except (AttributeError, OSError, ValueError):
            cpu_name = None
        try:
            platform_name = platform_module.platform()
        except (OSError, subprocess.SubprocessError):
            platform_name = os.name
        return {
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "platform": platform_name,
            "uptime_seconds": self._uptime_seconds(),
            "cpu": {
                "name": cpu_name,
                "usage_percent": self._cpu_usage_percent(),
                "logical_cores": os.cpu_count(),
            },
            "memory": self._memory_metrics(),
            "disks": collect_disk_metrics(self.data_path),
            "gpu": collect_gpu_metrics(),
        }


def collect_system_metrics(data_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Collect a one-shot snapshot; CPU usage is unavailable without a prior sample."""

    return HardwareMonitor(data_path).snapshot()
