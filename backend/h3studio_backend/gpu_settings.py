from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, MutableMapping


GPU_SETTINGS_VERSION = 1
GPU_SETTINGS_FILENAME = "gpu.json"


@dataclass(frozen=True, slots=True)
class NvidiaGpu:
    index: int
    uuid: str
    name: str
    memory_total_mib: int
    memory_free_mib: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "uuid": self.uuid,
            "name": self.name,
            "memory_total_mib": self.memory_total_mib,
            "memory_free_mib": self.memory_free_mib,
        }


def normalize_gpu_selector(value: object | None) -> str:
    raw = str(value or "auto").strip()
    if not raw or raw.casefold() == "auto":
        return "auto"
    lowered = raw.casefold()
    if lowered.startswith("cuda:"):
        raw = raw.split(":", 1)[1].strip()
    if raw.isdigit():
        return str(int(raw))
    if raw.upper().startswith(("GPU-", "MIG-")) and len(raw) <= 160:
        return raw
    raise ValueError("GPU selector must be 'auto', a physical GPU index, or an NVIDIA GPU/MIG UUID")


def query_nvidia_gpus() -> tuple[NvidiaGpu, ...]:
    command = shutil.which("nvidia-smi")
    if not command:
        return ()
    query = "index,uuid,name,memory.total,memory.free"
    try:
        completed = subprocess.run(
            [command, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return ()

    devices: list[NvidiaGpu] = []
    for row in csv.reader(completed.stdout.splitlines(), skipinitialspace=True):
        if len(row) != 5:
            continue
        try:
            index = int(row[0].strip())
            total = int(float(row[3].strip()))
            free = int(float(row[4].strip()))
        except (TypeError, ValueError):
            continue
        devices.append(
            NvidiaGpu(
                index=index,
                uuid=row[1].strip(),
                name=row[2].strip(),
                memory_total_mib=total,
                memory_free_mib=free,
            )
        )
    return tuple(sorted(devices, key=lambda item: item.index))


def read_persisted_gpu_selector(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return None
        return normalize_gpu_selector(payload.get("selector"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def persist_gpu_selector(path: Path, selector: object) -> str:
    normalized = normalize_gpu_selector(selector)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(
            {"version": GPU_SETTINGS_VERSION, "selector": normalized},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)
    return normalized


def _select_device(selector: str, devices: tuple[NvidiaGpu, ...]) -> NvidiaGpu | None:
    if not devices:
        return None
    if selector == "auto":
        return max(
            devices,
            key=lambda item: (item.memory_free_mib, item.memory_total_mib, -item.index),
        )
    if selector.isdigit():
        requested_index = int(selector)
        return next((item for item in devices if item.index == requested_index), None)
    requested_uuid = selector.casefold()
    return next((item for item in devices if item.uuid.casefold() == requested_uuid), None)


def _cuda_is_initialized() -> bool:
    torch_module = sys.modules.get("torch")
    cuda = getattr(torch_module, "cuda", None) if torch_module is not None else None
    is_initialized = getattr(cuda, "is_initialized", None)
    if not callable(is_initialized):
        return False
    try:
        return bool(is_initialized())
    except (AttributeError, RuntimeError):
        return False


def configure_cuda_visibility(
    settings_path: Path,
    *,
    explicit_selector: object | None = None,
    environ: MutableMapping[str, str] | None = None,
    devices: tuple[NvidiaGpu, ...] | None = None,
) -> dict[str, Any]:
    """Resolve one physical GPU before PyTorch imports the CUDA runtime.

    MMGP intentionally uses the process-default logical CUDA device.  H3 Studio
    therefore maps one physical GPU to logical ``cuda:0`` with
    ``CUDA_VISIBLE_DEVICES`` instead of attempting unsupported tensor-parallel
    execution inside a single generation.
    """

    target_env = os.environ if environ is None else environ
    discovered = query_nvidia_gpus() if devices is None else tuple(devices)
    inherited_visible = str(target_env.get("CUDA_VISIBLE_DEVICES") or "").strip()
    env_selector = str(target_env.get("H3_CUDA_DEVICE") or "").strip()
    persisted_selector = read_persisted_gpu_selector(settings_path)

    reason: str | None = None
    if explicit_selector is not None:
        raw_selector = explicit_selector
        source = "settings"
    elif env_selector:
        raw_selector = env_selector
        source = "H3_CUDA_DEVICE"
    elif inherited_visible:
        selected = _select_device(inherited_visible, discovered) if "," not in inherited_visible else None
        return {
            "selector": inherited_visible,
            "source": "CUDA_VISIBLE_DEVICES",
            "effective_visible_device": inherited_visible,
            "logical_device": "cuda:0",
            "selected_device": selected.to_dict() if selected else None,
            "devices": [item.to_dict() for item in discovered],
            "applied": False,
            "restart_required": False,
            "reason": (
                "Multiple CUDA devices were inherited; the current MMGP runtime still executes one job on logical cuda:0."
                if "," in inherited_visible
                else None
            ),
            "single_task_policy": "one_gpu_per_process",
            "tensor_parallel": False,
        }
    elif persisted_selector is not None:
        raw_selector = persisted_selector
        source = "persisted"
    else:
        raw_selector = "auto"
        source = "default"

    try:
        selector = normalize_gpu_selector(raw_selector)
    except ValueError as error:
        selector = "auto"
        reason = f"Invalid configured GPU selector; automatic selection was used: {error}"

    selected = _select_device(selector, discovered)
    if selected is None and selector != "auto" and discovered:
        reason = f"Configured GPU {selector!r} was not found; automatic selection was used."
        selector = "auto"
        selected = _select_device(selector, discovered)

    visible_device = None
    if selected is not None:
        visible_device = selected.uuid or str(selected.index)
    elif selector != "auto":
        visible_device = selector

    applied = False
    if visible_device:
        if _cuda_is_initialized() and target_env.get("CUDA_VISIBLE_DEVICES") != visible_device:
            reason = reason or "CUDA was already initialized; restart H3 Studio to apply the selected GPU."
        else:
            target_env["CUDA_VISIBLE_DEVICES"] = visible_device
            applied = True

    return {
        "selector": selector,
        "source": source,
        "effective_visible_device": visible_device or inherited_visible or None,
        "logical_device": "cuda:0",
        "selected_device": selected.to_dict() if selected else None,
        "devices": [item.to_dict() for item in discovered],
        "applied": applied,
        "restart_required": False,
        "reason": reason,
        "single_task_policy": "one_gpu_per_process",
        "tensor_parallel": False,
    }


def public_gpu_settings(
    startup_state: Mapping[str, Any],
    *,
    persisted_selector: str | None = None,
    restart_required: bool = False,
) -> dict[str, Any]:
    payload = dict(startup_state)
    if persisted_selector is not None:
        payload["selector"] = normalize_gpu_selector(persisted_selector)
    payload["restart_required"] = bool(restart_required)
    payload["devices"] = [item.to_dict() for item in query_nvidia_gpus()]
    return payload


__all__ = [
    "GPU_SETTINGS_FILENAME",
    "NvidiaGpu",
    "configure_cuda_visibility",
    "normalize_gpu_selector",
    "persist_gpu_selector",
    "public_gpu_settings",
    "query_nvidia_gpus",
    "read_persisted_gpu_selector",
]
