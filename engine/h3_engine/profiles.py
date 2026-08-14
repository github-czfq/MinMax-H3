from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Any, Callable

from .types import AccelerationMode, AttentionMode, JsonModel, PerformanceProfile


@dataclass(frozen=True)
class ResolvedProfile(JsonModel):
    requested: PerformanceProfile
    effective: PerformanceProfile
    attention_mode: AttentionMode
    attention: str
    attention_available: bool
    wangp_memory_profile: str
    cli_args: tuple[str, ...]
    settings: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    enabled: bool = True


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def resolve_profile(
    requested: PerformanceProfile,
    *,
    turbo_enabled: bool,
    acceleration_mode: AccelerationMode = AccelerationMode.NATIVE,
    attention_mode: AttentionMode = AttentionMode.AUTO,
    module_available: Callable[[str], bool] = _module_available,
) -> ResolvedProfile:
    sage_available = module_available("sageattention")
    warnings: list[str] = []
    if attention_mode == AttentionMode.SDPA:
        attention = "sdpa"
        attention_available = True
    elif attention_mode == AttentionMode.SAGE2:
        attention = "sage2"
        attention_available = sage_available
    elif requested == PerformanceProfile.STABLE:
        attention = "sdpa"
        attention_available = True
    elif sage_available:
        attention = "sage2"
        attention_available = True
    else:
        attention = "sdpa"
        attention_available = True
        warnings.append("SageAttention 2 is unavailable; automatic attention selected PyTorch SDPA")

    effective = requested
    enabled = True
    if requested == PerformanceProfile.TURBO and not turbo_enabled:
        effective = PerformanceProfile.BALANCED
        enabled = False
        warnings.append("Turbo is benchmark-gated and is disabled; using the balanced policy")

    settings: dict[str, Any] = {
        "override_attention": attention,
        "override_profile": 4,
        "acceleration_mode": acceleration_mode.value,
        "attention_mode": attention_mode.value,
    }
    if effective == PerformanceProfile.TURBO:
        settings["skip_steps_cache_type"] = "spectrum"
    return ResolvedProfile(
        requested=requested,
        effective=effective,
        attention_mode=attention_mode,
        attention=attention,
        attention_available=attention_available,
        wangp_memory_profile="4",
        cli_args=("--attention", attention, "--profile", "4"),
        settings=settings,
        warnings=tuple(warnings),
        enabled=enabled,
    )
