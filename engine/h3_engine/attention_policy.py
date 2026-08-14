from __future__ import annotations

import os
import re
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version


SAGE_SM120_PV_ENV = "H3_STUDIO_SAGE_SM120_PV"
_SAGE_VERSION_RE = re.compile(r"^\s*(\d+)\.(\d+)(?:\.(\d+))?")
_POST_RELEASE_RE = re.compile(r"(?:^|[.+_-])post(\d+)(?:$|[.+_-])", re.IGNORECASE)


@dataclass(frozen=True)
class SageSm120PvDecision:
    backend: str
    source: str
    sageattention_version: str


def installed_sageattention_version() -> str:
    try:
        return version("sageattention")
    except PackageNotFoundError:
        return "unknown"


def _version_defaults_to_fp8(value: str) -> bool:
    match = _SAGE_VERSION_RE.match(value)
    if match is None:
        return False
    base = tuple(int(part or 0) for part in match.groups())
    if base[0] != 2:
        return False
    if base > (2, 2, 0):
        return True
    if base < (2, 2, 0):
        return False
    posts = [int(item) for item in _POST_RELEASE_RE.findall(value)]
    return bool(posts and max(posts) >= 6)


def resolve_sage_sm120_pv_backend(
    *,
    environment_value: str | None = None,
    sageattention_version: str | None = None,
) -> SageSm120PvDecision:
    raw_environment = os.getenv(SAGE_SM120_PV_ENV) if environment_value is None else environment_value
    normalized_environment = str(raw_environment or "").strip().casefold()
    detected_version = (
        installed_sageattention_version()
        if sageattention_version is None
        else str(sageattention_version or "unknown")
    )
    if normalized_environment in {"fp16", "fp8"}:
        return SageSm120PvDecision(normalized_environment, "environment", detected_version)
    if normalized_environment:
        return SageSm120PvDecision("fp16", "invalid_environment_conservative", detected_version)
    if _version_defaults_to_fp8(detected_version):
        return SageSm120PvDecision("fp8", "sageattention_post6_or_newer", detected_version)
    return SageSm120PvDecision("fp16", "unknown_or_legacy_conservative", detected_version)
