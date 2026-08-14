from __future__ import annotations

import pytest

from h3_engine.attention_policy import resolve_sage_sm120_pv_backend


@pytest.mark.parametrize("environment", ["fp16", "FP16", " fp16 "])
def test_explicit_fp16_environment_wins_over_fixed_version(environment):
    decision = resolve_sage_sm120_pv_backend(
        environment_value=environment,
        sageattention_version="2.2.0+cu130torch2.10.0andhigher.post6",
    )
    assert decision.backend == "fp16"
    assert decision.source == "environment"


def test_explicit_fp8_environment_wins_over_legacy_version():
    decision = resolve_sage_sm120_pv_backend(
        environment_value="fp8",
        sageattention_version="2.2.0+cu130torch2.9.0andhigher.post4",
    )
    assert decision.backend == "fp8"
    assert decision.source == "environment"


@pytest.mark.parametrize(
    "sage_version",
    [
        "2.2.0+cu130torch2.10.0andhigher.post6",
        "2.2.0+cu130torch2.10.0andhigher.post7",
        "2.2.0.post6",
        "2.2.1+cu130torch2.10.0andhigher.post1",
        "2.3.0",
    ],
)
def test_post6_and_newer_compatible_sage2_builds_default_to_fp8(sage_version):
    decision = resolve_sage_sm120_pv_backend(
        environment_value="",
        sageattention_version=sage_version,
    )
    assert decision.backend == "fp8"
    assert decision.source == "sageattention_post6_or_newer"


@pytest.mark.parametrize(
    "sage_version",
    [
        "2.1.0",
        "2.2.0+cu130torch2.9.0andhigher.post4",
        "2.2.0+cu130torch2.10.0andhigher.post5",
        "3.0.0",
        "unknown",
        "",
    ],
)
def test_legacy_or_unknown_builds_keep_conservative_fp16_default(sage_version):
    decision = resolve_sage_sm120_pv_backend(
        environment_value="",
        sageattention_version=sage_version,
    )
    assert decision.backend == "fp16"
    assert decision.source == "unknown_or_legacy_conservative"


def test_invalid_environment_value_is_conservative_even_on_post6():
    decision = resolve_sage_sm120_pv_backend(
        environment_value="fastest",
        sageattention_version="2.2.0+cu130torch2.10.0andhigher.post6",
    )
    assert decision.backend == "fp16"
    assert decision.source == "invalid_environment_conservative"
