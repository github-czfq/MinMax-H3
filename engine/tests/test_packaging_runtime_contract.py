from __future__ import annotations

import importlib.util
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGING_ROOT = REPO_ROOT / "packaging"


def load_runtime_health():
    path = PACKAGING_ROOT / "runtime_health.py"
    spec = importlib.util.spec_from_file_location("h3_packaging_runtime_health", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runtime_health_requires_pinned_standalone_comfy_kitchen(monkeypatch):
    runtime_health = load_runtime_health()
    assert "comfy_kitchen" in runtime_health.INFERENCE_IMPORTS
    assert runtime_health.PINNED_INFERENCE_VERSIONS == {
        "comfy_kitchen": ("comfy-kitchen", "0.2.28"),
        "sageattention": (
            "sageattention",
            "2.2.0+cu130torch2.10.0andhigher.post6",
        ),
    }

    monkeypatch.setattr(runtime_health.importlib.metadata, "version", lambda name: "0.2.27")
    status = runtime_health.pinned_version_status(runtime_health.PINNED_INFERENCE_VERSIONS)
    assert status["comfy_kitchen"] == {
        "ok": False,
        "distribution": "comfy-kitchen",
        "expected": "0.2.28",
        "actual": "0.2.27",
    }
    assert status["sageattention"]["ok"] is False


def test_release_builds_validate_cached_runtime_contract():
    contract = (PACKAGING_ROOT / "Runtime-DependencyContract.ps1").read_text(encoding="utf-8")
    assert '$RuntimeDependencyContractVersion = "2026-08-12.2"' in contract
    assert '$RequiredComfyKitchenVersion = "0.2.28"' in contract
    assert "Get-RuntimeRequirementsFingerprint" in contract
    assert "runtime-manifest.json" in contract
    assert "metadata.version('comfy-kitchen')" in contract or 'metadata.version("comfy-kitchen")' in contract
    assert "from transformers import AutoModelForCausalLM" in contract
    assert "import numpy as np" in contract
    assert "np.asarray([1.0, 2.0], dtype=np.float32)" in contract

    runtime_builder = (PACKAGING_ROOT / "Build-PythonRuntime.ps1").read_text(encoding="utf-8")
    assert "requirementsSha256 = $requirementsSha256" in runtime_builder
    assert "dependencyContractVersion = $RuntimeDependencyContractVersion" in runtime_builder

    for name in ("Build-Portable.ps1", "Build-Installer.ps1"):
        source = (PACKAGING_ROOT / name).read_text(encoding="utf-8")
        assert "Runtime-DependencyContract.ps1" in source
        assert "Test-CachedPythonRuntime" in source
        assert '"-Force"' in source
        assert 'Join-Path $ScriptRoot "model-package.manifest.json"' in source


def test_release_builds_embed_the_exact_all_mode_manifest_by_default():
    all_mode_manifest = json.loads(
        (PACKAGING_ROOT / "model-package.manifest.json").read_text(encoding="utf-8")
    )
    assert all_mode_manifest["catalogPackId"] == "h3-all-modes"
    artifact_ids = {
        item["id"]
        for section in ("models", "auxiliary", "turbo_loras")
        for item in all_mode_manifest[section]
    }
    assert {
        "ref2va_full_int8",
        "fl2va_pruned_int8",
        "turbo_lightx2v_rank21",
        "turbo_lightx2v_ref_rank20",
        "turbo_ema_ckpt850",
        "turbo_ckpt500",
    } <= artifact_ids
    assert "ref2va_pruned_int8" not in artifact_ids

    release_contract = (PACKAGING_ROOT / "Test-ReleaseLayout.ps1").read_text(encoding="utf-8")
    assert "h3-all-modes" in release_contract
    assert "fl2va_pruned_int8" in release_contract
    assert "turbo_ema_ckpt850" in release_contract
    assert "turbo_ckpt500" in release_contract
    assert "modelPackageManifestSha256" in release_contract


def test_release_runtime_contract_preserves_comfyui_isolation():
    runtime_health = load_runtime_health()
    assert {"comfy", "comfyui"} <= runtime_health.FORBIDDEN_DISTRIBUTIONS
    assert {"comfy", "comfyui"} <= runtime_health.FORBIDDEN_IMPORTS
    assert "comfy_kitchen" not in runtime_health.FORBIDDEN_IMPORTS


def test_release_runtime_contract_rejects_all_runtime_test_assets():
    runtime_health = load_runtime_health()
    assert not hasattr(runtime_health, "PRESERVED_NUMPY_TEST_ASSET")

    layout = (PACKAGING_ROOT / "Test-ReleaseLayout.ps1").read_text(encoding="utf-8")
    assert "preservedRuntimeTestAsset" not in layout
    assert "preservedRuntimeTestDirectory" not in layout
    assert "runtime/python/(?:.*/)?(?:test|tests)/" in layout


def test_release_runtime_prunes_dependency_testing_token_sources():
    contract = (PACKAGING_ROOT / "Runtime-DependencyContract.ps1").read_text(encoding="utf-8")
    layout = (PACKAGING_ROOT / "Test-ReleaseLayout.ps1").read_text(encoding="utf-8")

    assert "Lib/site-packages/transformers/testing_utils.py" in contract
    assert "Lib/site-packages/numpy/conftest.py" in contract
    assert "Lib\\site-packages\\numpy\\testing\\_private\\utils.py" in contract
    assert "pd_NA = object()" in contract
    assert "runtime\\python\\Lib\\site-packages\\transformers\\testing_utils.py" in layout
    assert "runtime\\python\\Lib\\site-packages\\numpy\\conftest.py" in layout
    assert "Release contains credential-like literal values" in layout
    assert "huggingFace =" in layout
    assert "(?:proj|admin|svcacct)-" in layout
    assert "awsAccessKey =" in layout
    assert "jwt =" in layout
    assert "bearerToken =" in layout
    assert "$relative -match '^data/'" in layout
    assert "outputs/README.txt" in layout
