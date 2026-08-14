from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFY_SCRIPT = REPO_ROOT / "scripts" / "verify-models.ps1"
POWERSHELL = shutil.which("powershell.exe") or shutil.which("pwsh")


def _run_verify(tmp_path: Path, payload: bytes, *, expected_hash: str) -> subprocess.CompletedProcess[str]:
    model_root = tmp_path / "models"
    model_root.mkdir()
    filename = "alternate-variant-test.safetensors"
    (model_root / filename).write_bytes(payload)

    primary = b"primary-artifact"
    manifest = {
        "search_roots": {"managed": "data/verify-models-test-missing"},
        "models": [
            {
                "id": "alternate_test",
                "kind": "diffusion_model",
                "canonical_path": filename,
                "size": len(primary),
                "sha256": hashlib.sha256(primary).hexdigest(),
                "alternate_artifacts": [
                    {"size": len(payload), "sha256": expected_hash},
                ],
            }
        ],
        "auxiliary": [],
        "accelerators": [],
    }
    manifest_path = tmp_path / "models.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    return subprocess.run(
        [
            str(POWERSHELL),
            "-NoLogo",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(VERIFY_SCRIPT),
            "-Manifest",
            str(manifest_path),
            "-Roots",
            str(model_root),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.skipif(POWERSHELL is None, reason="PowerShell is required")
def test_verify_models_accepts_an_explicit_alternate_size_and_hash(tmp_path: Path):
    payload = b"alternate-artifact"
    result = _run_verify(tmp_path, payload, expected_hash=hashlib.sha256(payload).hexdigest())

    assert result.returncode == 0, result.stdout + result.stderr
    assert "compatible" in result.stdout


@pytest.mark.skipif(POWERSHELL is None, reason="PowerShell is required")
def test_verify_models_rejects_a_hash_not_pinned_for_the_alternate_size(tmp_path: Path):
    payload = b"alternate-artifact"
    result = _run_verify(tmp_path, payload, expected_hash=hashlib.sha256(b"same-size-wrong-hsh").hexdigest())

    assert result.returncode == 2, result.stdout + result.stderr
    assert "hash-mismatch" in result.stdout
