from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen


FORBIDDEN_DISTRIBUTIONS = {"gradio", "gradio-client", "comfy", "comfyui"}
FORBIDDEN_IMPORTS = {"gradio", "gradio_client", "comfy", "comfyui"}
BASE_IMPORTS = ("fastapi", "httpx", "keyring", "PIL", "pydantic", "uvicorn")
INFERENCE_IMPORTS = (
    "torch",
    "torchvision",
    "torchaudio",
    "triton",
    "mmgp",
    "comfy_kitchen",
    "diffusers",
    "transformers",
    "accelerate",
    "safetensors",
    "sageattention",
)
PINNED_INFERENCE_VERSIONS = {
    "comfy_kitchen": ("comfy-kitchen", "0.2.28"),
    "sageattention": ("sageattention", "2.2.0+cu130torch2.10.0andhigher.post6"),
}
RELEASE_CONTENT_MANIFEST = "config/release-content.manifest.json"
REQUIRED_MODEL_DIRECTORIES = ("diffusion_models", "vae", "loras", "text_encoders")
MODEL_DIRECTORY_NAMES = {
    "model",
    "models",
    "checkpoint",
    "checkpoints",
    "diffusion_models",
    "text_encoder",
    "text_encoders",
    "vae",
    "lora",
    "loras",
    "controlnet",
    "unet",
}
FORBIDDEN_ENGINE_ROOTS = {"wgp", "gradio", "gradio_client", "comfy", "comfyui"}
FORBIDDEN_ENGINE_MODULES = {"shared.api", "shared.api_cli", "shared.api_webui"}


def normalize_package_relative_path(value: Any) -> str:
    if not isinstance(value, str) or not value or value != value.strip() or "\0" in value:
        raise ValueError("asset path must be a non-empty string without surrounding whitespace")
    normalized = value.replace("\\", "/")
    parts = normalized.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"asset path is not a normalized package-relative path: {value!r}")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise ValueError(f"asset path must be relative to the package root: {value!r}")
    return "/".join(parts)


def normalized_extension_list(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty array")
    extensions: list[str] = []
    for item in value:
        if (
            not isinstance(item, str)
            or not item.startswith(".")
            or item != item.strip()
            or len(item) < 2
            or "/" in item
            or "\\" in item
        ):
            raise ValueError(f"{field} contains an invalid extension: {item!r}")
        extensions.append(item.casefold())
    if len(set(extensions)) != len(extensions):
        raise ValueError(f"{field} contains duplicate extensions")
    return tuple(extensions)


def load_release_content_contract(manifest_path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read release content manifest: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("release content manifest root must be an object")
    if type(payload.get("schemaVersion")) is not int or payload["schemaVersion"] != 1:
        raise ValueError("release content manifest schemaVersion must be 1")

    raw_assets = payload.get("allowedRuntimeAssets")
    if not isinstance(raw_assets, list) or not raw_assets:
        raise ValueError("allowedRuntimeAssets must be a non-empty array")
    assets: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for index, raw_record in enumerate(raw_assets):
        if not isinstance(raw_record, dict):
            raise ValueError(f"allowedRuntimeAssets[{index}] must be an object")
        relative = normalize_package_relative_path(raw_record.get("path"))
        normalized_key = relative.casefold()
        if normalized_key.startswith("data/models/"):
            raise ValueError(f"runtime assets cannot be allowed under data/models: {relative}")
        if normalized_key in seen_paths:
            raise ValueError(f"allowedRuntimeAssets contains a duplicate path: {relative}")
        seen_paths.add(normalized_key)
        expected_bytes = raw_record.get("bytes")
        expected_sha256 = raw_record.get("sha256")
        if type(expected_bytes) is not int or expected_bytes <= 0:
            raise ValueError(f"allowedRuntimeAssets[{index}].bytes must be a positive integer")
        if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9A-Fa-f]{64}", expected_sha256):
            raise ValueError(f"allowedRuntimeAssets[{index}].sha256 must be a 64-digit hexadecimal digest")
        assets.append(
            {
                "path": relative,
                "bytes": expected_bytes,
                "sha256": expected_sha256.casefold(),
            }
        )

    threshold = payload.get("genericWeightSizeThreshold")
    if type(threshold) is not int or threshold < 0:
        raise ValueError("genericWeightSizeThreshold must be a non-negative integer")
    always_forbidden = normalized_extension_list(
        payload.get("alwaysForbiddenWeightExtensions"),
        "alwaysForbiddenWeightExtensions",
    )
    generic_weights = normalized_extension_list(
        payload.get("genericWeightExtensions"),
        "genericWeightExtensions",
    )
    if set(always_forbidden) & set(generic_weights):
        raise ValueError("weight extension lists must not overlap")
    return {
        "schemaVersion": 1,
        "allowedRuntimeAssets": tuple(assets),
        "alwaysForbiddenWeightExtensions": frozenset(always_forbidden),
        "genericWeightExtensions": frozenset(generic_weights),
        "genericWeightSizeThreshold": threshold,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_runtime_assets(root: Path, contract: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    results: list[dict[str, Any]] = []
    failures: list[str] = []
    for record in contract["allowedRuntimeAssets"]:
        relative = record["path"]
        path = root.joinpath(*relative.split("/"))
        result: dict[str, Any] = {
            "path": relative,
            "expectedBytes": record["bytes"],
            "expectedSha256": record["sha256"],
            "ok": False,
        }
        if not path.is_file():
            result["error"] = "file is missing"
            failures.append(f"allowed runtime asset is missing: {relative}")
            results.append(result)
            continue
        try:
            result["actualBytes"] = path.stat().st_size
            result["actualSha256"] = sha256_file(path)
        except OSError as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            failures.append(f"allowed runtime asset cannot be read: {relative}")
            results.append(result)
            continue
        result["ok"] = (
            result["actualBytes"] == result["expectedBytes"]
            and result["actualSha256"] == result["expectedSha256"]
        )
        if not result["ok"]:
            failures.append(f"allowed runtime asset integrity mismatch: {relative}")
        results.append(result)
    return results, failures


def inspect_model_directories(root: Path) -> tuple[dict[str, Any], list[str]]:
    models_root = root / "data" / "models"
    actual = sorted(path.name for path in models_root.iterdir() if path.is_dir()) if models_root.is_dir() else []
    expected = list(REQUIRED_MODEL_DIRECTORIES)
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    files = (
        sorted(path.relative_to(root).as_posix() for path in models_root.rglob("*") if path.is_file())
        if models_root.is_dir()
        else []
    )
    failures = [f"missing model classification directory: data/models/{name}" for name in missing]
    failures.extend(f"unexpected model classification directory: data/models/{name}" for name in unexpected)
    if files:
        failures.append("model classification directories must be empty: " + ", ".join(files))
    return {
        "root": "data/models",
        "expected": expected,
        "actual": actual,
        "missing": missing,
        "unexpected": unexpected,
        "files": files,
        "empty": not files,
        "ok": models_root.is_dir() and not missing and not unexpected and not files,
    }, failures


def find_bundled_model_files(root: Path, contract: dict[str, Any]) -> list[str]:
    allowed_paths = {
        record["path"].casefold()
        for record in contract["allowedRuntimeAssets"]
    }
    always_forbidden = contract["alwaysForbiddenWeightExtensions"]
    generic_weights = contract["genericWeightExtensions"]
    generic_threshold = contract["genericWeightSizeThreshold"]
    findings: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        normalized_relative = relative.as_posix().casefold()
        if normalized_relative in allowed_paths:
            continue
        suffix = path.suffix.casefold()
        is_managed_model = normalized_relative.startswith("data/models/")
        in_python_runtime = normalized_relative.startswith("runtime/python/")
        is_generic_weight = False
        if suffix in generic_weights:
            try:
                exceeds_threshold = path.stat().st_size > generic_threshold
            except OSError:
                exceeds_threshold = True
            is_generic_weight = (
                not in_python_runtime
                or exceeds_threshold
                or any(part.casefold() in MODEL_DIRECTORY_NAMES for part in relative.parts)
            )
        if suffix in always_forbidden or is_managed_model or is_generic_weight:
            findings.append(relative.as_posix())
    return sorted(findings, key=str.casefold)


def import_status(names: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name in names:
        try:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", None)
            if version is None:
                distribution = "Pillow" if name == "PIL" else name
                try:
                    version = importlib.metadata.version(distribution)
                except importlib.metadata.PackageNotFoundError:
                    version = None
            result[name] = {"ok": True, "version": version}
        except BaseException as exc:
            result[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return result


def inference_pipeline_import_status() -> dict[str, Any]:
    try:
        import numpy as np
        import scipy.sparse  # noqa: F401
        from transformers import AutoModelForCausalLM

        probe = np.asarray([1.0, 2.0], dtype=np.float32)
        if probe.shape != (2,) or probe.dtype != np.dtype("float32"):
            raise RuntimeError("NumPy public API probe returned an unexpected result")

        return {
            "ok": True,
            "transformersSymbol": AutoModelForCausalLM.__name__,
            "numpyDtype": str(probe.dtype),
        }
    except BaseException as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def pinned_version_status(
    pins: dict[str, tuple[str, str]],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for import_name, (distribution, expected) in pins.items():
        try:
            actual = importlib.metadata.version(distribution)
            result[import_name] = {
                "ok": actual == expected,
                "distribution": distribution,
                "expected": expected,
                "actual": actual,
            }
        except importlib.metadata.PackageNotFoundError:
            result[import_name] = {
                "ok": False,
                "distribution": distribution,
                "expected": expected,
                "actual": None,
                "error": "distribution metadata is missing",
            }
    return result


def installed_forbidden() -> list[str]:
    installed = {
        distribution.metadata.get("Name", "").strip().casefold()
        for distribution in importlib.metadata.distributions()
    }
    findings = sorted(name for name in FORBIDDEN_DISTRIBUTIONS if name in installed)
    for name in FORBIDDEN_IMPORTS:
        try:
            if importlib.util.find_spec(name) is not None:
                findings.append(f"import:{name}")
        except (ImportError, ValueError):
            pass
    return sorted(set(findings))


def forbidden_engine_module(name: str) -> bool:
    normalized = name.casefold()
    root = normalized.split(".", 1)[0]
    return root in FORBIDDEN_ENGINE_ROOTS or normalized in FORBIDDEN_ENGINE_MODULES


def literal_import_target(node: ast.Call) -> str | None:
    is_builtin = isinstance(node.func, ast.Name) and node.func.id == "__import__"
    is_import_module = isinstance(node.func, ast.Name) and node.func.id == "import_module"
    is_importlib = (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "import_module"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "importlib"
    )
    if not (is_builtin or is_import_module or is_importlib) or not node.args:
        return None
    first = node.args[0]
    return first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else None


def scan_engine(engine_root: Path) -> list[str]:
    findings: list[str] = []
    if not engine_root.is_dir():
        return ["engine directory is missing"]
    for path in engine_root.rglob("*.py"):
        if any(part in {"tests", "__pycache__", ".pytest_cache"} for part in path.parts):
            continue
        relative = path.relative_to(engine_root)
        normalized_parts = tuple(part.casefold() for part in relative.parts)
        if normalized_parts[-1] == "wgp.py" or normalized_parts[-2:] in {
            ("shared", "api.py"),
            ("shared", "api_cli.py"),
            ("shared", "api_webui.py"),
        }:
            findings.append(f"{relative.as_posix()}: forbidden legacy runtime file")
            continue
        try:
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=str(path))
        except (OSError, SyntaxError, UnicodeError) as exc:
            findings.append(f"{relative.as_posix()}: invalid Python source ({exc})")
            continue
        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                targets = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
            elif isinstance(node, ast.Call):
                target = literal_import_target(node)
                targets = [target] if target else []
            for target in targets:
                if forbidden_engine_module(target):
                    findings.append(f"{relative.as_posix()}:{node.lineno}: {target}")
    return findings


def probe_backend(package_root: Path, distribution: str, timeout: float = 30.0) -> dict[str, Any]:
    python = package_root / "runtime" / "python" / "python.exe"
    backend = package_root / "backend"
    engine = package_root / "engine"
    token = secrets.token_urlsafe(32)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = int(listener.getsockname()[1])
    probe_root = Path(tempfile.mkdtemp(prefix="h3-studio-release-probe-"))
    probe_data = probe_root / "data"
    probe_library = probe_root / "library"
    probe_models = probe_root / "models"
    for path in (probe_data, probe_library, probe_models):
        path.mkdir(parents=True, exist_ok=True)
    process = None
    try:
        env = os.environ.copy()
        env.update(
            {
                "PYTHONPATH": os.pathsep.join((str(backend), str(engine))),
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "HF_HOME": str(probe_root / "cache" / "huggingface"),
                "TORCH_HOME": str(probe_root / "cache" / "torch"),
                "H3_STUDIO_ROOT": str(package_root),
                "H3_STUDIO_DATA_DIR": str(probe_data),
                "H3_STUDIO_LIBRARY_DIR_OVERRIDE": str(probe_library),
                "H3_STUDIO_LIBRARY_DIR": str(probe_library),
                "H3_LIBRARY_DIR": str(probe_library),
                "H3_STUDIO_DISTRIBUTION": distribution,
                "H3_STORAGE_MODE": distribution,
                "H3_STUDIO_RELEASE_STRICT": "1",
                "H3_STUDIO_FFMPEG_DIR": str(package_root / "tools" / "ffmpeg"),
                "H3_MODEL_ROOTS": str(probe_models),
                "H3_STUDIO_TOKEN": token,
                "H3_ENGINE_MODULE": "h3_engine",
            }
        )
        env["PATH"] = str(package_root / "tools" / "ffmpeg") + os.pathsep + env.get("PATH", "")
        process = subprocess.Popen(
            [str(python), "-B", "-m", "h3studio_backend", "--port", str(port), "--log-level", "warning"],
            cwd=backend,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        url = f"http://127.0.0.1:{port}/v1/health"
        deadline = time.monotonic() + timeout
        last_error = "backend did not answer"
        while time.monotonic() < deadline:
            if process.poll() is not None:
                stderr = process.stderr.read(4096) if process.stderr else ""
                raise RuntimeError(f"backend exited with {process.returncode}: {stderr}")
            try:
                request = Request(url, headers={"Authorization": f"Bearer {token}"})
                with urlopen(request, timeout=2) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                return {"ok": True, "status": response.status, "payload": payload}
            except (OSError, URLError, ValueError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(0.15)
        raise RuntimeError(last_error)
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        shutil.rmtree(probe_root, ignore_errors=True)


def main() -> int:
    # Release probes must never leave bytecode or cache files in the package tree.
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    parser = argparse.ArgumentParser(description="Validate an H3 Studio Windows release runtime")
    parser.add_argument("--package-root", type=Path)
    parser.add_argument("--engine-root", type=Path)
    parser.add_argument("--require-inference", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--probe-backend", action="store_true")
    parser.add_argument("--distribution", choices=("portable", "installed"), default="portable")
    args = parser.parse_args()

    failures: list[str] = []
    warnings: list[str] = []
    report: dict[str, Any] = {
        "ok": False,
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "architecture": platform.architecture()[0],
            "executable": sys.executable,
            "isolated": bool(sys.flags.isolated),
        },
    }
    if platform.python_version() != "3.11.14":
        failures.append("runtime must use CPython 3.11.14")
    if platform.python_implementation() != "CPython" or platform.architecture()[0] != "64bit":
        failures.append("runtime must be 64-bit CPython")
    if not sys.flags.isolated:
        failures.append("runtime must use an isolated python311._pth configuration")

    base = import_status(BASE_IMPORTS)
    report["baseImports"] = base
    failures.extend(f"base import failed: {name}" for name, item in base.items() if not item["ok"])

    forbidden = installed_forbidden()
    report["forbiddenPackages"] = forbidden
    if forbidden:
        failures.append("forbidden ComfyUI/Gradio packages are installed")

    if os.name == "nt" and base.get("keyring", {}).get("ok"):
        try:
            import keyring

            keyring_backend = type(keyring.get_keyring()).__module__ + "." + type(keyring.get_keyring()).__name__
            report["keyringBackend"] = keyring_backend
            if "windows" not in keyring_backend.casefold() and "winvault" not in keyring_backend.casefold():
                failures.append(f"Windows Credential Manager keyring is unavailable: {keyring_backend}")
        except BaseException as exc:
            failures.append(f"keyring backend probe failed: {type(exc).__name__}: {exc}")

    if args.require_inference:
        inference = import_status(INFERENCE_IMPORTS)
        report["inferenceImports"] = inference
        failures.extend(f"inference import failed: {name}" for name, item in inference.items() if not item["ok"])
        pipeline_import = inference_pipeline_import_status()
        report["inferencePipelineImport"] = pipeline_import
        if not pipeline_import["ok"]:
            failures.append(f"inference pipeline import failed: {pipeline_import['error']}")
        inference_versions = pinned_version_status(PINNED_INFERENCE_VERSIONS)
        report["inferenceVersions"] = inference_versions
        failures.extend(
            (
                f"inference package version mismatch: {item['distribution']} "
                f"expected {item['expected']}, found {item['actual'] or 'missing'}"
            )
            for item in inference_versions.values()
            if not item["ok"]
        )
        try:
            import torch

            cuda = {
                "available": torch.cuda.is_available(),
                "torchVersion": torch.__version__,
                "cudaRuntime": torch.version.cuda,
                "deviceCount": torch.cuda.device_count(),
            }
            if torch.cuda.is_available():
                device = torch.cuda.get_device_properties(0)
                cuda.update(
                    {
                        "device": device.name,
                        "computeCapability": f"{device.major}.{device.minor}",
                        "totalVramBytes": device.total_memory,
                    }
                )
            elif args.require_cuda:
                failures.append("CUDA is required but torch.cuda.is_available() is false")
            else:
                warnings.append("CUDA is unavailable; GPU generation was not validated")
            report["cuda"] = cuda
        except BaseException as exc:
            failures.append(f"CUDA probe failed: {type(exc).__name__}: {exc}")

    if args.engine_root:
        engine_findings = scan_engine(args.engine_root.resolve())
        report["forbiddenEngineImports"] = engine_findings
        if engine_findings:
            failures.append("engine imports legacy WanGP API, Gradio, or ComfyUI modules")

    if args.package_root:
        root = args.package_root.resolve()
        required_paths = (
            root / "backend" / "h3studio_backend" / "__main__.py",
            root / "engine" / "h3_engine" / "__init__.py",
            root / "runtime" / "python" / "python.exe",
            root / "tools" / "ffmpeg" / "ffmpeg.exe",
            root / "tools" / "ffmpeg" / "ffprobe.exe",
            root / "licenses" / "THIRD-PARTY-NOTICES.txt",
            root / "licenses" / "EULA.txt",
            root / "licenses" / "APPLICABLE-REGION-NOTICE.txt",
            root / "licenses" / "MiniMax-H3-LICENSE.txt",
            root / "licenses" / "WanGP-LICENSE.txt",
            root / "licenses" / "CPython-LICENSE.txt",
            root / "licenses" / "FFmpeg-LICENSE.txt",
            root / "config" / "FIRST-RUN-CHECKLIST.json",
            root / "config" / "model-package.manifest.json",
            root.joinpath(*RELEASE_CONTENT_MANIFEST.split("/")),
            root / "SBOM.cdx.json",
            root / "PACKAGE-MANIFEST.json",
        )
        required_paths += (
            (root / "H3-Studio.exe", root / "config" / "portable.json")
            if args.distribution == "portable"
            else (root / "H3-Studio.exe", root / "config" / "installed.json")
        )
        missing = [str(path.relative_to(root)) for path in required_paths if not path.is_file()]
        report["missingLayoutPaths"] = missing
        failures.extend(f"missing package path: {path}" for path in missing)

        model_directories, model_directory_failures = inspect_model_directories(root)
        report["modelDirectories"] = model_directories
        failures.extend(model_directory_failures)

        pth_path = root / "runtime" / "python" / "python311._pth"
        pth_entries = pth_path.read_text(encoding="ascii").splitlines() if pth_path.is_file() else []
        required_pth_entries = {r"..\..\backend", r"..\..\engine"}
        report["pythonPathEntries"] = pth_entries
        if not required_pth_entries.issubset(set(pth_entries)):
            failures.append("python311._pth does not include portable backend and engine paths")

        runtime_root = root / "runtime" / "python"
        runtime_test_files = sorted(
            path.relative_to(root).as_posix()
            for path in runtime_root.rglob("*")
            if path.is_file()
            and any(part.casefold() in {"test", "tests"} for part in path.relative_to(runtime_root).parts[:-1])
        )
        report["runtimeTestAssets"] = runtime_test_files
        if runtime_test_files:
            failures.append(
                "Python runtime contains forbidden test assets: " + ", ".join(runtime_test_files)
            )

        engine_findings = scan_engine(root / "engine")
        report["forbiddenEngineImports"] = engine_findings
        if engine_findings:
            failures.append("engine imports legacy WanGP API, Gradio, or ComfyUI modules")

        release_contract: dict[str, Any] | None = None
        release_manifest_path = root.joinpath(*RELEASE_CONTENT_MANIFEST.split("/"))
        if release_manifest_path.is_file():
            try:
                release_contract = load_release_content_contract(release_manifest_path)
                report["releaseContentContract"] = {
                    "ok": True,
                    "path": RELEASE_CONTENT_MANIFEST,
                    "schemaVersion": release_contract["schemaVersion"],
                    "allowedRuntimeAssetCount": len(release_contract["allowedRuntimeAssets"]),
                    "alwaysForbiddenWeightExtensions": sorted(
                        release_contract["alwaysForbiddenWeightExtensions"]
                    ),
                    "genericWeightExtensions": sorted(release_contract["genericWeightExtensions"]),
                    "genericWeightSizeThreshold": release_contract["genericWeightSizeThreshold"],
                }
            except ValueError as exc:
                report["releaseContentContract"] = {
                    "ok": False,
                    "path": RELEASE_CONTENT_MANIFEST,
                    "error": str(exc),
                }
                failures.append(f"release content manifest is invalid: {exc}")
        else:
            report["releaseContentContract"] = {
                "ok": False,
                "path": RELEASE_CONTENT_MANIFEST,
                "error": "file is missing",
            }
            failures.append("release content manifest is missing")

        if release_contract is not None:
            runtime_assets, runtime_asset_failures = validate_runtime_assets(root, release_contract)
            report["allowedRuntimeAssets"] = runtime_assets
            failures.extend(runtime_asset_failures)
            model_files = find_bundled_model_files(root, release_contract)
            report["bundledModelFiles"] = model_files
            if model_files:
                failures.append("release package contains model weights")
        else:
            report["allowedRuntimeAssets"] = []
            report["bundledModelFiles"] = []

        ffmpeg_dir = root / "tools" / "ffmpeg"
        os.environ["PATH"] = str(ffmpeg_dir) + os.pathsep + os.environ.get("PATH", "")
        ffmpeg = subprocess.run(
            [str(ffmpeg_dir / "ffmpeg.exe"), "-version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ) if (ffmpeg_dir / "ffmpeg.exe").is_file() else None
        report["ffmpeg"] = {
            "ok": bool(ffmpeg and ffmpeg.returncode == 0),
            "versionLine": ffmpeg.stdout.splitlines()[0] if ffmpeg and ffmpeg.stdout else None,
        }
        if not report["ffmpeg"]["ok"]:
            failures.append("ffmpeg executable check failed")

        sys.path[:0] = [str(root / "backend"), str(root / "engine")]
        source_imports = import_status(("h3studio_backend", "h3_engine"))
        report["sourceImports"] = source_imports
        failures.extend(f"source import failed: {name}" for name, item in source_imports.items() if not item["ok"])

        if args.probe_backend and not failures:
            try:
                report["backendProbe"] = probe_backend(root, args.distribution)
            except BaseException as exc:
                report["backendProbe"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                failures.append("live backend health probe failed")

    report["warnings"] = warnings
    report["failures"] = failures
    report["ok"] = not failures
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
