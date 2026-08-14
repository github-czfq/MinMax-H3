from __future__ import annotations

import ast
import importlib
import importlib.metadata
import importlib.util
import json
import shutil
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .errors import RuntimeCompatibilityError, RuntimeUnavailableError
from .manifest import PINNED_WANGP_COMMIT
from .types import JsonModel


_IMPORT_LOCK = threading.RLock()
_MARKER_NAMES = (".h3-studio-wangp-commit", "WANGP_COMMIT")
_REQUIRED_FILES = (
    "VENDOR_MANIFEST.json",
    "LICENSE.wangp.txt",
    "models/minimax_h3/minimax_h3_main.py",
    "models/minimax_h3/pipeline.py",
    "models/minimax_h3/transformer.py",
    "models/minimax_h3/text_encoder.py",
    "models/minimax_h3/video_vae.py",
    "models/minimax_h3/audio_vae.py",
    "models/minimax_h3/components/video_autoencoder.py",
    "models/minimax_h3/components/audio_autoencoder.py",
    "models/ideogram4/qwen3_vl_transformers.py",
    "shared/attention.py",
    "shared/qtypes/int8_convrot.py",
    "shared/qtypes/nvfp4.py",
    "shared/utils/files_locator.py",
)
_ALLOWED_PYTHON_FILES = frozenset({
    "__init__.py",
    "models/__init__.py",
    "models/ideogram4/__init__.py",
    "models/ideogram4/qwen3_vl_configuration.py",
    "models/ideogram4/qwen3_vl_transformers.py",
    "models/minimax_h3/__init__.py",
    "models/minimax_h3/audio_vae.py",
    "models/minimax_h3/components/__init__.py",
    "models/minimax_h3/components/audio_autoencoder.py",
    "models/minimax_h3/components/packing.py",
    "models/minimax_h3/components/video_autoencoder.py",
    "models/minimax_h3/convrot_layout.py",
    "models/minimax_h3/interrupt.py",
    "models/minimax_h3/minimax_h3_main.py",
    "models/minimax_h3/pipeline.py",
    "models/minimax_h3/spectrum.py",
    "models/minimax_h3/text_encoder.py",
    "models/minimax_h3/transformer.py",
    "models/minimax_h3/video_vae.py",
    "shared/__init__.py",
    "shared/attention.py",
    "shared/qtypes/__init__.py",
    "shared/qtypes/int8_convrot.py",
    "shared/qtypes/nvfp4.py",
    "shared/sage2_core.py",
    "shared/utils/__init__.py",
    "shared/utils/files_locator.py",
    "shared/utils/frame_scheduler.py",
    "shared/utils/text_encoder_cache.py",
})
_REQUIRED_PACKAGES = (
    "torch",
    "torchaudio",
    "mmgp",
    "diffusers",
    "transformers",
    "accelerate",
    "safetensors",
    "numpy",
    "PIL",
    "soundfile",
    "tqdm",
    "optimum.quanto",
    "comfy_kitchen",
)
_REQUIRED_PACKAGE_VERSIONS = {
    "comfy_kitchen": ("comfy-kitchen", "0.2.28"),
}
_OPTIONAL_PACKAGES = ("triton", "sageattention")
_FORBIDDEN_ROOTS = frozenset({"wgp", "gradio", "comfy", "comfyui"})
_FORBIDDEN_MODULES = frozenset({"shared.api", "shared.api_cli", "shared.api_webui"})
_REQUIRED_LOCAL_PATCHES = frozenset({
    "h3-studio-ref3",
    "h3-studio-quant-handlers",
    "h3-studio-configurable-vae-tiling",
    "h3-studio-comfy-conditioning-parity",
    "h3-studio-lightweight-step-callback",
    "h3-studio-sm120-fp16-pv",
})


@dataclass(frozen=True)
class RuntimeDiagnostic(JsonModel):
    root: Path | None
    available: bool
    compatible: bool
    expected_commit: str
    detected_commit: str | None
    commit_source: str | None
    python_supported: bool = False
    api_symbols: tuple[str, ...] = ()
    missing_files: tuple[str, ...] = ()
    unexpected_files: tuple[str, ...] = ()
    forbidden_imports: tuple[str, ...] = ()
    forbidden_packages: tuple[str, ...] = ()
    missing_packages: tuple[str, ...] = ()
    local_patches: tuple[str, ...] = ()
    missing_local_patches: tuple[str, ...] = ()
    package_status: dict[str, bool] = field(default_factory=dict)
    package_versions: dict[str, str | None] = field(default_factory=dict)
    required_package_versions: dict[str, str] = field(default_factory=dict)
    incompatible_package_versions: dict[str, str | None] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


def bundled_runtime_root() -> Path:
    return Path(__file__).resolve().parent / "vendor_wangp_h3"


def _git_commit(root: Path) -> str | None:
    if not (root / ".git").exists() or shutil.which("git") is None:
        return None
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() or None


def detect_runtime_commit(root: Path, explicit: str | None = None) -> tuple[str | None, str | None]:
    if explicit:
        return explicit.strip(), "config"
    commit = _git_commit(root)
    if commit:
        return commit, "git"
    for name in _MARKER_NAMES:
        marker = root / name
        if marker.is_file():
            try:
                value = marker.read_text(encoding="utf-8").strip().splitlines()[0]
            except (OSError, IndexError):
                continue
            if value:
                return value, f"marker:{name}"
    manifest = root / "VENDOR_MANIFEST.json"
    if manifest.is_file():
        try:
            value = json.loads(manifest.read_text(encoding="utf-8")).get("commit")
        except (OSError, json.JSONDecodeError, AttributeError):
            value = None
        if value:
            return str(value), "manifest"
    return None, None


def _inspect_direct_symbols(root: Path) -> tuple[str, ...]:
    expected = {
        root / "models/minimax_h3/minimax_h3_main.py": {"model_factory", "probe_h3_checkpoint"},
        root / "models/minimax_h3/pipeline.py": {"MiniMaxH3Pipeline"},
    }
    found: set[str] = set()
    for path, names in expected.items():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError, UnicodeError):
            continue
        definitions = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        }
        found.update(names & definitions)
    order = ("model_factory", "probe_h3_checkpoint", "MiniMaxH3Pipeline")
    return tuple(name for name in order if name in found)


def _inspect_local_patches(root: Path) -> tuple[str, ...]:
    manifest_path = root / "VENDOR_MANIFEST.json"
    pipeline_path = root / "models/minimax_h3/pipeline.py"
    sage2_path = root / "shared/sage2_core.py"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        declared = {
            str(item.get("id"))
            for item in manifest.get("local_patches", ())
            if isinstance(item, dict) and item.get("id")
        }
        tree = ast.parse(pipeline_path.read_text(encoding="utf-8"), filename=str(pipeline_path))
        sage2_source = sage2_path.read_text(encoding="utf-8")
    except (OSError, SyntaxError, UnicodeError, json.JSONDecodeError, AttributeError):
        return ()

    def argument_names(function: ast.FunctionDef | ast.AsyncFunctionDef | None) -> set[str]:
        if function is None:
            return set()
        return {
            argument.arg
            for argument in (
                *function.args.posonlyargs,
                *function.args.args,
                *function.args.kwonlyargs,
            )
        }

    generate = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "generate"
        ),
        None,
    )
    arguments = argument_names(generate)
    valid: set[str] = set()
    if "h3-studio-ref3" in declared and {"video_guide3", "audio_guide3"} <= arguments:
        valid.add("h3-studio-ref3")
    quant_files = (
        root / "shared/qtypes/nvfp4.py",
        root / "shared/qtypes/int8_convrot.py",
    )
    if "h3-studio-quant-handlers" in declared and all(path.is_file() for path in quant_files):
        valid.add("h3-studio-quant-handlers")
    tiling = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "_configure_tiling"
        ),
        None,
    )
    tiling_arguments = argument_names(tiling)
    if "h3-studio-configurable-vae-tiling" in declared and "tile_size" in tiling_arguments:
        valid.add("h3-studio-configurable-vae-tiling")
    encode_video = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "_encode_video"
        ),
        None,
    )
    prepare_condition_rows = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "_prepare_condition_rows"
        ),
        None,
    )
    vae_encode_calls = {
        node.func.attr
        for node in ast.walk(encode_video)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Attribute)
        and isinstance(node.func.value.value, ast.Name)
        and node.func.value.value.id == "self"
        and node.func.value.attr == "vae"
    } if encode_video is not None else set()
    condition_row_noise = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "torch"
        and node.func.attr == "randn"
        and node.args
        and isinstance(node.args[0], ast.Attribute)
        and isinstance(node.args[0].value, ast.Name)
        and node.args[0].value.id == "rows"
        and node.args[0].attr == "shape"
        and any(
            keyword.arg == "generator"
            and isinstance(keyword.value, ast.Name)
            and keyword.value.id == "condition_generator"
            for keyword in node.keywords
        )
        for node in ast.walk(prepare_condition_rows)
    ) if prepare_condition_rows is not None else False
    private_condition_generator = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "manual_seed"
        and isinstance(node.func.value, ast.Call)
        and isinstance(node.func.value.func, ast.Attribute)
        and isinstance(node.func.value.func.value, ast.Name)
        and node.func.value.func.value.id == "torch"
        and node.func.value.func.attr == "Generator"
        for node in ast.walk(prepare_condition_rows)
    ) if prepare_condition_rows is not None else False
    generate_forwards_compat = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_prepare_condition_rows"
        and {keyword.arg for keyword in node.keywords} >= {"seed", "comfyui_compat"}
        for node in ast.walk(generate)
    ) if generate is not None else False
    comfy_conditioning_parity = (
        "comfyui_compat" in arguments
        and "comfyui_compat" in argument_names(encode_video)
        and "comfyui_compat" in argument_names(prepare_condition_rows)
        and "seed" in argument_names(prepare_condition_rows)
        and {"encode", "encode_condition"} <= vae_encode_calls
        and condition_row_noise
        and private_condition_generator
        and generate_forwards_compat
    )
    if "h3-studio-comfy-conditioning-parity" in declared and comfy_conditioning_parity:
        valid.add("h3-studio-comfy-conditioning-parity")
    lightweight_callback = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "callback"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value is None
        and any(keyword.arg == "latent_is_finite" for keyword in node.keywords)
        for node in ast.walk(generate)
    ) if generate is not None else False
    if "h3-studio-lightweight-step-callback" in declared and lightweight_callback:
        valid.add("h3-studio-lightweight-step-callback")
    sm120_versioned_pv = (
        "resolve_sage_sm120_pv_backend" in sage2_source
        and "sageattn_qk_int8_pv_fp16_cuda" in sage2_source
        and "sageattn_qk_int8_pv_fp8_cuda" in sage2_source
        and "qk_quant_gran=\"per_warp\"" in sage2_source
    )
    if "h3-studio-sm120-fp16-pv" in declared and sm120_versioned_pv:
        valid.add("h3-studio-sm120-fp16-pv")
    return tuple(sorted(valid))


def _module_is_forbidden(name: str) -> bool:
    normalized = name.casefold()
    root = normalized.split(".", 1)[0]
    return root in _FORBIDDEN_ROOTS or normalized in _FORBIDDEN_MODULES


def _literal_import_target(node: ast.Call) -> str | None:
    func = node.func
    is_import_call = isinstance(func, ast.Name) and func.id == "__import__"
    is_importlib_call = (
        isinstance(func, ast.Attribute)
        and func.attr == "import_module"
        and isinstance(func.value, ast.Name)
        and func.value.id == "importlib"
    )
    if not (is_import_call or is_importlib_call) or not node.args:
        return None
    first = node.args[0]
    return first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else None


def audit_forbidden_imports(root: Path) -> tuple[str, ...]:
    findings: set[str] = set()
    for path in root.rglob("*.py"):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError, UnicodeError) as error:
            findings.add(f"{path.relative_to(root).as_posix()}: invalid Python source ({error})")
            continue
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Call):
                target = _literal_import_target(node)
                names = [target] if target else []
            for name in names:
                if _module_is_forbidden(name):
                    findings.add(f"{path.relative_to(root).as_posix()}:{node.lineno}: {name}")
    return tuple(sorted(findings))


def _find_package(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _python_supported() -> bool:
    return sys.version_info[:2] == (3, 11)


def probe_runtime(
    root: Path | None,
    *,
    expected_commit: str = PINNED_WANGP_COMMIT,
    commit_override: str | None = None,
) -> RuntimeDiagnostic:
    if root is None:
        return RuntimeDiagnostic(
            root=None,
            available=False,
            compatible=False,
            expected_commit=expected_commit,
            detected_commit=None,
            commit_source=None,
            warnings=("Direct H3 runtime_root is not configured",),
        )
    root = root.expanduser().resolve()
    if not root.is_dir():
        return RuntimeDiagnostic(
            root=root,
            available=False,
            compatible=False,
            expected_commit=expected_commit,
            detected_commit=None,
            commit_source=None,
            warnings=("Direct H3 runtime directory does not exist",),
        )

    missing_files = tuple(item for item in _REQUIRED_FILES if not root.joinpath(*item.split("/")).is_file())
    present_python = {path.relative_to(root).as_posix() for path in root.rglob("*.py")}
    unexpected_files = tuple(sorted(present_python - _ALLOWED_PYTHON_FILES))
    detected, source = detect_runtime_commit(root, commit_override)
    symbols = _inspect_direct_symbols(root)
    local_patches = _inspect_local_patches(root)
    missing_local_patches = tuple(sorted(_REQUIRED_LOCAL_PATCHES - set(local_patches)))
    expected_symbols = {"model_factory", "probe_h3_checkpoint", "MiniMaxH3Pipeline"}
    forbidden_imports = audit_forbidden_imports(root)
    packages = {name: _find_package(name) for name in (*_REQUIRED_PACKAGES, *_OPTIONAL_PACKAGES)}
    forbidden_packages = tuple(sorted(name for name in ("gradio", "comfy", "comfyui") if _find_package(name)))
    missing_packages = tuple(name for name in _REQUIRED_PACKAGES if not packages[name])
    required_package_versions = {
        name: expected
        for name, (_, expected) in _REQUIRED_PACKAGE_VERSIONS.items()
    }
    package_versions = {
        name: _package_version(distribution)
        for name, (distribution, _) in _REQUIRED_PACKAGE_VERSIONS.items()
        if packages.get(name, False)
    }
    incompatible_package_versions = {
        name: package_versions.get(name)
        for name, expected in required_package_versions.items()
        if packages.get(name, False) and package_versions.get(name) != expected
    }
    warnings: list[str] = []
    if detected is None:
        warnings.append("runtime commit cannot be verified; preserve the bundled commit marker")
    python_supported = _python_supported()
    if not python_supported:
        warnings.append(f"runtime is pinned for CPython 3.11; current interpreter is {sys.version_info.major}.{sys.version_info.minor}")
    if not packages.get("sageattention", False):
        warnings.append("SageAttention 2 is not importable; balanced mode will use SDPA")
    if forbidden_packages:
        warnings.append("the dedicated H3 sidecar contains forbidden UI/runtime packages")
    if missing_local_patches:
        warnings.append("the direct runtime is missing required audited H3 Studio patches")
    if incompatible_package_versions:
        warnings.append("the direct runtime contains incompatible pinned package versions")
    compatible = (
        not missing_files
        and not unexpected_files
        and expected_symbols.issubset(symbols)
        and not forbidden_imports
        and not forbidden_packages
        and not missing_packages
        and not incompatible_package_versions
        and not missing_local_patches
        and python_supported
        and detected == expected_commit
    )
    return RuntimeDiagnostic(
        root=root,
        available=True,
        compatible=compatible,
        expected_commit=expected_commit,
        detected_commit=detected,
        commit_source=source,
        python_supported=python_supported,
        api_symbols=symbols,
        missing_files=missing_files,
        unexpected_files=unexpected_files,
        forbidden_imports=forbidden_imports,
        forbidden_packages=forbidden_packages,
        missing_packages=missing_packages,
        local_patches=local_patches,
        missing_local_patches=missing_local_patches,
        package_status=packages,
        package_versions=package_versions,
        required_package_versions=required_package_versions,
        incompatible_package_versions=incompatible_package_versions,
        warnings=tuple(warnings),
    )


class _ForbiddenImportFinder:
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
        if _module_is_forbidden(fullname):
            raise RuntimeCompatibilityError(f"direct H3 runtime attempted forbidden import: {fullname}")
        return None


@contextmanager
def _guarded_vendor_import(root: Path) -> Iterator[None]:
    preloaded = sorted(name for name in sys.modules if _module_is_forbidden(name))
    if preloaded:
        raise RuntimeCompatibilityError(
            "forbidden UI or application modules are already loaded in the H3 sidecar",
            details={"modules": preloaded},
        )
    for package in ("models", "shared"):
        module = sys.modules.get(package)
        module_file = getattr(module, "__file__", None) if module is not None else None
        if module_file and root not in Path(module_file).resolve().parents:
            raise RuntimeCompatibilityError(
                f"another top-level '{package}' package is already imported; use the dedicated H3 Python sidecar",
                details={"loaded_module": str(module_file), "runtime_root": str(root)},
            )
    finder = _ForbiddenImportFinder()
    sys.meta_path.insert(0, finder)
    sys.path.insert(0, str(root))
    try:
        importlib.invalidate_caches()
        yield
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
        try:
            sys.path.remove(str(root))
        except ValueError:
            pass


class DirectH3RuntimeLoader:
    def __init__(
        self,
        root: Path,
        *,
        expected_commit: str = PINNED_WANGP_COMMIT,
        commit_override: str | None = None,
        strict_commit: bool = True,
        cuda_device: str = "cuda:0",
    ) -> None:
        self.root = root.expanduser().resolve()
        self.expected_commit = expected_commit
        self.commit_override = commit_override
        self.strict_commit = strict_commit
        self.cuda_device = str(cuda_device or "cuda:0")
        self._runtime: Any = None

    def diagnostic(self) -> RuntimeDiagnostic:
        return probe_runtime(self.root, expected_commit=self.expected_commit, commit_override=self.commit_override)

    def load(self) -> Any:
        with _IMPORT_LOCK:
            if self._runtime is not None:
                return self._runtime
            diagnostic = self.diagnostic()
            if not diagnostic.available:
                raise RuntimeUnavailableError("Direct H3 runtime is unavailable", details=diagnostic.model_dump())
            if (
                diagnostic.missing_files
                or diagnostic.unexpected_files
                or diagnostic.forbidden_imports
                or diagnostic.forbidden_packages
                or diagnostic.missing_local_patches
            ):
                raise RuntimeCompatibilityError("Direct H3 runtime failed its isolation probe", details=diagnostic.model_dump())
            if diagnostic.missing_packages:
                raise RuntimeUnavailableError("Direct H3 runtime dependencies are incomplete", details=diagnostic.model_dump())
            if diagnostic.incompatible_package_versions:
                raise RuntimeUnavailableError("Direct H3 runtime dependency versions are incompatible", details=diagnostic.model_dump())
            if not diagnostic.python_supported:
                raise RuntimeUnavailableError("Direct H3 runtime requires CPython 3.11", details=diagnostic.model_dump())
            if self.strict_commit and diagnostic.detected_commit != self.expected_commit:
                raise RuntimeCompatibilityError(
                    "Direct H3 runtime is not the pinned WanGP source snapshot",
                    details=diagnostic.model_dump(),
                )
            try:
                with _guarded_vendor_import(self.root):
                    # WanGP imports MMGP before model code so its safetensors and
                    # device hooks are active while quantized weights are loaded.
                    importlib.import_module("mmgp.offload")
                    importlib.import_module("mmgp.safetensors2")
                    quant_router = importlib.import_module("mmgp.quant_router")
                    for handler in ("shared.qtypes.int8_convrot", "shared.qtypes.nvfp4"):
                        quant_router.register_handler(handler)
                    main_module = importlib.import_module("models.minimax_h3.minimax_h3_main")
                    attention_module = importlib.import_module("shared.attention")
                    files_locator = importlib.import_module("shared.utils.files_locator")
            except (RuntimeCompatibilityError, RuntimeUnavailableError):
                raise
            except BaseException as error:
                raise RuntimeUnavailableError(
                    f"unable to import the direct H3 pipeline: {type(error).__name__}: {error}",
                    details={
                        "runtime_root": str(self.root),
                        "hint": "Use the bundled CPython 3.11 runtime and install requirements-runtime.txt.",
                    },
                ) from error
            if not callable(getattr(main_module, "model_factory", None)):
                raise RuntimeCompatibilityError("Vendored H3 runtime does not expose model_factory()")
            from .direct_runtime import DirectH3Runtime

            self._runtime = DirectH3Runtime(
                root=self.root,
                model_module=main_module,
                attention_module=attention_module,
                files_locator=files_locator,
                import_guard=lambda: _guarded_vendor_import(self.root),
                cuda_device=self.cuda_device,
            )
            return self._runtime


__all__ = [
    "DirectH3RuntimeLoader",
    "RuntimeDiagnostic",
    "audit_forbidden_imports",
    "bundled_runtime_root",
    "detect_runtime_commit",
    "probe_runtime",
]
