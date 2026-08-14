from __future__ import annotations

import ast
import importlib
import sys
import types
from pathlib import Path

import pytest

from h3_engine.errors import RuntimeCompatibilityError
from h3_engine.manifest import PINNED_WANGP_COMMIT
from h3_engine.runtime import (
    DirectH3RuntimeLoader,
    _guarded_vendor_import,
    _module_is_forbidden,
    audit_forbidden_imports,
    bundled_runtime_root,
    probe_runtime,
)
from h3_engine.direct_runtime import DirectH3Runtime, DirectModelFiles


def make_runtime(root: Path, *, forbidden: bool = False) -> None:
    files = {
        "VENDOR_MANIFEST.json": (
            f'{{"commit":"{PINNED_WANGP_COMMIT}",'
            '"local_patches":[{"id":"h3-studio-ref3"},{"id":"h3-studio-quant-handlers"},'
            '{"id":"h3-studio-configurable-vae-tiling"},'
            '{"id":"h3-studio-comfy-conditioning-parity"},'
            '{"id":"h3-studio-lightweight-step-callback"},'
            '{"id":"h3-studio-sm120-fp16-pv"}]}'
        ),
        "LICENSE.wangp.txt": "test license",
        "models/minimax_h3/minimax_h3_main.py": "def model_factory(): pass\ndef probe_h3_checkpoint(): pass\n",
        "models/minimax_h3/pipeline.py": (
            ("import gradio\n" if forbidden else "")
            + "class MiniMaxH3Pipeline:\n"
            + "    def generate(self, video_guide3=None, audio_guide3=None, comfyui_compat=False):\n"
            + "        self._prepare_condition_rows([], [], generator, seed=0, comfyui_compat=comfyui_compat)\n"
            + "        callback(step, None, False, latent_is_finite=True)\n"
            + "    def _configure_tiling(self, tile_size): pass\n"
            + "    def _encode_video(self, video, *, comfyui_compat=False):\n"
            + "        if comfyui_compat:\n"
            + "            return self.vae.encode(video)\n"
            + "        return self.vae.encode_condition(video)\n"
            + "    def _prepare_condition_rows(self, visual_latents, audio_latents, generator, *, seed=0, comfyui_compat=False):\n"
            + "        rows = patchify_video(visual_latents, patch_size)\n"
            + "        if comfyui_compat:\n"
            + "            condition_generator = torch.Generator(device='cpu').manual_seed(int(seed))\n"
            + "            return torch.randn(rows.shape, generator=condition_generator)\n"
        ),
        "models/minimax_h3/transformer.py": "value = 1\n",
        "shared/sage2_core.py": (
            'from h3_engine.attention_policy import resolve_sage_sm120_pv_backend\n'
            'def _sm120_pv_backend():\n'
            '    return resolve_sage_sm120_pv_backend().backend\n'
            'def sageattn():\n'
            '    if _sm120_pv_backend() == "fp8":\n'
            '        return sageattn_qk_int8_pv_fp8_cuda(qkv, qk_quant_gran="per_warp")\n'
            '    return sageattn_qk_int8_pv_fp16_cuda(qkv, qk_quant_gran="per_warp")\n'
        ),
        "models/minimax_h3/text_encoder.py": "value = 1\n",
        "models/minimax_h3/video_vae.py": "value = 1\n",
        "models/minimax_h3/audio_vae.py": "value = 1\n",
        "models/minimax_h3/components/video_autoencoder.py": "value = 1\n",
        "models/minimax_h3/components/audio_autoencoder.py": "value = 1\n",
        "models/ideogram4/qwen3_vl_transformers.py": "value = 1\n",
        "shared/attention.py": "value = 1\n",
        "shared/qtypes/int8_convrot.py": "HANDLER_NAME = 'int8_convrot'\n",
        "shared/qtypes/nvfp4.py": "HANDLER_NAME = 'nvfp4'\n",
        "shared/utils/files_locator.py": "value = 1\n",
    }
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    (root / ".h3-studio-wangp-commit").write_text(PINNED_WANGP_COMMIT, encoding="utf-8")


def test_runtime_snapshot_marker_and_direct_symbol_probe(tmp_path, monkeypatch):
    make_runtime(tmp_path)
    monkeypatch.setattr("h3_engine.runtime._find_package", lambda name: name not in {"gradio", "comfy", "comfyui"})
    monkeypatch.setattr("h3_engine.runtime._package_version", lambda name: "0.2.28" if name == "comfy-kitchen" else None)
    monkeypatch.setattr("h3_engine.runtime._python_supported", lambda: True)
    result = probe_runtime(tmp_path)
    assert result.available
    assert result.compatible
    assert result.detected_commit == PINNED_WANGP_COMMIT
    assert set(result.api_symbols) == {"model_factory", "probe_h3_checkpoint", "MiniMaxH3Pipeline"}
    assert result.local_patches == (
        "h3-studio-comfy-conditioning-parity",
        "h3-studio-configurable-vae-tiling",
        "h3-studio-lightweight-step-callback",
        "h3-studio-quant-handlers",
        "h3-studio-ref3",
        "h3-studio-sm120-fp16-pv",
    )
    assert result.package_versions["comfy_kitchen"] == "0.2.28"
    assert result.incompatible_package_versions == {}


def test_runtime_reports_missing_standalone_comfy_kitchen(tmp_path, monkeypatch):
    make_runtime(tmp_path)
    monkeypatch.setattr(
        "h3_engine.runtime._find_package",
        lambda name: name not in {"gradio", "comfy", "comfyui", "comfy_kitchen"},
    )
    monkeypatch.setattr("h3_engine.runtime._python_supported", lambda: True)
    result = probe_runtime(tmp_path)
    assert not result.compatible
    assert "comfy_kitchen" in result.missing_packages
    assert result.incompatible_package_versions == {}


def test_runtime_reports_wrong_comfy_kitchen_version(tmp_path, monkeypatch):
    make_runtime(tmp_path)
    monkeypatch.setattr("h3_engine.runtime._find_package", lambda name: name not in {"gradio", "comfy", "comfyui"})
    monkeypatch.setattr("h3_engine.runtime._package_version", lambda name: "0.2.27" if name == "comfy-kitchen" else None)
    monkeypatch.setattr("h3_engine.runtime._python_supported", lambda: True)
    result = probe_runtime(tmp_path)
    assert not result.compatible
    assert result.required_package_versions == {"comfy_kitchen": "0.2.28"}
    assert result.incompatible_package_versions == {"comfy_kitchen": "0.2.27"}


def test_runtime_rejects_manifest_without_real_ref3_signature(tmp_path, monkeypatch):
    make_runtime(tmp_path)
    pipeline = tmp_path / "models/minimax_h3/pipeline.py"
    pipeline.write_text(
        "class MiniMaxH3Pipeline:\n"
        "    def generate(self, comfyui_compat=False):\n"
        "        self._prepare_condition_rows([], [], generator, seed=0, comfyui_compat=comfyui_compat)\n"
        "        callback(step, None, False, latent_is_finite=True)\n"
        "    def _configure_tiling(self, tile_size): pass\n"
        "    def _encode_video(self, video, *, comfyui_compat=False):\n"
        "        if comfyui_compat:\n"
        "            return self.vae.encode(video)\n"
        "        return self.vae.encode_condition(video)\n"
        "    def _prepare_condition_rows(self, visual_latents, audio_latents, generator, *, seed=0, comfyui_compat=False):\n"
        "        rows = patchify_video(visual_latents, patch_size)\n"
        "        if comfyui_compat:\n"
        "            condition_generator = torch.Generator(device='cpu').manual_seed(int(seed))\n"
        "            return torch.randn(rows.shape, generator=condition_generator)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("h3_engine.runtime._find_package", lambda name: name not in {"gradio", "comfy", "comfyui"})
    monkeypatch.setattr("h3_engine.runtime._package_version", lambda name: "0.2.28" if name == "comfy-kitchen" else None)
    monkeypatch.setattr("h3_engine.runtime._python_supported", lambda: True)
    result = probe_runtime(tmp_path)
    assert not result.compatible
    assert result.missing_local_patches == ("h3-studio-ref3",)


def test_forbidden_ui_import_is_rejected(tmp_path, monkeypatch):
    make_runtime(tmp_path, forbidden=True)
    monkeypatch.setattr("h3_engine.runtime._find_package", lambda name: name not in {"gradio", "comfy", "comfyui"})
    monkeypatch.setattr("h3_engine.runtime._package_version", lambda name: "0.2.28" if name == "comfy-kitchen" else None)
    monkeypatch.setattr("h3_engine.runtime._python_supported", lambda: True)
    result = probe_runtime(tmp_path)
    assert not result.compatible
    assert any("gradio" in item for item in result.forbidden_imports)


def test_dynamic_import_guard_rejects_forbidden_modules(tmp_path):
    with _guarded_vendor_import(tmp_path):
        with pytest.raises(RuntimeCompatibilityError, match="forbidden import"):
            importlib.import_module("gradio")


def test_direct_loader_imports_only_the_minimal_runtime(tmp_path, monkeypatch):
    make_runtime(tmp_path)
    monkeypatch.setattr("h3_engine.runtime._find_package", lambda name: name not in {"gradio", "comfy", "comfyui"})
    monkeypatch.setattr("h3_engine.runtime._package_version", lambda name: "0.2.28" if name == "comfy-kitchen" else None)
    monkeypatch.setattr("h3_engine.runtime._python_supported", lambda: True)
    real_import = importlib.import_module
    monkeypatch.setattr(
        "h3_engine.runtime.importlib.import_module",
        lambda name: (
            types.SimpleNamespace(register_handler=lambda handler: None)
            if name == "mmgp.quant_router"
            else object()
            if name.startswith("mmgp.")
            else real_import(name)
        ),
    )
    loader = DirectH3RuntimeLoader(tmp_path)
    try:
        runtime = loader.load()
        assert runtime.root == tmp_path.resolve()
        assert not any(_module_is_forbidden(name) for name in sys.modules)
    finally:
        for name in tuple(sys.modules):
            if name == "models" or name.startswith("models.") or name == "shared" or name.startswith("shared."):
                sys.modules.pop(name, None)


def test_bundled_runtime_contains_no_app_or_ui_import_path():
    root = bundled_runtime_root()
    assert audit_forbidden_imports(root) == ()
    assert not (root / "wgp.py").exists()
    assert not (root / "shared/api.py").exists()
    assert not (root / "shared/api_cli.py").exists()
    assert not (root / "shared/api_webui.py").exists()

    forbidden = {"wgp", "gradio", "comfy", "comfyui", "shared.api", "shared.api_cli", "shared.api_webui"}
    for path in (root.parent.parent).rglob("*.py"):
        if (
            "tests" in path.parts
            or "__pycache__" in path.parts
            or any(part.startswith(".pytest") for part in path.parts)
        ):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            assert not any(name.casefold().split(".", 1)[0] in forbidden or name.casefold() in forbidden for name in names), (path, names)


def test_direct_pipeline_load_restores_default_device_after_mmgp_side_effect(tmp_path, monkeypatch):
    files = []
    for name in ("transformer.safetensors", "text_encoder.safetensors", "video_vae.safetensors", "audio_vae.safetensors"):
        path = tmp_path / name
        path.write_bytes(b"model")
        files.append(path)

    class FakeTorch(types.ModuleType):
        bfloat16 = object()
        float16 = object()

        def __init__(self):
            super().__init__("torch")
            self.current_device = "cuda:0"
            self.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)

        def get_default_device(self):
            return self.current_device

        def set_default_device(self, device):
            self.current_device = str(device)

        def device(self, value):
            return value

    fake_torch = FakeTorch()
    offload = types.SimpleNamespace(
        shared_state={"_cache": object()},
        flush_torch_caches=lambda: None,
        profile=lambda *args, **kwargs: (
            setattr(fake_torch, "current_device", "meta") or types.SimpleNamespace()
        ),
    )
    fake_mmgp = types.ModuleType("mmgp")
    fake_mmgp.offload = offload

    class FakeModule:
        pass

    model_module = types.SimpleNamespace(
        model_factory=lambda *args, **kwargs: types.SimpleNamespace(
            transformer=FakeModule(),
            text_encoder=types.SimpleNamespace(language_model=FakeModule(), visual=FakeModule()),
            video_decoder=FakeModule(),
            video_encoder=FakeModule(),
            audio_vae=FakeModule(),
        )
    )
    locator = types.SimpleNamespace(set_checkpoints_paths=lambda paths: None)
    runtime = DirectH3Runtime(
        root=tmp_path,
        model_module=model_module,
        attention_module=types.SimpleNamespace(),
        files_locator=locator,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "mmgp", fake_mmgp)

    runtime._load_pipeline(DirectModelFiles(*files), profile_no=4)
    assert fake_torch.current_device == "cuda:0"


def test_checkpoint_search_roots_support_comfyui_text_encoder_layout(tmp_path):
    model_root = tmp_path / "models"
    transformer = model_root / "diffusion_models" / "transformer.safetensors"
    text_encoder = model_root / "text_encoders" / "qwen.safetensors"
    video_vae = model_root / "vae" / "video.safetensors"
    audio_vae = model_root / "vae" / "audio.safetensors"
    for path in (transformer, text_encoder, video_vae, audio_vae):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"model")

    roots = DirectModelFiles(
        transformer,
        text_encoder,
        video_vae,
        audio_vae,
        checkpoint_roots=(model_root, model_root),
    ).checkpoint_search_roots()

    assert roots == (
        model_root.resolve(),
        transformer.parent.resolve(),
        video_vae.parent.resolve(),
        text_encoder.parent.resolve(),
    )
    assert (text_encoder.parent / "Qwen3-VL-32B-Instruct" / "config.json").parent.parent == text_encoder.parent


def test_direct_preprocessing_exposes_three_video_and_audio_slots(tmp_path, monkeypatch):
    video_paths = []
    for index in range(1, 4):
        path = tmp_path / f"video-{index}.mp4"
        path.write_bytes(b"video")
        video_paths.append(path)
    audio_paths = []
    for index in range(1, 4):
        path = tmp_path / f"audio-{index}.wav"
        path.write_bytes(b"audio")
        audio_paths.append(path)

    runtime = DirectH3Runtime(
        root=tmp_path,
        model_module=types.SimpleNamespace(),
        attention_module=types.SimpleNamespace(),
        files_locator=types.SimpleNamespace(),
    )
    decode_policy: list[tuple[bool, int]] = []

    def decode_reference_video(path, cancel, *, comfyui_compat=False, max_frames=15 * 24):
        decode_policy.append((comfyui_compat, max_frames))
        return f"decoded:{path.name}", 4.0

    monkeypatch.setattr(runtime, "_decode_reference_video", decode_reference_video)
    def normalize_audio(source, target, cancel):
        target.write_text(source.name)
        return 4.0

    monkeypatch.setattr(runtime, "_normalize_audio", normalize_audio)
    settings = {
        "resolution": "864x480",
        "video_guide": str(video_paths[0]),
        "video_guide2": str(video_paths[1]),
        "video_guide3": str(video_paths[2]),
        "audio_guide": str(audio_paths[0]),
        "audio_guide2": str(audio_paths[1]),
        "audio_guide3": str(audio_paths[2]),
        "audio_prompt_type": "ABC",
        "comfyui_compat": True,
        "video_length": 124,
    }
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    prepared = runtime._prepare_inputs(settings, work_dir, None, None, "req")
    assert prepared["video_guide3"] == "decoded:video-3.mp4"
    assert Path(prepared["audio_guide3"]).read_text() == "audio-3.wav"
    assert decode_policy == [(True, 124), (True, 124), (True, 124)]


def test_comfyui_reference_canvas_is_down_only_with_two_megapixel_cap():
    assert DirectH3Runtime._reference_canvas(640, 360, comfyui_compat=True) == (352, 640)
    assert DirectH3Runtime._reference_canvas(720, 1280, comfyui_compat=True) == (1280, 704)
    assert DirectH3Runtime._reference_canvas(3840, 2160, comfyui_compat=True) == (1088, 1920)
    assert DirectH3Runtime._reference_canvas(640, 360, comfyui_compat=False) == (768, 1344)


def test_direct_preprocessing_preserves_sparse_soundtrack_ordinals(tmp_path, monkeypatch):
    video_paths = []
    for index in range(1, 4):
        path = tmp_path / f"video-{index}.mp4"
        path.write_bytes(b"video")
        video_paths.append(path)

    runtime = DirectH3Runtime(
        root=tmp_path,
        model_module=types.SimpleNamespace(),
        attention_module=types.SimpleNamespace(),
        files_locator=types.SimpleNamespace(),
    )
    monkeypatch.setattr(
        runtime,
        "_decode_reference_video",
        lambda path, cancel, *, comfyui_compat=False, max_frames=15 * 24: (f"decoded:{path.name}", 4.0),
    )

    def normalize_audio(source, target, cancel):
        target.write_text(source.name)
        return 4.0

    monkeypatch.setattr(runtime, "_normalize_audio", normalize_audio)
    work_dir = tmp_path / "sparse-work"
    work_dir.mkdir()
    prepared = runtime._prepare_inputs(
        {
            "resolution": "864x480",
            "video_guide": str(video_paths[0]),
            "video_guide2": str(video_paths[1]),
            "video_guide3": str(video_paths[2]),
            "audio_guide2": str(video_paths[1]),
            "audio_prompt_type": "K",
        },
        work_dir,
        None,
        None,
        "req",
    )

    assert prepared["audio_guide"] is None
    assert Path(prepared["audio_guide2"]).read_text() == "video-2.mp4"
    assert prepared["audio_guide3"] is None


def test_comfyui_compat_runtime_policy_increases_residency_without_enabling_lossy_features(tmp_path):
    runtime = DirectH3Runtime(
        root=tmp_path,
        model_module=types.SimpleNamespace(),
        attention_module=types.SimpleNamespace(),
        files_locator=types.SimpleNamespace(),
    )
    _, policy = runtime._runtime_policy({
        "acceleration_mode": "comfyui_compat",
        "comfyui_compat": True,
        "override_profile": 4,
    })
    assert policy["profile_no"] == 4
    assert policy["transformer_budget"] == 2048
    assert policy["text_encoder_budget"] == 1536
    assert policy["compile"] is False
    assert policy["quantize_transformer"] is False
    assert policy["qkv_splitting"] is False
    assert runtime._runtime_budgets(policy) == {
        "transformer": 2048,
        "text_encoder": 1536,
        "*": 3000,
    }
    assert runtime._validated_vae_tile_size(384) == 384


def test_generation_metrics_report_resolved_runtime_policy_and_mmgp_budgets(tmp_path):
    runtime = DirectH3Runtime(
        root=tmp_path,
        model_module=types.SimpleNamespace(),
        attention_module=types.SimpleNamespace(),
        files_locator=types.SimpleNamespace(),
    )
    missing = tmp_path / "missing.safetensors"
    outcome = runtime.generate(
        settings={
            "acceleration_mode": "comfyui_compat",
            "comfyui_compat": True,
            "mmgp_profile": 3,
            "mmgp_transformer_budget": 1400,
            "mmgp_text_encoder_budget": 192,
            "mmgp_other_budget": 2800,
            "qkv_splitting": False,
        },
        model_files=DirectModelFiles(missing, missing, missing, missing),
        output_dir=tmp_path / "output",
        request_id="runtime-policy-metrics",
    )

    assert outcome.success is False
    runtime_policy = outcome.metrics["runtime_policy"]
    assert {key: runtime_policy[key] for key in (
        "acceleration_mode",
        "profile_no",
        "transformer_budget",
        "text_encoder_budget",
        "other_budget",
        "perc_reserved_mem_max",
        "vram_safety_coefficient",
        "compile",
        "quantize_transformer",
        "qkv_splitting",
    )} == {
        "acceleration_mode": "comfyui_compat",
        "profile_no": 3,
        "transformer_budget": 1400,
        "text_encoder_budget": 192,
        "other_budget": 2800,
        "perc_reserved_mem_max": 0.0,
        "vram_safety_coefficient": 0.85,
        "compile": False,
        "quantize_transformer": False,
        "qkv_splitting": False,
    }
    assert runtime_policy["transformer_budget_source"] == "explicit_setting"
    assert runtime_policy["transformer_budget_reason"] == "mmgp_transformer_budget_override"
    assert runtime_policy["vram_headroom_mb"] == 2560
    assert outcome.metrics["mmgp_budgets"] == {
        "transformer": 1400,
        "text_encoder": 192,
        "*": 2800,
    }
    assert outcome.metrics["qkv_splitting"] is False


def test_vae_tile_size_validation_rejects_unsafe_values(tmp_path):
    runtime = DirectH3Runtime(
        root=tmp_path,
        model_module=types.SimpleNamespace(),
        attention_module=types.SimpleNamespace(),
        files_locator=types.SimpleNamespace(),
    )
    with pytest.raises(ValueError, match="multiple of 32"):
        runtime._validated_vae_tile_size(333)


def test_direct_preprocessing_rejects_reference_video_total_over_fifteen_seconds(tmp_path, monkeypatch):
    video_paths = []
    for index in range(1, 4):
        path = tmp_path / f"video-{index}.mp4"
        path.write_bytes(b"video")
        video_paths.append(path)
    runtime = DirectH3Runtime(
        root=tmp_path,
        model_module=types.SimpleNamespace(),
        attention_module=types.SimpleNamespace(),
        files_locator=types.SimpleNamespace(),
    )
    monkeypatch.setattr(
        runtime,
        "_decode_reference_video",
        lambda path, cancel, *, comfyui_compat=False, max_frames=15 * 24: (path.name, 5.1),
    )
    with pytest.raises(ValueError, match="total at most 15 seconds"):
        runtime._prepare_inputs(
            {
                "resolution": "864x480",
                "video_guide": str(video_paths[0]),
                "video_guide2": str(video_paths[1]),
                "video_guide3": str(video_paths[2]),
            },
            tmp_path,
            None,
            None,
            "req",
        )


def test_direct_runtime_rejects_non_finite_latent_and_decoded_media(tmp_path):
    import numpy as np
    import torch

    runtime = DirectH3Runtime(
        root=tmp_path,
        model_module=types.SimpleNamespace(),
        attention_module=types.SimpleNamespace(),
        files_locator=types.SimpleNamespace(),
    )
    with pytest.raises(FloatingPointError, match="latent.*non-finite"):
        runtime._require_finite(torch.tensor([0.0, float("nan")]), "H3 latent")
    runtime._require_step_finite(None, "H3 latent", finite=True)
    with pytest.raises(FloatingPointError, match="latent.*non-finite"):
        runtime._require_step_finite(None, "H3 latent", finite=False)
    with pytest.raises(FloatingPointError, match="latent.*non-finite"):
        runtime._require_step_finite(torch.tensor([float("inf")]), "H3 latent")
    with pytest.raises(FloatingPointError, match="decoded audio.*non-finite"):
        runtime._require_finite_samples({"x": torch.zeros(1), "audio": np.array([[0.0, float("inf")]])})


@pytest.mark.parametrize(
    ("sage_version", "environment", "expected"),
    [
        ("2.2.0+cu130torch2.10.0andhigher.post6", None, "fp8"),
        ("2.2.0+cu130torch2.10.0andhigher.post5", None, "fp16"),
        ("2.2.0+cu130torch2.10.0andhigher.post6", "fp16", "fp16"),
        ("2.2.0+cu130torch2.10.0andhigher.post5", "fp8", "fp8"),
    ],
)
def test_sm120_sage_backend_uses_version_aware_default_and_explicit_override(
    tmp_path,
    monkeypatch,
    sage_version,
    environment,
    expected,
):
    import torch

    runtime = DirectH3Runtime(
        root=tmp_path,
        model_module=types.SimpleNamespace(),
        attention_module=types.SimpleNamespace(),
        files_locator=types.SimpleNamespace(),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
    monkeypatch.setattr(
        "h3_engine.attention_policy.installed_sageattention_version",
        lambda: sage_version,
    )
    if environment is None:
        monkeypatch.delenv("H3_STUDIO_SAGE_SM120_PV", raising=False)
    else:
        monkeypatch.setenv("H3_STUDIO_SAGE_SM120_PV", environment)
    assert runtime._sage_sm120_pv_backend("sage2") == expected
    assert runtime._sage_sm120_pv_backend("sdpa") is None


def test_bundled_pipeline_declares_third_reference_slots_and_patch_manifest(monkeypatch):
    root = bundled_runtime_root()
    pipeline_source = (root / "models/minimax_h3/pipeline.py").read_text(encoding="utf-8")
    pipeline_tree = ast.parse(pipeline_source)
    generate = next(
        node
        for node in ast.walk(pipeline_tree)
        if isinstance(node, ast.FunctionDef) and node.name == "generate"
    )
    arguments = {argument.arg for argument in generate.args.args}
    assert {"video_guide3", "audio_guide3"} <= arguments
    step_callback = next(
        node
        for node in ast.walk(generate)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "callback"
        and node.args
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "step"
    )
    assert isinstance(step_callback.args[1], ast.Constant) and step_callback.args[1].value is None
    assert any(keyword.arg == "latent_is_finite" for keyword in step_callback.keywords)

    finite_helper = next(
        node
        for node in pipeline_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_tensor_is_finite"
    )
    helper_calls = {
        node.func.attr
        for node in ast.walk(finite_helper)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "cpu" not in helper_calls
    namespace = {"torch": __import__("torch")}
    helper_module = ast.fix_missing_locations(ast.Module(body=[finite_helper], type_ignores=[]))
    exec(compile(helper_module, "<finite-helper>", "exec"), namespace)
    assert namespace["_tensor_is_finite"](namespace["torch"].tensor([0.0, 1.0]))
    assert not namespace["_tensor_is_finite"](namespace["torch"].tensor([0.0, float("nan")]))
    assert not namespace["_tensor_is_finite"](namespace["torch"].tensor([0.0, float("inf")]))

    manifest = __import__("json").loads((root / "VENDOR_MANIFEST.json").read_text(encoding="utf-8"))
    assert any(patch["id"] == "h3-studio-ref3" for patch in manifest["local_patches"])
    assert any(patch["id"] == "h3-studio-configurable-vae-tiling" for patch in manifest["local_patches"])
    assert any(patch["id"] == "h3-studio-comfy-conditioning-parity" for patch in manifest["local_patches"])
    assert any(patch["id"] == "h3-studio-lightweight-step-callback" for patch in manifest["local_patches"])
    assert any(patch["id"] == "h3-studio-sm120-fp16-pv" for patch in manifest["local_patches"])

    sage_source = (root / "shared/sage2_core.py").read_text(encoding="utf-8")
    sage_tree = ast.parse(sage_source)
    backend_helper = next(
        node for node in sage_tree.body if isinstance(node, ast.FunctionDef) and node.name == "_sm120_pv_backend"
    )
    namespace = {
        "resolve_sage_sm120_pv_backend": lambda: types.SimpleNamespace(backend="fp8"),
    }
    helper_module = ast.fix_missing_locations(ast.Module(body=[backend_helper], type_ignores=[]))
    exec(compile(helper_module, "<sm120-backend-helper>", "exec"), namespace)
    assert namespace["_sm120_pv_backend"]() == "fp8"
    sageattn = next(node for node in sage_tree.body if isinstance(node, ast.FunctionDef) and node.name == "sageattn")
    sage_calls = {
        node.func.id
        for node in ast.walk(sageattn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert {"sageattn_qk_int8_pv_fp16_cuda", "sageattn_qk_int8_pv_fp8_cuda"} <= sage_calls
