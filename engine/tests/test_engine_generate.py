from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from PIL import Image

import h3_engine.engine as engine_module
from h3_engine.attention_policy import SageSm120PvDecision
from h3_engine.direct_runtime import DirectGenerationOutcome
from h3_engine.engine import H3Engine
from h3_engine.errors import ModelCompatibilityError
from h3_engine.turbo_lora import (
    TURBO_LORA_CKPT500_SPEC,
    TURBO_LORA_CKPT850_EMA_SPEC,
    TURBO_LORA_CKPT850_T8_SPEC,
    TURBO_LORA_LIGHTX2V_RANK21_SPEC,
    TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC,
    TurboLoraSpec,
)
from h3_engine.types import PreflightReport, SamplingPreset, TurboLoraVariant


class Runtime:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes) if isinstance(outcomes, list) else [outcomes]
        self.calls = []
        self.cancel_called = False
        self.close_called = False

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        callback = kwargs.get("progress_cb")
        if callback:
            callback({
                "request_id": kwargs["request_id"],
                "kind": "progress",
                "stage": "inference",
                "phase": "inference",
                "status": "H3 denoising",
                "progress": 50,
                "current_step": 10,
                "total_steps": 20,
                "message": "H3 denoising",
            })
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def cancel(self):
        self.cancel_called = True

    def close(self):
        self.close_called = True


class Loader:
    def __init__(self, runtime):
        self.runtime = runtime

    def load(self):
        return self.runtime


def prepare_engine(tmp_path, monkeypatch, runtime, *, attention="sdpa"):
    engine = H3Engine({
        "runtime_root": tmp_path / "runtime",
        "data_dir": tmp_path / "data",
        "output_dir": tmp_path / "outputs",
        "require_verified_models": False,
    })
    engine._loader = Loader(runtime)
    report = PreflightReport(True, "req", (), {"effective": "balanced"}, (), {})
    monkeypatch.setattr(engine, "preflight", lambda request: report)
    monkeypatch.setattr(engine, "scan_models", lambda **kwargs: SimpleNamespace(selected={}))
    monkeypatch.setattr(engine, "_build_model_files", lambda *args: SimpleNamespace(name="models"))
    monkeypatch.setattr("h3_engine.engine.resolve_profile", lambda *args, **kwargs: SimpleNamespace(
        attention=attention,
        cli_args=("--attention", "auto", "--profile", "4"),
        settings={"override_attention": attention, "override_profile": 4},
        model_dump=lambda: {"attention": attention, "warnings": []},
    ))
    return engine


def test_generate_forwards_progress_and_serializes_result(tmp_path, monkeypatch):
    runtime = Runtime(DirectGenerationOutcome(True, generated_files=("out.mp4", "out.wav"), metrics={"inference_seconds": 1.5}))
    engine = prepare_engine(tmp_path, monkeypatch, runtime)
    events = []
    result = engine.generate({
        "request_id": "req",
        "mode": "text_to_video",
        "prompt": "test",
        "width": 864,
        "height": 480,
        "frame_count": 124,
        "steps": 20,
        "seed": 1,
        "output_dir": tmp_path / "job-output",
    }, progress_cb=events.append)
    assert result.success
    assert result.generated_files == ("out.mp4", "out.wav")
    assert result.metrics["frames"] == 124
    assert result.metrics["inference_seconds"] == 1.5
    assert any(event["kind"] == "progress" and event["progress"] == 50 for event in events)
    assert runtime.calls[0]["settings"]["override_attention"] in {"sdpa", "sage2"}


def test_cancel_before_submission_returns_cancelled(tmp_path):
    engine = H3Engine({"data_dir": tmp_path / "data", "output_dir": tmp_path / "outputs"})
    cancel = threading.Event()
    cancel.set()
    result = engine.generate({"mode": "text_to_video", "prompt": "test", "frame_count": 124}, cancel_event=cancel)
    assert result.canceled
    assert result.status.value == "cancelled"


def test_sage_failure_is_reported_without_full_sdpa_retry(tmp_path, monkeypatch):
    failed = DirectGenerationOutcome(
        False,
        errors=({"code": "direct_generation_failed", "message": "SageAttention kernel does not support SM120", "stage": "inference"},),
    )
    runtime = Runtime(failed)
    engine = prepare_engine(tmp_path, monkeypatch, runtime, attention="sage2")
    events = []
    result = engine.generate({
        "request_id": "req",
        "mode": "text_to_video",
        "prompt": "test",
        "frame_count": 124,
        "seed": 9876,
    }, progress_cb=events.append)
    assert not result.success
    assert result.effective_profile["attention"] == "sage2"
    assert result.effective_profile["requested_attention"] == "sage2"
    assert result.effective_profile["effective_attention"] == "sage2"
    assert result.effective_profile["attention_fallback_reason"] is None
    assert "SM120" in result.effective_profile["attention_failure_reason"]
    assert result.effective_profile["attention_retry_performed"] is False
    assert result.metrics["requested_attention"] == "sage2"
    assert result.metrics["effective_attention"] == "sage2"
    assert result.metrics["attention_retry_performed"] is False
    assert not any(event["kind"] == "profile_fallback" for event in events)
    assert len(runtime.calls) == 1
    assert [call["settings"]["seed"] for call in runtime.calls] == [9876]
    assert runtime.calls[0]["settings"]["override_attention"] == "sage2"


def test_sage_exception_is_not_retried_with_sdpa(tmp_path, monkeypatch):
    runtime = Runtime(RuntimeError("Sage2 kernel launch failed"))
    engine = prepare_engine(tmp_path, monkeypatch, runtime, attention="sage2")
    with pytest.raises(RuntimeError, match="Sage2 kernel launch failed"):
        engine.generate({
            "request_id": "req-exception",
            "mode": "text_to_video",
            "prompt": "test",
            "frame_count": 124,
            "seed": 42,
        })
    assert len(runtime.calls) == 1
    assert [call["settings"]["seed"] for call in runtime.calls] == [42]


def test_auto_attention_resolves_unsupported_sage_to_sdpa_before_generation(tmp_path, monkeypatch):
    class AttentionModule:
        @staticmethod
        def resolve_attention_mode(mode):
            if mode == "sage2":
                raise ValueError("sage2 is not supported on this GPU")
            return mode

    runtime = Runtime(DirectGenerationOutcome(True))
    runtime._attention_module = AttentionModule()
    engine = prepare_engine(tmp_path, monkeypatch, runtime, attention="sage2")

    result = engine.generate({
        "request_id": "req-auto-attention",
        "mode": "text_to_video",
        "prompt": "test",
        "frame_count": 124,
    })

    assert result.success
    assert len(runtime.calls) == 1
    assert runtime.calls[0]["settings"]["override_attention"] == "sdpa"
    assert result.effective_profile["effective_attention"] == "sdpa"
    assert "not supported" in result.effective_profile["attention_preflight_reason"]
    assert result.metrics["attention_retry_performed"] is False


def test_explicit_sage_is_rejected_before_generation_when_runtime_does_not_support_it(tmp_path, monkeypatch):
    class AttentionModule:
        @staticmethod
        def resolve_attention_mode(mode):
            raise ValueError(f"{mode} is not supported on this GPU")

    runtime = Runtime(DirectGenerationOutcome(True))
    runtime._attention_module = AttentionModule()
    engine = prepare_engine(tmp_path, monkeypatch, runtime, attention="sage2")

    with pytest.raises(ModelCompatibilityError, match="attention backend"):
        engine.generate({
            "request_id": "req-explicit-sage",
            "mode": "text_to_video",
            "prompt": "test",
            "frame_count": 124,
            "attention_mode": "sage2",
        })

    assert runtime.calls == []


def test_sm120_auto_uses_sdpa_when_real_sage_kernel_probe_fails(tmp_path, monkeypatch):
    class AttentionModule:
        @staticmethod
        def resolve_attention_mode(mode):
            return mode

        @staticmethod
        def get_current_cuda_architecture():
            return 120

    runtime = Runtime(DirectGenerationOutcome(True))
    runtime._attention_module = AttentionModule()
    engine = prepare_engine(tmp_path, monkeypatch, runtime, attention="sage2")
    monkeypatch.setattr(
        engine,
        "_sage2_sm120_smoke_probe",
        lambda _runtime, _decision: (False, "RuntimeError: no kernel image is available for execution on the device"),
    )

    result = engine.generate({
        "request_id": "req-sm120-auto",
        "mode": "text_to_video",
        "prompt": "test",
        "frame_count": 124,
        "attention_mode": "auto",
    })

    assert result.success
    assert len(runtime.calls) == 1
    assert runtime.calls[0]["settings"]["override_attention"] == "sdpa"
    assert result.effective_profile["effective_attention"] == "sdpa"
    assert "no kernel image" in result.effective_profile["attention_preflight_reason"]
    assert result.metrics["attention_retry_performed"] is False


def test_sm120_explicit_sage_probe_failure_stops_before_generation(tmp_path, monkeypatch):
    class AttentionModule:
        @staticmethod
        def resolve_attention_mode(mode):
            return mode

        @staticmethod
        def get_current_cuda_architecture():
            return 120

    runtime = Runtime(DirectGenerationOutcome(True))
    runtime._attention_module = AttentionModule()
    engine = prepare_engine(tmp_path, monkeypatch, runtime, attention="sage2")
    monkeypatch.setattr(
        engine,
        "_sage2_sm120_smoke_probe",
        lambda _runtime, _decision: (False, "RuntimeError: no kernel image is available for execution on the device"),
    )

    with pytest.raises(ModelCompatibilityError, match="generation was not started") as captured:
        engine.generate({
            "request_id": "req-sm120-explicit",
            "mode": "text_to_video",
            "prompt": "test",
            "frame_count": 124,
            "attention_mode": "sage2",
        })

    assert "no kernel image" in captured.value.details["reason"]
    assert captured.value.details["cuda_architecture"] == "sm120"
    assert runtime.calls == []


def test_sm120_sage_probe_success_keeps_single_sage_generation(tmp_path, monkeypatch):
    class AttentionModule:
        @staticmethod
        def resolve_attention_mode(mode):
            return mode

        @staticmethod
        def get_current_cuda_architecture():
            return 120

    runtime = Runtime(DirectGenerationOutcome(True))
    runtime._attention_module = AttentionModule()
    engine = prepare_engine(tmp_path, monkeypatch, runtime, attention="sage2")
    monkeypatch.setattr(engine, "_sage2_sm120_smoke_probe", lambda _runtime, _decision: (True, None))

    result = engine.generate({
        "request_id": "req-sm120-pass",
        "mode": "text_to_video",
        "prompt": "test",
        "frame_count": 124,
        "attention_mode": "sage2",
    })

    assert result.success
    assert len(runtime.calls) == 1
    assert runtime.calls[0]["settings"]["override_attention"] == "sage2"
    assert result.effective_profile["attention_preflight_reason"] is None


def test_sage_non_finite_latent_is_not_retried_with_sdpa(tmp_path, monkeypatch):
    failed = DirectGenerationOutcome(
        False,
        errors=({"code": "non_finite_inference", "message": "H3 latent at step 3 contains non-finite values", "stage": "inference"},),
    )
    runtime = Runtime(failed)
    engine = prepare_engine(tmp_path, monkeypatch, runtime, attention="sage2")
    result = engine.generate({
        "request_id": "req-non-finite",
        "mode": "text_to_video",
        "prompt": "test",
        "frame_count": 124,
        "seed": 77,
    })
    assert not result.success
    assert len(runtime.calls) == 1
    assert result.metrics["attention_fallback_reason"] is None
    assert "non-finite" in result.metrics["attention_failure_reason"]
    assert result.metrics["attention_retry_performed"] is False


def test_cancelled_sage_result_does_not_retry(tmp_path, monkeypatch):
    cancelled = DirectGenerationOutcome(
        False,
        cancelled=True,
        errors=({"code": "generation_cancelled", "message": "cancelled", "stage": "cancelled"},),
    )
    runtime = Runtime(cancelled)
    engine = prepare_engine(tmp_path, monkeypatch, runtime, attention="sage2")
    result = engine.generate({"request_id": "req-cancel", "mode": "text_to_video", "prompt": "test", "frame_count": 124})
    assert result.canceled
    assert len(runtime.calls) == 1
    assert result.effective_profile["effective_attention"] == "sage2"
    assert result.effective_profile["attention_fallback_reason"] is None


def test_stable_sdpa_failure_does_not_retry(tmp_path, monkeypatch):
    failed = DirectGenerationOutcome(
        False,
        errors=({"code": "non_finite_inference", "message": "H3 latent contains non-finite values", "stage": "inference"},),
    )
    runtime = Runtime(failed)
    engine = prepare_engine(tmp_path, monkeypatch, runtime, attention="sdpa")
    result = engine.generate({
        "request_id": "req-stable",
        "mode": "text_to_video",
        "prompt": "test",
        "frame_count": 124,
        "profile": "stable",
    })
    assert not result.success
    assert len(runtime.calls) == 1
    assert result.effective_profile["requested_attention"] == "sdpa"
    assert result.effective_profile["effective_attention"] == "sdpa"
    assert result.effective_profile["attention_fallback_reason"] is None


def test_boundary_image_inspection_warns_before_destructive_center_crop(tmp_path):
    path = tmp_path / "landscape.png"
    Image.new("RGB", (1600, 900), "white").save(path)

    issue = H3Engine._inspect_boundary_image(path, 480, 864, "first_frame")

    assert issue is not None
    assert issue.code == "boundary_image_severe_crop"
    assert issue.severity == "warning"
    assert issue.details["retained_ratio"] < 0.4


def test_boundary_image_inspection_rejects_corrupt_input(tmp_path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"not-an-image")

    issue = H3Engine._inspect_boundary_image(path, 480, 864, "first_frame")

    assert issue is not None
    assert issue.code == "image_decode_failed"
    assert issue.severity == "error"


def test_engine_cancel_and_close_forward_to_direct_runtime(tmp_path):
    runtime = Runtime(DirectGenerationOutcome(True))
    engine = H3Engine({"data_dir": tmp_path / "data", "output_dir": tmp_path / "outputs"})
    engine._active_runtime = runtime
    engine.cancel()
    engine.close()
    assert runtime.cancel_called
    assert runtime.close_called


def test_capabilities_report_audited_three_reference_runtime(tmp_path):
    engine = H3Engine({"data_dir": tmp_path / "data", "output_dir": tmp_path / "outputs"})
    capabilities = engine.capabilities()
    assert capabilities["duration_seconds"] == {"minimum": 4, "maximum": 60}
    assert capabilities["sampling_steps"] == {"minimum": 1, "maximum": 30}
    assert capabilities["frames"] == {
        "minimum": 107,
        "maximum": 1450,
        "alignment": "5 + 17*n",
        "baseline": 124,
    }
    assert capabilities["attention_policy"]["sm120_kernel_smoke_probe"] is True
    assert capabilities["attention_policy"]["sm120_probe_shape"] == [1, 128, 56, 128]
    assert capabilities["attention_policy"]["automatic_retry"] is False
    assert capabilities["references"]["official_model_limit"]["videos"] == 3
    assert capabilities["references"]["patched_runtime_limit"]["audio"] == 3
    assert capabilities["effective_reference_limits"] == {
        "images": 9,
        "videos": 3,
        "audio": 3,
        "files": 12,
    }
    assert capabilities["sampling_presets"]["turbo_quality"]["default_strength"] == 0.85
    assert capabilities["sampling_presets"]["turbo_fast"]["default_strength"] == 0.85
    assert capabilities["sampling_presets"]["turbo_quality"]["lora_variant"] == "ckpt500"
    assert capabilities["sampling_presets"]["turbo_fast"]["lora_variant"] == "ckpt850_ema"
    assert capabilities["sampling_presets"]["turbo_fast"]["selectable_variants"] == [
        "ckpt850_ema",
        "lightx2v_rank21",
        "lightx2v_ref_rank20",
    ]
    assert capabilities["sampling_presets"]["turbo_fast"]["fallback_variants"] == ["ckpt850_t8", "ckpt500"]
    assert capabilities["dimensions"]["high_vram_warning"] == {
        "width": 1344,
        "height": 768,
        "pixels": 1032192,
    }
    assert capabilities["dimensions"]["maximum"] == {
        "width": 1920,
        "height": 1088,
        "pixels": 2088960,
    }
    assert capabilities["delivery_presets"]["auto"]["default"] is True
    assert capabilities["delivery_presets"]["720p_cover"]["internal_canvases"] == [
        [960, 544],
        [1024, 576],
        [864, 480],
        [544, 960],
        [576, 1024],
        [480, 864],
    ]
    assert capabilities["delivery_presets"]["720p_cover"]["delivery_canvases"] == [
        [1280, 720],
        [720, 1280],
    ]
    assert capabilities["turbo_lora"]["strength_range"] == [0.5, 0.95]
    assert capabilities["turbo_lora"]["variants"]["ckpt850_ema"]["ema"] is True
    assert capabilities["turbo_lora"]["variants"]["ckpt850_t8"]["variant_type"] == "non_ema"
    assert "grain" in capabilities["turbo_lora"]["variants"]["ckpt850_t8"]["quality_warning"]
    assert capabilities["turbo_lora"]["variants"]["lightx2v_rank21"]["recommended_strength"] == 0.75
    assert capabilities["turbo_lora"]["variants"]["lightx2v_ref_rank20"]["recommended_strength"] == 0.75


def test_turbo_presets_select_separate_lora_files(tmp_path, monkeypatch):
    quality = tmp_path / "quality.safetensors"
    fast_ema = tmp_path / "fast-ema.safetensors"
    fast_non_ema = tmp_path / "fast-non-ema.safetensors"
    quality.touch()
    fast_ema.touch()
    fast_non_ema.touch()
    monkeypatch.setattr(engine_module, "validate_turbo_lora", lambda *_args, **_kwargs: SimpleNamespace())
    engine = H3Engine({
        "data_dir": tmp_path / "data",
        "output_dir": tmp_path / "outputs",
        "turbo_lora_path": quality,
        "turbo_fast_ema_lora_path": fast_ema,
        "turbo_fast_lora_path": fast_non_ema,
    })

    quality_path, quality_spec, quality_fallback = engine._turbo_lora_selection(SamplingPreset.TURBO_QUALITY)
    fast_path, fast_spec, fast_fallback = engine._turbo_lora_selection(SamplingPreset.TURBO_FAST)

    assert (quality_path, quality_spec, quality_fallback) == (quality.resolve(), TURBO_LORA_CKPT500_SPEC, None)
    assert (fast_path, fast_spec, fast_fallback) == (fast_ema.resolve(), TURBO_LORA_CKPT850_EMA_SPEC, None)


def test_turbo_fast_can_explicitly_select_lightx2v(tmp_path, monkeypatch):
    lightx2v = tmp_path / "lightx2v.safetensors"
    lightx2v.touch()
    monkeypatch.setattr(engine_module, "validate_turbo_lora", lambda *_args, **_kwargs: SimpleNamespace())
    engine = H3Engine({
        "data_dir": tmp_path / "data",
        "output_dir": tmp_path / "outputs",
        "turbo_lightx2v_lora_path": lightx2v,
    })

    path, spec, fallback = engine._turbo_lora_selection(
        SamplingPreset.TURBO_FAST,
        TurboLoraVariant.LIGHTX2V_RANK21,
    )

    assert (path, spec, fallback) == (lightx2v.resolve(), TURBO_LORA_LIGHTX2V_RANK21_SPEC, None)


def test_turbo_fast_can_explicitly_select_ref_lightx2v(tmp_path, monkeypatch):
    lightx2v = tmp_path / TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC.filename
    lightx2v.touch()
    monkeypatch.setattr(engine_module, "validate_turbo_lora", lambda *_args, **_kwargs: SimpleNamespace())
    engine = H3Engine({
        "data_dir": tmp_path / "data",
        "output_dir": tmp_path / "outputs",
        "turbo_lightx2v_ref_lora_path": lightx2v,
    })

    path, spec, fallback = engine._turbo_lora_selection(
        SamplingPreset.TURBO_FAST,
        TurboLoraVariant.LIGHTX2V_REF_RANK20,
    )

    assert engine.config.turbo_lightx2v_ref_lora_path == lightx2v.resolve()
    assert engine._configured_turbo_lora_path(TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC) == lightx2v.resolve()
    assert (path, spec, fallback) == (
        lightx2v.resolve(),
        TURBO_LORA_LIGHTX2V_REF_RANK20_SPEC,
        None,
    )

    monkeypatch.setattr(engine._loader, "diagnostic", lambda: SimpleNamespace(model_dump=lambda: {}))
    monkeypatch.setattr(engine, "scan_models", lambda **_kwargs: SimpleNamespace(model_dump=lambda: {}))
    monkeypatch.setattr(engine, "_cuda_diagnostics", lambda: {})
    assert engine.diagnostics()["paths"]["turbo_lightx2v_ref_lora"] == str(lightx2v.resolve())


def test_external_model_root_supplies_a_verified_lightx2v_lora(tmp_path, monkeypatch):
    root = tmp_path / "comfyui-models"
    lora_dir = root / "loras"
    lora_dir.mkdir(parents=True)
    external_lora = lora_dir / "external-lightx2v.safetensors"
    external_lora.write_bytes(b"lora")
    spec = TurboLoraSpec(
        key=TURBO_LORA_LIGHTX2V_RANK21_SPEC.key,
        filename=external_lora.name,
        workspace_relative_path="data/models/loras/external-lightx2v.safetensors",
        size=external_lora.stat().st_size,
        sha256="0" * 64,
        validation_profile="lightx2v_dynamic",
    )
    monkeypatch.setattr(engine_module, "TURBO_LORA_LIGHTX2V_RANK21_SPEC", spec)
    monkeypatch.setattr(engine_module, "validate_turbo_lora", lambda *_args, **_kwargs: SimpleNamespace())
    engine = H3Engine({
        "data_dir": tmp_path / "data",
        "output_dir": tmp_path / "outputs",
        "model_roots": (root,),
    })

    path, selected, fallback = engine._turbo_lora_selection(
        SamplingPreset.TURBO_FAST,
        TurboLoraVariant.LIGHTX2V_RANK21,
    )
    capabilities = engine.capabilities()["turbo_lora"]["variants"][spec.key]

    assert path == external_lora.resolve()
    assert selected is not None and selected.key == spec.key
    assert fallback is None
    assert capabilities["installed"] is True
    assert capabilities["source"] == "external_model_root"


def test_invalid_configured_turbo_lora_falls_through_to_external_root(tmp_path, monkeypatch):
    root = tmp_path / "external-models"
    external = root / "loras" / "test-lightx2v.safetensors"
    external.parent.mkdir(parents=True)
    external.write_bytes(b"good")
    spec = TurboLoraSpec(
        key=TURBO_LORA_LIGHTX2V_RANK21_SPEC.key,
        filename=external.name,
        workspace_relative_path="data/models/loras/test-lightx2v.safetensors",
        size=external.stat().st_size,
        sha256="0" * 64,
        validation_profile="lightx2v_dynamic",
    )
    monkeypatch.setattr(engine_module, "TURBO_LORA_LIGHTX2V_RANK21_SPEC", spec)
    data_dir = tmp_path / "data"
    configured = data_dir / "models" / "loras" / spec.filename
    configured.parent.mkdir(parents=True)
    configured.write_bytes(b"bad!")
    checked: list[object] = []

    def validate(path, *, verify_hash, spec):
        checked.append(path.resolve())
        if path.resolve() == configured.resolve():
            raise ValueError("configured LoRA failed validation")
        return SimpleNamespace()

    monkeypatch.setattr(engine_module, "validate_turbo_lora", validate)
    engine = H3Engine({
        "data_dir": data_dir,
        "output_dir": tmp_path / "outputs",
        "model_roots": (root,),
    })

    resolved = engine._refresh_turbo_lora_paths()

    assert checked == [configured.resolve(), external.resolve()]
    assert resolved[spec.key] == external.resolve()
    assert spec.key not in engine._turbo_lora_discovery_errors
    capability = engine._turbo_lora_capability(spec, resolved[spec.key])
    assert capability["installed"] is True
    assert capability["source"] == "external_model_root"


def test_generation_does_not_prepare_model_links_by_default(tmp_path, monkeypatch):
    external_root = tmp_path / "external-models"
    external_root.mkdir()
    sentinel = external_root / "model.safetensors"
    sentinel.write_bytes(b"external-model")
    before = (sentinel.read_bytes(), sentinel.stat().st_mtime_ns)
    runtime = Runtime(DirectGenerationOutcome(True, generated_files=("out.mp4",)))
    engine = prepare_engine(tmp_path, monkeypatch, runtime)
    engine.set_model_roots((external_root,))

    def unexpected_prepare(*_args, **_kwargs):
        raise AssertionError("default generation must not prepare model links")

    monkeypatch.setattr(engine._resolver, "prepare_runtime_view", unexpected_prepare)

    result = engine.generate({
        "request_id": "external-only",
        "mode": "text_to_video",
        "prompt": "test",
        "frame_count": 124,
    })

    assert result.success
    assert engine.config.auto_prepare_model_links is False
    assert (sentinel.read_bytes(), sentinel.stat().st_mtime_ns) == before
    assert not engine._model_view.exists()


def test_build_model_files_keeps_checkpoint_roots_external_only(tmp_path, monkeypatch):
    external_root = tmp_path / "external-models"
    engine = H3Engine({
        "data_dir": tmp_path / "data",
        "output_dir": tmp_path / "outputs",
        "model_roots": (external_root,),
    })
    required = ("transformer", "text_encoder", "video_vae", "audio_vae")
    models = SimpleNamespace(selected={
        key: SimpleNamespace(path=external_root / f"{key}.safetensors")
        for key in required
    })
    request = SimpleNamespace(
        sampling_preset=SamplingPreset.STANDARD,
        turbo_lora_variant=TurboLoraVariant.AUTO,
        mode=engine_module.GenerationMode.T2V,
        effective_turbo_lora_strength=0.0,
    )
    monkeypatch.setattr(engine, "_turbo_lora_selection", lambda *_args: (None, None, None))

    files = engine._build_model_files(models, required, request)

    assert files.checkpoint_roots == (external_root.resolve(),)
    assert engine._model_view.resolve() not in files.checkpoint_roots


def test_build_model_files_uses_explicit_main_and_vae_paths(tmp_path, monkeypatch):
    external_root = tmp_path / "external-models"
    custom_root = tmp_path / "custom-models"
    custom_root.mkdir()
    custom_transformer = custom_root / "custom-fl2va.safetensors"
    custom_video_vae = custom_root / "custom-video-vae.safetensors"
    custom_audio_vae = custom_root / "custom-audio-vae.safetensors"
    for path in (custom_transformer, custom_video_vae, custom_audio_vae):
        path.touch()

    engine = H3Engine({
        "data_dir": tmp_path / "data",
        "output_dir": tmp_path / "outputs",
        "model_roots": (external_root,),
    })
    required = ("transformer", "text_encoder", "video_vae", "audio_vae")
    models = SimpleNamespace(selected={
        key: SimpleNamespace(path=external_root / f"{key}.safetensors")
        for key in required
    })
    request = SimpleNamespace(
        sampling_preset=SamplingPreset.STANDARD,
        turbo_lora_variant=TurboLoraVariant.AUTO,
        mode=engine_module.GenerationMode.T2V,
        effective_turbo_lora_strength=0.0,
        model_path=custom_transformer,
        video_vae_path=custom_video_vae,
        audio_vae_path=custom_audio_vae,
    )
    monkeypatch.setattr(engine, "_turbo_lora_selection", lambda *_args: (None, None, None))

    files = engine._build_model_files(models, required, request)

    assert files.transformer == custom_transformer.resolve()
    assert files.video_vae == custom_video_vae.resolve()
    assert files.audio_vae == custom_audio_vae.resolve()
    assert files.text_encoder == external_root / "text_encoder.safetensors"


def test_set_model_roots_rebuilds_the_engine_resolver(tmp_path):
    first = tmp_path / "first-models"
    second = tmp_path / "second-models"
    first.mkdir()
    second.mkdir()
    engine = H3Engine({
        "data_dir": tmp_path / "data",
        "output_dir": tmp_path / "outputs",
        "model_roots": (first,),
    })

    result = engine.set_model_roots((second, second))
    report = engine.scan_models(hash_policy="none")

    assert result == {"updated": True, "roots": [str(second.resolve())]}
    assert engine.config.model_roots == (second.resolve(),)
    assert report.roots == (second.resolve(),)


def test_register_verified_model_hashes_delegates_to_current_resolver(tmp_path):
    engine = H3Engine({
        "data_dir": tmp_path / "data",
        "output_dir": tmp_path / "outputs",
    })
    records = [{"path": str(tmp_path / "model.safetensors")}]
    calls = []

    class Resolver:
        def register_verified_hashes(self, value):
            calls.append(value)
            return {"registered": 1, "skipped": 0}

    engine._resolver = Resolver()

    result = engine.register_verified_model_hashes(records)

    assert result == {"registered": 1, "skipped": 0}
    assert calls == [records]
    assert not (tmp_path / "data" / "models").exists()


def test_turbo_fast_warns_when_falling_back_to_non_ema_ckpt850(tmp_path, monkeypatch):
    non_ema = tmp_path / "fast-non-ema.safetensors"
    non_ema.touch()
    monkeypatch.setattr(engine_module, "validate_turbo_lora", lambda *_args, **_kwargs: SimpleNamespace())
    engine = H3Engine({
        "data_dir": tmp_path / "data",
        "output_dir": tmp_path / "outputs",
        "turbo_fast_ema_lora_path": tmp_path / "missing-ema.safetensors",
        "turbo_fast_lora_path": non_ema,
    })

    path, spec, fallback = engine._turbo_lora_selection(SamplingPreset.TURBO_FAST)

    assert path == non_ema.resolve()
    assert spec == TURBO_LORA_CKPT850_T8_SPEC
    assert "non-EMA" in str(fallback)
    assert "grain" in str(fallback)


def test_turbo_fast_falls_back_to_quality_when_both_ckpt850_files_are_missing(tmp_path, monkeypatch):
    quality = tmp_path / "quality.safetensors"
    quality.touch()
    monkeypatch.setattr(engine_module, "validate_turbo_lora", lambda *_args, **_kwargs: SimpleNamespace())
    engine = H3Engine({
        "data_dir": tmp_path / "data",
        "output_dir": tmp_path / "outputs",
        "turbo_lora_path": quality,
        "turbo_fast_ema_lora_path": tmp_path / "missing-ema.safetensors",
        "turbo_fast_lora_path": tmp_path / "missing-non-ema.safetensors",
    })

    path, spec, fallback = engine._turbo_lora_selection(SamplingPreset.TURBO_FAST)

    assert path == quality.resolve()
    assert spec == TURBO_LORA_CKPT500_SPEC
    assert "falling back" in str(fallback)


def test_preflight_warns_only_above_the_reliable_memory_canvas(tmp_path):
    model_root = tmp_path / "models"
    model_root.mkdir()
    engine = H3Engine({
        "runtime_root": tmp_path / "runtime",
        "data_dir": tmp_path / "data",
        "output_dir": tmp_path / "outputs",
        "model_roots": (model_root,),
        "require_verified_models": False,
    })

    safe = engine.preflight({
        "mode": "text_to_video",
        "prompt": "test",
        "width": 1344,
        "height": 768,
        "frame_count": 124,
    })
    assert not any(issue.code == "high_vram_canvas" for issue in safe.issues)

    high_vram = engine.preflight({
        "mode": "text_to_video",
        "prompt": "test",
        "width": 1920,
        "height": 1088,
        "frame_count": 124,
    })
    warning = next(issue for issue in high_vram.issues if issue.code == "high_vram_canvas")
    assert warning.severity == "warning"
    assert warning.details["pixels"] == 2088960
    assert warning.details["warning_pixels"] == 1032192
