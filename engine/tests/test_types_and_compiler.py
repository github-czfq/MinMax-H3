from __future__ import annotations

from pathlib import Path

import pytest

from h3_engine.compiler import compile_wangp_settings
from h3_engine.errors import RequestValidationError
from h3_engine.profiles import resolve_profile
from h3_engine.types import AttentionMode, GenerationMode, GenerationRequest, PerformanceProfile


def request(**overrides):
    payload = {
        "mode": "text_to_video",
        "prompt": "cinematic test",
        "width": 864,
        "height": 480,
        "frame_count": 124,
        "steps": 20,
        "seed": 7,
    }
    payload.update(overrides)
    return GenerationRequest.from_value(payload)


def test_generation_mode_uses_product_names_and_accepts_legacy_aliases():
    assert GenerationMode("t2v") is GenerationMode.T2V
    assert GenerationMode("text_to_video") is GenerationMode.T2V
    assert GenerationMode("ref2va") is GenerationMode.REF2VA
    assert GenerationMode("reference") is GenerationMode.REF2VA
    assert request().model_dump()["mode"] == "t2v"


def test_custom_model_paths_round_trip_and_must_be_absolute(tmp_path):
    transformer = (tmp_path / "custom-transformer.safetensors").resolve()
    video_vae = (tmp_path / "custom-video-vae.safetensors").resolve()
    audio_vae = (tmp_path / "custom-audio-vae.safetensors").resolve()
    value = request(
        model_path=transformer,
        video_vae_path=video_vae,
        audio_vae_path=audio_vae,
    )

    value.validate()
    assert value.model_path == transformer
    assert value.video_vae_path == video_vae
    assert value.audio_vae_path == audio_vae
    assert value.model_dump()["model_path"] == str(transformer)

    with pytest.raises(RequestValidationError, match="model_path must be an absolute path"):
        request(model_path="relative-model.safetensors").validate()


def test_baseline_request_and_settings():
    value = request()
    value.validate()
    settings = compile_wangp_settings(value, profile_settings={"override_attention": "sdpa"})
    assert settings["model_type"] == "minimax_h3_fl2va_pruned"
    assert settings["resolution"] == "864x480"
    assert settings["video_length"] == 124
    assert settings["force_fps"] == "24"
    assert settings["image_prompt_type"] == "T"
    assert settings["config"] == "nvfp4_awq"
    assert settings["sampling_preset"] == "standard"
    assert settings["delivery_preset"] == "auto"
    assert settings["attention_mode"] == "auto"
    assert settings["turbo_lora_variant"] == "auto"
    assert settings["turbo_lora_enabled"] is False


def test_compiler_preserves_the_raw_prompt_text():
    prompt = "  first line\nsecond line  "
    settings = compile_wangp_settings(request(prompt=prompt))

    assert settings["prompt"] == prompt


def test_attention_mode_is_parsed_and_compiled():
    value = request(attention_mode="sdpa")
    assert value.model_dump()["attention_mode"] == "sdpa"
    assert compile_wangp_settings(value)["attention_mode"] == "sdpa"


def test_attention_profile_respects_explicit_backend_and_auto_availability():
    explicit_sdpa = resolve_profile(
        PerformanceProfile.BALANCED,
        turbo_enabled=True,
        attention_mode=AttentionMode.SDPA,
        module_available=lambda _: True,
    )
    explicit_sage_missing = resolve_profile(
        PerformanceProfile.BALANCED,
        turbo_enabled=True,
        attention_mode=AttentionMode.SAGE2,
        module_available=lambda _: False,
    )
    automatic = resolve_profile(
        PerformanceProfile.BALANCED,
        turbo_enabled=True,
        attention_mode=AttentionMode.AUTO,
        module_available=lambda _: False,
    )

    assert explicit_sdpa.attention == "sdpa"
    assert explicit_sdpa.attention_available is True
    assert explicit_sage_missing.attention == "sage2"
    assert explicit_sage_missing.attention_available is False
    assert automatic.attention == "sdpa"
    assert automatic.attention_available is True


@pytest.mark.parametrize(("preset", "steps"), [("turbo_quality", 8), ("turbo_fast", 4)])
def test_turbo_sampling_presets_enable_lora_and_disable_step_cache(preset, steps):
    value = request(sampling_preset=preset, steps=steps)
    settings = compile_wangp_settings(
        value,
        profile_settings={"skip_steps_cache_type": "spectrum", "override_attention": "sdpa"},
    )
    assert settings["sampling_preset"] == preset
    assert settings["turbo_lora_enabled"] is True
    assert settings["skip_steps_cache_type"] == ""


def test_comfyui_compat_mode_enables_only_the_portable_fast_path():
    value = request(
        sampling_preset="turbo_fast",
        steps=4,
        acceleration_mode="comfyui_compat",
    )
    settings = compile_wangp_settings(value)
    assert settings["acceleration_mode"] == "comfyui_compat"
    assert settings["comfyui_compat"] is True
    assert settings["model_type"] == "minimax_h3_fl2va"
    assert settings["effective_model_variant"] == "full_int8"
    assert settings["vae_tile_size"] == 256
    assert settings["dual_clock_video_shift"] == 12.0
    assert settings["dual_clock_audio_shift"] == 3.0
    assert settings["reference_image_size"] == "match"
    assert settings["qkv_splitting"] is False
    assert settings["skip_steps_cache_type"] == ""


def test_comfyui_compat_mode_requires_turbo_sampling():
    with pytest.raises(RequestValidationError, match="requires a Turbo sampling preset"):
        request(acceleration_mode="comfyui_compat").validate()


@pytest.mark.parametrize(
    ("preset", "steps", "expected_strength"),
    [("turbo_quality", 8, 0.85), ("turbo_fast", 4, 0.85)],
)
def test_turbo_sampling_presets_use_quality_tuned_strength_defaults(preset, steps, expected_strength):
    value = request(sampling_preset=preset, steps=steps)
    settings = compile_wangp_settings(value)
    assert value.effective_turbo_lora_strength == expected_strength
    assert settings["turbo_lora_strength"] == expected_strength


def test_lightx2v_variant_uses_its_pinned_strength_and_explicit_ref2va_compat_scope():
    value = request(
        sampling_preset="turbo_fast",
        turbo_lora_variant="lightx2v_rank21",
        steps=4,
    )
    settings = compile_wangp_settings(value)
    assert value.effective_turbo_lora_strength == 0.75
    assert settings["turbo_lora_variant"] == "lightx2v_rank21"
    assert settings["turbo_lora_strength"] == 0.75

    with pytest.raises(RequestValidationError, match="comfyui_compat"):
        request(
            mode="reference",
            references=[{"kind": "image", "path": "person.png", "label": "<Picture 1>"}],
            sampling_preset="turbo_fast",
            turbo_lora_variant="lightx2v_rank21",
            steps=4,
        ).validate()

    parity = request(
        mode="reference",
        references=[{"kind": "image", "path": "person.png", "label": "<Picture 1>"}],
        sampling_preset="turbo_fast",
        turbo_lora_variant="lightx2v_rank21",
        acceleration_mode="comfyui_compat",
        delivery_preset="auto",
        steps=4,
    )
    parity_settings = compile_wangp_settings(parity)
    assert parity.effective_model_variant.value == "full_int8"
    assert parity_settings["model_type"] == "minimax_h3_ref2va"
    assert parity_settings["image_prompt_type"] == "T"
    assert parity_settings["image_refs"][0].endswith("person.png")
    assert parity_settings["reference_image_size"] == "match"


def test_ref_lightx2v_variant_is_strictly_scoped_to_ref2va_compat():
    dedicated = request(
        mode="reference",
        references=[{"kind": "image", "path": "person.png", "label": "<Picture 1>"}],
        sampling_preset="turbo_fast",
        turbo_lora_variant="lightx2v_ref_rank20",
        acceleration_mode="comfyui_compat",
        steps=4,
    )

    dedicated.validate()
    settings = compile_wangp_settings(dedicated)
    assert dedicated.effective_turbo_lora_strength == 0.75
    assert settings["turbo_lora_variant"] == "lightx2v_ref_rank20"
    assert settings["model_type"] == "minimax_h3_ref2va"

    with pytest.raises(RequestValidationError, match="only supports mode=ref2va"):
        request(
            sampling_preset="turbo_fast",
            turbo_lora_variant="lightx2v_ref_rank20",
            steps=4,
        ).validate()
    with pytest.raises(RequestValidationError, match="requires acceleration_mode=comfyui_compat"):
        request(
            mode="reference",
            references=[{"kind": "image", "path": "person.png", "label": "<Picture 1>"}],
            sampling_preset="turbo_fast",
            turbo_lora_variant="lightx2v_ref_rank20",
            steps=4,
        ).validate()


def test_turbo_lora_strength_is_overridable_and_range_checked():
    value = request(sampling_preset="turbo_quality", steps=8, turbo_lora_strength=0.9)
    assert compile_wangp_settings(value)["turbo_lora_strength"] == 0.9

    with pytest.raises(RequestValidationError, match="between 0.50 and 0.95"):
        request(sampling_preset="turbo_fast", steps=4, turbo_lora_strength=0.4).validate()
    with pytest.raises(RequestValidationError, match="between 0.50 and 0.95"):
        request(sampling_preset="turbo_fast", steps=4, turbo_lora_strength=1.0).validate()
    with pytest.raises(RequestValidationError, match="only valid for Turbo"):
        request(turbo_lora_strength=1.0).validate()


@pytest.mark.parametrize(
    ("preset", "variant", "steps"),
    [
        ("turbo_quality", "ckpt500", 4),
        ("turbo_fast", "ckpt850_ema", 8),
        ("turbo_fast", "lightx2v_rank21", 6),
    ],
)
def test_turbo_lora_selection_preserves_independent_step_count(preset, variant, steps):
    value = request(
        sampling_preset=preset,
        turbo_lora_variant=variant,
        steps=steps,
        acceleration_mode="comfyui_compat" if variant == "lightx2v_rank21" else "native",
    )

    value.validate()
    assert compile_wangp_settings(value)["num_inference_steps"] == steps


@pytest.mark.parametrize(
    ("mode", "expected_type"),
    [("first_frame", "S"), ("last_frame", "E"), ("first_last_frame", "SE")],
)
def test_boundary_frame_mapping(mode, expected_type):
    first = Path("first.png") if mode in {"first_frame", "first_last_frame"} else None
    last = Path("last.png") if mode in {"last_frame", "first_last_frame"} else None
    settings = compile_wangp_settings(request(mode=mode, first_frame=first, last_frame=last))
    assert settings["image_prompt_type"] == expected_type


def test_reference_mapping_and_audio_guard():
    value = request(
        mode="reference",
        references=[
            {"kind": "image", "path": "person.png", "label": "<Picture 1>"},
            {"kind": "video", "path": "motion.mp4", "label": "<Video 1>"},
            {"kind": "audio", "path": "voice.wav", "label": "<Audio 1>"},
        ],
    )
    settings = compile_wangp_settings(value)
    assert settings["model_type"] == "minimax_h3_ref2va_pruned"
    assert settings["video_prompt_type"] == "IVG"
    assert settings["audio_prompt_type"] == "A"
    assert settings["image_refs"][0].endswith("person.png")

    audio_only = request(
        mode="reference",
        references=[{"kind": "audio", "path": "voice.wav", "label": "<Audio 1>"}],
    )
    with pytest.raises(RequestValidationError, match="audio references require"):
        audio_only.validate()


def test_reference_mapping_supports_three_videos_and_three_audio_tracks():
    value = request(
        mode="reference",
        references=[
            {"kind": "image", "path": "person.png", "label": "<Picture 1>"},
            {"kind": "image", "path": "scene.png", "label": "<Picture 2>"},
            {"kind": "image", "path": "prop.png", "label": "<Picture 3>"},
            {"kind": "video", "path": "motion-1.mp4", "label": "<Video 1>"},
            {"kind": "video", "path": "motion-2.mp4", "label": "<Video 2>"},
            {"kind": "video", "path": "motion-3.mp4", "label": "<Video 3>"},
            {"kind": "audio", "path": "voice-1.wav", "label": "<Audio 1>"},
            {"kind": "audio", "path": "voice-2.wav", "label": "<Audio 2>"},
            {"kind": "audio", "path": "voice-3.wav", "label": "<Audio 3>"},
        ],
    )
    value.validate()
    settings = compile_wangp_settings(value)
    assert settings["video_guide3"].endswith("motion-3.mp4")
    assert settings["audio_prompt_type"] == "ABC"
    assert settings["audio_guide3"].endswith("voice-3.wav")


def test_embedded_video_soundtracks_preserve_video_ordinals_and_sparse_slots():
    value = request(
        mode="reference",
        references=[
            {"kind": "video", "path": "motion-1.mp4", "label": "<Video 1>"},
            {
                "kind": "video",
                "path": "motion-2.mp4",
                "label": "<Video 2>",
                "use_embedded_audio": True,
            },
            {"kind": "video", "path": "motion-3.mp4", "label": "<Video 3>"},
        ],
    )

    value.validate()
    settings = compile_wangp_settings(value)

    assert settings["audio_prompt_type"] == "K"
    assert settings["audio_guide"] is None
    assert settings["audio_guide2"].endswith("motion-2.mp4")
    assert settings["audio_guide3"] is None


def test_fourth_video_or_audio_reference_is_rejected():
    videos = [
        {"kind": "image", "path": "person.png", "label": "<Picture 1>"},
        *[
            {"kind": "video", "path": f"motion-{index}.mp4", "label": f"<Video {index}>"}
            for index in range(1, 5)
        ],
    ]
    with pytest.raises(RequestValidationError, match="at most 3 video references"):
        request(mode="reference", references=videos).validate()


def test_alignment_and_contiguous_labels_are_enforced():
    with pytest.raises(RequestValidationError, match=r"5 \+ 17\*n"):
        request(frame_count=120).validate()
    bad_label = request(
        mode="reference",
        references=[{"kind": "image", "path": "x.png", "label": "<Picture 2>"}],
    )
    with pytest.raises(RequestValidationError, match="contiguous"):
        bad_label.validate()


def test_generation_accepts_60_seconds_and_30_steps_but_rejects_higher_limits():
    request(frame_count=1450, steps=30).validate()
    with pytest.raises(RequestValidationError, match="between 1 and 30"):
        request(frame_count=1450, steps=31).validate()
    with pytest.raises(RequestValidationError, match="107..1450"):
        request(frame_count=1467, steps=30).validate()


def test_long_ref2va_reserves_a_continuation_reference_slot():
    references = [
        {"kind": "image", "path": "person.png", "label": "<Picture 1>"},
        *[
            {"kind": "video", "path": f"motion-{index}.mp4", "label": f"<Video {index}>"}
            for index in range(1, 4)
        ],
    ]
    request(mode="reference", frame_count=481, references=references).validate()
    with pytest.raises(RequestValidationError, match="reserves one video reference slot"):
        request(mode="reference", frame_count=498, references=references).validate()


@pytest.mark.parametrize(("width", "height"), [(1920, 1088), (1088, 1920)])
def test_canvas_area_accepts_the_new_landscape_and_portrait_limit(width, height):
    request(width=width, height=height).validate()


def test_canvas_area_rejects_requests_above_the_new_limit():
    with pytest.raises(RequestValidationError, match=r"canvas area must not exceed 2088960 pixels"):
        request(width=1920, height=1120).validate()


@pytest.mark.parametrize(
    ("width", "height"),
    [(960, 544), (1024, 576), (864, 480), (544, 960), (576, 1024), (480, 864)],
)
def test_720p_cover_accepts_only_the_audited_fast_internal_canvases(width, height):
    value = request(width=width, height=height, delivery_preset="720p_cover")
    value.validate()
    assert value.model_dump()["delivery_preset"] == "720p_cover"
    assert compile_wangp_settings(value)["delivery_preset"] == "720p_cover"


def test_720p_cover_rejects_an_unapproved_internal_canvas():
    with pytest.raises(RequestValidationError, match="720p_cover requires one of these internal canvases"):
        request(width=704, height=1280, delivery_preset="720p_cover").validate()
