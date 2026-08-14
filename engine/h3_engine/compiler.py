from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from .types import (
    AccelerationMode,
    GenerationMode,
    GenerationRequest,
    ModelVariant,
    ReferenceKind,
    SamplingPreset,
)


MODEL_TYPES = {
    (False, ModelVariant.PRUNED_INT8): "minimax_h3_fl2va_pruned",
    (True, ModelVariant.PRUNED_INT8): "minimax_h3_ref2va_pruned",
    (False, ModelVariant.FULL_INT8): "minimax_h3_fl2va",
    (True, ModelVariant.FULL_INT8): "minimax_h3_ref2va",
}


def wangp_model_type(request: GenerationRequest) -> str:
    return MODEL_TYPES[(request.mode == GenerationMode.REFERENCE, request.effective_model_variant)]


def _path(value: Path | None) -> str | None:
    return None if value is None else str(value.expanduser().resolve())


def compile_wangp_settings(
    request: GenerationRequest,
    *,
    defaults: Mapping[str, Any] | None = None,
    profile_settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    request.validate()
    settings = deepcopy(dict(defaults or {}))
    model_type = wangp_model_type(request)
    settings.update({
        "model_type": model_type,
        "model_variant": request.effective_model_variant.value,
        "effective_model_variant": request.effective_model_variant.value,
        "mode": "generate",
        "prompt": request.prompt,
        "resolution": f"{request.width}x{request.height}",
        "video_length": request.frame_count,
        "duration_seconds": request.duration_seconds,
        "force_fps": "24",
        "num_inference_steps": request.steps,
        "seed": request.seed,
        "guidance_scale": 1.0,
        "flow_shift": 12.0,
        "sample_solver": "euler",
        "repeat_generation": 1,
        "batch_size": 1,
        "image_mode": 0,
        "config": "nvfp4_awq",
        "prompt_enhancer": "",
        "skip_steps_cache_type": "",
        "skip_steps_start_step_perc": request.options.spectrum_start_percent,
        "sampling_preset": request.sampling_preset.value,
        "acceleration_mode": request.acceleration_mode.value,
        "attention_mode": request.attention_mode.value,
        "delivery_preset": request.delivery_preset.value,
        "comfyui_compat": request.acceleration_mode == AccelerationMode.COMFYUI_COMPAT,
        "turbo_lora_variant": request.turbo_lora_variant.value,
        "turbo_lora_enabled": request.sampling_preset != SamplingPreset.STANDARD,
        "turbo_lora_strength": request.effective_turbo_lora_strength,
        "image_start": None,
        "image_end": None,
        "image_refs": None,
        "video_guide": None,
        "video_guide2": None,
        "video_guide3": None,
        "audio_guide": None,
        "audio_guide2": None,
        "audio_guide3": None,
        "video_prompt_type": "",
        "audio_prompt_type": "",
        # ComfyUI's MiniMax H3 VAE uses a 256-pixel tile with overlap/blending.
        # Keep the same geometry in compatibility mode because changing the
        # tile boundaries can change decoded pixels and expose block seams.
        "vae_tile_size": 256,
        "dual_clock_video_shift": 12.0,
        "dual_clock_audio_shift": 3.0,
        "qkv_splitting": request.acceleration_mode != AccelerationMode.COMFYUI_COMPAT,
        # ComfyUI's MiniMaxH3ConditioningT8 uses ref_image_size="match":
        # preserve the reference aspect ratio, round to 32, and never upscale
        # a source image beyond the selected target canvas area.
        "reference_image_size": "match" if request.acceleration_mode == AccelerationMode.COMFYUI_COMPAT else "legacy",
    })
    settings.update(dict(profile_settings or {}))
    if request.sampling_preset != SamplingPreset.STANDARD:
        # Turbo LoRA already reduces the actual DiT evaluations to 8/4. Approximate
        # cache skipping is kept out of this quality comparison by design.
        settings["skip_steps_cache_type"] = ""
    if request.options.return_media_tensors:
        settings["_api"] = {"return_media": True}

    if request.mode == GenerationMode.TEXT_TO_VIDEO:
        settings["image_prompt_type"] = "T"
    elif request.mode == GenerationMode.FIRST_FRAME:
        settings["image_prompt_type"] = "S"
        settings["image_start"] = _path(request.first_frame)
    elif request.mode == GenerationMode.LAST_FRAME:
        settings["image_prompt_type"] = "E"
        settings["image_end"] = _path(request.last_frame)
    elif request.mode == GenerationMode.FIRST_LAST_FRAME:
        settings["image_prompt_type"] = "SE"
        settings["image_start"] = _path(request.first_frame)
        settings["image_end"] = _path(request.last_frame)
    else:
        settings["image_prompt_type"] = "T"
        images = [asset for asset in request.references if asset.kind == ReferenceKind.IMAGE]
        videos = [asset for asset in request.references if asset.kind == ReferenceKind.VIDEO]
        audios = [asset for asset in request.references if asset.kind == ReferenceKind.AUDIO]
        if images:
            settings["image_refs"] = [_path(asset.path) for asset in images]
        video_type = ""
        if images:
            video_type += "I"
        if videos:
            video_type += "VG" if len(videos) == 1 else "V+G"
            settings["video_guide"] = _path(videos[0].path)
            if len(videos) > 1:
                settings["video_guide2"] = _path(videos[1].path)
            if len(videos) > 2:
                settings["video_guide3"] = _path(videos[2].path)
        settings["video_prompt_type"] = video_type

        embedded_audio = [asset for asset in videos if asset.use_embedded_audio]
        if embedded_audio:
            settings["audio_prompt_type"] = "K"
            audio_keys = ("audio_guide", "audio_guide2", "audio_guide3")
            for index, video in enumerate(videos):
                if video.use_embedded_audio:
                    settings[audio_keys[index]] = _path(video.path)
        elif audios:
            settings["audio_prompt_type"] = "ABC"[:len(audios)]
            settings["audio_guide"] = _path(audios[0].path)
            if len(audios) > 1:
                settings["audio_guide2"] = _path(audios[1].path)
            if len(audios) > 2:
                settings["audio_guide3"] = _path(audios[2].path)

    return settings
