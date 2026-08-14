from __future__ import annotations

import ast
from types import SimpleNamespace

import torch

from h3_engine.runtime import bundled_runtime_root


VISUAL_COND_TIMESTEP = 0.999


def _patchify_video(latent: torch.Tensor, patch_size: tuple[int, int, int]) -> torch.Tensor:
    patch_t, patch_h, patch_w = patch_size
    batch, channels, full_t, full_h, full_w = latent.shape
    t, h, w = full_t // patch_t, full_h // patch_h, full_w // patch_w
    packed = latent.reshape(batch, channels, t, patch_t, h, patch_h, w, patch_w)
    packed = torch.einsum("nctrhpwq->nthwcrpq", packed)
    return packed.reshape(batch * t * h * w, channels * patch_t * patch_h * patch_w).contiguous()


def _pack_audio(latent: torch.Tensor) -> torch.Tensor:
    return latent[0].permute(1, 2, 0).reshape(-1, latent.shape[1]).contiguous()


def _pipeline_harness_class():
    pipeline_path = bundled_runtime_root() / "models/minimax_h3/pipeline.py"
    tree = ast.parse(pipeline_path.read_text(encoding="utf-8"), filename=str(pipeline_path))
    pipeline_class = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3Pipeline"
    )
    methods = [
        node
        for node in pipeline_class.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in {"_encode_video", "_prepare_condition_rows"}
    ]
    harness = ast.ClassDef(
        name="PipelineHarness",
        bases=[],
        keywords=[],
        body=methods,
        decorator_list=[],
    )
    module = ast.fix_missing_locations(ast.Module(body=[harness], type_ignores=[]))
    namespace = {
        "VISUAL_COND_TIMESTEP": VISUAL_COND_TIMESTEP,
        "pack_audio": _pack_audio,
        "patchify_video": _patchify_video,
        "torch": torch,
    }
    exec(compile(module, str(pipeline_path), "exec"), namespace)
    return namespace["PipelineHarness"]


def _pipeline_function(name: str):
    pipeline_path = bundled_runtime_root() / "models/minimax_h3/pipeline.py"
    tree = ast.parse(pipeline_path.read_text(encoding="utf-8"), filename=str(pipeline_path))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace = {"torch": torch}
    exec(compile(module, str(pipeline_path), "exec"), namespace)
    return namespace[name]


def _pipeline_reference_video_canvas():
    pipeline_path = bundled_runtime_root() / "models/minimax_h3/pipeline.py"
    tree = ast.parse(pipeline_path.read_text(encoding="utf-8"), filename=str(pipeline_path))
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in {"_resolve_canvas", "_reference_video_canvas"}
    ]
    module = ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[]))
    namespace = {
        "COMFYUI_REFERENCE_MAX_PIXELS": 1920 * 1088,
        "math": __import__("math"),
    }
    exec(compile(module, str(pipeline_path), "exec"), namespace)
    return namespace["_reference_video_canvas"]


def _video_vae_harness_class():
    vae_path = bundled_runtime_root() / "models/minimax_h3/video_vae.py"
    tree = ast.parse(vae_path.read_text(encoding="utf-8"), filename=str(vae_path))
    vae_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3VideoVAE")
    encode = next(node for node in vae_class.body if isinstance(node, ast.FunctionDef) and node.name == "encode")
    harness = ast.ClassDef(
        name="VideoVaeHarness",
        bases=[],
        keywords=[],
        body=[encode],
        decorator_list=[],
    )
    module = ast.fix_missing_locations(ast.Module(body=[harness], type_ignores=[]))
    namespace = {"torch": torch}
    exec(compile(module, str(vae_path), "exec"), namespace)
    return namespace["VideoVaeHarness"]


def _video_vae_boundary_harness_class():
    vae_path = bundled_runtime_root() / "models/minimax_h3/video_vae.py"
    tree = ast.parse(vae_path.read_text(encoding="utf-8"), filename=str(vae_path))
    vae_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3VideoVAE")
    methods = [
        node
        for node in vae_class.body
        if isinstance(node, ast.FunctionDef) and node.name in {"_boundary_stat", "_pixels", "_normalize"}
    ]
    harness = ast.ClassDef(
        name="VideoVaeBoundaryHarness",
        bases=[],
        keywords=[],
        body=methods,
        decorator_list=[],
    )
    module = ast.fix_missing_locations(ast.Module(body=[harness], type_ignores=[]))
    namespace = {"torch": torch}
    exec(compile(module, str(vae_path), "exec"), namespace)
    return namespace["VideoVaeBoundaryHarness"]


def _condition_pipeline():
    pipeline = _pipeline_harness_class()()
    pipeline.transformer = SimpleNamespace(patch_size=(1, 2, 2))
    return pipeline


def test_comfyui_compat_uses_vae_posterior_mean_while_native_keeps_condition_sampling():
    calls: list[str] = []

    class FakeVae:
        _model_dtype = torch.float32

        def encode(self, video, *, comfyui_compat=False):
            calls.append("encode")
            assert comfyui_compat is True
            return video + 1.0

        def encode_condition(self, video):
            calls.append("encode_condition")
            return video + 2.0

    pipeline = _condition_pipeline()
    pipeline._check_abort = lambda: None
    pipeline.device = torch.device("cpu")
    pipeline.vae = FakeVae()
    video = torch.zeros((3, 1, 4, 4), dtype=torch.float32)

    compat = pipeline._encode_video(video, comfyui_compat=True)
    native = pipeline._encode_video(video, comfyui_compat=False)

    assert calls == ["encode", "encode_condition"]
    assert torch.equal(compat, torch.ones((1, 3, 1, 4, 4)))
    assert torch.equal(native, torch.full((1, 3, 1, 4, 4), 2.0))


def test_video_vae_single_frame_mean_uses_clip_encoder_and_one_temporal_latent():
    calls: list[str] = []
    vae = _video_vae_harness_class()()
    vae._pixels = lambda video, **_kwargs: video
    moments = torch.arange(12, dtype=torch.float32).reshape(1, 4, 3, 1, 1)

    def encode_clip(_pixels):
        calls.append("encode_clip")
        return moments

    vae._encode_clip = encode_clip
    vae._normalize = lambda latent, **_kwargs: latent

    actual = vae.encode(torch.zeros((1, 3, 1, 4, 4), dtype=torch.float32))

    assert calls == ["encode_clip"]
    assert actual.shape == (1, 2, 1, 1, 1)
    assert torch.equal(actual, moments[:, :2, -1:])


def test_comfyui_video_vae_boundary_rounds_pixel_and_latent_stats_to_fp16():
    vae = _video_vae_boundary_harness_class()()
    vae._model_dtype = torch.float16
    vae.pixel_mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(1, 3, 1, 1, 1)
    vae.pixel_std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(1, 3, 1, 1, 1)
    vae._latents_mean = torch.tensor(
        (0.858090341091156, -0.9606591463088989, 1.0661640167236328),
        dtype=torch.float32,
    )
    vae._latents_std = torch.tensor(
        (1.2223774194717407, 1.2767263650894165, 1.6831774711608887),
        dtype=torch.float32,
    )

    video = torch.tensor(
        [[[[[-1.0, -0.25], [0.5, 1.0]]], [[[0.0, 0.25], [0.75, -0.5]]], [[[1.0, 0.5], [0.0, -1.0]]]]],
        dtype=torch.float16,
    )
    expected_pixels = video.clone().add_(1.0).mul_(0.5)
    expected_pixels.sub_(vae.pixel_mean.half()).div_(vae.pixel_std.half())
    actual_pixels = vae._pixels(video.clone(), comfyui_compat=True)

    assert actual_pixels.dtype == torch.float16
    assert torch.equal(actual_pixels, expected_pixels)

    expected_native_pixels = video.float().add_(1.0).mul_(0.5)
    expected_native_pixels.sub_(vae.pixel_mean).div_(vae.pixel_std)
    actual_native_pixels = vae._pixels(video.clone(), comfyui_compat=False)
    assert torch.equal(actual_native_pixels, expected_native_pixels.half())

    latents = torch.tensor([[[[[-2.0]]], [[[0.25]]], [[[3.0]]]]], dtype=torch.float32)
    expected_latents = (
        latents - vae._latents_mean.half().float().view(1, -1, 1, 1, 1)
    ) / vae._latents_std.half().float().view(1, -1, 1, 1, 1)
    actual_latents = vae._normalize(latents, comfyui_compat=True)

    assert torch.equal(actual_latents, expected_latents)
    assert not torch.equal(actual_latents, vae._normalize(latents, comfyui_compat=False))


def test_target_noise_matches_comfyui_native_audio_layout_after_video_draw():
    sample_target_noise = _pipeline_function("_sample_target_noise")
    seed = 13579
    latent_t, latent_h, latent_w, audio_t = 2, 3, 4, 5

    actual_video, actual_audio = sample_target_noise(
        torch.Generator(device="cpu").manual_seed(seed),
        latent_t,
        latent_h,
        latent_w,
        audio_t,
    )

    expected_generator = torch.Generator(device="cpu").manual_seed(seed)
    expected_video = torch.randn(
        (1, 24, latent_t, latent_h, latent_w),
        generator=expected_generator,
        dtype=torch.float32,
        device="cpu",
    )
    expected_audio = torch.randn(
        (1, 32, 2, audio_t),
        generator=expected_generator,
        dtype=torch.float32,
        device="cpu",
    )

    assert torch.equal(actual_video, expected_video)
    assert actual_audio.shape == (1, 32, 2, audio_t)
    assert torch.equal(actual_audio, expected_audio)

    legacy_generator = torch.Generator(device="cpu").manual_seed(seed)
    torch.randn(expected_video.shape, generator=legacy_generator, dtype=torch.float32, device="cpu")
    legacy_packed_audio = torch.randn(
        (audio_t * 2, 32),
        generator=legacy_generator,
        dtype=torch.float32,
        device="cpu",
    )
    assert not torch.equal(_pack_audio(actual_audio), legacy_packed_audio)


def test_reference_video_canvas_is_down_only_in_comfyui_compat_and_native_is_unchanged():
    reference_video_canvas = _pipeline_reference_video_canvas()

    assert reference_video_canvas(640, 360, comfyui_compat=True) == (352, 640)
    assert reference_video_canvas(720, 1280, comfyui_compat=True) == (1280, 704)
    assert reference_video_canvas(3840, 2160, comfyui_compat=True) == (1088, 1920)
    assert reference_video_canvas(640, 360, comfyui_compat=False) == (768, 1344)


def test_reference_video_pairing_preserves_sparse_video_ordinals():
    pair_reference_videos = _pipeline_function("_pair_reference_videos")
    video_1, video_3 = object(), object()
    audio_1, audio_3 = object(), object()

    actual = pair_reference_videos(
        (video_1, None, video_3),
        (audio_1, None, audio_3),
    )

    assert actual == ((video_1, audio_1), (video_3, audio_3))


def test_comfyui_pipeline_limits_reference_video_to_aligned_target_frames():
    pipeline_path = bundled_runtime_root() / "models/minimax_h3/pipeline.py"
    tree = ast.parse(pipeline_path.read_text(encoding="utf-8"), filename=str(pipeline_path))
    pipeline_class = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3Pipeline"
    )
    generate = next(
        node for node in pipeline_class.body if isinstance(node, ast.FunctionDef) and node.name == "generate"
    )
    limit_assignment = next(
        node
        for node in ast.walk(generate)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "reference_frame_limit" for target in node.targets)
    )

    assert isinstance(limit_assignment.value, ast.IfExp)
    assert isinstance(limit_assignment.value.test, ast.Name)
    assert limit_assignment.value.test.id == "comfyui_compat"
    assert isinstance(limit_assignment.value.body, ast.Name)
    assert limit_assignment.value.body.id == "aligned_target_frames"


def test_comfyui_compat_noise_matches_patch_first_seeded_rows_and_preserves_target_rng():
    pipeline = _condition_pipeline()
    latent = torch.arange(32, dtype=torch.float32).reshape(1, 2, 1, 4, 4)
    target_generator = torch.Generator(device="cpu").manual_seed(9876)
    target_state = target_generator.get_state().clone()
    seed = 123456789

    actual, audio = pipeline._prepare_condition_rows(
        [latent],
        [],
        target_generator,
        seed=seed,
        comfyui_compat=True,
    )

    rows = _patchify_video(latent, pipeline.transformer.patch_size)
    condition_generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(rows.shape, generator=condition_generator, dtype=torch.float32, device="cpu")
    expected = rows.mul(VISUAL_COND_TIMESTEP).add_(noise, alpha=1.0 - VISUAL_COND_TIMESTEP)
    assert audio is None
    assert torch.equal(actual, expected)
    assert torch.equal(target_generator.get_state(), target_state)


def test_comfyui_compat_restarts_the_condition_seed_for_each_visual_reference():
    pipeline = _condition_pipeline()
    latent = torch.zeros((1, 2, 1, 4, 4), dtype=torch.float32)
    rows_per_reference = _patchify_video(latent, pipeline.transformer.patch_size).shape[0]

    actual, _ = pipeline._prepare_condition_rows(
        [latent, latent.clone()],
        [],
        torch.Generator(device="cpu").manual_seed(55),
        seed=123456789,
        comfyui_compat=True,
    )

    first, second = actual.split(rows_per_reference)
    assert torch.equal(first, second)


def test_native_conditioning_still_consumes_shared_rng_and_noises_before_patchification():
    pipeline = _condition_pipeline()
    latent = torch.arange(32, dtype=torch.float32).reshape(1, 2, 1, 4, 4)
    seed = 2468
    generator = torch.Generator(device="cpu").manual_seed(seed)
    initial_state = generator.get_state().clone()

    actual, _ = pipeline._prepare_condition_rows(
        [latent],
        [],
        generator,
        seed=999,
        comfyui_compat=False,
    )

    expected_generator = torch.Generator(device="cpu").manual_seed(seed)
    latent_noise = torch.randn(latent.shape, generator=expected_generator, dtype=torch.float32, device="cpu")
    rows = _patchify_video(latent, pipeline.transformer.patch_size)
    noise_rows = _patchify_video(latent_noise, pipeline.transformer.patch_size)
    expected = rows.mul(VISUAL_COND_TIMESTEP).add_(noise_rows, alpha=1.0 - VISUAL_COND_TIMESTEP)
    assert torch.equal(actual, expected)
    assert not torch.equal(generator.get_state(), initial_state)
