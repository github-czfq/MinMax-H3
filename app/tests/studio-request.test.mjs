import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (context.parentURL?.endsWith(".ts") && specifier.startsWith(".") && !specifier.endsWith(".ts")) {
      try {
        return nextResolve(specifier, context);
      } catch (error) {
        if (error?.code !== "ERR_MODULE_NOT_FOUND") throw error;
        return nextResolve(`${specifier}.ts`, context);
      }
    }
    return nextResolve(specifier, context);
  },
});

const { buildStudioGenerationRequest } = await import("../src/lib/studioRequest.ts");

const mediaAsset = (id, kind, path, overrides = {}) => ({
  id,
  kind,
  path,
  label: `<${kind} ${id}>`,
  name: path.split("/").at(-1),
  size: 1024,
  role: kind === "audio" ? "rhythm" : "subject",
  useEmbeddedAudio: false,
  ...overrides,
});

const firstFrame = mediaAsset("first", "picture", "E:/library/first.png");
const lastFrame = mediaAsset("last", "picture", "E:/library/last.png");
const references = [
  mediaAsset("picture", "picture", "E:/library/picture.png", { description: "main subject" }),
  mediaAsset("video", "video", "E:/library/video.mp4", { useEmbeddedAudio: true }),
  mediaAsset("audio", "audio", "E:/library/audio.wav"),
];

const baseInput = {
  prompt: "  cinematic motion  ",
  width: 960,
  height: 544,
  frameCount: 124,
  steps: 8,
  loraChoice: "lightx2v_rank21",
  loraStrength: 0.75,
  duration: 5,
  projectId: "project-1",
  firstFrame,
  lastFrame,
  references,
};

const assertCommonRequest = (request, mode, accelerationMode) => {
  assert.equal(request.mode, mode);
  assert.equal(request.prompt, "cinematic motion");
  assert.equal(request.negative_prompt, "");
  assert.equal(request.width, 960);
  assert.equal(request.height, 544);
  assert.equal(request.frame_count, 124);
  assert.equal(request.fps, 24);
  assert.equal(request.steps, 8);
  assert.equal(request.sampling_preset, "turbo_fast");
  assert.equal(request.turbo_lora_variant, "lightx2v_rank21");
  assert.equal(request.turbo_lora_strength, 0.75);
  assert.equal(request.seed, 123456789);
  assert.equal(request.performance_profile, "balanced");
  assert.equal(request.attention_mode, "auto");
  assert.equal(request.acceleration_mode, accelerationMode);
  assert.equal(request.delivery_preset, "auto");
  assert.equal(request.batch_count, 1);
  assert.equal(request.project_id, "project-1");
  assert.deepEqual(request.metadata, {
    ui_version: "1.1.0",
    workflow: mode,
    requested_duration_seconds: 5,
    seed_locked: true,
    parity_test_seed: 123456789,
    attention_mode: "auto",
    acceleration_mode: accelerationMode,
    internal_resolution: "960x544",
    delivery_resolution: "960x544",
  });
};

test("all five modes emit only their supported media fields", () => {
  const cases = [
    { mode: "t2v", acceleration: "native", fields: ["references"] },
    { mode: "first_frame", acceleration: "native", fields: ["first_frame", "references"] },
    { mode: "last_frame", acceleration: "native", fields: ["last_frame", "references"] },
    { mode: "first_last_frame", acceleration: "native", fields: ["first_frame", "last_frame", "references"] },
    { mode: "ref2va", acceleration: "comfyui_compat", fields: ["references"] },
  ];

  for (const entry of cases) {
    const request = buildStudioGenerationRequest({ ...baseInput, mode: entry.mode });
    assertCommonRequest(request, entry.mode, entry.acceleration);
    for (const field of ["first_frame", "last_frame", "references"]) {
      assert.equal(Object.hasOwn(request, field), entry.fields.includes(field), `${entry.mode}:${field}`);
    }

    if (entry.mode === "first_frame" || entry.mode === "first_last_frame") {
      assert.equal(request.first_frame, firstFrame.path);
    }
    if (entry.mode === "last_frame" || entry.mode === "first_last_frame") {
      assert.equal(request.last_frame, lastFrame.path);
    }
    if (entry.mode !== "ref2va") assert.deepEqual(request.references, []);
  }
});

test("multimodal requests preserve ordered picture, video, and audio references", () => {
  const request = buildStudioGenerationRequest({ ...baseInput, mode: "ref2va" });
  assert.deepEqual(request.references, [
    {
      id: "picture",
      kind: "picture",
      path: "E:/library/picture.png",
      label: "<picture picture>",
      role: "subject",
      description: "main subject",
      use_embedded_audio: false,
    },
    {
      id: "video",
      kind: "video",
      path: "E:/library/video.mp4",
      label: "<video video>",
      role: "subject",
      description: undefined,
      use_embedded_audio: true,
    },
    {
      id: "audio",
      kind: "audio",
      path: "E:/library/audio.wav",
      label: "<audio audio>",
      role: "rhythm",
      description: undefined,
      use_embedded_audio: false,
    },
  ]);
});

test("asset-backed modes fail loudly until backend restoration supplies a path", () => {
  const unavailable = { ...firstFrame, path: undefined, url: "blob:expired" };
  assert.throws(
    () => buildStudioGenerationRequest({ ...baseInput, mode: "first_frame", firstFrame: unavailable }),
    /首帧尚未完成项目资产恢复/,
  );
  assert.throws(
    () => buildStudioGenerationRequest({ ...baseInput, mode: "ref2va", references: [unavailable] }),
    /尚未完成项目资产恢复/,
  );

  const textRequest = buildStudioGenerationRequest({
    ...baseInput,
    mode: "t2v",
    firstFrame: unavailable,
    lastFrame: null,
    references: [unavailable],
  });
  assert.deepEqual(textRequest.references, []);
});

test("custom model paths are trimmed and emitted only when explicitly selected", () => {
  const automatic = buildStudioGenerationRequest({ ...baseInput, mode: "ref2va" });
  assert.equal(Object.hasOwn(automatic, "model_path"), false);
  assert.equal(Object.hasOwn(automatic, "video_vae_path"), false);
  assert.equal(Object.hasOwn(automatic, "audio_vae_path"), false);

  const custom = buildStudioGenerationRequest({
    ...baseInput,
    mode: "ref2va",
    modelPath: "  E:/modle/ref2va.safetensors  ",
    videoVaePath: " E:/modle/video-vae.safetensors ",
    audioVaePath: "E:/modle/audio-vae.safetensors",
  });
  assert.equal(custom.model_path, "E:/modle/ref2va.safetensors");
  assert.equal(custom.video_vae_path, "E:/modle/video-vae.safetensors");
  assert.equal(custom.audio_vae_path, "E:/modle/audio-vae.safetensors");
});
