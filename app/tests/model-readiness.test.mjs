import assert from "node:assert/strict";
import test from "node:test";

import {
  getStudioModelReadiness,
  STUDIO_COMMON_MODEL_KEYS,
  STUDIO_LORA_MODEL_KEYS,
  STUDIO_MODE_MODEL_POLICY,
} from "../src/lib/modelReadiness.ts";

const COMMON = [...STUDIO_COMMON_MODEL_KEYS];

test("frozen Studio modes resolve to the exact acceleration, variant, and DiT", () => {
  for (const mode of ["t2v", "first_frame", "last_frame", "first_last_frame"]) {
    assert.deepEqual(STUDIO_MODE_MODEL_POLICY[mode], {
      accelerationMode: "native",
      modelVariant: "pruned_int8",
      ditKey: "fl2va_pruned_int8",
    });
  }
  assert.deepEqual(STUDIO_MODE_MODEL_POLICY.ref2va, {
    accelerationMode: "comfyui_compat",
    modelVariant: "full_int8",
    ditKey: "ref2va_full_int8",
  });
  assert.deepEqual(STUDIO_LORA_MODEL_KEYS, {
    lightx2v_ref_rank20: "turbo_lightx2v_ref_rank20",
    lightx2v_rank21: "turbo_lightx2v_rank21",
    ckpt850_ema: "turbo_ema_ckpt850",
    ckpt500: "turbo_ckpt500",
  });
});

test("readiness reports exact required and missing artifacts", () => {
  const result = getStudioModelReadiness("first_last_frame", "ckpt500", [
    "fl2va_pruned_int8",
    ...COMMON,
  ]);

  assert.deepEqual(result.required, ["fl2va_pruned_int8", ...COMMON, "turbo_ckpt500"]);
  assert.deepEqual(result.missing, ["turbo_ckpt500"]);
  assert.equal(result.ready, false);
});

test("catalog artifacts are ready after SHA256 or exact size and structure validation", () => {
  const required = ["ref2va_full_int8", ...COMMON, "turbo_lightx2v_ref_rank20"];
  const artifacts = required.map((id) => ({
    id,
    installation: { status: "verified" },
  }));
  assert.deepEqual(getStudioModelReadiness("ref2va", "lightx2v_ref_rank20", artifacts), {
    required,
    missing: [],
    ready: true,
  });

  artifacts.at(-1).installation.status = "size_match";
  assert.deepEqual(getStudioModelReadiness("ref2va", "lightx2v_ref_rank20", artifacts), {
    required,
    missing: [],
    ready: true,
  });
});

test("the current mode and selected LoRA can be ready without the all-mode pack", () => {
  const currentCombination = [
    "ref2va_full_int8",
    ...COMMON,
    "turbo_lightx2v_ref_rank20",
  ].map((id) => ({ id, installation: { status: "verified" } }));

  const result = getStudioModelReadiness("ref2va", "lightx2v_ref_rank20", currentCombination);
  assert.equal(result.ready, true);
  assert.deepEqual(result.missing, []);
  assert.doesNotMatch(result.required.join(" "), /fl2va_pruned_int8|turbo_ema_ckpt850|turbo_ckpt500/);
  assert.equal(result.required.length, 10);
});

test("valid custom main and VAE paths replace only their fixed catalog roles", () => {
  const artifacts = [
    "qwen_nvfp4",
    "qwen_config",
    "qwen_tokenizer",
    "qwen_tokenizer_config",
    "qwen_preprocessor_config",
    "qwen_vocab",
    "turbo_lightx2v_ref_rank20",
  ].map((id) => ({ id, installation: { status: "verified" } }));

  const result = getStudioModelReadiness("ref2va", "lightx2v_ref_rank20", artifacts, {
    modelPath: "E:/modle/custom-ref2va.safetensors",
    videoVaePath: "E:/modle/custom-video-vae.safetensors",
    audioVaePath: "E:/modle/custom-audio-vae.safetensors",
  });

  assert.equal(result.ready, true);
  assert.deepEqual(result.missing, []);
  assert.doesNotMatch(result.required.join(" "), /ref2va_full_int8|video_vae|audio_vae/);
});

test("an external file remains unavailable until it matches the catalog", () => {
  const required = ["fl2va_pruned_int8", ...COMMON, "turbo_ckpt500"];
  const artifacts = required.map((id) => ({ id, installation: { status: "verified" } }));
  artifacts.at(-1).installation.status = "unverified";

  assert.deepEqual(
    getStudioModelReadiness("t2v", "ckpt500", artifacts).missing,
    ["turbo_ckpt500"],
  );
});

test("wrong model variants and LoRAs never satisfy readiness", () => {
  const ref2va = getStudioModelReadiness("ref2va", "lightx2v_rank21", [
    "ref2va_pruned_int8",
    ...COMMON,
    "turbo_lightx2v_rank21",
  ]);
  assert.deepEqual(ref2va.missing, ["ref2va_full_int8"]);

  const firstFrame = getStudioModelReadiness("first_frame", "ckpt850_ema", [
    "fl2va_full_int8",
    ...COMMON,
    "turbo_ckpt500",
    "ckpt850_t8",
  ]);
  assert.deepEqual(firstFrame.missing, ["fl2va_pruned_int8", "turbo_ema_ckpt850"]);
  assert.equal(firstFrame.ready, false);
});

test("unknown modes and LoRAs fail loudly instead of falling back", () => {
  assert.throws(
    () => getStudioModelReadiness("unknown", "lightx2v_rank21", []),
    /Unsupported Studio generation mode/,
  );
  assert.throws(
    () => getStudioModelReadiness("t2v", "ckpt850_t8", []),
    /Unsupported Studio LoRA choice/,
  );
});
