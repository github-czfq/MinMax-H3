import assert from "node:assert/strict";
import test from "node:test";

import {
  clampStudioLoraStrength,
  clampStudioSteps,
  defaultStudioLoraForMode,
  PARITY_TEST_SEED,
  persistableStudioDraft,
  sanitizeStudioDraft,
  STUDIO_DRAFT_VERSION,
  studioExecutionPolicy,
  studioLoraChoiceAllowedForMode,
  studioLoraBackend,
  studioLoraChoiceForBackend,
} from "../src/lib/studioPolicy.ts";

const asset = (id, kind = "picture", overrides = {}) => ({
  id,
  kind,
  label: `<${kind} ${id}>`,
  name: `${id}.${kind === "picture" ? "png" : kind === "video" ? "mp4" : "wav"}`,
  size: 123,
  path: `E:/incoming/${id}`,
  storageUri: `library://projects/p/assets/${id}`,
  url: `blob:${id}`,
  role: kind === "audio" ? "rhythm" : "subject",
  useEmbeddedAudio: false,
  ...overrides,
});

test("legacy drafts preserve authoring assets but reset stale generation knobs", () => {
  const first = asset("first");
  const last = asset("last");
  const references = [asset("video", "video"), asset("picture")];
  const draft = sanitizeStudioDraft({
    version: STUDIO_DRAFT_VERSION - 1,
    mode: "first_last_frame",
    prompt: "same raw prompt",
    firstFrame: first,
    lastFrame: last,
    references,
    loraChoice: "ckpt500",
    turboLoraStrength: 0.9,
    resolution: "960×544",
    duration: 9,
    steps: 10,
  });

  assert.equal(draft.mode, "first_last_frame");
  assert.equal(draft.prompt, "same raw prompt");
  assert.equal(draft.firstFrame.id, "first");
  assert.equal(draft.lastFrame.id, "last");
  assert.deepEqual(draft.references.map((item) => item.id), ["video", "picture"]);
  assert.equal(draft.firstFrame.url, undefined);
  for (const key of ["loraChoice", "turboLoraStrength", "resolution", "duration", "steps"]) {
    assert.equal(draft[key], undefined, key);
  }
});

test("current drafts restore every workflow field and clamp numeric controls", () => {
  const draft = sanitizeStudioDraft({
    version: STUDIO_DRAFT_VERSION,
    mode: "last_frame",
    prompt: "same raw prompt",
    firstFrame: null,
    lastFrame: asset("last"),
    references: [],
    loraChoice: "ckpt850_ema",
    turboLoraStrength: 9,
    resolution: "544×960",
    duration: 5,
    steps: 2,
    customSkillId: "short-drama",
    analyzeImages: true,
  });

  assert.equal(draft.mode, "last_frame");
  assert.equal(draft.firstFrame, null);
  assert.equal(draft.lastFrame.id, "last");
  assert.deepEqual(draft.references, []);
  assert.equal(draft.loraChoice, "ckpt850_ema");
  assert.equal(draft.turboLoraStrength, 0.95);
  assert.equal(draft.resolution, "544×960");
  assert.equal(draft.duration, 5);
  assert.equal(draft.steps, 4);
  assert.equal(draft.customSkillId, "short-drama");
  assert.equal(draft.analyzeImages, true);
});

test("draft persistence keeps asset identity but strips every transient URL and path", () => {
  const persisted = persistableStudioDraft({
    version: STUDIO_DRAFT_VERSION,
    mode: "first_last_frame",
    prompt: "same raw prompt",
    firstFrame: asset("first"),
    lastFrame: asset("last"),
    references: [asset("picture"), asset("video", "video"), asset("audio", "audio")],
    loraChoice: "lightx2v_rank21",
    turboLoraStrength: 0.75,
    resolution: "544×960",
    duration: 5,
    steps: 4,
    customSkillId: "h3-personal-video-director",
    analyzeImages: false,
  });

  for (const item of [persisted.firstFrame, persisted.lastFrame, ...persisted.references]) {
    assert.ok(item.id);
    assert.match(item.storageUri, /^library:\/\//);
    assert.equal(item.url, undefined);
    assert.equal(item.path, undefined);
  }
  const serialized = JSON.stringify(persisted);
  assert.doesNotMatch(serialized, /blob:|E:\/incoming/);

  const restored = sanitizeStudioDraft(persisted);
  assert.equal(restored.firstFrame.id, "first");
  assert.equal(restored.lastFrame.id, "last");
  assert.deepEqual(restored.references.map((item) => item.id), ["picture", "video", "audio"]);
  assert.equal(restored.customSkillId, "h3-personal-video-director");
  assert.equal(restored.analyzeImages, false);
});

test("Studio numeric controls share bounded normalization", () => {
  assert.equal(clampStudioLoraStrength(0.1), 0.5);
  assert.equal(clampStudioLoraStrength(1.2), 0.95);
  assert.equal(clampStudioSteps(1), 4);
  assert.equal(clampStudioSteps(99), 30);
  assert.equal(clampStudioSteps(7.6), 8);
});

test("current drafts restore the expanded 60-second and 30-step limits", () => {
  const draft = sanitizeStudioDraft({
    version: STUDIO_DRAFT_VERSION,
    duration: 60,
    steps: 99,
  });

  assert.equal(draft.duration, 60);
  assert.equal(draft.steps, 30);
});

test("each visible LoRA maps to its exact backend preset", () => {
  assert.deepEqual(studioLoraBackend("lightx2v_ref_rank20"), {
    sampling_preset: "turbo_fast",
    turbo_lora_variant: "lightx2v_ref_rank20",
  });
  assert.deepEqual(studioLoraBackend("lightx2v_rank21"), {
    sampling_preset: "turbo_fast",
    turbo_lora_variant: "lightx2v_rank21",
  });
  assert.deepEqual(studioLoraBackend("ckpt850_ema"), {
    sampling_preset: "turbo_fast",
    turbo_lora_variant: "ckpt850_ema",
  });
  assert.deepEqual(studioLoraBackend("ckpt500"), {
    sampling_preset: "turbo_quality",
    turbo_lora_variant: "ckpt500",
  });
  assert.equal(studioLoraBackend.length, 1);
});

test("history reuse accepts only an explicit supported LoRA variant", () => {
  assert.equal(studioLoraChoiceForBackend("turbo_fast", "lightx2v_ref_rank20"), "lightx2v_ref_rank20");
  assert.equal(studioLoraChoiceForBackend("turbo_fast", "lightx2v_rank21"), "lightx2v_rank21");
  assert.equal(studioLoraChoiceForBackend("turbo_fast", "auto"), null);
  assert.equal(studioLoraChoiceForBackend("turbo_quality", "auto"), null);
  assert.equal(studioLoraChoiceForBackend("turbo_fast", "ckpt850_t8"), null);
  assert.equal(studioLoraChoiceForBackend("standard", "auto"), null);
});

test("Ref2VA defaults to its dedicated LoRA and other modes reject it", () => {
  assert.equal(defaultStudioLoraForMode("ref2va"), "lightx2v_ref_rank20");
  assert.equal(defaultStudioLoraForMode("first_frame"), "lightx2v_rank21");
  assert.equal(studioLoraChoiceAllowedForMode("lightx2v_ref_rank20", "ref2va"), true);
  assert.equal(studioLoraChoiceAllowedForMode("lightx2v_ref_rank20", "t2v"), false);
  assert.equal(studioLoraChoiceAllowedForMode("lightx2v_rank21", "ref2va"), true);
});

test("Studio execution policy is exact for all five modes", () => {
  for (const mode of ["t2v", "first_frame", "last_frame", "first_last_frame"]) {
    assert.deepEqual(studioExecutionPolicy(mode), {
      performance_profile: "balanced",
      attention_mode: "auto",
      acceleration_mode: "native",
      delivery_preset: "auto",
      seed: PARITY_TEST_SEED,
    });
  }
  assert.deepEqual(studioExecutionPolicy("ref2va"), {
    performance_profile: "balanced",
    attention_mode: "auto",
    acceleration_mode: "comfyui_compat",
    delivery_preset: "auto",
    seed: PARITY_TEST_SEED,
  });
  assert.equal(PARITY_TEST_SEED, 123456789);
});
