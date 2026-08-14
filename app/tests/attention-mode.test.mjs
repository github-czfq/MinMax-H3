import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { studioExecutionPolicy } from "../src/lib/studioPolicy.ts";

const studio = readFileSync(new URL("../src/components/StudioView.tsx", import.meta.url), "utf8");
const types = readFileSync(new URL("../src/types.ts", import.meta.url), "utf8");

const NATIVE_MODES = ["t2v", "first_frame", "last_frame", "first_last_frame"];

test("attention remains an engine type but is not an Inspector override", () => {
  assert.match(types, /export type AttentionMode = "auto" \| "sdpa" \| "sage2"/);
  assert.doesNotMatch(studio, /setAttentionMode|request\.attention_mode|<option value="(?:sdpa|sage2)">/);
  for (const mode of [...NATIVE_MODES, "ref2va"]) {
    assert.equal(studioExecutionPolicy(mode).attention_mode, "auto");
  }
});

test("each generation family owns its frozen acceleration policy", () => {
  for (const mode of NATIVE_MODES) {
    assert.equal(studioExecutionPolicy(mode).acceleration_mode, "native", mode);
  }
  assert.equal(studioExecutionPolicy("ref2va").acceleration_mode, "comfyui_compat");

  assert.doesNotMatch(studio, /changeAccelerationMode|setAccelerationMode|<option value="(?:native|comfyui_compat)">/);
  assert.match(studio, /buildStudioGenerationRequest\(\{/);
});
