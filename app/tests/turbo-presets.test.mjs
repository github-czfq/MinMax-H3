import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const presets = JSON.parse(
  readFileSync(new URL("../src/turbo-presets.json", import.meta.url), "utf8"),
);

test("turbo presets keep the portrait-safe LoRA strength policy", () => {
  assert.deepEqual(presets.turbo_fast, {
    steps: 4,
    defaultStrength: 0.85,
    maxStrength: 0.95,
    variants: {
      auto: { label: "EMA ckpt850（默认）", defaultStrength: 0.85 },
      lightx2v_rank21: { label: "LightX2V FL rank-21（兼容）", defaultStrength: 0.75 },
      lightx2v_ref_rank20: { label: "LightX2V Ref rank-20（Ref2V 专用）", defaultStrength: 0.75 },
    },
  });
  assert.equal(presets.turbo_quality.defaultStrength, 0.85);
  assert.equal(presets.turbo_quality.maxStrength, 0.95);
});
