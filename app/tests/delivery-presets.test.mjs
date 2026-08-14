import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { studioExecutionPolicy } from "../src/lib/studioPolicy.ts";

const studio = readFileSync(new URL("../src/components/StudioView.tsx", import.meta.url), "utf8");
const product = readFileSync(new URL("../src/lib/product.ts", import.meta.url), "utf8");
const requestBuilder = readFileSync(new URL("../src/lib/studioRequest.ts", import.meta.url), "utf8");
const types = readFileSync(new URL("../src/types.ts", import.meta.url), "utf8");

test("Studio exposes direct internal resolutions without a second render strategy", () => {
  for (const canvas of ["960×544", "544×960", "1024×576", "576×1024", "864×480", "480×864"]) {
    assert.equal(product.includes(`value: "${canvas}"`), true, canvas);
  }
  assert.match(studio, /setResolution\(event\.target\.value as ResolutionValue\)/);
  assert.doesNotMatch(studio, /renderStrategy|applyRenderStrategy|selectedDelivery|deliverySize/);
});

test("delivery remains an API type while every Studio request uses auto delivery", () => {
  assert.match(types, /export type DeliveryPreset = "auto" \| "720p_cover"/);
  for (const mode of ["t2v", "first_frame", "last_frame", "first_last_frame", "ref2va"]) {
    assert.equal(studioExecutionPolicy(mode).delivery_preset, "auto");
  }
  assert.match(requestBuilder, /delivery_preset: execution\.delivery_preset/);
  assert.match(requestBuilder, /internal_resolution: `\$\{input\.width\}x\$\{input\.height\}`/);
  assert.match(requestBuilder, /delivery_resolution: `\$\{input\.width\}x\$\{input\.height\}`/);
});
