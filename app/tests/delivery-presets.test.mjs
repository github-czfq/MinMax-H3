import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { studioExecutionPolicy } from "../src/lib/studioPolicy.ts";

const studio = readFileSync(new URL("../src/components/StudioView.tsx", import.meta.url), "utf8");
const product = readFileSync(new URL("../src/lib/product.ts", import.meta.url), "utf8");
const requestBuilder = readFileSync(new URL("../src/lib/studioRequest.ts", import.meta.url), "utf8");
const types = readFileSync(new URL("../src/types.ts", import.meta.url), "utf8");

test("Studio exposes direct internal resolutions without a second render strategy", () => {
  const tiers = [
    ["0.2", "608×352"],
    ["0.3", "736×416"],
    ["0.4", "864×480"],
    ["0.5", "960×544"],
    ["0.6", "1056×608"],
    ["0.7", "1152×640"],
    ["0.8", "1216×672"],
    ["0.9", "1280×736"],
    ["0.98", "1344×768"],
    ["1.0", "1376×768"],
    ["1.2", "1504×832"],
    ["1.5", "1664×928"],
    ["1.8", "1824×1024"],
    ["2.0", "1920×1088"],
  ];
  for (const [megapixels, landscape] of tiers) {
    const [width, height] = landscape.split("×");
    const portrait = `${height}×${width}`;
    assert.match(product, new RegExp(`value: "${landscape}", megapixels: "${megapixels}"`), landscape);
    assert.match(product, new RegExp(`value: "${portrait}", megapixels: "${megapixels}"`), portrait);
  }
  assert.match(studio, /configuredMegapixels \?\? \(pixels \/ 1_000_000\)\.toFixed\(2\)/);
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
