import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const config = JSON.parse(readFileSync(new URL("../src/product-config.json", import.meta.url), "utf8"));
const packageJson = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));

test("product contract exposes six workspaces and five H3 generation modes", () => {
  assert.deepEqual(config.navigation.map((item) => item.id), [
    "studio", "projects", "library", "models", "settings", "diagnostics",
  ]);
  assert.deepEqual(config.modes.map((item) => item.id), [
    "t2v", "first_frame", "last_frame", "first_last_frame", "ref2va",
  ]);
});

test("official prompt and style-skill pins remain release stable", () => {
  assert.equal(config.officialCommit, "8d8824efaf94586c0cc9ac7ad8d0723d4d6420ea");
  assert.deepEqual(config.styleSkills.slice(1).map((item) => item.id), [
    "minimalist-product-ad-generator",
    "3d-animation-short-generator",
    "papercraft-stop-motion-explainer",
    "brand-promo-video-generator",
    "music-video-subtitle-generator",
    "co-op-game-intro-generator",
    "paper-collage-explainer-generator",
    "handdrawn-live-video-generator",
  ]);
  assert.equal(packageJson.version, "0.5.0-beta.1");
});
