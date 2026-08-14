import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const models = JSON.parse(readFileSync(new URL("../../config/models.json", import.meta.url), "utf8"));
const workspace = readFileSync(new URL("../src/components/WorkspaceViews.tsx", import.meta.url), "utf8");

const ALL_MODE_ARTIFACTS = [
  "ref2va_full_int8",
  "fl2va_pruned_int8",
  "video_vae",
  "audio_vae",
  "qwen_nvfp4",
  "qwen_config",
  "qwen_tokenizer",
  "qwen_tokenizer_config",
  "qwen_preprocessor_config",
  "qwen_vocab",
  "turbo_lightx2v_rank21",
  "turbo_lightx2v_ref_rank20",
  "turbo_ema_ckpt850",
  "turbo_ckpt500",
];

test("default model pack contains the exact frozen all-mode Studio artifacts", () => {
  assert.equal(models.default_pack_id, "h3-all-modes");
  const defaultPack = models.packs.find((pack) => pack.id === models.default_pack_id);
  assert.ok(defaultPack);
  assert.deepEqual(defaultPack.files, ALL_MODE_ARTIFACTS);
  assert.equal(new Set(defaultPack.files).size, defaultPack.files.length);
  assert.doesNotMatch(defaultPack.files.join(" "), /ref2va_pruned_int8|fl2va_full_int8|ckpt850_t8/);

  const catalogIds = new Set([
    ...models.models.map((artifact) => artifact.id),
    ...models.auxiliary.map((artifact) => artifact.id),
    ...models.accelerators.map((artifact) => artifact.id),
  ]);
  assert.deepEqual(defaultPack.files.filter((id) => !catalogIds.has(id)), []);
});

test("Models workspace downloads the catalog-selected default pack", () => {
  assert.match(workspace, /catalog\?\.default_pack_id/);
  assert.match(workspace, /pack_id: defaultPack\.id/);
  assert.match(workspace, /模型目录缺少精确全模式包/);
  assert.doesNotMatch(workspace, /find\(\(item\) => item\.id === "h3-pruned"\)/);
  assert.doesNotMatch(workspace, /pack_id: "h3-pruned"/);
  assert.match(workspace, /下载可选完整包/);
  assert.match(workspace, /不是每次生成必须达到的门槛/);
});
