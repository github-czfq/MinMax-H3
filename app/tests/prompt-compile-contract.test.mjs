import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const helper = readFileSync(new URL("../src/lib/promptCompile.ts", import.meta.url), "utf8");
const api = readFileSync(new URL("../src/lib/api.ts", import.meta.url), "utf8");
const types = readFileSync(new URL("../src/types.ts", import.meta.url), "utf8");
const settings = readFileSync(new URL("../src/components/WorkspaceViews.tsx", import.meta.url), "utf8");

test("prompt compile maps every mode with stable labels and passes Ref2VA media", () => {
  assert.match(helper, /case "t2v":\s*return \[\]/);
  assert.match(helper, /case "first_frame":\s*return firstFrame \? \[asPictureCompileAsset\(firstFrame, 1\)\] : \[\]/);
  assert.match(helper, /case "last_frame":\s*return lastFrame \? \[asPictureCompileAsset\(lastFrame, 1\)\] : \[\]/);
  assert.match(helper, /if \(firstFrame\) assets\.push\(asPictureCompileAsset\(firstFrame, 1\)\)/);
  assert.match(helper, /if \(lastFrame\) assets\.push\(asPictureCompileAsset\(lastFrame, 2\)\)/);
  assert.match(helper, /case "ref2va":\s*return references\.map\(asCompileAsset\)/);
  assert.match(helper, /role: asset\.role/);
  assert.match(helper, /MAX_REMOTE_PROMPT_IMAGES = 4/);
  assert.match(helper, /candidates\.filter\(\(asset\) => selected\.has\(asset\.id\)\)\.slice\(0, MAX_REMOTE_PROMPT_IMAGES\)/);
  assert.match(helper, /asset\.kind === "audio" \|\| asset\.kind === "video"/);
  assert.match(helper, /音视频参考描述/);
});

test("custom skill and RunningHub settings use the final frontend contract", () => {
  assert.match(api, /"\/v1\/prompts\/custom-skills"/);
  assert.match(api, /"\/v1\/settings\/runninghub"/);
  assert.match(types, /custom_skill_id\?: string/);
  assert.match(types, /remote_image_asset_ids\?: string\[\]/);
  assert.match(types, /project_id: string/);
  assert.match(types, /upload_endpoint: string/);
  assert.match(types, /allowed_modes\?: GenerationMode\[\]/);
  assert.match(settings, /RunningHub 媒体桥/);
  assert.match(settings, /https:\/\/www\.runninghub\.cn\/openapi\/v2\/media\/upload\/binary/);
  assert.doesNotMatch(settings, /api_key[^\n]*compilePrompt/);
});
