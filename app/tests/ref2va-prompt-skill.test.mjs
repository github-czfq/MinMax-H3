import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(new URL("../src/lib/ref2vaPromptSkill.ts", import.meta.url), "utf8")
  .replace(/export function buildRef2vaGuidancePrompt/, "function buildRef2vaGuidancePrompt")
  .replace(/:\s*\{[\s\S]*?\n\}/, "");

const buildRef2vaGuidancePrompt = Function(`${source}; return buildRef2vaGuidancePrompt;`)();

test("Ref2VA prompt skill anchors the image and keeps the guide words", () => {
  const prompt = buildRef2vaGuidancePrompt({
    guidance: "看向镜头，轻轻眨眼并微笑",
    duration: 5,
    width: 544,
    height: 960,
  });

  assert.match(prompt, /^5秒，9:16 竖屏/);
  assert.match(prompt, /<Picture 1>/);
  assert.match(prompt, /do not add hand signs or a V gesture/i);
  assert.match(prompt, /看向镜头，轻轻眨眼并微笑/);
  assert.match(prompt, /不切镜/);
  assert.match(prompt, /避免闪烁、噪点、像素块/);
});
