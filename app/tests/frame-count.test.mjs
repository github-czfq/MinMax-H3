import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const product = readFileSync(new URL("../src/lib/product.ts", import.meta.url), "utf8");
const body = product.match(/export const frameCountForDuration = \(seconds: number\) => \{([\s\S]*?)\n\};/)?.[1];

assert.ok(body, "frameCountForDuration implementation must remain directly testable");
const frameCountForDuration = Function("seconds", body);

test("duration frames use ComfyUI's upward 5 + 17n alignment", () => {
  for (const [seconds, expected] of [
    [4, 107],
    [4.5, 124],
    [5, 124],
    [5.5, 141],
    [6, 158],
    [15, 362],
    [60, 1450],
  ]) {
    assert.equal(frameCountForDuration(seconds), expected, `${seconds}s should align upward to ${expected} frames`);
  }
});

test("alignment never rounds a requested duration down", () => {
  for (let halfSeconds = 8; halfSeconds <= 120; halfSeconds += 1) {
    const seconds = halfSeconds / 2;
    const target = Math.round(seconds * 24);
    const frames = frameCountForDuration(seconds);
    assert.ok(frames >= target, `${seconds}s produced ${frames} frames below its ${target}-frame target`);
    assert.equal((frames - 5) % 17, 0);
  }
});
