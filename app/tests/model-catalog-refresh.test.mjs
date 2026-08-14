import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const api = readFileSync(new URL("../src/lib/api.ts", import.meta.url), "utf8");
const studio = readFileSync(new URL("../src/components/StudioView.tsx", import.meta.url), "utf8");

test("API reads bypass stale browser caches", () => {
  assert.match(api, /cache: init\?\.cache \?\? "no-store"/);
});

test("Studio can refresh model readiness without forcing installation", () => {
  assert.match(studio, /window\.addEventListener\("focus", handleFocus\)/);
  assert.match(studio, /document\.addEventListener\("visibilitychange", handleVisibility\)/);
  assert.match(studio, /modelStateVersion/);
  assert.match(studio, /重新检测<\/button>/);
  assert.match(studio, /模型页<\/button>/);
  assert.doesNotMatch(studio, /安装模型<\/button>/);
});
