import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const tauri = JSON.parse(readFileSync(new URL("../../desktop/tauri.conf.json", import.meta.url), "utf8"));
const csp = tauri.app?.security?.csp ?? "";

const directive = (name) => {
  const match = csp.match(new RegExp(`(?:^|;\\s*)${name}\\s+([^;]+)`));
  return match?.[1] ?? "";
};

test("desktop CSP allows the per-launch loopback backend for API and media", () => {
  for (const name of ["connect-src", "img-src", "media-src"]) {
    assert.match(directive(name), /(?:^|\s)http:\/\/127\.0\.0\.1:\*(?:\s|$)/, `${name} must allow the random loopback port`);
  }
});

test("desktop CSP keeps loopback access narrow", () => {
  assert.doesNotMatch(csp, /(?:^|\s)https?:\/\/\*(?:\s|;|$)/);
  assert.doesNotMatch(csp, /(?:^|\s)https?:\/\/0\.0\.0\.0(?::\*)?(?:\s|;|$)/);
});
