import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const workspace = readFileSync(new URL("../src/components/WorkspaceViews.tsx", import.meta.url), "utf8");
const common = readFileSync(new URL("../src/components/common.tsx", import.meta.url), "utf8");
const types = readFileSync(new URL("../src/types.ts", import.meta.url), "utf8");

test("library outputs remain valid after their source job is deleted", () => {
  const libraryType = types.slice(types.indexOf("export interface LibraryOutput"), types.indexOf("export interface ModelRecord"));
  assert.match(libraryType, /job_id: string \| null/);
  assert.match(libraryType, /request\?: Partial<GenerationRequest> \| null/);
  assert.match(workspace, /\(item\.job_id \?\? item\.id\)\.slice\(0, 8\)/);
  assert.doesNotMatch(workspace, /item\.job_id\.slice/);
});

test("reuse prefers durable output request snapshots over the recent jobs cache", () => {
  const snapshot = workspace.slice(workspace.indexOf("const outputRequestSnapshot"), workspace.indexOf("const outputShortId"));
  const requestFor = workspace.slice(workspace.indexOf("const requestFor"), workspace.indexOf("const videoUrl"));

  assert.ok(snapshot.indexOf("item.request") < snapshot.indexOf("item.metadata.request"));
  assert.match(requestFor, /outputRequestSnapshot\(item\)[\s\S]*jobs\.find/);
  assert.match(requestFor, /item\.job_id \? jobs\.find/);
});

test("thumbnail errors fall back to authenticated library video media", () => {
  const card = workspace.slice(workspace.indexOf("function LibraryCardPreview"), workspace.indexOf("function DeleteOutputDialog"));
  assert.match(card, /onError=\{\(\) => setThumbnailFailed\(true\)\}/);
  assert.match(card, /const shouldLoadVideo = active \|\| \(isVisible && needsVideoFallback\)/);
  assert.match(card, /key=\{active \? "active-video" : "video-poster"\}/);
  assert.match(card, /src=\{`\$\{videoUrl\}#t=0\.001`\}/);
  assert.match(card, /onError=\{\(\) => setMediaFailed\(true\)\}/);
  assert.doesNotMatch(card, /src=\{item\.(?:path|thumbnail_path|thumbnail_url)/);
});

test("latest preview never mixes request metadata from a different job", () => {
  const preview = common.slice(common.indexOf("export function ResultPreview"), common.indexOf("export function QueuePanel"));
  assert.match(preview, /const sameJob = !libraryOutput \|\| libraryOutput\.job_id === job\?\.id/);
  assert.match(preview, /libraryOutput\.request \?\? \(sameJob \? job\?\.request : undefined\)/);
  assert.match(preview, /const metrics = asRecord\(sameJob \? job\?\.output\?\.metrics : null\)/);
});
