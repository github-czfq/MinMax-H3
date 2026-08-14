import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const app = readFileSync(new URL("../src/App.tsx", import.meta.url), "utf8");
const studio = readFileSync(new URL("../src/components/StudioView.tsx", import.meta.url), "utf8");
const policy = readFileSync(new URL("../src/lib/studioPolicy.ts", import.meta.url), "utf8");

test("each real project owns a remounted Studio instance and distinct local draft", () => {
  assert.match(app, /<StudioView key=\{currentProjectId\}/);
  assert.match(app, /section === "studio" && projectReady/);
  assert.match(policy, /studioDraftKey = \(projectId: string\) => `h3-studio-draft:\$\{projectId\}`/);
  assert.match(studio, /readStudioDraft\(currentProjectId\)/);
  assert.match(studio, /studioDraftKey\(currentProjectId\)/);
  assert.match(studio, /localStorage\.setItem\(key, JSON\.stringify\(persistableStudioDraft\(draft\)\)\)/);
  assert.match(studio, /sessionStorage\.removeItem\(key\)/);
});

test("startup validates the saved project and creates a first project when needed", () => {
  const recovery = app.slice(app.indexOf("async function recoverProject"), app.indexOf("function App()"));
  assert.match(recovery, /h3Api\.listProjects\(\)/);
  assert.match(recovery, /projects\.find\(\(project\) => project\.id === savedProjectId\) \?\? projects\[0\]/);
  assert.match(recovery, /if \(existing\) return existing/);
  assert.match(recovery, /h3Api\.createProject\(/);
  assert.match(app, /useState\(""\)/);
  assert.doesNotMatch(app, /useState\("default"\)|currentProjectId=\{"default"\}/);
});

test("manual project selection recovers readiness and failed startup can retry", () => {
  const selection = app.slice(app.indexOf("const selectProject ="), app.indexOf("useEffect(() =>", app.indexOf("const selectProject =")));
  const retry = app.slice(app.indexOf("const retryProjectRecovery ="), app.indexOf("const reuseFromLibrary ="));
  assert.match(selection, /setCurrentProjectId\(id\)/);
  assert.match(selection, /setProjectReady\(true\)/);
  assert.match(selection, /setProjectRecoveryError\(null\)/);
  assert.match(retry, /recoveryPromise\.current = null/);
  assert.match(retry, /setProjectRecoveryVersion\(\(value\) => value \+ 1\)/);
  assert.match(app, /projectRecoveryError \? [\s\S]*onClick=\{retryProjectRecovery\}[\s\S]*重试/);
});

test("project switches remount ProjectsView so stale listShots responses cannot cross projects", () => {
  assert.match(app, /<ProjectsView key=\{currentProjectId\}/);
  assert.match(app, /recoveryAttempt\.current !== attempt/);
});

test("history reuse accepts only the five runtime generation modes", () => {
  assert.match(app, /new Set<GenerationMode>\(\["t2v", "first_frame", "last_frame", "first_last_frame", "ref2va"\]\)/);
  const sanitizer = app.slice(app.indexOf("const sanitizeReusePreset ="), app.indexOf("async function recoverProject"));
  const reuse = app.slice(app.indexOf("const reuseFromLibrary ="), app.indexOf("const consumeReusePreset ="));
  assert.match(sanitizer, /isStudioGenerationMode\(mode\) \? \{ \.\.\.request, mode \} : request/);
  assert.match(reuse, /setReusePreset\(sanitizeReusePreset\(preset\)\)/);
  assert.match(reuse, /不受支持的生成模式/);
});

test("backend project assets are the refresh and history-reuse source of truth", () => {
  assert.match(studio, /h3Api\.listProjectAssets\(currentProjectId\)/);
  assert.match(studio, /STUDIO_USAGE_METADATA_KEY = "h3_studio_usage"/);
  assert.match(studio, /backendReferences\.map\(\(record\) => assetFromRecord\(record\)\)/);
  assert.match(studio, /reference_position: referencePositions\.get\(id\) \?\? null/);
  assert.match(studio, /record\.id === asset\.id/);
  assert.match(studio, /record\.storage_uri === asset\.storageUri/);
  assert.match(studio, /h3Api\.importLocalAsset\(saved\.path, \{ projectId: currentProjectId, kind \}\)/);
  assert.match(studio, /return assetFromRecord\(record, saved\)/);
  assert.match(studio, /onReuseConsumed\?\.\(\)/);
});

test("asset edits merge before persistence and flush during page reload", () => {
  assert.match(studio, /const pendingAssetPatches = useRef<Map<string, AssetPatch>>/);
  assert.match(studio, /\.\.\.pending,[\s\S]*\.\.\.patch,[\s\S]*metadata: patch\.metadata/);
  assert.match(studio, /window\.addEventListener\("pagehide", handlePageHide\)/);
  assert.match(studio, /flushAllAssetPatches\(true\)/);
  assert.match(studio, /keepalive/);
});
