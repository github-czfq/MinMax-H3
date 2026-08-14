import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const api = readFileSync(new URL("../src/lib/api.ts", import.meta.url), "utf8");
const types = readFileSync(new URL("../src/types.ts", import.meta.url), "utf8");
const workspace = readFileSync(new URL("../src/components/WorkspaceViews.tsx", import.meta.url), "utf8");
const styles = readFileSync(new URL("../src/styles.css", import.meta.url), "utf8");

test("model library API covers persistent roots, scoped scans, and explicit directory scaffolding", () => {
  assert.match(types, /export interface ModelLibrary\s*\{[\s\S]*?read_only: boolean;[\s\S]*?source: ModelLibrarySource;[\s\S]*?model_count: number;[\s\S]*?can_scaffold: boolean;/);
  assert.match(api, /modelLibraries:\s*\(\)\s*=>[\s\S]*?"\/v1\/model-libraries"/);
  assert.match(api, /createModelLibrary:[\s\S]*?method: "POST"/);
  assert.match(api, /updateModelLibrary:[\s\S]*?method: "PATCH"/);
  assert.match(api, /deleteModelLibrary:[\s\S]*?method: "DELETE"/);
  assert.match(api, /scanModelLibrary:[\s\S]*?\/scan`[\s\S]*?hash_mode/);
  assert.match(api, /createModelLibraryDirectories:[\s\S]*?\/directories`/);
});

test("the folder picker is desktop-only and browser mode explains the limitation", () => {
  assert.match(workspace, /const desktopAvailable = isTauri\(\)/);
  assert.match(workspace, /open\(\{ directory: true, multiple: false, title: "选择 ComfyUI models 目录" \}\)/);
  assert.match(workspace, /disabled=\{!serviceReady \|\| !desktopAvailable \|\| Boolean\(libraryAction\)\}/);
  assert.match(workspace, /浏览器模式仅能查看和扫描已配置目录/);
  assert.match(workspace, /不会要求你手动输入绝对路径/);
});

test("external model roots are reused in place and removal never promises to delete weights", () => {
  assert.match(workspace, /直接读取已有 ComfyUI models 目录中的大模型、VAE 与 LoRA，不复制模型权重/);
  assert.match(workspace, /只会删除这条目录配置，不会删除磁盘中的目录或任何模型文件/);
  assert.match(workspace, /磁盘文件保持不变/);
  assert.match(workspace, /if \(!library\.can_remove\)/);
});

test("directory scaffolding is explicit, writable-only, and responsive", () => {
  assert.match(workspace, /if \(!library\.can_scaffold\)/);
  assert.match(workspace, /只创建目录结构，不会复制、移动或下载任何模型权重/);
  assert.match(workspace, /createModelDirectories\(library\)[\s\S]*?补齐目录<\/button>/);
  assert.match(styles, /\.model-library-row\s*\{[\s\S]*?grid-template-columns:\s*minmax\(0, 1fr\) auto/);
  assert.match(styles, /@media \(max-width: 920px\)[\s\S]*?\.model-library-row\s*\{\s*grid-template-columns:\s*minmax\(0, 1fr\)/);
});

test("external model rows use exact catalog candidate status", () => {
  assert.match(types, /candidate_details\?: Array<\{/);
  assert.match(workspace, /artifact\.installation\?\.candidate_details/);
  assert.match(workspace, /statuses\.set\(normalizedModelPath\(installation\.path\), installation\.status\.toLowerCase\(\)\)/);
  assert.match(workspace, /pathWithinModelRoot\(modelPath, root\)[\s\S]*?statuses\.set\(modelPath, "unverified"\)/);
  assert.match(workspace, /MODEL_ISSUE_STATES\.has\(catalogStatus \?\? ""\)/);
});

test("external directories use fast structural scans by default and keep full verification explicit", () => {
  assert.match(workspace, /scanModelLibrary\(created\.id, "quick"\)/);
  assert.match(workspace, /scanModelLibrary = async \(library: ModelLibrary, hash: "quick" \| "sha256" = "quick"\)/);
  assert.match(workspace, /快速扫描模型目录/);
  assert.match(workspace, /快速扫描发现/);
  assert.match(workspace, /scan\("sha256"\)/);
});

test("Models shows current mode and selected LoRA readiness separately from the optional full pack", () => {
  assert.match(workspace, /readStudioDraft\(currentProjectId\)/);
  assert.match(workspace, /getStudioModelReadiness\(currentMode, currentLora, catalog\.artifacts\)/);
  assert.match(workspace, /artifact_ids: currentReadiness\.missing/);
  assert.match(workspace, /不会下载未选择的另外两套 LoRA/);
  assert.match(workspace, /生成门禁只核对当前模式所需 DiT、Qwen、VAE 和当前选中的 LoRA/);
  assert.match(workspace, /此处仅显示覆盖全部模式和三套 LoRA 的完整度，不是每次生成必须达到的门槛/);
  assert.match(workspace, /可选完整包总览/);
});
