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

test("external model rows distinguish fixed verification from selectable structural candidates", () => {
  assert.match(types, /candidate_details\?: Array<\{/);
  assert.match(workspace, /artifact\.installation\?\.candidate_details/);
  assert.match(workspace, /statuses\.set\(normalizedModelPath\(installation\.path\), installation\.status\.toLowerCase\(\)\)/);
  assert.match(workspace, /MODEL_ISSUE_STATES\.has\(catalogStatus \?\? ""\) && !customizable/);
  assert.match(workspace, /customizable \? "candidate" : "discovered"/);
  assert.match(workspace, /candidate: "可自定义使用"/);
  assert.doesNotMatch(workspace, /statuses\.set\(modelPath, "unverified"\)/);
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
  assert.match(workspace, /getStudioModelReadiness\(currentMode, currentLora, catalog\.artifacts, currentOverrides\)/);
  assert.match(workspace, /artifact_ids: currentReadiness\.missing/);
  assert.match(workspace, /不会下载未选择的另外两套 LoRA/);
  assert.match(workspace, /固定清单只核对未被自定义路径覆盖的角色/);
  assert.match(workspace, /此处仅显示覆盖全部模式和三套 LoRA 的完整度，不是每次生成必须达到的门槛/);
  assert.match(workspace, /可选完整包总览/);
});

test("project model selectors persist custom main, video VAE, and audio VAE choices", () => {
  assert.match(workspace, /selectableModelsForSlot\(models, libraries, "modelPath", currentMode\)/);
  assert.match(workspace, /selectableModelsForSlot\(models, libraries, "videoVaePath", currentMode\)/);
  assert.match(workspace, /selectableModelsForSlot\(models, libraries, "audioVaePath", currentMode\)/);
  assert.match(workspace, /persistStudioModelSelection\(currentProjectId, next\)/);
  assert.match(workspace, /当前项目模型组合/);
  assert.match(workspace, /自动选择固定模型/);
  assert.match(workspace, /自动选择固定 VAE/);
  assert.match(styles, /\.model-selection__grid\s*\{[\s\S]*?grid-template-columns:\s*repeat\(3, minmax\(0, 1fr\)\)/);
  assert.match(styles, /@media \(max-width: 920px\)[\s\S]*?\.model-selection__grid\s*\{\s*grid-template-columns:\s*minmax\(0, 1fr\)/);
});

test("Kijai W4A8 uses a dedicated unsupported experimental-format state", () => {
  assert.match(workspace, /if \(modelIsW4A8Format\(model\)\) return "experimental"/);
  assert.match(workspace, /modelIsExperimentalCandidate\(model\) \? "实验 · " : ""/);
  assert.match(workspace, /experimental: "实验格式"/);
  assert.match(workspace, /<option value="experimental">实验格式<\/option>/);
  assert.match(workspace, /W4A8 当前直连运行时不支持/);
  assert.match(workspace, /当前直连运行时不支持，已从可选模型列表排除/);
  assert.match(workspace, /可能加载失败或生成黑画面；遇到问题时恢复稳定默认/);
  assert.match(workspace, /resetUnsupportedModelSelections/);
  assert.match(styles, /\.model-table b\.is-experimental/);
});
