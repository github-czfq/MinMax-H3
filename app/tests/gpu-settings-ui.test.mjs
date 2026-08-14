import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const api = readFileSync(new URL("../src/lib/api.ts", import.meta.url), "utf8");
const types = readFileSync(new URL("../src/types.ts", import.meta.url), "utf8");
const workspace = readFileSync(new URL("../src/components/WorkspaceViews.tsx", import.meta.url), "utf8");

test("GPU settings API exposes persisted selection and physical device details", () => {
  assert.match(types, /export interface GpuSettingsDevice\s*\{[\s\S]*?index: number;[\s\S]*?uuid: string;[\s\S]*?memory_total_mib: number;[\s\S]*?memory_free_mib: number;/);
  assert.match(types, /export interface GpuSettings\s*\{[\s\S]*?selector: string;[\s\S]*?selected_device: GpuSettingsDevice \| null;[\s\S]*?restart_required: boolean;[\s\S]*?single_task_policy:/);
  assert.match(api, /gpuSettings:\s*\(\)\s*=>\s*request<GpuSettings>\("\/v1\/settings\/gpu"\)/);
  assert.match(api, /updateGpuSettings:[\s\S]*?"\/v1\/settings\/gpu"[\s\S]*?method: "PUT"/);
});

test("Settings offers automatic, physical index, and UUID GPU selection", () => {
  assert.match(workspace, /h3Api\.gpuSettings\(\)/);
  assert.match(workspace, /h3Api\.updateGpuSettings\(\{ selector: gpuSelector \}\)/);
  assert.match(workspace, /自动选择（优先当前空闲显存）/);
  assert.match(workspace, /<optgroup label="按物理序号选择">/);
  assert.match(workspace, /<optgroup label="按 GPU UUID 选择">/);
  assert.match(workspace, /显存 \{formatGpuMemory\(device\.memory_total_mib\)\} · 当前空闲/);
});

test("Settings explains the one-physical-GPU policy and full restart requirement", () => {
  assert.match(workspace, /每个生成任务只使用一张物理 GPU，不进行跨卡并行/);
  assert.match(workspace, /保存后必须完整退出并重新启动 H3 Studio；仅刷新页面不会切换 GPU/);
  assert.match(workspace, /逻辑设备固定为 \{gpuSettings\.logical_device\}，单任务单卡执行/);
  assert.match(workspace, /gpuSettings\?\.restart_required \? "等待重启"/);
});
