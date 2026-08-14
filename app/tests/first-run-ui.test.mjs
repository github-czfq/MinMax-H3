import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const app = readFileSync(new URL("../src/App.tsx", import.meta.url), "utf8");
const api = readFileSync(new URL("../src/lib/api.ts", import.meta.url), "utf8");
const gate = readFileSync(new URL("../src/components/FirstRunGate.tsx", import.meta.url), "utf8");
const styles = readFileSync(new URL("../src/styles.css", import.meta.url), "utf8");
const types = readFileSync(new URL("../src/types.ts", import.meta.url), "utf8");

test("first-run API uses the authenticated release endpoints", () => {
  assert.match(types, /export interface FirstRunStatus/);
  assert.match(api, /firstRun:\s*\(\)\s*=>\s*request<FirstRunStatus>\("\/v1\/first-run"\)/);
  assert.match(api, /acceptFirstRun:[\s\S]*?"\/v1\/first-run\/accept"[\s\S]*?method: "POST"/);
  assert.match(api, /accept_eula: boolean; accept_region: boolean; region: string/);
});

test("App blocks project creation until release acceptance is resolved", () => {
  assert.match(app, /const firstRunReady = firstRunStatus\?\.accepted === true \|\| firstRunStatus\?\.required === false/);
  assert.match(app, /if \(!runtime\.backendState\.service \|\| !firstRunReady\)/);
  assert.match(app, /h3Api\.firstRun\(\)/);
  assert.match(app, /if \(!runtime\.backendState\.service\) \{[\s\S]*?setFirstRunStatus\(null\)/);
  assert.match(app, /setFirstRunStatus\(null\);[\s\S]*?setFirstRunLoading\(true\)/);
  assert.match(app, /runtime\.hasBootstrap && !firstRunReady/);
  assert.match(app, /<FirstRunGate/);
  assert.match(app, /h3Api\.acceptFirstRun\(acceptance\)/);
});

test("the gate requires explicit EULA and applicable-region confirmation", () => {
  assert.match(gate, /useState\(false\)/);
  assert.match(gate, /const \[acceptRegion, setAcceptRegion\] = useState\(false\)/);
  assert.match(gate, /const canAccept = serviceReady && Boolean\(status\) && acceptEula && acceptRegion && !submitting/);
  assert.match(gate, /disabled=\{!canAccept\}/);
  assert.match(gate, /accept_eula: acceptEula, accept_region: acceptRegion, region/);
  assert.match(gate, /中国大陆（CN）/);
  assert.match(gate, /我已阅读并接受个人使用 EULA/);
  assert.match(gate, /我确认当前所在地允许使用相关模型与依赖/);
});

test("the gate communicates local privacy and non-blocking model setup", () => {
  assert.match(gate, /不会写入原始便携包，也不会上传账户、Token 或模型路径/);
  assert.match(gate, /尚未发现模型，可进入工作台后添加目录/);
  assert.match(gate, /optional: true/);
  assert.match(gate, /应用包不包含模型权重/);
  assert.match(gate, /licenses\/EULA\.txt/);
});

test("first-run loading, error, and narrow layouts remain usable", () => {
  assert.match(gate, /role=\{error \? "alert" : "status"\}/);
  assert.match(gate, /if \(waitingForService \|\| !status\)/);
  assert.doesNotMatch(gate, /waitingForService \|\| error \|\| !status/);
  assert.match(gate, /重新检查/);
  assert.match(gate, /正在保存确认/);
  assert.match(styles, /\.first-run-layout\s*\{[\s\S]*?grid-template-columns: minmax\(0, 1fr\) minmax\(390px, 0\.86fr\)/);
  assert.match(styles, /@media \(max-width: 900px\)[\s\S]*?\.first-run-layout[\s\S]*?grid-template-columns: minmax\(0, 1fr\)/);
});
