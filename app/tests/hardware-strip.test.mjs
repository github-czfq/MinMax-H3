import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const component = readFileSync(new URL("../src/components/common.tsx", import.meta.url), "utf8");
const styles = readFileSync(new URL("../src/styles.css", import.meta.url), "utf8");

test("hardware strip exposes the extended system metrics", () => {
  for (const label of ["CPU", "GPU", "显存", "系统内存", "温度", "功耗", "风扇", "频率", "磁盘"]) {
    assert.match(component, new RegExp(`>${label}<`));
  }
  assert.match(component, /整台电脑的系统内存占用/);
  assert.match(component, /power_draw_w/);
  assert.match(component, /fan_percent/);
  assert.match(component, /graphics_clock_mhz/);
  assert.match(component, /snapshot\?\.disks\[0\]/);
});

test("hardware strip stays usable when the top bar is narrow", () => {
  assert.match(styles, /\.hardware-strip\s*\{[\s\S]*?overflow-x:\s*auto/);
  assert.match(styles, /@media \(max-width: 1200px\)[\s\S]*?grid-template-columns: minmax\(150px, 1fr\) minmax\(0, 52vw\) minmax\(140px, 1fr\)/);
  assert.doesNotMatch(styles, /\.hardware-strip__temperature\s*\{\s*display:\s*none/);
});

test("Studio reduces hardware monitoring to three primary signals with expandable details", () => {
  assert.match(component, /compact\s*=\s*false/);
  assert.match(component, /<details className="hardware-strip hardware-strip--compact"/);
  assert.match(component, /<small>系统<\/small><strong>\{systemState\}<\/strong>/);
  assert.match(component, /className="hardware-strip__details"/);
  assert.match(styles, /\.hardware-strip--compact\s*\{[\s\S]*?width:\s*min\(100%, 560px\)/);
  assert.match(styles, /\.hardware-strip__details\s*\{[\s\S]*?grid-template-columns:\s*repeat\(4, minmax\(0, 1fr\)\)/);
});
