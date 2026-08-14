import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  formatGenerationElapsedCompact,
  formatGenerationElapsedPrecise,
  libraryOutputElapsedSeconds,
} from "../src/lib/libraryElapsed.ts";

const workspace = readFileSync(new URL("../src/components/WorkspaceViews.tsx", import.meta.url), "utf8");

const output = (overrides = {}) => ({
  id: "output-1",
  job_id: "job-1",
  qa_status: "passed",
  favorite: false,
  rating: 0,
  tags: [],
  metadata: {},
  ...overrides,
});

test("library elapsed time prefers the archived output metric", () => {
  const item = output({ metadata: { metrics: { total_seconds: 397.45 } } });
  const jobs = [{ id: "job-1", status: "completed", output: { elapsed_seconds: 501.25 } }];

  assert.equal(libraryOutputElapsedSeconds(item, jobs), 397.45);
});

test("library elapsed time falls back only to the matching source job", () => {
  const jobs = [
    { id: "another-job", status: "completed", output: { elapsed_seconds: 10.125 } },
    { id: "job-1", status: "completed", output: { elapsed_seconds: 412.678 } },
  ];

  assert.equal(libraryOutputElapsedSeconds(output(), jobs), 412.678);
  assert.equal(libraryOutputElapsedSeconds(output({ job_id: "missing-job" }), jobs), null);
  assert.equal(libraryOutputElapsedSeconds(output({ job_id: null }), jobs), null);
});

test("library elapsed time never substitutes media duration or invalid values", () => {
  const item = output({
    metadata: { metrics: { total_seconds: "10.125" }, duration_seconds: 10.125 },
    duration_seconds: 10.125,
  });

  assert.equal(libraryOutputElapsedSeconds(item, []), null);
  assert.equal(libraryOutputElapsedSeconds(output({ metadata: { metrics: { total_seconds: -1 } } }), []), null);
});

test("library elapsed labels are compact on cards and precise in details", () => {
  assert.equal(formatGenerationElapsedCompact(397.45), "生成 6分37秒");
  assert.equal(formatGenerationElapsedCompact(0.01), "生成 <1秒");
  assert.equal(formatGenerationElapsedCompact(null), "生成耗时未记录");
  assert.equal(formatGenerationElapsedPrecise(397.45), "397.450 秒");
  assert.equal(formatGenerationElapsedPrecise(null), "未记录");
});

test("library cards and details render actual elapsed time separately from media length", () => {
  const library = workspace.slice(workspace.indexOf("export function LibraryView"), workspace.indexOf("function LibraryCardPreview"));

  assert.match(library, /const elapsedSeconds = libraryOutputElapsedSeconds\(item, jobs\)/);
  assert.match(library, /成片 \{durationForFrameCount\(request\?\.frame_count\)\} 秒/);
  assert.match(library, /formatGenerationElapsedCompact\(elapsedSeconds\)/);
  assert.match(library, /label="实际生成总耗时"[^\n]*formatGenerationElapsedPrecise\(selectedElapsedSeconds\)/);
});
