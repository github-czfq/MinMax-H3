import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const runtime = readFileSync(new URL("../src/hooks/useH3Runtime.ts", import.meta.url), "utf8");

test("runtime polling follows active and idle queue cadence", () => {
  assert.match(runtime, /ACTIVE_JOB_STATUSES = new Set\(\["queued", "running"\]\)/);
  assert.match(runtime, /ACTIVE_JOB_POLL_INTERVAL_MS = 2_000/);
  assert.match(runtime, /IDLE_JOB_POLL_INTERVAL_MS = 8_000/);
  assert.match(runtime, /jobsRef\.current\.some\(\(job\) => ACTIVE_JOB_STATUSES\.has\(job\.status\)\)/);
  assert.match(runtime, /await refreshJobs\(\);\s*scheduleJobsPoll\(\)/);
  assert.match(runtime, /if \(!document\.hidden\) void refreshJobs\(\)/);
});

test("runtime events reconnect with bounded exponential backoff", () => {
  assert.match(runtime, /EVENT_RECONNECT_BASE_MS = 1_000/);
  assert.match(runtime, /EVENT_RECONNECT_MAX_MS = 30_000/);
  assert.match(runtime, /Math\.min\(EVENT_RECONNECT_BASE_MS \* \(2 \*\* reconnectAttempt\), EVENT_RECONNECT_MAX_MS\)/);
  assert.match(runtime, /h3Api\.subscribeEvents\([\s\S]*?, \(\) => scheduleEventReconnect\(currentConnection\)\)/);
  assert.match(runtime, /reconnectAttempt = 0/);
});

test("runtime recovery owns and cleans every timer and subscription", () => {
  assert.match(runtime, /jobsRefreshingRef\.current/);
  assert.match(runtime, /failedConnection !== connectionVersion/);
  assert.match(runtime, /window\.clearTimeout\(pollTimer\)/);
  assert.match(runtime, /window\.clearTimeout\(reconnectTimer\)/);
  assert.match(runtime, /document\.removeEventListener\("visibilitychange", onVisibility\)/);
  assert.match(runtime, /closeEventSubscription\(\)/);
});
