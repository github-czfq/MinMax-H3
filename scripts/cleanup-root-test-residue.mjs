import { execFile } from "node:child_process";
import { randomUUID } from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);
const EXPECTED_ROOT = path.win32.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const CONFIRMATION = "DELETE_SIX_READABLE_PYTEST_TEMPS_2026-08-12";
const QUARANTINE_PREFIX = ".cleanup-root-test-residue-isolated-";
const DELETE_ALLOWLIST = new Set([
  ".pytest-tmp-final-backend-long-video",
  ".pytest-tmp-final-engine-long-video",
  ".pytest-tmp-long-video-backend",
  ".pytest-tmp-long-video-engine",
  ".pytest-tmp-ui-audit-engine",
  ".pytest-tmp-ui-audit-engine-combined",
]);
const FORCED_RETAIN = new Set([
  ".pytest-tmp-runtime-benchmark",
  ".pytest_cache",
  ".pytest-local",
  ".race-temp",
  ".pnpm-store",
]);
const PROTECTED_SENTINELS = [
  ".git",
  "app",
  "backend",
  "config",
  "data",
  "desktop",
  "dist",
  "engine",
  "packaging",
  "scripts",
];
const RETAIN_ERROR_CODES = new Set(["EPERM", "EACCES", "ENOTEMPTY", "EBUSY"]);
const scriptPath = fileURLToPath(import.meta.url);
const scriptRoot = path.win32.resolve(path.win32.dirname(scriptPath), "..");
const executeRequested = process.argv.includes("--execute");
const confirmation = process.argv.find((argument) => argument.startsWith("--confirm="))?.slice(10);
const report = {
  schema: 1,
  mode: executeRequested ? "execute" : "dry-run",
  startedAt: new Date().toISOString(),
  root: EXPECTED_ROOT,
  confirmationRequired: CONFIRMATION,
  pre: null,
  targets: [],
  forcedRetain: [],
  post: null,
  status: "global-abort",
  errors: [],
};

function samePath(left, right) {
  return path.win32.resolve(left).toLowerCase() === path.win32.resolve(right).toLowerCase();
}

function rootChildPath(name, label) {
  if (!name || /[\\/:]/.test(name)) {
    throw new Error(`${label} is not a single root-level name: ${name}`);
  }
  const absolute = path.win32.resolve(EXPECTED_ROOT, name);
  const rootPrefix = `${EXPECTED_ROOT}\\`.toLowerCase();
  if (
    !samePath(path.win32.dirname(absolute), EXPECTED_ROOT) ||
    path.win32.basename(absolute) !== name ||
    !absolute.toLowerCase().startsWith(rootPrefix)
  ) {
    throw new Error(`${label} failed root containment: ${absolute}`);
  }
  return absolute;
}

function assertAllowedName(name) {
  if (!DELETE_ALLOWLIST.has(name) || /[\\/:]/.test(name)) {
    throw new Error(`Target is not an exact allowlist member: ${name}`);
  }
  return rootChildPath(name, "Target");
}

function createQuarantineName() {
  return `${QUARANTINE_PREFIX}${process.pid}-${randomUUID()}`;
}

function assertQuarantineName(name) {
  const suffix = name.slice(QUARANTINE_PREFIX.length);
  if (
    !name.startsWith(QUARANTINE_PREFIX) ||
    !/^\d+-[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(suffix)
  ) {
    throw new Error(`Invalid controlled quarantine name: ${name}`);
  }
  return rootChildPath(name, "Quarantine");
}

function classifyKind(stat) {
  if (stat.isSymbolicLink()) return "link";
  if (stat.isDirectory()) return "dir";
  if (stat.isFile()) return "file";
  return "other";
}

function statIdentity(stat, kind) {
  const mtimeNs = stat.mtimeNs ?? BigInt(Math.trunc(Number(stat.mtimeMs) * 1_000_000));
  return {
    kind,
    dev: String(stat.dev),
    ino: String(stat.ino),
    size: String(stat.size),
    mtimeNs: String(mtimeNs),
  };
}

function sameIdentity(left, right, includeMetadata = true) {
  return Boolean(
    left &&
      right &&
      left.kind === right.kind &&
      left.dev === right.dev &&
      left.ino === right.ino &&
      (!includeMetadata || (left.size === right.size && left.mtimeNs === right.mtimeNs)),
  );
}

function filesystemError(message, code, details = {}) {
  const error = new Error(message);
  error.code = code;
  Object.assign(error, details);
  return error;
}

async function lstatIdentity(absolute) {
  const stat = await fs.lstat(absolute, { bigint: true });
  const kind = classifyKind(stat);
  const identity = statIdentity(stat, kind);
  if (stat.dev === 0n || stat.ino === 0n) {
    throw filesystemError(`Stable filesystem identity is unavailable: ${absolute}`, "UNSTABLE_FILE_ID", {
      scanPath: absolute,
    });
  }
  return { stat, identity };
}

async function assertDirectoryUnchanged(absolute, expected, scanPath = absolute) {
  let current;
  try {
    current = await lstatIdentity(absolute);
  } catch (error) {
    error.scanPath ??= scanPath;
    throw error;
  }
  if (current.identity.kind === "link") {
    throw filesystemError(`Reparse point found: ${absolute}`, "REPARSE_POINT", { scanPath });
  }
  if (current.identity.kind !== "dir" || !sameIdentity(current.identity, expected, true)) {
    throw filesystemError(`Directory changed during scan: ${absolute}`, "TREE_CHANGED", { scanPath });
  }
}

async function scanTree(targetRoot) {
  const manifest = [];
  const visit = async (absolute, relative, depth) => {
    let stat;
    try {
      stat = await fs.lstat(absolute, { bigint: true });
    } catch (error) {
      error.scanPath = absolute;
      throw error;
    }
    const kind = classifyKind(stat);
    if (kind === "link") {
      const error = new Error(`Reparse point found: ${absolute}`);
      error.code = "REPARSE_POINT";
      error.scanPath = absolute;
      throw error;
    }
    if (kind !== "file" && kind !== "dir") {
      const error = new Error(`Unsupported filesystem entry: ${absolute}`);
      error.code = "UNSUPPORTED_TYPE";
      error.scanPath = absolute;
      throw error;
    }
    if (depth === 0 && kind !== "dir") {
      throw filesystemError(`Cleanup target is not an ordinary directory: ${absolute}`, "TARGET_NOT_DIRECTORY", {
        scanPath: absolute,
      });
    }
    const identity = statIdentity(stat, kind);
    if (stat.dev === 0n || stat.ino === 0n) {
      throw filesystemError(`Stable filesystem identity is unavailable: ${absolute}`, "UNSTABLE_FILE_ID", {
        scanPath: absolute,
      });
    }
    manifest.push({ rel: relative, depth, ...identity });
    if (kind !== "dir") return;

    let entries;
    try {
      entries = await fs.readdir(absolute);
    } catch (error) {
      error.scanPath = absolute;
      throw error;
    }
    await assertDirectoryUnchanged(absolute, identity);
    entries.sort((left, right) => left.localeCompare(right, "en"));
    for (const entry of entries) {
      const childRelative = relative ? path.win32.join(relative, entry) : entry;
      await visit(path.win32.join(absolute, entry), childRelative, depth + 1);
    }
    await assertDirectoryUnchanged(absolute, identity);
  };

  await visit(targetRoot, "", 0);
  manifest.sort((left, right) => left.rel.localeCompare(right.rel, "en"));
  const files = manifest.filter((item) => item.kind === "file");
  return {
    manifest,
    fingerprint: JSON.stringify(manifest),
    bytes: files.reduce((total, item) => total + BigInt(item.size), 0n),
    files: files.length,
    directories: manifest.length - files.length,
  };
}

function assertContainedInTarget(absolute, targetRoot) {
  const normalized = path.win32.resolve(absolute).toLowerCase();
  const target = path.win32.resolve(targetRoot).toLowerCase();
  if (normalized !== target && !normalized.startsWith(`${target}\\`)) {
    throw new Error(`Manifest path escaped target: ${absolute}`);
  }
}

async function deleteManifest(targetRoot, manifest) {
  let removed = 0;
  const byRelative = new Map(manifest.map((item) => [item.rel.toLowerCase(), item]));
  const rootItem = byRelative.get("");
  if (!rootItem || rootItem.kind !== "dir") {
    throw filesystemError("Deletion manifest has no ordinary root directory.", "INVALID_MANIFEST");
  }
  const ordered = [...manifest].sort(
    (left, right) =>
      right.depth - left.depth ||
      Number(left.kind === "dir") - Number(right.kind === "dir") ||
      right.rel.localeCompare(left.rel, "en"),
  );
  for (const item of ordered) {
    const absolute = item.rel ? path.win32.resolve(targetRoot, item.rel) : targetRoot;
    assertContainedInTarget(absolute, targetRoot);
    const parts = item.rel ? item.rel.split("\\") : [];
    let ancestorRelative = "";
    for (let index = 0; index < parts.length; index += 1) {
      const expectedAncestor = byRelative.get(ancestorRelative.toLowerCase());
      if (!expectedAncestor || expectedAncestor.kind !== "dir") {
        throw filesystemError(`Manifest ancestor is missing: ${ancestorRelative}`, "INVALID_MANIFEST", {
          deletePath: absolute,
          removed,
        });
      }
      const ancestorAbsolute = ancestorRelative
        ? path.win32.resolve(targetRoot, ancestorRelative)
        : targetRoot;
      assertContainedInTarget(ancestorAbsolute, targetRoot);
      let ancestor;
      try {
        ancestor = await lstatIdentity(ancestorAbsolute);
      } catch (error) {
        error.deletePath = ancestorAbsolute;
        error.removed = removed;
        throw error;
      }
      if (ancestor.identity.kind === "link") {
        throw filesystemError(`Reparse point appeared during deletion: ${ancestorAbsolute}`, "REPARSE_POINT", {
          deletePath: ancestorAbsolute,
          removed,
        });
      }
      if (
        ancestor.identity.kind !== "dir" ||
        !sameIdentity(ancestor.identity, expectedAncestor, false)
      ) {
        throw filesystemError(`Manifest ancestor changed during deletion: ${ancestorAbsolute}`, "TREE_CHANGED", {
          deletePath: ancestorAbsolute,
          removed,
        });
      }
      ancestorRelative = ancestorRelative
        ? path.win32.join(ancestorRelative, parts[index])
        : parts[index];
    }
    let stat;
    try {
      stat = await fs.lstat(absolute, { bigint: true });
    } catch (error) {
      if (error.code === "ENOENT") {
        throw filesystemError(`Manifest entry disappeared during deletion: ${absolute}`, "TREE_CHANGED", {
          deletePath: absolute,
          removed,
        });
      }
      error.deletePath = absolute;
      error.removed = removed;
      throw error;
    }
    const kind = classifyKind(stat);
    if (kind === "link") {
      const error = new Error(`Reparse point appeared during deletion: ${absolute}`);
      error.code = "REPARSE_POINT";
      error.deletePath = absolute;
      error.removed = removed;
      throw error;
    }
    const identity = statIdentity(stat, kind);
    const identityChanged = !sameIdentity(identity, item, kind === "file");
    if (identityChanged) {
      const error = new Error(`Tree changed during deletion: ${absolute}`);
      error.code = "TREE_CHANGED";
      error.deletePath = absolute;
      error.removed = removed;
      throw error;
    }
    try {
      if (kind === "file") await fs.unlink(absolute);
      else if (kind === "dir") await fs.rmdir(absolute);
      else throw new Error(`Unsupported entry during deletion: ${absolute}`);
      removed += 1;
    } catch (error) {
      error.deletePath = absolute;
      error.removed = removed;
      throw error;
    }
  }
  return removed;
}

async function runRaw(command, args, options = {}) {
  const result = await execFileAsync(command, args, {
    cwd: EXPECTED_ROOT,
    encoding: "utf8",
    windowsHide: true,
    maxBuffer: 16 * 1024 * 1024,
    ...options,
  });
  return result.stdout;
}

async function run(command, args, options = {}) {
  return (await runRaw(command, args, options)).trim();
}

async function powershellJson(script) {
  const output = await run("powershell.exe", [
    "-NoLogo",
    "-NoProfile",
    "-NonInteractive",
    "-Command",
    `$ErrorActionPreference='Stop'; ${script}`,
  ]);
  if (!output) throw new Error("PowerShell returned no JSON output.");
  try {
    return JSON.parse(output);
  } catch (error) {
    throw new Error(`PowerShell returned invalid JSON: ${error.message}`);
  }
}

function normalizeArray(value, label) {
  if (value === null || value === undefined) return [];
  if (Array.isArray(value)) return value;
  if (typeof value === "object") return [value];
  throw new Error(`${label} is not a JSON object or array.`);
}

function parseNullSeparated(output) {
  return output ? output.split("\0").filter(Boolean) : [];
}

async function gitDeleted() {
  return parseNullSeparated(await runRaw("git.exe", ["ls-files", "--deleted", "-z"]));
}

async function gitTracked(pathspecs) {
  const rows = [];
  for (const pathspec of pathspecs) {
    const output = await runRaw("git.exe", ["ls-files", "-z", "--", pathspec]);
    for (const trackedPath of parseNullSeparated(output)) rows.push({ pathspec, trackedPath });
  }
  return rows;
}

async function rootStats() {
  const entries = await fs.readdir(EXPECTED_ROOT, { withFileTypes: true });
  const drive = await powershellJson(
    `$drive=Get-PSDrive -Name '${path.win32.parse(EXPECTED_ROOT).root[0]}'; ` +
      `ConvertTo-Json -InputObject ([pscustomobject]@{freeBytes=[string]$drive.Free}) -Compress`,
  );
  return {
    items: entries.length,
    directories: entries.filter((entry) => entry.isDirectory()).length,
    pytestTempDirectories: entries.filter((entry) => entry.isDirectory() && entry.name.startsWith(".pytest-tmp-")).length,
    freeBytes: String(drive.freeBytes),
  };
}

async function portSnapshot() {
  const rows = await powershellJson(`
    $rows=@(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue |
      Where-Object { $_.LocalPort -in @(8000,1420) } |
      Sort-Object LocalPort |
      ForEach-Object {
        $p=Get-CimInstance Win32_Process -Filter "ProcessId=$($_.OwningProcess)" -ErrorAction SilentlyContinue
        [pscustomobject]@{port=[int]$_.LocalPort;pid=[int]$_.OwningProcess;exe=[string]$p.ExecutablePath;commandLine=[string]$p.CommandLine}
      })
    ConvertTo-Json -InputObject @($rows) -Depth 4 -Compress
  `);
  return normalizeArray(rows, "Port snapshot");
}

function expectedPorts(ports) {
  if (!Array.isArray(ports)) return false;
  const byPort = new Map(ports.map((item) => [Number(item.port), item]));
  const backend = byPort.get(8000);
  const frontend = byPort.get(1420);
  return Boolean(
    backend &&
      frontend &&
      /\\data\\runtime\\python311\\python\.exe$/i.test(backend.exe ?? "") &&
      /(?:run-browser-backend\.py|h3studio_backend)/i.test(backend.commandLine ?? "") &&
      /\\app\\node_modules\\/i.test(frontend.commandLine ?? "") &&
      /vite/i.test(frontend.commandLine ?? ""),
  );
}

async function processSnapshot() {
  const snapshot = await powershellJson(`
    $rows=@(Get-CimInstance Win32_Process | ForEach-Object {
      [pscustomobject]@{pid=[int]$_.ProcessId;ppid=[int]$_.ParentProcessId;name=[string]$_.Name;exe=[string]$_.ExecutablePath;commandLine=[string]$_.CommandLine}
    })
    ConvertTo-Json -InputObject ([pscustomobject]@{queryPid=[int]$PID;rows=@($rows)}) -Depth 5 -Compress
  `);
  if (!snapshot || typeof snapshot !== "object" || Array.isArray(snapshot)) {
    throw new Error("Process snapshot is not a JSON object.");
  }
  return {
    queryPid: Number(snapshot.queryPid),
    rows: normalizeArray(snapshot.rows, "Process snapshot rows"),
  };
}

function activeBlockers(snapshot) {
  const rows = Array.isArray(snapshot.rows) ? snapshot.rows : snapshot.rows ? [snapshot.rows] : [];
  const excluded = new Set([process.pid, Number(snapshot.queryPid)]);
  const patterns = [
    /(?:^|\s)-m\s+pytest(?:\s|$)/i,
    /(?:^|[\\/"'\s])(?:py\.test|pytest)(?:\.exe)?(?=["'\s]|$)/i,
    /(?:import\s+pytest|pytest\.main\s*\()/i,
    /Build-(?:Portable|Installer|ModelPackage)\.ps1/i,
    /Test-(?:ReleaseLayout|InstalledRuntime|PortableRuntime)\.ps1/i,
    /runtime_health\.py/i,
    /pure-external-model-acceptance/i,
    /hash_mode.{0,20}sha256/i,
    /model-librar(?:y|ies).{0,80}scan/i,
    /(?:Invoke-RestMethod|Invoke-WebRequest|curl(?:\.exe)?).{0,240}(?:\/scan|sha256)/i,
    /\/v1\/(?:model|models|model-libraries).{0,160}scan/i,
    /Get-FileHash/i,
    /fsutil(?:\.exe)?\s+file\s+queryfileid/i,
  ];
  return rows.filter((item) => {
    if (excluded.has(Number(item.pid))) return false;
    const processText = `${item.name ?? ""}\n${item.commandLine ?? ""}`;
    return patterns.some((pattern) => pattern.test(processText));
  });
}

async function pathIdentitySnapshot(name, status) {
  const absolute = path.win32.resolve(EXPECTED_ROOT, name);
  assertContainedInTarget(absolute, EXPECTED_ROOT);
  try {
    const { stat, identity } = await lstatIdentity(absolute);
    let realpath = null;
    let realpathError = null;
    try {
      realpath = await fs.realpath(absolute);
    } catch (error) {
      realpathError = error.code ?? error.message;
    }
    let target = null;
    let targetError = null;
    if (stat.isSymbolicLink()) {
      try {
        target = await fs.readlink(absolute);
      } catch (error) {
        targetError = error.code ?? error.message;
      }
    }
    return {
      name,
      exists: true,
      status,
      ...identity,
      realpath,
      realpathError,
      target,
      targetError,
      resolvedTarget: target ? path.win32.resolve(path.win32.dirname(absolute), target) : null,
    };
  } catch (error) {
    if (error.code === "ENOENT") return { name, exists: false, status: "already-absent" };
    return {
      name,
      exists: null,
      status: "snapshot-unavailable",
      error: error.code ?? error.message,
    };
  }
}

async function protectedSnapshot() {
  const rows = [];
  for (const name of PROTECTED_SENTINELS) rows.push(await pathIdentitySnapshot(name, "protected"));
  return rows;
}

const PNPM_JUNCTION_RELATIVE = path.win32.join(
  ".pnpm-store",
  "v11",
  "projects",
  "21c4a174f07f7b3bc399fc336fa0f8a1",
);

async function forcedRetainSnapshot() {
  const rows = [];
  for (const name of FORCED_RETAIN) {
    rows.push(await pathIdentitySnapshot(name, "retained-precheck"));
  }
  rows.push(await pathIdentitySnapshot(PNPM_JUNCTION_RELATIVE, "retained-link"));
  return rows;
}

async function repositoryRootSnapshot() {
  try {
    const { identity } = await lstatIdentity(EXPECTED_ROOT);
    return {
      exists: true,
      ...identity,
      realpath: await fs.realpath(EXPECTED_ROOT),
    };
  } catch (error) {
    return { exists: null, error: error.code ?? error.message };
  }
}

function snapshotRowsMatch(before, after) {
  if (!Array.isArray(before) || !Array.isArray(after) || before.length !== after.length) return false;
  const afterByName = new Map(after.map((item) => [item.name.toLowerCase(), item]));
  return before.every((left) => {
    const right = afterByName.get(left.name.toLowerCase());
    if (!right || left.exists !== right.exists) return false;
    if (left.exists === false) return true;
    if (left.exists !== true || left.error || right.error) return false;
    if (!sameIdentity(left, right, false)) return false;
    if (left.kind === "link") {
      return Boolean(
        left.resolvedTarget &&
          right.resolvedTarget &&
          samePath(left.resolvedTarget, right.resolvedTarget),
      );
    }
    return true;
  });
}

function repositoryRootMatches(before, after) {
  return Boolean(
    before?.exists === true &&
      after?.exists === true &&
      before.kind === "dir" &&
      sameIdentity(before, after, false) &&
      before.realpath &&
      after.realpath &&
      samePath(before.realpath, after.realpath),
  );
}

function protectedSnapshotIsValid(rows) {
  return rows.every((item) => item.exists === true && item.kind === "dir" && !item.error);
}

function forcedRetainSnapshotIsValid(rows) {
  const expectedJunctionTarget = path.win32.join(EXPECTED_ROOT, "app");
  return rows.every((item) => {
    if (item.exists !== true || item.error) return false;
    if (item.name === PNPM_JUNCTION_RELATIVE) {
      return Boolean(
        item.kind === "link" &&
          item.resolvedTarget &&
          samePath(item.resolvedTarget, expectedJunctionTarget),
      );
    }
    return item.kind === "dir";
  });
}

async function controlledQuarantines() {
  const entries = await fs.readdir(EXPECTED_ROOT);
  return entries
    .filter((name) => name.startsWith(QUARANTINE_PREFIX))
    .sort((left, right) => left.localeCompare(right, "en"));
}

async function targetPresenceSnapshot() {
  const rows = [];
  for (const name of DELETE_ALLOWLIST) {
    const absolute = assertAllowedName(name);
    try {
      const stat = await fs.lstat(absolute);
      rows.push({ name, exists: true, kind: classifyKind(stat) });
    } catch (error) {
      rows.push({
        name,
        exists: error.code === "ENOENT" ? false : null,
        error: error.code === "ENOENT" ? undefined : error.code ?? error.message,
      });
    }
  }
  return rows;
}

async function mutationGate(pathspecs, expectedRootIdentity, expectedQuarantineNames = []) {
  const [deleted, tracked, rootIdentity, quarantineNames] = await Promise.all([
    gitDeleted(),
    gitTracked(pathspecs),
    repositoryRootSnapshot(),
    controlledQuarantines(),
  ]);
  if (deleted.length) {
    throw filesystemError("Tracked files are already deleted before cleanup.", "TRACKED_FILES_DELETED", { deleted });
  }
  if (tracked.length) {
    throw filesystemError("An exact cleanup target contains Git-tracked paths.", "TRACKED_TARGET", { tracked });
  }
  if (!repositoryRootMatches(expectedRootIdentity, rootIdentity)) {
    throw filesystemError("Repository root identity changed before cleanup mutation.", "ROOT_CHANGED");
  }
  const expectedQuarantines = expectedQuarantineNames
    .map((name) => {
      assertQuarantineName(name);
      return name;
    })
    .sort((left, right) => left.localeCompare(right, "en"));
  if (JSON.stringify(quarantineNames) !== JSON.stringify(expectedQuarantines)) {
    throw filesystemError("Controlled quarantine paths changed before cleanup mutation.", "QUARANTINE_CHANGED", {
      expectedQuarantines,
      quarantineNames,
    });
  }
  const blockers = activeBlockers(await processSnapshot());
  if (blockers.length) {
    throw filesystemError("Active pytest, model scan, generation, hash, or packaging work blocks cleanup.", "ACTIVE_BLOCKER", {
      blockers,
    });
  }
  return { blockers, deleted, tracked, quarantineNames };
}

async function isolateAndRescan(name, expectedScan) {
  const source = assertAllowedName(name);
  const quarantineName = createQuarantineName();
  const quarantine = assertQuarantineName(quarantineName);
  try {
    await fs.lstat(quarantine);
    throw filesystemError(`Controlled quarantine path already exists: ${quarantine}`, "QUARANTINE_EXISTS", {
      deletePath: quarantine,
    });
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
  }
  const rootItem = expectedScan.manifest.find((item) => item.rel === "");
  if (!rootItem || rootItem.kind !== "dir") {
    throw filesystemError("Validated manifest has no ordinary root directory.", "INVALID_MANIFEST", {
      deletePath: source,
    });
  }
  let isolated = false;
  try {
    await fs.rename(source, quarantine);
    isolated = true;
    try {
      await fs.lstat(source);
      throw filesystemError(`Original target path reappeared after isolation: ${source}`, "SOURCE_REAPPEARED", {
        deletePath: source,
      });
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
    }
    const quarantinedRoot = await lstatIdentity(quarantine);
    if (quarantinedRoot.identity.kind !== "dir" || !sameIdentity(quarantinedRoot.identity, rootItem, false)) {
      throw filesystemError(`Isolated root identity does not match the validated target: ${quarantine}`, "TREE_CHANGED", {
        deletePath: quarantine,
      });
    }
    const isolatedScan = await scanTree(quarantine);
    if (isolatedScan.fingerprint !== expectedScan.fingerprint) {
      throw filesystemError(`Isolated tree does not match the validated manifest: ${quarantine}`, "TREE_CHANGED", {
        deletePath: quarantine,
      });
    }
    return { quarantineName, quarantine, scan: isolatedScan };
  } catch (error) {
    if (isolated) {
      error.isolated = true;
      error.quarantineName = quarantineName;
      error.quarantinePath = quarantine;
    }
    throw error;
  }
}

function statusForFailure(error, isolated) {
  const removed = Number(error.removed ?? 0);
  if (removed > 0) return "failed-partial";
  const prefix = isolated ? "retained-isolated-" : "retained-";
  if (RETAIN_ERROR_CODES.has(error.code)) return `${prefix}acl`;
  if (error.code === "REPARSE_POINT") return `${prefix}link`;
  if (["TREE_CHANGED", "SOURCE_REAPPEARED", "ROOT_CHANGED", "QUARANTINE_CHANGED"].includes(error.code)) {
    return `${prefix}active`;
  }
  if (["ACTIVE_BLOCKER", "TRACKED_FILES_DELETED", "TRACKED_TARGET"].includes(error.code)) {
    return `${prefix}blocked`;
  }
  return `${prefix}precheck`;
}

function samePortSnapshot(left, right) {
  return JSON.stringify(left) === JSON.stringify(right);
}

async function main() {
  if (!samePath(scriptRoot, EXPECTED_ROOT)) {
    throw new Error(`Script is not running from the expected repository: ${scriptRoot}`);
  }
  const gitRoot = await run("git.exe", ["rev-parse", "--show-toplevel"]);
  if (!samePath(gitRoot, EXPECTED_ROOT)) {
    throw new Error(`Git root mismatch: ${gitRoot}`);
  }
  if (executeRequested && confirmation !== CONFIRMATION) {
    throw new Error("Execution confirmation is missing or incorrect.");
  }

  const [stats, ports, processes, deleted, trackedTargets, protectedPaths, forcedRetain, rootIdentity, quarantines] = await Promise.all([
    rootStats(),
    portSnapshot(),
    processSnapshot(),
    gitDeleted(),
    gitTracked([...DELETE_ALLOWLIST]),
    protectedSnapshot(),
    forcedRetainSnapshot(),
    repositoryRootSnapshot(),
    controlledQuarantines(),
  ]);
  const blockers = activeBlockers(processes);
  report.pre = {
    capturedAt: new Date().toISOString(),
    stats,
    ports,
    blockers,
    gitDeleted: deleted,
    gitTrackedTargets: trackedTargets,
    protectedPaths,
    rootIdentity,
    controlledQuarantines: quarantines,
  };
  report.forcedRetain = forcedRetain;

  const scans = new Map();
  for (const name of DELETE_ALLOWLIST) {
    const absolute = assertAllowedName(name);
    try {
      const first = await scanTree(absolute);
      scans.set(name, first);
      report.targets.push({
        name,
        status: "validated-first-scan",
        bytes: String(first.bytes),
        files: first.files,
        directories: first.directories,
      });
    } catch (error) {
      report.targets.push({
        name,
        status: error.code === "ENOENT" ? "already-absent" : "retained-precheck",
        error: error.code ?? error.message,
        path: error.scanPath,
      });
    }
  }

  await new Promise((resolve) => setTimeout(resolve, 1500));
  for (const target of report.targets) {
    if (target.status !== "validated-first-scan") continue;
    const absolute = assertAllowedName(target.name);
    try {
      const second = await scanTree(absolute);
      const first = scans.get(target.name);
      if (first.fingerprint !== second.fingerprint) {
        target.status = "retained-active";
        target.error = "TREE_CHANGED_BETWEEN_SCANS";
        continue;
      }
      target.status = executeRequested ? "validated-for-delete" : "dry-run-ready";
    } catch (error) {
      target.status = error.code === "ENOENT" ? "already-absent" : "retained-precheck";
      target.error = error.code ?? error.message;
      target.path = error.scanPath;
    }
  }

  if (!executeRequested) {
    const dryRunBlocked =
      blockers.length > 0 ||
      deleted.length > 0 ||
      trackedTargets.length > 0 ||
      !expectedPorts(ports) ||
      !repositoryRootMatches(rootIdentity, rootIdentity) ||
      !protectedSnapshotIsValid(protectedPaths) ||
      !forcedRetainSnapshotIsValid(forcedRetain) ||
      quarantines.length > 0 ||
      report.targets.some((target) => !["dry-run-ready", "already-absent"].includes(target.status));
    report.status = dryRunBlocked ? "dry-run-blocked" : "dry-run-complete";
  } else {
    const [immediatePorts, immediateProtected, immediateForcedRetain] = await Promise.all([
      portSnapshot(),
      protectedSnapshot(),
      forcedRetainSnapshot(),
    ]);
    if (!expectedPorts(immediatePorts) || !samePortSnapshot(ports, immediatePorts)) {
      throw new Error("Ports 8000 and 1420 are not stable on the expected development runtimes.");
    }
    if (blockers.length) {
      throw new Error("Active pytest, model scan, generation, hash, or packaging work blocks cleanup.");
    }
    if (deleted.length) throw new Error("Tracked files are already deleted before cleanup.");
    if (
      !repositoryRootMatches(rootIdentity, await repositoryRootSnapshot()) ||
      !protectedSnapshotIsValid(protectedPaths) ||
      !forcedRetainSnapshotIsValid(forcedRetain) ||
      !snapshotRowsMatch(protectedPaths, immediateProtected) ||
      !snapshotRowsMatch(forcedRetain, immediateForcedRetain)
    ) {
      throw new Error("A protected or forced-retain repository identity is invalid or changed.");
    }
    if (quarantines.length) {
      throw new Error("A controlled quarantine path already exists; manual review is required before cleanup.");
    }
    if (
      report.targets.some((target) => !["validated-for-delete", "already-absent"].includes(target.status))
    ) {
      throw new Error("Not every exact cleanup target passed validation; no cleanup mutation was attempted.");
    }
    await mutationGate([...DELETE_ALLOWLIST], rootIdentity);

    for (const target of report.targets) {
      if (target.status !== "validated-for-delete") continue;
      let isolated = null;
      try {
        await mutationGate([target.name], rootIdentity, []);
        isolated = await isolateAndRescan(target.name, scans.get(target.name));
        target.quarantineName = isolated.quarantineName;
        target.status = "isolated-validated";
        await mutationGate([target.name, isolated.quarantineName], rootIdentity, [isolated.quarantineName]);
        target.removedEntries = await deleteManifest(isolated.quarantine, isolated.scan.manifest);
        target.status = "deleted";
      } catch (error) {
        const wasIsolated = Boolean(isolated || error.isolated);
        target.status = statusForFailure(error, wasIsolated);
        target.error = error.code ?? error.message;
        target.path = error.deletePath ?? error.scanPath;
        target.removedEntries = Number(error.removed ?? 0);
        target.quarantineName = isolated?.quarantineName ?? error.quarantineName;
        if (error.blockers) target.blockers = error.blockers;
        if (error.deleted) target.gitDeleted = error.deleted;
        if (error.tracked) target.gitTracked = error.tracked;
        if (error.quarantineNames) target.controlledQuarantines = error.quarantineNames;
        break;
      }
    }
    report.status = "cleanup-needs-review";
  }

  const [postStats, postPorts, postDeleted, postProtected, postForcedRetain, postRootIdentity, postTargets, postQuarantines] =
    await Promise.all([
    rootStats(),
    portSnapshot(),
    gitDeleted(),
    protectedSnapshot(),
    forcedRetainSnapshot(),
    repositoryRootSnapshot(),
    targetPresenceSnapshot(),
    controlledQuarantines(),
  ]);
  let finalPostDeleted = postDeleted;
  let finalPostTargets = postTargets;
  let finalPostQuarantines = postQuarantines;
  if (executeRequested) {
    finalPostDeleted = await gitDeleted();
    [finalPostTargets, finalPostQuarantines] = await Promise.all([
      targetPresenceSnapshot(),
      controlledQuarantines(),
    ]);
  }
  report.post = {
    capturedAt: new Date().toISOString(),
    stats: postStats,
    ports: postPorts,
    gitDeleted: finalPostDeleted,
    protectedPaths: postProtected,
    forcedRetain: postForcedRetain,
    rootIdentity: postRootIdentity,
    targets: finalPostTargets,
    controlledQuarantines: finalPostQuarantines,
  };
  if (executeRequested) {
    const terminalTargetStatus = report.targets.every((item) =>
      ["deleted", "already-absent"].includes(item.status),
    );
    const targetsAbsent = finalPostTargets.every((item) => item.exists === false);
    const noQuarantines = finalPostQuarantines.length === 0;
    const postInvariantFailure =
      !samePortSnapshot(ports, postPorts) ||
      finalPostDeleted.length > 0 ||
      !repositoryRootMatches(rootIdentity, postRootIdentity) ||
      !snapshotRowsMatch(protectedPaths, postProtected) ||
      !snapshotRowsMatch(forcedRetain, postForcedRetain) ||
      !terminalTargetStatus ||
      !targetsAbsent ||
      !noQuarantines;
    if (postInvariantFailure) {
      report.status = "cleanup-needs-review";
      report.errors.push("Post-cleanup invariant failed; cleanup result needs manual review.");
      process.exitCode = 2;
    } else {
      report.status = "cleanup-complete";
      process.exitCode = 0;
    }
  }
}

try {
  await main();
} catch (error) {
  report.errors.push(error.stack ?? error.message ?? String(error));
  report.status = "global-abort";
  process.exitCode = 2;
} finally {
  report.finishedAt = new Date().toISOString();
  console.log(JSON.stringify(report, null, 2));
}
