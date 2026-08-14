import fs from "node:fs/promises";
import path from "node:path";
import process from "node:process";

const [action, runId] = process.argv.slice(2);
const RUN_ID_PATTERN = /^[a-f0-9]{32}$/;
const MARKER_NAME = ".h3-pytest-owner.json";
const STABILITY_DELAY_MS = 150;

function kindOf(stat) {
  if (stat.isSymbolicLink()) return "link";
  if (stat.isDirectory()) return "dir";
  if (stat.isFile()) return "file";
  return "other";
}

function identityOf(stat) {
  return { dev: String(stat.dev), ino: String(stat.ino) };
}

function sameIdentity(stat, expected) {
  return String(stat.dev) === String(expected.dev) && String(stat.ino) === String(expected.ino);
}

function normalizedWindowsPath(value) {
  return path.win32.resolve(value).toLowerCase();
}

async function plainDirectoryStat(absolute) {
  const stat = await fs.lstat(absolute, { bigint: true });
  if (kindOf(stat) !== "dir") throw new Error(`Path is not a plain directory: ${absolute}`);
  return stat;
}

async function ensurePlainDirectory(absolute, create = false) {
  try {
    return await plainDirectoryStat(absolute);
  } catch (error) {
    if (error.code !== "ENOENT" || !create) throw error;
    try {
      await fs.mkdir(absolute);
    } catch (mkdirError) {
      if (mkdirError.code !== "EEXIST") throw mkdirError;
    }
    return plainDirectoryStat(absolute);
  }
}

async function assertAbsent(absolute) {
  try {
    await fs.lstat(absolute);
  } catch (error) {
    if (error.code === "ENOENT") return;
    throw error;
  }
  throw new Error(`Path must not already exist: ${absolute}`);
}

function resolveRoots() {
  if (!process.env.LOCALAPPDATA) throw new Error("LOCALAPPDATA is required.");
  if (!RUN_ID_PATTERN.test(runId ?? "")) throw new Error(`Invalid pytest run id: ${runId ?? "<missing>"}`);

  const localAppData = path.win32.resolve(process.env.LOCALAPPDATA);
  const productRoot = path.win32.join(localAppData, "MiniMaxH3");
  const testRoot = path.win32.join(productRoot, "pytest");
  const runRoot = path.win32.join(testRoot, runId);
  const isolatedRoot = path.win32.join(testRoot, `.cleanup-${runId}`);
  if (normalizedWindowsPath(path.win32.dirname(productRoot)) !== normalizedWindowsPath(localAppData)) {
    throw new Error(`Product path escaped LOCALAPPDATA: ${productRoot}`);
  }
  if (normalizedWindowsPath(path.win32.dirname(testRoot)) !== normalizedWindowsPath(productRoot)) {
    throw new Error(`Pytest path escaped its product root: ${testRoot}`);
  }
  for (const candidate of [runRoot, isolatedRoot]) {
    if (normalizedWindowsPath(path.win32.dirname(candidate)) !== normalizedWindowsPath(testRoot)) {
      throw new Error(`Pytest run path escaped its root: ${candidate}`);
    }
  }
  return { localAppData, productRoot, testRoot, runRoot, isolatedRoot };
}

function recordedRoot(absolute, stat) {
  return { path: path.win32.resolve(absolute), ...identityOf(stat) };
}

async function assertRecordedRoot(marker, name, recordedPath, actualPath = recordedPath) {
  const expected = marker.roots?.[name];
  if (
    !expected ||
    typeof expected.path !== "string" ||
    typeof expected.dev !== "string" ||
    typeof expected.ino !== "string" ||
    normalizedWindowsPath(expected.path) !== normalizedWindowsPath(recordedPath)
  ) {
    throw new Error(`Ownership marker has an invalid ${name} identity.`);
  }
  const stat = await plainDirectoryStat(actualPath);
  if (!sameIdentity(stat, expected)) throw new Error(`${name} identity changed: ${actualPath}`);
  return stat;
}

async function readAndVerifyMarker(candidateRoot, roots) {
  const markerPath = path.win32.join(candidateRoot, MARKER_NAME);
  const markerBeforeOpen = await fs.lstat(markerPath, { bigint: true });
  if (kindOf(markerBeforeOpen) !== "file") throw new Error(`Ownership marker is not a plain file: ${markerPath}`);

  const markerHandle = await fs.open(markerPath, "r");
  let markerStat;
  let markerText;
  try {
    markerStat = await markerHandle.stat({ bigint: true });
    if (kindOf(markerStat) !== "file" || !sameIdentity(markerStat, markerBeforeOpen)) {
      throw new Error(`Ownership marker changed while being opened: ${markerPath}`);
    }
    if (markerStat.size > 64n * 1024n) throw new Error(`Ownership marker is unexpectedly large: ${markerPath}`);
    markerText = await markerHandle.readFile({ encoding: "utf8" });
    const markerAfterRead = await markerHandle.stat({ bigint: true });
    if (
      !sameIdentity(markerAfterRead, markerStat) ||
      markerAfterRead.size !== markerStat.size ||
      markerAfterRead.mtimeNs !== markerStat.mtimeNs
    ) {
      throw new Error(`Ownership marker changed while being read: ${markerPath}`);
    }
  } finally {
    await markerHandle.close();
  }
  let marker;
  try {
    marker = JSON.parse(markerText);
  } catch (error) {
    throw new Error(`Ownership marker is not valid JSON: ${markerPath}`, { cause: error });
  }
  if (marker.schema !== 2 || marker.product !== "MiniMaxH3" || marker.runId !== runId) {
    throw new Error(`Ownership marker mismatch: ${markerPath}`);
  }

  await assertRecordedRoot(marker, "productRoot", roots.productRoot);
  await assertRecordedRoot(marker, "testRoot", roots.testRoot);
  await assertRecordedRoot(marker, "runRoot", roots.runRoot, candidateRoot);
  return { marker, markerPath, markerText, markerStat };
}

async function createRun() {
  const roots = resolveRoots();
  await ensurePlainDirectory(roots.localAppData);
  await ensurePlainDirectory(roots.productRoot, true);
  await ensurePlainDirectory(roots.testRoot, true);
  await assertAbsent(roots.isolatedRoot);

  try {
    await fs.mkdir(roots.runRoot);
  } catch (error) {
    if (error.code === "EEXIST") throw new Error(`Pytest run directory already exists: ${roots.runRoot}`);
    throw error;
  }

  const productStat = await plainDirectoryStat(roots.productRoot);
  const testStat = await plainDirectoryStat(roots.testRoot);
  const runStat = await plainDirectoryStat(roots.runRoot);
  const marker = {
    schema: 2,
    product: "MiniMaxH3",
    runId,
    roots: {
      productRoot: recordedRoot(roots.productRoot, productStat),
      testRoot: recordedRoot(roots.testRoot, testStat),
      runRoot: recordedRoot(roots.runRoot, runStat),
    },
  };
  await fs.writeFile(path.win32.join(roots.runRoot, MARKER_NAME), `${JSON.stringify(marker)}\n`, {
    encoding: "utf8",
    flag: "wx",
  });
  await assertRecordedRoot(marker, "productRoot", roots.productRoot);
  await assertRecordedRoot(marker, "testRoot", roots.testRoot);
  await assertRecordedRoot(marker, "runRoot", roots.runRoot);
  console.log(roots.runRoot);
}

async function scanRun(runRoot) {
  const manifest = [];
  const visit = async (absolute, relative, depth) => {
    const stat = await fs.lstat(absolute, { bigint: true });
    const kind = kindOf(stat);
    if (kind === "link") throw new Error(`Refusing to follow reparse point: ${absolute}`);
    if (kind !== "file" && kind !== "dir") throw new Error(`Unsupported entry type: ${absolute}`);
    const item = {
      absolute,
      relative,
      depth,
      kind,
      ...identityOf(stat),
      size: String(stat.size),
      mtimeNs: String(stat.mtimeNs ?? BigInt(Math.trunc(Number(stat.mtimeMs) * 1_000_000))),
    };
    manifest.push(item);
    if (kind === "file") return;

    const entries = await fs.readdir(absolute);
    const afterRead = await plainDirectoryStat(absolute);
    if (!sameIdentity(afterRead, item)) throw new Error(`Directory changed while scanning: ${absolute}`);
    entries.sort((left, right) => left.localeCompare(right, "en"));
    for (const entry of entries) {
      const childRelative = relative ? path.win32.join(relative, entry) : entry;
      await visit(path.win32.join(absolute, entry), childRelative, depth + 1);
      const afterChild = await plainDirectoryStat(absolute);
      if (!sameIdentity(afterChild, item)) throw new Error(`Directory changed while scanning: ${absolute}`);
    }
  };
  await visit(runRoot, "", 0);
  return manifest;
}

function fingerprint(manifest) {
  return JSON.stringify(
    manifest.map(({ relative, kind, dev, ino, size, mtimeNs }) => ({ relative, kind, dev, ino, size, mtimeNs })),
  );
}

async function stableScan(runRoot) {
  const first = await scanRun(runRoot);
  await new Promise((resolve) => setTimeout(resolve, STABILITY_DELAY_MS));
  const second = await scanRun(runRoot);
  if (fingerprint(first) !== fingerprint(second)) {
    throw new Error(`Pytest temporary tree is still changing: ${runRoot}`);
  }
  return second;
}

async function assertManifestEntry(item) {
  const stat = await fs.lstat(item.absolute, { bigint: true });
  const kind = kindOf(stat);
  const mtimeNs = String(stat.mtimeNs ?? BigInt(Math.trunc(Number(stat.mtimeMs) * 1_000_000)));
  if (
    kind !== item.kind ||
    kind === "link" ||
    !sameIdentity(stat, item) ||
    (kind === "file" && (String(stat.size) !== item.size || mtimeNs !== item.mtimeNs))
  ) {
    throw new Error(`Pytest temporary tree changed before deletion: ${item.absolute}`);
  }
}

async function assertAncestorDirectories(item, manifestByRelative) {
  let current = path.win32.dirname(item.relative);
  while (current && current !== ".") {
    const ancestor = manifestByRelative.get(current);
    if (!ancestor || ancestor.kind !== "dir") {
      throw new Error(`Missing directory identity for ${item.absolute}`);
    }
    await assertManifestEntry(ancestor);
    current = path.win32.dirname(current);
  }
  const rootItem = manifestByRelative.get("");
  if (!rootItem || rootItem.kind !== "dir") throw new Error("Missing pytest run-root identity.");
  await assertManifestEntry(rootItem);
}

async function deleteIsolatedRun(isolatedRoot, roots, ownership, manifest) {
  const markerItem = manifest.find((item) => item.relative === MARKER_NAME);
  if (!markerItem || markerItem.kind !== "file") {
    throw new Error(`Ownership marker disappeared during cleanup: ${ownership.markerPath}`);
  }
  const manifestByRelative = new Map(manifest.map((item) => [item.relative, item]));
  const ordered = manifest
    .filter((item) => item.relative !== "" && item.relative !== MARKER_NAME)
    .sort((left, right) => right.depth - left.depth || Number(left.kind === "dir") - Number(right.kind === "dir"));

  for (const item of ordered) {
    await assertAncestorDirectories(item, manifestByRelative);
    await assertManifestEntry(item);
    if (item.kind === "file") await fs.unlink(item.absolute);
    else await fs.rmdir(item.absolute);
  }

  const finalOwnership = await readAndVerifyMarker(isolatedRoot, roots);
  await assertManifestEntry(markerItem);
  for (let attempt = 0; attempt < 2; attempt += 1) {
    await assertRecordedRoot(finalOwnership.marker, "runRoot", roots.runRoot, isolatedRoot);
    await assertManifestEntry(markerItem);
    const remaining = await fs.readdir(isolatedRoot);
    if (remaining.length !== 1 || remaining[0] !== MARKER_NAME) {
      throw new Error(`Unexpected entries appeared before marker deletion: ${isolatedRoot}`);
    }
    if (attempt === 0) await new Promise((resolve) => setTimeout(resolve, STABILITY_DELAY_MS));
  }

  await assertRecordedRoot(finalOwnership.marker, "runRoot", roots.runRoot, isolatedRoot);
  await assertManifestEntry(markerItem);
  await fs.unlink(finalOwnership.markerPath);
  try {
    await assertRecordedRoot(finalOwnership.marker, "runRoot", roots.runRoot, isolatedRoot);
    await fs.rmdir(isolatedRoot);
  } catch (error) {
    let restoreError;
    try {
      await assertRecordedRoot(finalOwnership.marker, "runRoot", roots.runRoot, isolatedRoot);
      await fs.writeFile(finalOwnership.markerPath, finalOwnership.markerText, { encoding: "utf8", flag: "wx" });
    } catch (candidate) {
      restoreError = candidate;
    }
    const suffix = restoreError ? ` Marker restoration also failed: ${restoreError.message}` : " Ownership marker restored.";
    throw new Error(`Could not remove isolated pytest root: ${isolatedRoot}.${suffix}`, { cause: error });
  }
}

async function cleanupRun() {
  const roots = resolveRoots();
  let residualPath;
  try {
    await ensurePlainDirectory(roots.localAppData);
    await ensurePlainDirectory(roots.productRoot);
    await ensurePlainDirectory(roots.testRoot);

    const states = {};
    for (const [name, candidate] of [
      ["run", roots.runRoot],
      ["isolated", roots.isolatedRoot],
    ]) {
      try {
        states[name] = await fs.lstat(candidate, { bigint: true });
      } catch (error) {
        if (error.code !== "ENOENT") throw error;
      }
    }
    if (!states.run && !states.isolated) return;
    if (states.run && states.isolated) {
      residualPath = `${roots.runRoot}; ${roots.isolatedRoot}`;
      throw new Error("Both active and isolated pytest run directories exist; refusing cleanup.");
    }

    let candidateRoot = states.run ? roots.runRoot : roots.isolatedRoot;
    residualPath = candidateRoot;
    await plainDirectoryStat(candidateRoot);
    let ownership = await readAndVerifyMarker(candidateRoot, roots);

    let manifest;
    if (candidateRoot === roots.runRoot) {
      ownership = await readAndVerifyMarker(candidateRoot, roots);
      await assertAbsent(roots.isolatedRoot);
      await fs.rename(roots.runRoot, roots.isolatedRoot);
      candidateRoot = roots.isolatedRoot;
      residualPath = candidateRoot;
      await assertAbsent(roots.runRoot);
      ownership = await readAndVerifyMarker(candidateRoot, roots);
      manifest = await stableScan(candidateRoot);
    } else {
      manifest = await stableScan(candidateRoot);
    }

    await deleteIsolatedRun(candidateRoot, roots, ownership, manifest);
    await assertAbsent(roots.runRoot);
    await assertAbsent(roots.isolatedRoot);
    residualPath = undefined;
  } catch (error) {
    if (error && typeof error === "object" && residualPath) error.residualPath = residualPath;
    throw error;
  }
}

try {
  if (action === "create") await createRun();
  else if (action === "cleanup") await cleanupRun();
  else throw new Error("Usage: node pytest-temp.mjs <create|cleanup> <32-char-run-id>");
} catch (error) {
  console.error(error.stack ?? error.message ?? String(error));
  if (error?.residualPath) console.error(`PYTEST_TEMP_RESIDUAL=${error.residualPath}`);
  process.exitCode = 2;
}
