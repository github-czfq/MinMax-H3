import type { JobRecord, LibraryOutput } from "../types";

const recordValue = (value: unknown): Record<string, unknown> => (
  value && typeof value === "object" && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {}
);

const elapsedNumber = (value: unknown): number | null => (
  typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : null
);

export const libraryOutputElapsedSeconds = (item: LibraryOutput, jobs: JobRecord[]): number | null => {
  const metadataMetrics = recordValue(recordValue(item.metadata).metrics);
  const archivedElapsed = elapsedNumber(metadataMetrics.total_seconds);
  if (archivedElapsed !== null) return archivedElapsed;

  if (!item.job_id) return null;
  const sourceJob = jobs.find((job) => job.id === item.job_id);
  return elapsedNumber(recordValue(sourceJob?.output).elapsed_seconds);
};

export const formatGenerationElapsedCompact = (seconds: number | null): string => {
  if (seconds === null) return "生成耗时未记录";
  const roundedSeconds = Math.round(seconds);
  if (seconds > 0 && roundedSeconds === 0) return "生成 <1秒";

  const hours = Math.floor(roundedSeconds / 3600);
  const minutes = Math.floor((roundedSeconds % 3600) / 60);
  const remainingSeconds = roundedSeconds % 60;
  if (hours) return `生成 ${hours}小时${minutes ? `${minutes}分` : ""}${remainingSeconds ? `${remainingSeconds}秒` : ""}`;
  if (minutes) return `生成 ${minutes}分${remainingSeconds}秒`;
  return `生成 ${remainingSeconds}秒`;
};

export const formatGenerationElapsedPrecise = (seconds: number | null): string => (
  seconds === null ? "未记录" : `${seconds.toFixed(3)} 秒`
);
