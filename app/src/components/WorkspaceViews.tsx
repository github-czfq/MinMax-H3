import {
  Archive,
  ArrowLeft,
  ArrowRight,
  Check,
  ChevronRight,
  CircleAlert,
  Clock3,
  Copy,
  Cpu,
  Database,
  Download,
  ExternalLink,
  FileArchive,
  Film,
  FlaskConical,
  Folder,
  FolderOpen,
  Grid2X2,
  HardDrive,
  Heart,
  Import,
  List,
  LoaderCircle,
  Plus,
  RefreshCw,
  Save,
  Search,
  Settings2,
  ShieldCheck,
  Star,
  Trash2,
  Wrench,
  X,
} from "lucide-react";
import { isTauri } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { type ChangeEvent, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { h3Api } from "../lib/api";
import {
  formatGenerationElapsedCompact,
  formatGenerationElapsedPrecise,
  libraryOutputElapsedSeconds,
} from "../lib/libraryElapsed";
import {
  MODEL_ISSUE_STATES,
  modelCanBeCustomized,
  modelIsExperimentalCandidate,
  modelIsW4A8Format,
  modelNeedsAttention,
  normalizedModelPath,
  selectableModelsForSlot,
  selectedModelIsValid,
} from "../lib/modelSelection";
import { getStudioModelReadiness, READY_MODEL_INSTALLATION_STATUSES } from "../lib/modelReadiness";
import { durationForFrameCount, modeLabel, OFFICIAL_PROMPT_COMMIT } from "../lib/product";
import {
  defaultStudioLoraForMode,
  persistStudioModelSelection,
  readStudioDraft,
  studioModelSelectionFromDraft,
  STUDIO_LORA_OPTIONS,
  type StudioModelSelection,
} from "../lib/studioPolicy";
import type {
  DirectorSettings,
  GenerationMode,
  GpuSettings,
  JobRecord,
  LibraryOutput,
  ModelLibrary,
  ModelRecord,
  ModelCatalogResponse,
  ModelDownloadRecord,
  ProjectRecord,
  QaStatus,
  RunningHubSettings,
  Shot,
  StorageStatus,
} from "../types";
import { asRecord, formatBytes, IconButton, PageHeading } from "./common";

const STUDIO_DEFAULT_MODEL_PACK_ID = "h3-all-modes";
const DEFAULT_STUDIO_MODE: GenerationMode = "ref2va";
import type { StudioReusePreset } from "./StudioView";

const arrayPayload = <T,>(payload: { items: T[] } | T[]): T[] => Array.isArray(payload) ? payload : payload.items;
type BackupSummary = { id: string; path?: string; size_bytes?: number; created_at?: string; modified_ns?: number };

const formatDateTime = (value: string | null | undefined) => {
  if (!value) return "时间未知";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "时间未知" : date.toLocaleString("zh-CN", { hour12: false });
};

const formatCompactDateTime = (value: string | null | undefined) => {
  if (!value) return "时间未知";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "时间未知" : date.toLocaleString("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
};

const storageModeLabel = (mode: StorageStatus["mode"]) => ({
  development: "开发模式",
  installed: "安装模式",
  portable: "便携模式",
}[String(mode ?? "")] ?? "本地模式");

const childStoragePath = (root: string | undefined, name: string) => {
  if (!root) return undefined;
  const separator = root.includes("\\") ? "\\" : "/";
  return `${root.replace(/[\\/]+$/, "")}${separator}${name}`;
};

const firstFiniteNumber = (...values: Array<number | undefined>) => values.find((value) => Number.isFinite(value));
const formatStorageBytes = (value: number | undefined) => value == null ? "暂不可用" : formatBytes(value);
const formatGpuMemory = (value: number | null | undefined) => Number.isFinite(value)
  ? formatBytes(Number(value) * 1024 * 1024)
  : "未知";

const backupDateValue = (backup: BackupSummary | undefined) => {
  if (!backup) return undefined;
  if (backup.created_at) return backup.created_at;
  if (typeof backup.modified_ns === "number" && Number.isFinite(backup.modified_ns)) {
    return new Date(Math.floor(backup.modified_ns / 1_000_000)).toISOString();
  }
  return undefined;
};

export function ProjectsView({ serviceReady, currentProjectId, onSelectProject, onNotice }: {
  serviceReady: boolean;
  currentProjectId: string;
  onSelectProject: (id: string, name?: string) => void;
  onNotice: (message: string) => void;
}) {
  const [projects, setProjects] = useState<ProjectRecord[]>([]);
  const [shots, setShots] = useState<Shot[]>([]);
  const [name, setName] = useState("");
  const [loading, setLoading] = useState(false);
  const [hasLoaded, setHasLoaded] = useState(false);
  const importInput = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async () => {
    if (!serviceReady) return;
    setLoading(true);
    try {
      const next = arrayPayload(await h3Api.listProjects());
      setProjects(next);
      const current = next.find((project) => project.id === currentProjectId);
      if (current) onSelectProject(current.id, current.name);
      else if (next.length) onSelectProject(next[0].id, next[0].name);
    } catch (error) {
      setProjects([]);
      onNotice(error instanceof Error ? `项目读取失败：${error.message}` : "项目读取失败");
    } finally {
      setLoading(false);
      setHasLoaded(true);
    }
  }, [currentProjectId, onNotice, onSelectProject, serviceReady]);

  useEffect(() => { void refresh(); }, [refresh]);
  useEffect(() => {
    if (!serviceReady || !currentProjectId) return;
    let disposed = false;
    void h3Api.listShots(currentProjectId).then((result) => {
      if (!disposed) setShots(arrayPayload(result));
    }).catch(() => {
      if (!disposed) setShots(projects.find((item) => item.id === currentProjectId)?.shots ?? []);
    });
    return () => { disposed = true; };
  }, [currentProjectId, projects, serviceReady]);

  const createProject = async () => {
    const projectName = name.trim() || `未命名项目 ${projects.length + 1}`;
    if (!serviceReady) return onNotice("本地服务连接后才能创建项目");
    try {
      const created = await h3Api.createProject({ name: projectName, description: "" });
      setProjects((current) => [created, ...current]);
      onSelectProject(created.id, created.name);
      setName("");
      onNotice("项目已创建");
    } catch (error) {
      onNotice(error instanceof Error ? `项目创建失败：${error.message}` : "项目创建失败");
    }
  };

  const addShot = async () => {
    const payload: Partial<Shot> = { title: `镜头 ${shots.length + 1}`, prompt: "", mode: "t2v", duration: 5, status: "draft", seed: -1, position: shots.length };
    try {
      const created = await h3Api.createShot(currentProjectId, payload);
      setShots((current) => [...current, created]);
    } catch (error) {
      onNotice(error instanceof Error ? error.message : "分镜创建失败");
    }
  };

  const removeProject = async (project: ProjectRecord) => {
    if (!window.confirm(`删除项目“${project.name}”？项目媒体不会被自动永久删除。`)) return;
    try {
      await h3Api.deleteProject(project.id);
      let next = projects.filter((item) => item.id !== project.id);
      if (!next.length) next = [await h3Api.createProject({ name: "默认项目", description: "H3 Studio 自动创建的本地项目" })];
      setProjects(next);
      if (currentProjectId === project.id) onSelectProject(next[0].id, next[0].name);
      onNotice("项目已删除");
    } catch (error) {
      onNotice(error instanceof Error ? error.message : "项目删除失败");
    }
  };

  const importProject = async (file: File) => {
    try {
      const imported = await h3Api.importProject(file);
      setProjects((current) => [imported, ...current]);
      onSelectProject(imported.id, imported.name);
      onNotice("项目包导入完成");
    } catch (error) {
      onNotice(error instanceof Error ? error.message : "项目包导入失败");
    }
  };

  return (
    <main className="workspace-view">
      <PageHeading eyebrow="PROJECTS" title="项目" description="组织分镜、素材和可迁移的生成记录" actions={<><button className="text-button" type="button" onClick={() => importInput.current?.click()}><Import size={15} />导入 .h3proj</button><button className="text-button" type="button" onClick={() => { void refresh(); }}>{loading ? <LoaderCircle className="spin" size={15} /> : <RefreshCw size={15} />}刷新</button></>} />
      <div className="project-layout">
        <section className="project-list-panel" aria-busy={loading}>
          <div className="inline-create"><input value={name} placeholder="新项目名称" onChange={(event) => setName(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter") void createProject(); }} /><IconButton label="创建项目" tone="accent" onClick={() => { void createProject(); }}><Plus size={16} /></IconButton></div>
          {loading && !hasLoaded ? (
            <div className="empty-state compact" role="status"><LoaderCircle className="spin" size={18} /><span>正在读取项目</span></div>
          ) : !serviceReady ? (
            <div className="empty-state compact" role="status"><CircleAlert size={18} /><span>本地服务连接后显示项目</span></div>
          ) : projects.length ? (
            <div className="project-list" aria-label="项目列表">{projects.map((project) => {
              const selected = project.id === currentProjectId;
              const ProjectIcon = selected ? FolderOpen : Folder;
              return <button key={project.id} type="button" className={selected ? "is-active" : ""} aria-current={selected ? "page" : undefined} aria-label={`${selected ? "当前项目" : "进入项目"}：${project.name}`} onClick={() => onSelectProject(project.id, project.name)}><ProjectIcon size={18} /><span><strong>{project.name}</strong><small>{project.description || "暂无项目说明"}</small></span>{selected ? <Check size={16} aria-hidden="true" /> : <ChevronRight size={16} aria-hidden="true" />}</button>;
            })}</div>
          ) : (
            <div className="empty-state"><Folder size={24} /><span>还没有项目</span><small>在上方输入名称后创建第一个项目</small></div>
          )}
        </section>
        <section className="project-detail">
          {(() => {
            if (loading && !hasLoaded) return <div className="empty-state"><LoaderCircle className="spin" size={24} /><span>正在准备项目详情</span></div>;
            if (!serviceReady) return <div className="empty-state"><CircleAlert size={24} /><span>项目详情暂不可用</span><small>等待本地服务恢复连接</small></div>;
            const project = projects.find((item) => item.id === currentProjectId) ?? projects[0];
            if (!project) return <div className="empty-state"><Folder size={28} /><span>创建第一个项目开始工作</span></div>;
            return <><div className="project-detail__head"><div><small>当前项目</small><h2>{project.name}</h2><p>{project.description || "使用分镜管理同一支影片的镜头、提示词与输出。"}</p></div><div><a className="text-button" href={h3Api.exportProjectUrl(project.id)} download={`${project.name}.h3proj`}><Download size={15} />导出项目包</a><IconButton label="删除项目" tone="danger" onClick={() => { void removeProject(project); }}><Trash2 size={15} /></IconButton></div></div><div className="subsection-heading"><div><Film size={17} /><span><strong>分镜列表</strong><small>{shots.length} 个镜头</small></span></div><button className="text-button" type="button" onClick={() => { void addShot(); }}><Plus size={15} />添加镜头</button></div>{shots.length ? <div className="shot-list">{shots.map((shot, index) => <article key={shot.id}><span>{String(index + 1).padStart(2, "0")}</span><div><strong>{shot.title}</strong><small>{modeLabel((shot.mode ?? "t2v") as GenerationMode)} · {shot.duration} 秒 · 种子 {shot.seed}</small><p>{shot.prompt || "尚未填写提示词"}</p></div><b className={`status-label is-${shot.status}`}>{shot.status}</b></article>)}</div> : <div className="empty-state"><Film size={24} /><span>这个项目还没有分镜</span></div>}</>;
          })()}
        </section>
      </div>
      <input ref={importInput} type="file" accept=".h3proj,.zip" hidden onChange={(event: ChangeEvent<HTMLInputElement>) => { const file = event.target.files?.[0]; if (file) void importProject(file); event.target.value = ""; }} />
    </main>
  );
}

type LibraryMeta = Record<string, { favorite?: boolean; rating?: number; tags?: string[]; hidden?: boolean }>;
type LibrarySort = "newest" | "oldest" | "rating";
type LibraryLayout = "grid" | "compact";

const LIBRARY_QA_STATUSES = new Set(["passed", "warning", "failed", "pending"]);

const outputQaStatus = (item: LibraryOutput): "passed" | "warning" | "failed" | "pending" => {
  const metadata = asRecord(item.metadata);
  const metrics = asRecord(metadata.metrics);
  for (const candidate of [item.qa_status, metadata.qa_status, metrics.qa_status]) {
    const normalized = String(candidate ?? "").toLowerCase();
    if (LIBRARY_QA_STATUSES.has(normalized)) return normalized as "passed" | "warning" | "failed" | "pending";
  }
  return "pending";
};

const outputCreatedAt = (item: LibraryOutput) => {
  const value = Date.parse(item.created_at ?? "");
  return Number.isFinite(value) ? value : 0;
};

const outputRequestSnapshot = (item: LibraryOutput): JobRecord["request"] => {
  if (item.request && Object.keys(item.request).length) return item.request;
  const metadataRequest = asRecord(item.metadata.request);
  return Object.keys(metadataRequest).length ? metadataRequest as JobRecord["request"] : undefined;
};

const outputShortId = (item: LibraryOutput) => (item.job_id ?? item.id).slice(0, 8);

const GENERATION_VALUE_LABELS: Record<string, Record<string, string>> = {
  sampling_preset: {
    standard: "标准采样",
    turbo_quality: "Turbo 质量",
    turbo_fast: "Turbo 极速",
  },
  turbo_lora_variant: {
    auto: "自动选择",
    ckpt500: "Turbo ckpt500",
    ckpt850_ema: "Turbo EMA ckpt850",
    lightx2v_rank21: "LightX2V FL rank-21",
    lightx2v_ref_rank20: "LightX2V Ref rank-20",
  },
  performance_profile: {
    stable: "稳定",
    balanced: "均衡",
    turbo: "高性能",
  },
  attention_mode: {
    auto: "自动",
    sdpa: "SDPA",
    sage2: "SageAttention 2",
  },
  acceleration_mode: {
    native: "原生运行时",
    comfyui_compat: "ComfyUI 兼容",
  },
  delivery_preset: {
    auto: "跟随内部分辨率",
    "720p_cover": "720p 覆盖交付",
  },
};

const generationValueLabel = (field: string, value: unknown, fallback = "未记录") => {
  if (value === undefined || value === null || value === "") return fallback;
  return GENERATION_VALUE_LABELS[field]?.[String(value)] ?? String(value);
};

const assetKindLabel = (kind: string | undefined) => kind === "picture" ? "图片" : kind === "video" ? "视频" : kind === "audio" ? "音频" : "素材";

function PreviewFact({ label, children, wide = false, mono = false }: { label: string; children: ReactNode; wide?: boolean; mono?: boolean }) {
  return <div className={wide ? "is-wide" : undefined}><dt>{label}</dt><dd className={mono ? "is-mono" : undefined}>{children}</dd></div>;
}

export function LibraryView({ serviceReady, jobs, onReuse, onNotice }: {
  serviceReady: boolean;
  jobs: JobRecord[];
  onReuse: (preset: StudioReusePreset) => void;
  onNotice: (message: string) => void;
}) {
  const [items, setItems] = useState<LibraryOutput[]>([]);
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<"all" | GenerationMode>("all");
  const [qa, setQa] = useState("all");
  const [favoritesOnly, setFavoritesOnly] = useState(false);
  const [sort, setSort] = useState<LibrarySort>("newest");
  const [layout, setLayout] = useState<LibraryLayout>("grid");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [deleteItem, setDeleteItem] = useState<LibraryOutput | null>(null);
  const [loading, setLoading] = useState(false);
  const [previewFailed, setPreviewFailed] = useState(false);
  const [previewAttempt, setPreviewAttempt] = useState(0);
  const previewDialog = useRef<HTMLElement>(null);
  const previewReturnFocus = useRef<HTMLElement | null>(null);

  const fallbackItems = useCallback(() => {
    const metadata = JSON.parse(localStorage.getItem("h3-library-meta-v1") ?? "{}") as LibraryMeta;
    return jobs.filter((job) => job.status === "completed" && job.output?.generated_files?.some((path) => path.toLowerCase().endsWith(".mp4"))).map((job) => ({
      id: job.id,
      job_id: job.id,
      project_id: job.request?.project_id,
      shot_id: job.request?.shot_id,
      path: job.output?.generated_files?.find((path) => path.toLowerCase().endsWith(".mp4")),
      qa_status: String(asRecord(job.output?.metrics).qa_status ?? "unknown") as QaStatus,
      favorite: metadata[job.id]?.favorite ?? false,
      rating: metadata[job.id]?.rating ?? 0,
      tags: metadata[job.id]?.tags ?? [],
      metadata: {},
      created_at: job.created_at,
      request: job.request,
    } satisfies LibraryOutput)).filter((item) => !metadata[item.id]?.hidden);
  }, [jobs]);

  const refresh = useCallback(async () => {
    if (!serviceReady) {
      setItems(fallbackItems());
      return;
    }
    setLoading(true);
    try {
      const result = await h3Api.listLibrary({ q: query, favorite: favoritesOnly || undefined, qaStatus: qa === "all" ? undefined : qa, limit: 200 });
      setItems(arrayPayload(result));
    } catch {
      setItems(fallbackItems());
    } finally {
      setLoading(false);
    }
  }, [fallbackItems, favoritesOnly, qa, query, serviceReady]);

  useEffect(() => { const timer = window.setTimeout(() => { void refresh(); }, 180); return () => window.clearTimeout(timer); }, [refresh]);

  const requestFor = useCallback((item: LibraryOutput) => (
    outputRequestSnapshot(item)
    ?? (item.job_id ? jobs.find((job) => job.id === item.job_id)?.request : undefined)
  ), [jobs]);
  const videoUrl = (item: LibraryOutput) => h3Api.libraryOutputMediaUrl(item.id);
  const titleFor = useCallback((item: LibraryOutput) => {
    const request = requestFor(item);
    const explicitTitle = String(item.metadata.title ?? "").trim();
    const prompt = request?.prompt?.trim() ?? "";
    const titleIsPromptExcerpt = Boolean(explicitTitle && prompt && (prompt.startsWith(explicitTitle) || explicitTitle.startsWith(prompt.slice(0, Math.min(48, prompt.length)))));
    if (explicitTitle && !titleIsPromptExcerpt) return explicitTitle;
    const modeName = request?.mode ? modeLabel(request.mode) : "历史视频";
    const size = request?.width && request?.height ? `${request.width}×${request.height}` : "规格未知";
    return `${modeName} · ${size} · ${formatCompactDateTime(item.created_at)} · ${outputShortId(item)}`;
  }, [requestFor]);

  const visible = useMemo(() => items.filter((item) => {
    const request = requestFor(item);
    if (mode !== "all" && request?.mode !== mode) return false;
    if (qa !== "all" && outputQaStatus(item) !== qa) return false;
    if (favoritesOnly && !item.favorite) return false;
    if (query && !`${titleFor(item)} ${request?.prompt ?? ""} ${request?.negative_prompt ?? ""} ${item.tags.join(" ")}`.toLowerCase().includes(query.toLowerCase())) return false;
    return true;
  }).sort((left, right) => {
    if (sort === "rating") return (right.rating - left.rating) || (outputCreatedAt(right) - outputCreatedAt(left));
    return sort === "oldest" ? outputCreatedAt(left) - outputCreatedAt(right) : outputCreatedAt(right) - outputCreatedAt(left);
  }), [favoritesOnly, items, mode, qa, query, requestFor, sort, titleFor]);

  const patchItem = async (item: LibraryOutput, patch: { favorite?: boolean; rating?: number; tags?: string[] }) => {
    setItems((current) => current.map((value) => value.id === item.id ? { ...value, ...patch } : value));
    try {
      await h3Api.updateLibraryOutput(item.id, patch);
    } catch {
      const metadata = JSON.parse(localStorage.getItem("h3-library-meta-v1") ?? "{}") as LibraryMeta;
      metadata[item.id] = { ...metadata[item.id], ...patch };
      localStorage.setItem("h3-library-meta-v1", JSON.stringify(metadata));
    }
  };

  const performDelete = async (strategy: "record" | "trash" | "permanent") => {
    if (!deleteItem) return;
    try {
      await h3Api.deleteLibraryOutput(deleteItem.id, strategy);
      setItems((current) => current.filter((item) => item.id !== deleteItem.id));
      setCompareIds((current) => current.filter((id) => id !== deleteItem.id));
      setSelectedId((current) => current === deleteItem.id ? null : current);
      onNotice(strategy === "record" ? "记录已从视频库移除" : strategy === "trash" ? "媒体已移入应用回收站" : "媒体已永久删除");
    } catch (error) {
      if (strategy === "record") {
        const metadata = JSON.parse(localStorage.getItem("h3-library-meta-v1") ?? "{}") as LibraryMeta;
        metadata[deleteItem.id] = { ...metadata[deleteItem.id], hidden: true };
        localStorage.setItem("h3-library-meta-v1", JSON.stringify(metadata));
        setItems((current) => current.filter((item) => item.id !== deleteItem.id));
        setCompareIds((current) => current.filter((id) => id !== deleteItem.id));
        setSelectedId((current) => current === deleteItem.id ? null : current);
      } else onNotice(error instanceof Error ? error.message : "删除操作失败");
    } finally {
      setDeleteItem(null);
    }
  };

  const toggleCompare = (id: string) => setCompareIds((current) => current.includes(id) ? current.filter((value) => value !== id) : current.length < 2 ? [...current, id] : [current[1], id]);
  const openPreview = (id: string) => {
    if (!selectedId && document.activeElement instanceof HTMLElement) previewReturnFocus.current = document.activeElement;
    setPreviewFailed(false);
    setPreviewAttempt((current) => current + 1);
    setSelectedId(id);
  };
  const retryPreview = () => {
    setPreviewFailed(false);
    setPreviewAttempt((current) => current + 1);
  };
  const resetFilters = () => {
    setQuery("");
    setMode("all");
    setQa("all");
    setFavoritesOnly(false);
    setSort("newest");
  };
  const selected = items.find((item) => item.id === selectedId);
  const compared = compareIds.map((id) => items.find((item) => item.id === id)).filter((item): item is LibraryOutput => Boolean(item));
  const selectedVisibleIndex = selected ? visible.findIndex((item) => item.id === selected.id) : -1;
  const selectedRequest = selected ? requestFor(selected) : undefined;
  const selectedElapsedSeconds = selected ? libraryOutputElapsedSeconds(selected, jobs) : null;
  const selectedQa = selected ? outputQaStatus(selected) : "pending";
  const previewOpen = Boolean(selectedId);
  const selectedOutputMetadata = selected
    ? Object.fromEntries(Object.entries(selected.metadata).filter(([key]) => key !== "request" && key !== "title"))
    : {};
  const navigatePreview = (direction: -1 | 1) => {
    const next = visible[selectedVisibleIndex + direction];
    if (next) openPreview(next.id);
  };
  const hasActiveFilters = Boolean(query || mode !== "all" || qa !== "all" || favoritesOnly || sort !== "newest");

  useEffect(() => {
    if (!previewOpen) return;
    const dialog = previewDialog.current;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const focusFrame = window.requestAnimationFrame(() => dialog?.focus());
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        setSelectedId(null);
        return;
      }
      if (event.key !== "Tab" || !dialog) return;
      const focusable = Array.from(dialog.querySelectorAll<HTMLElement>(
        'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), summary, video[controls], [tabindex]:not([tabindex="-1"])',
      )).filter((element) => !element.hasAttribute("hidden") && element.getClientRects().length > 0);
      if (!focusable.length) {
        event.preventDefault();
        dialog.focus();
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.cancelAnimationFrame(focusFrame);
      window.removeEventListener("keydown", onKeyDown);
      document.body.style.overflow = previousOverflow;
      previewReturnFocus.current?.focus();
    };
  }, [previewOpen]);

  return (
    <main className="workspace-view">
      <PageHeading eyebrow="LIBRARY" title="视频库" description="搜索、评价、复用和对比本地生成结果" actions={<button className="text-button" type="button" onClick={() => { void refresh(); }}>{loading ? <LoaderCircle className="spin" size={15} /> : <RefreshCw size={15} />}刷新</button>} />
      <div className="library-toolbar library-toolbar--filters">
        <label className="search-field"><Search size={15} /><input value={query} placeholder="搜索提示词或标签" aria-label="搜索视频" onChange={(event) => setQuery(event.target.value)} /></label>
        <select aria-label="按生成模式筛选" value={mode} onChange={(event) => setMode(event.target.value as typeof mode)}><option value="all">全部模式</option><option value="t2v">文生视频</option><option value="first_frame">首帧</option><option value="last_frame">尾帧</option><option value="first_last_frame">首尾帧</option><option value="ref2va">Ref2VA</option></select>
        <select aria-label="按质检状态筛选" value={qa} onChange={(event) => setQa(event.target.value)}><option value="all">全部质检</option><option value="passed">已通过</option><option value="warning">有警告</option><option value="failed">未通过</option><option value="pending">待质检</option></select>
        <select aria-label="视频排序" value={sort} onChange={(event) => setSort(event.target.value as LibrarySort)}><option value="newest">最新优先</option><option value="oldest">最早优先</option><option value="rating">评分优先</option></select>
        <button className={`toggle-button ${favoritesOnly ? "is-active" : ""}`} type="button" aria-pressed={favoritesOnly} onClick={() => setFavoritesOnly((value) => !value)}><Heart size={15} fill={favoritesOnly ? "currentColor" : "none"} />收藏</button>
        {hasActiveFilters ? <button className="text-button" type="button" onClick={resetFilters}><X size={14} />重置</button> : null}
        <span>{visible.length} / {items.length} 个视频</span>
        <div className="library-layout-toggle" role="group" aria-label="视频库布局">
          <button className={`icon-button ${layout === "grid" ? "is-accent" : ""}`} type="button" title="网格视图" aria-label="网格视图" aria-pressed={layout === "grid"} onClick={() => setLayout("grid")}><Grid2X2 size={15} /></button>
          <button className={`icon-button ${layout === "compact" ? "is-accent" : ""}`} type="button" title="紧凑视图" aria-label="紧凑视图" aria-pressed={layout === "compact"} onClick={() => setLayout("compact")}><List size={15} /></button>
        </div>
      </div>

      {compareIds.length ? (
        <section className="compare-panel">
          <div className="subsection-heading"><div><Film size={17} /><span><strong>A/B 对比</strong><small>{compared.length === 1 ? "已选择 A，继续选择一个视频作为 B" : "并排检查两个结果的构图和动态"}</small></span></div><button className="text-button" type="button" onClick={() => setCompareIds([])}>清空</button></div>
          <div className="compare-grid">
            {compared.map((item, index) => <div key={item.id}><strong>{index ? "B" : "A"} · {titleFor(item)}</strong><video controls playsInline preload="none" src={`${videoUrl(item)}#t=0.001`} /></div>)}
            {compared.length === 1 ? <div className="compare-slot-empty"><Plus size={22} /><strong>等待选择 B</strong><small>从下方任意卡片点击“对比”</small></div> : null}
          </div>
        </section>
      ) : null}

      {loading && !items.length ? (
        <div className="empty-state large" role="status"><LoaderCircle className="spin" size={28} /><span>正在读取视频库</span><small>缩略图和媒体会按需加载</small></div>
      ) : visible.length ? (
        <div className="library-grid" data-layout={layout}>{visible.map((item) => {
          const request = requestFor(item);
          const elapsedSeconds = libraryOutputElapsedSeconds(item, jobs);
          const selectedForCompare = compareIds.includes(item.id);
          const qaStatus = outputQaStatus(item);
          return (
            <article className="library-card" data-layout={layout} key={item.id} aria-label={titleFor(item)}>
              <LibraryCardPreview item={item} title={titleFor(item)} onOpen={() => openPreview(item.id)} />
              <div className="library-card__body">
                <div className="library-card__title">
                  <span><strong>{titleFor(item)}</strong><small>{request?.mode ? modeLabel(request.mode) : "历史视频"}</small></span>
                  <button className={`icon-button ${item.favorite ? "is-accent" : ""}`} type="button" title={item.favorite ? "取消收藏" : "收藏"} aria-label={item.favorite ? "取消收藏" : "收藏"} aria-pressed={item.favorite} onClick={() => { void patchItem(item, { favorite: !item.favorite }); }}><Heart size={15} fill={item.favorite ? "currentColor" : "none"} /></button>
                </div>
                <div className="library-card__facts"><span>{request?.width ?? "--"} × {request?.height ?? "--"}</span><span>成片 {durationForFrameCount(request?.frame_count)} 秒</span><span>{formatGenerationElapsedCompact(elapsedSeconds)}</span><span className={`qa-text is-${qaStatus}`}>{qaStatus === "passed" ? "质检通过" : qaStatus === "warning" ? "质检警告" : qaStatus === "failed" ? "质检未通过" : "待质检"}</span><time dateTime={item.created_at}>{formatDateTime(item.created_at)}</time></div>
                <div className="rating-row" role="group" aria-label={`${titleFor(item)}评分`}>{[1, 2, 3, 4, 5].map((rating) => <button key={rating} type="button" title={`${rating} 星`} aria-label={`设为 ${rating} 星`} aria-pressed={item.rating === rating} onClick={() => { void patchItem(item, { rating }); }}><Star size={14} fill={item.rating >= rating ? "currentColor" : "none"} /></button>)}</div>
                <input key={`${item.id}:${item.tags.join("|")}`} className="tag-input" defaultValue={item.tags.join(", ")} aria-label={`${titleFor(item)}的标签`} placeholder="标签，用逗号分隔" onBlur={(event) => { const tags = event.target.value.split(/[,，]/).map((value) => value.trim()).filter(Boolean); void patchItem(item, { tags }); }} />
                <div className="library-card__actions"><button className="text-button" type="button" onClick={() => onReuse({ nonce: Date.now(), request: request ?? {} })}><RefreshCw size={14} />复用参数</button><button className={`text-button ${selectedForCompare ? "is-active" : ""}`} type="button" aria-pressed={selectedForCompare} onClick={() => toggleCompare(item.id)}>{selectedForCompare ? <Check size={14} /> : <Plus size={14} />}对比</button><a className="icon-button" title="下载视频" aria-label="下载视频" href={videoUrl(item)} download><Download size={14} /></a><IconButton label="删除选项" tone="danger" onClick={() => setDeleteItem(item)}><Trash2 size={14} /></IconButton></div>
              </div>
            </article>
          );
        })}</div>
      ) : (
        <div className="empty-state large"><Film size={30} /><span>{items.length ? "没有符合条件的视频" : "视频库还是空的"}</span><small>{items.length ? "调整筛选条件或重置筛选" : "完成生成后，视频和质检结果会自动进入这里"}</small>{hasActiveFilters ? <button className="text-button" type="button" onClick={resetFilters}><X size={14} />重置筛选</button> : null}</div>
      )}

      {selected ? (
        <div className="modal-backdrop" role="presentation" onMouseDown={() => setSelectedId(null)}>
          <section ref={previewDialog} className="preview-modal preview-modal--with-details" role="dialog" aria-modal="true" aria-labelledby="library-preview-title" tabIndex={-1} onMouseDown={(event) => event.stopPropagation()}>
            <header><div><small>视频库预览 · {selectedVisibleIndex + 1} / {visible.length}</small><strong id="library-preview-title" title={titleFor(selected)}>{titleFor(selected)}</strong></div><div className="preview-modal__nav"><IconButton label="上一个视频" disabled={selectedVisibleIndex <= 0} onClick={() => navigatePreview(-1)}><ArrowLeft size={15} /></IconButton><IconButton label="下一个视频" disabled={selectedVisibleIndex < 0 || selectedVisibleIndex >= visible.length - 1} onClick={() => navigatePreview(1)}><ArrowRight size={15} /></IconButton><IconButton label="关闭预览" onClick={() => setSelectedId(null)}><X size={15} /></IconButton></div></header>
            <div className="preview-modal__content">
              <div className="preview-modal__media">{previewFailed ? <div className="empty-state" role="alert"><CircleAlert size={28} /><span>视频加载失败</span><button className="text-button" type="button" onClick={retryPreview}><RefreshCw size={14} />重试预览</button></div> : <video key={`${selected.id}:${previewAttempt}`} autoPlay controls playsInline preload="metadata" src={`${videoUrl(selected)}#t=0.001`} onError={() => setPreviewFailed(true)} />}</div>
              <aside className="preview-modal__details" aria-label="视频完整详情">
                <div className="preview-detail__summary">
                  <span className={`status-label qa-text is-${selectedQa}`}>{selectedQa === "passed" ? "QA 通过" : selectedQa === "warning" ? "QA 警告" : selectedQa === "failed" ? "QA 未通过" : "待质检"}</span>
                  <span>{selected.rating ? `${selected.rating} / 5 星` : "未评分"} · {formatDateTime(selected.created_at)}</span>
                </div>

                <section className="preview-detail__section preview-detail__section--prompt">
                  <div className="preview-detail__heading"><strong>完整提示词</strong><small>{selectedRequest?.prompt?.length ?? 0} 字符</small></div>
                  <p>{selectedRequest?.prompt?.trim() || "该历史视频没有保存提示词快照"}</p>
                </section>

                <section className="preview-detail__section preview-detail__section--negative">
                  <div className="preview-detail__heading"><strong>负面提示词</strong></div>
                  <p>{selectedRequest?.negative_prompt?.trim() || "未设置负面提示词"}</p>
                </section>

                <section className="preview-detail__section">
                  <div className="preview-detail__heading"><strong>生成参数</strong><small>任务请求快照</small></div>
                  <dl className="preview-detail__facts">
                    <PreviewFact label="生成模式">{selectedRequest?.mode ? modeLabel(selectedRequest.mode) : "历史视频"}</PreviewFact>
                    <PreviewFact label="画面规格">{selectedRequest?.width && selectedRequest?.height ? `${selectedRequest.width} × ${selectedRequest.height}` : "未记录"}</PreviewFact>
                    <PreviewFact label="帧数 / 帧率">{selectedRequest?.frame_count ? `${selectedRequest.frame_count} 帧 / ${selectedRequest.fps ?? "--"} FPS` : "未记录"}</PreviewFact>
                    <PreviewFact label="预计时长">{selectedRequest?.frame_count ? `${durationForFrameCount(selectedRequest.frame_count)} 秒` : "未记录"}</PreviewFact>
                    <PreviewFact label="实际生成总耗时">{formatGenerationElapsedPrecise(selectedElapsedSeconds)}</PreviewFact>
                    <PreviewFact label="采样步数">{selectedRequest?.steps ?? "未记录"}</PreviewFact>
                    <PreviewFact label="采样预设">{generationValueLabel("sampling_preset", selectedRequest?.sampling_preset)}</PreviewFact>
                    <PreviewFact label="Turbo LoRA">{generationValueLabel("turbo_lora_variant", selectedRequest?.turbo_lora_variant, "未启用或未记录")}</PreviewFact>
                    <PreviewFact label="LoRA 权重">{selectedRequest?.turbo_lora_strength ?? "未记录"}</PreviewFact>
                    <PreviewFact label="随机种子" mono>{selectedRequest?.seed ?? "未记录"}</PreviewFact>
                    <PreviewFact label="性能档位">{generationValueLabel("performance_profile", selectedRequest?.performance_profile)}</PreviewFact>
                    <PreviewFact label="注意力实现">{generationValueLabel("attention_mode", selectedRequest?.attention_mode)}</PreviewFact>
                    <PreviewFact label="加速模式">{generationValueLabel("acceleration_mode", selectedRequest?.acceleration_mode)}</PreviewFact>
                    <PreviewFact label="交付预设">{generationValueLabel("delivery_preset", selectedRequest?.delivery_preset)}</PreviewFact>
                    <PreviewFact label="生成批次">{selectedRequest?.batch_count ?? "未记录"}</PreviewFact>
                  </dl>
                </section>

                <section className="preview-detail__section">
                  <div className="preview-detail__heading"><strong>参考素材</strong><small>{(selectedRequest?.references?.length ?? 0) + (selectedRequest?.first_frame ? 1 : 0) + (selectedRequest?.last_frame ? 1 : 0)} 项</small></div>
                  {selectedRequest?.first_frame || selectedRequest?.last_frame || selectedRequest?.references?.length ? <div className="preview-detail__sources">
                    {selectedRequest.first_frame ? <article><span>首帧</span><code title={selectedRequest.first_frame}>{selectedRequest.first_frame}</code></article> : null}
                    {selectedRequest.last_frame ? <article><span>尾帧</span><code title={selectedRequest.last_frame}>{selectedRequest.last_frame}</code></article> : null}
                    {selectedRequest.references?.map((asset, index) => <article key={`${asset.id}:${index}`}><span>{asset.label || `${assetKindLabel(asset.kind)} ${index + 1}`}</span><strong>{assetKindLabel(asset.kind)}{asset.use_embedded_audio ? " · 使用内嵌音频" : ""}</strong><p>{asset.description?.trim() || "未填写素材描述"}</p><code title={asset.path}>{asset.path}</code></article>)}
                  </div> : <p className="preview-detail__empty">该任务没有保存参考素材</p>}
                </section>

                <section className="preview-detail__section">
                  <div className="preview-detail__heading"><strong>归档信息</strong><small>定位项目与源任务</small></div>
                  <dl className="preview-detail__facts preview-detail__facts--identity">
                    <PreviewFact label="视频 ID" wide mono>{selected.id}</PreviewFact>
                    <PreviewFact label="任务 ID" wide mono>{selected.job_id || "源任务已删除"}</PreviewFact>
                    <PreviewFact label="项目 ID" wide mono>{selected.project_id || selectedRequest?.project_id || "未归属项目"}</PreviewFact>
                    <PreviewFact label="镜头 ID" wide mono>{selected.shot_id || selectedRequest?.shot_id || "未关联镜头"}</PreviewFact>
                    <PreviewFact label="标签" wide>{selected.tags.join(" · ") || "无标签"}</PreviewFact>
                    <PreviewFact label="媒体路径" wide mono>{selected.path || selected.storage_uri || "未记录"}</PreviewFact>
                    {selected.audio_path ? <PreviewFact label="音频路径" wide mono>{selected.audio_path}</PreviewFact> : null}
                  </dl>
                </section>

                {selectedRequest?.metadata && Object.keys(selectedRequest.metadata).length ? <details className="preview-detail__metadata"><summary>请求元数据</summary><pre>{JSON.stringify(selectedRequest.metadata, null, 2)}</pre></details> : null}
                {Object.keys(selectedOutputMetadata).length ? <details className="preview-detail__metadata"><summary>输出元数据</summary><pre>{JSON.stringify(selectedOutputMetadata, null, 2)}</pre></details> : null}
              </aside>
            </div>
            <footer><span>按 Esc 关闭 · {selected.job_id ? `任务 ${selected.job_id.slice(0, 8)}` : "独立归档视频"}</span><div className="preview-modal__actions"><a className="text-button" href={videoUrl(selected)} download><Download size={14} />下载视频</a><button className="text-button" type="button" onClick={() => onReuse({ nonce: Date.now(), request: selectedRequest ?? {} })}><RefreshCw size={14} />复用到制作台</button></div></footer>
          </section>
        </div>
      ) : null}
      {deleteItem ? <DeleteOutputDialog item={deleteItem} onCancel={() => setDeleteItem(null)} onDelete={performDelete} /> : null}
    </main>
  );
}

function LibraryCardPreview({ item, title, onOpen }: { item: LibraryOutput; title: string; onOpen: () => void }) {
  const [active, setActive] = useState(false);
  const [isVisible, setIsVisible] = useState(false);
  const [thumbnailFailed, setThumbnailFailed] = useState(false);
  const [mediaFailed, setMediaFailed] = useState(false);
  const mediaRef = useRef<HTMLButtonElement>(null);
  const videoUrl = h3Api.libraryOutputMediaUrl(item.id);
  const thumbnailUrl = item.thumbnail_path || item.thumbnail_url ? h3Api.libraryOutputThumbnailUrl(item.id) : "";
  const qaStatus = outputQaStatus(item);
  const qaLabel = qaStatus === "passed" ? "QA 通过" : qaStatus === "warning" ? "QA 警告" : qaStatus === "failed" ? "QA 未通过" : "待质检";
  const needsVideoFallback = thumbnailFailed || !thumbnailUrl;
  const shouldLoadVideo = active || (isVisible && needsVideoFallback);
  const showMediaFailure = mediaFailed && (active || needsVideoFallback);
  useEffect(() => {
    const element = mediaRef.current;
    if (!element || !("IntersectionObserver" in window)) return;
    const observer = new IntersectionObserver(([entry]) => setIsVisible(entry.isIntersecting), {
      threshold: 0.01,
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    setThumbnailFailed(false);
    setMediaFailed(false);
  }, [thumbnailUrl, videoUrl]);
  return (
    <button
      ref={mediaRef}
      className="library-card__media"
      type="button"
      aria-label={`预览 ${title}`}
      onClick={onOpen}
      onMouseEnter={() => { setMediaFailed(false); setActive(true); }}
      onMouseLeave={() => setActive(false)}
      onFocus={() => { setMediaFailed(false); setActive(true); }}
      onBlur={() => setActive(false)}
    >
      {showMediaFailure
        ? <span className="library-card__placeholder" role="alert"><CircleAlert size={24} /><span>视频预览加载失败</span></span>
        : shouldLoadVideo
          ? <video key={active ? "active-video" : "video-poster"} autoPlay={active} muted loop playsInline preload="metadata" src={`${videoUrl}#t=0.001`} onError={() => setMediaFailed(true)} />
          : thumbnailUrl && !thumbnailFailed
            ? <img src={thumbnailUrl} alt={title} loading="lazy" decoding="async" onError={() => setThumbnailFailed(true)} />
            : <span className="library-card__placeholder"><Film size={24} /><span>预览待加载</span></span>}
      <span className={`qa-badge is-${qaStatus}`}>{qaLabel}</span>
    </button>
  );
}

function DeleteOutputDialog({ item, onCancel, onDelete }: { item: LibraryOutput; onCancel: () => void; onDelete: (strategy: "record" | "trash" | "permanent") => void }) {
  const dialog = useRef<HTMLElement>(null);
  const returnFocus = useRef<HTMLElement | null>(null);
  useEffect(() => {
    if (document.activeElement instanceof HTMLElement) returnFocus.current = document.activeElement;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const focusFrame = window.requestAnimationFrame(() => dialog.current?.querySelector<HTMLButtonElement>("button")?.focus());
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onCancel();
        return;
      }
      if (event.key !== "Tab" || !dialog.current) return;
      const focusable = Array.from(dialog.current.querySelectorAll<HTMLElement>('button:not([disabled]), [tabindex]:not([tabindex="-1"])'));
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last?.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first?.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.cancelAnimationFrame(focusFrame);
      window.removeEventListener("keydown", onKeyDown);
      document.body.style.overflow = previousOverflow;
      returnFocus.current?.focus();
    };
  }, [onCancel]);
  return <div className="modal-backdrop" role="presentation" onMouseDown={onCancel}><section ref={dialog} className="delete-dialog" role="dialog" aria-modal="true" aria-label="删除视频" tabIndex={-1} onMouseDown={(event) => event.stopPropagation()}><header><CircleAlert size={20} /><div><strong>选择删除方式</strong><small>{String(item.metadata.title ?? outputShortId(item))}</small></div></header><button type="button" onClick={() => onDelete("record")}><Archive size={18} /><span><strong>仅移除记录</strong><small>媒体文件继续保留在磁盘</small></span></button><button type="button" onClick={() => onDelete("trash")}><Trash2 size={18} /><span><strong>移入应用回收站</strong><small>可从恢复中心找回</small></span></button><button className="is-danger" type="button" onClick={() => onDelete("permanent")}><CircleAlert size={18} /><span><strong>永久删除媒体</strong><small>视频、音频和缩略图将无法恢复</small></span></button><footer><button className="text-button" type="button" onClick={onCancel}>取消</button></footer></section></div>;
}

type ModelDisplayState = "ready" | "candidate" | "experimental" | "discovered" | "issue";
type ModelStatusFilter = "all" | ModelDisplayState;

const modelCategory = (model: ModelRecord) => model.role?.trim() || model.family?.trim() || "其他";
const modelRoleLabel = (value: string | undefined) => ({
  dit: "扩散模型",
  diffusion_model: "扩散模型",
  vae: "VAE",
  vae_video: "视频 VAE",
  vae_audio: "音频 VAE",
  text_encoder: "文本编码器",
  lora: "LoRA",
  turbo_lora: "Turbo LoRA",
  optimizer: "优化器",
  unknown: "未分类",
}[value?.toLowerCase() ?? ""] ?? value ?? "未分类");
const modelDisplayState = (
  model: ModelRecord,
  catalogStatuses: Map<string, string>,
  customizable: boolean,
): ModelDisplayState => {
  if (modelNeedsAttention(model)) return "issue";
  if (modelIsW4A8Format(model)) return "experimental";
  const modelPath = normalizedModelPath(model.path);
  const catalogStatus = catalogStatuses.get(modelPath);
  if (MODEL_ISSUE_STATES.has(catalogStatus ?? "") && !customizable) return "issue";
  if (READY_MODEL_INSTALLATION_STATUSES.includes(
    catalogStatus as (typeof READY_MODEL_INSTALLATION_STATUSES)[number],
  )) return "ready";
  return customizable ? "candidate" : "discovered";
};
const modelStateLabel = (state: ModelDisplayState) => ({
  ready: "固定组合就绪",
  candidate: "可自定义使用",
  experimental: "实验格式",
  discovered: "已发现",
  issue: "不可用",
}[state]);
const modelLibrarySourceLabel = (source: ModelLibrary["source"]) => ({
  managed: "Studio 管理目录",
  environment: "启动环境目录",
  user: "用户目录",
}[source]);
const modelLibraryLayoutLabel = (layout: ModelLibrary["layout"]) => ({
  auto: "自动识别",
  comfyui: "ComfyUI",
  flat: "平铺目录",
}[layout]);
const modelLibraryStatusLabel = (status: ModelLibrary["status"]) => ({
  ready: "可扫描",
  empty: "目录为空",
  missing: "路径失效",
}[status]);
const modelSelectionOptionLabel = (model: ModelRecord) => `${modelIsExperimentalCandidate(model) ? "实验 · " : ""}${model.name ?? model.path} · ${formatBytes(model.size_bytes ?? model.size)}`;

export function ModelsView({ serviceReady, currentProjectId, onNotice }: { serviceReady: boolean; currentProjectId: string; onNotice: (message: string) => void }) {
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [catalog, setCatalog] = useState<ModelCatalogResponse | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [libraries, setLibraries] = useState<ModelLibrary[]>([]);
  const [libraryError, setLibraryError] = useState<string | null>(null);
  const [librariesLoaded, setLibrariesLoaded] = useState(false);
  const [libraryAction, setLibraryAction] = useState<string | null>(null);
  const [downloadTask, setDownloadTask] = useState<ModelDownloadRecord | null>(null);
  const [downloadPurpose, setDownloadPurpose] = useState<"current" | "full" | null>(null);
  const [endpoint, setEndpoint] = useState("");
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("all");
  const [statusFilter, setStatusFilter] = useState<ModelStatusFilter>("all");
  const [scanMode, setScanMode] = useState<"quick" | "sha256" | null>(null);
  const [loading, setLoading] = useState(false);
  const [hasLoaded, setHasLoaded] = useState(false);
  const desktopAvailable = isTauri();
  const currentStudioDraft = useMemo(() => readStudioDraft(currentProjectId), [currentProjectId]);
  const currentMode = currentStudioDraft.mode ?? DEFAULT_STUDIO_MODE;
  const currentLora = currentStudioDraft.loraChoice ?? defaultStudioLoraForMode(currentMode);
  const [modelSelection, setModelSelection] = useState<StudioModelSelection>(() => studioModelSelectionFromDraft(currentStudioDraft));
  useEffect(() => {
    setModelSelection(studioModelSelectionFromDraft(currentStudioDraft));
  }, [currentProjectId, currentStudioDraft]);
  const currentLoraLabel = STUDIO_LORA_OPTIONS.find((item) => item.value === currentLora)?.label ?? currentLora;
  const mainModelOptions = useMemo(
    () => selectableModelsForSlot(models, libraries, "modelPath", currentMode),
    [currentMode, libraries, models],
  );
  const videoVaeOptions = useMemo(
    () => selectableModelsForSlot(models, libraries, "videoVaePath", currentMode),
    [currentMode, libraries, models],
  );
  const audioVaeOptions = useMemo(
    () => selectableModelsForSlot(models, libraries, "audioVaePath", currentMode),
    [currentMode, libraries, models],
  );
  const mainSelectionValid = selectedModelIsValid(modelSelection.modelPath, models, libraries, "modelPath", currentMode);
  const videoVaeSelectionValid = selectedModelIsValid(modelSelection.videoVaePath, models, libraries, "videoVaePath", currentMode);
  const audioVaeSelectionValid = selectedModelIsValid(modelSelection.audioVaePath, models, libraries, "audioVaePath", currentMode);
  const unsupportedSelectionLabels = [
    modelSelection.modelPath && modelIsW4A8Format(modelSelection.modelPath) ? "主模型" : "",
    modelSelection.videoVaePath && modelIsW4A8Format(modelSelection.videoVaePath) ? "视频 VAE" : "",
    modelSelection.audioVaePath && modelIsW4A8Format(modelSelection.audioVaePath) ? "音频 VAE" : "",
  ].filter(Boolean);
  const invalidSelectionLabels = [
    modelSelection.modelPath && !mainSelectionValid && !modelIsW4A8Format(modelSelection.modelPath) ? "主模型" : "",
    modelSelection.videoVaePath && !videoVaeSelectionValid && !modelIsW4A8Format(modelSelection.videoVaePath) ? "视频 VAE" : "",
    modelSelection.audioVaePath && !audioVaeSelectionValid && !modelIsW4A8Format(modelSelection.audioVaePath) ? "音频 VAE" : "",
  ].filter(Boolean);
  const experimentalSelectionLabels = [
    modelSelection.modelPath && modelIsExperimentalCandidate(modelSelection.modelPath) && !modelIsW4A8Format(modelSelection.modelPath) ? "主模型" : "",
    modelSelection.videoVaePath && modelIsExperimentalCandidate(modelSelection.videoVaePath) && !modelIsW4A8Format(modelSelection.videoVaePath) ? "视频 VAE" : "",
    modelSelection.audioVaePath && modelIsExperimentalCandidate(modelSelection.audioVaePath) && !modelIsW4A8Format(modelSelection.audioVaePath) ? "音频 VAE" : "",
  ].filter(Boolean);
  const blockedSelectionLabels = [...unsupportedSelectionLabels, ...invalidSelectionLabels];
  const currentOverrides = {
    modelPath: mainSelectionValid ? modelSelection.modelPath : "",
    videoVaePath: videoVaeSelectionValid ? modelSelection.videoVaePath : "",
    audioVaePath: audioVaeSelectionValid ? modelSelection.audioVaePath : "",
  };
  const currentReadiness = catalog
    ? getStudioModelReadiness(currentMode, currentLora, catalog.artifacts, currentOverrides)
    : null;
  const currentCombinationReady = currentReadiness?.ready === true && blockedSelectionLabels.length === 0;
  const currentArtifacts = catalog?.artifacts.filter((item) => currentReadiness?.required.includes(item.id)) ?? [];
  const readyCurrentArtifacts = currentArtifacts.filter((item) =>
    READY_MODEL_INSTALLATION_STATUSES.includes(
      item.installation?.status as (typeof READY_MODEL_INSTALLATION_STATUSES)[number],
    ));
  const currentRequirementCount = currentReadiness?.required.length ?? 0;
  const currentProgress = currentRequirementCount
    ? Math.round((readyCurrentArtifacts.length / currentRequirementCount) * 100)
    : 0;
  const requestedPackId = catalog?.default_pack_id ?? STUDIO_DEFAULT_MODEL_PACK_ID;
  const defaultPack = catalog?.packs.find((item) => item.id === requestedPackId);
  const packError = catalog && !defaultPack
    ? `模型目录缺少精确全模式包 ${requestedPackId}`
    : null;
  const defaultPackArtifacts = catalog?.artifacts.filter((item) => defaultPack?.files.includes(item.id)) ?? [];
  const readyPackArtifacts = defaultPackArtifacts.filter((item) =>
    READY_MODEL_INSTALLATION_STATUSES.includes(
      item.installation?.status as (typeof READY_MODEL_INSTALLATION_STATUSES)[number],
    ));
  const packComplete = Boolean(defaultPackArtifacts.length) && readyPackArtifacts.length === defaultPackArtifacts.length;
  const packProgress = defaultPackArtifacts.length ? Math.round((readyPackArtifacts.length / defaultPackArtifacts.length) * 100) : 0;
  const defaultPackBytes = defaultPackArtifacts.reduce((total, item) => total + Number(item.size ?? 0), 0);
  const installedPackBytes = readyPackArtifacts.reduce(
    (total, item) => total + Number(item.size ?? 0),
    0,
  );
  const refresh = useCallback(async () => {
    if (!serviceReady) return;
    setLoading(true);
    try {
      const [installed, available, configured] = await Promise.allSettled([
        h3Api.models(),
        h3Api.modelCatalog(),
        h3Api.modelLibraries(),
      ]);
      if (installed.status === "fulfilled") setModels(installed.value.items);
      else onNotice(installed.reason instanceof Error ? installed.reason.message : "模型列表读取失败");
      if (available.status === "fulfilled") {
        setCatalog(available.value);
        setCatalogError(null);
      } else {
        const message = available.reason instanceof Error ? available.reason.message : "模型目录暂不可用";
        setCatalogError(message === "Not Found" ? "重启桌面应用后启用新版模型下载器" : message);
      }
      if (configured.status === "fulfilled") {
        setLibraries(configured.value.items);
        setLibraryError(configured.value.config_error || null);
      } else {
        const message = configured.reason instanceof Error ? configured.reason.message : "模型来源目录暂不可用";
        setLibraryError(message === "Not Found" ? "重启桌面应用后启用外部模型目录" : message);
      }
    } finally {
      setLoading(false);
      setHasLoaded(true);
      setLibrariesLoaded(true);
    }
  }, [onNotice, serviceReady]);
  useEffect(() => { void refresh(); }, [refresh]);
  useEffect(() => {
    if (!downloadTask || !["queued", "running"].includes(downloadTask.status)) return;
    const timer = window.setInterval(() => {
      void h3Api.getModelDownload(downloadTask.id).then((record) => {
        setDownloadTask(record);
        if (record.status === "completed") {
          void refresh();
          onNotice(downloadPurpose === "current"
            ? "当前模式与所选 LoRA 的缺失模型已下载并校验"
            : "可选完整模型包已下载并校验");
        }
      }).catch(() => undefined);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [downloadPurpose, downloadTask, onNotice, refresh]);
  const scan = async (hash: "quick" | "sha256") => {
    setScanMode(hash);
    try { await h3Api.scanModels(hash); await refresh(); onNotice(hash === "sha256" ? "模型 SHA256 校验完成" : "模型快速扫描完成"); } catch (error) { onNotice(error instanceof Error ? error.message : "模型扫描失败"); } finally { setScanMode(null); }
  };
  const updateModelSelection = (field: keyof StudioModelSelection, value: string) => {
    const next = { ...modelSelection, [field]: value };
    setModelSelection(next);
    persistStudioModelSelection(currentProjectId, next);
    const label = field === "modelPath" ? "主模型" : field === "videoVaePath" ? "视频 VAE" : "音频 VAE";
    onNotice(value
      ? modelIsExperimentalCandidate(value)
        ? `${label}已选择实验候选，请留意加载失败或黑画面风险`
        : `${label}已应用到当前项目`
      : `${label}已恢复自动选择`);
  };
  const resetInvalidModelSelections = () => {
    const next = {
      modelPath: mainSelectionValid ? modelSelection.modelPath : "",
      videoVaePath: videoVaeSelectionValid ? modelSelection.videoVaePath : "",
      audioVaePath: audioVaeSelectionValid ? modelSelection.audioVaePath : "",
    };
    setModelSelection(next);
    persistStudioModelSelection(currentProjectId, next);
    onNotice("无效的自定义模型选择已恢复为自动选择");
  };
  const resetUnsupportedModelSelections = () => {
    const next = {
      modelPath: modelIsW4A8Format(modelSelection.modelPath) ? "" : modelSelection.modelPath,
      videoVaePath: modelIsW4A8Format(modelSelection.videoVaePath) ? "" : modelSelection.videoVaePath,
      audioVaePath: modelIsW4A8Format(modelSelection.audioVaePath) ? "" : modelSelection.audioVaePath,
    };
    setModelSelection(next);
    persistStudioModelSelection(currentProjectId, next);
    onNotice("当前直连运行时不支持的 W4A8 选择已恢复为自动选择");
  };
  const resetExperimentalModelSelections = () => {
    const next = {
      modelPath: modelIsExperimentalCandidate(modelSelection.modelPath) ? "" : modelSelection.modelPath,
      videoVaePath: modelIsExperimentalCandidate(modelSelection.videoVaePath) ? "" : modelSelection.videoVaePath,
      audioVaePath: modelIsExperimentalCandidate(modelSelection.audioVaePath) ? "" : modelSelection.audioVaePath,
    };
    setModelSelection(next);
    persistStudioModelSelection(currentProjectId, next);
    onNotice("实验模型选择已恢复为稳定默认");
  };
  const chooseModelLibrary = async () => {
    if (!desktopAvailable) return onNotice("浏览器模式不能读取 Windows 绝对路径，请在桌面应用中添加模型目录");
    let selected: string | string[] | null;
    try {
      selected = await open({ directory: true, multiple: false, title: "选择 ComfyUI models 目录" });
    } catch (error) {
      onNotice(error instanceof Error ? error.message : "无法打开目录选择器");
      return;
    }
    if (!selected || Array.isArray(selected)) return;
    setLibraryAction("add");
    try {
      const created = await h3Api.createModelLibrary({ path: selected, layout: "auto", enabled: true });
      try {
        const result = await h3Api.scanModelLibrary(created.id, "quick");
        await refresh();
        onNotice(`已添加 ${created.name}，快速扫描发现 ${result.scanned} 个模型文件`);
      } catch (error) {
        await refresh();
        onNotice(`目录已添加，但首次扫描失败：${error instanceof Error ? error.message : "请稍后重试"}`);
      }
    } catch (error) {
      onNotice(error instanceof Error ? error.message : "模型目录添加失败");
    } finally {
      setLibraryAction(null);
    }
  };
  const scanModelLibrary = async (library: ModelLibrary, hash: "quick" | "sha256" = "quick") => {
    setLibraryAction(`scan:${library.id}`);
    try {
      const result = await h3Api.scanModelLibrary(library.id, hash);
      await refresh();
      onNotice(`${library.name} 扫描完成，发现 ${result.scanned} 个模型文件`);
    } catch (error) {
      onNotice(error instanceof Error ? error.message : "模型目录扫描失败");
    } finally {
      setLibraryAction(null);
    }
  };
  const toggleModelLibrary = async (library: ModelLibrary) => {
    if (!library.can_update) return onNotice("这个模型目录由 Studio 或启动配置管理，不能在这里修改");
    setLibraryAction(`toggle:${library.id}`);
    try {
      await h3Api.updateModelLibrary(library.id, { enabled: !library.enabled });
      await refresh();
      onNotice(`${library.name} 已${library.enabled ? "停用" : "启用"}`);
    } catch (error) {
      onNotice(error instanceof Error ? error.message : "模型目录状态更新失败");
    } finally {
      setLibraryAction(null);
    }
  };
  const removeModelLibrary = async (library: ModelLibrary) => {
    if (!library.can_remove) return onNotice("Studio 管理目录和启动环境目录不能在这里移除");
    if (!window.confirm(`从 Studio 移除模型目录“${library.name}”？\n\n只会删除这条目录配置，不会删除磁盘中的目录或任何模型文件。`)) return;
    setLibraryAction(`remove:${library.id}`);
    try {
      await h3Api.deleteModelLibrary(library.id);
      await refresh();
      onNotice(`${library.name} 已从 Studio 模型来源中移除，磁盘文件保持不变`);
    } catch (error) {
      onNotice(error instanceof Error ? error.message : "模型目录移除失败");
    } finally {
      setLibraryAction(null);
    }
  };
  const createModelDirectories = async (library: ModelLibrary) => {
    if (!library.can_scaffold) return onNotice("这个模型目录是只读或固定来源，不能由 Studio 创建子目录");
    if (!window.confirm(`在“${library.name}”中创建缺失的标准 ComfyUI 模型子目录？\n\n只创建目录结构，不会复制、移动或下载任何模型权重。`)) return;
    setLibraryAction(`directories:${library.id}`);
    try {
      const result = await h3Api.createModelLibraryDirectories(library.id);
      await refresh();
      const failed = result.failed.length ? `，${result.failed.length} 个创建失败` : "";
      onNotice(`已创建 ${result.created.length} 个目录，${result.existing.length} 个原本存在${failed}`);
    } catch (error) {
      onNotice(error instanceof Error ? error.message : "模型子目录创建失败");
    } finally {
      setLibraryAction(null);
    }
  };
  const startDownload = async () => {
    if (!catalog) return onNotice(catalogError ?? "模型目录尚未就绪");
    if (!defaultPack) return onNotice(packError ?? "模型目录没有可下载的精确全模式包");
    if (packComplete) return onNotice("Studio 完整模型包已安装");
    const missingBytes = Math.max(0, defaultPackBytes - installedPackBytes);
    if (!window.confirm(`将下载 ${defaultPack.description || "H3 Studio 全模式模型包"}。\n预计剩余下载 ${formatBytes(missingBytes)}，支持断点续传和 SHA256 校验。\n\n现在开始？`)) return;
    try {
      const record = await h3Api.createModelDownload({ pack_id: defaultPack.id, endpoint: endpoint.trim() || undefined });
      setDownloadPurpose("full");
      setDownloadTask(record);
      onNotice(`模型下载任务 ${record.id.slice(0, 8)} 已进入队列`);
    } catch (error) { onNotice(error instanceof Error ? error.message : "模型下载任务创建失败"); }
  };
  const startCurrentDownload = async () => {
    if (!catalog || !currentReadiness) return onNotice(catalogError ?? "模型目录尚未就绪");
    if (unsupportedSelectionLabels.length) return onNotice(`当前直连运行时不支持 W4A8：${unsupportedSelectionLabels.join("、")}`);
    if (invalidSelectionLabels.length) return onNotice(`请先处理无效的自定义选择：${invalidSelectionLabels.join("、")}`);
    if (currentCombinationReady) return onNotice("当前模式、模型选择与所选 LoRA 已就绪");
    if (!currentReadiness.missing.length) return onNotice("当前组合没有可获取的缺失模型");
    const missingBytes = catalog.artifacts
      .filter((artifact) => currentReadiness.missing.includes(artifact.id))
      .reduce((total, artifact) => total + Number(artifact.size ?? 0), 0);
    if (!window.confirm(`只获取当前组合缺少的 ${currentReadiness.missing.length} 个模型文件。\n预计下载 ${formatBytes(missingBytes)}，不会下载未选择的另外两套 LoRA。\n\n现在开始？`)) return;
    try {
      const record = await h3Api.createModelDownload({
        artifact_ids: currentReadiness.missing,
        endpoint: endpoint.trim() || undefined,
      });
      setDownloadPurpose("current");
      setDownloadTask(record);
      onNotice(`当前组合模型下载任务 ${record.id.slice(0, 8)} 已进入队列`);
    } catch (error) {
      onNotice(error instanceof Error ? error.message : "当前组合模型下载失败");
    }
  };
  const cancelDownload = async () => {
    if (!downloadTask) return;
    try { setDownloadTask(await h3Api.cancelModelDownload(downloadTask.id)); } catch (error) { onNotice(error instanceof Error ? error.message : "取消下载失败"); }
  };
  const catalogStatuses = useMemo(() => {
    const statuses = new Map<string, string>();
    for (const artifact of catalog?.artifacts ?? []) {
      const installations = [
        artifact.installation,
        ...(artifact.installation?.candidate_details ?? []),
      ];
      for (const installation of installations) {
        if (installation?.path && installation.status) {
          statuses.set(normalizedModelPath(installation.path), installation.status.toLowerCase());
        }
      }
    }
    return statuses;
  }, [catalog]);
  const customizablePaths = useMemo(() => new Set(
    models
      .filter((model) => modelCanBeCustomized(model, libraries))
      .map((model) => normalizedModelPath(model.path)),
  ), [libraries, models]);
  const selectedModelPaths = useMemo(() => new Set(
    Object.values(modelSelection).filter(Boolean).map((path) => normalizedModelPath(path)),
  ), [modelSelection]);
  const categories = useMemo(() => [...new Set(models.map(modelCategory))].sort((left, right) => left.localeCompare(right, "zh-CN")), [models]);
  const visible = models.filter((model) => {
    if (category !== "all" && modelCategory(model) !== category) return false;
    if (statusFilter !== "all" && modelDisplayState(model, catalogStatuses, customizablePaths.has(normalizedModelPath(model.path))) !== statusFilter) return false;
    return !query || `${model.name} ${model.family} ${model.role} ${model.path} ${model.compatibility} ${model.error}`.toLowerCase().includes(query.toLowerCase());
  });
  const modelStateCounts = models.reduce<Record<ModelDisplayState, number>>((counts, model) => {
    counts[modelDisplayState(model, catalogStatuses, customizablePaths.has(normalizedModelPath(model.path)))] += 1;
    return counts;
  }, { ready: 0, candidate: 0, experimental: 0, discovered: 0, issue: 0 });
  const downloadProgress = Math.round(Math.max(0, Math.min(1, Number(downloadTask?.progress ?? 0))) * 100);
  return <main className="workspace-view">
    <PageHeading eyebrow="MODELS" title="模型" description="管理模型目录、当前项目模型组合与扫描结果" actions={<><button className="text-button" type="button" disabled={Boolean(scanMode) || Boolean(libraryAction)} onClick={() => { void scan("quick"); }}>{scanMode === "quick" ? <LoaderCircle className="spin" size={15} /> : <RefreshCw size={15} />}快速扫描</button><button className="text-button" type="button" disabled={Boolean(scanMode) || Boolean(libraryAction)} onClick={() => { void scan("sha256"); }}>{scanMode === "sha256" ? <LoaderCircle className="spin" size={15} /> : <ShieldCheck size={15} />}完整校验</button></>} />
    <section className="model-libraries" aria-labelledby="model-libraries-title">
      <header className="model-libraries__header">
        <div className="model-libraries__heading"><span><FolderOpen size={18} /></span><div><small>MODEL SOURCES</small><strong id="model-libraries-title">模型来源目录</strong><p>直接读取已有 ComfyUI models 目录中的大模型、VAE 与 LoRA，不复制模型权重。</p></div></div>
        <button className="primary-button compact" type="button" aria-describedby={!desktopAvailable ? "model-library-browser-note" : undefined} title={desktopAvailable ? "选择现有 ComfyUI models 目录" : "浏览器模式不能选择 Windows 绝对路径"} disabled={!serviceReady || !desktopAvailable || Boolean(libraryAction)} onClick={() => { void chooseModelLibrary(); }}>{libraryAction === "add" ? <LoaderCircle className="spin" size={15} /> : <FolderOpen size={15} />}添加模型目录</button>
      </header>
      {!desktopAvailable ? <div className="model-libraries__notice" id="model-library-browser-note"><CircleAlert size={15} /><span><strong>浏览器模式仅能查看和扫描已配置目录</strong><small>选择 Windows 文件夹需要桌面应用；这里不会要求你手动输入绝对路径。</small></span></div> : null}
      {libraryError ? <div className="model-libraries__notice is-error" role="alert"><CircleAlert size={15} /><span><strong>{libraries.length ? "部分模型目录配置未载入" : "模型来源目录暂不可用"}</strong><small>{libraryError}</small></span><button className="text-button" type="button" disabled={loading} onClick={() => { void refresh(); }}><RefreshCw size={14} />重试</button></div> : null}
      {!serviceReady && !libraries.length ? <div className="model-libraries__empty"><CircleAlert size={20} /><span><strong>本地服务尚未连接</strong><small>连接恢复后会显示 Studio 管理目录和已配置的外部模型目录。</small></span></div> : !librariesLoaded && serviceReady ? <div className="model-libraries__loading" role="status"><LoaderCircle className="spin" size={18} /><span>正在读取已配置模型目录</span></div> : libraries.length ? <div className="model-library-list">
        {libraries.map((library) => {
          const busy = libraryAction?.endsWith(`:${library.id}`) ?? false;
          const userManaged = library.source === "user";
          const canScan = serviceReady && library.exists && library.enabled && !libraryAction;
          const canCreateDirectories = library.can_scaffold && library.exists && !libraryAction;
          const accessLabel = library.can_scaffold ? "可补齐目录" : userManaged && library.read_only ? "只读" : library.source === "managed" ? "应用管理" : "启动配置";
          return <article className={`model-library-row is-${library.status}${library.enabled ? "" : " is-disabled"}`} key={library.id}>
            <div className="model-library-row__identity"><span className="model-library-row__icon"><Folder size={17} /></span><span><strong>{library.name}</strong><code title={library.path}>{library.path}</code></span></div>
            <div className="model-library-row__meta"><span>{modelLibrarySourceLabel(library.source)}</span><span>{modelLibraryLayoutLabel(library.layout)}</span><span>优先级 {library.priority}</span><span>{library.model_count} 个模型</span><span>{accessLabel}</span><b className={`is-${library.status}`}>{modelLibraryStatusLabel(library.status)}</b></div>
            <div className="model-library-row__actions">
              {library.can_update ? <label className="model-library-switch" title={library.enabled ? "停用这个模型目录" : "启用这个模型目录"}><input type="checkbox" checked={library.enabled} disabled={Boolean(libraryAction)} onChange={() => { void toggleModelLibrary(library); }} /><span aria-hidden="true" /><em>{library.enabled ? "已启用" : "已停用"}</em></label> : <span className="model-library-fixed">{library.enabled ? "启动时载入" : "启动时停用"}</span>}
              <button className="text-button" type="button" title={library.exists ? "快速扫描模型目录" : "目录路径不存在"} disabled={!canScan} onClick={() => { void scanModelLibrary(library); }}>{libraryAction === `scan:${library.id}` ? <LoaderCircle className="spin" size={14} /> : <RefreshCw size={14} />}快速扫描</button>
              {userManaged ? <button className="text-button" type="button" title={library.read_only ? "目录只读，无法创建子目录" : "创建缺失的标准 ComfyUI 模型子目录"} disabled={!canCreateDirectories} onClick={() => { void createModelDirectories(library); }}>{libraryAction === `directories:${library.id}` ? <LoaderCircle className="spin" size={14} /> : <Plus size={14} />}补齐目录</button> : null}
              {library.can_remove ? <IconButton label={`移除模型目录 ${library.name}`} tone="danger" disabled={Boolean(libraryAction)} onClick={() => { void removeModelLibrary(library); }}>{libraryAction === `remove:${library.id}` ? <LoaderCircle className="spin" size={14} /> : <Trash2 size={14} />}</IconButton> : null}
              {busy ? <span className="sr-only" role="status">正在处理 {library.name}</span> : null}
            </div>
          </article>;
        })}
      </div> : !libraryError ? <div className="model-libraries__empty"><FolderOpen size={20} /><span><strong>还没有模型来源目录</strong><small>{desktopAvailable ? "选择一个现有 ComfyUI models 目录，Studio 会直接扫描其中的模型。" : "请用桌面应用添加本机 ComfyUI models 目录。"}</small></span></div> : null}
    </section>
    <section className="model-selection" aria-labelledby="project-model-selection-title">
      <header><div><small>CURRENT PROJECT</small><strong id="project-model-selection-title">当前项目模型组合</strong><span>{modeLabel(currentMode)} · {currentLoraLabel}</span></div><b>{currentProjectId.slice(0, 8)}</b></header>
      <div className="model-selection__grid">
        <label><span>主模型</span><select value={modelSelection.modelPath} onChange={(event) => updateModelSelection("modelPath", event.target.value)}><option value="">自动选择固定模型（稳定默认）</option>{modelSelection.modelPath && !mainSelectionValid ? <option value={modelSelection.modelPath} disabled>当前选择不可用</option> : null}{mainModelOptions.map((model) => <option key={model.path} value={model.path}>{modelSelectionOptionLabel(model)}</option>)}</select><small title={modelSelection.modelPath}>{modelSelection.modelPath || `${modeLabel(currentMode)} 默认主模型`}</small></label>
        <label><span>视频 VAE</span><select value={modelSelection.videoVaePath} onChange={(event) => updateModelSelection("videoVaePath", event.target.value)}><option value="">自动选择固定 VAE（稳定默认）</option>{modelSelection.videoVaePath && !videoVaeSelectionValid ? <option value={modelSelection.videoVaePath} disabled>当前选择不可用</option> : null}{videoVaeOptions.map((model) => <option key={model.path} value={model.path}>{modelSelectionOptionLabel(model)}</option>)}</select><small title={modelSelection.videoVaePath}>{modelSelection.videoVaePath || "默认 MiniMax H3 视频 VAE"}</small></label>
        <label><span>音频 VAE</span><select value={modelSelection.audioVaePath} onChange={(event) => updateModelSelection("audioVaePath", event.target.value)}><option value="">自动选择固定 VAE（稳定默认）</option>{modelSelection.audioVaePath && !audioVaeSelectionValid ? <option value={modelSelection.audioVaePath} disabled>当前选择不可用</option> : null}{audioVaeOptions.map((model) => <option key={model.path} value={model.path}>{modelSelectionOptionLabel(model)}</option>)}</select><small title={modelSelection.audioVaePath}>{modelSelection.audioVaePath || "默认 MiniMax H3 音频 VAE"}</small></label>
      </div>
      {unsupportedSelectionLabels.length ? <div className="model-selection__warning" role="alert"><FlaskConical size={15} /><span><strong>当前选择包含 W4A8 实验格式</strong><small>{unsupportedSelectionLabels.join("、")} 当前直连运行时不支持，已从可选模型列表排除。</small></span><button className="text-button" type="button" onClick={resetUnsupportedModelSelections}><RefreshCw size={14} />恢复自动选择</button></div> : null}
      {invalidSelectionLabels.length ? <div className="model-selection__issue" role="alert"><CircleAlert size={15} /><span><strong>自定义选择已失效</strong><small>{invalidSelectionLabels.join("、")} 不在已启用目录中，或与当前模式角色不匹配。</small></span><button className="text-button" type="button" onClick={resetInvalidModelSelections}><RefreshCw size={14} />恢复自动选择</button></div> : null}
      {experimentalSelectionLabels.length ? <div className="model-selection__warning" role="alert"><FlaskConical size={15} /><span><strong>当前选择包含实验候选</strong><small>{experimentalSelectionLabels.join("、")} 可能加载失败或生成黑画面；遇到问题时恢复稳定默认。</small></span><button className="text-button" type="button" onClick={resetExperimentalModelSelections}><RefreshCw size={14} />恢复稳定默认</button></div> : null}
    </section>
    <section className="model-manager" aria-labelledby="current-model-requirements-title">
      <div className="model-manager__summary"><div><small>{currentCombinationReady ? "当前组合可生成" : "当前制作台组合"}</small><strong id="current-model-requirements-title">{modeLabel(currentMode)} + {currentLoraLabel}</strong><span>{unsupportedSelectionLabels.length ? `W4A8 实验格式不受当前直连运行时支持：${unsupportedSelectionLabels.join(" · ")}` : invalidSelectionLabels.length ? `自定义选择需处理：${invalidSelectionLabels.join(" · ")}` : catalog ? `${readyCurrentArtifacts.length} / ${currentRequirementCount} 个固定依赖就绪${currentReadiness?.missing.length ? ` · 缺少 ${currentReadiness.missing.join(" · ")}` : " · 可直接生成"}` : catalogError ?? "正在读取当前组合依赖"}</span><div className="model-pack-progress" role="progressbar" aria-label="当前模式与所选 LoRA 就绪进度" aria-valuemin={0} aria-valuemax={100} aria-valuenow={currentProgress}><span style={{ width: `${currentProgress}%` }} /></div></div><div><label>镜像地址<input value={endpoint} disabled={currentCombinationReady} placeholder="留空使用官方源或 HF_ENDPOINT" onChange={(event) => setEndpoint(event.target.value)} /></label><button className="primary-button" type="button" disabled={!catalog || Boolean(blockedSelectionLabels.length) || currentCombinationReady || !currentReadiness?.missing.length || ["queued", "running"].includes(downloadTask?.status ?? "")} onClick={() => { void startCurrentDownload(); }}>{unsupportedSelectionLabels.length ? "恢复不支持的实验格式" : invalidSelectionLabels.length ? "先处理自定义选择" : currentCombinationReady ? "当前组合已就绪" : "获取当前缺失模型"}</button></div></div>
      <small className="model-manager__scope-note">固定清单只核对未被自定义路径覆盖的角色；自定义主模型和 VAE 由扫描角色与启用目录校验。</small>
    </section>
    <section className="model-manager" aria-labelledby="full-model-pack-title">
      <div className="model-manager__summary"><div><small>{packComplete ? "可选完整包已就绪" : "可选完整包总览"}</small><strong id="full-model-pack-title">H3 全模式 INT8 + 三套 Turbo LoRA</strong><span>{packError ?? (catalog ? `${readyPackArtifacts.length} / ${defaultPackArtifacts.length} 个文件就绪 · ${formatBytes(installedPackBytes)} / ${formatBytes(defaultPackBytes)}` : catalogError ?? "正在读取固定模型目录")}</span><div className="model-pack-progress" role="progressbar" aria-label="完整模型包就绪进度" aria-valuemin={0} aria-valuemax={100} aria-valuenow={packProgress}><span style={{ width: `${packProgress}%` }} /></div></div><div><label>镜像地址<input value={endpoint} disabled={packComplete} placeholder="留空使用官方源或 HF_ENDPOINT" onChange={(event) => setEndpoint(event.target.value)} /></label><button className="primary-button" type="button" disabled={!defaultPack || packComplete || ["queued", "running"].includes(downloadTask?.status ?? "")} onClick={() => { void startDownload(); }}>{packComplete ? <Check size={15} /> : <Download size={15} />}{packComplete ? "完整包已安装" : "下载可选完整包"}</button></div></div>
      <small className="model-manager__scope-note">此处仅显示覆盖全部模式和三套 LoRA 的完整度，不是每次生成必须达到的门槛。</small>
      {downloadTask ? <div className={`model-download is-${downloadTask.status}`} aria-live="polite"><div><span><strong>{downloadTask.status === "completed" ? "下载与校验完成" : downloadTask.status === "failed" ? "下载失败" : downloadTask.status === "canceled" ? "下载已取消" : "正在下载模型"}</strong><small>{downloadTask.current_artifact || downloadTask.error?.message || `任务 ${downloadTask.id.slice(0, 8)}`}</small></span><b>{downloadProgress}%</b></div><div className="model-download__meter" role="progressbar" aria-label="模型下载进度" aria-valuemin={0} aria-valuemax={100} aria-valuenow={downloadProgress}><span style={{ width: `${downloadProgress}%` }} /></div><footer><span>{formatBytes(downloadTask.downloaded_bytes)} / {formatBytes(downloadTask.total_bytes)}</span>{["queued", "running"].includes(downloadTask.status) ? <button className="text-button" type="button" onClick={() => { void cancelDownload(); }}><X size={14} />取消下载</button> : <button className="text-button" type="button" onClick={() => setDownloadTask(null)}>关闭</button>}</footer></div> : null}
      {catalog?.managed_model_dir ? <code className="model-manager__path">{catalog.managed_model_dir}</code> : null}
    </section>
    <section className="model-stats" aria-label="模型统计">
      <article data-tone="neutral"><span><Database size={17} /></span><div><small>扫描发现</small><strong>{models.length}</strong><em>本机全部模型文件</em></div></article>
      <article data-tone="ready"><span><ShieldCheck size={17} /></span><div><small>固定组合就绪</small><strong>{modelStateCounts.ready}</strong><em>精确清单已验证</em></div></article>
      <article data-tone="candidate"><span><Settings2 size={17} /></span><div><small>可自定义使用</small><strong>{modelStateCounts.candidate}</strong><em>角色匹配的扫描候选</em></div></article>
      <article data-tone="experimental"><span><FlaskConical size={17} /></span><div><small>实验格式</small><strong>{modelStateCounts.experimental}</strong><em>W4A8 当前直连运行时不支持</em></div></article>
      <article data-tone="found"><span><Search size={17} /></span><div><small>已发现</small><strong>{modelStateCounts.discovered}</strong><em>未用于当前生成角色</em></div></article>
      <article data-tone="issue"><span><CircleAlert size={17} /></span><div><small>不可用</small><strong>{modelStateCounts.issue}</strong><em>文件损坏或校验失败</em></div></article>
    </section>
    <div className="model-toolbar">
      <label className="search-field wide"><Search size={15} /><input value={query} aria-label="搜索模型" placeholder="搜索模型、角色或路径" onChange={(event) => setQuery(event.target.value)} /></label>
      <select aria-label="按模型分类筛选" value={category} onChange={(event) => setCategory(event.target.value)}><option value="all">全部分类</option>{categories.map((item) => <option key={item} value={item}>{modelRoleLabel(item)}</option>)}</select>
      <select aria-label="按模型状态筛选" value={statusFilter} onChange={(event) => setStatusFilter(event.target.value as ModelStatusFilter)}><option value="all">全部状态</option><option value="ready">固定组合就绪</option><option value="candidate">可自定义使用</option><option value="experimental">实验格式</option><option value="discovered">已发现</option><option value="issue">不可用</option></select>
      <span>{visible.length} / {models.length} 个模型 · {categories.length} 类</span>
      {query || category !== "all" || statusFilter !== "all" ? <button className="text-button" type="button" onClick={() => { setQuery(""); setCategory("all"); setStatusFilter("all"); }}><X size={14} />重置</button> : null}
    </div>
    {!serviceReady ? <div className="empty-state large"><CircleAlert size={28} /><span>本地服务尚未连接</span><small>连接恢复后会自动读取模型目录</small></div> : loading && !hasLoaded ? <div className="empty-state large" role="status"><LoaderCircle className="spin" size={28} /><span>正在读取模型目录</span><small>正在核对本地文件、角色与固定模型清单</small></div> : visible.length ? <div className="model-table" role="table" aria-label="本机模型列表" tabIndex={0}><header role="row"><span role="columnheader">模型</span><span role="columnheader">角色</span><span role="columnheader">大小</span><span role="columnheader">指纹</span><span role="columnheader">状态</span></header>{visible.map((model, index) => { const modelPath = normalizedModelPath(model.path); const displayState = modelDisplayState(model, catalogStatuses, customizablePaths.has(modelPath)); const catalogStatus = catalogStatuses.get(modelPath); const stateReason = modelIsW4A8Format(model) ? "当前直连运行时不支持" : catalogStatus ?? model.compatibility ?? model.status ?? "未记录"; const selected = selectedModelPaths.has(modelPath); const stateLabel = selected ? displayState === "experimental" ? "当前已选 · 实验格式" : "当前已选" : modelStateLabel(displayState); return <article role="row" key={model.id ?? model.path ?? index}><span role="cell" className="model-table__identity"><strong>{model.name ?? model.path?.split(/[\\/]/).pop() ?? "未命名模型"}</strong><small title={model.path}>{model.path ?? model.family ?? "--"}</small></span><span role="cell" className="model-table__role"><strong>{modelRoleLabel(model.role ?? model.family)}</strong><small>{model.family && model.family !== model.role ? model.family : stateReason}</small></span><span role="cell">{formatBytes(model.size_bytes ?? model.size)}</span><code role="cell" title={model.fingerprint}>{model.fingerprint?.slice(0, 18) ?? model.hash_mode ?? "--"}</code><b role="cell" className={`is-${displayState}`} title={model.error || `扫描状态：${stateReason}`}>{stateLabel}</b></article>; })}</div> : models.length ? <div className="empty-state large"><Search size={28} /><span>没有符合条件的模型</span><small>调整关键词、分类或状态筛选</small><button className="text-button" type="button" onClick={() => { setQuery(""); setCategory("all"); setStatusFilter("all"); }}><X size={14} />重置筛选</button></div> : <div className="empty-state large"><Database size={28} /><span>尚未发现模型</span><small>添加模型目录并运行快速扫描后会显示可选角色</small></div>}
  </main>;
}

export function SettingsView({ serviceReady, onNotice }: { serviceReady: boolean; onNotice: (message: string) => void }) {
  const [gpuSettings, setGpuSettings] = useState<GpuSettings | null>(null);
  const [gpuSelector, setGpuSelector] = useState("auto");
  const [gpuLoading, setGpuLoading] = useState(serviceReady);
  const [gpuSaving, setGpuSaving] = useState(false);
  const [gpuError, setGpuError] = useState("");
  const [director, setDirector] = useState<DirectorSettings>({ enabled: false, base_url: "", model: "", has_api_key: false });
  const [apiKey, setApiKey] = useState("");
  const [runningHub, setRunningHub] = useState<RunningHubSettings>({ enabled: false, has_api_key: false, upload_endpoint: "https://www.runninghub.cn/openapi/v2/media/upload/binary" });
  const [runningHubApiKey, setRunningHubApiKey] = useState("");
  const [storage, setStorage] = useState<StorageStatus | null>(null);
  const [backups, setBackups] = useState<BackupSummary[]>([]);
  const [selectedBackup, setSelectedBackup] = useState("");
  const [storageLoading, setStorageLoading] = useState(serviceReady);
  const [backupsLoading, setBackupsLoading] = useState(serviceReady);
  const [storageError, setStorageError] = useState("");
  const [backupsError, setBackupsError] = useState("");
  const [directorError, setDirectorError] = useState("");
  const [runningHubError, setRunningHubError] = useState("");
  const [storageCheckedAt, setStorageCheckedAt] = useState<string>();
  const [working, setWorking] = useState(false);

  const loadGpuSettings = useCallback(async () => {
    setGpuLoading(true);
    setGpuError("");
    try {
      const settings = await h3Api.gpuSettings();
      setGpuSettings(settings);
      setGpuSelector(settings.selector);
      return true;
    } catch (error) {
      setGpuError(error instanceof Error ? error.message : "GPU 设置读取失败");
      return false;
    } finally {
      setGpuLoading(false);
    }
  }, []);

  const loadStorage = useCallback(async () => {
    setStorageLoading(true);
    setStorageError("");
    try {
      const status = await h3Api.storage();
      setStorage(status);
      setStorageCheckedAt(new Date().toISOString());
      return true;
    } catch (error) {
      setStorageError(error instanceof Error ? error.message : "运行数据读取失败");
      return false;
    } finally {
      setStorageLoading(false);
    }
  }, []);

  const loadBackups = useCallback(async () => {
    setBackupsLoading(true);
    setBackupsError("");
    try {
      const backupPayload = await h3Api.listBackups();
      const nextBackups = arrayPayload(backupPayload as { items: BackupSummary[] } | BackupSummary[]);
      setBackups(nextBackups);
      setSelectedBackup((current) => nextBackups.some((backup) => backup.id === current) ? current : nextBackups[0]?.id ?? "");
      return true;
    } catch (error) {
      setBackupsError(error instanceof Error ? error.message : "备份列表读取失败");
      return false;
    } finally {
      setBackupsLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!serviceReady) return;
    void loadGpuSettings();
    void loadStorage();
    void loadBackups();
    void h3Api.directorSettings().then((settings) => {
      setDirector(settings);
      setDirectorError("");
    }).catch((error) => setDirectorError(error instanceof Error ? error.message : "导演接口读取失败"));
    void h3Api.runningHubSettings().then((settings) => {
      setRunningHub(settings);
      setRunningHubError("");
    }).catch((error) => setRunningHubError(error instanceof Error ? error.message : "RunningHub 设置读取失败"));
  }, [loadBackups, loadGpuSettings, loadStorage, serviceReady]);

  const refreshStorageData = async () => {
    const [storageOk, backupsOk] = await Promise.all([loadStorage(), loadBackups()]);
    if (storageOk && backupsOk) onNotice("视频库与运行数据已刷新");
    else if (storageOk || backupsOk) onNotice("部分运行数据已刷新，仍有一项读取失败");
  };
  const saveDirector = async () => {
    setWorking(true);
    try { setDirector(await h3Api.updateDirectorSettings({ enabled: director.enabled, base_url: director.base_url, model: director.model, api_key: apiKey || undefined })); setDirectorError(""); setApiKey(""); onNotice("导演接口设置已保存到 Windows 凭据管理器"); } catch (error) { onNotice(error instanceof Error ? error.message : "设置保存失败"); } finally { setWorking(false); }
  };
  const saveGpuSettings = async () => {
    setGpuSaving(true);
    try {
      const settings = await h3Api.updateGpuSettings({ selector: gpuSelector });
      setGpuSettings(settings);
      setGpuSelector(settings.selector);
      setGpuError("");
      onNotice(settings.restart_required
        ? "GPU 设置已保存，请完整退出并重新启动 H3 Studio 后生效"
        : "GPU 设置已保存，当前进程已使用该选择");
    } catch (error) {
      onNotice(error instanceof Error ? error.message : "GPU 设置保存失败");
    } finally {
      setGpuSaving(false);
    }
  };
  const testDirector = async () => {
    setWorking(true);
    try { const result = await h3Api.testDirectorSettings({ base_url: director.base_url, model: director.model, api_key: apiKey || undefined }); onNotice(`接口可用，${result.model} 延迟 ${Math.round(result.latency_ms)} ms`); } catch (error) { onNotice(error instanceof Error ? error.message : "接口测试失败"); } finally { setWorking(false); }
  };
  const clearDirector = async () => {
    if (!window.confirm("清除导演接口配置和已保存的 API 密钥？")) return;
    setWorking(true);
    try { setDirector(await h3Api.deleteDirectorSettings()); setApiKey(""); onNotice("导演接口配置已清除"); } catch (error) { onNotice(error instanceof Error ? error.message : "导演接口配置清除失败"); } finally { setWorking(false); }
  };
  const saveRunningHub = async () => {
    setWorking(true);
    try { setRunningHub(await h3Api.updateRunningHubSettings({ enabled: runningHub.enabled, api_key: runningHubApiKey || undefined })); setRunningHubError(""); setRunningHubApiKey(""); onNotice("RunningHub 媒体桥设置已安全保存"); } catch (error) { onNotice(error instanceof Error ? error.message : "RunningHub 设置保存失败"); } finally { setWorking(false); }
  };
  const clearRunningHub = async () => {
    if (!window.confirm("清除 RunningHub 媒体桥配置和已保存的 API 密钥？")) return;
    setWorking(true);
    try { setRunningHub(await h3Api.deleteRunningHubSettings()); setRunningHubApiKey(""); onNotice("RunningHub 媒体桥配置已清除"); } catch (error) { onNotice(error instanceof Error ? error.message : "RunningHub 配置清除失败"); } finally { setWorking(false); }
  };
  const chooseStorage = async () => {
    if (!isTauri()) return onNotice("请在 Windows 桌面应用中选择存储目录");
    const selected = await open({ directory: true, multiple: false });
    if (!selected || Array.isArray(selected)) return;
    try {
      const result = await h3Api.storageMigrationPreflight(selected);
      const message = String(result.message ?? `目标目录：${selected}`);
      if (!window.confirm(`存储迁移预检已通过。\n${message}\n\n现在迁移视频库和状态数据？`)) return;
      const migrated = await h3Api.migrateStorage(selected);
      const refreshed = await loadStorage();
      onNotice(refreshed ? String(migrated.message ?? "视频库迁移完成") : "视频库迁移完成，但运行数据刷新失败，请重新读取");
    } catch (error) { onNotice(error instanceof Error ? error.message : "存储迁移失败"); }
  };
  const createBackup = async () => {
    setWorking(true);
    try {
      const created = await h3Api.createBackup() as BackupSummary;
      const createdWithTime = { ...created, created_at: created.created_at ?? new Date().toISOString() };
      setBackups((current) => [createdWithTime, ...current.filter((backup) => backup.id !== created.id)]);
      setSelectedBackup(createdWithTime.id);
      setBackupsError("");
      onNotice("状态数据库备份已创建");
    } catch (error) { onNotice(error instanceof Error ? error.message : "备份创建失败"); } finally { setWorking(false); }
  };
  const restoreBackup = async () => {
    if (!selectedBackup) return onNotice("请选择一个备份");
    if (!window.confirm(`恢复备份 ${selectedBackup}？当前数据库会先自动备份，运行中的生成任务必须为空。`)) return;
    setWorking(true);
    try { await h3Api.restoreBackup(selectedBackup); onNotice("备份恢复完成，请重新启动 H3 Studio"); } catch (error) {
      const message = error instanceof Error ? error.message : "备份恢复失败";
      onNotice(message.includes("idle generation queue") ? "请等待生成队列完成后再恢复备份" : message);
    } finally { setWorking(false); }
  };

  const dataRoot = storage?.data_root ?? storage?.state_root;
  const modelRoot = storage?.model_root ?? storage?.managed_model_dir;
  const cacheRoot = storage?.cache_root ?? childStoragePath(dataRoot, "cache");
  const logsRoot = storage?.logs_root ?? childStoragePath(dataRoot, "logs");
  const backupRoot = storage?.backup_root ?? childStoragePath(dataRoot, "backups");
  const trashRoot = storage?.trash_root ?? childStoragePath(storage?.library_root, ".trash");
  const freeBytes = firstFiniteNumber(storage?.free_bytes, storage?.library_free_bytes, storage?.data_free_bytes);
  const totalBytes = firstFiniteNumber(storage?.total_bytes, storage?.library_total_bytes, storage?.data_total_bytes);
  const usedBytes = freeBytes != null && totalBytes != null ? Math.max(0, totalBytes - freeBytes) : undefined;
  const usedPercent = usedBytes != null && totalBytes ? Math.min(100, Math.max(0, usedBytes / totalBytes * 100)) : undefined;
  const freePercent = freeBytes != null && totalBytes ? Math.min(100, Math.max(0, freeBytes / totalBytes * 100)) : undefined;
  const capacityTone = freePercent != null && freePercent < 5 ? "is-danger" : freePercent != null && freePercent < 10 ? "is-warning" : "";
  const latestBackup = backups[0];
  const latestBackupDate = backupDateValue(latestBackup);
  const selectedBackupRecord = backups.find((backup) => backup.id === selectedBackup);
  const gpuSelectionDirty = Boolean(gpuSettings && gpuSelector !== gpuSettings.selector);
  const gpuSelectorKnown = gpuSelector === "auto" || Boolean(gpuSettings?.devices.some((device) =>
    String(device.index) === gpuSelector || device.uuid.toLowerCase() === gpuSelector.toLowerCase(),
  ));
  const activeGpu = gpuSettings?.selected_device;

  return (
    <main className="workspace-view">
      <PageHeading eyebrow="SETTINGS" title="设置" description="本地存储、生成 GPU、隐私和导演接口" />
      <div className="settings-grid">
        <section className="settings-section settings-section--storage">
          <div className="subsection-heading storage-heading">
            <div><FolderOpen size={17} /><span><strong>视频库与运行数据</strong><small>本地目录、磁盘容量与数据库恢复点</small></span></div>
            <div className="storage-heading__actions">
              <b className={`status-label ${storage ? "is-done" : storageLoading ? "is-running" : ""}`}>{storage ? storageModeLabel(storage.mode) : serviceReady ? "等待数据" : "服务离线"}</b>
              <IconButton label="刷新运行数据" disabled={!serviceReady || storageLoading || backupsLoading} onClick={() => { void refreshStorageData(); }}><RefreshCw className={storageLoading || backupsLoading ? "spin" : undefined} size={14} /></IconButton>
            </div>
          </div>

          {!serviceReady ? (
            <div className="storage-inline-state is-warning" role="status"><CircleAlert size={18} /><span><strong>本地服务未连接</strong><small>连接恢复后会自动读取视频库、容量和备份数据。</small></span></div>
          ) : (
            <>
              {storageError ? <div className="storage-inline-state is-error" role="alert"><CircleAlert size={18} /><span><strong>{storage ? "运行数据可能已过期" : "运行数据读取失败"}</strong><small>{storageError}</small></span><button className="text-button" type="button" disabled={storageLoading} onClick={() => { void loadStorage(); }}><RefreshCw size={14} />重新读取</button></div> : null}

              {storageLoading && !storage ? (
                <div className="storage-loading" role="status"><LoaderCircle className="spin" size={20} /><span><strong>正在读取本地存储</strong><small>正在核对目录和磁盘容量</small></span></div>
              ) : storage ? (
                <>
                  <div className={`storage-overview ${capacityTone}`}>
                    <div className="storage-overview__metric storage-overview__metric--usage">
                      <span><HardDrive size={14} />磁盘使用</span>
                      <strong>{formatStorageBytes(usedBytes)} <small>/ {formatStorageBytes(totalBytes)}</small></strong>
                      <div className="storage-meter" role="progressbar" aria-label="视频库磁盘使用率" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(usedPercent ?? 0)}><span style={{ width: `${usedPercent ?? 0}%` }} /></div>
                      <small>{usedPercent != null ? `${usedPercent.toFixed(1)}% 已使用` : "容量统计不可用"}</small>
                    </div>
                    <div className="storage-overview__metric"><span>可用空间</span><strong>{formatStorageBytes(freeBytes)}</strong><small>{freePercent != null ? `${freePercent.toFixed(1)}% 可用` : "读取中"}</small></div>
                    <div className="storage-overview__metric"><span>数据库备份</span><strong>{backupsLoading && !backups.length ? "读取中" : `${backups.length} 个`}</strong><small>{latestBackupDate ? `最近 ${formatCompactDateTime(latestBackupDate)}` : backupsError ? "列表读取失败" : "尚无恢复点"}</small></div>
                  </div>

                  <div className="storage-path-list" aria-label="本地运行目录">
                    <SettingPath label="视频库" value={storage.library_root} onNotice={onNotice} />
                    <SettingPath label="状态数据库" value={storage.database_path ?? storage.state_root} onNotice={onNotice} />
                    <SettingPath label="模型库" value={modelRoot} onNotice={onNotice} />
                    <SettingPath label="缓存" value={cacheRoot} onNotice={onNotice} />
                    <SettingPath label="数据根目录" value={dataRoot} onNotice={onNotice} />
                    <SettingPath label="日志" value={logsRoot} onNotice={onNotice} />
                    <SettingPath label="备份目录" value={backupRoot} onNotice={onNotice} />
                    <SettingPath label="回收站" value={trashRoot} onNotice={onNotice} />
                  </div>
                </>
              ) : null}

              <div className="storage-backups">
                <div className="storage-backups__heading"><span><strong>数据库备份</strong><small>恢复前会先自动创建安全备份</small></span><b>{backups.length} 个恢复点</b></div>
                {backupsError ? <div className="storage-backups__error" role="alert"><CircleAlert size={15} /><span>{backupsError}</span><button className="text-button" type="button" disabled={backupsLoading} onClick={() => { void loadBackups(); }}><RefreshCw size={13} />重试</button></div> : null}
                <div className="storage-backups__controls">
                  <select aria-label="选择数据库备份" value={selectedBackup} disabled={backupsLoading || !backups.length} onChange={(event) => setSelectedBackup(event.target.value)}>
                    {!backups.length ? <option value="">{backupsLoading ? "正在读取备份…" : backupsError ? "备份列表不可用" : "尚无备份"}</option> : null}
                    {backups.map((backup) => <option key={backup.id} value={backup.id}>{formatCompactDateTime(backupDateValue(backup))} · {formatStorageBytes(backup.size_bytes)}</option>)}
                  </select>
                  <button className="text-button" type="button" disabled={working || backupsLoading} onClick={() => { void createBackup(); }}><Save size={14} />立即备份</button>
                  <button className="text-button" type="button" disabled={working || backupsLoading || !selectedBackup} onClick={() => { void restoreBackup(); }}><RefreshCw size={14} />恢复</button>
                </div>
                {selectedBackupRecord ? <code className="storage-backups__selected" title={selectedBackupRecord.path ?? selectedBackupRecord.id}>{selectedBackupRecord.id}</code> : null}
              </div>

              <div className="settings-actions storage-actions"><button className="text-button" type="button" disabled={working || storageLoading} onClick={() => { void chooseStorage(); }}><Folder size={15} />更改视频库位置</button><span>{storageCheckedAt ? `更新于 ${formatCompactDateTime(storageCheckedAt)}` : "等待首次读取"}</span></div>
            </>
          )}
        </section>

        <section className="settings-section" aria-labelledby="gpu-settings-title">
          <div className="subsection-heading">
            <div><Cpu size={17} /><span><strong id="gpu-settings-title">生成 GPU</strong><small>每个生成任务只使用一张物理 GPU，不进行跨卡并行</small></span></div>
            <b className={`status-label ${serviceReady && gpuSettings?.restart_required ? "is-running" : serviceReady && gpuSettings ? "is-done" : ""}`}>{!serviceReady ? "服务离线" : gpuSettings?.restart_required ? "等待重启" : gpuSettings ? "已读取" : "读取中"}</b>
          </div>

          {!serviceReady ? <div className="storage-inline-state is-warning" role="status"><CircleAlert size={18} /><span><strong>本地服务尚未连接</strong><small>连接恢复后会读取 NVIDIA GPU 与当前绑定状态。</small></span></div> : gpuError ? <div className="storage-inline-state is-error" role="alert"><CircleAlert size={18} /><span><strong>GPU 设置暂不可用</strong><small>{gpuError}</small></span><button className="text-button" type="button" disabled={gpuLoading} onClick={() => { void loadGpuSettings(); }}><RefreshCw size={14} />重试</button></div> : null}

          {gpuLoading && !gpuSettings ? <div className="storage-loading" role="status"><LoaderCircle className="spin" size={20} /><span><strong>正在读取 NVIDIA GPU</strong><small>正在获取物理序号、UUID 与当前显存。</small></span></div> : gpuSettings ? <>
            <div className="form-grid">
              <label className="span-two">生成设备
                <select aria-label="选择生成 GPU" value={gpuSelector} disabled={!serviceReady || gpuSaving} onChange={(event) => setGpuSelector(event.target.value)}>
                  <option value="auto">自动选择（优先当前空闲显存）</option>
                  {!gpuSelectorKnown ? <option value={gpuSelector}>已保存但当前未检测到 · {gpuSelector}</option> : null}
                  <optgroup label="按物理序号选择">
                    {gpuSettings.devices.map((device) => <option key={`index-${device.uuid}`} value={String(device.index)}>物理序号 {device.index} · {device.name} · {formatGpuMemory(device.memory_total_mib)}</option>)}
                  </optgroup>
                  <optgroup label="按 GPU UUID 选择">
                    {gpuSettings.devices.map((device) => <option key={`uuid-${device.uuid}`} value={device.uuid}>UUID {device.uuid} · {device.name}</option>)}
                  </optgroup>
                </select>
              </label>
            </div>

            {gpuSettings.devices.length ? <div className="policy-list" aria-label="可用 NVIDIA GPU">
              {gpuSettings.devices.map((device) => {
                const isActive = activeGpu?.uuid.toLowerCase() === device.uuid.toLowerCase();
                return <article className="setting-toggle" key={device.uuid}><span><strong>GPU {device.index} · {device.name}</strong><small>显存 {formatGpuMemory(device.memory_total_mib)} · 当前空闲 {formatGpuMemory(device.memory_free_mib)} · {device.uuid}</small></span><b className={`status-label ${isActive ? "is-done" : ""}`}>{isActive ? "当前进程" : "可选择"}</b></article>;
              })}
            </div> : <div className="settings-inline-error" role="status"><CircleAlert size={14} /><span><strong>未检测到 NVIDIA GPU</strong><small>可以保留自动选择；请检查 NVIDIA 驱动与 nvidia-smi 是否可用。</small></span></div>}

            {gpuSettings.reason ? <div className="settings-inline-error" role="status"><CircleAlert size={14} /><span><strong>当前绑定说明</strong><small>{gpuSettings.reason}</small></span></div> : null}
            <div className="storage-inline-state is-warning" role="status"><CircleAlert size={18} /><span><strong>{gpuSelectionDirty ? "选择尚未保存" : gpuSettings.restart_required ? "已保存，等待完整重启" : "切换设备需要完整重启"}</strong><small>保存后必须完整退出并重新启动 H3 Studio；仅刷新页面不会切换 GPU。当前进程绑定：{activeGpu ? `物理 GPU ${activeGpu.index} · ${activeGpu.name}` : gpuSettings.effective_visible_device ?? "尚未绑定"}。</small></span></div>
            <div className="settings-actions"><span>逻辑设备固定为 {gpuSettings.logical_device}，单任务单卡执行</span><button className="primary-button compact" type="button" disabled={!serviceReady || gpuSaving || !gpuSelectionDirty} onClick={() => { void saveGpuSettings(); }}>{gpuSaving ? <LoaderCircle className="spin" size={15} /> : <Save size={15} />}保存 GPU 设置</button></div>
          </> : null}
        </section>

        <section className="settings-section">
          <div className="subsection-heading"><div><Settings2 size={17} /><span><strong>OpenAI-compatible 导演接口</strong><small>默认只发送文字，媒体上传必须逐项目授权</small></span></div><label className="switch"><input type="checkbox" aria-label="启用 OpenAI-compatible 导演接口" checked={director.enabled} onChange={(event) => setDirector((current) => ({ ...current, enabled: event.target.checked }))} /><span /></label></div>
          {directorError ? <div className="settings-inline-error" role="alert"><CircleAlert size={14} /><span><strong>导演接口暂未读取</strong><small>{directorError}</small></span></div> : null}
          <div className="form-grid"><label>接口地址<input value={director.base_url} placeholder="https://example.com/v1" onChange={(event) => setDirector((current) => ({ ...current, base_url: event.target.value }))} /></label><label>模型<input value={director.model} placeholder="模型名称" onChange={(event) => setDirector((current) => ({ ...current, model: event.target.value }))} /></label><label className="span-two">API 密钥<input type="password" value={apiKey} placeholder={director.has_api_key ? "已安全保存，留空保持不变" : "输入后保存到 Windows 凭据管理器"} onChange={(event) => setApiKey(event.target.value)} /></label></div>
          <div className="settings-actions"><button className="text-button" type="button" disabled={working} onClick={() => { void testDirector(); }}><ExternalLink size={15} />测试连接</button><button className="text-button" type="button" disabled={working || (!director.has_api_key && !director.base_url && !director.model)} onClick={() => { void clearDirector(); }}><Trash2 size={15} />清除配置</button><button className="primary-button compact" type="button" disabled={working} onClick={() => { void saveDirector(); }}>{working ? <LoaderCircle className="spin" size={15} /> : <Save size={15} />}保存</button></div>
        </section>

        <section className="settings-section">
          <div className="subsection-heading"><div><Settings2 size={17} /><span><strong>RunningHub 媒体桥</strong><small>仅在提示词助手主动开启图片分析时上传所选图片</small></span></div><label className="switch"><input type="checkbox" aria-label="启用 RunningHub 媒体桥" checked={runningHub.enabled} onChange={(event) => setRunningHub((current) => ({ ...current, enabled: event.target.checked }))} /><span /></label></div>
          {runningHubError ? <div className="settings-inline-error" role="alert"><CircleAlert size={14} /><span><strong>RunningHub 设置暂未读取</strong><small>{runningHubError}；本地存储数据不受影响。</small></span></div> : null}
          <div className="form-grid"><label className="span-two">上传端点<input value={runningHub.upload_endpoint} readOnly aria-label="RunningHub 上传端点" /></label><label className="span-two">API 密钥<input type="password" value={runningHubApiKey} placeholder={runningHub.has_api_key ? "已安全保存，留空保持不变" : "输入后保存到 Windows 凭据管理器"} onChange={(event) => setRunningHubApiKey(event.target.value)} /></label></div>
          <div className="settings-actions"><span>{runningHub.has_api_key ? "密钥已安全保存" : "尚未保存 API 密钥"}</span><button className="text-button" type="button" disabled={working || !runningHub.has_api_key} onClick={() => { void clearRunningHub(); }}><Trash2 size={15} />清除配置</button><button className="primary-button compact" type="button" disabled={working} onClick={() => { void saveRunningHub(); }}>{working ? <LoaderCircle className="spin" size={15} /> : <Save size={15} />}保存</button></div>
        </section>

        <section className="settings-section">
          <div className="subsection-heading"><div><ShieldCheck size={17} /><span><strong>隐私与处理策略</strong><small>以下为当前产品固定策略，不是可切换设置</small></span></div></div>
          <div className="policy-list" aria-label="隐私与处理策略">
            <article className="setting-toggle"><span><strong>远程文字扩写</strong><small>只有启用并主动使用导演接口时，才会发送提示词文本</small></span><b className="status-label">按需</b></article>
            <article className="setting-toggle"><span><strong>参考媒体上传</strong><small>默认不上传本地图片、视频、音频或文件路径</small></span><b className="status-label is-done">本地保留</b></article>
            <article className="setting-toggle"><span><strong>生成结果质检</strong><small>由本地流程检查黑帧、冻结、音画同步和音频削波</small></span><b className="status-label is-done">本地执行</b></article>
          </div>
        </section>
      </div>
    </main>
  );
}

function SettingPath({ label, value, onNotice }: { label: string; value?: string; onNotice: (message: string) => void }) {
  const displayValue = value?.trim() || "暂未返回";
  const copyable = Boolean(value?.trim());
  const copy = async () => {
    if (!copyable || !value) return;
    if (!navigator.clipboard) return onNotice("当前环境不支持剪贴板访问");
    try {
      await navigator.clipboard.writeText(value);
      onNotice(`${label}路径已复制`);
    } catch {
      onNotice(`${label}路径复制失败`);
    }
  };
  return <div className="setting-path"><span>{label}</span><code className={copyable ? "" : "is-empty"} title={displayValue}>{displayValue}</code><IconButton label={`复制${label}路径`} disabled={!copyable} onClick={() => { void copy(); }}><Copy size={14} /></IconButton></div>;
}

export function DiagnosticsView({ serviceReady, engineReady, onNotice }: { serviceReady: boolean; engineReady: boolean; onNotice: (message: string) => void }) {
  const [diagnostics, setDiagnostics] = useState<Record<string, unknown>>({});
  const [capabilities, setCapabilities] = useState<Record<string, unknown>>({});
  const [recovery, setRecovery] = useState<Record<string, unknown>>({});
  const [loading, setLoading] = useState(false);
  const [hasLoaded, setHasLoaded] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [recoveryError, setRecoveryError] = useState<string | null>(null);
  const [checkedAt, setCheckedAt] = useState<string | null>(null);
  const refresh = useCallback(async () => {
    if (!serviceReady) return;
    setLoading(true);
    setLoadError(null);
    setRecoveryError(null);
    try {
      const [d, c, recoveryResult] = await Promise.all([
        h3Api.diagnostics(),
        h3Api.capabilities(),
        h3Api.scanRecovery().then((value) => ({ value, error: null as string | null })).catch((error) => ({ value: {}, error: error instanceof Error ? error.message : "恢复扫描失败" })),
      ]);
      setDiagnostics(d);
      setCapabilities(c);
      setRecovery(recoveryResult.value);
      setRecoveryError(recoveryResult.error);
      setCheckedAt(new Date().toISOString());
    } catch (error) {
      const message = error instanceof Error ? error.message : "诊断信息读取失败";
      setLoadError(message);
      onNotice(message);
    } finally {
      setLoading(false);
      setHasLoaded(true);
    }
  }, [onNotice, serviceReady]);
  useEffect(() => { void refresh(); }, [refresh]);
  const report = JSON.stringify({ generated_at: new Date().toISOString(), official_prompt_commit: OFFICIAL_PROMPT_COMMIT, service_ready: serviceReady, engine_ready: engineReady, capabilities, diagnostics, recovery }, null, 2);
  const exportReport = () => { const blob = new Blob([report], { type: "application/json" }); const url = URL.createObjectURL(blob); const link = document.createElement("a"); link.href = url; link.download = `H3-Studio-Diagnostics-${new Date().toISOString().slice(0, 10)}.json`; link.click(); URL.revokeObjectURL(url); };
  const issues = Array.isArray(diagnostics.issues) ? diagnostics.issues : [];
  const modes = Array.isArray(capabilities.modes) ? capabilities.modes.map(String) : [];
  const nativeOutput = asRecord(capabilities.native_output);
  const referenceLimits = asRecord(capabilities.reference_limits);
  const engineCapabilities = asRecord(capabilities.engine);
  const backend = asRecord(diagnostics.backend);
  const storage = asRecord(diagnostics.storage);
  const gpu = asRecord(diagnostics.gpu);
  const orphanCount = Number(recovery.orphan_count ?? 0);
  const missingCount = Number(recovery.missing_count ?? 0);
  const recoveryTruncated = recovery.truncated === true;
  const issueCount = issues.length
    + Number(Boolean(loadError))
    + Number(Boolean(recoveryError))
    + Number(orphanCount > 0)
    + Number(missingCount > 0)
    + Number(recoveryTruncated);
  const attentionBackend = String(engineCapabilities.attention_backend ?? engineCapabilities.attention ?? "由引擎自动选择");

  return (
    <main className="workspace-view">
      <PageHeading eyebrow="DIAGNOSTICS" title="诊断" description="运行时、模型、存储和恢复中心" actions={<><button className="text-button" type="button" disabled={!serviceReady || loading} onClick={() => { void refresh(); }}>{loading ? <LoaderCircle className="spin" size={15} /> : <RefreshCw size={15} />}重新检测</button><button className="text-button" type="button" onClick={exportReport}><FileArchive size={15} />导出诊断包</button></>} />
      <div className="diagnostic-summary">
        <article><span className={serviceReady ? "is-good" : "is-warn"}>{serviceReady ? <Check size={18} /> : <CircleAlert size={18} />}</span><div><small>本地服务</small><strong>{serviceReady ? "已连接" : "未连接"}</strong></div></article>
        <article><span className={engineReady ? "is-good" : "is-warn"}>{engineReady ? <Check size={18} /> : <Wrench size={18} />}</span><div><small>推理引擎</small><strong>{engineReady ? "已就绪" : "加载中"}</strong></div></article>
        <article><span className={issueCount ? "is-warn" : "is-good"}>{issueCount ? <CircleAlert size={18} /> : <ShieldCheck size={18} />}</span><div><small>需要关注</small><strong>{issueCount} 项</strong></div></article>
        <article><span className="is-good"><Database size={18} /></span><div><small>官方提示词基线</small><strong>{OFFICIAL_PROMPT_COMMIT.slice(0, 12)}</strong></div></article>
      </div>

      {!serviceReady ? <section className="workbench-gate is-error" role="alert"><CircleAlert size={17} /><span><strong>无法读取诊断数据</strong><small>本地服务恢复连接后可重新检测</small></span></section> : loading && !hasLoaded ? <section className="workbench-gate" role="status"><LoaderCircle className="spin" size={17} /><span><strong>正在收集诊断数据</strong><small>检查运行时、模型、存储和恢复记录</small></span></section> : null}
      {loadError ? <section className="workbench-gate is-error" role="alert"><CircleAlert size={17} /><span><strong>诊断信息读取失败</strong><small>{loadError}</small></span><button className="text-button" type="button" onClick={() => { void refresh(); }}><RefreshCw size={14} />重试</button></section> : null}
      {recoveryError ? <section className="workbench-gate is-error" role="alert"><CircleAlert size={17} /><span><strong>恢复扫描未完成</strong><small>{recoveryError}</small></span></section> : null}

      <div className="diagnostic-grid">
        <section>
          <div className="subsection-heading"><div><Wrench size={17} /><span><strong>能力与回退摘要</strong><small>当前运行时实际公开的生成能力</small></span></div></div>
          <dl className="diagnostic-facts"><div><dt>生成模式</dt><dd>{modes.length ? `${modes.length} 种 · ${modes.join(" / ")}` : "等待检测"}</dd></div><div><dt>原生输出</dt><dd>{nativeOutput.fps ? `${nativeOutput.fps} FPS · ${nativeOutput.audio_hz ?? "--"} Hz` : "等待检测"}</dd></div><div><dt>参考素材上限</dt><dd>{referenceLimits.total ? `${referenceLimits.total} 个 · 图片 ${referenceLimits.pictures ?? "--"} / 视频 ${referenceLimits.videos ?? "--"} / 音频 ${referenceLimits.audio ?? "--"}` : "等待检测"}</dd></div><div><dt>注意力后端</dt><dd>{attentionBackend}</dd></div></dl>
          <details className="diagnostic-raw"><summary>查看原始能力数据</summary><pre>{JSON.stringify(capabilities, null, 2)}</pre></details>
        </section>

        <section>
          <div className="subsection-heading"><div><Database size={17} /><span><strong>恢复中心摘要</strong><small>只报告异常文件，不会自动删除或收养</small></span></div></div>
          <div className="recovery-summary"><article className={orphanCount ? "is-warn" : "is-good"}><strong>{orphanCount}</strong><span>个孤儿文件</span></article><article className={missingCount ? "is-warn" : "is-good"}><strong>{missingCount}</strong><span>个缺失文件</span></article><article className={recoveryTruncated ? "is-warn" : "is-good"}><strong>{recoveryTruncated ? "未完成" : "完整"}</strong><span>扫描范围</span></article></div>
          <details className="diagnostic-raw"><summary>查看原始恢复数据</summary><pre>{JSON.stringify(recovery, null, 2)}</pre></details>
        </section>

        <section className="span-two">
          <div className="subsection-heading"><div><Settings2 size={17} /><span><strong>运行环境摘要</strong><small>导出诊断包时会包含完整原始数据</small></span></div></div>
          <dl className="diagnostic-facts diagnostic-facts--wide"><div><dt>后端</dt><dd>{String(backend.version ?? "--")} · Python {String(backend.python ?? "--")}</dd></div><div><dt>GPU</dt><dd>{String(gpu.name ?? gpu.device ?? "等待检测")}</dd></div><div><dt>存储模式</dt><dd>{String(storage.mode ?? "--")}</dd></div><div><dt>可用空间</dt><dd>{formatBytes(typeof storage.free_bytes === "number" ? storage.free_bytes : undefined)}</dd></div><div><dt>检测时间</dt><dd><Clock3 size={13} />{checkedAt ? formatDateTime(checkedAt) : "尚未检测"}</dd></div></dl>
          <details className="diagnostic-raw"><summary>查看完整诊断 JSON</summary><pre>{JSON.stringify(diagnostics, null, 2)}</pre></details>
        </section>
      </div>
    </main>
  );
}
