import {
  Activity,
  CheckCircle2,
  ChevronDown,
  CircleAlert,
  ClipboardList,
  Clock3,
  Copy,
  Download,
  Film,
  LoaderCircle,
  RefreshCw,
  RotateCcw,
  Search,
  Square,
  Trash2,
} from "lucide-react";
import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import type { RuntimeEventRecord } from "../hooks/useH3Runtime";
import { h3Api } from "../lib/api";
import { isPreviewableVideoPath } from "../lib/product";
import type { HardwareSnapshot, JobRecord, LibraryOutput } from "../types";

export const asRecord = (value: unknown): Record<string, unknown> => (
  value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {}
);

export const clampPercent = (value: number | null | undefined) => Math.max(0, Math.min(100, Number(value ?? 0)));

export const formatBytes = (bytes: number | null | undefined) => {
  if (bytes == null) return "--";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = Math.max(0, bytes);
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(unit >= 3 ? 1 : 0)} ${units[unit]}`;
};

export const jobStatusLabel = (status: string) => ({
  queued: "等待中",
  running: "生成中",
  completed: "已完成",
  failed: "失败",
  canceled: "已取消",
  interrupted: "已中断",
}[status] ?? status);

export const jobProgress = (job: JobRecord) => Math.round(clampPercent(Number(job.progress ?? 0) * 100));

export const jobTitle = (job: JobRecord) => {
  const prompt = job.request?.prompt?.trim();
  if (!prompt) return `任务 ${job.id.slice(0, 8)}`;
  return prompt.length > 42 ? `${prompt.slice(0, 42)}…` : prompt;
};

export function IconButton({ label, children, onClick, disabled = false, tone }: {
  label: string;
  children: ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  tone?: "danger" | "accent";
}) {
  return <button className={`icon-button${tone ? ` is-${tone}` : ""}`} type="button" title={label} aria-label={label} disabled={disabled} onClick={onClick}>{children}</button>;
}

export function PageHeading({ eyebrow, title, description, actions }: {
  eyebrow: string;
  title: string;
  description?: string;
  actions?: ReactNode;
}) {
  return (
    <header className="page-heading">
      <div><span>{eyebrow}</span><h1>{title}</h1>{description ? <p>{description}</p> : null}</div>
      {actions ? <div className="page-heading__actions">{actions}</div> : null}
    </header>
  );
}

export function HardwareStrip({ snapshot, error, compact = false }: {
  snapshot: HardwareSnapshot | null;
  error: string | null;
  compact?: boolean;
}) {
  const gpu = snapshot?.gpu.devices[0];
  const disk = snapshot?.disks[0];
  const vram = gpu?.memory_total_mib && gpu.memory_used_mib != null
    ? `${(gpu.memory_used_mib / 1024).toFixed(1)} / ${(gpu.memory_total_mib / 1024).toFixed(1)} GB`
    : "--";
  const diskUsage = disk?.usage_percent == null ? "--" : `${Math.round(disk.usage_percent)}%`;
  const power = gpu?.power_draw_w == null
    ? "--"
    : `${Math.round(gpu.power_draw_w)}${gpu.power_limit_w == null ? " W" : ` / ${Math.round(gpu.power_limit_w)} W`}`;
  const fan = gpu?.fan_percent == null ? "--" : `${Math.round(gpu.fan_percent)}%`;
  const clock = gpu?.graphics_clock_mhz == null ? "--" : `${Math.round(gpu.graphics_clock_mhz)} MHz`;
  const cpuUsage = snapshot?.cpu.usage_percent == null ? "--" : `${Math.round(snapshot.cpu.usage_percent)}%`;
  const gpuUsage = gpu?.utilization_percent == null ? "--" : `${Math.round(gpu.utilization_percent)}%`;
  const memoryUsage = snapshot?.memory.usage_percent == null ? "--" : `${Math.round(snapshot.memory.usage_percent)}%`;
  const temperature = gpu?.temperature_c == null ? "--" : `${Math.round(gpu.temperature_c)}°C`;
  const detail = error ?? `${gpu?.name ?? "GPU"} · 功耗 ${power} · 风扇 ${fan} · 频率 ${clock}`;
  const systemState = error ? "监控异常" : snapshot ? "系统正常" : "读取中";

  if (compact) {
    return (
      <details className="hardware-strip hardware-strip--compact" title={detail}>
        <summary className="hardware-strip__summary" aria-label={`系统资源：GPU ${gpuUsage}，显存 ${vram}，${systemState}`}>
          <span><small>GPU</small><strong>{gpuUsage}</strong></span>
          <span><small>显存</small><strong>{vram}</strong></span>
          <span className={`hardware-strip__health${error ? " is-error" : ""}`}><small>系统</small><strong>{systemState}</strong></span>
          <ChevronDown className="hardware-strip__chevron" size={14} />
        </summary>
        <div className="hardware-strip__details">
          <span><small>CPU</small><strong>{cpuUsage}</strong></span>
          <span title="整台电脑的系统内存占用，不是当前视频播放器进程"><small>系统内存</small><strong>{memoryUsage}</strong></span>
          <span><small>温度</small><strong>{temperature}</strong></span>
          <span><small>功耗</small><strong>{power}</strong></span>
          <span><small>风扇</small><strong>{fan}</strong></span>
          <span><small>频率</small><strong>{clock}</strong></span>
          <span><small>磁盘</small><strong>{diskUsage}</strong></span>
        </div>
      </details>
    );
  }

  return (
    <div className="hardware-strip" aria-label={`系统资源监控：GPU ${gpuUsage}，显存 ${vram}，CPU ${cpuUsage}，系统内存 ${memoryUsage}，温度 ${temperature}，磁盘 ${diskUsage}`} title={detail}>
      <span><small>GPU</small><strong>{gpuUsage}</strong></span>
      <span><small>显存</small><strong>{vram}</strong></span>
      <span className="hardware-strip__cpu"><small>CPU</small><strong>{cpuUsage}</strong></span>
      <span title="整台电脑的系统内存占用，不是当前视频播放器进程"><small>系统内存</small><strong>{memoryUsage}</strong></span>
      <span className="hardware-strip__temperature"><small>温度</small><strong>{temperature}</strong></span>
      <span className="hardware-strip__power"><small>功耗</small><strong>{power}</strong></span>
      <span className="hardware-strip__fan"><small>风扇</small><strong>{fan}</strong></span>
      <span className="hardware-strip__clock"><small>频率</small><strong>{clock}</strong></span>
      <span className="hardware-strip__disk"><small>磁盘</small><strong>{diskUsage}</strong></span>
    </div>
  );
}

export function ResultPreview({ job, libraryOutput, compact = false }: { job?: JobRecord; libraryOutput?: LibraryOutput | null; compact?: boolean }) {
  const files = job?.output?.generated_files ?? [];
  const videoIndex = files.findIndex(isPreviewableVideoPath);
  const previewIdentity = libraryOutput?.id ?? `${job?.id ?? "job"}-${videoIndex}`;
  const [mediaFailed, setMediaFailed] = useState(false);
  const [retryVersion, setRetryVersion] = useState(0);
  useEffect(() => {
    setMediaFailed(false);
    setRetryVersion(0);
  }, [previewIdentity]);
  if (!libraryOutput && (!job || videoIndex < 0)) return null;
  const sameJob = !libraryOutput || libraryOutput.job_id === job?.id;
  const metrics = asRecord(sameJob ? job?.output?.metrics : null);
  const request = libraryOutput
    ? libraryOutput.request ?? (sameJob ? job?.request : undefined)
    : job?.request;
  const source = libraryOutput
    ? h3Api.libraryOutputMediaUrl(libraryOutput.id)
    : job && videoIndex >= 0
      ? h3Api.mediaUrl(job.id, videoIndex)
      : "";
  const previewKey = `${previewIdentity}-${retryVersion}`;
  return (
    <section className={`result-preview ${compact ? "is-compact" : ""}`} aria-label="最新视频结果">
      <div className="section-heading compact">
        <div><span>PREVIEW</span><h2>最新生成结果</h2></div>
        <small>{request?.width ?? 864} × {request?.height ?? 480} · {request?.frame_count ?? 124} 帧 · {String(metrics.turbo_lora_variant ?? request?.sampling_preset ?? "standard")}</small>
      </div>
      {mediaFailed ? (
        <div className="result-preview__state"><CircleAlert size={20} /><span>视频媒体暂时无法读取</span><button className="text-button" type="button" onClick={() => { setMediaFailed(false); setRetryVersion((value) => value + 1); }}><RefreshCw size={15} />重新加载</button></div>
      ) : (
        <video key={previewKey} controls playsInline preload="metadata" src={`${source}#t=0.001`} onError={() => setMediaFailed(true)}>
          当前浏览器无法播放该视频。
        </video>
      )}
    </section>
  );
}

export function QueuePanel({ jobs, refreshJobs, compact = false }: { jobs: JobRecord[]; refreshJobs: () => Promise<void>; compact?: boolean }) {
  const visibleJobs = jobs.slice(0, compact ? 4 : 8);
  return (
    <section className={`queue-panel${compact ? " is-compact" : ""}`}>
      <div className="queue-heading">
        <div><span>QUEUE</span><h2>生成队列</h2>{compact && jobs.length > visibleJobs.length ? <small>最近 {visibleJobs.length} / {jobs.length} 项</small> : null}</div>
        <button className="text-button" type="button" onClick={() => { void refreshJobs(); }}><RefreshCw size={15} />刷新</button>
      </div>
      {visibleJobs.length ? (
        <div className="job-list">
          {visibleJobs.map((job) => {
            const progress = jobProgress(job);
            const active = ["queued", "running"].includes(job.status);
            return (
              <div className="job-row" key={job.id}>
                <span className={`job-icon job-icon--${job.status}`}>
                  {job.status === "running" ? <LoaderCircle className="spin" size={17} /> : job.status === "completed" ? <CheckCircle2 size={17} /> : job.status === "queued" ? <Clock3 size={17} /> : <CircleAlert size={17} />}
                </span>
                <span className="job-copy"><strong>{jobTitle(job)}</strong><small>{job.request?.width ?? 864} × {job.request?.height ?? 480} · {jobStatusLabel(job.status)}{job.stage ? ` · ${job.stage}` : ""}</small></span>
                <span className="job-progress"><span style={{ width: `${progress}%` }} /></span>
                <b>{progress}%</b>
                {active ? <IconButton label="取消任务" onClick={() => { void h3Api.cancelJob(job.id).then(refreshJobs); }}><Square size={15} /></IconButton>
                  : ["failed", "canceled", "interrupted"].includes(job.status) ? <IconButton label="重试任务" onClick={() => { void h3Api.retryJob(job.id).then(refreshJobs); }}><RotateCcw size={15} /></IconButton>
                    : <span className="job-done"><CheckCircle2 size={15} /></span>}
              </div>
            );
          })}
        </div>
      ) : <div className="empty-state compact"><Film size={20} /><span>还没有生成任务</span></div>}
    </section>
  );
}

type RuntimeLogLine = {
  key: string;
  jobId: string;
  time: string;
  phase: string;
  message: string;
  tone: "normal" | "success" | "warning" | "error";
};

const formatSeconds = (value: unknown) => {
  const seconds = Number(value);
  if (!Number.isFinite(seconds)) return "--";
  return seconds < 60 ? `${seconds.toFixed(1)} 秒` : `${Math.floor(seconds / 60)} 分 ${Math.round(seconds % 60)} 秒`;
};

const requestDeliverySize = (request: Record<string, unknown>) => {
  const width = Number(request.width ?? 0);
  const height = Number(request.height ?? 0);
  if (request.delivery_preset === "720p_cover") return width > height ? [1280, 720] : [720, 1280];
  if (width === 1280 && height === 704) return [1280, 720];
  if (width === 704 && height === 1280) return [720, 1280];
  return [width, height];
};

const translateRuntimeMessage = (message: string) => {
  const denoising = message.match(/^H3 denoising (\d+)\/(\d+)$/i);
  if (denoising) return `H3 双时钟采样 ${denoising[1]} / ${denoising[2]}`;
  return ({
    "Loading direct MiniMax H3 model": "正在加载 MiniMax H3 模型与 LoRA",
    "Normalizing images and references": "正在规范化图片、视频与音频素材",
    "Encoding H3 prompt and references": "正在编码提示词与参考素材",
    "Decoding H3 video and stereo audio": "正在用 VAE 解码视频与立体声音频",
    "Encoding H.264 video and 32 kHz stereo audio": "正在封装 H.264 视频与 32 kHz 立体声音频",
    "Output finalized": "输出文件已经写入视频库",
  } as Record<string, string>)[message] ?? message;
};

const runtimeLogLine = (event: RuntimeEventRecord): RuntimeLogLine | null => {
  if (event.type === "session.heartbeat") return null;
  const payload = event.payload ?? {};
  const job = asRecord(payload.job) as unknown as JobRecord;
  const output = asRecord(job.output);
  const metrics = asRecord(output.metrics);
  const time = event.created_at ? new Date(event.created_at).toLocaleTimeString("zh-CN", { hour12: false }) : new Date().toLocaleTimeString("zh-CN", { hour12: false });
  const key = event.sequence == null ? `${event.type}-${event.created_at ?? time}` : String(event.sequence);
  const jobId = String(event.job_id ?? job.id ?? "");
  if (event.type === "session.connected") return { key, jobId, time, phase: "系统", message: "本地推理服务与实时日志流已连接", tone: "success" };
  if (event.type === "job.created") return { key, jobId, time, phase: "队列", message: `任务 ${jobId.slice(0, 8)} 已加入本地队列`, tone: "normal" };
  if (event.type === "job.started") {
    const request = asRecord(job.request);
    const [deliveryWidth, deliveryHeight] = requestDeliverySize(request);
    return { key, jobId, time, phase: "启动", message: `开始生成 内部 ${Number(request.width ?? 0)}×${Number(request.height ?? 0)} → 交付 ${deliveryWidth}×${deliveryHeight} · ${Number(request.frame_count ?? 0)} 帧 · ${String(request.sampling_preset ?? "standard")}`, tone: "normal" };
  }
  if (event.type === "job.progress") {
    const phase = String(payload.phase ?? payload.stage ?? "系统");
    return { key, jobId, time, phase: phase === "inference" ? "推理" : phase === "muxing" ? "封装" : phase === "attention_fallback" ? "回退" : "运行", message: translateRuntimeMessage(String(payload.message ?? payload.status ?? payload.stage ?? "任务运行中")), tone: phase === "attention_fallback" ? "warning" : "normal" };
  }
  if (event.type === "job.completed") {
    const attention = String(metrics.effective_attention ?? metrics.requested_attention ?? "auto").toUpperCase();
    const outputSize = metrics.output_width && metrics.output_height ? ` · ${metrics.output_width}×${metrics.output_height}` : "";
    return { key, jobId, time, phase: "完成", message: `总计 ${formatSeconds(metrics.total_seconds)} · 采样 ${formatSeconds(metrics.sampling_seconds)} · VAE ${formatSeconds(metrics.vae_decode_seconds)} · ${attention}${outputSize}`, tone: "success" };
  }
  if (event.type === "job.failed") return { key, jobId, time, phase: "错误", message: String(asRecord(payload.error).message ?? job.error?.message ?? "生成失败"), tone: "error" };
  if (event.type.includes("cancel")) return { key, jobId, time, phase: "取消", message: "任务取消请求已处理", tone: "warning" };
  return null;
};

export function RuntimeLogPanel({ events, jobs, open, onToggle, onClear }: {
  events: RuntimeEventRecord[];
  jobs: JobRecord[];
  open: boolean;
  onToggle: () => void;
  onClear: () => void;
}) {
  const bodyRef = useRef<HTMLDivElement>(null);
  const [query, setQuery] = useState("");
  const [jobFilter, setJobFilter] = useState("all");
  const lines = useMemo(() => events.map(runtimeLogLine).filter((line): line is RuntimeLogLine => line !== null), [events]);
  const filtered = useMemo(() => lines.filter((line) => (jobFilter === "all" || line.jobId === jobFilter) && (!query || `${line.phase} ${line.message}`.toLowerCase().includes(query.toLowerCase()))), [jobFilter, lines, query]);
  const latest = filtered.at(-1) ?? lines.at(-1);
  const active = jobs.find((job) => job.status === "running") ?? jobs.find((job) => job.status === "queued");

  useEffect(() => {
    if (open && bodyRef.current) bodyRef.current.scrollTop = bodyRef.current.scrollHeight;
  }, [filtered.length, open]);

  const logText = filtered.map((line) => `[${line.time}] [${line.phase}]${line.jobId ? ` [${line.jobId}]` : ""} ${line.message}`).join("\n");
  const exportLogs = () => {
    const blob = new Blob([logText], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `h3-studio-${new Date().toISOString().replace(/[:.]/g, "-")}.log`;
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section className={`runtime-log ${open ? "is-open" : ""}`} aria-label="运行日志">
      <div className="runtime-log__bar">
        <button className="runtime-log__toggle" type="button" aria-expanded={open} onClick={onToggle}>
          <ClipboardList size={17} />
          <span><strong>运行日志</strong><small>{latest ? `${latest.phase} · ${latest.message}` : "等待本地推理事件"}</small></span>
          {active ? <b>{active.status === "running" ? <LoaderCircle className="spin" size={13} /> : <Clock3 size={13} />}{jobProgress(active)}%</b> : null}
          <ChevronDown className={open ? "is-open" : ""} size={17} />
        </button>
        <div className="runtime-log__actions">
          <IconButton label="复制筛选日志" disabled={!filtered.length} onClick={() => { void navigator.clipboard?.writeText(logText); }}><Copy size={15} /></IconButton>
          <IconButton label="导出日志文件" disabled={!filtered.length} onClick={exportLogs}><Download size={15} /></IconButton>
          <IconButton label="清空运行日志" disabled={!lines.length} onClick={onClear}><Trash2 size={15} /></IconButton>
        </div>
      </div>
      {open ? (
        <>
          <div className="runtime-log__filters">
            <label><Search size={14} /><input value={query} placeholder="搜索阶段或消息" onChange={(event) => setQuery(event.target.value)} /></label>
            <select aria-label="按任务筛选日志" value={jobFilter} onChange={(event) => setJobFilter(event.target.value)}>
              <option value="all">全部任务</option>
              {jobs.slice(0, 30).map((job) => <option key={job.id} value={job.id}>{job.id.slice(0, 8)} · {jobStatusLabel(job.status)}</option>)}
            </select>
          </div>
          <div className="runtime-log__body" ref={bodyRef} role="log" aria-live="polite">
            {filtered.length ? filtered.map((line) => (
              <div className={`runtime-line runtime-line--${line.tone}`} key={line.key}>
                <time>{line.time}</time><span>{line.phase}</span><code>{line.jobId.slice(0, 8) || "system"}</code><p>{line.message}</p>
              </div>
            )) : <div className="empty-state compact"><Activity size={17} /><span>没有符合筛选条件的日志</span></div>}
          </div>
          <footer className="runtime-log__footer"><span>{active ? `当前任务 ${active.id.slice(0, 8)} · ${jobStatusLabel(active.status)} · ${jobProgress(active)}%` : "当前没有运行中的任务"}</span><span>{filtered.length} / {lines.length} 条记录 · 仅保存在本机</span></footer>
        </>
      ) : null}
    </section>
  );
}
