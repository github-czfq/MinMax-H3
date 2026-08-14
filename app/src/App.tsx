import {
  Boxes,
  CircleAlert,
  Clapperboard,
  Film,
  FolderKanban,
  Library,
  LoaderCircle,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  Settings,
  Stethoscope,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { DiagnosticsView, LibraryView, ModelsView, ProjectsView, SettingsView } from "./components/WorkspaceViews";
import { FirstRunGate } from "./components/FirstRunGate";
import { HardwareStrip, IconButton, RuntimeLogPanel } from "./components/common";
import { StudioView, type StudioReusePreset } from "./components/StudioView";
import { useH3Runtime } from "./hooks/useH3Runtime";
import brandLogo from "./assets/brand-logo.png";
import { h3Api } from "./lib/api";
import { NAVIGATION } from "./lib/product";
import type { FirstRunStatus, GenerationMode, ProjectRecord, WorkspaceSection } from "./types";

const NAV_ICONS = {
  studio: Clapperboard,
  projects: FolderKanban,
  library: Library,
  models: Boxes,
  settings: Settings,
  diagnostics: Stethoscope,
} satisfies Record<WorkspaceSection, typeof Film>;

const NAV_DETAILS = {
  studio: { tone: "mint" },
  projects: { tone: "blue" },
  library: { tone: "coral" },
  models: { tone: "violet" },
  settings: { tone: "amber" },
  diagnostics: { tone: "cyan" },
} satisfies Record<WorkspaceSection, { tone: string }>;

const NAV_GROUPS: Array<{ label: string; items: WorkspaceSection[] }> = [
  { label: "创作", items: ["studio", "projects", "library"] },
  { label: "系统", items: ["models", "settings", "diagnostics"] },
];

const projectItems = (value: { items: ProjectRecord[] } | ProjectRecord[]) => Array.isArray(value) ? value : value.items;
const STUDIO_GENERATION_MODES = new Set<GenerationMode>(["t2v", "first_frame", "last_frame", "first_last_frame", "ref2va"]);

const isStudioGenerationMode = (value: unknown): value is GenerationMode => (
  typeof value === "string" && STUDIO_GENERATION_MODES.has(value as GenerationMode)
);

const sanitizeReusePreset = (preset: StudioReusePreset): StudioReusePreset => {
  const { mode, ...request } = preset.request;
  return {
    ...preset,
    request: isStudioGenerationMode(mode) ? { ...request, mode } : request,
  };
};

async function recoverProject(savedProjectId: string | null): Promise<ProjectRecord> {
  const projects = projectItems(await h3Api.listProjects());
  const existing = projects.find((project) => project.id === savedProjectId) ?? projects[0];
  if (existing) return existing;
  return h3Api.createProject({ name: "默认项目", description: "H3 Studio 自动创建的本地项目" });
}

function App() {
  const runtime = useH3Runtime();
  const [section, setSection] = useState<WorkspaceSection>("studio");
  const [currentProjectId, setCurrentProjectId] = useState("");
  const [currentProjectName, setCurrentProjectName] = useState("");
  const [projectReady, setProjectReady] = useState(false);
  const [projectRecoveryError, setProjectRecoveryError] = useState<string | null>(null);
  const [projectRecoveryVersion, setProjectRecoveryVersion] = useState(0);
  const [reusePreset, setReusePreset] = useState<StudioReusePreset | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [firstRunStatus, setFirstRunStatus] = useState<FirstRunStatus | null>(null);
  const [firstRunLoading, setFirstRunLoading] = useState(false);
  const [firstRunSubmitting, setFirstRunSubmitting] = useState(false);
  const [firstRunError, setFirstRunError] = useState<string | null>(null);
  const [firstRunVersion, setFirstRunVersion] = useState(0);
  const [navCollapsed, setNavCollapsed] = useState(() => localStorage.getItem("h3-nav-collapsed") === "true");
  const recoveryPromise = useRef<Promise<ProjectRecord> | null>(null);
  const recoveryAttempt = useRef(0);
  const activeJobs = useMemo(() => runtime.jobs.filter((job) => ["queued", "running"].includes(job.status)), [runtime.jobs]);
  const firstRunReady = firstRunStatus?.accepted === true || firstRunStatus?.required === false;

  useEffect(() => {
    if (!runtime.backendState.service) {
      setFirstRunStatus(null);
      setFirstRunLoading(false);
      return;
    }
    let active = true;
    setFirstRunStatus(null);
    setFirstRunLoading(true);
    setFirstRunError(null);
    void h3Api.firstRun().then((status) => {
      if (!active) return;
      setFirstRunStatus(status);
    }).catch((error) => {
      if (!active) return;
      setFirstRunError(error instanceof Error ? error.message : "首次启动状态读取失败");
    }).finally(() => {
      if (active) setFirstRunLoading(false);
    });
    return () => { active = false; };
  }, [firstRunVersion, runtime.backendState.service]);

  const selectProject = useCallback((id: string, name?: string) => {
    if (!id) return;
    recoveryAttempt.current += 1;
    recoveryPromise.current = null;
    setCurrentProjectId(id);
    if (name?.trim()) setCurrentProjectName(name.trim());
    setProjectReady(true);
    setProjectRecoveryError(null);
    localStorage.setItem("h3-current-project", id);
  }, []);

  useEffect(() => {
    if (!runtime.backendState.service || !firstRunReady) {
      recoveryAttempt.current += 1;
      recoveryPromise.current = null;
      setProjectReady(false);
      setProjectRecoveryError(null);
      return;
    }

    let active = true;
    const attempt = recoveryAttempt.current + 1;
    recoveryAttempt.current = attempt;
    setProjectRecoveryError(null);
    recoveryPromise.current ??= recoverProject(localStorage.getItem("h3-current-project"));
    void recoveryPromise.current.then((project) => {
      if (!active || recoveryAttempt.current !== attempt) return;
      selectProject(project.id, project.name);
    }).catch((error) => {
      if (!active || recoveryAttempt.current !== attempt) return;
      recoveryPromise.current = null;
      setProjectReady(false);
      const message = error instanceof Error ? `项目恢复失败：${error.message}` : "项目恢复失败";
      setProjectRecoveryError(message);
      setNotice(message);
    });
    return () => { active = false; };
  }, [firstRunReady, projectRecoveryVersion, runtime.backendState.service, selectProject]);

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: "auto" });
  }, [section]);

  const retryProjectRecovery = useCallback(() => {
    recoveryAttempt.current += 1;
    recoveryPromise.current = null;
    setProjectReady(false);
    setProjectRecoveryError(null);
    setNotice(null);
    setProjectRecoveryVersion((value) => value + 1);
  }, []);

  const retryFirstRun = useCallback(() => {
    setFirstRunError(null);
    setFirstRunVersion((value) => value + 1);
  }, []);

  const acceptFirstRun = useCallback(async (acceptance: { accept_eula: boolean; accept_region: boolean; region: string }) => {
    setFirstRunSubmitting(true);
    setFirstRunError(null);
    try {
      const status = await h3Api.acceptFirstRun(acceptance);
      if (!status.accepted) throw new Error("许可与适用地区确认未生效，请重新确认");
      setFirstRunStatus(status);
    } catch (error) {
      setFirstRunError(error instanceof Error ? error.message : "首次启动确认保存失败");
    } finally {
      setFirstRunSubmitting(false);
    }
  }, []);

  const reuseFromLibrary = useCallback((preset: StudioReusePreset) => {
    if (preset.request.mode != null && !isStudioGenerationMode(preset.request.mode)) {
      setNotice("历史任务包含不受支持的生成模式，已保留当前模式");
    }
    setReusePreset(sanitizeReusePreset(preset));
    setSection("studio");
  }, []);
  const consumeReusePreset = useCallback(() => setReusePreset(null), []);
  const openModels = useCallback(() => setSection("models"), []);
  const openProjects = useCallback(() => setSection("projects"), []);
  const toggleNavigation = useCallback(() => {
    setNavCollapsed((value) => {
      const next = !value;
      localStorage.setItem("h3-nav-collapsed", String(next));
      return next;
    });
  }, []);

  if (runtime.hasBootstrap && !firstRunReady) {
    return (
      <FirstRunGate
        status={firstRunStatus}
        serviceReady={runtime.backendState.service}
        loading={firstRunLoading}
        submitting={firstRunSubmitting}
        error={firstRunError}
        onRetry={retryFirstRun}
        onAccept={acceptFirstRun}
      />
    );
  }

  return (
    <div className={`app-shell${navCollapsed ? " nav-is-collapsed" : ""}`} data-section={section}>
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark"><img src={brandLogo} alt="" aria-hidden="true" /></span>
          <span><strong>H3 Studio</strong><small>MiniMax 本地视频工作站</small></span>
        </div>
        <HardwareStrip snapshot={runtime.hardware} error={runtime.hardwareError} compact={section === "studio"} />
        <div className="topbar-status">
          {activeJobs.length ? <span className="queue-pill"><LoaderCircle className="spin" size={14} />{activeJobs.length} 个任务</span> : null}
          <span className={`status-pill ${runtime.ready ? "is-online" : ""}`}>
            <span className="status-dot" />
            {runtime.ready ? "引擎就绪" : runtime.backendState.service ? "模型加载中" : runtime.hasBootstrap ? "服务连接中" : "请从桌面应用启动"}
          </span>
        </div>
      </header>

      <div className="app-layout">
        <nav className="primary-nav" aria-label="主导航">
          <div className="primary-nav__top">
            <div className="primary-nav__heading"><span>工作区</span><IconButton label={navCollapsed ? "展开侧边栏" : "收起侧边栏"} onClick={toggleNavigation}>{navCollapsed ? <PanelLeftOpen size={16} /> : <PanelLeftClose size={16} />}</IconButton></div>
            <div className="primary-nav__items">
              {NAV_GROUPS.map((group) => (
                <section className="primary-nav__group" key={group.label} aria-label={group.label}>
                  <small>{group.label}</small>
                  {group.items.map((id) => {
                    const item = NAVIGATION.find((candidate) => candidate.id === id);
                    if (!item) return null;
                    const Icon = NAV_ICONS[item.id];
                    const detail = NAV_DETAILS[item.id];
                    return (
                      <button
                        key={item.id}
                        type="button"
                        className={`${section === item.id ? "is-active " : ""}nav-tone-${detail.tone}`}
                        aria-current={section === item.id ? "page" : undefined}
                        aria-label={item.label}
                        title={navCollapsed ? item.label : undefined}
                        onClick={() => setSection(item.id)}
                      >
                        <span className="primary-nav__icon"><Icon size={18} /></span>
                        <span className="primary-nav__copy"><strong>{item.label}</strong></span>
                      </button>
                    );
                  })}
                </section>
              ))}
            </div>
          </div>
          {section !== "studio" ? (
            <button className="primary-nav__project" type="button" onClick={openProjects} aria-label={`管理当前项目：${currentProjectName || currentProjectId.slice(0, 8)}`}>
              <span className="primary-nav__project-mark"><FolderKanban size={16} /></span>
              <span className="primary-nav__project-copy"><small>当前项目 · 制作台上下文</small><strong title={currentProjectId}>{projectReady ? currentProjectName || currentProjectId.slice(0, 8) : "恢复中"}</strong><span>点击管理项目与分镜</span></span>
            </button>
          ) : null}
        </nav>

        <div className="workspace-shell">
          {section === "studio" && projectReady ? <StudioView key={currentProjectId} ready={runtime.ready} serviceReady={runtime.backendState.service} jobs={runtime.jobs} refreshJobs={runtime.refreshJobs} currentProjectId={currentProjectId} currentProjectName={currentProjectName || currentProjectId.slice(0, 8)} reusePreset={reusePreset} onReuseConsumed={consumeReusePreset} onOpenProjects={openProjects} onOpenModels={openModels} onNotice={setNotice} /> : null}
          {section === "studio" && !projectReady ? <main className="workspace-view studio-view"><div className="workspace-loading">{projectRecoveryError ? <CircleAlert size={20} /> : <LoaderCircle className="spin" size={20} />}<span>{projectRecoveryError ?? "正在恢复项目..."}</span>{projectRecoveryError ? <button className="text-button" type="button" onClick={retryProjectRecovery}><RefreshCw size={15} />重试</button> : null}</div></main> : null}
          {section === "projects" ? <ProjectsView key={currentProjectId} serviceReady={runtime.backendState.service} currentProjectId={currentProjectId} onSelectProject={selectProject} onNotice={setNotice} /> : null}
          {section === "library" ? <LibraryView serviceReady={runtime.backendState.service} jobs={runtime.jobs} onReuse={reuseFromLibrary} onNotice={setNotice} /> : null}
          {section === "models" ? <ModelsView serviceReady={runtime.backendState.service} currentProjectId={currentProjectId} onNotice={setNotice} /> : null}
          {section === "settings" ? <SettingsView serviceReady={runtime.backendState.service} onNotice={setNotice} /> : null}
          {section === "diagnostics" ? <DiagnosticsView serviceReady={runtime.backendState.service} engineReady={runtime.ready} onNotice={setNotice} /> : null}
        </div>
      </div>

      <RuntimeLogPanel events={runtime.events} jobs={runtime.jobs} open={runtime.logOpen} onToggle={() => runtime.setLogOpen((value) => !value)} onClear={() => runtime.setEvents([])} />
      {notice ? <div className="toast" role="status"><CircleAlert size={17} /><span>{notice}</span><IconButton label="关闭提示" onClick={() => setNotice(null)}><X size={15} /></IconButton></div> : null}
    </div>
  );
}

export default App;
