import { useCallback, useEffect, useRef, useState } from "react";
import { h3Api } from "../lib/api";
import type { HardwareSnapshot, JobRecord } from "../types";

export interface RuntimeEventRecord {
  sequence?: number;
  job_id?: string | null;
  type: string;
  payload?: Record<string, unknown>;
  created_at?: string;
}

const ACTIVE_JOB_STATUSES = new Set(["queued", "running"]);
const ACTIVE_JOB_POLL_INTERVAL_MS = 2_000;
const IDLE_JOB_POLL_INTERVAL_MS = 8_000;
const EVENT_RECONNECT_BASE_MS = 1_000;
const EVENT_RECONNECT_MAX_MS = 30_000;

const mergeRuntimeEvents = (current: RuntimeEventRecord[], incoming: RuntimeEventRecord[]) => {
  const records = new Map<string, RuntimeEventRecord>();
  [...current, ...incoming].forEach((event, index) => {
    const key = event.sequence == null
      ? `${event.type}-${event.created_at ?? "session"}-${index}`
      : `sequence-${event.sequence}`;
    records.set(key, event);
  });
  return [...records.values()]
    .sort((left, right) => (left.sequence ?? Number.MAX_SAFE_INTEGER) - (right.sequence ?? Number.MAX_SAFE_INTEGER))
    .slice(-800);
};

export function useH3Runtime() {
  const hasBootstrap = Boolean(window.__H3_BOOTSTRAP__);
  const [backendState, setBackendState] = useState({ service: false, engine: false });
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [events, setEvents] = useState<RuntimeEventRecord[]>([]);
  const [hardware, setHardware] = useState<HardwareSnapshot | null>(null);
  const [hardwareError, setHardwareError] = useState<string | null>(null);
  const [logOpen, setLogOpen] = useState(false);
  const jobsRef = useRef<JobRecord[]>([]);
  const jobsRefreshingRef = useRef(false);

  const refreshJobs = useCallback(async () => {
    if (!backendState.service || jobsRefreshingRef.current) return;
    jobsRefreshingRef.current = true;
    try {
      const response = await h3Api.listJobs();
      const nextJobs = response.items as JobRecord[];
      jobsRef.current = nextJobs;
      setJobs(nextJobs);
    } catch {
      // Preserve the last useful queue snapshot during sidecar restart.
    } finally {
      jobsRefreshingRef.current = false;
    }
  }, [backendState.service]);

  useEffect(() => {
    if (!hasBootstrap) return;
    let disposed = false;
    const checkHealth = async () => {
      try {
        const health = await h3Api.health();
        if (!disposed) setBackendState({ service: true, engine: health.engine === "ready" });
      } catch {
        if (!disposed) setBackendState({ service: false, engine: false });
      }
    };
    void checkHealth();
    const timer = window.setInterval(checkHealth, 5000);
    return () => {
      disposed = true;
      window.clearInterval(timer);
    };
  }, [hasBootstrap]);

  useEffect(() => {
    if (!backendState.service) return;
    let disposed = false;
    let pollTimer: number | undefined;
    let reconnectTimer: number | undefined;
    let unsubscribe: (() => void) | undefined;
    let connectionVersion = 0;
    let reconnectAttempt = 0;

    const loadEvents = async () => {
      try {
        const response = await h3Api.listEvents(500);
        if (!disposed) setEvents((current) => mergeRuntimeEvents(current, response.items as unknown as RuntimeEventRecord[]));
      } catch {
        // Live events remain available when history replay is unavailable.
      }
    };

    const scheduleJobsPoll = () => {
      if (disposed) return;
      const hasActiveJobs = jobsRef.current.some((job) => ACTIVE_JOB_STATUSES.has(job.status));
      const delay = hasActiveJobs ? ACTIVE_JOB_POLL_INTERVAL_MS : IDLE_JOB_POLL_INTERVAL_MS;
      pollTimer = window.setTimeout(async () => {
        pollTimer = undefined;
        await refreshJobs();
        scheduleJobsPoll();
      }, delay);
    };

    const startJobsPoll = async () => {
      await refreshJobs();
      scheduleJobsPoll();
    };

    const closeEventSubscription = () => {
      connectionVersion += 1;
      const close = unsubscribe;
      unsubscribe = undefined;
      close?.();
    };

    const scheduleEventReconnect = (failedConnection: number) => {
      if (disposed || failedConnection !== connectionVersion || reconnectTimer !== undefined) return;
      closeEventSubscription();
      const delay = Math.min(EVENT_RECONNECT_BASE_MS * (2 ** reconnectAttempt), EVENT_RECONNECT_MAX_MS);
      reconnectAttempt += 1;
      reconnectTimer = window.setTimeout(() => {
        reconnectTimer = undefined;
        connectEvents();
      }, delay);
    };

    const connectEvents = () => {
      if (disposed) return;
      closeEventSubscription();
      const currentConnection = connectionVersion;
      void loadEvents();
      try {
        const nextUnsubscribe = h3Api.subscribeEvents((rawEvent) => {
          if (disposed || currentConnection !== connectionVersion) return;
          reconnectAttempt = 0;
          const event = {
            ...rawEvent,
            created_at: typeof rawEvent.created_at === "string" ? rawEvent.created_at : new Date().toISOString(),
          } as RuntimeEventRecord;
          if (!event.type || event.type === "session.heartbeat") return;
          setEvents((current) => mergeRuntimeEvents(current, [event]));
          if (event.type === "job.started") setLogOpen(true);
          if (event.type.startsWith("job.")) void refreshJobs();
        }, () => scheduleEventReconnect(currentConnection));
        if (disposed || currentConnection !== connectionVersion) {
          nextUnsubscribe();
          return;
        }
        unsubscribe = nextUnsubscribe;
      } catch {
        scheduleEventReconnect(currentConnection);
      }
    };

    const onVisibility = () => {
      if (!document.hidden) void refreshJobs();
    };

    void startJobsPoll();
    connectEvents();
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      disposed = true;
      if (pollTimer !== undefined) window.clearTimeout(pollTimer);
      if (reconnectTimer !== undefined) window.clearTimeout(reconnectTimer);
      document.removeEventListener("visibilitychange", onVisibility);
      closeEventSubscription();
    };
  }, [backendState.service, refreshJobs]);

  useEffect(() => {
    if (!backendState.service) {
      setHardwareError(hasBootstrap ? "正在连接本地监控服务" : "请从 H3 Studio 桌面应用启动");
      return;
    }
    let disposed = false;
    let refreshing = false;
    const refresh = async () => {
      if (refreshing || document.hidden) return;
      refreshing = true;
      try {
        const snapshot = await h3Api.systemMetrics();
        if (!disposed) {
          setHardware(snapshot);
          setHardwareError(null);
        }
      } catch (error) {
        if (!disposed) setHardwareError(error instanceof Error ? error.message : "硬件数据暂不可用");
      } finally {
        refreshing = false;
      }
    };
    const onVisibility = () => {
      if (!document.hidden) void refresh();
    };
    void refresh();
    const timer = window.setInterval(refresh, 1500);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      disposed = true;
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [backendState.service, hasBootstrap]);

  return {
    hasBootstrap,
    backendState,
    ready: backendState.service && backendState.engine,
    jobs,
    events,
    setEvents,
    hardware,
    hardwareError,
    logOpen,
    setLogOpen,
    refreshJobs,
  };
}
