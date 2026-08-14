import {
  Check,
  CircleAlert,
  Cpu,
  FileCheck2,
  Globe2,
  HardDrive,
  LoaderCircle,
  MonitorCheck,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import { useMemo, useState } from "react";
import brandLogo from "../assets/brand-logo.png";
import type { FirstRunStatus } from "../types";

type FirstRunAcceptance = {
  accept_eula: boolean;
  accept_region: boolean;
  region: string;
};

type FirstRunGateProps = {
  status: FirstRunStatus | null;
  serviceReady: boolean;
  loading: boolean;
  submitting: boolean;
  error: string | null;
  onRetry: () => void;
  onAccept: (acceptance: FirstRunAcceptance) => Promise<void>;
};

const formatMemory = (bytes: number) => bytes > 0 ? `${Math.round(bytes / 1024 ** 3)} GB` : "未检测";

export function FirstRunGate({
  status,
  serviceReady,
  loading,
  submitting,
  error,
  onRetry,
  onAccept,
}: FirstRunGateProps) {
  const [acceptEula, setAcceptEula] = useState(false);
  const [acceptRegion, setAcceptRegion] = useState(false);
  const [region, setRegion] = useState("CN");
  const checks = status?.checks;
  const canAccept = serviceReady && Boolean(status) && acceptEula && acceptRegion && !submitting;

  const environmentChecks = useMemo(() => {
    if (!checks) return [];
    const gpu = checks.hardware.gpu;
    const gpuMemory = gpu?.memory_total_mib ? ` · ${Math.round(gpu.memory_total_mib / 1024)} GB 显存` : "";
    const modelDetail = checks.models.total > 0
      ? `${checks.models.installed} / ${checks.models.total} 个目录项已就绪`
      : "尚未发现模型，可进入工作台后添加目录";
    return [
      {
        id: "runtime",
        label: "本地运行时",
        detail: `Python ${checks.runtime.python} · ${checks.runtime.ffmpeg ? "FFmpeg 已就绪" : "FFmpeg 待检测"}`,
        ok: checks.runtime.ok,
        Icon: HardDrive,
      },
      {
        id: "webview",
        label: "桌面界面",
        detail: checks.webview2.ok ? "Windows WebView2 已就绪" : "Windows WebView2 未就绪",
        ok: checks.webview2.ok,
        Icon: MonitorCheck,
      },
      {
        id: "hardware",
        label: "硬件环境",
        detail: checks.hardware.ok
          ? `${gpu?.name ?? "NVIDIA GPU"}${gpuMemory} · 内存 ${formatMemory(checks.hardware.memory_total_bytes)}`
          : "尚未完成 GPU 与内存检测",
        ok: checks.hardware.ok,
        Icon: Cpu,
      },
      {
        id: "models",
        label: "模型目录",
        detail: modelDetail,
        ok: checks.models.ok,
        optional: true,
        Icon: FileCheck2,
      },
    ];
  }, [checks]);

  const submit = () => {
    if (!canAccept) return;
    void onAccept({ accept_eula: acceptEula, accept_region: acceptRegion, region });
  };

  const waitingForService = !serviceReady || (loading && !status);
  if (waitingForService || !status) {
    return (
      <div className="first-run-shell first-run-shell--status">
        <header className="first-run-brand">
          <span className="brand-mark"><img src={brandLogo} alt="" aria-hidden="true" /></span>
          <span><strong>H3 Studio</strong><small>MiniMax 本地视频工作站</small></span>
        </header>
        <main className="first-run-status" role={error ? "alert" : "status"}>
          <span className={`first-run-status__icon${error ? " is-error" : ""}`}>
            {error ? <CircleAlert size={28} /> : <LoaderCircle className="spin" size={28} />}
          </span>
          <div>
            <small>FIRST START</small>
            <h1>{error ? "首次启动检查未完成" : "正在准备本地工作站"}</h1>
            <p>{error ?? (serviceReady ? "正在读取许可、运行时与硬件状态。" : "正在连接随应用启动的本地推理服务。")}</p>
          </div>
          {error ? <button className="text-button" type="button" onClick={onRetry}><RefreshCw size={15} />重新检查</button> : null}
        </main>
      </div>
    );
  }

  return (
    <div className="first-run-shell">
      <header className="first-run-brand">
        <span className="brand-mark"><img src={brandLogo} alt="" aria-hidden="true" /></span>
        <span><strong>H3 Studio</strong><small>MiniMax 本地视频工作站</small></span>
        <b><ShieldCheck size={15} />首次启动确认</b>
      </header>

      <main className="first-run-layout">
        <section className="first-run-overview" aria-labelledby="first-run-title">
          <div className="first-run-heading">
            <small>FIRST START</small>
            <h1 id="first-run-title">开始使用前，请确认许可与适用地区</h1>
            <p>H3 Studio 在本机运行视频生成。应用包不包含模型权重，进入工作台后可添加任意位置的 ComfyUI 模型目录。</p>
          </div>

          <div className="first-run-checks" aria-label="本机环境检查">
            {environmentChecks.map(({ id, label, detail, ok, optional, Icon }) => (
              <div className="first-run-check" data-state={ok ? "ready" : optional ? "optional" : "attention"} key={id}>
                <span><Icon size={17} /></span>
                <div><strong>{label}</strong><small>{detail}</small></div>
                <b>{ok ? <><Check size={13} />就绪</> : optional ? "稍后配置" : "请留意"}</b>
              </div>
            ))}
          </div>

          <div className="first-run-note">
            <ShieldCheck size={17} />
            <span><strong>本地确认</strong><small>确认记录只保存在当前电脑的运行数据中，不会写入原始便携包，也不会上传账户、Token 或模型路径。</small></span>
          </div>
        </section>

        <section className="first-run-consent" aria-labelledby="first-run-consent-title">
          <div className="first-run-consent__heading">
            <span><FileCheck2 size={18} /></span>
            <div><small>许可版本 {status.eula_version}</small><h2 id="first-run-consent-title">个人使用许可与免责声明</h2></div>
          </div>

          <div className="first-run-terms" tabIndex={0}>
            <p><strong>请完整阅读以下必要条款：</strong></p>
            <ol>
              <li>H3 Studio 是独立的本地集成应用，不是 MiniMax 官方产品。</li>
              <li>本版本用于个人、非商业的视频生成与研究；请同时遵守 MiniMax H3、模型来源及随包第三方依赖的许可证。</li>
              <li>不得生成违法、侵权、冒充或未经授权的人脸与声音内容，也不得绕过地区、平台或模型许可限制。</li>
              <li>生成式模型可能产生错误或不稳定输出，并消耗大量磁盘、内存、显存与计算资源；软件按现状提供。</li>
            </ol>
            <p>完整文本同时保存在便携目录的 <code>licenses/EULA.txt</code> 与 <code>licenses/APPLICABLE-REGION-NOTICE.txt</code>。</p>
          </div>

          <label className="first-run-region">
            <span><Globe2 size={15} />当前使用地区</span>
            <select value={region} onChange={(event) => setRegion(event.target.value)}>
              <option value="CN">中国大陆（CN）</option>
              <option value="OTHER">其他地区（请自行确认当地许可）</option>
            </select>
          </label>

          <div className="first-run-confirmations">
            <label>
              <input type="checkbox" checked={acceptEula} onChange={(event) => setAcceptEula(event.target.checked)} />
              <span><strong>我已阅读并接受个人使用 EULA</strong><small>我理解应用不包含模型权重，并同意遵守模型与第三方依赖许可。</small></span>
            </label>
            <label>
              <input type="checkbox" checked={acceptRegion} onChange={(event) => setAcceptRegion(event.target.checked)} />
              <span><strong>我确认当前所在地允许使用相关模型与依赖</strong><small>若当地法规或上游条款禁止使用，我将停止下载模型和生成视频。</small></span>
            </label>
          </div>

          {error ? <div className="first-run-inline-error" role="alert"><CircleAlert size={15} /><span>{error}</span></div> : null}

          <button className="primary-button first-run-continue" type="button" disabled={!canAccept} onClick={submit}>
            {submitting ? <LoaderCircle className="spin" size={16} /> : <Check size={16} />}
            {submitting ? "正在保存确认" : "同意并进入工作台"}
          </button>
        </section>
      </main>
    </div>
  );
}
