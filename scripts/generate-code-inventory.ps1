[CmdletBinding()]
param(
    [string]$RepoRoot,
    [string]$OutputPath = "docs\二次开发\代码文件清单.csv",
    [string]$MarkdownPath = "docs\二次开发\代码结构与行数统计.md",
    [switch]$Check
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $RepoRoot) { $RepoRoot = Split-Path -Parent $ScriptRoot }
$RepoRoot = [IO.Path]::GetFullPath($RepoRoot)
$OutputPath = if ([IO.Path]::IsPathRooted($OutputPath)) { $OutputPath } else { Join-Path $RepoRoot $OutputPath }
$MarkdownPath = if ([IO.Path]::IsPathRooted($MarkdownPath)) { $MarkdownPath } else { Join-Path $RepoRoot $MarkdownPath }

function Get-Responsibility {
    param([string]$Path)
    $exact = @{
        "app/src/App.tsx" = "React 主工作区、导航、生成控制、预览、队列和日志。"
        "app/src/components/common.tsx" = "可复用按钮、徽章、表单、空状态和布局基础组件。"
        "app/src/components/StudioView.tsx" = "五种生成模式、素材槽、导演控制、预览和任务提交。"
        "app/src/components/WorkspaceViews.tsx" = "项目、视频库、模型管理、设置和诊断界面。"
        "app/src/hooks/useH3Runtime.ts" = "前端 sidecar 启动、状态加载、事件流、队列和系统指标协调。"
        "app/src/lib/api.ts" = "带鉴权的本地 FastAPI REST 与 WebSocket 客户端。"
        "app/src/lib/product.ts" = "工作区共用的产品导航、生成模式和预设元数据。"
        "app/src/types.ts" = "前端 API、任务、模型和生成请求的共享类型。"
        "backend/h3studio_backend/app.py" = "FastAPI 应用组合根和 v1 路由注册。"
        "backend/h3studio_backend/config.py" = "后端环境、存储和模型根配置。"
        "backend/h3studio_backend/database.py" = "SQLite WAL 架构、迁移和持久化操作。"
        "backend/h3studio_backend/jobs.py" = "持久化任务队列、执行生命周期、恢复、取消和重试。"
        "backend/h3studio_backend/library.py" = "项目包导入导出、输出删除、回收站和孤儿恢复服务。"
        "backend/h3studio_backend/model_resolver.py" = "模型发现、指纹和兼容性报告。"
        "backend/h3studio_backend/model_downloads.py" = "可续传模型下载、镜像选择、取消和最终哈希校验。"
        "backend/h3studio_backend/prompt_compiler.py" = "官方 Skill 提示词的确定性编译和校验。"
        "backend/h3studio_backend/storage.py" = "安装版/便携版根目录、可迁移存储 URI 和迁移预检。"
        "desktop/src/main.rs" = "Tauri 窗口、安装/便携路径、严格 sidecar 运行时和进程生命周期。"
        "engine/h3_engine/engine.py" = "H3 引擎门面、预检、模型选择、档位回退和生成。"
        "engine/h3_engine/model_catalog.py" = "加载并校验版本化模型发布目录。"
        "engine/h3_engine/direct_runtime.py" = "MiniMax H3 加载、预处理、采样、VAE 解码和 FFmpeg 封装。"
        "engine/h3_engine/types.py" = "引擎请求、结果、限制、枚举和校验契约。"
        "packaging/Build-Installer.ps1" = "准备安装资源并构建 Inno Setup Windows 安装器。"
        "packaging/Build-Portable.ps1" = "构建包含固定 Python 和 FFmpeg 的可迁移便携包。"
        "packaging/Build-ModelPackage.ps1" = "校验精确模型哈希并按需生成独立模型归档。"
        "packaging/New-ReleaseMetadata.ps1" = "生成 CycloneDX SBOM 和完整 SHA256 包清单。"
        "packaging/runtime_health.py" = "检查隔离 Python、CUDA 依赖、包布局、FFmpeg 和后端健康状态。"
        "scripts/generate-code-inventory.ps1" = "生成确定性的逐文件代码行数、职责和风险台账。"
        "scripts/validate-video.py" = "解码并检查视频、音频、帧稳定性和质检联系表。"
    }
    if ($exact.ContainsKey($Path)) { return $exact[$Path] }
    if ($Path -match '(^|/)tests?(/|_)') { return "$($Path.Split('/')[0]) 的自动化回归测试。" }
    if ($Path -like "engine/h3_engine/vendor_wangp_h3/*") { return "固定版本的 WanGP 派生 H3 推理子集。" }
    if ($Path -like "config/prompts/*") { return "版本化官方提示词 Skill、模板或来源记录。" }
    if ($Path -like "scripts/prompts/*") { return "可复现的基准或质量验证提示词样例。" }
    $name = [IO.Path]::GetFileNameWithoutExtension($Path).Replace('-', ' ').Replace('_', ' ')
    switch -Wildcard ($Path) {
        "app/*" { return "前端 $name 模块或构建配置。" }
        "backend/*" { return "后端 $name 服务、架构、适配器或配置。" }
        "engine/*" { return "推理引擎 $name 实现或配置。" }
        "desktop/*" { return "Tauri 桌面 $name 配置或构建源码。" }
        "packaging/*" { return "Windows 发布 $name 资源、启动器、校验器或构建定义。" }
        "config/*" { return "固定版本的应用 $name 配置或来源记录。" }
        "scripts/*" { return "$name 的开发、下载、基准或校验工具。" }
        default { return "$name 项目源码。" }
    }
}

function Get-EntryPoint {
    param([string]$Path)
    switch ($Path) {
        "app/src/main.tsx" { "React 启动入口" }
        "backend/h3studio_backend/__main__.py" { "Python sidecar 命令" }
        "backend/h3studio_backend/app.py" { "FastAPI 组合根" }
        "engine/h3_engine/__init__.py" { "引擎公共 API" }
        "desktop/src/main.rs" { "Windows 桌面程序" }
        "desktop/build.rs" { "Rust 构建钩子" }
        "packaging/Build-Installer.ps1" { "安装器构建命令" }
        "packaging/Build-Portable.ps1" { "便携包构建命令" }
        "packaging/Build-ModelPackage.ps1" { "模型包构建命令" }
        "packaging/Start-H3-Studio.ps1" { "便携版启动器" }
        default { if ($Path -like "scripts/*" -and [IO.Path]::GetExtension($Path) -in @(".py", ".ps1", ".cmd")) { "开发命令" } else { "内部模块" } }
    }
}

function Get-Risk {
    param([string]$Path)
    if ($Path -match '(^|/)tests?(/|_)' -or $Path -like "scripts/prompts/*") { return "low" }
    if ($Path -like "engine/h3_engine/vendor_wangp_h3/*") { return "high-vendor" }
    if ($Path -in @(
        "desktop/src/main.rs", "backend/h3studio_backend/database.py", "backend/h3studio_backend/jobs.py",
        "engine/h3_engine/direct_runtime.py", "engine/h3_engine/engine.py", "packaging/Build-Installer.ps1",
        "packaging/Build-Portable.ps1", "packaging/Build-PythonRuntime.ps1"
    )) { return "high" }
    if ($Path -match '\.(json|toml|txt)$') { return "low" }
    return "medium"
}

function Get-Dependencies {
    param([string]$Path)
    switch -Wildcard ($Path) {
        "app/*" { "React; TypeScript; Tauri JS API" }
        "backend/*" { "FastAPI; Pydantic; SQLite; h3_engine" }
        "engine/h3_engine/vendor_wangp_h3/*" { "PyTorch; MMGP; Transformers; Diffusers" }
        "engine/*" { "PyTorch; MMGP; FFmpeg; safetensors" }
        "desktop/*" { "Tauri 2; Rust; Windows API" }
        "packaging/*" { "PowerShell 5+; CPython; FFmpeg; Tauri CLI" }
        "scripts/*" { "Project runtime or PowerShell 5+" }
        default { "Project configuration" }
    }
}

$extensions = @(".py", ".ps1", ".cmd", ".rs", ".ts", ".tsx", ".js", ".mjs", ".json", ".toml", ".txt")
$roots = @("app/", "backend/", "engine/", "desktop/", "packaging/", "config/", "scripts/")
$git = Get-Command git.exe -ErrorAction SilentlyContinue
if (-not $git) { throw "git.exe is required to create a deterministic inventory." }
$paths = & $git.Source -C $RepoRoot ls-files --cached --others --exclude-standard
if ($LASTEXITCODE -ne 0) { throw "git ls-files failed." }
$records = foreach ($pathValue in $paths | Sort-Object -Unique) {
    $path = ([string]$pathValue).Replace('\', '/')
    if (-not ($roots | Where-Object { $path.StartsWith($_, [StringComparison]::OrdinalIgnoreCase) })) { continue }
    if ($path -match '(^|/)(node_modules|target|gen|dist|__pycache__|\.pytest_cache|\.cache|\.runtime|\.stage|\.install-stage|\.model-stage)(/|$)') { continue }
    $extension = [IO.Path]::GetExtension($path).ToLowerInvariant()
    if ($extension -notin $extensions -or $path -match '(Cargo|pnpm)-?lock') { continue }
    $fullPath = Join-Path $RepoRoot $path.Replace('/', '\')
    if (-not (Test-Path -LiteralPath $fullPath -PathType Leaf)) { continue }
    $lineCount = if ((Get-Item -LiteralPath $fullPath).Length -eq 0) { 0 } else { [IO.File]::ReadAllLines($fullPath).Length }
    [pscustomobject][ordered]@{
        路径 = $path
        子系统 = $path.Split('/')[0]
        语言 = switch ($extension) {
            ".py" { "Python" } ".ps1" { "PowerShell" } ".cmd" { "Batch" } ".rs" { "Rust" }
            ".ts" { "TypeScript" } ".tsx" { "TSX" } ".js" { "JavaScript" } ".mjs" { "JavaScript" }
            ".json" { "JSON" } ".toml" { "TOML" } default { "Text" }
        }
        物理行数 = $lineCount
        字节数 = (Get-Item -LiteralPath $fullPath).Length
        入口 = Get-EntryPoint $path
        职责 = Get-Responsibility $path
        依赖 = Get-Dependencies $path
        变更风险 = Get-Risk $path
        来源 = if ($path -like "engine/h3_engine/vendor_wangp_h3/*") { "第三方固定副本" } else { "项目源码" }
        sha256 = (Get-FileHash -LiteralPath $fullPath -Algorithm SHA256).Hash.ToLowerInvariant()
    }
}

$csvTemp = [IO.Path]::GetTempFileName()
$records | Export-Csv -LiteralPath $csvTemp -NoTypeInformation -Encoding UTF8
$summary = $records | Group-Object 子系统 | Sort-Object Name | ForEach-Object {
    [pscustomobject]@{ subsystem = $_.Name; files = $_.Count; lines = ($_.Group | Measure-Object 物理行数 -Sum).Sum }
}
$totalLines = ($records | Measure-Object 物理行数 -Sum).Sum
$markdown = [Collections.Generic.List[string]]::new()
$markdown.Add("# 代码结构与行数统计")
$markdown.Add("")
$markdown.Add("由 `scripts/generate-code-inventory.ps1` 生成。物理行数包含空行和注释行，已排除构建目录与依赖锁文件。")
$markdown.Add("")
$markdown.Add("## 汇总")
$markdown.Add("")
$markdown.Add("| 子系统 | 文件数 | 物理行数 |")
$markdown.Add("|---|---:|---:|")
foreach ($item in $summary) { $markdown.Add("| $($item.subsystem) | $($item.files) | $($item.lines) |") }
$markdown.Add("| **合计** | **$($records.Count)** | **$totalLines** |")
foreach ($group in $records | Group-Object 子系统 | Sort-Object Name) {
    $markdown.Add("")
    $markdown.Add("## $($group.Name)")
    $markdown.Add("")
    $markdown.Add("| 路径 | 行数 | 职责 | 入口 | 风险 |")
    $markdown.Add("|---|---:|---|---|---|")
    foreach ($record in $group.Group | Sort-Object 路径) {
        $markdown.Add("| ``$($record.路径)`` | $($record.物理行数) | $($record.职责.Replace('|', '\|')) | $($record.入口) | $($record.变更风险) |")
    }
}
$markdownText = ($markdown -join [Environment]::NewLine) + [Environment]::NewLine

if ($Check) {
    if (-not (Test-Path -LiteralPath $OutputPath) -or -not (Test-Path -LiteralPath $MarkdownPath)) { throw "Code inventory outputs are missing." }
    if ((Get-Content -LiteralPath $OutputPath -Raw -Encoding UTF8) -ne (Get-Content -LiteralPath $csvTemp -Raw -Encoding UTF8)) { throw "代码文件清单已过期，请重新生成。" }
    if ((Get-Content -LiteralPath $MarkdownPath -Raw -Encoding UTF8) -ne $markdownText) { throw "代码结构统计已过期，请重新生成。" }
    Remove-Item -LiteralPath $csvTemp -Force
    Write-Host "代码台账已是最新：$($records.Count) 个文件，$totalLines 行。"
    return
}

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $OutputPath), (Split-Path -Parent $MarkdownPath) | Out-Null
Move-Item -LiteralPath $csvTemp -Destination $OutputPath -Force
Set-Content -LiteralPath $MarkdownPath -Value $markdownText -Encoding UTF8 -NoNewline
Write-Host "代码台账已生成：$($records.Count) 个文件，$totalLines 行。"
