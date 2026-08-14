# Windows 发布手册

## 发布契约

版本 `0.5.0-beta.1` 的主发布集合是轻量 Core 应用与独立模型工件：

```text
dist\H3-Studio-Core-Setup-x64.exe
dist\H3-Studio-Core-Portable-x64.zip
dist\H3-Models-All-Modes-0.5.0-beta.1.7z
dist\H3-Models-Ref2VA-Parity-0.5.0-beta.1.7z
```

Core 安装程序和便携包包含桌面应用、backend、engine、基础 CPython 3.11.14、FFmpeg/ffprobe、许可证、`PACKAGE-MANIFEST.json` 和 CycloneDX `SBOM.cdx.json`，不包含 GPU 推理 wheel 或模型权重。需要一体化离线推理时，可额外生成 `H3-Studio-Setup-x64.exe` 和 `H3-Studio-Portable-x64.zip`；它们仍不包含模型。模型归档始终单独构建并单独授权。

## 构建机器前置条件

- Windows x64、Rust stable、MSVC Build Tools 和 Windows SDK。
- Node.js 以及固定版本的 pnpm 工作区依赖。
- 来自 `app/node_modules` 的 Tauri CLI。
- Core 构建需要 `Build-PythonRuntime.ps1 -DependencySet Base` 的结果；完整推理变体需要 `-DependencySet Inference`。
- 兼容 CUDA 13 的 PyTorch/运行时 wheel，以及经过审查的 SageAttention `torch2.10/cu130 post6` 或更高兼容构建；SM120 发行验收必须通过真实内核探针。
- 来自同一可再分发构建、且带匹配许可证的 FFmpeg 和 ffprobe。
- MiniMax H3 和 WanGP 许可证文件。
- 足够的磁盘空间：运行时暂存、Inno Setup 压缩和可选模型打包可能超过几十 GB。

最终用户电脑不需要 Python、FFmpeg、Node、Rust、CUDA Toolkit 或 ComfyUI，但需要兼容的 NVIDIA 驱动以及 Windows 10/11 x64。

## 构建命令

准备并检查 Core 安装程序资源，但不调用 Inno Setup：

```powershell
.\packaging\Build-Installer.ps1 `
  -SkipInferenceDependencies `
  -PythonRuntime D:\release\python `
  -FfmpegDirectory D:\release\ffmpeg\bin `
  -MiniMaxLicensePath D:\release\licenses\MiniMax-H3-LICENSE.txt `
  -PrepareOnly -Force
```

构建安装程序：

```powershell
.\packaging\Build-Installer.ps1 `
  -SkipInferenceDependencies `
  -PythonRuntime D:\release\python `
  -FfmpegDirectory D:\release\ffmpeg\bin `
  -MiniMaxLicensePath D:\release\licenses\MiniMax-H3-LICENSE.txt `
  -Force
```

`Build-Installer.ps1` 是唯一安装器入口：它用 Inno Setup 生成当前用户安装、简体中文/英文、LZMA2 固实压缩，并嵌入微软签名的 WebView2 Bootstrapper。`desktop/tauri.prod.conf.json` 的 bundle 保持关闭，只负责生产桌面可执行文件，绝不再复制 `.install-stage` 或调用 NSIS。

构建便携包：

```powershell
.\packaging\Build-Portable.ps1 `
  -SkipInferenceDependencies `
  -DesktopExe .\desktop\target\release\h3-studio.exe `
  -PythonRuntime D:\release\python `
  -FfmpegDirectory D:\release\ffmpeg\bin `
  -MiniMaxLicensePath D:\release\licenses\MiniMax-H3-LICENSE.txt `
  -Force
```

验证模型输入，不下载或创建 60+ GB 归档：

```powershell
.\packaging\Build-ModelPackage.ps1 -ModelRoot D:\release\models -ManifestOnly
.\packaging\Build-ModelPackage.ps1 `
  -ModelRoot D:\release\models `
  -ManifestPath .\packaging\model-package.ref2va-parity.manifest.json `
  -ManifestOnly
```

第一个命令验证默认 `h3-all-modes` 包；第二个命令验证完整 Ref2VA + LightX2V parity 包。只有在每个文件都通过固定主工件或显式替代工件的大小和 SHA256 验证后，发布操作员才能在不使用 `-ManifestOnly` 的情况下构建 7z。

## 静态与运行时门禁

```powershell
.\.venv-h3\Scripts\python.exe -m pip install -e ".\backend[test]" -e ".\engine[test]"
cargo check --manifest-path desktop\Cargo.toml
.\scripts\Test-H3.ps1 -Suite all
pnpm --dir app test
pnpm --dir app typecheck
pnpm --dir app build
.\scripts\generate-code-inventory.ps1 -Check
.\packaging\Test-PackagingConfiguration.ps1
.\packaging\Test-InstalledRuntime.ps1 -ResourceRoot <installed-resource-root> -RequireInference -RequireCuda -ProbeBackend
.\packaging\Test-ReleaseLayout.ps1 -PackageRoot <stage> -Distribution installed
.\packaging\Test-PortableRuntime.ps1 -PackageRoot <portable> -RequireInference -RequireCuda -ProbeBackend
```

`Test-ReleaseLayout.ps1` 验证必需资源、未打包模型权重、清单哈希、相对便携数据和仅使用内置运行时的策略。`runtime_health.py` 还会导入固定推理栈、拒绝 ComfyUI/Gradio、检查 CUDA、执行内置 FFmpeg，并探测 `/v1/health`。

## 干净机器矩阵

- Windows 10 22H2 和 Windows 11 23H2/24H2。
- 没有开发工具、没有仅管理员符号链接的普通用户。
- RTX 3060 12GB 运行 480p、16GB GPU 运行 720p，以及一台 24GB 参考机器。
- 中文用户名、空格和非 ASCII 安装/媒体库路径。
- 系统盘和非系统盘；将完整便携文件夹迁移到新的盘符。
- 离线安装、缺少 WebView2、模型下载中断和磁盘空间不足。
- 覆盖旧数据库升级、卸载但保留媒体、崩溃/重启和 GPU 任务中断恢复。

GPU 验收包括 5 秒 480p 文生视频、首帧、尾帧、首尾帧和图像/音频联合 Ref2VA，以及 10 秒 720p 图生视频。每个结果都必须通过完整解码、黑帧/冻结/重复帧检查、人物质量检查、削波检查和音画同步检查。

## 签名与发布

1. 从干净的 Git 提交构建，并在发布说明中记录该提交。
2. 签名之前验证 `PACKAGE-MANIFEST.json`、SBOM、许可证和代码清单。
3. 使用发布证书为 Inno Setup 安装器和桌面二进制签名，并通过批准的服务加时间戳。
4. 签名后重新计算外层工件的 SHA256。
5. 同时发布安装程序、便携包、模型包、哈希、清单、SBOM 和发布说明。
6. 以 `0.5.0-beta.1` 发布；只有完整的干净机器和 GPU 矩阵通过后，才能提升为 `1.0.0`。

静态检查或 Rust/前端构建都不能证明完整的 Python 推理运行时、离线 WebView2 安装程序或模型包存在。只有实际打包脚本完成，并且解压/安装后的工件在干净 Windows 机器上通过运行时健康检查，发布才算完成。
