# Windows 发布打包

本目录负责 MiniMax H3 Studio `0.5.0-beta.1` 的 Windows 应用发布。正式应用包包含可直接运行的桌面程序、后端、FFmpeg 和所选 Python runtime，但**不包含大模型、VAE、LoRA 或文本编码器权重**。唯一允许随包分发的 `.safetensors` 是引擎运行所需的固定 Turbo 网格资产，并受路径、大小和 SHA256 三重校验。

## 默认发布策略

| 产物 | 命令 | 内容 |
|---|---|---|
| `H3-Studio-Setup-x64.exe` | `Build-Installer.ps1` | 默认正式安装包；包含完整 inference runtime，不含模型权重 |
| `H3-Studio-Portable-x64.zip` | `Build-Portable.ps1` | 默认正式便携包；包含完整 inference runtime，不含模型权重 |
| `H3-Studio-Core-Setup-x64.exe` | `Build-Installer.ps1 -SkipInferenceDependencies` | 可选 Core 安装包；不包含 Torch/CUDA 推理栈 |
| `H3-Studio-Core-Portable-x64.zip` | `Build-Portable.ps1 -SkipInferenceDependencies` | 可选 Core 便携包；只提供基础服务 runtime |

默认 inference 包的体积主要来自本地 GPU 推理 runtime。模型权重始终外置，因此应用升级不会重复打包或复制几十 GB 的模型。Core 是更小的可选诊断/UI 包，不能伪装成可本地推理的正式包。

## 外部 ComfyUI 模型目录

首次启动后，在软件的“模型”页面选择任意现有的 ComfyUI `models` 目录。软件原地扫描和读取以下标准分类，不把权重复制到安装目录或便携目录：

- `diffusion_models`
- `vae`
- `loras`
- `text_encoders`

缺少某个分类目录时，可以在所选 ComfyUI `models` 目录中创建它，再把相应文件放进去并刷新模型页面。发布配置中的 `externalModelRoots` 和 `modelMirrors` 保持为空，不写入构建机的绝对路径；用户选择由软件自己的持久化设置管理。

## 隔离构建

不要把 stage、Inno 临时目录和输出目录互相嵌套。默认路径已经按包名隔离在 `packaging\.install-stage`、`packaging\.installer-build` 和仓库 `dist` 下。脚本只会覆盖或删除带有匹配 ownership marker 的工作目录；旧的无 marker 目录不会被自动清理。

安装包示例：

```powershell
.\packaging\Build-Installer.ps1 `
  -StageDirectory D:\h3-build\stage\installer `
  -BuildDirectory D:\h3-build\inno `
  -OutputDirectory D:\h3-build\out `
  -DesktopExe <repo-root>\desktop\target\release\h3-studio.exe `
  -SkipDesktopBuild `
  -PythonRuntime D:\h3-build\python-inference `
  -FfmpegDirectory D:\ffmpeg\bin `
  -Force
```

便携包示例：

```powershell
.\packaging\Build-Portable.ps1 `
  -StageDirectory D:\h3-build\stage\portable `
  -OutputDirectory D:\h3-build\out `
  -DesktopExe <repo-root>\desktop\target\release\h3-studio.exe `
  -SkipDesktopBuild `
  -PythonRuntime D:\h3-build\python-inference `
  -FfmpegDirectory D:\ffmpeg\bin `
  -Force
```

`-PrepareOnly` 只准备并校验 Installer stage；`-KeepStage` 保留成功构建后的 stage；`-KeepBuild` 保留成功构建后的 Inno 临时目录。发生编译失败时，临时目录会保留以便诊断。

## Python runtime

```powershell
.\packaging\Build-PythonRuntime.ps1 `
  -Destination D:\h3-build\python-inference `
  -DependencySet Inference `
  -SageAttentionWheel D:\wheels\sageattention-2.x-cp311-win_amd64.whl `
  -Force
```

Inference runtime 必须满足固定依赖契约，包括精确版本的 `comfy-kitchen` 与 SageAttention。Base/Core runtime 会拒绝 Torch、Transformers、Diffusers、SageAttention、NumPy 等推理依赖。`runtimeProfile`、`dependencySet`、requirements 指纹和契约版本都会写入并校验，不能把 Core 包标成 inference 包。

## 发布内容契约

`release-content.manifest.json` 是发布内容的单一真相。当前只允许以下固定权重格式资产：

```text
engine/h3_engine/assets/h3_silu_temb_grid.safetensors
bytes: 5510600
sha256: 30eb3c2cc7fb6b470d9717ff840d359313ac27cd64b705e32da1baa10f72d6a8
```

构建会拒绝其他模型目录和常见权重格式泄漏。`H3-Studio.exe` 会先复制进入 stage，再生成 `PACKAGE-MANIFEST.json` 和 `SBOM.cdx.json`，因此桌面程序必须被 manifest 哈希覆盖。

## 验证

```powershell
.\packaging\Test-PackagingConfiguration.ps1
.\packaging\Test-ReleaseLayout.ps1 -PackageRoot D:\H3-Studio -Distribution portable
.\packaging\Test-PortableRuntime.ps1 -PackageRoot D:\H3-Studio -RequireInference -RequireCuda -ProbeBackend
.\packaging\Test-InstalledRuntime.ps1 -ResourceRoot D:\InstalledResources -RequireInference -RequireCuda -ProbeBackend
```

`-SkipHealthCheck` 只跳过实时 Python/backend 探针，不跳过静态 runtime 契约、固定资产、模型泄漏、目录布局或 manifest 校验。ZIP/EXE、`.sha256`、`PACKAGE-MANIFEST.json` 和 `SBOM.cdx.json` 被视为一组完整输出；`-Force` 只精确替换这一组文件。

模型包构建脚本仍可用于单独归档经验证的权重，但模型包不属于应用安装包或便携包。完整发布矩阵见 `docs\发布与合规\Windows发布与打包.md`。
