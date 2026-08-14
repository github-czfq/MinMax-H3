# MiniMax H3 Studio

MiniMax H3 Studio 是面向 Windows 的独立本地视频制作应用，使用 Tauri 2、React/TypeScript、FastAPI 和裁剪后的 MiniMax H3 direct runtime。它不启动、不修改、也不依赖 ComfyUI、Gradio、WanGP `wgp.py` 或工作流 JSON。

> 本项目不是 MiniMax 官方应用。应用包与便携包不分发模型权重；模型、第三方依赖和生成内容仍受各自许可证与适用法规约束。

## 下载 Windows 便携版

请在仓库右侧打开 **Releases**，进入最新的 Windows 发布并下载以下文件到同一个空文件夹：

- `H3-Studio-Portable-x64.zip.001`
- `H3-Studio-Portable-x64.zip.002`
- `Merge-Parts-and-Verify.cmd`
- `SHA256SUMS.txt`

双击 `Merge-Parts-and-Verify.cmd` 后，脚本会合并两个分卷并验证完整 ZIP 的 SHA256。校验通过后再解压 `H3-Studio-Portable-x64.zip`。不要分别解压分卷，也不要更改分卷文件名。

## 当前能力

- 五种生成模式：`t2v`、`first_frame`、`last_frame`、`first_last_frame`、`ref2va`。
- Ref2VA 最多 9 图、3 视频、3 音频、合计 12 个素材；纯音频请求被拒绝。
- 24fps 视频与 32kHz 立体声音频，4 到 15 秒，帧数遵循 `5 + 17*n`。
- 主制作台固定为单图片 Ref2VA，并只显示 LoRA、LoRA 权重、步数、时长和分辨率；可选提示词助手只在用户明确点击时，根据一句指引生成可继续编辑的 H3 草稿。4/8/20 步是推荐起点，不再与 LoRA 选择强制联动。SM120 上先执行真实 SageAttention 2 内核探针，`auto` 不兼容时在生成前选择 SDPA，不会失败后整段重跑。
- 模型页可只读注册任意本地模型根，例如 E 盘根目录下的 `modle` 文件夹；主模型、视频 VAE 和音频 VAE 可按项目显式选择，结构兼容的主模型/VAE 不要求使用固定文件名。
- Kijai `video_vae_int8_convrot` 可作为带警告的实验候选主动选择。W4A8 主模型可以被扫描发现，但当前 direct WanGP/MMGP 运行时没有 W4A8 权重加载与卸载处理器，因此不会进入可选列表，也不能提交生成。
- 多 NVIDIA GPU 机器可使用自动选择、物理 GPU 序号或 GPU UUID。设置保存后必须完整重启；当前是单后端进程、单任务、单卡执行，不会合并多卡显存或进行跨卡张量并行。
- 项目、分镜、素材、队列、视频库、标签、评分、恢复中心和 `.h3proj` 导入导出。
- SQLite WAL 持久化，退出时中断任务可恢复或重试。
- OpenAI-compatible 导演接口可选；密钥保存在 Windows Credential Manager。

## 目录

| 目录 | 职责 |
|---|---|
| `app` | React 制作台、项目、视频库、模型、设置和诊断界面 |
| `backend` | FastAPI、鉴权、数据库、项目库、任务队列和模型扫描 |
| `engine` | H3 direct runtime、模型验证、采样、VAE 和 FFmpeg 封装 |
| `desktop` | Tauri Windows 壳、sidecar 生命周期与发行数据根 |
| `packaging` | 固定 Python/FFmpeg、安装器、便携包、模型包和发行验证 |
| `config` | 固定模型规格与官方提示词 Skill 快照 |
| `scripts` | 下载、基准、视频 QA 和代码台账工具 |
| `docs` | 架构、API、数据、代码地图和发行手册 |

文档入口见 `docs/文档总览.md`。完整架构、目录、职责与代码行数见 `docs/二次开发/系统架构与二次开发指南.md`、`docs/二次开发/目录结构与代码统计.md` 和 `docs/二次开发/代码文件清单.csv`。

## 开发启动

```powershell
$env:H3_STUDIO_PYTHON = (Resolve-Path .\.venv-h3\Scripts\python.exe).Path
$env:CARGO_BUILD_JOBS = "2"
cargo run --manifest-path desktop\Cargo.toml
```

浏览器调试：

```powershell
.\scripts\start-browser-backend.cmd
pnpm --dir app dev --host 127.0.0.1 --port 1420
```

## 数据位置

- 安装版状态：`%LOCALAPPDATA%\MiniMax H3 Studio`。
- 安装版视频库：`%USERPROFILE%\Videos\MiniMax H3 Studio\Library`。
- 便携版全部数据：`<portable-root>\data`，数据库路径使用可迁移 `storage_uri`。
- 外部模型目录仅按用户配置只读扫描；不再内置默认值。目录可以位于任意本地磁盘，例如 E 盘根目录下的 `modle` 文件夹，软件不会复制或移动其中的模型。

## Windows 发行

```powershell
# NSIS 安装器，内含离线 WebView2、CPython 和 FFmpeg
.\packaging\Build-Installer.ps1 -Force

# 可换盘符的便携包
.\packaging\Build-Portable.ps1 -Force

# 只验证 Studio 默认完整 Ref2VA 模型包，不复制或压缩权重
.\packaging\Build-ModelPackage.ps1 -ModelRoot D:\H3-Models -ManifestPath .\packaging\model-package.ref2va-parity.manifest.json -ManifestOnly
```

发布版缺少包内 Python 或 FFmpeg 时会直接阻止启动，绝不回退系统安装。详细构建输入、签名和干净机器验收流程见 `docs/发布与合规/Windows发布与打包.md`。

## 开发验证

```powershell
.\.venv-h3\Scripts\python.exe -m pip install -e ".\backend[test]" -e ".\engine[test]"
.\scripts\Test-H3.ps1 -Suite all
pnpm --dir app test
pnpm --dir app typecheck
pnpm --dir app build
cargo check --manifest-path desktop\Cargo.toml
.\scripts\generate-code-inventory.ps1 -Check
```

Python 测试入口会用 CPython 3.11 分别启动 backend、engine 和 scripts 三个 pytest
进程，并把临时目录放到 `%LOCALAPPDATA%\MiniMaxH3\pytest`，避免在项目根目录产生
`.pytest-tmp-*` 或 `.pytest_cache`。单独收集 engine 测试可运行
`.\scripts\Test-H3.ps1 -Suite engine -CollectOnly`。

官方提示词快照固定到 MiniMax-H3 提交 `8d8824efaf94586c0cc9ac7ad8d0723d4d6420ea`；推理基线固定到 WanGP 提交 `82d70aba1fba90f4abb3f410146594ac8aa28e60`。来源、SHA256 和许可证记录位于 `config`、`engine/h3_engine/vendor_wangp_h3` 与 `packaging`。
