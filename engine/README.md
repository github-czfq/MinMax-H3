# MiniMax H3 Studio Direct Engine

这是 MiniMax H3 Studio 的独立 Python 推理引擎。它直接调用固定 WanGP/Wan2GP
提交中的 H3 模型工厂、`MiniMaxH3Pipeline.generate()` 和 MMGP 卸载层，不启动
ComfyUI，也不依赖 `wgp.py`、`shared.api`、Gradio 或工作流 JSON。

## 运行边界

- 固定基线：WanGP/Wan2GP commit `82d70aba1fba90f4abb3f410146594ac8aa28e60`。
- 白名单源码位于 `h3_engine/vendor_wangp_h3`，随 wheel 一起发布，并带有上游
  LICENSE、commit marker 与 `VENDOR_MANIFEST.json`。
- `H3_DIRECT_RUNTIME_ROOT` 只能指向同样通过白名单审计的 direct runtime 快照，
  不应指向完整 WanGP checkout。
- sidecar 启动前会检查 AST 导入、Python 版本和依赖包；发现 `wgp`、
  `shared.api`、Gradio 或 ComfyUI 时直接拒绝。

## 直接生成链路

1. `ModelResolver` 只读扫描模型目录，校验文件大小、safetensors 头、张量名和
   SHA256，并忽略 `.qkdownloading`、`.part`、`.partial`、`.tmp` 和 `.download`。
2. direct loader 使用 `model_factory()` 加载 H3 DiT、Qwen3-VL、视频 VAE 和音频
   VAE，再交给 `mmgp.offload.profile(profile_no=4)` 管理显存与固页内存。
3. 图片由 Pillow 归一化；视频和音频先由 FFmpeg 统一到 24fps、RGB、32kHz、双声道，
   再以 tensor/WAV 送入 pipeline。
4. 生成结果写成 H.264/yuv420p MP4，同时保留 32kHz stereo float WAV。写入使用临时
   文件和原子替换，取消或失败不会留下半成品。

## 支持能力

- FL2VA：`text_to_video`、`first_frame`、`last_frame`、`first_last_frame`。
- Ref2VA：最多 9 张图片、3 段视频、3 段音频，总计最多 12 个参考文件。
- 音频参考不能单独使用，音频数量不得超过视觉参考数量；视频参考总时长、音频
  参考总时长均不得超过 15 秒。
- 本地审计补丁为固定 pipeline 增加显式 `video_guide3` 和 `audio_guide3` 参数。
  底层 transformer/packing 已经使用可变长度 refs 列表，因此该补丁不改动模型计算。
- 输出固定为 24fps、32kHz、双声道；基准请求为 `864x480`、124 帧、20 步，约 5.17 秒。

## 性能档位

- `stable`：SDPA、MMGP profile 4、QKV 分割、FFN 分块和 VAE 时空瓦片。
- `balanced`：在 stable 基础上尝试 SageAttention 2，SM120、NaN 或一致性检查失败时
  自动回退 SDPA。
- `turbo`：只有通过基准门禁后才启用 Spectrum；默认不叠加其他未经验证的跳步方案。

## Turbo LoRA 采样

采样预设独立于 `stable`、`balanced`、`turbo` 性能档位：

| `sampling_preset` | 推荐步数 | Turbo LoRA | 说明 |
|---|---:|---|---|
| `standard` | 默认 20 | 关闭 | 质量与性能基线 |
| `turbo_quality` | 默认 8 | ckpt500，默认 `0.85` | 高质量减步起点；步数可独立调整，仍需同种子 A/B 验收 |
| `turbo_fast` | 默认 4 | EMA ckpt850，默认 `0.85` | 人像快速起点；步数可独立调整，依次回退非 EMA T8 ckpt850 和 ckpt500 |

WanGP H3 pipeline 已原生分别推进视频 shift 12 与音频 shift 3，两条 schedule 使用同一
步数但不同 sigma 时间轨迹，因此这里不复制 ComfyUI sampler，也不再叠加其 Jacobian
修正。8 步高质档加载固定非 EMA ckpt500：

```text
文件：minimax_h3_turbo_4step_ckpt500.safetensors
大小：779849872 bytes
SHA256：82d0acff583b04ad9a4238a7440b584b56094bfb7c4fdb2981f67c7a4784b62d
Hugging Face revision：c842a8f9a4043d7a8d0c0b495e20417fa10e5d62
```

4 步快速档优先加载已配置的 EMA ckpt850。来源可以是 `data/models/loras`、任一
`model_roots` 外部模型根目录，或 `H3_TURBO_FAST_EMA_LORA_PATH` 指定的绝对路径：

```text
文件：minimax_h3_turbo_4step_ema_ckpt850.safetensors
大小：779849816 bytes
SHA256：5a6eeba171cf183020a4ad48774bb2968f29f8168afd6ec17a04987f3528b4ea
Hugging Face revision：7a44622816e16032cb0b6d044d8820da39a1dfdc
```

若 EMA 文件缺失，引擎会使用项目根目录的非 EMA T8 ckpt850，并在预检、能力信息和输出
指纹中记录颗粒风险：

```text
文件：minimax_h3_turbo_4step_ckpt850_T8_comfyui.safetensors
大小：779858904 bytes
SHA256：f99fd07f78b3c62ad40d46252bc7caed5ea5fff78460d7014a949c2bfba766c4
源权重 SHA256：86c912dd81b87b57eb7433eb95320908e12a7e35964356c1db12a13f13b7219f
```

加载前必须同时通过大小、safetensors 张量结构和 SHA256 校验。该检查点包含 259 对 LoRA
适配器。pruned INT8 Transformer 保留的 208 对主干适配器由 MMGP 加载；被压缩掉的
51 对 AdaLN 适配器则由 H3 Studio 使用固定 `h3_silu_temb_grid.safetensors` 恢复其
时间条件增量，即 `208 + 51 = 259`，不是静默丢弃 AdaLN 权重。

安装固定权重：

```powershell
.\scripts\download-turbo-lora.ps1
```

只要 `sampling_preset` 不是 `standard`，编译器就会关闭 Spectrum/BlockCache。减步 LoRA
与近似缓存默认不叠加，避免同时改变实际 DiT 评估次数和块级计算路径，污染 20/8/4 步
质量比较。后续若实验性组合另行通过速度、NaN、黑帧、时序稳定和音画同步验收，也必须
作为单独预设发布，不能悄悄改变现有三个预设的语义。

请求可用 `turbo_lora_strength` 在 `0.50-0.95` 内覆盖预设值。该数值参与 pipeline 缓存键、
公开运行设置和基准指标，保证不同强度的结果不会错误复用同一个已加载适配器。

EMA ckpt850 是 `turbo_fast` 的首选权重。非 EMA T8 ckpt850 仅作为本机回退；它可能对
皮肤和低纹理背景产生过锐与高频颗粒，因此正常请求默认 `0.85` 且最高 `0.95`。T8 的
ComfyUI 双时钟节点、VHS 数据对象和
BlockCache 节点仍不是本引擎依赖。本项目不会复制、改名或随便携包重分发这些 EXP 权重
和节点；用户自行放置时应遵守对应仓库与权重页面的许可证。ComfyUI 前缀会在内存中做
规范化，原文件保持只读不改名。

当前 AdaLN 补偿与时间嵌入网格改编自
`Larryvrh/ComfyUI-MiniMax-H3-Turbo`，审计提交为
`96cc1ddc001617da132dd73f31cd43666bf1d8d4`，来源代码采用 Apache License 2.0。
署名见 `h3_engine/third_party/MiniMax-H3-Turbo-NOTICE.txt`，完整条款见相邻的
`MiniMax-H3-Turbo-LICENSE.txt`。ckpt500 权重在运行时从固定 Hugging Face revision
另行下载，不包含在源码 wheel 中，其使用仍受上游权重条款约束。

不按时间切开主 DiT。分块只用于 VAE、FFN、QKV 和权重流送，避免破坏跨帧及音画联合
注意力。TeaCache/EasyCache、通用时间切片、TensorRT/ONNX、全模型 `torch.compile`
和未审计的 Sage3/FP4 attention 不属于默认路径。

## Python API

```python
import threading
from h3_engine import create_engine

engine = create_engine({"turbo_enabled": False})
request = {
    "mode": "text_to_video",
    "prompt": "A locked-off cinematic shot with synchronized rain ambience.",
    "width": 864,
    "height": 480,
    "frame_count": 124,
    "steps": 20,
    "seed": 42,
    "profile": "balanced",
    "sampling_preset": "standard",
}

report = engine.preflight(request)
if report.ready:
    result = engine.generate(request, progress_cb=print, cancel_event=threading.Event())
```

稳定接口：

- `create_engine(config=None) -> H3Engine`
- `engine.capabilities() -> dict`
- `engine.diagnostics() -> dict`
- `engine.scan_models(paths=None, hash_policy="cached", verify=None)`
- `engine.preflight(request) -> PreflightReport`
- `engine.generate(request, progress_cb=None, cancel_event=None) -> GenerationResult`
- `engine.cancel()` / `engine.close()`

## 安装与测试

开发测试使用 CPython `3.11.x`；发布 sidecar 固定为 CPython `3.11.14`。从项目根目录执行：

```powershell
.\.venv-h3\Scripts\python.exe -m pip install -e ".\backend[test]" -e ".\engine[test]"
.\scripts\Test-H3.ps1 -Suite engine
```

统一入口会为 engine 使用独立 pytest 进程和仓库外 basetemp；不要把 backend、engine
和 scripts 测试目录合并到同一个 pytest 命令中。

CPU 测试不需要下载大模型，覆盖请求编译、3 路参考上限、模型扫描、direct loader
隔离、禁止导入、设备状态恢复、媒体预处理、取消清理和 Sage2 回退。

## GPU 验证边界

当前开发解释器没有完整 Torch/MMGP/CUDA 运行栈，因此代码测试不等于真实 H3 GPU
兼容性证明。发布整合包前，必须在目标 CPython 3.11 sidecar 和 5060 Ti 16GB 上实测：

- T2V、首帧、首尾帧和图片/视频加音频 Ref2VA 四条 GPU 路径；
- 冷/热加载、文本编码、采样、VAE、封装、总耗时、峰值显存和峰值内存；
- H.264/yuv420p、24fps、32kHz stereo、音画同步、无 NaN/黑帧及同种子 A/B；
- Turbo 只有在相对 SDPA 至少快 25% 且通过质量门禁后才对外开放。
