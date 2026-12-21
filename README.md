# ManiaLab 2.0

ManiaLab 是面向 osu!mania 6–10K 的本地智能制谱工作台（以 7K / 10K 为核心）。以 Mapperatorinator V32 Full 为旗舰引擎、`v32-mini` 为快速版；检测到 NVIDIA GPU 时自动启用 CUDA，无 GPU 时回退至 CPU。工程指标与自动化测试仅用于验证软件链路，最终出谱质量以试听和 osu! 实打为准。

## 下载正式版

- **[下载 ManiaLab 2.0（v0.2.0）Windows x64 便携工作台](https://github.com/zhyzx35607/ManiaLab/releases/download/v0.2.0/ManiaLab-0.2.0-windows-x64-workbench.zip)**
- 版本发布页：[Releases / v0.2.0](https://github.com/zhyzx35607/ManiaLab/releases/tag/v0.2.0)（SHA-256 校验值见同页附件 `SHA256SUMS.txt`）

> 请完整解压单文件 ZIP 后运行 `ManiaLab.exe`（不要下载 GitHub Tags 页面自带的源码压缩包）。首次使用 V32 时，按界面提示点击「准备 V32 运行环境」即可拉取独立运行时与模型权重。

## 核心特性

- **精确 Timing 与防漏音**：自动优先采用高置信精确 BPM / Offset 候选消除整曲漂移，配合 Demucs 人声分离重混与双路人声补洞，降低漏音与断条。
- **V32 多键数直出与构型编排**：覆盖 6K–10K，支持 `分段动态起伏 · 推荐`（`ranked_composer`）、弹性粗犷多键重排（`v2_bold_multikey`）及 `赛图放手协调 · 全曲融合（2–4★）`（`tourney_release` v7，兼顾长轨锁指、句间断条与双手均衡）。
- **单曲与批量工作流**：一次最多导入 20 首音频串行生成，按单首持久化进度（中断或刷新后可续跑）；完成后可导出单个合集 `.osz`（双击一次导入全部已完成歌曲）或独立 `.osz` ZIP。
- **竖屏预览与规范导出**：内置下落式预览、拍线试听与 `type=128` 规范 LN 序列化，避免客户端圈数 / LN 数统计错位；支持本地 LoRA（放入 `assets/lora/<名称>/`）。

## 实测推荐批量参数（9 首真曲验证）

以下组合已通过多首真实歌曲批量生成与 osu! 实打验证，适合大多数华语流行 / 古风 / ACG 曲目作为起手配置：

| 参数 | 推荐设置 |
| --- | --- |
| 曲风预设 | `精致 LN · 长条与放手`（`ln_focus`） |
| 目标难度 / 星 | `5.5` |
| V32 编排风格 | `分段动态起伏 · 推荐`（`ranked_composer`） |
| LN 比例倾向 | `55%` |
| 谱师风格 | `默认平衡 · 采音最准 & 人声长条最连贯（首选）` |
| 防漏音积极度 / 人声增强 | `+0.4` / `Demucs 分离重混` / 开启双路人声补洞 |
| Torosu 密度 / LN 形态 | `保持原密度`（`none`） / `保留原 LN`（`keep`） |
| CFG 引导强度 | `1.5`（已修复上游 CFG 反转问题） |
| V32 原生键型 | `混合 LN`（`ln_mixed`） |

> 若偏好《玫瑰花的葬礼》风格的全曲长轨锁手放手协调（2–4★），可将 V32 编排风格切换为 `赛图放手协调 · 全曲融合（2–4★）`（`tourney_release`）。

## 使用步骤

1. 导入单首或最多 20 首音频，检查自动 BPM / Offset（大变速歌曲可切换 V32 超级测拍或粘贴外部 Timing）。
2. 选择 6–10K 目标键数、曲风预设、目标星级与 V32 编排风格（可按需展开高级参数调整 `CFG`、谱师风格、LoRA）。
3. 开始生成并在竖屏下落预览中检查起音、LN 尾端与拍线。
4. 确认曲名 / 谱师 / 难度名后导出 `.osu`、单曲 `.osz`、批量合集 `.osz` 或独立谱包 ZIP。

## Windows 便携版说明

- 便携包内含 V32 按需安装器、FFmpeg 与 Torosu CLI；用户工程默认保存在 `%LOCALAPPDATA%\ManiaLab\projects`，升级新版本时解压至新目录即可。
- 自定义 LoRA 放置路径：`assets/lora/<名称>/`（需含 `adapter_config.json` 与 `adapter_model.safetensors`），重启或刷新界面后可选。
- 详细组件清单见包内 `release-manifest.json`，简明步骤见 `使用说明.txt`。

## 目录结构

| 目录 / 文件 | 用途 |
| --- | --- |
| `manialab/` | HTTP 服务、Timing 分析、V32 推理调度、`sculptural_composer` 编排与规范 `.osu/.osz` 导出 |
| `static/` | 本地 Web 工作台界面（单曲生成、批量队列、竖屏预览与导出） |
| `scripts/` | Windows 便携构建、离线 EXE 烟测、V32 分段 / 分离 worker 与人工验收工具 |
| `tests/` | pytest 单元测试与 Playwright 浏览器回归测试 |
| `docs/` | 架构说明、快速开始、开发验证与进度文档 |
| `assets/` / `engines/` / `vendor/` | 本地模型目录、Torosu CLI 与受管上游依赖（权重不入库） |
| `workspace_exp/` | `.gitignore` 忽略目录，存放离线实验、临时构建与对比 `.osz` 包 |

## 开发与文档

主程序与音频 worker 分别使用 `.venv/` 和 `.venv-audio/`。

- [快速开始](docs/quick-start.md) · [架构说明](docs/architecture.md) · [开发与验证](docs/development.md) · [续接进度](docs/PROGRESS.md)
- [脚本索引](scripts/README.md) · [阶段路线图](ROADMAP.md) · [第三方许可](THIRD_PARTY_NOTICES.md)
