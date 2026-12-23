# ManiaLab 2.0

ManiaLab 是面向 osu!mania 6–10K 的本地智能制谱工作台（以 7K / 10K 为核心），采用纯 **Mapperatorinator V32 + Torosu** 架构。`v32` 为旗舰版、`v32-mini` 为快速版；检测到 NVIDIA GPU 时自动启用 CUDA，无 GPU 时回退至 CPU。工程指标与自动化测试仅用于验证软件链路，最终出谱质量以试听和 osu! 实打为准。

## 下载与版本

- **[下载 ManiaLab 2.0（v0.2.0）Windows x64 便携工作台](https://github.com/zhyzx35607/ManiaLab/releases/download/v0.2.0/ManiaLab-0.2.0-windows-x64-workbench.zip)**
- 版本发布页：[Releases / v0.2.0](https://github.com/zhyzx35607/ManiaLab/releases/tag/v0.2.0)（SHA-256 见附件 `SHA256SUMS.txt`）

> 完整解压单文件 ZIP 后运行 `ManiaLab.exe`。首次使用 V32 时，按界面提示点击「准备 V32 运行环境」拉取独立运行时与模型权重。

## 核心特性

- **极速本地 Timing 与防漏音**：`fast_timing` 1–2 秒测出精确 BPM / Offset 与波形（无旧版 Basic Pitch 依赖），配合 Demucs 人声分离重混与双路人声补洞，降低漏音与断条。
- **V32 多键数直出与构型编排**：覆盖 6K–10K，支持 `ranked_composer`（分段动态起伏）、`sculptural_legato` / `sculptural_peak` 弹性多键重排及 `tourney_release` v7（赛图放手协调），并在缺失 `torosu-cli` 时对构型重排模式优雅降级。
- **单曲与 20 首批量工作流**：按单首持久化进度（中断或刷新后可续跑，按 `created_at` 淘汰最旧任务）；支持单个合集 `.osz` 或独立 `.osz` ZIP 导出。
- **竖屏预览与规范导出**：内置下落式预览、拍线试听、本地 LoRA 加载（`assets/lora/<名称>/`）与 `type=128` 规范 LN 序列化。

## 目录结构

| 目录 / 文件 | 用途 |
| --- | --- |
| `manialab/mania_schema.py` | 单一真相源：6–10K 手型分区、编排模式白名单与红线解析 |
| `manialab/sculptural/` | 构型作曲与 V32 6–10K 编排子包（门面：`manialab/sculptural_composer.py`） |
| `manialab/v32/` | V32 请求校验、后处理与生成流水线子包（路由壳：`manialab/v32_routes.py`） |
| `manialab/` | HTTP 服务、`fast_timing`、Torosu 桥接、任务与原子存储、`type=128` 导出 |
| `static/` & `static/js/` | 零构建 Web 工作台界面（`<script defer>` 模块化拆分） |
| `engines/torosu_cli/` | 只读复用 Torosu Rust CLI（6–10K 转换与键型分析） |
| `scripts/` | Windows Workbench 便携构建、离线 EXE 烟测与 V32 worker 脚本 |
| `training/` | 6–10K 数据集构建与 LoRA 训练套件（与运行时锁定同一 Mapperatorinator `98c71eaf`） |
| `tests/` | pytest 单元测试与 Playwright 浏览器回归测试 |
| `workspace_exp/` | `.gitignore` 忽略目录，存放离线实验、临时构建与对比 `.osz` 包 |

## 文档导航

- [快速开始](docs/quick-start.md) · [架构说明](docs/architecture.md) · [开发与验证](docs/development.md) · [续接进度](docs/PROGRESS.md)
- [脚本索引](scripts/README.md) · [阶段路线图](ROADMAP.md) · [第三方许可](THIRD_PARTY_NOTICES.md)
