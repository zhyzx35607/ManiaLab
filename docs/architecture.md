# 架构说明

ManiaLab 2.0 已收敛为纯 **V32 + Torosu + Workbench** 架构，由本地 HTTP 服务、极速 Timing 分析、V32 全曲分段推理、6–10K 构型编排精雕导出、零构建模块化前端及 Windows Workbench 便携构建工具组成。

| 层 | 核心入口 | 职责 |
| --- | --- | --- |
| 领域真相源 | `manialab/mania_schema.py`、`domain.py` | 6–10K 手型分区、编排模式白名单与红线解析；`Note` 模型与 `type=128` 规范导出 |
| 启动与 HTTP | `launcher.py`、`manialab/server.py`、`manialab/*_routes.py` | 本机安全校验（Host/Origin/CSRF/CSP）、7 组核心路由、单曲/批量/导出协调 |
| 任务与存储 | `manialab/task_service.py`、`storage.py` | 任务生命周期、取消、按 `created_at` 淘汰批量历史、原子写盘与 Zip 防护 |
| 极速 Timing | `manialab/fast_timing.py`、`timing.py`、`audio_io.py`、`audio_analysis.py` | FFmpeg 解码、高置信精确 BPM/Offset 采纳、倍速细分与拍格诊断 |
| V32 流水线 | `manialab/v32/{options,postprocess,pipeline}.py`、`v32_routes.py`、`v32_engine.py` | 参数校验、Demucs 人声凸显、分段防倒挂推理、多键数复用、构型降级兜底 |
| 构型与排键 | `manialab/sculptural/`、`v32_phrase_composer.py`、`anti_capsule.py`、`torosu_bridge.py` | 段落分类、声部证据、`legato_release`/`ranked_peak`/`tourney_release` v7、Torosu CLI |
| 已有谱改造 | `manialab/generation.py`、`arrange.py` | 仅服务 `mode="remap"`（导入谱面 6–10K Torosu 转键与 LN 整形） |
| 前端界面 | `static/index.html`、`static/app.js`、`static/js/*.js` | 零构建 `<script defer>` 模块化界面（核心工具、Timing、画布、20 首批量与预览） |
| 构建与验证 | `scripts/package_assets.py`、`build_windows.py`、`build_provenance.py`、`verify_portable.py` | 唯一 `workbench` profile 打包、递归 `manialab/**/*.py` 镜像与离线 EXE 烟测 |

## 关键架构不变量

1. **音频时钟与制谱时钟分离**：采音、分段与能量包络使用原始音频时钟；制谱量化与导出使用制谱时钟，通过 `audio_shift_ms` 显式隔离。
2. **构型重排与 Torosu 解耦**：`sculptural_legato` / `sculptural_peak` / `tourney_release` 跳过前置 `ranked_composer` 全量改写与 Torosu 转换；缺失 `torosu-cli` 时统计降级为纯 Python `_pill_rows`。
3. **多键数密度隔离**：`7k_to_torosu` 多键数生成时，`retain_model_7k` 仅将主 7K 的密度设为 `none`，不污染 10K 等次目标的 `torosu_density`。
4. **运行与训练上游对齐**：`manialab/upstream.py`、`assets/model-manifest.json`、`training/train_10k_lora.py`、`training/package_4050_kit.py` 锁定同一 Mapperatorinator 提交 `98c71eaf`。
