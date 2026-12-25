# ManiaLab 3.0 续接进度（冷启动快照）

更新：2026-12-25。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#12 已完成**。Ticket #12 针对用户 RTX 4050 实机实测暴露的对音错乱、中轴黄条纵连、批量详情弹回与界面简陋 5 大根因完成全面修复，并在真曲 `第57次取消发送.mp3` 上通过 **`hdemucs_4s_cuda` + `v32-mini` 神经骨架 + 动力学键型编译器** 实测验证。
- **验证状态**：
  - `compileall` 0 错误、`node --check` 全过、`git diff --check` 干净；
  - `pytest -q` **863 passed / 1 skipped / 0 failed**（80.50s）；
  - Playwright（Edge）**3 passed / 0 failed**（23.0s，已验证批量运行中 `<details>` 不塌缩与「查看详情」跳转完整诊断面板）；
  - Rust `torosu-cli` `cargo test --locked` **22 passed / 0 failed**（Ticket #11 复核未变更 Rust 代码）；
  - **RTX 4050 真曲实测（`第57次取消发送.mp3`，86 BPM，7K，`vocal_release`，输出在 `workspace_exp/ticket12_real_verify/`）**：
    - 分轨：`hdemucs_4s_cuda`（`neural=True`）；采音：`v32-mini` 神经骨架（`1,625` 物件，已写入全局缓存）；
    - 分段：`6` 段（最大 `16` 小节），Intro `2.18` → Pre `5.62` → Chorus `9.99` → Pre `5.42` → Chorus `4.08` → Outro `1.79` NPS（对比度 **`8.20`**）；
    - 手感指标：`875` 物、`3.04★`、`LN 85.6%`、左/中/右 **`44.0% / 11.1% / 44.9%`**、7 列分布 `[137, 121, 127, 97, 123, 124, 146]`（最高单轨仅 **`16.7%`**）、BPM 自适应短纵连仅 `6` 个、最长同轨连打 **`2`**、编译 `142.26 ms`。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree，严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议（等待人类实打与联调）

1. 重启本地工作台（`.\workspace_exp\build-venv\Scripts\python.exe .\launcher.py --port 8080`），对 `第57次取消发送.mp3`（已预热 `hdemucs_4s` 与 `v32-mini` 骨架缓存）直接开启 LLM 导演生成并导入 osu! 实打体验。
2. 如发现低置信度自动拍线（如 86 vs 172 BPM），可在单曲详情页黄色告警条一键切换倍/半速候选再重抽。
3. 后续如对某类乐句质感或 LLM 响应耗时有进一步诉求（如加 Stage 2 并发/超时策略或 `BS-Roformer-SW` 权重），按单张工单推进。

## 已锁定关键决策备忘（防后续模型跑偏）

- **彻底反模板**：Prompt 只向 LLM 解释 6 维编舞原语、手绘覆盖接口与硬护栏，严禁硬编码人类举例的小设计套路。
- **诚实来源标注**：`provenance` 必须如实暴露 `hdemucs_4s` / `spectral_fallback`、`v32_neural` / `acoustic_onset_fallback` 与低置信度 Timing，禁止伪装神经模型。
- **API Key 安全**：仅存本机 `data_root/user_settings.json`；接口响应脱敏，异常与日志强制 `scrub_secret`。

## 最近 5 张已完成工单

### 1. 工单 #12 — 修复对音/键型核心根因（CUDA HDemucs + V32 神经骨架 + 动力学键型编译器 + Studio UI）（当前）
- `stem_engine.py` 新增 `ENGINE_HDEMUCS_4S` 自动探测本机 V32 venv CUDA 与 `hdemucs_high_trained.pt`；`semantic_score.py` 升级局部自适应瞬态降噪并强制单段 ≤ 16 小节。
- `agent/pipeline.py` 打通 Layer 4 `v32_skeleton` 全局缓存（修复 `models[variant]["ready"]` 字段与 `output_dir` 预建目录冲突 `WinError 183`）。
- `compiler/compiler.py` 与 `guardrails.py` 改用 V32 骨架为节奏真相源 + `_ErgonomicState` 人体工学代价求解器（彻底消除中轴黄条 1/4 纵连与取模滚梯），新增连续纵连打散护栏、BPM 自适应 `short_jack_count`、`max_lane_share` 与 `max_consecutive_same_lane`。
- 前端修复 `pollJob` 瞬时网络抖动重试与 `batch-ui.js` 就地更新 DOM（不销毁 `<details>`），新增「查看详情」跳转单曲 Studio 诊断面板（来源/置信度/候选一键切换、10 项 KPI、可点击段落 NPS 条图、Stage 1/2/3 导演报告）；修正 `README.md` 启动命令。

### 2. 工单 #11 — Phase 5：多曲风基准测试与 3.0 文档收口（`cbe3cef`）
- 生成 3 风格 6 份基准 `.osz` 至 `workspace_exp/v3_demo_packs/`，核验 Rust 22/22、更新 `README.md` / `ROADMAP.md`。

### 3. 工单 #10 — Phase 4：三阶段 LLM 谱师 Agent 与前后端全接通（`b25f15c`）
- 新增 `manialab/agent/`（6 模块）、`manialab/agent_routes.py`、`POST /api/settings/test-llm` 与 ASCII 审谱闭环。

### 4. 工单 #09 — Phase 3：通用 6–10K 原生编舞编译器（`f841539`）
- 新增 `manialab/compiler/`（6 模块）；`test_compiler.py` 10/10。

### 5. 工单 #08 — Phase 2：全局 `audio_sha256` 缓存与 5 轨语义引擎（`92b75dd`）
- 新增 `media_cache.py`、`stem_engine.py`、`semantic_score.py` 与缓存徽章。
