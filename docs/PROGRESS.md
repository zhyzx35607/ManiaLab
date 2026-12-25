# ManiaLab 3.0 续接进度（冷启动快照）

更新：2026-12-25。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **Phase 0–5（工单 #06–#11）工程实现与文档全部收口**。当前处于**「等待人类 RTX 4050 实机 + 真实 LLM API + 真曲 osu! 实打验收」**状态。
- **验证状态**：
  - `compileall` 0 错误、`node --check` 全过、`git diff --check` 干净；
  - `pytest -q` **860 passed / 1 skipped / 0 failed**（含 `test_media_cache_and_semantic.py`、`test_compiler.py`、`test_agent_pipeline.py`）；
  - Playwright（Edge）**3 passed / 0 failed**（直连真实缓存/5轨频谱回退/语义乐谱/编译器/导出链路）；
  - Rust `torosu-cli` `cargo test --locked` **22 passed / 0 failed**（15 unit + 7 CLI）；
  - 多曲风对比基准（合成声学样本，输出仅在 `.gitignore` 的 `workspace_exp/v3_demo_packs/`）：
    - `fast_182bpm` (7K/10K, `rhythm_percussive`): 冷 568.8 ms → 热 **65.5 ms (8.7×)**，编译 8.1–13.9 ms，`4.68–4.74★`；
    - `pop_128bpm` (7K×2 Take, `pop_narrative`): 冷 626.8 ms → 热 **37.9 ms (16.5×)**，编译 6.3–7.3 ms，`3.78–4.02★`，`NPS contrast 5.76`；
    - `ballad_78bpm` (7K/10K, `vocal_release`): 冷 721.5 ms → 热 **32.9 ms (21.9×)**，编译 2.7–3.4 ms，`1.75–1.96★`，`LN 97–100%`。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree，严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 待人类完成的真实体验验收（下一轮接手优先关注）

1. **RTX 4050 6 GB+ 神经分轨实测**：安装 `BS-Roformer-SW` / `htdemucs_6s` 运行时，验证 `scripts/separate_5stems_worker.py` 单阶段峰值显存 ≤ 4.5 GB 与真实 5 轨质量。
2. **真实 LLM API 联调与真曲 osu! 实打**：在设置抽屉填入 DeepSeek 等 OpenAI 兼容 API Key 并点「测试连接」，导入真实高 BPM 快歌 / 流行 / 抒情慢歌导出 `.osz`，在 osu! 内实打评价小设计、放手呼吸与手部舒适度。
3. **如发现手感问题**：按单张工单微调 `manialab/compiler/` 原语表达力或 `manialab/agent/` Prompt，严禁硬编码套路模板。

## 已锁定关键决策备忘（防后续模型跑偏）

- **彻底反模板**：Prompt 只向 LLM 解释 6 维编舞原语、手绘覆盖接口与硬护栏，严禁硬编码人类举例的小设计套路。
- **API Key 安全**：仅存本机 `data_root/user_settings.json`；接口响应脱敏，异常与日志强制 `scrub_secret`。
- **不发 Release / 不打 tag**：未获用户明确指令前严禁发布 GitHub Release 或创建版本 tag。

## 最近 5 张已完成工单

### 1. 工单 #11 — Phase 5：多曲风基准测试、全栈基线核验与 3.0 文档收口（当前）
- 生成 3 风格 6 份对比 `.osz` 基准包至 `workspace_exp/v3_demo_packs/`（未入库），验证 ZIP CRC、Bookmarks、`type=128` LN 与 8.7×–21.9× 缓存提速。
- 复核 Rust `cargo test --locked` 22/22、`pytest` 860/1 skipped、Playwright Edge 3/3。
- 全面更新 `README.md`、`ROADMAP.md`、`docs/architecture.md` 与本文件至 ManiaLab 3.0 收口状态。

### 2. 工单 #10 — Phase 4：三阶段 LLM 谱师 Agent 与前后端全接通（`b25f15c`）
- 新增 `manialab/agent/`（6 模块）、`manialab/agent_routes.py`、`POST /api/settings/test-llm` 与前端 Agent 徽章/ASCII 预览/实时缓存刷新；`test_agent_pipeline.py` 5/5。

### 3. 工单 #09 — Phase 3：通用 6–10K 原生编舞编译器（`f841539`）
- 新增 `manialab/compiler/`（6 模块）；`test_compiler.py` 10/10。

### 4. 工单 #08 — Phase 2：全局 `audio_sha256` 缓存与 5 轨语义引擎（`92b75dd`）
- 新增 `media_cache.py`、`stem_engine.py` + `scripts/separate_5stems_worker.py`、`semantic_score.py` 与缓存徽章。

### 5. 工单 #07 — Phase 1：大瘦身与极简双 Tab 前端重建（`6df49ce`）
- 净删 18,280 行旧代码与旧前端；落地 `settings_routes.py`、`.osz` 仅音源+红线导入、手动 Timing 与极简双 Tab 前端。
