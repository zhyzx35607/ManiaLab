# ManiaLab 3.0 续接进度（冷启动快照）

更新：2026-12-25。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **Phase 4（工单 #10）已完成**——三阶段 LLM 谱师 Agent（`manialab/agent/`：`llm_client.py` / `analyst.py` / `choreographer.py` / `critic.py` / `pipeline.py`）、`manialab/agent_routes.py`、`POST /api/settings/test-llm` 与极简双 Tab 前端全量接通。
- **验证状态**：`compileall` 0 错误、`node --check` 全过、`pytest` **860 passed / 1 skipped / 0 failed**（`test_agent_pipeline.py` 5/5）、Playwright（Edge）**3 passed / 0 failed**（直连真实 Agent/缓存/编译管线与 `.osz` 下载）、Rust 基线 **22/22**。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree，严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一张待执行工单：Ticket #11（Phase 5 — 多曲风对比出包、性能基准与 3.0 收口）

1. **多曲风真实 `.osz` 对比包实测（输出仅放 `.gitignore` 的 `workspace_exp/`）**：
   - 覆盖高 BPM 快歌、中速流行、抒情慢歌（含 7K 与 10K，以及单曲连抽多版对比包），用 `rosu-pp`、compile_ms、LN 占比、左右手负荷、段落 NPS 对比度与缓存二次命中加速比出量化体检表。
   - 若本地 `workspace_exp/` 或用户目录存在真实音频/音源，优先补充真实音乐 `.osz` 试打样本。
2. **全端基线与文档收口**：
   - 跑通 `cargo test --locked`、全量 `pytest -q` 与 Playwright（Edge）。
   - 更新 `README.md`（简洁 ManiaLab 3.0 使用与配置说明，含 RTX 4050 6 GB 目标、OpenAI 兼容 API、双 Tab 工作流与 0-API 回退）、`ROADMAP.md` 与 `docs/architecture.md`，标记 3.0 核心链路收口（不打 tag、不发 GitHub Release）。

## 已锁定关键决策备忘（防后续模型跑偏）

- **彻底反模板**：Prompt 只向 LLM 解释 6 维编舞原语、手绘覆盖接口与硬护栏，严禁硬编码人类举例的小设计套路。
- **API Key 安全**：仅存本机 `data_root/user_settings.json`；接口响应脱敏，异常与日志强制 `scrub_secret`。
- **Token 充裕**：Stage 1 输入完整逐小节 5 轨语义，Stage 2 分块输入完整逐拍事件，Stage 3 回传 `rosu-pp` + 顶→下 ASCII 列网格谱面图。

## 最近 5 张已完成工单

### 1. 工单 #10 — Phase 4：三阶段 LLM 谱师 Agent 与前后端全接通（当前）
- 新增 `manialab/agent/{__init__,llm_client,analyst,choreographer,critic,pipeline}.py`（零新增依赖标准库客户端、`<think>`/fence JSON 解析、严格 API Key 脱敏、Stage 1→2→3 ASCII 自审闭环与 0-API 本地自适应回退）。
- 新增 `manialab/agent_routes.py`（`POST /api/projects/<pid>/agent-generate`、`POST /api/batch/agent-generate` 与断点续跑支持）及 `POST /api/settings/test-llm`。
- 更新极简前端（设置抽屉「测试连接」按钮、Agent 模式徽章、折叠式 ASCII 列网格预览、单曲/批量直连 Agent 管线与实时缓存计数刷新）。
- 新增 `tests/test_agent_pipeline.py`（5/5）并升级 `tests/browser/` 夹具直连真实离线管线；`pytest` 860/1 skipped，Playwright Edge 3/3。

### 2. 工单 #09 — Phase 3：通用 6–10K 原生编舞编译器（`f841539`）
- 新增 `manialab/compiler/{__init__,blueprint,guardrails,ascii_render,compiler,default_blueprint}.py`；`test_compiler.py` 10/10。

### 3. 工单 #08 — Phase 2：全局 `audio_sha256` 缓存与 5 轨语义引擎（`92b75dd`）
- 新增 `media_cache.py`（4 层缓存）、`stem_engine.py` + `scripts/separate_5stems_worker.py`、`semantic_score.py` 与前端缓存徽章。

### 4. 工单 #07 — Phase 1：大瘦身与极简双 Tab 前端重建（`6df49ce`）
- 净删 18,280 行旧代码与旧前端；落地 `settings_routes.py`、`.osz` 仅音源+红线导入、手动 Timing 与极简双 Tab 前端。

### 5. 工单 #06 — ManiaLab 3.0 宪章、架构蓝图与跨设备交接基线（`d35ef76`）
- 重写 `AGENTS.md`、`docs/architecture.md`、`ROADMAP.md`、`docs/PROGRESS.md`。
