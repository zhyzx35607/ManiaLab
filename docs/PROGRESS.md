# ManiaLab 3.0 续接进度（冷启动快照）

更新：2026-12-25。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **Phase 3（工单 #09）已完成**——通用、无模板偏见的 6–10K 原生编舞编译器 `manialab/compiler/`（6 个正交可组合维度 + 逐拍手绘覆盖 + 硬护栏 + `.osu` Bookmarks + ASCII 列网格渲染器）已落地。
- **验证状态**：`compileall` 0 错误、`node --check` 全过、`pytest` **855 passed / 1 skipped / 0 failed**（`test_compiler.py` 10/10，0.12s）、Playwright（Edge）**3 passed / 0 failed**、Rust 基线 **22/22**。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree，严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一张待执行工单：Ticket #10（Phase 4 — 三阶段 LLM 谱师 Agent + 自修闭环）

1. **新建 `manialab/agent/` 子包**（充裕 Token 预算，通用 OpenAI 兼容协议 + 0-API 本地回退）：
   - `llm_client.py`：基于标准库 `urllib.request` 实现零新增依赖的 OpenAI 兼容 Chat Completions 客户端（支持 DeepSeek / SiliconFlow / OpenRouter / Ollama / 自定义），含连通性测试 `POST /api/settings/test-llm` 与严格 JSON 提取容错；绝不在日志/异常中泄漏 `api_key`。
   - `analyst.py`（Stage 1 — 整曲解读与立意）：输入完整 `music_score.json`、目标键数、目标星数、风格偏好与用户一句话要求，产出整曲流派/BPM 体感/情绪弧线与全曲编舞立意。
   - `choreographer.py`（Stage 2 — 逐段编舞与《创作笔记》）：逐段读取拍级 5 轨事件、重复段关系与前段手部收尾状态，使用 6 维通用编舞原语与关键拍 `beat_overrides` 自由构思小设计，输出合法 `ChartBlueprint` 与带时间戳《谱师创作笔记》。
   - `critic.py`（Stage 3 — 实打视角自检 + ASCII 谱面视觉审校）：调用 `compile_chart` + `render_key_moments_ascii`，将 `rosu-pp` 星数/NPS/左右手负荷/段落对比度与 **ASCII 列网格谱面图**回传 LLM Critic，最多执行 1–2 轮快速蓝图打磨（绝不重跑分轨和 V32）。
   - `pipeline.py`：统一编排 `run_agent_chart_generation(...)`（命中 `media_cache` 的 5 轨与 `music_score.json`；未配 API Key 或调用失败时无缝降级至 `build_adaptive_blueprint` 本地回退）。
2. **接通 HTTP 路由与极简前端**：
   - 新增 `POST /api/projects/<pid>/agent-generate`（支持 `draw_count` 1–4 版同包、单曲缓存秒级重抽）与 `POST /api/settings/test-llm`；
   - 更新设置抽屉（加「测试连接」按钮）与单曲/批量前端优先走 Agent 管线（无 GPU 亦可完整出 `.osz` 与《谱师创作笔记》！）。
3. **验收标准**：Mock LLM 端到端回归（含 Stage 1→2→3 ASCII 视觉审校与自修轮次、API Key 零泄漏、0-API 回退、多版同包 `.osz`）；Playwright Edge 全绿；同一提交更新本文件与 `docs/architecture.md` 并推送。

## 已锁定关键决策备忘（防后续模型跑偏）

- **彻底反模板**：Prompt 只向 LLM 解释 6 维编舞原语与人体工学护栏，严禁把人类举例的“小设计”硬编码为固定模板清单。
- **Token 充裕**：不为了省 Token 阉割逐小节/逐拍语义输入或 ASCII 视觉审校。

## 最近 5 张已完成工单

### 1. 工单 #09 — Phase 3：通用 6–10K 原生编舞编译器（当前）
- 新增 `manialab/compiler/{__init__,blueprint,guardrails,ascii_render,compiler,default_blueprint}.py`。
- 实现 6 维正交原语 + `beat_overrides` 手绘覆盖 + 硬护栏（零重叠/拍格/手部并发上限）+ `rosu-pp` 评估 + `.osu` Bookmarks + 顶→下 ASCII 网格可视化。
- 新增 `tests/test_compiler.py`（10/10 通过，0.12s；全键数 6–10K `< 50ms` 编译）；修复 `Note` dataclass 字段顺序（统一 keyword args）。

### 2. 工单 #08 — Phase 2：全局 `audio_sha256` 缓存与 5 轨语义引擎（`92b75dd`）
- 新增 `media_cache.py`（4 层缓存）、`stem_engine.py` + `scripts/separate_5stems_worker.py`、`semantic_score.py`；接通设置统计/清理、跨项目缓存复用与前端真实缓存徽章。

### 3. 工单 #07 — Phase 1：大瘦身与极简双 Tab 前端重建（`6df49ce`）
- 净删 18,280 行旧代码与旧前端；落地 `settings_routes.py`、`.osz` 仅音源+红线导入、手动 Timing、批量单曲覆盖 + 多版同包与极简双 Tab 前端。

### 4. 工单 #06 — ManiaLab 3.0 宪章、架构蓝图与跨设备交接基线（`d35ef76`）
- 重写 `AGENTS.md`、`docs/architecture.md`、`ROADMAP.md`、`docs/PROGRESS.md`。

### 5. 工单 #05 — Rust + Playwright 全端验证与声明收口（`a47dae7`）
- `cargo test --locked` 22/22，修复 Ticket #02/#04 前端回归，Playwright Edge 82 passed。
