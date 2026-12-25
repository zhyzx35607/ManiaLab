# ManiaLab 3.0 续接进度（冷启动快照）

更新：2026-12-25。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **Phase 2（工单 #08）已完成**——全局 `audio_sha256` 4 层内容寻址缓存、RTX 4050 6 GB 顺序显存 5 轨分离引擎与完整逐小节/逐拍语义乐谱提取器已全部落地并接通前后端。
- **验证状态**：`compileall` 0 错误、`node --check` 全部通过、`pytest` **845 passed / 1 skipped / 0 failed**（全量 842 + 3 修复复测全过）、Playwright（Edge）**3 passed / 0 failed**、`cargo test --locked` 未触碰 Rust（基线 22/22）。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree，严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一张待执行工单：Ticket #09（Phase 3 — 通用 6–10K 原生编舞编译器）

1. **严守彻底反模板原则**：绝不硬编码任何人类举例的固定“小设计套路”清单。
2. **新建 `manialab/compiler/` 子包**（单遍确定性，目标耗时 `< 0.5s`）：
   - `blueprint.py`：定义通用 `ChartBlueprint` 数据契约与校验（**6 个正交可组合维度**：声部层路由、键位空间拓扑与几何、尾端与放手语法、密度与张力呼吸、最终键数原生 Motif 记忆与变形、关键 1–2 小节逐拍手绘覆盖接口）。
   - `guardrails.py`：不可违背的物理/人体工学硬护栏（零同列重叠、严格拍格对齐、单手最大并发与跨度保护、无死锁放手窗）+ `.osu` Bookmarks 自动标注。
   - `compiler.py`：在最终目标键数（6–10K）上单遍把 `music_score.json` +（可选 V32 节奏骨架）+ `ChartBlueprint` 编译为合法 `list[Note]` 与 `rosu-pp` / 手部负荷体检报告。
   - `ascii_render.py`：将关键段落/小节渲染成直观的 **ASCII 列网格谱面图**（供 Ticket #10 LLM Critic 视觉审校使用）。
   - `default_blueprint.py`：纯音乐驱动的无模板基础蓝图生成器（0-API 默认回退使用，依据每首歌自身 BPM/动态/主角声部动态配置）。
3. **验收标准**：单测覆盖 6 维正交组合、手绘覆盖、物理护栏零违规、6–10K 全键数与 `< 0.5s` 编译耗时；ASCII 渲染清晰准确；全端回归绿灯；同一提交更新本文件与 `docs/architecture.md` 并推送。

## 已锁定关键决策备忘（防后续模型跑偏）

- **目标硬件**：最低 **RTX 4050（6 GB VRAM）**，顺序执行及时释放显存（≤ 4.5 GB）。
- **Token 充裕 + 三阶段 Agent**（Ticket #10）：Stage 1 整曲解读立意 → Stage 2 逐段编舞与创作笔记（含逐拍手绘覆盖）→ Stage 3 `rosu-pp` + **ASCII 列网格谱面图**视觉审校自修。
- **彻底反模板**：编译器只做 6 维正交通用原语 + 物理硬护栏。

## 最近 5 张已完成工单

### 1. 工单 #08 — Phase 2：全局 `audio_sha256` 缓存与 5 轨语义引擎（当前）
- 新增 `manialab/media_cache.py`（4 层共享缓存 + 统计/清理 + 版本/哈希校验）。
- 新增 `manialab/stem_engine.py` + `scripts/separate_5stems_worker.py`（`vocals/drums/piano/guitar/other` 主角、`bass` 仅低频辅助、`bs_roformer_sw` / `htdemucs_6s` 双神经档独立子进程释放显存 + 独立槽位 `spectral_fallback`）。
- 新增 `manialab/semantic_score.py`（Kick/Snare/Cymbal、人声分句/音高轮廓/气口、钢琴/吉他/其他事件、SSM 段落与重复配对）。
- 接通 `server.py`、`settings_routes.py`、`project_routes.py`、`analysis_routes.py`（新增 `semantic-analyze`/`semantic-score`）、`v32/pipeline.py`（Layer 4 骨架缓存）与前端真实缓存徽章。
- 新增 `tests/test_media_cache_and_semantic.py`；验证：`pytest` 845 passed / 1 skipped / 0 failed，Playwright Edge 3/3 passed。

### 2. 工单 #07 — Phase 1：大瘦身与极简双 Tab 前端重建（`6df49ce`）
- 删除 15 个淘汰后端模块、6 个旧前端文件与废弃测试（净删 18,280 行）；新增 `settings_routes.py`、`.osz` 音源+红线导入、手动 Timing、批量单曲覆盖 + 多版同包与极简双 Tab 前端。

### 3. 工单 #06 — ManiaLab 3.0 宪章、架构蓝图与跨设备交接基线（`d35ef76`）
- 重写 `AGENTS.md`、`docs/architecture.md`、`ROADMAP.md`、`docs/PROGRESS.md`，固化 3.0 边界、反模板原则与冷启动交接清单。

### 4. 工单 #05 — Rust + Playwright 全端验证、前端回归修复与声明收口（`a47dae7`）
- `cargo test --locked` 22/22，修复 Ticket #02/#04 前端回归，Playwright Edge 82 passed / 1 skipped，`pytest` 1,106 passed。

### 5. 重构工单 #04 — 前端零构建模块化、CI 收口与文档同步（`f1caf02`）
- 拆分 `static/js/`，清理死脚本与旧步骤，发布 workflow 增加 `prerelease` 布尔输入。
