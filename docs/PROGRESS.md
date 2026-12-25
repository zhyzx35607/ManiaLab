# ManiaLab 3.0 续接进度（冷启动快照）

更新：2026-12-25。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **Phase 0（工单 #06）已完成**——宪章、架构蓝图、路线图与交接基线已锁定。
- **代码真实基线**：业务代码仍停留在 ManiaLab 2.0 收口绿灯基线（`a47dae7`），**尚未删除任何业务模块或改动前端代码**；真正的代码大瘦身从 **Ticket #07** 开始。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree，严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。
- **本机验证环境提示**（路径均为相对仓库根目录，换设备按实际环境变量替换）：
  - Python：`workspace_exp/build-venv/Scripts/python.exe`（无 GPU 时走离线/Mock 测试通路）
  - Rust 工具链：隔离在 `workspace_exp/rust-env`（通过 `RUSTUP_HOME`/`CARGO_HOME`/`CARGO_TARGET_DIR` 配置），`cargo test --locked --manifest-path engines/torosu_cli/Cargo.toml`
  - Torosu CLI：设置 `MANIALAB_TOROSU_CLI` 指向已构建的 `torosu-cli.exe`
  - Playwright UI：`MANIALAB_TEST_BROWSER=msedge` 运行 `npm run test:ui`（Edge 下仅 1 条 MP3 缓冲用例预期跳过）

## 下一张待执行工单：Ticket #07（Phase 1 — 大瘦身与极简 UI 重建）

1. **先删后建（彻底剔除 6 大模块与冲突旧开关）**：
   - 删除已有谱转键（`generation.py` Remap 分支、`chart_workspace.py`、`style.py`、多谱切换接口）
   - 删除极速测拍与 A/B 试听校准（`audition.py`、切轨/节拍器/AB 对比接口、`timing-detail.js`、`js/timing-ui.js`、`audio-clock.js`、`stems-review`）
   - 删除下落式预览（`chart-preview.js`、`js/chart-canvas.js`）
   - 删除逐音符手动编辑器（`note-editor.js`、`editing.py`、`candidate_edit_journal.py`、`review.py`、`selection_report.py`）
   - 删除本机 LoRA 挂载与发现校验路由/控件
   - 删除大神谱师风格与冲突旧后处理（`v32_mappers.py`、`v32_motifs.py`、`v32_paragraph_guard.py`、`v32_column_temperature.py`、盲目拆条的双重 `anti_capsule`、`star_lock` 重跑及重叠 CFG 风格开关）
   - 同步清理 `tests/` 与 `tests/browser/` 中对应的废弃测试与夹具。
2. **保留底盘**：
   - V32 推理与 Torosu 桥接核心、`rosu-pp` 难度计算、自动静默测拍、`.osz`/批量打包导出、任务队列。
   - `.osz` 导入仅提取音频、封面与精准 BPM/Offset 红线（零转键）。
3. **极简前端重建（目标 ~20 个核心控件）**：
   - 顶部栏：状态胶囊 + 「设置」抽屉骨架（OpenAI 兼容 API、分轨引擎、缓存清理占位）。
   - Tab 1（单曲制谱）：音频/`.osz` 导入、键数(6–10K 多选)、目标星数、风格偏好（默认 AI 自适应自由发挥）、一句话要求、折叠手动 BPM/Offset、轻量 `<audio>` 播放条、创作笔记展示区、下载 `.osz`、再抽一版。
   - Tab 2（批量抽卡出包）：同时支持「多首各出一版」与「单曲连抽多版同包对比」，**全局默认 + 单曲独立覆盖表**（预设/提示词/键数/星数/版数/手动 BPM/Offset）。
4. **验收标准**：`pytest`、`node --check`、`compileall`、`npm run test:ui`（Edge）与保留的 V32+Torosu 端到端出 `.osz` 链路全绿；同一提交更新本文件与 `docs/architecture.md` 并推送。

## 已锁定关键决策备忘（防后续模型跑偏）

- **目标硬件**：最低 **RTX 4050（6 GB VRAM）**，顺序执行及时释放显存（≤ 4.5 GB）；5 轨分离采用 `BS-Roformer-SW` 默认 + `htdemucs_6s` 回退（主角声部 `vocals / drums / piano / guitar / other`，排除 `bass` 主角抢键）。
- **Token 充裕 + 三阶段 Agent**：Stage 1 整曲解读立意 → Stage 2 逐段编舞与创作笔记（含逐拍手绘覆盖）→ Stage 3 `rosu-pp` + **ASCII 列网格谱面图**视觉审校自修。
- **彻底反模板**：编译器只做 6 维正交通用原语 + 物理硬护栏，禁止硬编码固定“小设计套路”。
- **全局缓存**：后续 Ticket #08 上线 `data_root/media_cache/<audio_sha256>/`，跨单曲/批量永久复用。

## 最近 5 张已完成工单

### 1. 工单 #06 — ManiaLab 3.0 宪章、架构蓝图与跨设备交接基线（当前）
- 仅修改文档：重写 `AGENTS.md`、`docs/architecture.md`、`ROADMAP.md`、`docs/PROGRESS.md`。
- 固化 3.0 产品边界、反模板原则、RTX 4050 6 GB 目标、全局 `audio_sha256` 缓存、充裕 Token 三阶段 Agent 与冷启动交接清单。

### 2. 工单 #05 — Rust + Playwright 全端验证、前端回归修复与声明收口（`a47dae7`）
- 隔离环境完成 `engines/torosu_cli` `cargo test --locked`（22/22 全通过）。
- 修复 Ticket #02/#04 遗留前端回归（`app.js` 启动空引用、`numbers`、`renderReview`、`batch-ui.js` 判空、`chart-canvas.js` 补回 `inspectNote`）。
- Playwright（Edge）82 passed / 1 skipped / 0 failed；`pytest` 1,106 passed / 13 skipped / 0 failed；同步 `UPSTREAM.md` 与 `THIRD_PARTY_NOTICES.md`。

### 3. 重构工单 #04 — 前端零构建模块化、CI 收口与文档同步（`f1caf02`）
- 拆分 `static/js/{core,timing-ui,chart-canvas,batch-ui}.js`，清理死脚本与旧步骤，发布 workflow 增加 `prerelease` 布尔输入。

### 4. 重构工单 #03 — 制谱管线冗余消除、密度隔离修复与真曲 A/B 包（`ef338d9`）
- `sculptural_rearrange` 跳过冗余 `ranked_composer`；修复 `retain_model_7k` 污染次目标 `torosu_density`；产出真曲 `.osz` 对比包并经用户确认。

### 5. 重构工单 #02 — 彻底移除旧 CPU 引擎、资产、脚本、UI 与旧 profile（`b6e6621`）
- 删除 44 个旧 `manialab/` 模块、5 个旧资产、27 个旧脚本、8 个旧 JS 与 102 个旧测试（净删 44,905 行）。
