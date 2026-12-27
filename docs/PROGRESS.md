# ManiaLab 3.0 / 3.1 续接进度（冷启动快照）

更新：2026-12-27。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#18 已全部完成**（已打 `v3.0.0`）；**ManiaLab 3.1 升级启动，工单 #19 已完成**。
  - **工单 #19 — 批量持久化恢复与宽屏 Studio 工作台**：
    - 后端 `task_service.py` 持久化与 `_has_batch_results` 支持 `agent-generation`、多版 `candidate_ids` 与 `bpm`/`offset`；`candidate_routes.py` 新增只读 `_hydrate_batch_job`，为 `GET /api/batch/jobs` 与 `GET /api/batch/jobs/<id>` 实时水合 `counts`、`batch_settings`、`bpm`/`offset`/`cached`/`override` 及每首 KPI 摘要（`keys`/`stars`/`total_notes`/`ln_ratio`/`agent_mode`/`applied_count`/`leaks_filled`/`variant_count`）。
    - LLM 客户端 `LLMConfig.timeout_seconds` 默认升至 `180.0s`，避免长曲精修偶发超时回退。
    - 前端 `batch-ui.js` / `app.js` / `index.html` / `style.css`：启动自动拉取历史批次并恢复运行中或最近批次（自动续接轮询）、新增「历史批次」下拉与「新建空白列表」、`sessionStorage` 记忆当前 Tab 与单曲项目；放宽至 `1520px` 宽屏 Studio 布局，防 BPM/按钮换行，新增批量总进度条、行内 KPI 胶囊、运行中高亮行，`#batchDefaultDifficulty` 改回留空自动。
- **验证状态**：
  - 全量 `compileall`、`node --check`、**`pytest -q`**（非 Torosu 848 passed + 携带 `MANIALAB_TOROSU_CLI` 重跑 `test_v32_routes.py` & `test_v32_worker_packaging.py` 82 passed, 1 skipped → 合计 **878 passed, 1 skipped**）、Playwright Edge（**3 passed**，含刷新恢复/清空重载/单曲页恢复）。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree；既有 `v3.0.0` 标签已推送；严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一张待执行工单（ManiaLab 3.1 路线图）

1. **工单 #20（待执行）**：非破坏性声学边界体检与硬伤修复引擎（严禁死板删乐句内 Dump/细分；专治歌尾死寂区硬写、V32 切片缝吞拍、间奏/气口后开嗓第一字漏拍，并给 LLM 提供逐拍 5 轨能量标注）。
2. **工单 #21（规划中）**：本地 Ranked 谱面美学图谱（严格只读扫描 `osu!\Songs` 建立 `%LOCALAPPDATA%\ManiaLab\ranked_atlas.json` Few-Shot 索引）。
3. **工单 #22（规划中）**：保采音时间轴 + 分段全可见 Ranked 级重构 Agent（放开 4–8 小节乐句几何重塑与逐段 Before/After 回退兜底）。

## 已锁定关键决策备忘（防后续模型跑偏）

- **铁律：绝不用规则/束搜索脚本整谱重写 V32 原生键型或给慢歌硬塞空气音撑高星**；默认保持 `musical_grid=False`（按歌曲真实 `division` 干净落拍）与 `hold_note_ratio ≈ 0.58` 黄金甜点。
- **反死板原则（Ticket #20 锁定）**：绝不以“没瞬态”乱删乐句内部音符（尊重 Dump/细分/弱音伴奏），只狙击全 5 轨静音死寂区硬写、V32 切片缝吞拍与强证据句首漏拍，并由 LLM 结合上下文裁决。
- **API Key 安全**：仅存本机 `data_root/user_settings.json`；接口/日志/异常/`.osz` 全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #19 — 批量持久化恢复、历史切换器、宽屏 Studio UI 与 LLM 180s 超时（当前）
- 修复 `task_service.py` 忽略 `agent-generation` 批次结果及丢弃多版 `candidate_ids` 的缺陷；`candidate_routes.py` 新增 `_hydrate_batch_job` 水合项目与 KPI；`llm_client.py` 默认超时升至 `180s`。
- 前端实现刷新/切页自动恢复最近批次（含历史下拉、新建空白列表、运行中续接、单曲与 Tab `sessionStorage` 持久化）、`1520px` 宽屏防换行表格、总进度条、行内 KPI 胶囊、默认星数留空自动；补充重启水合单测与 Playwright 刷新恢复断言。

### 2. 工单 #18 — `v3.0.0` Windows 便携打包、离线实包验证与 GitHub Release 自动发布（`79dee42`）
- 升级版本号至 `3.0.0`；更新打包/哈希/校验脚本与 `.github/workflows/windows.yml`（新增 `publish-release` tag 发布任务）；本地验证 `ManiaLab-3.0.0-windows-x64-workbench.zip` 双通过并推送 `v3.0.0`。

### 3. 工单 #17 — 回归 `20261226-141539` 纯净 V32 黄金基线并接通 2.0 `tourney_release` 赛图放手（`f3134f2`）
- 删除 `high_star_densifier.py` 与 `release_sculptor_cpop.py`，恢复黄金 `4.8–5.2 / LN 0.58 / musical_grid=False` 原生映射并接通 `tourney_release`。

### 4. 工单 #16 — 手术刀微雕原语扩展、`motif_link` 拍格修复与导出落线校验（`fff988a`）
- `surgical_editor.py` 新增 `release_cascade` / `anchor_counterpoint` 并修复跨小节 `motif_link` 浮点偏移落拍；`domain.py` / `export_routes.py` 完善 `musical_grid` 可选校验。

### 5. 工单 #15 — 华语声学漏音雷达补音、分小节手绘隔离与前端倍频快捷按钮（`1a4fd06`）
- `surgical_editor.py` 新增 `detect_unmapped_onsets` / `leak_fills`、单小节 `bar_sculpt` 与分小节 `beat_overrides`；前端新增 BPM `×2`/`÷2` 与华语档位胶囊。
