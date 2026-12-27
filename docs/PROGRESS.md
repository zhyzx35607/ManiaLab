# ManiaLab 3.0 / 3.1 续接进度（冷启动快照）

更新：2026-12-27。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#18 已全部完成**（已打 `v3.0.0`）；**ManiaLab 3.1 升级（工单 #19–#22）已全部完成并推送 `main`**。
  - **工单 #22 — 保采音时间轴 + 分段全可见 Ranked 级重构 Agent**：
    - `surgical_editor.py` 新增 rhythm-locked 2D ASCII `phrase_resculpts`（`2–8` 小节）与窗口级声学/人体工学护栏（防静音幻觉、防 rapid 3-jack、防单手过载与单轨垄断；允许有声高潮处的 `allow_dump`），`validate_surgical_floor` 支持 `allow_outro_cliff` 与 `0.28` 总量漂移容差。
    - `ascii_render.py` 新增 `zero_based_beats=True` 输出精确 `bar +0.00..+3.75` 坐标；`surgical_director.py` 实现 Stage 0 边界修补 → Stage 2 全可见分段重塑（含逐拍 5 轨能量侧栏 + 本地 Ranked 4 小节范例 RAG + 单段失败容错隔离）→ Stage 3 Before/After 视觉审谱与 `revert_window_bars` 只进不退精准回退兜底。
    - 本机只读建立 `data_root/ranked_atlas.json`（扫描 12,728 张 `.osu`，索引 515 张 / 651 段 4 小节范例，738 KB，未入 Git），并通过 RTX 4050 + 本机 Magpie DeepSeek 完成《一路生花》真实 A/B `.osz` 验收（`outro_dead_air` 5→0、`seam_dropout` 1→0、`02:29.22` 漏音 0→1、6 处 `phrase_resculpt` 通过护栏并由 Critic 保留 2 处高光/回退 4 处，0 泄密）。
- **验证状态**：
  - 全量 `compileall`、`node --check`、**`pytest -q`**（携带 `MANIALAB_TOROSU_CLI`：**887 passed, 1 skipped**）、Playwright Edge（**3 passed**）。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree；既有 `v3.0.0` 标签已推送；严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议

1. 在 osu! 内实打验收 `workspace_exp/ab-v31-playtest/` 中的 A/B `.osz`（`V32-Pure` vs `V32+Agent`）。
2. 按实打手感决定是否微调 Stage 2 Prompt 中“严格左右对称 vs 非对称流动感”的审美引导与 Critic 回退阈值。

## 已锁定关键决策备忘（防后续模型跑偏）

- **铁律：绝不用规则/束搜索脚本整谱重写 V32 原生键型或给慢歌硬塞空气音撑高星**；默认保持 `musical_grid=False` 与 `hold_note_ratio ≈ 0.58`。
- **反死板原则（Ticket #20 锁定）**：绝不以“没瞬态”乱删乐句内部音符（尊重 Dump/细分/弱音伴奏），只狙击全 5 轨静音死寂区硬写、V32 切片缝吞拍与强证据句首漏拍，并由 LLM 结合上下文裁决。
- **严格只读 & 安全**：`D:\Program Files\osu!\Songs` 仅只读索引；API Key 仅存本机 `data_root/user_settings.json`，全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #22 — 分段全可见 Ranked 级重构 Agent 与真实歌曲 A/B 验证（当前）
- 实现 `phrase_resculpts` 2D ASCII 解析与声学/人体工学护栏、`zero_based_beats` 精确坐标、分段全可见 Ranked RAG 编舞与 Stage 3 Before/After Critic `revert_window_bars` 只进不退回退；通过真实《一路生花》A/B `.osz` 验收。

### 2. 工单 #21 — 本地 Ranked 谱面美学图谱（严格只读 RAG）（`e662bc4`）
- 新增 `manialab/ranked_atlas.py`、`tests/test_ranked_atlas.py` 与设置抽屉一键索引；实测索引 515 张 / 651 段 4 小节范例。

### 3. 工单 #20 — 非破坏性 5 轨声学边界体检与硬伤修复引擎（`d626196`）
- 新增 `manialab/acoustic_audit.py`、`tests/test_acoustic_audit.py`；修复 `detect_unmapped_onsets` `vocals` 断链，新增静音死寂硬写/尾音/切片缝修补、`delete_notes`/`trim_tails` 与 ASCII 5 轨能量侧栏。

### 4. 工单 #19 — 批量持久化恢复、历史切换器、宽屏 Studio UI 与 LLM 180s 超时（`9a511ef`）
- 修复 `task_service.py` 忽略 `agent-generation` 结果；新增 `_hydrate_batch_job` 与 `1520px` 宽屏刷新自动恢复/历史下拉/KPI 胶囊；`LLMConfig.timeout_seconds` 升至 `180s`。

### 5. 工单 #18 — `v3.0.0` Windows 便携打包、离线实包验证与 GitHub Release 自动发布（`79dee42`）
- 升级版本号至 `3.0.0`；完善打包/哈希/校验脚本与 `publish-release` 自动发布任务并推送 `v3.0.0`。
