# ManiaLab 3.0 / 3.1 续接进度（冷启动快照）

更新：2026-12-27。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#18 已全部完成**（已打 `v3.0.0`）；**ManiaLab 3.1 升级推进中，工单 #19、#20 已完成**。
  - **工单 #20 — 非破坏性声学边界体检与硬伤修复引擎**：
    - 新增 `manialab/acoustic_audit.py`（纯 NumPy）：严守「绝不因无瞬态误删乐句内 Dump/细分/弱音伴奏」铁律；仅确定性修复全 5 轨彻底静音区硬写（`outro_dead_air` / `intro_dead_air`）、拖出静音区尾音（`dead_air_tail`）与 V32 切片缝吞拍（`seam_dropout`），并输出 `true_silence_notes` 与间奏后开嗓首字 `phrase_entry_leaks` 交由 LLM 结合上下文裁决；同时提供 `compute_tick_energy_profile` 逐拍 `0–9` 能量侧栏。
    - `ascii_render.py` 新增可选 `stem_energy_map` / `audit_markers` 侧边栏；`surgical_editor.py` 修复 `detect_unmapped_onsets` 读取 `bar["beat_events"]` 内 `actor=="vocals"` 的断链，并新增 `delete_notes`（限幅防误删）与 `trim_tails`。
    - `surgical_director.py` / `pipeline.py` 串联 Stage 0 声学边界修补并透传 `acoustic_audit` 报告与书签；前端 `static/app.js` 展示「声学边界修补」胶囊。
- **验证状态**：
  - 全量 `compileall`、`node --check`、**`pytest -q`**（携带 `MANIALAB_TOROSU_CLI`：**883 passed, 1 skipped**）、Playwright Edge（**3 passed**）。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree；既有 `v3.0.0` 标签已推送；严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一张待执行工单（ManiaLab 3.1 路线图）

1. **工单 #21（待执行）**：本地 Ranked 谱面美学图谱（严格只读扫描 `osu!\Songs` 建立 `data_root/ranked_atlas.json` Few-Shot 索引）。
2. **工单 #22（规划中）**：保采音时间轴 + 分段全可见 Ranked 级重构 Agent（放开 2–8 小节乐句几何重塑与逐段 Before/After 回退兜底），随后在真实华语歌曲上产出 A/B `.osz` 供实打对比。

## 已锁定关键决策备忘（防后续模型跑偏）

- **铁律：绝不用规则/束搜索脚本整谱重写 V32 原生键型或给慢歌硬塞空气音撑高星**；默认保持 `musical_grid=False` 与 `hold_note_ratio ≈ 0.58`。
- **反死板原则（Ticket #20 锁定）**：绝不以“没瞬态”乱删乐句内部音符（尊重 Dump/细分/弱音伴奏），只狙击全 5 轨静音死寂区硬写、V32 切片缝吞拍与强证据句首漏拍，并由 LLM 结合上下文裁决。
- **API Key 安全**：仅存本机 `data_root/user_settings.json`；接口/日志/异常/`.osz` 全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #20 — 非破坏性 5 轨声学边界体检与硬伤修复引擎（当前）
- 新增 `manialab/acoustic_audit.py`、`tests/test_acoustic_audit.py`；升级 `ascii_render.py`（5 轨能量侧边栏与审计标记）、`surgical_editor.py`（修复 `vocal_events` 断链 + `delete_notes` / `trim_tails`）、`surgical_director.py`、`pipeline.py` 与 `static/app.js`。

### 2. 工单 #19 — 批量持久化恢复、历史切换器、宽屏 Studio UI 与 LLM 180s 超时（`9a511ef`）
- 修复 `task_service.py` 忽略 `agent-generation` 结果；新增 `_hydrate_batch_job` 与 `1520px` 宽屏刷新自动恢复/历史下拉/KPI 胶囊；`LLMConfig.timeout_seconds` 升至 `180s`。

### 3. 工单 #18 — `v3.0.0` Windows 便携打包、离线实包验证与 GitHub Release 自动发布（`79dee42`）
- 升级版本号至 `3.0.0`；完善打包/哈希/校验脚本与 `publish-release` 自动发布任务并推送 `v3.0.0`。

### 4. 工单 #17 — 回归 `20261226-141539` 纯净 V32 黄金基线并接通 2.0 `tourney_release` 赛图放手（`f3134f2`）
- 删除 `high_star_densifier.py` 与 `release_sculptor_cpop.py`，恢复黄金 `4.8–5.2 / LN 0.58 / musical_grid=False` 原生映射并接通 `tourney_release`。

### 5. 工单 #16 — 手术刀微雕原语扩展、`motif_link` 拍格修复与导出落线校验（`fff988a`）
- `surgical_editor.py` 新增 `release_cascade` / `anchor_counterpoint` 并修复跨小节 `motif_link` 浮点偏移落拍；`domain.py` / `export_routes.py` 完善 `musical_grid` 可选校验。
