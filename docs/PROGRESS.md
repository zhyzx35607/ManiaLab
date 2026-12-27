# ManiaLab 3.0 / 3.1 续接进度（冷启动快照）

更新：2026-12-27。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#18 已全部完成**（已打 `v3.0.0`）；**ManiaLab 3.1 升级推进中，工单 #19、#20、#21 已完成**。
  - **工单 #21 — 本地 Ranked 谱面美学图谱（严格只读 RAG）**：
    - 新增 `manialab/ranked_atlas.py`：只读扫描本地 `osu!\Songs`（4 KB 头部快筛 `Mode: 3`、`6–10K`、`BeatmapSetID > 0`、排除 `ManiaLab`/`MuG`/`Krr`，优先华语 CJK），按压放协调率、双手均衡与几何秩序挑选 4 小节高光人类切片写入 `data_root/ranked_atlas.json`（不入 Git）；提供 mtime 缓存检索 `retrieve_ranked_exemplars`（支持半/倍频 BPM 匹配与曲包去重）。
    - `settings_routes.py` 新增 `osu_songs_dir`、`ranked_atlas` 状态摘要与 `POST /api/settings/ranked-atlas/build`；前端设置抽屉新增「本地 Ranked 谱面参考图谱（只读）」一键构建入口。
- **验证状态**：
  - 全量 `compileall`、`node --check`、**`pytest -q`**（携带 `MANIALAB_TOROSU_CLI`：**885 passed, 1 skipped**）、Playwright Edge（**3 passed**）。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree；既有 `v3.0.0` 标签已推送；严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一张待执行工单（ManiaLab 3.1 路线图）

1. **工单 #22（待执行）**：保采音时间轴 + 分段全可见 Ranked 级重构 Agent（`phrase_resculpts` 2D ASCII 重塑 + 声学/人体工学护栏 + 本地 Ranked RAG + 逐段 Before/After 视觉审谱与 `revert_window_bars` 回退兜底），随后在真实华语歌曲上构建图谱并产出 A/B `.osz` 供实打对比。

## 已锁定关键决策备忘（防后续模型跑偏）

- **铁律：绝不用规则/束搜索脚本整谱重写 V32 原生键型或给慢歌硬塞空气音撑高星**；默认保持 `musical_grid=False` 与 `hold_note_ratio ≈ 0.58`。
- **反死板原则（Ticket #20 锁定）**：绝不以“没瞬态”乱删乐句内部音符（尊重 Dump/细分/弱音伴奏），只狙击全 5 轨静音死寂区硬写、V32 切片缝吞拍与强证据句首漏拍，并由 LLM 结合上下文裁决。
- **严格只读 & 安全**：`D:\Program Files\osu!\Songs` 仅只读索引；API Key 仅存本机 `data_root/user_settings.json`，全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #21 — 本地 Ranked 谱面美学图谱（严格只读 RAG）（当前）
- 新增 `manialab/ranked_atlas.py`、`tests/test_ranked_atlas.py`；扩展 `settings_routes.py` 与设置抽屉 UI，支持一键只读构建 `ranked_atlas.json` 与按 `(keys, bpm, nps, ln_ratio, role)` 检索人类 4 小节 ASCII 范例。

### 2. 工单 #20 — 非破坏性 5 轨声学边界体检与硬伤修复引擎（`d626196`）
- 新增 `manialab/acoustic_audit.py`、`tests/test_acoustic_audit.py`；修复 `detect_unmapped_onsets` `vocals` 断链，新增静音死寂硬写/尾音/切片缝修补、`delete_notes`/`trim_tails` 与 ASCII 5 轨能量侧栏。

### 3. 工单 #19 — 批量持久化恢复、历史切换器、宽屏 Studio UI 与 LLM 180s 超时（`9a511ef`）
- 修复 `task_service.py` 忽略 `agent-generation` 结果；新增 `_hydrate_batch_job` 与 `1520px` 宽屏刷新自动恢复/历史下拉/KPI 胶囊；`LLMConfig.timeout_seconds` 升至 `180s`。

### 4. 工单 #18 — `v3.0.0` Windows 便携打包、离线实包验证与 GitHub Release 自动发布（`79dee42`）
- 升级版本号至 `3.0.0`；完善打包/哈希/校验脚本与 `publish-release` 自动发布任务并推送 `v3.0.0`。

### 5. 工单 #17 — 回归 `20261226-141539` 纯净 V32 黄金基线并接通 2.0 `tourney_release` 赛图放手（`f3134f2`）
- 删除 `high_star_densifier.py` 与 `release_sculptor_cpop.py`，恢复黄金 `4.8–5.2 / LN 0.58 / musical_grid=False` 原生映射并接通 `tourney_release`。
