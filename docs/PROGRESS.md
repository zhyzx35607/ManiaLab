# ManiaLab 3.0 / 3.1 续接进度（冷启动快照）

更新：2026-12-27。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#18 已全部完成**（已打 `v3.0.0`）；**ManiaLab 3.1 升级（工单 #19–#23）已全部完成并推送 `main`**。
  - **工单 #23 — 招牌手型动机引擎 + 反圣诞树对称护栏 + 音高轮廓与重复段雷达**：
    - `acoustic_audit.py` 新增 `compute_tick_pitch_contour`（FFT 自相关 F0 `P0..P9 ↑/↓/=` 音高轮廓，人声优先/伴奏兜底）与 `detect_phrase_repeats`（14 维色度+能量特征扫描 4 小节/相邻 2 小节重复乐句），并将 `auto_fill_high_conf_entries` 阈值下调至 `gap>=1.2s, voc>=0.22`。
    - `ascii_render.py` 新增可选 `pitch_contour_map` 侧栏；`ranked_atlas.py` 剔除 `palindromic_ratio >= 0.55` 圣诞树对称切片，改为奖励非对称多声部交错（`asymmetric_flow`/`sparse_palette`），移除 `symmetrical_frame` 加权并已在本地重建图谱（扫描 `12,732` 张，索引 `515` 张 / `651` 条 4 小节范例）。
    - `surgical_editor.py` 新增 `resculpt_robotic_symmetry` 拦截护栏、音高忠实舒适 3–4 连纵连策略（`allow_pitch_jack`），放宽非 dump `max_notes` 至 `1.75×`（`allow_dump` `2.2×`）与 `_apply_motif_link` 密度容差 `0.55..1.85`。
    - `surgical_director.py` 聚焦 3–4 处高价值 Signature Hooks（`_select_signature_hooks` + 1 小节前导上下文），支持重叠容错 `echo_transform`/`lock_v32_echo` 自动向重复孪生段传播、Stage 2 后全局高置信 `phrase_entry_leaks` 兜底修复，以及 Stage 3 Critic 的 `revise_windows`（1 轮返工）与真实 `rosu-pp` 星数。
    - 真实《一路生花》A/B `.osz` 验收通过（`一路生花-v31-SignatureHooks-20261227-164817.osz`，`3.92 MB`，`valid=True`，含 Bookmarks，0 泄密）：`outro_dead_air` 5→0、`seam_dropout` 1→0、`phrase_entry_leak` 3→0（`02:29.22` 0→2），`3.68★→3.70★`，`retained_ratio=83.96%`，3 处 `phrase_resculpt` 全部通过反对称护栏（`palindromic_ratio` 0.085 / 0.167 / 0.129）并经 Critic 全部保留，自动传播 `4` 处 `echo_links`（135,894 tokens）。
- **验证状态**：
  - 全量 `compileall`、`node --check`、**`pytest -q`**（携带 `MANIALAB_TOROSU_CLI`：**890 passed, 1 skipped in 88.89s**）、Playwright Edge（**1 passed in 14.2s**）。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree；既有 `v3.0.0` 标签已推送；严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议

1. 在 osu! 内实打验收新版 Signature Hooks 生成的真实中文歌 A/B `.osz`（`V32-Pure` vs `V32+Agent`）。
2. 根据实打手感持续调优音高轮廓与动机传播（`echo_transform`）策略。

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
