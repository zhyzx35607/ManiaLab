# ManiaLab 3.0 / 3.1 续接进度（冷启动快照）

更新：2026-12-27。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#18 已全部完成**（已打 `v3.0.0`）；**ManiaLab 3.1 升级（工单 #19–#28）已全部完成并推送 `main`**。
  - **工单 #28 — 官方 `Class659`/`Class824` 高潮锚轨错尾楼梯雕琢引擎（真 `7.80★` / `9.09★`）**：
    - 修复 `high_diff_elevator.py` 的 `_lane_free` 自碰撞 bug（新增 `ignore_interval`），并引入 `_sculpt_climax_bar`：仅在有真实鼓点能量的高能副歌小节（保留前奏/主歌与 `04:35` 独白留白）构建外侧锚轨（`1.25× holdFactor`）+ 四轨 `300ms` 错尾楼梯 + 两轨 `100ms` 交替放手脉冲 + 平滑 `1/8` 错尾对位，经 `rosu-pp` 闭环二分校准。
    - 真实《起风了》`150.0 BPM / 8.0ms` 3 难度同包 `.osz` 硬门禁全过（`起风了-v31-TrueHD-150BPM-20261227-213208.osz`，`5.01 MB`）：
      - `V32-Native-150BPM`：**`5.05★`**（`3,238` 物件）
      - `Sculpted-Release-7.8`：**`7.80★`**（`4,255` 物件，纯 `1/4`，`holdFactor 60.1%`，`错尾 21.2%`，`双重加成 14.0%`，`left 51.1%`）
      - `Sculpted-Release-8.8`：**`9.09★`**（`4,855` 物件，`peak NPS 26.25`，`holdFactor 65.1%`，`错尾 22.5%`，`双重加成 15.6%`，`left 50.8%`）
- **验证状态**：
  - `test_high_diff_elevator.py` **6 passed in 2.57s**；硬门禁实测 13.2s 全过。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree；既有 `v3.0.0` 标签已推送；严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议

1. 在 osu! 内实打验收 `起风了-v31-TrueHD-150BPM-20261227-213208.osz` 的 `7.8★`（纯 `1/4`）与 `9.1★`（`1/8` 错尾）手感。
2. 如需更多键型花样，可继续在 `_sculpt_climax_bar` 扩展第 3/4 套高能乐句模具。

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
