# ManiaLab 3.0 / 3.1 续接进度（冷启动快照）

更新：2026-12-27。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#18 已全部完成**（已打 `v3.0.0`）；**ManiaLab 3.1 升级（工单 #19–#24）已全部完成并推送 `main`**。
  - **工单 #24 — 高难压放混条模式（`high_diff_release`, 7–10★）+ 真实 `rosu-pp` 版本标星**：
    - 注册 `high_diff_release` 预设（`presets.py`/`mapper_metadata.py`/`static/index.html`/`static/js/batch-ui.js`），解锁 V32 高难条件（`difficulty=9.5, hold_note_ratio=0.62, descriptors=("style/LN release", "style/LN density"), negative_descriptors=("gimmick/LN inverse",), year=2024`），并修复 `_v32_version` 优先使用 `rosu-pp` 真实实测星数（杜绝 `9.2sr` vs `4.03★` 穿帮）。
    - 新增 `manialab/compiler/high_diff_elevator.py`（`elevate_to_high_diff_release`）：分段落权重 + 非对称 3–4 押加厚 + 高 RoP 压放接力 + 1/4 桥接 + 高潮 1/8 爆发 + 少反键紧盾 + `rosu-pp` 闭环二分校准，接入 `agent/pipeline.py` 与 `surgical_editor.py`。
    - 真实《起风了》3 难度同包 `.osz` 验收通过（`起风了-v31-HighDiffRelease-20261227-200138.osz`，`5.02 MB`）：**纯 V32 原生解锁至 `7.79★`**（`3,919` 物件、`LN 60%`、`RoP 86.7%`、`tight_shield 17.8%`、`left 50.0%`），升维版达 **`8.14★`**（`4,830` 物件、`LN 69%`、`RoP 91.9%`、`tight_shield 12.6%`、`peak NPS 25.75`）。
- **验证状态**：
  - 全量 `compileall`、`node --check`、**`pytest -q`**（携带 `MANIALAB_TOROSU_CLI`：**893 passed, 1 skipped in 81.10s**）、Playwright Edge（**1 passed in 13.7s**）。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree；既有 `v3.0.0` 标签已推送；严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议

1. 在 osu! 内实打验收 `起风了-v31-HighDiffRelease-20261227-200138.osz`（`7.8★` 原生 vs `8.1★` 升维）。
2. 如需冲刺 `9.0★–10.0★`，可按实打手感微调 `high_diff_elevator.py` 的 `total_cap` 与 `ln_cap`。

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
