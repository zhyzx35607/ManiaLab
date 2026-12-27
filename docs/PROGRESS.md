# ManiaLab 3.0 / 3.1 续接进度（冷启动快照）

更新：2026-12-27。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#18 已全部完成**（已打 `v3.0.0`）；**ManiaLab 3.1 升级（工单 #19–#25）已全部完成并推送 `main`**。
  - **工单 #25 — 全曲精确 `hop_ms` 细粒度 BPM 锁拍 + 100% 瞬态对音乐句雕琢高难引擎**：
    - `timing_fitting.py` 新增 `refine_bpm_phase_lock`（精确 `actual_hop_ms` 5ms 起音通量双阶段扫描 + 整数/半整数 BPM 优选），接入 `fast_timing.py` 与 `agent/pipeline.py`；在《起风了》真实 `hdemucs_4s` 分轨（`sr=22050`）上将 `149.5 BPM` 精确锁回 **`150.0 BPM / 8.0ms`**，全曲最大相位误差 **`185.0ms → 10.0ms`**（彻底修复 `04:37.239` 偏拍）。
    - `high_diff_elevator.py` 升级为 100% 声学瞬态峰锁定（`onset_aligned_ratio = 1.0`，零盲塞 1/4 桥接 / 1/8 爆发）+ 严格拍线吸附 + 2/4 小节乐句雕琢（`anchor_cascade` / `split_handoff` / `pitch_chord_ladder` + `L↔R` 镜像呼应）。
    - 真实《起风了》`150.0 BPM` 同包 `.osz` 验收通过（`起风了-v31-SculptedHD-150BPM-20261227-205316.osz`，`4.99 MB`）：`V32-Native` `5.05★` → `Sculpted-HD-8.6` `5.64★`（`3,993` 物件，100% 对音，`tight_shield 17.0%`，`palindromic 7.3%`，`left 49.0%`）。
- **验证状态**：
  - 全量 `compileall`、**`pytest -q`**（携带 `MANIALAB_TOROSU_CLI`：**895 passed, 1 skipped in 76.18s**）。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree；既有 `v3.0.0` 标签已推送；严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议

1. 在 osu! 内实打验收 `起风了-v31-SculptedHD-150BPM-20261227-205316.osz` 的 `04:37` 对音与乐句雕琢手感。
2. 如需把 `5.6★` 底子继续推高到 `8★+`，后续可在高难模式中配合 `V32` 高星多次抽卡择优或对已确认的对音节点加厚多押与短压放。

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
