# ManiaLab 3.0 / 3.1 续接进度（冷启动快照）

更新：2026-12-27。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#18 已全部完成**（已打 `v3.0.0`）；**ManiaLab 3.1 升级（工单 #19–#29）已全部完成并推送 `main`**。
  - **工单 #29 — 真 `150.0 BPM` 导出同步 + 起音脚偏移校准 + 非破坏性 `Class659`/`Class824` 高难精修**：
    - **修复导出残留 `149.5 BPM`**：`manialab/export_routes.py` 新增 `sync_single_redline_timing_points`（并在 `agent/pipeline.py` 同步调用），仅在单红线谱与 `variant["bpm"]/variant["offset"]` 不一致时重写红线、保留全部绿线（Kiai）与多红线变速谱。
    - **校准起音脚偏移**：`manialab/timing_fitting.py` 新增 `_walk_back_to_attack_foot`，消除鼓瞬态 RMS 峰值偏晚 ~30ms；真实《起风了》自动从 `8.0ms` 回退至 **`386.0ms @ 150.0 BPM`**（全曲最大相位误差 `185.0ms → 10.0ms`）。
    - **高难副歌下限重抽**：`scripts/v32_section_worker.py` 支持 `min_chorus_stars`/`min_chorus_strain`，`manialab/v32/pipeline.py` 与 `postprocess.py` 对 `high_diff_release` 开启上限 `10.3` 护栏。
    - **彻底移除 `_sculpt_climax_bar` 机械楼梯**：`manialab/compiler/high_diff_elevator.py` 重写为 100% 非破坏性 5 层 `Class659`/`Class824` 精修（同步尾错开 + 外轨锚轨延伸 + 错尾转条 + 强行伴音 + 极稀疏兜底），`retained_original_ratio=100.0%`。
    - **真实《起风了》同包 `.osz` 校验通过**（`起风了-v31-Trinity150-20261227-221311.osz`，`5.01 MB`，包内每个 `.osu` 均验证 **`386.0ms, 150.000 BPM`**）：
      - `V32-Native-150BPM`：**`6.15★`**（`3,671` 物件）
      - `NonDestruct-HD-8.0`：**`7.08★`**（`3,943` 物件，`100%` 保留原生节奏）
      - `NonDestruct-HD-8.8`：**`7.12★`**（`3,928` 物件，`100%` 保留原生节奏，`holdFactor 41.6%`，`错尾 24.2%`，`双重加成 6.2%`，`回文 8.1%`，`left 50.3%`）
- **验证状态**：
  - `pytest -q`：**899 passed, 1 skipped in 82.76s**；`test_high_diff_elevator.py` **9 passed in 3.66s**。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree；既有 `v3.0.0` 标签已推送；严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议

1. 在 osu! 内实打验收 `起风了-v31-Trinity150-20261227-221311.osz`（真 `150.000 BPM / 386.0ms`、100% 原生节奏、`04:37` 落拍与错尾手感）。
2. 若希望在非破坏性前提下把 `7.12★` 进一步拉升至 `8.0–8.8★`，可在保持 `retained_original_ratio=100%` 的前提下为副歌抽到更密种子（`>=7.5★` 原生底谱）。

## 已锁定关键决策备忘（防后续模型跑偏）

- **铁律：绝不用规则/束搜索脚本整谱重写 V32 原生键型或给慢歌硬塞空气音撑高星**；默认保持 `musical_grid=False` 与 `hold_note_ratio ≈ 0.58`。
- **反死板原则（Ticket #20 锁定）**：绝不以“没瞬态”乱删乐句内部音符（尊重 Dump/细分/弱音伴奏），只狙击全 5 轨静音死寂区硬写、V32 切片缝吞拍与强证据句首漏拍，并由 LLM 结合上下文裁决。
- **严格只读 & 安全**：`D:\Program Files\osu!\Songs` 仅只读索引；API Key 仅存本机 `data_root/user_settings.json`，全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #29 — 真 `150.0 BPM` 导出同步 + 起音脚校准 + 非破坏性 `Class659`/`Class824` 高难精修（当前）
- 修复 `export_routes.py` 单红线残留、校准 `refine_bpm_phase_lock` 起音脚、增加 worker 高难副歌下限重抽，彻底删除 `_sculpt_climax_bar` 并上线非破坏性 5 层精修；`pytest` 899 passed。

### 2. 工单 #28 — 高难 `Class659`/`Class824` 锚轨错尾雕琢引擎（`ac9bedc`，机械楼梯已于 #29 移除）
- 修复 `_lane_free` 自碰撞并验证 `rosu-pp` 错尾/锚轨增益规律。

### 3. 工单 #27 — `G:\osu` 应变触发率诊断与错尾选长（`6fbb554`）
- 新增 `measure_osu_strain_triggers` 精确对齐官方 `Class659`/`Class824`。

### 4. 工单 #26 — 5ms 独立归一化起音雷达（`083ca9a`）
- 增强 `high_diff_elevator.py` 分轨 5ms 瞬态通量雷达。

### 5. 工单 #25 — 精确 hop 相位锁 BPM 精修（`25b6025`）
- 在 `timing_fitting.py` 新增 `refine_bpm_phase_lock`，修复 `22050Hz` 截断漂移并恢复《起风了》精确 `150.0 BPM`。
