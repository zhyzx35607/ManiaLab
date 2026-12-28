# ManiaLab 3.0 / 3.1 续接进度（冷启动快照）

更新：2026-12-28。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#18 已全部完成**（已打 `v3.0.0`）；**ManiaLab 3.1 升级（工单 #19–#31）已全部完成并推送 `main`**。
  - **工单 #31 — 修复 `o2jam_dump_accent` 提前 `continue` Bug + 单根狗啃面尾 + 中央内轨呼吸上限（稳定解锁真 `8.3★–8.8★`）**：
    - `manialab/compiler/high_diff_elevator.py`：
      - Layer 1b：高潮中央内轨（`2..keys-3`）LN 呼吸上限（外轨 `0,1,keys-2,keys-1` 保留长 `Class659` 锚轨）+ 单根 LN 选项 A `1/8` 狗啃错尾精修。
      - Layer 5b：独立 `1/8` 滚动 O2Jam Dump 与错尾放手循环，不再被强拍 `continue` 跳过（合成鼓单测 `is_synth_kick_only` 保持跳过）。
    - **真实《起风了》`8★+` 三难度同包 `.osz` 全硬门禁通过**（`起风了-v31-O2Jam8Plus-20261228-133212.osz`，`5.01 MB`，包内每个 `.osu` 均验证 **`386.0ms, 150.000 BPM`**）：
      - `V32-Native-150BPM`：**`6.15★`**（`3,671` 物件）
      - `O2Jam-Release-8.2`：**`8.31★`**（`4,266` 物件，`retained=100%`，`jagged=23.1%`，`tight_shield=35.1%`，`left=50.0%`）
      - `O2Jam-Release-8.8`：**`8.80★`**（精准命中目标！`5,248` 物件，`retained=100%`，`added_dump_notes=235`，`jagged=32.1%`，`strong/weak=2.253`，`tight_shield=41.7%`，`pal=5.1%`，`left=51.8%`，`holdFactor=52.8%`，`Bar 65=17` 音，`Verse 1 max gap=1,200ms`）
- **验证状态**：
  - `pytest -q`：**904 passed, 1 skipped in 80.40s**；`test_high_diff_elevator.py` **14 passed in 5.70s**。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree；既有 `v3.0.0` 标签已推送；严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议

1. 在 osu! 内实打验收 `起风了-v31-O2Jam8Plus-20261228-133212.osz`（重点体验 `8.31★` 与精准 `8.80★` 的狗啃面尾、`1/8` 拆音 Dump 与主歌 A1→A2 爬坡）。

## 已锁定关键决策备忘（防后续模型跑偏）

- **铁律：绝不用规则/束搜索脚本整谱重写 V32 原生键型或给慢歌硬塞空气音撑高星**；默认保持 `musical_grid=False` 与 `hold_note_ratio ≈ 0.58`。
- **反死板原则（Ticket #20 锁定）**：绝不以“没瞬态”乱删乐句内部音符（尊重 Dump/细分/弱音伴奏），只狙击全 5 轨静音死寂区硬写、V32 切片缝吞拍与强证据句首漏拍，并由 LLM 结合上下文裁决。
- **严格只读 & 安全**：`D:\Program Files\osu!\Songs` 仅只读索引；API Key 仅存本机 `data_root/user_settings.json`，全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #31 — 修复 `o2jam_dump_accent` 提前 `continue` Bug + 狗啃面尾 + 内轨呼吸上限（当前）
- 稳定解锁真 `8.31★` / `8.80★`（`retained=100%`，`added_dump_notes=235`，`jagged=32.1%`，`tight_shield=41.7%`）；`pytest` 904 passed。

### 2. 工单 #30 — O2Jam 多风格非破坏性 6 层精修 + 长主歌 A1→A2 爬坡 + 呼吸口保护（`9a4ec23`）
- 新增 Layer 0 主歌补洞、鼓断呼吸口保护、长主歌 A1→A2 切分、4 风格轮换与选项 A 狗啃面尾。

### 3. 工单 #29 — 真 `150.0 BPM` 导出同步 + 起音脚校准 + 非破坏性 `Class659`/`Class824` 精修（`3f6b9f5`）
- 修复 `export_routes.py` 单红线残留、校准 `refine_bpm_phase_lock` 起音脚至 `386.0ms`，删除机械楼梯 `_sculpt_climax_bar`。

### 4. 工单 #28 — 高难 `Class659`/`Class824` 锚轨错尾雕琢引擎（`ac9bedc`，机械楼梯已于 #29 移除）
- 修复 `_lane_free` 自碰撞并验证 `rosu-pp` 错尾/锚轨增益规律。

### 5. 工单 #27 — `G:\osu` 应变触发率诊断与错尾选长（`6fbb554`）
- 新增 `measure_osu_strain_triggers` 精确对齐官方 `Class659`/`Class824`。
