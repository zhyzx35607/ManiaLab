# ManiaLab 3.0 / 3.1 续接进度（冷启动快照）

更新：2026-12-28。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#18 已全部完成**（已打 `v3.0.0`）；**ManiaLab 3.1 升级（工单 #19–#32）已全部完成并推送 `main`**。
  - **工单 #32 — 彻底根除 `1/4` 叠键与单轨纵连机关枪**：
    - `manialab/compiler/high_diff_elevator.py`：
      - 将 `min_jack_gap` 锁死为 `max(165, int(round(step_ms * 1.65)))`（封死 150 BPM 下 `100ms` / `150ms` 快纵连）。
      - 修复 `o2jam_split_hand` 单手轨位往返轮转（消除左手恒点 `0` 轨 10 连纵连），删除强制纵连 `hd_jack` 分支。
      - 新增双向反纵连后处理 `_purge_added_fast_jacks`（先锁入全部原生音符，再改派/丢弃违规 `hd_*` 音符），并在诊断中新增 `fast_jack_pairs` / `jack_chains_3plus` / `max_jack_chain`。
    - **真实《起风了》无纵连 `.osz` 校验通过**（`起风了-v31-O2Jam8Plus-NoJack-20261228-134114.osz`，`5.01 MB`，包内每个 `.osu` 均验证 **`386.0ms, 150.000 BPM`**）：
      - `V32-Native-150BPM`：**`6.15★`**（`3,671` 物件，`fast_jacks=10`，`chains_3plus=0`）
      - `O2Jam-Release-8.2`：**`7.93★`**（`4,619` 物件，**`chains_3plus=0`**，**`fast_jacks=10`**，`tight_shield=34.4%`，`jagged=32.7%`，`retained=100%`）
      - `O2Jam-Release-8.8`：**`7.89★`**（`4,641` 物件，**`chains_3plus=0`**，**`fast_jacks=10`**，`tight_shield=35.8%`，`jagged=31.9%`，`strong/weak=2.26`，`retained=100%`；截图原位 `Bar 28` 10 连 1 轨纵连已变为顺滑 `1-2-3` 往返流动，`Bar 65` 仍保持 `17` 音）
- **验证状态**：
  - `pytest -q`：**905 passed, 1 skipped in 51.99s**；`test_high_diff_elevator.py` **15 passed in 6.14s**。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree；既有 `v3.0.0` 标签已推送；严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议

1. 在 osu! 内实打验收 `起风了-v31-O2Jam8Plus-NoJack-20261228-134114.osz`（重点验证 `00:45.186` 截图原位纵连已清零，手感与读谱是否顺滑）。

## 已锁定关键决策备忘（防后续模型跑偏）

- **铁律：绝不用规则/束搜索脚本整谱重写 V32 原生键型或给慢歌硬塞空气音撑高星**；默认保持 `musical_grid=False` 与 `hold_note_ratio ≈ 0.58`。
- **反死板原则（Ticket #20 锁定）**：绝不以“没瞬态”乱删乐句内部音符（尊重 Dump/细分/弱音伴奏），只狙击全 5 轨静音死寂区硬写、V32 切片缝吞拍与强证据句首漏拍，并由 LLM 结合上下文裁决。
- **严格只读 & 安全**：`D:\Program Files\osu!\Songs` 仅只读索引；API Key 仅存本机 `data_root/user_settings.json`，全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #32 — 彻底根除 `1/4` 叠键与单轨纵连机关枪（当前）
- `min_jack_gap=165ms`、`o2jam_split_hand` 往返轮转、删除 `hd_jack`、新增 `_purge_added_fast_jacks`；`jack_chains_3plus`: `206 → 0`，`fast_jack_pairs == native (10)`；`pytest` 905 passed。

### 2. 工单 #31 — 修复 `o2jam_dump_accent` 提前 `continue` Bug + 狗啃面尾 + 内轨呼吸上限（`ddb685f`）
- 修复单根狗啃面尾与独立 `1/8` Dump 循环，解锁内轨呼吸空间。

### 3. 工单 #30 — O2Jam 多风格非破坏性 6 层精修 + 长主歌 A1→A2 爬坡 + 呼吸口保护（`9a4ec23`）
- 新增 Layer 0 主歌补洞、鼓断呼吸口保护、长主歌 A1→A2 切分、4 风格轮换与选项 A 狗啃面尾。

### 4. 工单 #29 — 真 `150.0 BPM` 导出同步 + 起音脚校准 + 非破坏性 `Class659`/`Class824` 精修（`3f6b9f5`）
- 修复 `export_routes.py` 单红线残留、校准 `refine_bpm_phase_lock` 起音脚至 `386.0ms`，删除机械楼梯 `_sculpt_climax_bar`。

### 5. 工单 #28 — 高难 `Class659`/`Class824` 锚轨错尾雕琢引擎（`ac9bedc`，机械楼梯已于 #29 移除）
- 修复 `_lane_free` 自碰撞并验证 `rosu-pp` 错尾/锚轨增益规律。
