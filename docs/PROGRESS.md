# ManiaLab 3.0 / 3.1 续接进度（冷启动快照）

更新：2026-12-28。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#18 已全部完成**（已打 `v3.0.0`）；**ManiaLab 3.1 升级（工单 #19–#33）已全部完成并推送 `main`**。
  - **工单 #33 — 修复 `o2jam_split_hand` 取模奇偶撞车与改派偏左 Bug（左右手 50.0% 精准均衡）**：
    - `manialab/compiler/high_diff_elevator.py`：
      - `o2jam_split_hand` 固定在 `(b // 2) % 4 == 2`（每 8 小节出现一次），换手条件由 `(b // 2) % 2 == 0`（恒真偏左死代码）修正为 `(b // 8) % 2 == 0`，严格左右手交替。
      - `_purge_added_fast_jacks` 改派违规 `hd_*` 音符时按当前较轻的手/轨动态排序，消除从左到右扫描偏左；诊断新增 `outer_lane_diff` 与 `max_window_hand_skew`。
    - **真实《起风了》均衡无纵连 `.osz` 校验通过**（`起风了-v31-O2Jam8Plus-Balanced-20261228-135226.osz`，`5.01 MB`，包内每个 `.osu` 均验证 **`386.0ms, 150.000 BPM`**）：
      - `O2Jam-Release-8.8`：**`7.89★`**（`4,644` 物件，**`left_ratio=0.500`**，米点 **`L=461 vs R=460 (50.1%)`**，`00:40` 窗 **`55.7% → 50.0%`**，`02:20` 窗 **`57.3% → 52.8%`**，`outer_lane_diff: 53 → 34`，`chains_3plus=0`，`fast_jacks=10`，`Bar 65=17` 音）。
- **验证状态**：
  - `pytest -q`：**906 passed, 1 skipped in 53.10s**；`test_high_diff_elevator.py` **16 passed in 6.51s**。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree；既有 `v3.0.0` 标签已推送；严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议

1. 在 osu! 内实打验收 `起风了-v31-O2Jam8Plus-Balanced-20261228-135226.osz` 的左右手与 1/7 轨均衡手感。

## 已锁定关键决策备忘（防后续模型跑偏）

- **铁律：绝不用规则/束搜索脚本整谱重写 V32 原生键型或给慢歌硬塞空气音撑高星**；默认保持 `musical_grid=False` 与 `hold_note_ratio ≈ 0.58`。
- **反死板原则（Ticket #20 锁定）**：绝不以“没瞬态”乱删乐句内部音符（尊重 Dump/细分/弱音伴奏），只狙击全 5 轨静音死寂区硬写、V32 切片缝吞拍与强证据句首漏拍，并由 LLM 结合上下文裁决。
- **严格只读 & 安全**：`D:\Program Files\osu!\Songs` 仅只读索引；API Key 仅存本机 `data_root/user_settings.json`，全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #33 — 修复 `o2jam_split_hand` 取模奇偶撞车与改派偏左 Bug（当前）
- 左右手 **`50.0%`**、米点 **`461 vs 460`**、`00:40`/`02:20` 偏左窗修复；`pytest` 906 passed。

### 2. 工单 #32 — 彻底根除 `1/4` 叠键与单轨纵连机关枪（`8ff7be4`）
- `min_jack_gap=165ms`、`o2jam_split_hand` 往返轮转、删除 `hd_jack`、新增 `_purge_added_fast_jacks`；`jack_chains_3plus: 206 → 0`。

### 3. 工单 #31 — 修复 `o2jam_dump_accent` 提前 `continue` Bug + 狗啃面尾 + 内轨呼吸上限（`ddb685f`）
- 修复单根狗啃面尾与独立 `1/8` Dump 循环，解锁内轨呼吸空间。

### 4. 工单 #30 — O2Jam 多风格非破坏性 6 层精修 + 长主歌 A1→A2 爬坡 + 呼吸口保护（`9a4ec23`）
- 新增 Layer 0 主歌补洞、鼓断呼吸口保护、长主歌 A1→A2 切分、4 风格轮换与选项 A 狗啃面尾。

### 5. 工单 #29 — 真 `150.0 BPM` 导出同步 + 起音脚校准 + 非破坏性 `Class659`/`Class824` 精修（`3f6b9f5`）
- 修复 `export_routes.py` 单红线残留、校准 `refine_bpm_phase_lock` 起音脚至 `386.0ms`，删除机械楼梯 `_sculpt_climax_bar`。
