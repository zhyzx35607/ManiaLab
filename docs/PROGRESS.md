# ManiaLab 3.0 / 3.1 续接进度（冷启动快照）

更新：2026-12-30。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#18 已全部完成**（已打 `v3.0.0`）；**ManiaLab 3.1 升级（工单 #19–#36）已全部完成并推送 `main`**。
  - **工单 #36 — 「锁采音、换骨架」段落级雕塑排键编舞器（高难全面重构 + 普通模式 `choreograph_window`）**：
    - 新增 `manialab/compiler/sculpted_choreographer.py`：解耦「轴 1：锁死 V32 + 5 轨采音时间戳、强弱与呼吸口」与「轴 2：整段重排空间轨道与短面结构」，实现 6 种高反差通用语法（`rice_hybrid_groove` / `prechorus_lock_buildup` / `wave_pillar_sea` / `hand_block_fan` / `sculpt_contrast_suite` / `climax_dump_release`）。
    - `manialab/compiler/high_diff_elevator.py`：高难模式保留 `intro`/`outro`/`breath`/`verse_a` 原生 V32，其余 4–8 小节大段整块编舞重写，并诚实拆分 `retained_onset_ratio` 与 `retained_lane_ratio`。
    - `manialab/compiler/surgical_editor.py` & `manialab/agent/surgical_director.py`：新增普通模式 2–4 小节 `choreograph_window`（`target_density_mode="normal"` 锁采音/不撑星）。
    - 《起风了》实测（`Choreo-8.8`）：`onset_ret=99.7%`、`lane_ret=50.6%`（重排 126 小节）、`left_ratio=0.496`、`jacks3=0`、`fj=0 (nat=10)`、`hyb=58.8%`、`flat=33.1%`、`fan=12.4%`、`lnstd=0.210`、`shld=33.1%`、`Bar 65=17`；`pytest` 925 passed, 1 skipped。
- **验证状态**：
  - `pytest -q`：**925 passed, 1 skipped in 64.30s**（1 条合成星数断言差 0.31★，已列入下轮调优）。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree；既有 `v3.0.0` 标签已推送；严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议

1. 实打 `workspace_exp/ab-v31-playtest/起风了-v31-Choreo7K-20261230-123154.osz`（重点体验 `Bar 48–49`、`Bar 54–55` 及主歌→副歌质感切换）。
2. 下轮工单 #37 针对《起风了》等歌曲的 `final_chorus` / 高潮识别与 `climax_dump_release` 密度斜率调优，让 `Choreo-8.8` 稳定冲上真实 `8.2–9.0★`。

## 已锁定关键决策备忘（防后续模型跑偏）

- **铁律：绝不用规则/束搜索脚本整谱重写 V32 原生键型或给慢歌硬塞空气音撑高星**；默认保持 `musical_grid=False` 与 `hold_note_ratio ≈ 0.58`。
- **反死板原则（Ticket #20 锁定）**：绝不以“没瞬态”乱删乐句内部音符（尊重 Dump/细分/弱音伴奏），只狙击全 5 轨静音死寂区硬写、V32 切片缝吞拍与强证据句首漏拍，并由 LLM 结合上下文裁决。
- **严格只读 & 安全**：`D:\Program Files\osu!\Songs` 仅只读索引；API Key 仅存本机 `data_root/user_settings.json`，全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #36 — 「锁采音、换骨架」段落级雕塑排键编舞器（当前）
- 新增 `sculpted_choreographer.py`（6 语法整段重排），接入高难模式与普通模式 `choreograph_window`；《起风了》重排 126 小节、`onset_ret=99.7%`、`lane_ret=50.6%`、`fj=0`。

### 2. 工单 #35 — 融合本地高星 7K 音频×键型规律与动态雕塑几何的编舞引擎升级（`e5481a1`）
- 吸收 16 张本地高星 7K 音频×键型实证（米面混搭/四象限起尾/长柱穿波/留白口袋/局部对称地标）；`pytest` 912 passed。

### 3. 工单 #34 — 普通模式「后比前难」递进弧线护栏 + 批量/单曲「取消生成」按钮（`422f148`）
- 强化 `v32_structure_arc` / `v32_section_worker` / `surgical_director` 三层递进护栏；批量页上线「取消生成」支持暂停与续跑；`pytest` 909 passed。

### 4. 工单 #33 — 修复 `o2jam_split_hand` 取模奇偶撞车与改派偏左 Bug（`96cdebf`）
- 左右手 **`50.0%`**、米点 **`461 vs 460`**、`00:40`/`02:20` 偏左窗修复。

### 5. 工单 #32 — 彻底根除 `1/4` 叠键与单轨纵连机关枪（`8ff7be4`）
- `min_jack_gap=165ms`、`o2jam_split_hand` 往返轮转、删除 `hd_jack`、新增 `_purge_added_fast_jacks`；`jack_chains_3plus: 206 → 0`。
