# ManiaLab 3.0 / 3.1 续接进度（冷启动快照）

更新：2026-12-30。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#18 已全部完成**（已打 `v3.0.0`）；**ManiaLab 3.1 升级（工单 #19–#35）已全部完成并推送 `main`**。
  - **工单 #35 — 融合本地高星 7K 音频×键型规律与动态雕塑几何的编舞引擎升级**：
    - `manialab/compiler/high_diff_elevator.py`：基于本地 16 张高星 7K LN 人类名谱（`6.06–11.06★`）×原始音频实证，扩展 `hf_flux` 声学雷达、次小节全轨留白口袋保护（`breath_pockets`）、6 态风格轮换与 `mirror_landmarks` 局部 1–2 小节对称地标、四象限起尾几何（`flat_protected_rts` 齐按齐放 / `fan` 扇形翼 / `convergent` 句尾汇流齐放 / `sculpt_wave_pillar` 长柱穿波）及和弦米面混搭轮换（`outer_ln`/`inner_ln`/`alternate_ln`）；《起风了》实测 `hyb=66.3%`、`flat=20.6%`、`fan=6.4%`、`max2b=45.0%`、`sym_g=6.3%`、`left_ratio=0.502`、`jacks3=0`、`ret=1.000`、`Bar 65=17 notes`。
    - `manialab/compiler/surgical_editor.py`：新增 4 个正交 `bar_sculpts` 原语（`fan_release`、`convergent_release`、`hybrid_texture`、`mirror_landmark` 限 1–2 小节）及 `phrase_resculpts` 的 `allow_mirror_landmark` 局部放行。
    - `manialab/ranked_atlas.py` & `manialab/agent/surgical_director.py`：新增 `hybrid_chord`/`fan_release`/`convergent_release`/`pillar_wave`/`breath_contrast`/`local_mirror_landmark` 标签与检索偏好，并升级 LLM 总谱师词汇。
- **验证状态**：
  - `pytest -q`：**912 passed, 1 skipped in 56.28s**。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree；既有 `v3.0.0` 标签已推送；严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议

1. 实打 `workspace_exp/ab-v31-playtest/起风了-v31-Sculpted7K-20261230-113134.osz`（重点体验 `Bar 54–55` 局部镜面对称门框与和弦米面混搭手感），并反馈是否需要进一步微调高星 `8.5–9.0★` 密度斜率。

## 已锁定关键决策备忘（防后续模型跑偏）

- **铁律：绝不用规则/束搜索脚本整谱重写 V32 原生键型或给慢歌硬塞空气音撑高星**；默认保持 `musical_grid=False` 与 `hold_note_ratio ≈ 0.58`。
- **反死板原则（Ticket #20 锁定）**：绝不以“没瞬态”乱删乐句内部音符（尊重 Dump/细分/弱音伴奏），只狙击全 5 轨静音死寂区硬写、V32 切片缝吞拍与强证据句首漏拍，并由 LLM 结合上下文裁决。
- **严格只读 & 安全**：`D:\Program Files\osu!\Songs` 仅只读索引；API Key 仅存本机 `data_root/user_settings.json`，全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #35 — 融合本地高星 7K 音频×键型规律与动态雕塑几何的编舞引擎升级（当前）
- 吸收 16 张本地高星 7K 音频×键型实证（米面混搭/四象限起尾/长柱穿波/留白口袋/局部对称地标）；`pytest` 912 passed。

### 2. 工单 #34 — 普通模式「后比前难」递进弧线护栏 + 批量/单曲「取消生成」按钮（`422f148`）
- 强化 `v32_structure_arc` / `v32_section_worker` / `surgical_director` 三层递进护栏；批量页上线「取消生成」支持暂停与续跑；`pytest` 909 passed。

### 3. 工单 #33 — 修复 `o2jam_split_hand` 取模奇偶撞车与改派偏左 Bug（`96cdebf`）
- 左右手 **`50.0%`**、米点 **`461 vs 460`**、`00:40`/`02:20` 偏左窗修复。

### 4. 工单 #32 — 彻底根除 `1/4` 叠键与单轨纵连机关枪（`8ff7be4`）
- `min_jack_gap=165ms`、`o2jam_split_hand` 往返轮转、删除 `hd_jack`、新增 `_purge_added_fast_jacks`；`jack_chains_3plus: 206 → 0`。

### 5. 工单 #31 — 修复 `o2jam_dump_accent` 提前 `continue` Bug + 狗啃面尾 + 内轨呼吸上限（`ddb685f`）
- 修复单根狗啃面尾与独立 `1/8` Dump 循环，解锁内轨呼吸空间。
