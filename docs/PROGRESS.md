# ManiaLab 3.0 / 3.1 续接进度（冷启动快照）

更新：2026-12-30。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#18 已全部完成**（已打 `v3.0.0`）；**ManiaLab 3.1 当前有效代码基线已回退至工单 #34（`422f148`）**（工单 #35 / #36 已完整 revert 并推送 `main`）。
  - **工单 #34 — 普通模式「后比前难」递进弧线护栏 + 批量/单曲「取消生成」按钮（支持暂停后续跑）**：
    - `manialab/v32_structure_arc.py`：强化前→后递进斜率（上限 `+0.55 → +0.95`）并新增单调递进后置校正，确保 `chorus 1 < chorus 2 < final_chorus` 且 `pre_chorus` 低于紧随副歌；《冻结》实测弧线：`intro 4.65 → interlude 4.75 → chorus1 5.59 → interlude 5.15 → pre_chorus 5.62 → chorus2 6.02 → final_chorus 6.45 → outro 4.95`。
    - `scripts/v32_section_worker.py` & `manialab/v32/pipeline.py`：`_run_anti_inversion_rerolls` 新增 `final_chorus_not_peak`、`later_chorus_easier_than_earlier`、`early_chorus_overshot_later_chorus`、`pre_chorus_harder_than_chorus` 四项重抽护栏，普通模式默认 `max_rerolls=3`。
    - `manialab/agent/surgical_director.py`：为 `plan_v32_section_arc` 补充递进提示词与 LLM 输出副歌单调递增校正。
    - `static/index.html`、`static/js/batch-ui.js`、`static/app.js`：批量页新增 `batchCancelBtn`（**取消生成**，联动 `POST /api/jobs/<jid>/cancel` 暂停生成并保留已完成曲目供「续跑未完成」继续），修复历史下拉 `cancelled` 标签显示，完善单曲 `singleCancelBtn` 文案与状态恢复。
- **验证状态**：
  - `pytest -q`：**909 passed, 1 skipped in 59.03s**。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree；既有 `v3.0.0` 标签已推送；严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议

1. 启动 ManiaLab 实测批量页「取消生成」按钮暂停与「续跑未完成」续跑流程，并重新生成一版《冻结》验证「后比前难」递进手感。

## 已锁定关键决策备忘（防后续模型跑偏）

- **铁律：绝不用规则/束搜索脚本整谱重写 V32 原生键型或给慢歌硬塞空气音撑高星**；默认保持 `musical_grid=False` 与 `hold_note_ratio ≈ 0.58`。
- **实打教训（Ticket #37 回退 #35/#36 锁定）**：绝不用规则循环重写 V32 原生轨道——哪怕锁住起音时间戳，破坏 V32 随音高/声部学出的轨道分配依然会撕裂听感导致“像没对音”；也绝不对多张风格迥异的高星谱取均值。
- **反死板原则（Ticket #20 锁定）**：绝不以“没瞬态”乱删乐句内部音符（尊重 Dump/细分/弱音伴奏），只狙击全 5 轨静音死寂区硬写、V32 切片缝吞拍与强证据句首漏拍，并由 LLM 结合上下文裁决。
- **严格只读 & 安全**：`D:\Program Files\osu!\Songs` 仅只读索引；API Key 仅存本机 `data_root/user_settings.json`，全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #34 — 普通模式「后比前难」递进弧线护栏 + 批量/单曲「取消生成」按钮（当前）
- 强化 `v32_structure_arc` / `v32_section_worker` / `surgical_director` 三层递进护栏；批量页上线「取消生成」支持暂停与续跑；`pytest` 909 passed。

### 2. 工单 #33 — 修复 `o2jam_split_hand` 取模奇偶撞车与改派偏左 Bug（`96cdebf`）
- 左右手 **`50.0%`**、米点 **`461 vs 460`**、`00:40`/`02:20` 偏左窗修复。

### 3. 工单 #32 — 彻底根除 `1/4` 叠键与单轨纵连机关枪（`8ff7be4`）
- `min_jack_gap=165ms`、`o2jam_split_hand` 往返轮转、删除 `hd_jack`、新增 `_purge_added_fast_jacks`；`jack_chains_3plus: 206 → 0`。

### 4. 工单 #31 — 修复 `o2jam_dump_accent` 提前 `continue` Bug + 狗啃面尾 + 内轨呼吸上限（`ddb685f`）
- 修复单根狗啃面尾与独立 `1/8` Dump 循环，解锁内轨呼吸空间。

### 5. 工单 #30 — O2Jam 多风格非破坏性 6 层精修 + 长主歌 A1→A2 爬坡 + 呼吸口保护（`9a4ec23`）
- 新增 Layer 0 主歌补洞、鼓断呼吸口保护、长主歌 A1→A2 切分、4 风格轮换与选项 A 狗啃面尾。
