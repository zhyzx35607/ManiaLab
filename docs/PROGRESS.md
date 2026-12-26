# ManiaLab 3.0 续接进度（冷启动快照）

更新：2026-12-27。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#16 已全部完成**。Ticket #16 基于本地 9,734 份人类 6–10K 谱面（含 812 份华语谱及 7K LN 段位/Release 段位）与 RTX 4050 对照实验，彻底重构华语 LN 键型与人体工学管线：
  1. **听歌自动摆脱 `hold_note_ratio=null` 纯米塌缩**：`cpop_profile.py` 改为由 5 轨 `music_score`（人声覆盖率、长句延续占比、钢琴凸显度、鼓点密度与 BPM）动态推导 `hold_note_ratio`（抒情华语 `0.58–0.72`）与分段起伏弧线，保持 `cfg_scale=1.0` + `timeshift_bias=0.4` + `ranked_polish_mode="balanced"`，守护 CUDA-Graph 推理速度与满血 V32 人类级键型。
  2. **低星 100% 保音符真放手雕塑器**：新增 `manialab/compiler/release_sculptor_cpop.py`（V32 先以 `≥ 4.8` 完整采全人声字句，再在保留 100% 攻击时间点前提下按 `rosu-pp` 削薄和弦并雕塑 `H` ↔ `^` 左右手/手指按放接力链，零同手三连粘连）。
  3. **高星人体工学束搜索升星器**：重写 `manialab/compiler/high_star_densifier.py`（`biomech_beam_v2`，8 束动态规划 + `-2..6` 连续阶梯），严控同指重按冷却 `≥ 142ms`、禁同手 `0-1-2`/`4-5-6` 三连砖块、限制中间拍并发手指 `pressed + held ≤ 4..5`、优先外侧锚条 + 开阔括号双押 + 方向滚键，配合慢歌内部 `v32_bpm_multiplier=2` 直达 7–10★ 顺手高星 LN。
  4. **手术刀与导出拍格修复**：`surgical_editor.py` 新增 `release_cascade` / `anchor_counterpoint` 微雕并修复跨小节 `motif_link` 浮点偏移落拍；`domain.py` / `export_routes.py` 打通 `musical_grid` 落线校验；`v32_charts.py` 支持慢歌 `1/8` 最小放手间隔。
- **验证状态（真机 RTX 4050 旗舰 `v32` + 本机 Magpie `workbuddy/deepseek-v4.1-flash`）**：
  - `送你一朵小红花_满血LN回归_Pure_vs_DeepSeek_20261227-000838.osz`（104 BPM，`ab_compare`）：`V32-Pure 7K` **3.386★ / 1,655 物 / 58.5% LN / 放手同步 76.4% / 短纵 0% / 三连砖 0.0% / off_grid 0**；`V32+Agent 7K` **3.420★ / 1,660 物 / 59.1% LN / 放手同步 75.5% / 21 书签 / off_grid 0**。
  - `第57次取消发送_2.8真放手_4.6叙事_8.5顺手高星LN_20261227-000838.osz`（86 BPM 三难度同包）：
    - `2.8-TrueRelease 7K`：**3.183★ / 1,094 物（零漏音） / 81.6% LN / 放手同步 94.0% / 短纵 0% / 三连砖 0.8% / 13 书签 / off_grid 0**；
    - `4.6-NarrativeLN 7K`：**4.125★ / 1,872 物 / 67.2% LN / 放手同步 77.6% / 短纵 0.05% / 三连砖 0.0% / 38 书签 / off_grid 0**；
    - `8.5-BiomechLN 7K`：**9.113★ / 4,485 物 / 79.8% LN / AvgChord 2.09 / 短纵 0.09%（仅 4 处） / 三连砖 0.0% / 放手同步 82.8% / 26 书签 / off_grid 0**。
  - 自动化回归：`compileall`、`node --check`、`pytest -q` **876 passed, 1 skipped**、Playwright Edge **3 passed**。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree，严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议（等待用户在 osu! 内实打验收）

1. 将 `workspace_exp/ticket16_cpop_verified_20261227-000838/` 下两份新 `.osz` 拖入 osu! 实打验收：
   - `送你一朵小红花_满血LN回归_Pure_vs_DeepSeek_20261227-000838.osz`
   - `第57次取消发送_2.8真放手_4.6叙事_8.5顺手高星LN_20261227-000838.osz`
2. 根据实打手感反馈，进一步微调低星放手密度或高星 `1/8` 与 `1/12` 副歌爆发比例。

## 已锁定关键决策备忘（防后续模型跑偏）

- **绝不传 `hold_note_ratio=None` 触发 V32 80% 纯米先验**，也绝不默认注入 `"style/clean"` 或无年份 `release_focus` 导致星数/LN 塌缩。
- **API Key 安全**：仅存本机 `data_root/user_settings.json`；接口/日志/异常/`.osz` 全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #16 — 华语人类级 LN 键型回归：音乐驱动 LN、100% 保音符真放手与人体工学束搜索高星 LN（当前）
- 重写 `cpop_profile.py`（5 轨语义驱动 `hold_note_ratio` 与段落弧线）及 `high_star_densifier.py`（`biomech_beam_v2` 人体工学束搜索，消灭四押砖墙、短纵与同手三连砖块）。
- 新增 `release_sculptor_cpop.py`（100% 保留攻击时间点的低星 `H` ↔ `^` 协调放手雕塑）；`v32/options.py`、`v32/pipeline.py`、`media_cache.py` 支持慢歌内部 `v32_bpm_multiplier=2`；`surgical_editor.py` 新增 `release_cascade` / `anchor_counterpoint` 并修复 `motif_link` 拍格对齐；`domain.py` / `export_routes.py` 打通 `musical_grid` 导出校验。

### 2. 工单 #15 — 纯华语生态：乐理拍格、漏音雷达补音、听歌自动与 2–10★ 双端打通（`1a4fd06`）
- 新增 `{1/4, 1/8, 1/3, 1/6, 1/12}` 乐理拍格、声学漏音雷达 `detect_unmapped_onsets` / `leak_fills`、单小节 `bar_sculpt` 与前端 BPM `×2`/`÷2`。

### 3. 工单 #14 — 强化手术刀原语、`.osu` 书签与时间戳导出（`40ace54`）
- 新增 `polarize_window`、`sustain_freeze`，接通 `Bookmarks:` 与全链路防覆盖 `YYYYMMDD-HHMMSS` 时间戳。

### 4. 工单 #13 — 恢复 2.0 满血 V32 旗舰基座 + 非破坏性手术刀 LLM Agent（`309ef2d`）
- 新增 `surgical_editor.py` 与 `surgical_director.py`，接入 `v32_agent`/`v32_pure`/`ab_compare` 模式与 `launcher.py` Torosu 自动探测。

### 5. 工单 #12 — CUDA HDemucs 4s、语义降噪与 Studio 诊断面板（`9b32737`）
- 接通 `hdemucs_4s_cuda`、强制单段 ≤ 16 小节、修复批量轮询 `<details>` 塌缩。
