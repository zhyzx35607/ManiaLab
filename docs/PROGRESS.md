# ManiaLab 3.0 续接进度（冷启动快照）

更新：2026-12-26。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#15 已全部完成**。Ticket #15 聚焦**纯华语歌曲**生态：上线乐理细分拍格 `{1/4, 1/8, 1/3, 1/6, 1/12}`（禁 `1/9`）、`V32Engine` / `v32_section_worker` 支持 `difficulty=null` / `hold_note_ratio=null`、新增 `cpop_profile.py` 听歌自动（`hold_note_ratio=None` + 温和难度锚点防塌缩）与双端星档、新增 `high_star_densifier.py` 闭环 `rosu-pp` 标定（FLN 饱和感知）实现 86 BPM 慢歌直上 **7–10★**、修复 `torosu_bridge.py` FLN 签名误拦与 `v32_charts.py` FLN 尾端拍格对齐、上线声学漏音雷达 `detect_unmapped_onsets` + LLM `leak_fills`、单小节 `bar_sculpt` 与原子 `replace_bar` + 分小节 `beat_overrides`、隔离 `ab_compare` 前置弧线，并在前端增加 `×2`/`÷2` 倍频按钮与华语档位/补漏音胶囊。
- **验证状态（真机 RTX 4050 + 本机 Magpie `workbuddy/deepseek-v4.1-flash`）**：
  - `送你一朵小红花_CpopAuto_Pure_vs_DeepSeek_20261226-162152.osz`（`auto_natural`，`hold_note_ratio=null`）：`V32-Auto-Pure 7K` **1,556 物 / 30.5% LN / 3.000★ / off_grid 0** vs `V32-Auto+DeepSeek 7K` **1,573 物 / 30.5% LN / 3.001★ / +50 改动 / 24 书签**（已从无条件塌缩的 `1.861★ / 2.1% LN` 修复）。
  - `第57次取消发送_2星放手_vs_8星塞键LN_20261226-162152.osz`（86 BPM 同曲双端极限）：`2.8-Release 7K` **1,241 物 / 31.5% LN / 2.588★ / off_grid 0** vs `8.5-DenseLN 7K` **2,802 物 / 60.6% LN / 8.827★ / off_grid 0**（**星数跨度 6.239★**）。
  - 全量 `compileall` / `node --check` / `pytest` / Playwright Edge 回归结果见本提交说明。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree，严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议（等待用户编辑器按书签实打验收）

1. 将 `workspace_exp/ticket15_cpop_verify_20261226-162152/` 下两份新 `.osz` 拖入 osu! 实打验收：
   - `送你一朵小红花_CpopAuto_Pure_vs_DeepSeek_20261226-162152.osz`（听歌自动 + 漏音雷达补音 + 24 个书签）
   - `第57次取消发送_2星放手_vs_8星塞键LN_20261226-162152.osz`（86 BPM 同曲 2.59★ 放手 vs 8.83★ 塞键 LN）
2. 按实打反馈微调 `high_star_densifier` 各档配比或继续强化 LLM 导演对华语副歌/气口的差异化编排幅度。

## 已锁定关键决策备忘（防后续模型跑偏）

- **绝不推倒重写 V32 人类级键型**：默认优先旗舰 `v32`（`Mapperatorinator-v32-74f2258`），后置手术刀严守 `validate_surgical_floor` 安全下限，且所有新修改端点必须吸附拍格。
- **API Key 安全**：仅存本机 `data_root/user_settings.json`；接口/日志/异常/`.osz` 全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #15 — 纯华语生态：乐理拍格、漏音雷达补音、听歌自动与 2–10★ 双端打通（当前）
- 新增 `manialab/agent/cpop_profile.py` 与 `manialab/compiler/high_star_densifier.py`（仅 `high_dense_ln` 触发，`rosu-pp` 闭环标定 + FLN 饱和感知）。
- `timing.py` / `v32_charts.py` / `v32_section_worker.py` 新增 `{1/4, 1/8, 1/3, 1/6, 1/12}` 乐理拍格、FLN 尾端拍格对齐及 `difficulty`/`hold_note_ratio` 可空透传（含 `anti_inversion` `None` 修复）。
- `torosu_bridge.py` 兼容 `fln` 升格时的默认音效字段归一化；`surgical_editor.py` 新增 `detect_unmapped_onsets` / `leak_fills`、单小节 `bar_sculpt`、原子 `replace_bar` 与分小节 `beat_overrides`；`agent/pipeline.py` 隔离 `ab_compare` 前置弧线。
- `static/index.html` / `static/app.js` 新增 BPM `×2`/`÷2` 按钮与华语档位/补漏音胶囊；RTX 4050 + Magpie 实测双曲验证通过（同曲 86 BPM 跨度 `2.588★ → 8.827★`）。

### 2. 工单 #14 — 强化手术刀原语、`.osu` 书签与时间戳导出（`40ace54`）
- 新增 `polarize_window`、`sustain_freeze`，接通 `Bookmarks:` 与全链路防覆盖 `YYYYMMDD-HHMMSS` 时间戳，并实测本机 Magpie DeepSeek A/B。

### 3. 工单 #13 — 恢复 2.0 满血 V32 旗舰基座 + 非破坏性手术刀 LLM Agent（`309ef2d`）
- 新增 `surgical_editor.py` 与 `surgical_director.py`，接入 `section_arc_overrides`、`v32_agent`/`v32_pure`/`ab_compare` 模式与 `launcher.py` Torosu 自动探测。

### 4. 工单 #12 — CUDA HDemucs 4s、语义降噪与 Studio 诊断面板（`9b32737`）
- 接通 `hdemucs_4s_cuda`、强制单段 ≤ 16 小节、修复批量轮询 `<details>` 塌缩。

### 5. 工单 #11 — 多曲风基准与 3.0 文档收口（`cbe3cef`）
- 生成 3 风格 6 份基准 `.osz`，复核 Rust 22/22。
