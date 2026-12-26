# ManiaLab 3.0 续接进度（冷启动快照）

更新：2026-12-26。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#14 已全部完成**。Ticket #14 强化非破坏性手术刀表达力（新增 `polarize_window` 与 `sustain_freeze`、放宽 `beat_overrides` 至 ≤ 6 小节）、接通 `.osu` Bookmarks 精修书签全链路导出、修掉延展句尾未落格缺陷，新增导出自动时间戳命名（`.osz`/文件夹、`Title`/`TitleUnicode`、`.osu` 均带 `YYYYMMDD-HHMMSS` 防覆盖，前端 `downloadBlob` 读取 `Content-Disposition` 保留时间戳文件名），并使用用户本机 **Magpie（`workbuddy/deepseek-v4.1-flash`）** 实出两份旗舰 `v32` vs `v32+DeepSeek` A/B 对比 `.osz` 包（保留原谱 **97.1% / 97.6%**）。
- **验证状态**：
  - `compileall manialab scripts launcher.py` 0 错误、`node --check` 全过、`git diff --check` 干净；
  - `pytest -q` **865 passed / 1 skipped / 0 failed**（63.69s）；
  - Playwright（Edge）**3 passed / 0 failed**（18.3s）；
  - **本机 Magpie DeepSeek + 旗舰 `v32` 真曲 A/B 实测（输出在 `workspace_exp/ticket14_magpie_ab/`，均命中缓存零重复 GPU 推理）**：
    - `送你一朵小红花.mp3`（81,761 tokens）：*「换气即放手：7K人声释放谱」*，保留 `97.08%`，精修 `48` 音符，应用 `5` 类小设计，写入 `17` 个 `.osu` Bookmarks；
    - `第57次取消发送.mp3`（37,073 tokens）：*「无词高潮与七键潮汐」*，保留 `97.58%`，精修 `28` 音符，应用 `3` 类小设计（安全护栏自动拦截 `short_jack_spike 26→32`），写入 `11` 个 `.osu` Bookmarks。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree，严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议（等待用户编辑器按书签实打验收）

1. 将 `workspace_exp/ticket14_magpie_ab_<timestamp>/` 下带时间戳的 `送你一朵小红花_V32_vs_DeepSeek_<timestamp>.osz` 与 `第57次取消发送_V32_vs_DeepSeek_<timestamp>.osz` 拖入 osu!，对比 `V32-Flagship-Pure 7K` 与 `V32-Flagship+DeepSeek 7K`，并在编辑器里按 `Ctrl+Right` 沿着 `Bookmarks` 书签逐处验收 DeepSeek 的小设计。
2. 如希望让 LLM 动更多小节或微调某类手术刀原语（如修正 LLM 偶尔输出 `start_bar == end_bar` 的单小节区间），可在后续工单将单小节 `end_bar == start_bar` 视为 `[start_bar, start_bar + 1)` 提升采纳率。

## 已锁定关键决策备忘（防后续模型跑偏）

- **绝不推倒重写 V32 人类级键型**：默认优先旗舰 `v32`（`Mapperatorinator-v32-74f2258`），后置手术刀严守 `validate_surgical_floor` 安全下限，且所有新修改端点必须吸附拍格。
- **API Key 安全**：仅存本机 `data_root/user_settings.json`；接口/日志/异常/`.osz` 全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #14 — 强化手术刀原语、接通 `.osu` 精修书签与本机 Magpie DeepSeek A/B 出包（当前）
- `surgical_editor.py` 新增 `polarize_window`、`sustain_freeze`，`beat_overrides` 上限至 6 小节，所有新改端点吸附拍格，记录 `edit_timestamps_ms` 并经 `agent/pipeline.py` → `export_routes.py` 写入 `.osu` `Bookmarks:`。
- `export_routes.py` 与 `static/js/core.js` 为所有导出（单曲/多难度/批量 `.osz` 与 `.zip`）自动附加当前 `YYYYMMDD-HHMMSS` 时间戳至文件夹/压缩包名、`Title`/`TitleUnicode` 与 `.osu` 文件名，避免在 osu! 中重名覆盖；长标题截断时优先保留尾部时间戳。
- `surgical_director.py` 注入完整 `v32_bar_stats` 与最多 8 个 ASCII 窗口（`max_tokens=4096`）。
- 实连本机 Magpie（`workbuddy/deepseek-v4.1-flash`）产出带时间戳的双曲 A/B 对比 `.osz`（`test_export_resources.py` 新增时间戳导出单测）。

### 2. 工单 #13 — 恢复 2.0 满血 V32 旗舰基座 + 非破坏性手术刀 LLM Agent（`309ef2d`）
- 新增 `surgical_editor.py` 与 `surgical_director.py`，接入 `section_arc_overrides`、`v32_agent`/`v32_pure`/`ab_compare` 模式与 `launcher.py` Torosu 自动探测。

### 3. 工单 #12 — CUDA HDemucs 4s、语义降噪与 Studio 诊断面板（`9b32737`）
- 接通 `hdemucs_4s_cuda`、强制单段 ≤ 16 小节、修复批量轮询 `<details>` 塌缩。

### 4. 工单 #11 — 多曲风基准与 3.0 文档收口（`cbe3cef`）
- 生成 3 风格 6 份基准 `.osz`，复核 Rust 22/22。

### 5. 工单 #10 — 三阶段 LLM 谱师 Agent（`b25f15c`）
- 新增 `manialab/agent/`、`agent_routes.py`、`POST /api/settings/test-llm` 与 ASCII 审谱闭环。
