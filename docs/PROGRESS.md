# ManiaLab 3.0 续接进度（冷启动快照）

更新：2026-12-27。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#17 已全部完成**。Ticket #17 依据用户 osu! 实打反馈与 `20261226-141539` vs `20261227-000838` 逐行取证比对，彻底清除篡改 V32 整谱键型的后置脚本并正式接通 2.0 经典「赛图放手」：
  1. **彻底删除整谱洗键脚本（`先删后建`）**：物理删除 `manialab/compiler/high_star_densifier.py` 与 `manialab/compiler/release_sculptor_cpop.py`，`agent/pipeline.py` 不再对 V32 母谱做任何整谱重排或空气音灌水，100% 守护满血旗舰 `v32` 原生采音、单双押呼吸与长条时值（`V32-Pure` 零篡改，`V32+Agent` 仅做 ≥ 90–95% 保留率的局部微雕、补漏音与书签）。
  2. **恢复 `20261226-141539` 黄金原生参数与干净 `1/4` 主拍格**：`cpop_profile.py` 默认回到 V32 最舒服的黄金甜点（`≤ 92 BPM → difficulty=4.8`、`93–116 BPM → difficulty=5.2`、`hold_note_ratio=0.58`、`cfg_scale=1.0`、`timeshift_bias=0.4`、`ranked_polish_mode="balanced"`），并默认关闭 `musical_grid` 混合乱吸，杜绝 V32 `±20ms` 神经时间抖动在四拍子华语歌上被误吸成假 `1/12` 碎拍。
  3. **正式接通 ManiaLab 2.0 经典 `tourney_release`（赛图放手 v7）**：在 `presets.py`、`mapper_metadata.py`、`cpop_profile.py`、单曲与批量前端下拉框中新增 **`tourney_release`（赛图放手 · 2.0 长轨协调）**（提示词含“赛图/赛图放手/长轨放手”亦自动路由），直接驱动 `sculptural/tourney_release.py`（忠实 V32 采音与句间断条，`3.5–6` 拍长轨锁指搭配 `0.5–1` 拍短条齐放门，零假米音，6–10K 双手均衡，且与原生模式共享同一份 V32 骨架缓存秒级切换）。
- **验证状态**：
  - 全量 `compileall`、`node --check`、`pytest -q`（**876 passed, 1 skipped**）与 Playwright Edge（**3 passed**）全部通过。
  - 听歌自动黄金参数哈希直接对齐已实打验证的 `20261226-141539`（《送你一朵小红花》`3.45★ / 1,402 物 / 70.0% LN / <110ms 碎音 0`，《第57次取消发送》`3.16★ / 1,155 物 / 68.0% LN / <110ms 碎音 0`）。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree，严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议（等待用户实打体验）

1. 在工作台单曲或批量模式中可直接对比「华语放手（V32 原生）」与「赛图放手（2.0 长轨协调）」（同一首歌命中 V32 骨架缓存后无需重跑神经推理，几秒即可切出赛图放手版）。
2. 如后续实打觉得 `tourney_release` 的长轨拍数（当前 `3.5–6b`）或齐放门密度想微调，可直接在 `manialab/sculptural/tourney_release.py` 中细调配比。

## 已锁定关键决策备忘（防后续模型跑偏）

- **铁律：绝不用规则/束搜索脚本整谱重写 V32 原生键型或给慢歌硬塞空气音撑高星**；默认保持 `musical_grid=False`（按歌曲真实 `division` 干净落拍）与 `hold_note_ratio ≈ 0.58` 黄金甜点。
- **API Key 安全**：仅存本机 `data_root/user_settings.json`；接口/日志/异常/`.osz` 全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #17 — 回归 `20261226-141539` 纯净 V32 黄金基线并接通 2.0 `tourney_release` 赛图放手（当前）
- 删除 `high_star_densifier.py` 与 `release_sculptor_cpop.py`，恢复 `cpop_profile.py` 黄金 `4.8–5.2 / LN 0.58 / musical_grid=False` 原生映射。
- 在 `presets.py`、`mapper_metadata.py`、`agent/pipeline.py`、`static/index.html`、`static/js/batch-ui.js` 一等公民接通 2.0 `tourney_release`（赛图放手 v7 长轨协调模式）。

### 2. 工单 #16 — 手术刀微雕原语扩展、`motif_link` 拍格修复与导出落线校验（`fff988a`）
- `surgical_editor.py` 新增 `release_cascade` / `anchor_counterpoint` 并修复跨小节 `motif_link` 浮点偏移落拍；`domain.py` / `export_routes.py` 完善 `musical_grid` 可选校验。

### 3. 工单 #15 — 华语声学漏音雷达补音、分小节手绘隔离与前端倍频快捷按钮（`1a4fd06`）
- `surgical_editor.py` 新增 `detect_unmapped_onsets` / `leak_fills`、单小节 `bar_sculpt` 与分小节 `beat_overrides`；前端新增 BPM `×2`/`÷2` 与华语档位胶囊。

### 4. 工单 #14 — 强化手术刀原语、`.osu` 书签与时间戳导出（`40ace54`）
- 新增 `polarize_window`、`sustain_freeze`，接通 `Bookmarks:` 与全链路防覆盖 `YYYYMMDD-HHMMSS` 时间戳，实测产出了用户实打认可的 `20261226-141539` 黄金基准包。

### 5. 工单 #13 — 恢复 2.0 满血 V32 旗舰基座 + 非破坏性手术刀 LLM Agent（`309ef2d`）
- 新增 `surgical_editor.py` 与 `surgical_director.py`，接入 `v32_agent`/`v32_pure`/`ab_compare` 模式与 `launcher.py` Torosu 自动探测。
