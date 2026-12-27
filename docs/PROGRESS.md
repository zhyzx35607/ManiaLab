# ManiaLab 3.0 续接进度（冷启动快照）

更新：2026-12-27。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#18 已全部完成**，`v3.0.0` Windows 便携工作台打包与自动发布链路已落地并推送。
  - **版本与打包升级（Ticket #18）**：`manialab/__init__.py` 升至 `3.0.0`；`build_provenance.py` 将 `separate_5stems_worker.py` 纳入打包与哈希校验；`package_assets.py` 关闭 `lora_support` 并重写 3.0 版 `使用说明.txt`；`build_windows.py` 补充 `--collect-submodules manialab`、`--collect-all rosu_pp_py` 与可选本地 `MANIALAB_UV_BINARY` 严格校验通路。
  - **离线实包校验升级**：`verify_portable.py` 完整适配 ManiaLab 3.0 接口（设置密钥脱敏、`7K ai_auto` 与 `10K tourney_release` `/agent-generate` → `.osu`/`.osz` 导出校验、重启持久化、损坏音频恢复、移除旧版 `arrangement-profiles.json` 与 `lora_support` 断言）。
  - **GitHub Release 自动发布**：`.github/workflows/windows.yml` 在 `cargo test` 后显式 `cargo build --release` 并新增 `publish-release` 任务，推送 `v*` 标签且 Windows 构建/校验全绿后自动校验 `SHA256SUMS.txt` 与 ZIP CRC 并发布 GitHub Release。
- **验证状态**：
  - 全量 `compileall`、`node --check`、`pytest -q`（**876 passed, 1 skipped**）、Playwright Edge（**3 passed**）。
  - 本地实包 `workspace_exp/portable-build/3.0.0-local/release/ManiaLab-3.0.0-windows-x64-workbench.zip`（**124,287,409 bytes / 118.5 MiB**，SHA-256：`04aca436087ad29cd8b7e86f7ac44fca7bb91859665fc078eef24630b7b57a46`）：`verify_portable.py` **passed**、`verify_shutdown.py` **passed**、ZIP CRC & `SHA256SUMS.txt` **OK**。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree，已推送 annotated tag **`v3.0.0`** 触发 GitHub Actions 构建发布；严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议

1. 关注 GitHub Actions `windows.yml` 构建完成后在 Releases 页确认 `v3.0.0` 附件与 `SHA256SUMS.txt`。
2. 在工作台对比体验「华语放手（V32 原生）」与「赛图放手（2.0 长轨协调）」，按实打反馈决定是否微调 `tourney_release` 参数。

## 已锁定关键决策备忘（防后续模型跑偏）

- **铁律：绝不用规则/束搜索脚本整谱重写 V32 原生键型或给慢歌硬塞空气音撑高星**；默认保持 `musical_grid=False`（按歌曲真实 `division` 干净落拍）与 `hold_note_ratio ≈ 0.58` 黄金甜点。
- **API Key 安全**：仅存本机 `data_root/user_settings.json`；接口/日志/异常/`.osz` 全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #18 — `v3.0.0` Windows 便携打包、离线实包验证与 GitHub Release 自动发布（当前）
- 升级版本号至 `3.0.0`；更新 `build_provenance.py`、`package_assets.py`、`build_windows.py`、`verify_portable.py` 与 `.github/workflows/windows.yml`（新增 `publish-release` tag 发布任务）。
- 本地构建并离线验证 `ManiaLab-3.0.0-windows-x64-workbench.zip`（SHA-256 `04aca436087ad29cd8b7e86f7ac44fca7bb91859665fc078eef24630b7b57a46`），`verify_portable.py` 与 `verify_shutdown.py` 双通过，推送 `v3.0.0` 标签。

### 2. 工单 #17 — 回归 `20261226-141539` 纯净 V32 黄金基线并接通 2.0 `tourney_release` 赛图放手（`f3134f2`）
- 删除 `high_star_densifier.py` 与 `release_sculptor_cpop.py`，恢复黄金 `4.8–5.2 / LN 0.58 / musical_grid=False` 原生映射并接通 `tourney_release`。

### 3. 工单 #16 — 手术刀微雕原语扩展、`motif_link` 拍格修复与导出落线校验（`fff988a`）
- `surgical_editor.py` 新增 `release_cascade` / `anchor_counterpoint` 并修复跨小节 `motif_link` 浮点偏移落拍；`domain.py` / `export_routes.py` 完善 `musical_grid` 可选校验。

### 4. 工单 #15 — 华语声学漏音雷达补音、分小节手绘隔离与前端倍频快捷按钮（`1a4fd06`）
- `surgical_editor.py` 新增 `detect_unmapped_onsets` / `leak_fills`、单小节 `bar_sculpt` 与分小节 `beat_overrides`；前端新增 BPM `×2`/`÷2` 与华语档位胶囊。

### 5. 工单 #14 — 强化手术刀原语、`.osu` 书签与时间戳导出（`40ace54`）
- 新增 `polarize_window`、`sustain_freeze`，接通 `Bookmarks:` 与全链路防覆盖 `YYYYMMDD-HHMMSS` 时间戳，产出 `20261226-141539` 黄金基准包。
