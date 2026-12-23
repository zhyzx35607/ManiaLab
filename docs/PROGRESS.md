# ManiaLab 2.0 续接进度

更新：2026-12-23。基于 `v0.2.0` 的重构工单 #01–#04 已合入并推送至 `origin/main`（`761981b`）；工单 #05 补齐 Rust + Playwright 全端验证并修复工单 #04 的前端回归。严禁提交 `workspace_exp/`、参考谱/音频或模型权重。

## 当前基线

- 唯一开发目录：当前仓库根目录（单 worktree，不绑定固定盘符），仅保留 `main` 分支。
- 架构：纯 **V32 + Torosu + Workbench**；`manialab/mania_schema.py` 单一真相源，`manialab/sculptural/` 与 `manialab/v32/` 子包化，前端零构建拆分至 `static/js/`。
- 真实歌曲 A/B 对比包（`workspace_exp/refactor_ticket03_ab_compare/`）已由用户确认无差异。

## 最近 5 张工单

### 1. 工单 #05 — Rust + Playwright 全端验证、前端回归修复与声明收口（当前）
- 隔离环境（`workspace_exp/rust-env`）完成 `engines/torosu_cli` `cargo test --locked`（15 单元 + 7 集成全通过）。
- Playwright（本机 Edge）抓出并修复工单 #02/#04 遗留前端回归：`static/app.js` 启动空引用崩溃、`numbers` 残余旧 ID、未保护的 `renderReview()`、预设回弹、`remap` 路由守卫，`static/js/batch-ui.js` 旧 DOM 判空，以及 `static/js/chart-canvas.js` 补回 `inspectNote()`。
- 清理 `tests/browser/` 废弃夹具/spec（`fixture_server.py` stub `prepare_vocal_boost` 消除离线 Demucs 下载、`batch-export` 网格对齐、`separation_identity` 真实哈希），并同步 `engines/torosu_cli/UPSTREAM.md` 与 `THIRD_PARTY_NOTICES.md`（去 D 盘硬编码、对齐 Torosu commit、移除 Basic Pitch 声明）。

### 2. 重构工单 #04 — 前端零构建模块化、CI 收口与文档同步（`f1caf02`）
- 移除 `static/index.html` 与 `static/app.js` 中遗留旧 CPU 面板与死引用，按职责拆分出 `static/js/{core,timing-ui,chart-canvas,batch-ui}.js`。
- 移除死脚本 `scripts/collect_release_validation.py` 及 `.github/workflows/windows.yml` 对应旧步骤；`.github/workflows/publish-workbench-release.yml` 增加 `prerelease` 布尔输入（默认 `false`）。
- 同步 `README.md`、`ROADMAP.md`、`docs/{architecture,development,PROGRESS}.md`、`scripts/README.md`。

### 3. 重构工单 #03 — 制谱管线冗余消除、密度隔离修复与真曲 A/B 包（`ef338d9`）
- `sculptural_rearrange` 模式跳过多余的前置 `ranked_composer` 改写；修复 `retain_model_7k` 污染多键数次目标 `torosu_density` 的缺陷；产出两首真曲 8 组 `.osz` A/B 对比包。

### 4. 重构工单 #02 — 彻底移除旧 CPU 引擎、资产、脚本、UI 与旧 profile（`b6e6621`）
- 删除 44 个旧 `manialab/` 模块、5 个旧资产、27 个旧脚本、8 个旧 JS、4 份旧研究协议文档、102 个旧测试文件及 `extended-release.yml`（净删 44,905 行，测试耗时降至 ~65s）。

### 5. 重构工单 #01 — 核心模块化、单一真相源与 P0 止血（`a4bc549`）
- 新增 `manialab/mania_schema.py`；拆分 `sculptural_composer.py` 与 `v32_routes.py`；修复 2 个失败回归、训练 commit pin 分叉（同步 `98c71eaf`）、批量淘汰顺序 Bug 及 `torosu-cli` 缺失降级。
