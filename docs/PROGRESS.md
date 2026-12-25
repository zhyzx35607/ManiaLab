# ManiaLab 3.0 续接进度（冷启动快照）

更新：2026-12-25。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **Phase 1（工单 #07）已完成**——6 大冗余模块、冲突旧开关与旧前端已彻底瘦身（净删约 18,900 行），极简双 Tab 前端与设置抽屉骨架已落地。
- **验证状态**：`compileall` 0 错误、`node --check` 全部通过、`pytest` **840 passed / 1 skipped / 0 failed**、Playwright（Edge）**3 passed / 0 failed**、`cargo test --locked` **22 passed / 0 failed**。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree，严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。
- **本机验证环境提示**（相对仓库根目录，换设备按环境变量替换）：
  - Python：`workspace_exp/build-venv/Scripts/python.exe`（无 GPU 时走离线/Mock 测试通路）
  - Rust 工具链：隔离在 `workspace_exp/rust-env/{rustup,cargo,target}`（`stable-x86_64-pc-windows-msvc`）
  - Torosu CLI：设置 `MANIALAB_TOROSU_CLI` 指向已构建的 `torosu-cli.exe`
  - Playwright UI：`MANIALAB_TEST_BROWSER=msedge`、`MANIALAB_TEST_PYTHON` 运行 `npm run test:ui`

## 下一张待执行工单：Ticket #08（Phase 2 — 全局缓存与 5 轨语义引擎）

1. **全局内容寻址缓存 `manialab/media_cache.py`**：
   - 统一按 `audio_sha256` 写入 `data_root/media_cache/<audio_sha256>/`，跨单曲与批量抽卡永久复用：
     - `timing.json`（自动测拍 / `.osz` 红线，手动覆盖仅在编译层生效）
     - `stems/<engine>/`（5 主角声部 + 辅助 `bass` 能量包络）
     - `music_score.json`（完整逐小节/逐拍 5 轨语义乐谱，不强行压缩）
     - `v32_skeleton/<model_key>/`（V32 BF16 单次基础节奏骨架）
   - 接通 `settings_routes.py` 的真实缓存统计（曲数、字节数）与一键清理接口，并在批量列表与顶部胶囊显示真实命中状态（`已缓存` / `首次分析`）。
2. **RTX 4050 6 GB 顺序显存 5 轨分离**：
   - 主角声部：`vocals / drums(Kick+Snare+Cymbal) / piano / guitar / other`（`bass` 仅作低频能量/Drop 辅助，绝不抢键）。
   - 支持双档切换：`BS-Roformer-SW`（6 轨 FP16/ONNX 默认）+ `htdemucs_6s`（CUDA 极速回退），每阶段结束立即卸载/释放显存（峰值 ≤ 4.5 GB）。
3. **语义乐谱提取**：
   - 结合 5 轨瞬态/频段（Kick / Snare / Cymbal 分离）、人声分句/气口/前导起拍、钢琴/吉他主伴奏活跃度、段落切分与强置信重复段配对，输出结构化 `music_score.json`。
   - 无 GPU 开发/CI 环境提供短音频与 Mock 通路，确保测试全绿。
4. **验收标准**：重复导入同一首歌秒级命中缓存；离线短音频/Mock 测试全绿；真实短片段验证语义输出；同一提交更新本文件与 `docs/architecture.md` 并推送。

## 已锁定关键决策备忘（防后续模型跑偏）

- **目标硬件**：最低 **RTX 4050（6 GB VRAM）**，顺序执行及时释放显存（≤ 4.5 GB）。
- **Token 充裕 + 三阶段 Agent**：Stage 1 整曲解读立意 → Stage 2 逐段编舞与创作笔记（含逐拍手绘覆盖）→ Stage 3 `rosu-pp` + **ASCII 列网格谱面图**视觉审校自修（Ticket #10）。
- **彻底反模板**：编译器只做 6 维正交通用原语 + 物理硬护栏，禁止硬编码固定“小设计套路”（Ticket #09）。

## 最近 5 张已完成工单

### 1. 工单 #07 — Phase 1：大瘦身与极简双 Tab 前端重建（当前）
- 删除 15 个淘汰后端模块、6 个旧前端文件、`scripts/verify_chart_workspaces.py`、18 个废弃单测与 25 个旧 Playwright specs（107 文件变更，净删约 18,900 行）。
- 新增 `manialab/settings_routes.py`（API Key 仅存本机且严格脱敏）、`.osz` 仅提取音频/封面/首条红线导入、`POST /api/projects/<pid>/timing` 手动覆盖/重置、批量 `per_project_overrides` + `draw_count`（1–4 版同包）与极简双 Tab 前端。
- 全端验证：`compileall` 0 错误、`node --check` 全过、`pytest` 840 passed / 1 skipped / 0 failed、Playwright Edge 3/3 passed、`cargo test --locked` 22/22 passed。

### 2. 工单 #06 — ManiaLab 3.0 宪章、架构蓝图与跨设备交接基线（`d35ef76`）
- 重写 `AGENTS.md`、`docs/architecture.md`、`ROADMAP.md`、`docs/PROGRESS.md`，固化 3.0 边界、反模板原则、RTX 4050 目标与冷启动交接清单。

### 3. 工单 #05 — Rust + Playwright 全端验证、前端回归修复与声明收口（`a47dae7`）
- 隔离环境完成 `cargo test --locked`（22/22），修复 Ticket #02/#04 前端回归，Playwright Edge 82 passed / 1 skipped，`pytest` 1,106 passed。

### 4. 重构工单 #04 — 前端零构建模块化、CI 收口与文档同步（`f1caf02`）
- 拆分 `static/js/`，清理死脚本与旧步骤，发布 workflow 增加 `prerelease` 布尔输入。

### 5. 重构工单 #03 — 制谱管线冗余消除、密度隔离修复与真曲 A/B 包（`ef338d9`）
- `sculptural_rearrange` 跳过冗余 `ranked_composer`；修复 `retain_model_7k` 污染次目标 `torosu_density`；产出真曲 `.osz` 对比包。
