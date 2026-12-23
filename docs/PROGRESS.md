# ManiaLab 2.0 续接进度

更新：2026-12-23。分支 `refactor/ticket-01-core-modularization`（基于 `v0.2.0`）：完成重构工单 #01（核心模块化 + P0 缺陷修复 + 子包打包兼容）。严禁提交 `workspace_exp/` 实验目录、参考谱/音频或预训练模型权重。

## 当前基线

- 唯一开发目录：当前仓库根目录（单 worktree，不绑定固定盘符），特性分支 `refactor/ticket-01-core-modularization`。
- 实测推荐批量参数（9 首真曲验证）：`ln_focus`（精致 LN）+ `5.5★` + `ranked_composer`（分段动态起伏）+ `LN 55%` + 默认平衡谱师 + 防漏音 `+0.4` + Demucs 分离重混与双路补洞 + `保持原密度` + `保留原 LN` + `CFG 1.5` + `混合 LN`。
- 历史 `git stash` 条目原样保留；本工单保持出谱算法与 `v0.2.0` 严格行为等价，旧 CPU 引擎下线、生谱管线瘦身及前端拆分解耦留待后续工单。

## 最近 5 张工单

### 1. 重构工单 #01 — 核心模块化、P0 止血与子包打包兼容（当前分支）
- 抽出单一真相源 `manialab/mania_schema.py`（6–10K 手型分区、编排模式白名单与红线解析），消除 4–5 处重复定义。
- 无损拆分 `manialab/sculptural_composer.py`（5,536 行 → `manialab/sculptural/` 7 个无环子模块 + 17 行门面）与 `manialab/v32_routes.py`（3,109 行 → `manialab/v32/` 3 个子模块 + 薄路由壳，合并多键数物化重复逻辑）。
- 升级 `scripts/build_provenance.py` 与 `scripts/replay_frozen_generation.py` 递归收集 `manialab/**/*.py`，支持子包镜像到 `_internal/worker_src/`。
- 修复 4 项 P0 工程缺陷：2 个 `test_v32_worker_packaging.py` 回归失败、训练套件 Mapperatorinator commit pin 同步至 `98c71eaf`、批量历史淘汰改为按 `created_at` 排序、构型重排模式在缺失 `torosu-cli` 时优雅降级为纯 Python `pill_count`。

### 2. `v0.2.0-rc.24` → `v0.2.0` — 批量模式白名单热修与正式版发布（`58a3944` → `v0.2.0`）
- 修复 `manialab/candidate_routes.py` 遗漏 `"tourney_release"` 导致批量生成报 `pattern_composer_mode` 非法的问题，并发布 GitHub 正式版 `v0.2.0`。

### 3. `v0.2.0-rc.23` — 赛图放手协调 `tourney_release` v7（`264c78f`）
- 新增 `tourney_release` v7（`赛图放手协调 · 全曲融合（2–4★）`），兼顾长轨锁指、句间断条与双手均衡。

### 4. `v0.2.0-rc.22` — 严格红线网格吸附修复（`b7e41a6`）
- 将弹性长条尾端严格吸附至本地红线网格（误差 `<= 0.501ms`）。

### 5. `v0.2.0-rc.21` — 弹性粗犷 6K–10K 多键重排与兜底回退（`97666e6`）
- 落地 `v2_bold_multikey` 弹性 6K–10K 重排与 `_run_sculptural_rearrange_with_fallback()` 外科级放手回退。
