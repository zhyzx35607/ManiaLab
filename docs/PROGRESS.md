# ManiaLab 2.0 续接进度

更新：2026-12-21。当前正式版本 **`v0.2.0`**（Workbench Windows x64 正式版发布）。严禁提交 `workspace_exp/` 实验目录、参考谱/音频或预训练模型权重。

## 当前基线

- 唯一开发目录：`D:\project\ManiaLab`（单 worktree），主分支 `main`，已清理已合入的本地临时分支 `feat/v020-rc16-generate-panel-redesign` 与 `feat/v020-rc21-simplify-generate-panel`。
- 实测推荐批量参数（9 首真曲验证）：`ln_focus`（精致 LN）+ `5.5★` + `ranked_composer`（分段动态起伏）+ `LN 55%` + 默认平衡谱师 + 防漏音 `+0.4` + Demucs 分离重混与双路补洞 + `保持原密度` + `保留原 LN` + `CFG 1.5` + `混合 LN`。
- 历史 `git stash` 条目（含 UI 简化草稿 `wip-rc21-simplify-generate-panel`）均原样保留；后续计划与用户讨论“小设计”与 10K 公式做谱思路。

## 最近 5 张工单

### 1. `v0.2.0-rc.20` — 修复上游 CFG 反转并自动刷新受管源码（`5401da5`）
- 将受管 Mapperatorinator 升级至 `98c71eafdc13cd30968ea4523009f36d0d2e4d59`（修复 upstream CFG 反转 bug `6e75eaee`），并加入 `ensure_managed_source_current()` 确保运行环境自动同步。

### 2. `v0.2.0-rc.21` — 弹性粗犷 6K–10K 多键重排与兜底回退（`97666e6`）
- 在 `manialab/sculptural_composer.py` 落地 `v2_bold_multikey` 弹性 6K–10K 重排，并在 `manialab/v32_routes.py` 引入 `_run_sculptural_rearrange_with_fallback()` 外科级放手回退。

### 3. `v0.2.0-rc.22` — 严格红线网格吸附修复（`b7e41a6`）
- 修复 `breathe_elastic_end()` 可能产出 `12.7222ms` 未落拍端点的崩溃，将弹性长条尾端严格吸附至本地红线网格（误差 `<= 0.501ms`）。

### 4. `v0.2.0-rc.23` — 赛图放手协调 `tourney_release` v7（`264c78f`）
- 参考《玫瑰花的葬礼》等放手协调赛图，新增 `tourney_release` v7（`赛图放手协调 · 全曲融合（2–4★）`）：4.0–6.0b（高潮 6.5b）长轨锁指搭配 0.5–1.0b 点放、不缩短 `>=1.75b` 母谱长条、仅补 `+1` 纯 LN 和声（`added_TAP=0`）、句间 `>=1.35b` 呼吸断条与双手严格均衡（`1H_ch <= 0.5%`、`mj=0`）。

### 5. `v0.2.0-rc.24` → `v0.2.0` — 批量模式白名单热修与正式版发布（`58a3944` → `v0.2.0`）
- 修复 `manialab/candidate_routes.py` 遗漏 `"tourney_release"` 导致批量生成报 `pattern_composer_mode` 非法的问题，并补充回归测试 `test_batch_v32_accepts_tourney_release_mode`。
- 经用户 9 首真曲批量实测满意后，将版本升至正式版 `0.2.0`，更新 `README.md`、`docs/quick-start.md`、`docs/architecture.md` 与本文件，清理已合入分支与临时构建缓存，构建离线验证后发布 GitHub 正式版 **`v0.2.0`**（非 prerelease，`Latest`）。
