# ManiaLab 2.0 续接进度

更新：2026-12-18。当前版本 `v0.2.0-rc.14` Workbench（精确 Timing 默认采纳 + osu!mania `type=128` LN 规范序列化 + Worker 负时间越界拦截 + 仓库与文档整理）。严禁修改或提交 `workspace_exp/` 实验目录、参考谱/音频或预训练模型权重。

## 当前基线

- 唯一开发目录：`D:\project\ManiaLab`（单 worktree），分支围绕 `main` 合入并清理临时分支。
- C 盘留足安全空间，构建、缓存、测试与离线原型全放在 D 盘忽略目录；`workspace_exp/` 中的《云歌行 v5》与《童话镇 v9》7K 验证包待用户确认全曲验收与额度后另开 Option B 工单合入引擎。

## 阶段 #17.1（Workbench RC 10 热修）

- 修复便携包 `ManiaLab.exe` 运行独立 V32 分段 Worker 时缺模块的打包问题：将 `manialab/*.py` 与 `vendor/mapperatorinator/{__init__.py,event.py,template.osu}` 完整镜像打入 `_internal/worker_src/`。
- 在 `scripts/build_windows.py` 与 `scripts/verify_portable.py` 永久加入 `_internal/worker_src` 哈希校验与独立无源码仓子进程导入验收，并在 `v32_process.py` 退出码非零时附带日志根因。

## 阶段 #17.2（Workbench RC 11 热修）

- 对齐 `V32Engine.generate_sections()` 与 `V32Engine.generate()` 返回契约（补齐 `fast_decoder_loop_active` 与条件元数据），修复 `v32_routes.py` 存盘字段缺失风险并补齐秒级日志时间戳。

## 阶段 #17.3（Workbench RC 12 热修）

- 解除 `v32_routes.py` 对 `enforce_minimum_ln_gap` 跨桶修复的一票否决，合法候选直接保存；新增 `_resolve_lane_overlaps_on_grid` 保底拍格排重修复。

## 阶段 #18（Workbench RC 13 段落难度闭环与人声长条修复）

- 升级 `v32_structure_arc.py` 为 v5 12 维 Chroma 自相似 + 多频段 Foote 段落与重复副歌引擎，配合连续标准档难度曲线与 `scripts/v32_section_worker.py` 内闭环防倒挂局部重抽。
- 启用重复副歌安全镜像呼应，修复 `trim_air_ln_tails` 与 `vocal_gap_fill` 对活跃人声长条的干扰，谱师默认 `CFG` 下调至 `1.3`。

## 阶段 #19（Workbench RC 14 精确 Timing 默认与导出规范化）

- **精确 Timing 默认化**（`manialab/timing.py`、`manialab/server.py`、`static/app.js`）：未手动覆写 BPM/Offset 时自动选用高置信 `precision_suggestion` 精确时钟，并新增倍速细分判别消除整曲拍线漂移。
- **LN `type=128` 序列化与 Worker 越界防护**（`manialab/domain.py`、`manialab/v32_charts.py`、`scripts/v32_section_worker.py`）：修正历史 `type=129` 与缺失 HitSample 字段导致的滑条/物件数统计偏差，拍格吸附前拦截负时间与越界音符。
- **工程整理与发版**：更新 `docs/architecture.md` 与 `docs/PROGRESS.md`，移除根目录游离缓存，完成回归校验、D 盘本地 Workbench 便携包离线实测与 GitHub Pre-Release `v0.2.0-rc.14` 发布。
