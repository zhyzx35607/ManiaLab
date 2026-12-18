# 架构说明

ManiaLab 2.0 由本地 HTTP 服务、音频与 Timing 分析、V32 全曲分段推理与结构弧线、6–10K 编排精雕导出、引导式 2.0 前端以及 Windows 便携构建工具组成。运行时职责以产品代码为准；`workspace_exp/` 下的离线原型与实打对照包均不属于生产运行依赖。

| 层 | 核心入口 | 职责 |
| --- | --- | --- |
| 启动与 HTTP | `launcher.py`、`manialab/server.py`、`manialab/*_routes.py` | 本机服务、单曲/批量/项目 API 路由与任务协调 |
| 任务与存储 | `manialab/task_service.py`、`manialab/storage.py`、`manialab/provided_stems.py` | 任务生命周期、取消、原子保存、工程缓存与分轨来源 |
| Timing 与音频 | `manialab/timing.py`、`audio*.py`、`separation.py`、`piano.py`、`guitar.py` | 解码、起音检测、高精度 BPM/Offset 优先采纳、分轨与乐器模型适配 |
| 全曲推理与结构 | `manialab/v32_engine.py`、`v32_structure_arc.py`、`scripts/v32_section_worker.py`、`v32_vocal_fusion.py`、`v32_vocal_boost.py` | v5 Chroma+Foote 分段、闭环防倒挂测星重抽与人声/鼓组防漏音融合 |
| 6–10K 编排导出 | `manialab/v32_phrase_composer.py`、`v32_release_sculptor.py`、`v32_ergonomics.py`、`anti_capsule.py`、`torosu_bridge.py`、`domain.py` | 乐句编排、放手长条精雕、手型平衡、去胶囊、转键与 osu! `type=128` 规范导出 |
| 前端界面 | `static/` | 导入、Timing 核对、旗舰谱师卡、20 首批量视图与候选预览导出 |
| 构建与验证 | `scripts/build_windows.py`、`scripts/verify_portable.py`、`scripts/build_provenance.py`、`.github/workflows/` | Windows 便携包构建、离线 EXE 烟测、源码/资产签名与 CI |

## 音频时钟与制谱时钟

采音、分段和声部证据使用原始音频时钟；制谱量化与导出使用制谱时钟，二者通过精确偏移隔离互不篡改。自 `v0.2.0-rc.14` 起，若未手动覆盖 BPM/Offset 且分析存在高置信 `precision_suggestion` 精确候选，后端自动采用精确拍速与相位，并做倍速细分判别，防止整曲拍线漂移。

## 全曲质量防线（漏音 / 主副歌倒挂 / 密度一致）

针对长曲实打最常见的三类失衡，现有管线已内置以下结构护栏（仍需真实曲目全曲验收）：

1. **主歌/副歌与全曲难度弧线**：`v32_structure_arc.py` 通过 12 维 Chroma 自相似矩阵与多频段 Foote 检测划分 intro / verse / pre_chorus / chorus / outro，为不同段落设定递进目标曲线（开篇封顶、主歌 < 副歌 < 尾杀，平响度曲目切至平滑递增兜底）。
2. **闭环防倒挂局部重抽**：`scripts/v32_section_worker.py` 在单次加载会话内逐段测算局部星级/Strain；若发现主歌倒挂高于副歌或尾杀泄气，仅对失衡段落微调条件局部重抽并单调验收，避免每段自由漂移或首尾密度割裂。
3. **防漏音与规范导出**：`v32_vocal_fusion.py` 与 `v32_vocal_boost.py` 利用分轨人声与起音证据做安全补洞并避开活跃长条句内；`v32_charts.py` 防止负时间吸拍；`domain.py` 规范输出 `type=128` 完整 `HitSample`，消除客户端物件/滑条统计错位。

## 后续 7K 键型演进方向（Option B 待接轨）

目前已在 `workspace_exp/` 完成两套 30 秒 7K 原型 `.osz` 验证，后续合入正式引擎（Option B）时将沿以下规律落地：

- **高难撑星向（Ranked-Peak，参考《云歌行 v5》）**：采用 `4-3` 分手大柱、全轨 `1/8` 斜波、`{0,3,5} mod 7` 轮换编织、平行 Dump 接重音 Slam，保持零 `<1/4b` / `<1/2b` 畸形小叠同时兼顾钢琴与鼓组高覆盖。
- **华语流行放手向（Legato-Sync，参考《童话镇 v9》）**：严格对齐真实和弦换根正拍与声部起音，清除空半拍虚音与零碎 `0.5b` 断条，保留真过门纯米过渡并以 `1.0b–4.0b` 连绵丝带与非对称大柱实现高粘合尾判体验。

## 构建身份与验收原则

`scripts/build_windows.py` 按 profile 打包资源并生成 `release-manifest.json` 校验快照。`pytest`、Playwright 与便携包离线 EXE 烟测只能证明工程链路完整，真实制谱质量最终以 osu! 实打手感和听感为唯一标准。
