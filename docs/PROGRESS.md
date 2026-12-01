# ManiaLab 2.0 续接进度

更新：2026-12-01。阶段 #01–#10 与 beta.1–beta.6 已完成；RC1 已发布，当前工单为阶段 #11.5，目标发布 `v0.2.0-rc.2` Workbench。不得重拉 Sayobot、启动训练或修改 `workspace_exp/lora_6_10k_kit/`。

## 当前基线

- 唯一开发目录 `D:\project\ManiaLab`；阶段 #11.5 基于 `main/40285f8`，当前单一分支 `fix/v020-rc2-timing-batch-export-ui`，对应唯一 RC2 PR（待创建）。合入 `main` 后删除本地临时分支，worktree 保持一条。
- C 盘停止线为 5 GiB；pytest、Playwright、浏览器、模型缓存、临时文件、便携构建与验证输出均放在 D 盘忽略目录。
- 阶段 #03 用户实打冠军：FullMix → v32-mini 7K → Torosu dense 10K。

## 阶段 #08A（Phase 3C-Prep）

- `zhyzx35607_review.csv` 锁定为 42 KEEP / 17 DROP。`dataset/` 为 `human_reviewed`，1,771 张；Tier 1/2/3 为 42/34/1,695，6K–10K 全覆盖且歌曲组、音频哈希、mapset 跨 Train/Val 零泄露。
- `portable_4050_kit/` 已完整组装；离线 CPU 1-step + V32-mini/LoRA 推理与 10K `.osz` 导出通过。仅做 smoke，未启动长训；数据集与套件不入库。
- 全量 pytest `2718 passed, 76 skipped, 1 warning`；Playwright `107 passed`。

## 阶段 #08.5（Workbench Beta 4）

- 单曲/批量 6K–10K 多键数、V32 CFG、Torosu、LoRA、Mapset 与批量 OSZ 工作流交付；Workbench 随包提供 V32 按需安装器。
- 真实《探故知》30 秒 CPU V32-mini 7K 推理 160.265 秒、总流程 165.244 秒、峰值 RSS 839.25 MiB；7K/10K 各 319 物件、LN 71.2% 的三谱 A/B 包 CRC 通过。
- pytest `2739 passed, 76 skipped, 1 warning`；Playwright `108 passed`。缓存、测试与构建均置于 D 盘。

## 阶段 #09A（Phase 3C-Data）

- `workspace_exp/lora_6_10k_kit/dataset_v2/` 为 42 KEEP / 17 DROP、`human_reviewed`、2,211 charts / 3,705,754,879 bytes；Tier 1/2/3 为 42/34/2,135，年份 2007–2077，6K–10K Train/Val 全覆盖且零泄露。
- Train v1/v2 六档星数（0–3 / 3–5 / 5–6 / 6–7 / 7–8 / 8+）为 729/450/136/84/60/62 → 819/513/198/165/105/97；`>6★` 205→365、`>=7★` 122→202；未重拉数据。
- `portable_4050_kit_v2/` 完全离线 CPU 1-step smoke、LoRA 导出与 10K `.osz` CRC 验证通过；验证后清掉 smoke 输出，套件保持干净，未运行整曲或长训。

## 阶段 #09.5（Workbench Beta 5）

- 交付简化的 01 导入 / 02 Timing / 03 V32-LoRA 流程、LoRA 底座核验、V32 全曲记忆点复用、减胶囊与可选漏音书签。
- 真实《探故知》用户 7K 全曲谱及 V32-mini 片段 A/B `.osz` 通过结构、媒体哈希和 ZIP CRC 校验；全曲 pill 138→30，片段 56→15。真实模型仍将输入转换为 16 kHz 单声道，不宣称保留立体声。
- pytest `2771 passed, 76 skipped, 1 warning`；Playwright `112 passed`；本机 Workbench 离线 EXE 校验通过。C/D 盘可用空间 20.11/83.00 GiB；未改训练数据。

## 阶段 #10（Workbench Beta 6）

- V32 键型 descriptors、negative descriptors、`year=2024`、默认 `CFG=1.6` 已贯穿 presets、CLI、路由与单曲/批量 UI；精确词项 `'style/LN mixed '` 保留尾随空格。版本记录实际键型风格。
- V32 单曲/批量使用 Fast Timing Only；传统 CPU 仍支持完整采音，且后端拒绝以极速结果直接传统生谱。AI 拍格清理修复同轨 LN 尾重叠；本地星级闭环最多补跑一次（`±1★` / `±25pp`），段落护栏限制为有拍格证据、轨道安全且局部星级变化 `<=0.5★`。
- 真实《探故知》201.6 秒 V32-mini 7K 推理：953.5 秒、峰值 RSS 1,384,738,816 bytes（1,320.59 MiB）；清理前后均 1,949 个物件，LN 1,876→1,863。固定 revision、`year=2024`、`CFG=1.6` 与精确 LN 标签生效。
- 全曲谱实测复用记忆点 6 段 / 158 物件 / 103 起音；29 个不安全组合被拒绝，复用不改时间/LN 且零成品冲突。四难度 A/B `.osz` CRC 通过，pill 224→220；减胶囊未移动轨道（`notes_moved=0`），最终音乐质量待用户在 osu! 实打。
- 20 秒短测 145.75 秒、峰值 RSS 1,104,220,160 bytes，整曲估算约 24分29秒；本阶段全曲实测 15分53.5秒，已记录超过 3 分钟警戒。
- 最终本地 pytest `2,839 passed, 76 skipped, 1 warning`；全量 Playwright `116 passed`。CI 浏览器用例修复了项目加载未等待导致的预设竞态，并明确覆盖传统 CPU 路径。
- 本机 workbench ZIP `ManiaLab-0.2.0-beta.6-windows-x64-workbench.zip` 为 131,476,965 bytes，SHA-256 `8cae79f03976eb11269b8f341d4538cb2ff5405d5bc9c3ab51da55ea41847c12`。离线 EXE verifier 与关停检查通过，含 V32 安装器、FFmpeg、Torosu 和 6–10K 导出；对外发布以精确 tag CI 资产为准。
- `v0.2.0-beta.6` PR #291 已合入 `main/83a603c` 并于 2026-11-30 发布 Pre-Release。

## 阶段 #11（Workbench RC 1）

- 单曲/批量默认 `timing_source=v32_auto`；V32 命令显式使用 `super_timing=true`、`resnap_events=true`、`in_context=[NONE]`、`output_type=[TIMING,MAP]`，CPU/GPU 快速循环分别关闭/开启。手动确认模式仍以 `[TIMING]` 生成；候选及 `.osu/.osz` 保留完整原生红线，未确认的 Fast Timing 不覆盖红线，自动模式不做单 BPM 二次吸附。
- 默认 12 等分、auto 键型 CFG 1.0 / 显式风格 1.5、适度减胶囊；自动锁星、记忆点和段落护栏默认关闭。所有非 FLN AI LN 经过当地红线最小放手间隔守护（`max(1/4拍,75ms)`）；空气尾裁切也按当地原生红线 1/12 格对齐。变速、短 LN 降 tap 与 FLN 豁免均有测试。
- 批量按钮列与全页布局已修复；新增 Playwright 几何零重叠门禁，覆盖 `1440×900`、`1280×800` 单曲/批量、长错误和下载状态。
- 真实《探故知》30 秒片段离线生成 7K+10K `.osz`：原生两条 150 BPM 红线（offset 377/1179ms）完整导出；每谱 264 物件 / 172 LN，同轨最小放手间隔 100ms、零违规；LN 间隔修剪 20/8 条，减胶囊 pill 30→3 / 22→0。ZIP CRC、音频 SHA-256 均通过。该输入空气尾裁切为 0 条；变速裁切由双红线专项测试覆盖。
- 纯 CPU V32 推理耗时 `1411.33s`、峰值 RSS `887,525,376 bytes`（约 846.5 MiB）；30 秒输入已远超 3 分钟警戒，不在本机 CPU 上运行整曲。真实试听和 osu! 实打仍需人工确认。
- 最新全量 pytest `2856 passed, 76 skipped, 1 warning`（297.43s）；全量 Playwright `117 passed, 0 skipped`（228.4s）。本机 Workbench 离线 EXE 验证通过；ZIP `131,474,393 bytes`，SHA-256 `ebbd367c3ca66a7289f223f8ec59bb7cbbe7524bdd8bc3d4adb42c3bd7181f98`，与 `SHA256SUMS.txt` 一致。
- `v0.2.0-rc.1` 已合入 `main/40285f8` 并发布 Pre-Release。

## 阶段 #11.5（Workbench RC 2）

- `v32_auto` 无歧义时使用 `super_timing=false`、`in_context=[NONE]`、`output_type=[TIMING,MAP]`；仅当不稳定 Fast Timing 存在覆盖率更高的 150–180 BPM 候选且首位候选近似其两倍时，保留 `timing_source=v32_auto`、由 V32 自身执行 `timer_iterations=1` 的 Super Timing 回退；报告明确标为 `single_pass_super_fallback`。显式 `v32_super` 使用 6 轮，`manual` 锁定确认拍线。未修改 RC1 后处理，原生模型红线原样保留。
- 同片段《探故知》30 秒 CPU 复测：RC1 推理 `1411.328s`；歧义回退推理 `147.156s`（`9.59×`），批次总耗时 `152.676s`，峰值 RSS `882,638,848 bytes`。V32 原生导出红线 `150 BPM @ 381ms` 与 `150 BPM @ 2781ms`；RC1 首红线 `150 BPM @ 377ms`，首 offset 相差 4ms。7K/10K 每谱 249 物件 / 179 LN，LN 最小间隙 100ms 且零违规，减胶囊 pill `25→1` / `14→0`；ZIP CRC、音频 SHA-256 通过。
- 单曲/批量 Timing 三选项、运行中的已完成歌曲及部分合集下载、精确候选导出、批次活动项并发拦截与下载按钮双视口几何回归已加入实现和测试。真实 Flask 导出浏览器 E2E 通过；全量 pytest `2867 passed, 76 skipped, 1 warning`；全量 Playwright `118 passed`；Workbench 离线 EXE 与关停验证通过。Workbench ZIP `131,479,643 bytes`，SHA-256 `c3485106b28dbc31e37e758bd977a6bfd7460c31f2cdafc3ff7037fa99ef4a93`，与 `SHA256SUMS.txt` 一致。
- 当前 C/D 盘可用空间约 `17.91/68.49 GiB`；缓存、测试、构建与真实歌曲 `.osz` 均在 D 盘忽略目录。未重拉 Sayobot、未启动训练、未改训练语料；PR Windows CI、合并、tag CI 与 RC2 Pre-Release 尚待完成。
