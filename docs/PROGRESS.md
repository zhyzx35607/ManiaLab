# ManiaLab 2.0 续接进度

更新：2026-11-30。阶段 #01–#09A 与 beta.1–beta.5 已完成；当前工单为阶段 #10，目标发布 beta.6 Workbench。不得重拉 Sayobot、启动训练或修改 `workspace_exp/lora_6_10k_kit/`。

## 当前基线

- 唯一开发目录 `D:\project\ManiaLab`；当前分支 `feat/beta6-chimera-descriptors-calibration`，单一 PR #291。完成后合入 `main` 并删除本地临时分支，worktree 保持一条。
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
- C/D 盘最后复核为 18.32/76.53 GiB。PR Windows CI、合并、beta.6 tag CI 与 GitHub Pre-Release 待完成；本轮不进入后续阶段。
