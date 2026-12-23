# ManiaLab 2.0 路线图

## 当前架构

ManiaLab 2.0 已收敛为纯 **Mapperatorinator V32 + Torosu + Workbench** 架构，服务 osu!mania 6–10K 智能制谱（以 7K / 10K 为核心）。旧版纯 CPU 采音/序列/专精引擎及旧多 profile 打包路径已完成下线清理；真实听感和 osu! 实打仍是唯一质量标准。

## 已完成里程碑

- **Phase 0–2B**：仓库瘦身与纪律落地、Torosu 10K 桥接、V32 Full/mini 自适应推理与 6–10K LoRA 训练套件。
- **`v0.2.0` 正式版**：精确 Timing 默认采纳、`type=128` 规范 LN 序列化、Demucs 防漏音、弹性多键重排、`tourney_release` v7 与 20 首批量续跑 Workbench 发布。
- **全项目架构重构（工单 #01–#04）**：
  - 工单 #01：抽出 `manialab/mania_schema.py` 单一真相源，无损拆分 `sculptural_composer.py` 与 `v32_routes.py`，修复 4 项 P0 工程缺陷与子包镜像校验。
  - 工单 #02：彻底删除旧版 CPU 采音/序列/专精引擎、遗留资产/脚本/UI 及旧 `core`/`standard`/`extended` profile（净删 44,905 行，测试速度提升 >7 倍）。
  - 工单 #03：消除构型重排前冗余 `ranked_composer` 全量改写、修复多键数次目标 `torosu_density` 污染，并产出真实歌曲 `.osz` A/B 对比包。
  - 工单 #04：前端 `static/app.js` 零构建拆分至 `static/js/`、清理旧 UI 残留、发布 workflow 支持 `prerelease` 开关并全面同步文档。

## 后续方向

- 基于真实歌曲 `.osz` A/B 实打反馈持续调优 `sculptural` 编排与 `tourney_release` 规则。
- 构建并审核 6–10K 高质量语料，开展 V32 LoRA 微调训练与节点实打对比。
- 持续保持小模块边界、零冗余依赖与单工作区开发纪律。
