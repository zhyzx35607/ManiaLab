# ManiaLab 路线图

## 已归档：ManiaLab 2.0（已完成于 `a47dae7`）

- **Phase 0–2B**：仓库瘦身纪律、Torosu 10K 桥接、V32 Full/mini 自适应推理与训练套件。
- **`v0.2.0`**：精确 Timing 默认采纳、`type=128` 规范 LN、Demucs 防漏音、弹性多键重排、`tourney_release` v7 与 20 首批量 Workbench。
- **架构重构工单 #01–#05**：`mania_schema.py` 单一真相源、删除旧 CPU 引擎与资产（净删 44,905 行）、消除构型前冗余改写、前端模块化、补齐 Rust (`cargo test --locked` 22/22) 与 Playwright E2E（82 passed / 1 skipped）全端验证。

---

## 进行中：ManiaLab 3.0（「音游 LN 谱面生成 Agent」）

面向最低 **RTX 4050（6 GB VRAM）**，以 **5 轨语义理解 + 全局 `audio_sha256` 缓存 + 充裕 Token 三阶段 LLM 谱师 Agent + 无模板偏见的 6–10K 原生编舞编译器** 打造可实打、有呼吸感与小设计的音游谱面生成器。

| 工单 | 阶段 | 核心交付 | 验收标准 |
| --- | --- | --- | --- |
| **Ticket #06** | **Phase 0：宪章与交接基线**（当前） | 重写 `AGENTS.md`、`docs/architecture.md`、`ROADMAP.md`、`docs/PROGRESS.md`，固化 3.0 边界、反模板原则、RTX 4050/缓存策略与跨设备交接纪律 | 文档校验通过、合入 `main`、删临时分支并推送远端 |
| **Ticket #07** | **Phase 1：大瘦身与极简 UI 重建** | 删除 6 大淘汰模块（Remap、A/B 测拍试听、下落式预览、逐音符编辑、LoRA 挂载、大神风格/冲突旧开关）及废弃测试；重建单曲制谱 + 批量抽卡（含全局默认 + 单曲独立覆盖表）+ 轻量 `<audio>` 播放条 + 设置抽屉骨架；`.osz` 仅作音源+红线包 | 后端测试与前端 Playwright 全绿，保留的 V32+Torosu 链路端到端可出 `.osz` |
| **Ticket #08** | **Phase 2：全局缓存与 5 轨语义引擎** | 上线 `data_root/media_cache/<audio_sha256>/` 4 层共享缓存（含统计/清理）；接入 5 轨分离（`BS-Roformer-SW` 默认 + `htdemucs_6s` 回退，阶段释放显存 ≤ 4.5 GB）；提取完整逐小节/逐拍 `music_score.json`（含 Kick/Snare/Cymbal 分离、人声分句气口、钢琴/吉他角色、段落与重复配对） | 重复导入同一首歌秒级命中缓存；离线短音频/Mock 测试全绿；真实短片段验证语义输出 |
| **Ticket #09** | **Phase 3：通用 6–10K 原生编舞编译器** | 实现 `manialab/compiler/`：6 个正交可组合编舞维度、关键 1–2 小节逐拍手绘覆盖、零碰撞/拍格/手部负荷硬护栏、`.osu` Bookmarks 自动标注（`< 0.5s` 单遍编译，无硬编码固定套路） | 单测覆盖物理护栏与 6 维度组合；以本地规则驱动产出真实歌曲 `.osz` 对比包供 osu! 实打 |
| **Ticket #10** | **Phase 4：三阶段 LLM Agent 与自修闭环** | 实现 `manialab/agent/`：通用 OpenAI 兼容客户端（DeepSeek 等预设 + 密钥脱敏隔离 + 0-API 回退）、Stage 1 整曲解读立意、Stage 2 逐段编舞与《创作笔记》、Stage 3 `rosu-pp` + **ASCII 列网格谱面视觉审校** 1–2 轮自修；接通批量多版抽卡与缓存秒级“再抽一版” | Mock LLM 全链路回归全绿；真实 API 驱动产出带创作笔记与 Bookmarks 的 `.osz` |
| **Ticket #11** | **Phase 5：多风格真曲实打与 4050 调优** | 用多首风格差异大的真实歌曲（高 BPM 快歌 / 抒情慢歌 / 流行）产出 7K/10K 对比包实打评测；基于手感反馈微调原语表达力、Critic 指标与 Prompt；核验 RTX 4050 峰值显存与耗时并收尾 | 人类在 osu! 实打确认听感、小设计与手部舒适度达标，文档同步收口 |

## 长期不做的事

- 不再维护 Remap 转键、A/B 测拍试听实验室、下落式预览、逐音符手动编辑器、本机 LoRA 挂载与固定大神风格模板。
- 不在编译器中硬编码具体曲风或固定“套路公式”，把创意持续留给音乐语义与 LLM 导演。
