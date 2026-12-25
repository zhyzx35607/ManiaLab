# ManiaLab 路线图

## 已归档：ManiaLab 2.0（已完成于 `a47dae7`）

- **Phase 0–2B**：仓库瘦身纪律、Torosu 10K 桥接、V32 Full/mini 自适应推理与训练套件。
- **`v0.2.0`**：精确 Timing 默认采纳、`type=128` 规范 LN、Demucs 防漏音、弹性多键重排、`tourney_release` v7 与 20 首批量 Workbench。
- **架构重构工单 #01–#05**：`mania_schema.py` 单一真相源、删除旧 CPU 引擎与资产（净删 44,905 行）、消除构型前冗余改写、前端模块化、补齐 Rust (`cargo test --locked` 22/22) 与 Playwright E2E（82 passed / 1 skipped）全端验证。

---

## 已收口核心链路：ManiaLab 3.0（「音游 LN 谱面生成 Agent」）

面向最低 **RTX 4050（6 GB VRAM）**，以 **5 轨语义理解 + 全局 `audio_sha256` 缓存 + 充裕 Token 三阶段 LLM 谱师 Agent + 无模板偏见的 6–10K 原生编舞编译器** 打造可实打、有呼吸感与小设计的音游谱面生成器。

| 工单 | 阶段 | 核心交付 | 状态 |
| --- | --- | --- | --- |
| **Ticket #06** | **Phase 0：宪章与交接基线** | 重写 `AGENTS.md`、`docs/architecture.md`、`ROADMAP.md`、`docs/PROGRESS.md` | ✅ 已完成（`d35ef76`） |
| **Ticket #07** | **Phase 1：大瘦身与极简 UI 重建** | 删除 6 大淘汰模块（净删 18,280 行）；落地 `settings_routes.py`、`.osz` 仅音源+红线导入、手动 Timing、批量单曲覆盖与极简双 Tab 前端 | ✅ 已完成（`6df49ce`） |
| **Ticket #08** | **Phase 2：全局缓存与 5 轨语义引擎** | 上线 `media_cache.py`（4 层缓存）、`stem_engine.py`（5 主角 + 子进程显存释放 + 离线回退）、`semantic_score.py` 与真实缓存徽章 | ✅ 已完成（`92b75dd`） |
| **Ticket #09** | **Phase 3：通用 6–10K 原生编舞编译器** | 实现 `manialab/compiler/`：6 维正交原语、`beat_overrides` 手绘覆盖、硬护栏、`rosu-pp` 评估、`.osu` Bookmarks 与 ASCII 网格渲染器 | ✅ 已完成（`f841539`） |
| **Ticket #10** | **Phase 4：三阶段 LLM Agent 与自修闭环** | 实现 `manialab/agent/`（零依赖 OpenAI 兼容客户端、密钥脱敏、Stage 1→2→3 ASCII 视觉自审与 0-API 回退）、`agent_routes.py`、`test-llm` 与前端接通 | ✅ 已完成（`b25f15c`） |
| **Ticket #11** | **Phase 5：多曲风对比基准与 3.0 文档收口** | 生成 3 风格 6 份对比 `.osz` 基准包（验证 8.7×–21.9× 缓存提速、2.7–13.9 ms 原生编译），全端 Rust/pytest/Playwright 复核，更新 `README.md` / `ROADMAP.md` / `docs/` | ✅ 工程收口（待人类 RTX 4050 + 真曲实打） |

## 下一步人类实打与 GPU 验收清单

- 在 **RTX 4050 6 GB+** 实机安装 `BS-Roformer-SW` / `htdemucs_6s` 与 V32 依赖，核验单阶段峰值显存 ≤ 4.5 GB。
- 填入真实 OpenAI 兼容 API Key（如 DeepSeek），用多首风格迥异的真实歌曲生成 7K / 10K `.osz` 并在 osu! 内实打评测手感、放手呼吸感与小设计。

## 长期不做的事

- 不再维护 Remap 转键、A/B 测拍试听实验室、下落式预览、逐音符手动编辑器、本机 LoRA 挂载与固定大神风格模板。
- 不在编译器中硬编码具体曲风或固定“套路公式”，把创意持续留给音乐语义与 LLM 导演。
