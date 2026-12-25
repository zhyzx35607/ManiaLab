# ManiaLab 3.0 架构说明

## 当前仓库代码现状（Ticket #11 工程收口基线）

ManiaLab 3.0 **Phase 0–5（工单 #06–#11）工程代码与文档已全部落地**：
- Phase 1 已删除 15 个淘汰后端模块、6 个旧前端文件与废弃脚本，落地 `manialab/settings_routes.py`（API Key 仅存本机且脱敏）、`.osz` 仅音源/封面/红线导入、手动 Timing、`per_project_overrides` + `draw_count`（1–4 版同包）与极简双 Tab 前端。
- Phase 2 已落地 `media_cache.py`（4 层 `audio_sha256` 缓存）、`stem_engine.py` + `scripts/separate_5stems_worker.py`、`semantic_score.py` 与缓存徽章。
- Phase 3 已落地 `manialab/compiler/` 子包（6 维正交契约、硬护栏、`rosu-pp` 评估、顶→下 ASCII 列网格谱面图、原生 6–10K 单遍编译器与无模板自适应蓝图）。
- Phase 4 已落地：
  - `manialab/agent/`：`llm_client.py`（标准库零依赖 OpenAI 兼容 JSON 客户端 + `scrub_secret` 脱敏）、`analyst.py`（Stage 1 整曲立意）、`choreographer.py`（Stage 2 分块逐拍 6 维编舞与《谱师创作笔记》）、`critic.py`（Stage 3 `rosu-pp` + ASCII 网格视觉自审与 1–2 轮自修）、`pipeline.py`（串接 4 层缓存与 0-API 自动回退）。
  - `manialab/agent_routes.py`：`POST /api/projects/<pid>/agent-generate`、`POST /api/batch/agent-generate` 与 `candidate_routes.py` 断点续跑兼容；`settings_routes.py` 新增 `POST /api/settings/test-llm`。
  - 极简双 Tab 前端已直连 Agent 管线，支持「测试连接」、Agent 模式胶囊、折叠式 ASCII 审谱图预览与实时缓存计数刷新。
- Phase 5 已完成多曲风对比 `.osz` 基准测试（冷/热缓存提速 8.7×–21.9×，编译 2.7–13.9 ms）与 Rust / pytest / Playwright 全端基线核验；真实 RTX 4050 神经分轨峰值显存与真实歌曲 osu! 实打评测待人类实机完成。

## ManiaLab 3.0 目标架构（Ticket #07 – #11 逐步落地）

ManiaLab 3.0 是面向 **RTX 4050（6 GB VRAM）+** 的**「音游 LN 谱面生成 Agent」**，核心流水线彻底收束为六层：

```text
音频 / (.osz 音源包: 仅音频+封面+BPM/Offset)
  │
  ▼  1. 全局内容寻址缓存层 data_root/media_cache/<audio_sha256>/
  ├─ timing.json          （静默测拍或 .osz 提取的红线，支持手动覆盖）
  ├─ stems/<engine>/      （5 主角声部 + 辅助 bass 能量包络）
  ├─ music_score.json     （完整逐小节/逐拍 5 轨语义乐谱，不强行压缩）
  └─ v32_skeleton/        （V32 BF16 单次推理的基础节奏骨架）
  │
  ▼  2. 三阶段深度协作 LLM 谱师 Agent（充裕 Token，支持 0-API 本地回退）
  ├─ Stage 1 Analyst      （整曲解读、流派/BPM体感、情绪弧线与立意）
  ├─ Stage 2 Choreographer（逐段读取拍级事件与前段手部状态，自由创作小设计 + 《谱师创作笔记》）
  └─ Stage 3 Critic       （结合 rosu-pp 体检 + ASCII 列网格谱面图审校，1–2 轮快速蓝图自修）
  │
  ▼  3. 通用 6–10K 原生编舞编译器（< 0.5s，零模板偏见，单一真相源）
  │     6 个正交可组合维度 + 关键 1–2 小节逐拍手绘覆盖 + 物理/人体工学硬护栏 + .osu Bookmarks
  │
  ▼  4. 导出与极简双栏 Workbench 前端
        单曲 .osz / 批量多曲与单曲多版对照包 + 轻量 <audio> 播放条 + 创作笔记时间戳跳转
```

### 层 1：导入与全局内容寻址缓存层（`manialab/media_cache.py`，Ticket #08）

- 统一按输入音频原始字节的 **`audio_sha256`** 建目录：`data_root/media_cache/<audio_sha256>/`，跨所有项目与批量抽卡任务永久复用，解决重复抽卡反复重分析的痛点。
- `.osz` 导入**仅提取音频、封面与精准红线（BPM/Offset/Meter）**，不解析/不保留任何音符转键逻辑。
- 4 层缓存均带版本戳（`schema_version` / 模型身份 / 引擎参数），避免升级后读到脏缓存：
  1. `timing.json`：自动测拍结果 + 红线置信度（手动覆盖时仅在编译层生效，不破坏原始自动结果）。
  2. `stems/<engine>/`：分轨 WAV 与能量/瞬态特征。
  3. `music_score.json`：完整逐小节/逐拍 5 轨语义乐谱。
  4. `v32_skeleton/<model_key>/`：V32 单次基础节奏骨架输出。
- 同步提供缓存统计（已缓存曲数、磁盘占用）与一键清理接口，暴露在前端设置抽屉。

### 层 2：RTX 4050 6 GB 顺序显存模型栈（Ticket #08）

单阶段顺序运行并在阶段切换时立即卸载模型、释放显存（`empty_cache()`），保证单步峰值 **≤ 4.5 GB**：
- **5 轨分离引擎**（主角声部为 `vocals / drums(Kick+Snare+Cymbal) / piano / guitar / other`；`bass` 仅作低频能量/Drop 辅助，绝不参与抢键）：
  - **默认高质档**：`BS-Roformer-SW`（6 轨 FP16 / ONNX 分块推理，优先保证钢琴与吉他分离干净）。
  - **极速回退档**：`htdemucs_6s`（CUDA，复用并升级 `manialab/stems.py` 既有定义）。
- **节奏骨架引擎**：`Mapperatorinator V32`（CUDA BF16，`batch=1`），仅负责提取可靠节奏/人声延续骨架，不再承担玄学 CFG 风格抽盲盒。
- **语义乐谱提取**：结合 5 轨瞬态/频段（Kick / Snare / Cymbal 分离）、人声分句/气口/前导起拍、钢琴/吉他主伴奏活跃度、段落切分与强置信重复段配对，输出结构化的 `music_score.json`。
- 无 GPU 开发/CI 环境自动走短音频/Mock 离线通路，保证测试快速稳定。

### 层 3：充裕 Token 三阶段 LLM 谱师 Agent（`manialab/agent/`，Ticket #10）

- `llm_client.py`：通用 OpenAI 兼容 HTTP 客户端（`Base URL` / `API Key` / `Model`），内置 DeepSeek、SiliconFlow、OpenRouter、Ollama 快捷模板与连通性测试；API Key 仅存 `.gitignore` 本地用户配置，接口返回脱敏。
- `analyst.py`（Stage 1 — 整曲解读与立意）：吃进完整逐小节/逐拍 `music_score.json`、目标键数、目标星数与用户可选要求，自主判断流派、BPM 体感、情绪弧线、高潮位置与全曲编舞立意。
- `choreographer.py`（Stage 2 — 逐段编舞与小设计）：逐段读取拍级 5 轨事件、前一段落收尾手部状态与全曲重复关系，使用通用编舞 DSL（含关键 1–2 小节逐拍手绘覆盖权限）自由构思小设计，同时生成带时间戳的《谱师创作笔记》。
- `critic.py`（Stage 3 — 实打视角自检 + ASCII 谱面视觉审校）：对编译器产出的谱面计算 `rosu-pp` 星数、NPS 曲线、左右手负荷、并发长条与放手质量，并将**关键转折与高潮小节渲染为 ASCII 列网格谱面图**回传 LLM Critic，像在 osu! 编辑器里直观审谱，执行 1–2 轮快速蓝图打磨（绝不重跑分轨和 V32）。
- `rule_fallback.py`：未配置 API Key 或接口异常时自动无缝降级为本地规则导演，确保软件开箱可用。

### 层 4：通用 6–10K 原生编舞编译器（`manialab/compiler/`，Ticket #09）

彻底抛弃固定小设计套路与“7K 先写完再被后处理洗掉”的旧管线，直接在**最终目标键数（6–10K）**上单遍确定性编译（目标耗时 `< 0.5s`）。提供 **6 个正交可组合维度**：
1. **声部层路由**：决定每段各键区/极性分别承载 `vocals` / `drums(Kick/Snare/Cymbal)` / `piano` / `guitar` / `other` 中的哪几层。
2. **键位空间拓扑与几何**：活跃列子集、极性分配、对称/偏置/阶梯/交互/锚定等纯几何映射规则。
3. **尾端与放手语法**：点按、连音延长、齐放、交错释放、气口收束、长短对比等连续可控的时值策略。
4. **密度与张力呼吸**：按小节/拍控制押数映射、副旋律准入阈值、留白与爆发斜率。
5. **最终键数原生 Motif 记忆与变形**：在目标键数上对指定小节区间做复用、镜像、平移、密度递增/递减或极性翻转。
6. **关键拍手绘覆盖**：允许 Stage 2 / Stage 3 对关键 1–2 小节直接下发逐拍网格事件，表达任何 DSL 难以概括的灵光一闪设计。

**不可违背的物理/人体工学硬护栏**：零同列重叠、严格拍格对齐（允许显式微偏移但拒绝漂移）、单手最大并发与跨度保护、无不可打死锁、自动生成 `.osu` Bookmarks 书签标注所有段落与创作设计点。

### 层 5：极简双栏 Workbench 前端（Ticket #07 打底，Ticket #10 接通 Agent）

- **顶部栏**：品牌标题、运行状态胶囊（GPU / 分轨引擎 / 已缓存曲数）与「设置」抽屉（OpenAI 兼容 API、模型切换、分轨档位、全局缓存清理）。
- **Tab 1 — 单曲制谱**：拖入音频或 `.osz` 音源包 → 选键数（6–10K 多选）、目标星数、风格偏好（默认 AI 自适应自由发挥）、一句话要求、折叠的手动 BPM/Offset → 实时进度、轻量 `<audio>` 播放条、点击时间戳跳转的《谱师创作笔记》、下载 `.osz`、命中缓存秒级「换个思路再抽一版」。
- **Tab 2 — 批量抽卡出包**：支持两种模式合一（多首各出一版 / 单曲连抽多版同包对比），提供**全局默认 + 单曲独立覆盖表**（应对高 BPM 快歌与抒情慢歌混排），显示每首缓存命中状态（`已缓存 / 首次分析`）及单首秒级重抽。

### 层 6：关键架构不变量

1. **音频时钟与制谱时钟分离**：分轨、语义乐谱与能量包络始终使用原始音频时钟；谱面量化与导出使用制谱时钟，通过显式偏移隔离。
2. **原生目标键数单遍编译**：一切乐句复用、极性几何与小设计均在最终目标键数（6–10K）上一次落地，禁止后置全局洗键覆盖。
3. **全局内容哈希去重**：重计算只由 `audio_sha256`（加模型/规则版本）驱动，不绑定项目 UUID。
4. **反模板化**：编译器绝不内置歌曲/套路偏见，艺术判断收敛在 LLM Agent 蓝图与用户提示词层。
5. **API Key 与隐私隔离**：密钥只存本机 `.gitignore` 配置，绝不进 Git、日志、响应明文或 `.osz`。
6. **低摩擦 Windows 部署**：优先复用纯 Python + 既有 `torosu-cli` 预编译二进制/隔离工具链，避免引入脆弱的本机 C++ 编译依赖。
