# ManiaLab 3.0 架构说明

## 当前仓库代码现状（Ticket #17 纯净 V32 黄金基线 + 2.0 赛图放手 v7 + 手术刀 Agent）

ManiaLab 3.0 **工单 #06–#17 已全部落地**：
- **核心架构原则（Ticket #13 / #14 / #17 锁定）**：下限锁死 **≥ ManiaLab 2.0 满血旗舰版 `v32`（`Mapperatorinator-v32-74f2258`）**，**严禁用任何后置规则/束搜索脚本整谱重写 V32 原生键型或往慢歌里硬塞空气音撑星**，也严禁传 `hold_note_ratio=None` 跌入 80% 纯米先验。
- **双轨生成管线**：
  - **主路径（本地 GPU / V32 就绪）**：`agent/pipeline.py` 默认优先选用旗舰 `v32`（仅未装 `v32` 时回退 `v32-mini`），完整调用 2.0 `manialab/v32/pipeline.py`（Demucs 人声凸显、`generate_sections` 分段神经推理、双路人声补洞、漏音抢救、空气 LN 尾端裁切、最小放手间隔、Ranked 乐句精修、Torosu/Sculptural 6–10K 与 Layer 4 全局缓存）。
  - **LLM 手术刀精修**：
    1. 前置（可选）：`surgical_director.plan_v32_section_arc` 生成限幅 `section_arc_overrides` 注入 `v32/pipeline.py`（`ab_compare` 模式严格隔离）。
    2. 后置：`compiler/surgical_editor.py` 执行非破坏性局部微雕（`motif_links` / `leak_fills` 声学漏音补齐 / `phrase_tail_extensions` / `bar_sculpts`（含 `horizontal_mirror`、`accent_downbeats`、`breath_cutout`、`polarize_window`、`sustain_freeze`、`release_cascade`、`anchor_counterpoint`）/ ≤ 12 小节分小节 `beat_overrides`），所有新改端点严格吸附歌曲主拍格，经 `validate_surgical_floor` 安全下限校验后将 `edit_timestamps_ms` 写入 `surgical_bookmarks` 并透传至 `.osu` `[Editor] Bookmarks:`。
  - **华语黄金原生条件与 2.0 经典「赛图放手 v7」（Ticket #17）**：
    - `agent/cpop_profile.py` 默认对齐经实打验证的 `20261226-141539` 黄金参数（慢中速华语 `difficulty = 4.8..5.2`、`hold_note_ratio = 0.58`、`cfg_scale = 1.0`、`timeshift_bias = 0.4`、`musical_grid = False` 干净 `division=4` 落拍，零假 `1/12` 碎拍）。
    - 单曲与批量风格方向一等公民提供 **`tourney_release`（赛图放手 · 2.0 长轨协调）**（提示词写“赛图/赛图放手”亦自动触发），直通 `sculptural/tourney_release.py`（忠实 V32 采音与句间断条，`3.5–6` 拍长轨锁指搭配 `0.5–1` 拍短条齐放门，零假米音，6–10K 双手均衡，且与原生模式共享同一份 V32 骨架缓存）。
  - **主拍格与可选乐理拍格校验**：默认按歌曲 `division`（四拍子 `division=4`）严丝合缝落拍；`timing.py` / `domain.py` / `export_routes.py` 同时保留显式 `musical_grid` 可选校验能力。
  - **防覆盖时间戳导出**：`export_routes.py` 每次单曲/多难度/批量导出统一生成 `YYYYMMDD-HHMMSS` 时间戳，写入 `Title`/`TitleUnicode`、`.osu` 文件名与 `.osz`/`.zip` 下载名（长标题仅截断前缀保留时间戳）；`static/js/core.js` 的 `downloadBlob` 解析 `Content-Disposition` 保留服务端时间戳文件名。
  - **三种出谱模式**：`v32_agent`（默认）、`v32_pure`（2.0 旗舰直出）、`ab_compare`（单次 GPU 推理同包产出直出 + 精修双难度 A/B 对比）。
  - **离线/无 GPU 回退**：无本地 V32 运行时（如 CI）自动走 `compiler/compiler.py` 动力学编舞器，保障测试快速稳定。
- **全局缓存 / 5 轨 / UI**：`media_cache.py` 4 层共享缓存、`stem_engine.py`（优先 CUDA `hdemucs_4s`）、`semantic_score.py`（单段 ≤ 16 小节）、`launcher.py` 自动探测本地 `torosu-cli.exe`、高信息密度宽屏 Studio 双 Tab UI（`1520px`，轮询不破坏 `<details>`、10 项 KPI 桌面 5×2 网格、段落 NPS 柱图、导演报告与手术刀保留率）。
- **批量持久化恢复与 KPI 水合（Ticket #19）**：`task_service.py` 持久化 `agent-generation` 批次的多版 `candidate_ids` 与 `bpm`/`offset` 并将其纳入 `_has_batch_results`；`candidate_routes.py` 在 `GET /api/batch/jobs` 及 `/api/batch/jobs/<id>` 经只读 `_hydrate_batch_job` 水合 `counts`、`batch_settings`、项目元信息与每首谱面 KPI 摘要（`keys`/`stars`/`total_notes`/`ln_ratio`/`agent_mode`/`applied_count`/`leaks_filled`/`variant_count`）。前端启动自动拉取历史批次并恢复/续接轮询，支持「历史批次」下拉切换、`sessionStorage` 记忆当前 Tab 与单曲项目，以及批量默认星数留空自动；`LLMConfig.timeout_seconds` 默认升至 `180.0s`。
- **非破坏性 5 轨声学边界体检（Ticket #20）**：`manialab/acoustic_audit.py` 直接扫描缓存的 5 轨 RMS 包络，严禁因缺少瞬态误删乐句内部音符（尊重 Dump/细分/弱音伴奏），仅确定性修复 `outro_dead_air` / `intro_dead_air` 静音硬写、`dead_air_tail` 拖尾及 V32 `seam_dropout` 切片缝吞拍，并上报 `true_silence_notes` 与 `phrase_entry_leaks` 供 LLM 裁决；`ascii_render.py` 支持逐拍 5 轨 `0–9` 能量侧栏与审计标记，`surgical_editor.py` 修复 `beat_events` 中 `vocals` 漏音检测盲区并新增 `delete_notes` / `trim_tails`。
- **本地 Ranked 谱面美学图谱（Ticket #21）**：`manialab/ranked_atlas.py` 严格只读扫描本地 `osu!\Songs`（`Mode: 3`、`6–10K`、`BeatmapSetID > 0`、排除 AI 谱），精选 4 小节高光人类 ASCII 切片持久化至 `data_root/ranked_atlas.json`，经 `retrieve_ranked_exemplars` 按 `(keys, bpm(含半/倍频), nps, ln_ratio, role)` 提供 Few-Shot 参考（曲包去重，不抄谱）；`settings_routes.py` 与设置抽屉提供一键索引接口 `POST /api/settings/ranked-atlas/build`。
- **分段全可见 Ranked 级重构 Agent（Ticket #22）**：`surgical_editor.py` 新增 rhythm-locked 2D ASCII `phrase_resculpts`（`2–8` 小节）与窗口级静音/人体工学护栏（允许有声高潮 `allow_dump`），`ascii_render.py` 新增 `zero_based_beats=True` 精确坐标；`surgical_director.py` 在 Stage 0 声学边界修补后按段（≤ 12 小节，最多 8 段，单段故障隔离）注入 100% 段落 ASCII、5 轨能量侧栏与 2 段本地 Ranked 范例，Stage 3 以 Before/After 并排视觉审谱支持 `revert_window_bars` 只进不退精准回退。
- **高星 7K 声学驱动雕塑几何原语（Ticket #35）**：`high_diff_elevator.py` 扩展 `hf_flux` 声学雷达、次小节全轨留白口袋保护、局部 1–2 小节对称地标（`mirror_landmarks`）、四象限起尾几何（`flat`/`fan`/`convergent`/`wave_pillar`）与和弦米面混搭轮换；`surgical_editor.py` 新增 `fan_release`、`convergent_release`、`hybrid_texture`、`mirror_landmark` 4 个正交 `bar_sculpts` 及 `allow_mirror_landmark`；`ranked_atlas.py` 新增对应 6 个雕塑检索标签。
- **「锁采音、换骨架」段落级雕塑排键编舞器（Ticket #36）**：新增 `manialab/compiler/sculpted_choreographer.py`，将「轴 1：V32 + 5 轨采音时间戳/强弱/呼吸口」与「轴 2：空间排键/短面结构」彻底解耦，提供 `rice_hybrid_groove` / `prechorus_lock_buildup` / `wave_pillar_sea` / `hand_block_fan` / `sculpt_contrast_suite` / `climax_dump_release` 6 种高反差语法；高难模式对 `verse_b`/`chorus`/`final_chorus` 整段编舞重写并诚实上报 `retained_onset_ratio` 与 `retained_lane_ratio`，普通模式经 `surgical_editor.py` 的 `choreograph_window`（2–4 小节、`target_density_mode="normal"`）按需介入。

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
