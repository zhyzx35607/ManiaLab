# ManiaLab 3.0

ManiaLab 3.0 是面向 osu!mania 6–10K（重点 7K / 10K）的本地**「音游 LN 谱面生成 Agent」**。

核心设计：**全局 `audio_sha256` 共享缓存 + 5 轨语义乐谱 + 充裕 Token 三阶段 LLM 谱师导演 Agent + 无模板偏见的 6–10K 原生编舞编译器**。目标硬件为最低 **NVIDIA RTX 4050（6 GB VRAM）**，无 GPU 开发/测试机自动走离线回退链路。

> **质量标准**：`pytest` / Playwright / `cargo test` 通过仅证明工程链路健康，最终谱面手感与小设计质量以真实歌曲在 osu! 内实打为准。

## 核心能力

- **极简双 Tab 工作台**：
  - **单曲制谱**：导入音频或 `.osz` 音源包（仅提取音频、封面与红线 BPM/Offset，零转键）；支持手动微调 BPM/Offset、6–10K 多选、风格方向（默认 `AI 自适应自由发挥`）、一句话要求、同包 1–4 版抽卡、原生 `<audio>` 试听与点击时间戳跳转《谱师创作笔记》、折叠式 ASCII 审谱图预览及 `.osz` 导出。
  - **批量抽卡出包**：同时支持「多首各出一版」与「单曲连抽多版同包对比」，提供全局默认 + **单曲独立覆盖表**（预设/提示词/键数/星数/版数/BPM/Offset），显示真实缓存命中状态并支持单首秒级重抽与合集 ZIP / 合并 `.osz` 导出。
- **全局内容寻址缓存**：`data_root/media_cache/<audio_sha256>/` 四层共享（Timing / 5 轨分轨 / `music_score` / V32 骨架），跨单曲与批量抽卡永久复用；实测二次命中提速 **8.7×–21.9×**。
- **5 轨语义乐谱**：主角声部为 `vocals / drums(Kick+Snare+Cymbal) / piano / guitar / other`（`bass` 仅作低频能量/Drop 辅助，绝不抢键），支持 `BS-Roformer-SW` 默认高质档与 `htdemucs_6s` 极速回退档（子进程退出释放显存，单阶段峰值 ≤ 4.5 GB）。
- **旗舰 `v32` 满血基座 + 非破坏性手术刀 LLM Agent**：
  - 默认自动优先启用 **Mapperatorinator `v32` 旗舰版**（仅缺失时回退 `v32-mini`），完整保留 ManiaLab 2.0 的 Demucs 人声凸显、`generate_sections` 分段推理、补洞/抢救、空气 LN 尾端裁切、放手精雕与 Torosu 6–10K 键型编排，下限 ≥ 2.0。
  - LLM 仅在两处非破坏性手术刀位置发力：**前置**限幅弧线微调（`difficulty_delta ±0.5`）+ **后置**局部微雕（重复段 Motif 复用/镜像、人声句尾气口延展、局部过渡点缀、≤ 4 小节高光手绘），保留原谱精确时值并由安全下限（防断崖/偏轨/纵连恶化）自动拦截不良补丁。
  - 支持三种出谱模式一键切换：`V32 旗舰 + LLM 手术刀精修（默认）`、`纯 V32 旗舰直出`、**`同包 A/B 双版对比`**（单次 GPU 推理零重复耗时同时产出两份难度）。
  - 支持 DeepSeek / SiliconFlow / OpenRouter / 本地 Ollama / 自定义 OpenAI 兼容端点；API Key 仅存本机 `.gitignore` 的 `user_settings.json`，全链路脱敏。
- **无模板偏见 6–10K 原生编舞编译器**：直接在最终目标键数上单遍编译（实测 **2.7–13.9 ms**），内置零同列重叠、严格拍格对齐、单手/全局并发 LN 上限护栏与 `.osu` Bookmarks 自动书签。

## 目录结构

| 目录 / 文件 | 用途 |
| --- | --- |
| `manialab/media_cache.py` | `audio_sha256` 4 层全局内容寻址缓存 |
| `manialab/stem_engine.py` | 5 轨分离调度器（子进程显存释放 + 离线频谱回退） |
| `manialab/semantic_score.py` | 完整逐小节/逐拍 5 轨语义乐谱提取器 |
| `manialab/compiler/` | 通用 6–10K 原生编舞编译器、护栏与 ASCII 网格渲染器 |
| `manialab/agent/` | 三阶段 LLM 谱师导演 Agent（零依赖标准库 OpenAI 兼容客户端） |
| `manialab/agent_routes.py` | `POST /api/projects/<pid>/agent-generate` 与 `POST /api/batch/agent-generate` |
| `manialab/settings_routes.py` | 本机 LLM/分轨设置、密钥脱敏、`test-llm` 与缓存管理 |
| `static/` & `static/js/` | 零构建极简双 Tab Web 工作台 |
| `engines/torosu_cli/` | 只读复用 Torosu Rust CLI（6–10K 转换与键型分析） |
| `tests/` | `pytest` 单元测试与 Playwright（Edge）端到端测试 |
| `workspace_exp/` | `.gitignore` 忽略目录：隔离工具链、实验脚本与对比 `.osz` 包 |

## 快速启动与验证

```powershell
# 启动本地工作台（示例使用 venv Python）
& .\workspace_exp\build-venv\Scripts\python.exe .\launcher.py --port 8080

# 运行全量 Python 回归测试
& .\workspace_exp\build-venv\Scripts\python.exe -m pytest -q

# 运行 Playwright（Edge）端到端测试
$env:MANIALAB_TEST_BROWSER = 'msedge'
$env:MANIALAB_TEST_PYTHON = 'E:\ManiaLab\workspace_exp\build-venv\Scripts\python.exe'
npm run test:ui
```

## 文档导航

- [交接宪章](AGENTS.md) · [续接进度](docs/PROGRESS.md) · [架构说明](docs/architecture.md) · [阶段路线图](ROADMAP.md)
- [快速开始](docs/quick-start.md) · [开发与验证](docs/development.md) · [脚本索引](scripts/README.md) · [第三方许可](THIRD_PARTY_NOTICES.md)
