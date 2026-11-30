# ManiaLab 2.0 续接进度

更新：2026-11-30。阶段 #01–#09A 与 beta.1–beta.5 已完成；当前工单为阶段 #10，目标发布 beta.6 Workbench V32 标签/记忆点/锁星/极速拍线升级。严禁重拉 Sayobot 大数据、启动训练或触碰现有 LoRA 数据集与 RTX 4050 套件。

## 当前基线

- 阶段 #08A 基于 `main`/`16bde91`（PR #287），唯一分支 `feat/phase3c-4050-lora-kit`，唯一工作区 `D:\project\ManiaLab`；代码、测试与本记录放在同一个 PR。
- C 盘停止线为 5 GiB；缓存、临时文件、数据集与套件均在 D 盘忽略目录。此阶段仅允许单步离线 smoke，禁止本机长时间 CPU 训练；数据集、权重与套件不入库。
- 阶段 #03 用户实打冠军：FullMix → v32-mini 7K → Torosu dense 10K；去人声不再作为主推理输入。


## 阶段 #08A（Phase 3C-Prep）

- `zhyzx35607_review.csv` 59 行全部锁定：42 KEEP / 17 DROP（Baby Pack 1 的 7 张与重复谱 10 张均按计划剔除）。
- `dataset/` 状态 `human_reviewed`，1,771 张 / 2,444,245,127 bytes：Tier 1/2/3 为 42/34/1,695；键数 6K–10K 为 298/680/184/178/431；所有键数 Train/Val 均覆盖，音频哈希、歌曲组、mapset 泄露复算交集均为 0。
- `portable_4050_kit/` 已组装；清洁目录含 manifest 在内共 2,717 文件、2,677,664,103 bytes（manifest 校验的 2,716 个载荷文件为 2,677,119,144 bytes），含本地 V32-mini、离线 Whisper 配置、源码、Torosu、训练入口和 `sitecustomize.py`。
- 完全离线 CPU 干跑 1 个 optimizer step + V32-mini/LoRA 推理成功，导出 10K `.osz`（ZIP CRC 通过）；step 237.22 秒，峰值 RSS 1,149.27 MiB。验证后已清除 smoke 输出，便携套件保持干净；未进行长训。
- 全量 pytest `2718 passed, 76 skipped, 1 warning`（377.18s），Playwright `107 passed`（4.0m）；Windows PR CI 作为合并门禁。阶段 #08A 不发布 Release/tag。

## 阶段 #08.5（Workbench Beta 4）

- 单曲与批量支持 6K–10K 多键数生成；7K 路线共用一次底图推理并由 Torosu 转换，勾选 7K 时保留模型原谱；单曲多难度 Mapset、批量合集及逐歌 OSZ ZIP 共享音频并校验 SHA-256/CRC。
- V32 `cfg_scale` 0.5–3.0、难度 0–15；导出默认 ASCII Version 带预设/模型/LoRA/路线/目标星级/LN 比/密度/CFG，用户手填 Metadata 优先。
- 修复 Hydra 中文路径、失败日志保留、LoRA 状态与刷新、谱面日期夹紧、4050 uv 缺 pip 兼容及训练实时进度；新增 Ranked/Loved 高星补采参数与星级×来源×风格联合权重，低星基线保留。
- 真实歌曲《探故知》30 秒 CPU `v32-mini` 实测：一次 7K 推理 160.265 秒、总流程 165.244 秒、峰值 RSS 880,304,128 bytes（839.25 MiB）；经混音 RMS fallback 导出 7K/10K（各 319 物件、LN 71.2%）并与已验收旧引擎谱组成 3 难度对比 `.osz`，ZIP CRC 通过。原六声部分离进程在该片段失败，保留日志后改用 Workbench 支持的 mixed-RMS 路线完成；未下载权重。
- 最终全量 pytest：`2739 passed, 76 skipped, 1 warning`（325.76s）；全量 Playwright：`108 passed`（约 3.9m）。PowerShell 语法、JavaScript 语法、源码无固定 `D:\` 路径与 `git diff --check` 通过。
- 本机最终 Workbench 便携构建的 profile 与版本 manifest 均为 `workbench` / `0.2.0-beta.4`；离线 EXE 检查通过：FFmpeg、Torosu `convert/analyze`、V32 安装器状态、6–10K 生谱导出及重启状态保持。公开发布资产以精确 tag 的 Windows CI 构建为准。
- 临时、浏览器缓存、pytest、模型缓存、构建与 EXE 验证均置于 D 盘；最终本机复核 C 盘 10.51 GiB、D 盘 55.97 GiB。数据集与 `portable_4050_kit/` 时间戳未变；未重拉 Sayobot 语料或启动训练；PR Windows CI、合并、tag CI 与公开 Pre-Release 仍是发布门禁。

## 阶段 #07.5（Workbench Beta 3）

- 交付范围：V32 隔离传统采音参数并允许自定义生成；无项目时禁用单曲生成按钮，批量与单曲工作区分离。
- 交付范围：标准 osu! 文件命名，合集 `.osz` 为批量主选项，独立谱包 ZIP 保留；逐项验证媒体 SHA-256 和归档 CRC。
- 交付范围：FFmpeg 标签/文件名 Metadata、离线拼音/罗马音与显式联网补全；按实际 LN 占比设 OD / HP，手填值优先；英文难度名、风格标签、背景占位及 remap 背景保留。
- 验收：全量 pytest、Playwright、真实歌曲 `.osz`、本机 Workbench 构建与离线 EXE 校验；单一 PR 和精确 tag 的 Windows CI 通过后，只发布 Workbench ZIP 和 `SHA256SUMS.txt`。预发布状态以精确 tag 的 GitHub Release 资产校验为准。

## Workbench Beta 已发布

- `v0.2.0-beta.1` 已作为公开 Workbench 预发布版发布；`v0.2.*` 精确 tag 与标记 `[portable]` 的 PR 均构建/校验 `workbench`，旧 Core/Standard/Extended profile 策略保留。
- beta.2 热修经 PR #284 合并并发布；修复全曲 Timing 上下文、V32 吸附后 AI 同刻碰撞、Whisper 离线配置缓存、安装超时/镜像、任务错误摘要与批量全局故障提前停止。CI 与 tag Workbench 资产校验通过。

## 阶段 #07（Phase 3B）收尾

- 只读扫描本机 `osu!\Songs` 得到 `zhyzx35607` 6–10K 谱面 59 张：自动 `KEEP` 56 张、`REVIEW_INVERSE` 3 张；键数为 6K 0、7K 30、8K 2、9K 2、10K 25。审核文件位于忽略目录 `workspace_exp/lora_6_10k_kit/`，59 行 `ReviewDecision` 均留空，未代替用户作决定。
- 最终 provisional 语料 `workspace_exp/lora_6_10k_kit/dataset_provisional_phase07_deep_tier2/`：740 张谱 / 212 个歌曲泄露组 / 1,184,537,245 bytes；扩展候选重建 `dataset_provisional_phase07_qualified/`：728 张 / 212 组，Tier mapset 仍为 18/15/187，Train/Val 为 180/32 与 180/32 组，两版均三类零泄露且 6K–10K 覆盖两个 split。中文定向搜索上限为每查询 50 页。
- Tier 1 有 56 张正常谱及 3 张自动标红谱；`ReviewDecision` 仍留空，未人工判定。Tier 2 将候选状态扩展至 Sayobot 2/3（Tier 3 仍限 Ranked/Loved 1/4）并重建实测后，仍为 15 个中文 mapset，LN mapset 数 6K 1/4、7K 9/7、8K 0/2、9K 0/2、10K 0/4；未增加可用候选，缺口如实保留。检索遇到 3 个 Tier 3 HTTP 503，未用其他低质量状态回填。
- 新数据 CPU smoke `smoke/run-20261128-142103/` 完成冷启动 1 步及 `--resume-latest` 到 2 步；V32-mini CPU 加载 LoRA。每步生成 10K LN 与 Hybrid 试打包，共 4 个 `.osz`，CRC 全通过；两类生成各有 2 条窗口末尾未闭合 LN 警告。Peak RSS 1,068.53 MiB，step 2 训练约 20.76 秒、评测约 234.64 秒；未运行长训。上一版 smoke `run-20261128-123132/` 结果仍保留供对照。
- 本轮新增扩展状态边界回归测试，专项数据器测试 `30 passed`；全量 pytest `2693 passed, 76 skipped, 1 warning`（288.88s），Playwright `103 passed`（3.6m）。Windows CI 待本轮 PR 验证；此前 PR #285 Windows CI run `46110426028` 全绿。不发 Release/tag，不进入阶段 #08。
- 本轮实测期间 C 盘可用约 10.00 GiB、D 盘约 70.23 GiB，仍高于 C 盘 5 GiB 停止线；模型/缓存/TMP/数据/smoke/pytest/Playwright 输出均在 D 盘忽略目录。

## 阶段 #01 历史基线

- 归档标签 `archive/research-202611` 指向瘦身前完整 `origin/main`：`fb213565951178006f488caae3f44b9b1b9efa14`。
- 阶段 #01 分支 `refactor/phase0-cleanup` 起点为归档标签提交。
- 清理前跟踪文件与文本行：`manialab/` 88 / 14,631；`scripts/` 420 / 66,871；`docs/` 383 / 448,682；`tests/` 266 / 47,250。
- 清理前 59 个 worktree、78 个除 `main` 外的本地分支；C 盘可用 9.23 GiB，D 盘可用 50.78 GiB。

## 历史与本地数据保护

- 瘦身前所有 refs 已备份至 `D:\ManiaLab_UserBackup\ManiaLab-pre-phase0-all-refs.bundle`；`git bundle verify` 通过，包含 191 个 refs。另有 5 份未提交 worktree 差异及清理清单，见 `D:\ManiaLab_UserBackup\`。
- 素材扫描覆盖 ManiaLab 工作树、同名前缀目录及主仓库 `build/`；发现 0 个 `test-data/` 目录、0 个用户音频/谱包，99 个 `.osu` 候选均为模板或合成测试数据，无需复制用户素材。
- 根目录 `GPT_PLAN.md` 和本地参考工具、模型权重、虚拟环境及 `node_modules/` 保留；`GPT_PLAN.md` 与 `workspace_exp/` 已加入 `.gitignore`。

## 阶段 #01 执行记录

- 已将根 `AGENTS.md`、`ROADMAP.md` 按 `GPT_PLAN.md` 附录 A/B 落地。
- 已移除 58 个非主 worktree，worktree 列表收敛为主仓库 1 条；已快进 `main` 到归档提交并新建唯一分支 `refactor/phase0-cleanup`。
- 已移除 `D:\project\ManiaLab-*`、`D:\ManiaLab-*` 中确认属于旧 ManiaLab 的 worktree/发布缓存，清空并重建主仓库 `build/`。C 盘可用空间从 `9,923,108,864` bytes 增至 `11,043,991,552` bytes；D 盘从 `54,529,728,512` bytes 增至 `135,933,820,928` bytes。Codex worktrees 下无内容的 ManiaLab 残留壳已移除，其他项目目录保留。
- 根 `GPT_PLAN.md`、`分析Timing.exe`、`assets/`（含 `deep`、`instruments`）、`.venv/`、`.venv-audio/` 与 `node_modules/` 均保留。
- 素材扫描结果为 0 个 `test-data/` 目录、0 个用户音频/谱包；99 个 `.osu` 候选是模板或合成夹具。备份包、5 份 dirty worktree diff 与素材清单均留在 `D:\ManiaLab_UserBackup\`。
- 同一行数口径的瘦身对比（文件数 / 文本行数）：`manialab/` 88 / 14,631 → 79 / 13,622；`scripts/` 420 / 66,871 → 43 / 11,382；`docs/` 383 / 448,682 → 11 / 350；`tests/` 266 / 47,250 → 161 / 35,060。忽略的 reference 脚本和测试产物未纳入统计。
- `manialab/` 9 个经依赖复核的死研究模块已删除；`scripts/` 删除 377 个研究/审计/旧 smoke 文件；研究脚本专属测试及其他死模块测试已退役，产品/HTTP/导出/浏览器与人工音乐验收入口保留。
- 阶段规格存在不可兼得项：构建/pytest/worker 的必要 Python 闭包为 25 个文件；再加 `scripts/README.md`、`verify_core_media.cjs` 和官方解码器 4 文件，最低 31 个，还未计算必须保留的真实音乐验收工具。当前保留 43 个脚本文件，不通过删除活动入口伪造 `≤25`。
- `.venv\Scripts\python.exe -m compileall -q manialab launcher.py` 通过；Flask 启动冒烟 `GET /api/status` 返回 200。
- `.venv\Scripts\python.exe -m pytest -q` 最终为 `2364 passed, 75 skipped, 1 warning`，耗时 `247.60s`。首次运行发现 provenance 固定输入缺失；协议已从归档恢复，SHA-256 与 worker 常量一致，完整重跑通过。
- `npm run test:ui` 为 `87 passed`；`git diff --check` 通过。
- 单一提交 `bcb4dfe` 已推送，单一 PR #278 已创建；未发布 Release/tag。首轮 Windows run `45607010561` 的 2366 passed/72 skipped 中，只有 Node 控件子进程在 15 秒限时内未退出；同一用例本机 1.61 秒通过，测试超时已放宽至 30 秒并推送到同一 PR，等待新 CI。CI 绿灯后再合并 `main` 并删除临时分支。
- `scripts/≤25` 与活动 worker/build/decoder/验收闭包冲突已在 PR 明确披露；该项不伪报通过。不得发布 Release 或进入阶段 #02。

## 验收边界

- 阶段 #02 使用独立 Rust CLI，复用 `D:\project\Torosu` 固定提交的 MIT 源码；Torosu 工作树保持只读。主仓库保留单一 `feat/phase1-torosu-engine` 分支与一个 worktree。
- 严格桥接保留源物件字段、起止和 LN 类型；Torosu 密度扩展只增加物件。原始 6–10K 满宽谱按 Torosu 原生规则严格转换；无轨音频候选先生成较小源型，必要时扩至目标宽度，超过目标和弦容量时明确失败。局部重写不回退到旧引擎。
- 真实本机歌曲 `Qian Ying A_ - Tan Gu Zhi` 的 7K 谱（1366 物件 / 582 LN）已导出 10K A/B `.osz`：严格 Torosu 约 133 ms；Dense 约 140 ms，1925 物件 / 760 LN。包位于忽略目录 `workspace_exp/ab_torosu/`，内部解析与结构校验通过；仍需用户在 osu! 内实打验收。
- Rust CLI 使用 D 盘 `stable-x86_64-pc-windows-gnu` 与 self-contained linker 编译；CARGO_HOME / RUSTUP_HOME / 临时目录均在 D 盘，未安装 Visual Studio。Windows CI 使用 MSVC runner toolchain 构建、测试并打包 CLI；portable verifier 以干净 PATH 实际运行包内 convert/analyze。
- 本机完整验收：`.venv\Scripts\python.exe -m pytest -q` 为 2410 passed / 75 skipped / 1 warning（241.33 秒）；`npm run test:ui` 为 87 passed；GNU CLI `cargo check`、15 个核心测试 + 7 个 CLI 集成测试、Release 构建均通过。
- 阶段 #02 用户验收已通过；后续只执行阶段 #03，不发布 Release 或版本 tag。

## 阶段 #03（Phase 2A）执行记录

- 单一分支 `feat/phase2a-chimera-v32mini` 基于阶段 #02 `main`；唯一 worktree 为 `D:\project\ManiaLab`。只读复用 `D:\project\Mapperatorinator`；固定 `OliBomby/Mapperatorinator-v32-mini` revision `7807f0dc70cab671be012e1f5ddf945b0b8b7278`，权重与 HF/Torch/TMP 缓存均位于 D 盘。`torosu-cli.exe` 与 `D:\rust-build\...` 二进制 SHA-256 相同，文件被 `.gitignore` 忽略。
- 新增 `manialab/chimera_v32.py`：六声部 HTDemucs 重混、v32-mini CPU 推理、RMS 空气 LN 裁尾、已确认拍格吸附、Torosu 10K 严格验证与四谱 `.osz` 导出；`manialab/separation.py` 增加可选跳过 Beat This 的分轨模式，默认产品路径不变。
- 真实歌曲 `Tan Gu Zhi` 201.6 秒。30 秒 v32-mini FP32 6 线程实测：生成 115.873 秒、进程 132.337 秒、峰值 RSS 904.742 MiB、214 物件；整曲推算 795.131 秒（13分15秒），因此只导出自动选定的高潮 45 秒（114000–159000ms），未跑整曲。
- 线程对照：FP32 2 线程生成 110.887 秒、峰值 899.895 MiB，整曲推算约 12分25秒；CPU BF16 autocast 已中止（6/19 窗口持续慢于 FP32，CPU 不支持原生 BF16）；动态 INT8 67 个线性层量化后因上游 `self.proj_out.weight.dtype` 不兼容失败，未改上游。
- HTDemucs 六声部真实音频 30 秒预检：端到端 25.901 秒、worker 21.63 秒、峰值 RSS 1575.320 MiB、整曲线性估算 174.055 秒。45 秒高潮分轨 worker 29.71 秒。去人声增益为 vocals=0、drums=1.1、piano=1.2、bass/other/guitar=1.0；四个 `.osz` 难度共用同一原混音片段播放音频。
- 四难度包 `workspace_exp/ab_v32/tan_gu_zhi_four_way_final2.osz`：Old BasicPitch+MILP 219/58；v32-mini 原生10K 769/62；7K→Torosu dense FullMix 491/264；7K→Torosu dense NoVocal 523/211（物件/LN）。四谱均为合法10K、零同轨冲突、拍线校验通过、媒体引用齐全、ZIP CRC 通过；四个难度共用同一原混音片段播放音频。
- Torosu 统计：旧版 0 minijack/0 pill/手均衡0.856；原生10K 8/29/0.962；FullMix dense 21/42/0.911；NoVocal dense 6/34/0.909。原生10K一处冲突只重排轨道、不增删物件；v32-mini 一个零时长LN保留起音并降为tap。
- 30秒单模型测速输出与各路耗时/峰值、Torosu键型统计及LN裁切记录在忽略目录 `workspace_exp/ab_v32/`。相关测试 `tests/test_chimera_v32.py`、`tests/test_separation.py`、`tests/test_torosu_bridge.py` 为 46 passed；全量 `.venv\Scripts\python.exe -m pytest -q` 为 2426 passed / 75 skipped / 1 warning（483.28s）。所有实验音频、模型输出和 `.osz` 均未入库。
- 阶段 #03 曾由用户在 osu! 实打验收；后续阶段 #04 与本阶段变更由 PR #280 一并合入 `main`。

## 阶段 #04（Phase 2A+）执行记录

- 唯一特性分支 `feat/phase2-v32-gpu-engine` 从阶段 #03 提交 `582dd33` 起步；PR #280 将阶段 #03 与 #04 同一 PR 合入。合并后 `main` / `origin/main` 为 `f8d2331c77f67be2099044806a9b817994520be7`，临时分支已删除，worktree 仅主目录一条。
- 重构已将 `manialab/chimera_v32.py` 从 1967 行收敛为 34 行兼容入口；音频、拍格/LN/键型处理与谱包实现分别位于 `v32_audio.py`、`v32_charts.py`、`v32_packaging.py`。旧去人声四路 runner、固定盘符默认值和 mini 下载流程已退役。
- 新增可移植 `v32_device.py`、`v32_process.py`、`v32_engine.py`、`v32_runtime.py` 与 `/api/projects/<pid>/v32-generate`、`v32-install`；首启用发行包固定源码 SHA 校验、独立 Python 3.10.20 和 uv 安装 CPU/CUDA PyTorch；NVIDIA 机器选 CUDA wheel、无卡回退 CPU。HF/Torch/Python/TMP 缓存遵循环境变量或应用数据目录。V32/V32-mini 共用固定 revision、自动 BF16/FP16 + 6 GB 安全 batch=1、CPU FP32 回退、LoRA 原生传递、取消及状态 API。路由复用六声部分轨 RMS 和原始全混音输入，生成候选绑定音频 SHA 并复用现有导出。
- 完整版权重仅缓存 `gamemode=3/*` 于 D 盘：`OliBomby/Mapperatorinator-v32` revision `74f22583400d259bf424819e11027c17933efe54`，四个必要文件共 870,880,343 字节，SHA-256 清单验证通过；`v32-mini` 固定 revision `7807f0dc70cab671be012e1f5ddf945b0b8b7278`，四文件共 228,108,558 字节。
- Full 真实歌曲 30 秒 CPU FP32 测速：293.75 秒、峰值 RSS 1,623.96 MiB、379 物件 / 266 LN；整曲 201.6 秒线性估算 1,974 秒（32分54秒），因此未运行整曲。
- 同一 `Tan Gu Zhi` 114000–159000ms 全混音片段输出四难度至 `workspace_exp/ab_v32_full/tan_gu_zhi_v32_full_comparison.osz`：mini 冠军 491/264；Full 7K→dense 668/197；Full 原生 10K LN55 457/316；Full 7K→more-dense 693/196（物件/LN）。四谱结构、媒体引用、统一播放音频与 ZIP CRC 检查通过。
- 首次 Windows CI 发现冻结包优先选择 `CARGO_TARGET_DIR` 中测试二进制的阶段 #03 回归；已修复为显式 CLI 覆盖优先、冻结包内 CLI 次之，并补回归测试。另为发行包增加了首启运行时安装入口。
- 最终 Windows CI：pytest `2476 passed, 72 skipped, 1 warning`；Playwright `90 passed`。本地全量 pytest 曾以 `2473 passed, 75 skipped, 1 warning` 通过；本地 Playwright `90 passed`。
- 4050 首次启用需使用包含 Mapperatorinator 安装器的 `standard` / `extended` Windows 包；磁盘空间有限时，启动前把 `MANIALAB_V32_RUNTIME_ROOT` 与 `MANIALAB_CACHE_ROOT` 指向大容量盘，再点 UI「准备 V32 运行环境」。本机无 CUDA，真实 4050 性能仍待目标机实测。
- 本机没有 CUDA GPU；RTX 4050 的 BF16 / fast decoder / batch=1 由 mock 设备测试覆盖，需在目标机实际确认运行表现。未发布 Release/tag，未进入阶段 #05。

## 阶段 #05（Phase 2B）执行记录

- 本阶段下载、数据构造、训练、pytest 与 Playwright 的 `TMP`/`TEMP`/`TMPDIR`、HF/Torch/pip/uv 缓存均钉在 D 盘。清理 131 个旧 Playwright profile（30,031,035 bytes）及 36 个由 `tests/browser/fixture_server.py` 创建、含合成 WAV/状态/谱面的过期 `manialab-ui-*` 目录（2,021,845,108 bytes）；未碰用户音频或其他程序临时目录。C 盘用户报告起始约6.95 GiB，本轮清理前实测 7,131,627,520 bytes，CI/验证结束后 9,144,037,376 bytes；D 盘 119,617,241,088 bytes。
- 单一分支 `feat/phase2b-10k-lora-kit`，只读复用 `D:\project\Mapperatorinator` 固定 commit `5884d1bcb57494f09fe3d74f3a6b58ca0d2960aa`。
- 新增 Sayobot API/无视频 OSZ 构造器，按 embedded `BeatmapID` 索引谱面，严格复核 Mania/CS/TIMING/LN、完整解码音频，并按 mapset/曲名/音频 SHA 连通组划分。最终忽略数据集 `workspace_exp/lora_10k_kit/dataset/`：34 Ranked/Loved 10K mapset + 2 个精选 7K LN 辅助 mapset，173 charts / 36 leakage groups / 247,569,055 bytes（0.231 GiB）；10K 167（LN≥45% 15、Hybrid 22、Rice 130），辅助 7K LN 6。Train/Val 31/5 组，86.11%/13.89%（整数分组下最接近85/15）；音频 SHA 与歌曲组均零泄露。跨窗口活动 LN 547 个窗口边界，至少一条跨窗状态的谱面 173 张。
- 训练器默认 V32-mini，支持 V32；LoRA `r=16/alpha=32`、micro-batch 1、默认梯度累积16、bf16、gradient checkpointing、可选8-bit AdamW、checkpoint resume。难度与 hold 比例保留真实值；采样权重 LN 4x、Hybrid 2x、Rice 0.25x、辅助 LN 1x。针对底座 tokenizer 的非负时间移位词表，仅注入窗口边界时间0的活动 LN 前缀；Windows worker 会重装该 patch 和随包 FFmpeg。
- 纯 CPU 真实端到端 smoke 使用 Sayobot 音频和 v32-mini 固定 revision `7807f0dc70cab671be012e1f5ddf945b0b8b7278`：冷启动 step1 保存完整模型/optimizer/scheduler/RNG/tokenizer checkpoint，续训 step2 后导出 LoRA，并由 `manialab/v32_engine.py` 实际加载生成合法 10K 谱、调用 Torosu `analyze`。更新后的验证抽样实测选中两个不同歌曲组：10K LN（目标 LN 70.6%，推理 35.6 秒）与 10K Hybrid（目标 LN 29.0%，推理 101.3 秒）；两谱均合法、LoRA 已加载、无 incomplete-LN 警告。两步 smoke 尚未学出 LN（实际均为 0%），只验证链路，不代表训练质量。
- 训练器默认 V32-mini（约 228 MB），支持 V32；LoRA `r=16/alpha=32`、bf16、gradient checkpointing、micro-batch 1、默认梯度累积16、可选8-bit AdamW、断点续训及逐轮 NLL/hold/LN/Torosu 指标。CPU 实测约17.35秒/optimizer step，peak RSS 报告约932 MiB。没有本机 CUDA/RTX 4050，不能给出可信的 4050 实测训练时长；脚本会在目标机首轮按实际 step 与评测耗时生成预计总时长。
- 最终本地全量 `pytest -q`：`2498 passed, 75 skipped, 1 warning`（238.44秒）；Playwright `90 passed`。跨窗LN、泄露组去重抽样、CUDA配置、LoRA加载等专项测试通过；PowerShell解析、Python编译与 `git diff --check` 通过。单一 PR #281 的 Windows `verify` CI run `45876826692` 已通过，代码与进度记录在同一 PR；不发 Release/tag，不进入阶段 #06。

## 阶段 #06（Phase 3A）执行记录

- 清理了 `workspace_exp/lora_10k_kit/` 下 10 个阶段 #05 重复 smoke/audited 副本，保留唯一正式 `dataset/`；其 `manifest.json` SHA-256 为 `685D5AE89BD3A100B6AD17AF03B8A69383D64358E773E00DA44D2D2E27D68830`。更新了 `ROADMAP.md` 的 #06 → #07 → #08 顺序。
- 本阶段唯一分支 `feat/phase3-full-workbench`，唯一工作区为 `D:\project\ManiaLab`。C 盘遗留 pytest 临时目录的 19,386 个文件已逐一校验 SHA-256 后复制到忽略的 `workspace_exp/phase06/c-drive-test-temp/`，再清理 C 盘副本；本阶段 pytest 使用显式 D 盘 `basetemp`。
- 新增统一 `manialab/presets.py` 五预设、6–10K/Torosu/LoRA/V32 参数映射；批量 20 首上限、持久化任务、V32 串行生成、候选恢复 lineage、批次终态恢复下载已实现并有 API 测试。新增 Canvas 下落预览、原音频同步控制与工作台集成。
- V32 独立 Python 3.10.20 + PyTorch 2.9.1 CPU 运行时成功安装到 `workspace_exp/phase06/v32-runtime/`；HF/Torch/uv/TMP 均指向 D 盘。真实安装发现原 SciPy 1.17.0 和 NumPy 2.3.5 锁定版本不兼容 Python 3.10，已改为 SciPy 1.15.3 / NumPy 2.2.6。运行时专项测试 57 passed；便携构建脚本/验证专项此前 71 passed，后续 CI/verifier 增量 93 passed。
- 本机真实歌曲《探故知》30 秒片段来自整曲 `114000–144000ms`，Basic Pitch 分析通过（22,050Hz，音频 SHA-256 `884a1bc04c20a2c5228f37b5b250fb34339adeaa7e3a029c03bc680d57b57f0a`）；复用真实 7-TimingPoint reference，BPM 150 / offset `-110819ms`。CPU `v32-mini` + `hybrid_adaptive` 工作台路由推理 370.078 秒、峰值 RSS 912,179,200 bytes（869.92 MiB），生成合法 10K 560 物件 / 472 LN（84.3%），Torosu dense；30 秒推理本身已超过纯 CPU 3 分钟提示阈值。
- 完整 201.6 秒歌曲工作台推理在 360 秒 smoke 等待上限未完成，未生成候选，不计作成功；未继续盲目挂机。有效短片 A/B 包 `workspace_exp/phase06/real-music/Tan Gu Zhi - Phase06 V32 Mini vs Old Engine.osz` 为 5,211,689 bytes，ZIP CRC、媒体哈希、10K 键数及谱面结构均通过：V32-mini 560/472，旧引擎 138/35（物件/LN）。待用户在 osu! 实打验收音乐质量。
- 最终本机全量 pytest：`2624 passed, 76 skipped, 1 warning`（368.17s）；Playwright `103 passed`（3.6m）。本机 `workbench` 便携 ZIP `build/portable/phase06-workbench-20261127-final1/release/ManiaLab-0.1.0-alpha.6-dev.28-windows-x64-workbench.zip` 为 130,003,207 bytes，SHA-256 `a7d78d88561cdf530b11c804bedbe678f5d160396551efeca3d6fa76f71c6ec4`；解压目录 332,225,831 bytes。`verify_portable.py` 全部通过：EXE 启动/重启、6–10K 生谱导出、FFmpeg 9.0.2、包内 Torosu `convert/analyze`、V32 按需安装器状态与服务关停；未安装 V32 runtime/模型。
- 最终本地测试、模型缓存、便携构建与 smoke 的临时/输出目录均显式置于 D 盘。C 盘阶段起始可用 `7,754,723,328` bytes（约 7.22 GiB）；完成清理后实测 `10,281,119,744` bytes（约 9.58 GiB），净增 `2,526,396,416` bytes（约 2.35 GiB），超过阶段起始基线。
- 阶段 #06 本地 pytest `2624 passed, 76 skipped, 1 warning`，Playwright `103 passed`；真实歌曲 A/B `.osz` 与本机 workbench 便携包 smoke 均通过。Windows CI run `45963032904` 的 workbench 构建、EXE 验证与关停检查通过；代码及本最终进度记录统一包含在 PR #282。未发布 Release/tag，未进入阶段 #07。

## 阶段 #09A（Phase 3C-Data）

- `workspace_exp/lora_6_10k_kit/dataset_v2/` 基于锁定审核表构建：42 KEEP / 17 DROP、`human_reviewed`、2,211 charts、3,705,754,879 bytes；Tier 1/2/3 为 42/34/2,135；Train/Val 1,897/314；6K–10K 两个 split 均覆盖，年份范围 2007–2077，音频 SHA/歌曲别名/mapset/leakage group 跨 split 交集为 0。
- Train v1/v2 六档星数 0–3 / 3–5 / 5–6 / 6–7 / 7–8 / 8+：729/450/136/84/60/62 → 819/513/198/165/105/97；`>6★` 205→365，`>=7★` 122→202；7K `>=6★` 147→265、`>=7★` 94→153。高星补采 134 sets / 目标 250；未重拉数据。
- `portable_4050_kit_v2/` 完全离线 CPU 1-step smoke 通过：step 167.17s、评测 62.42s、峰值 RSS 1,143.54 MiB；导出有效 LoRA 与合法 10K/97 物件 `.osz`，CRC 通过。20 秒片段推理 46.52s，126 秒歌曲线性估算 293.05s；未运行整曲或长训，清理 smoke 输出后套件干净。
- 套件 manifest 3,397 个载荷文件 / 3,938,637,867 bytes；含 manifest 共 3,939,321,030 bytes。完成时 C/D 可用 11.31/44.08 GiB；保持 `main`/`2135873` 干净，不发版、不打 tag。

## 阶段 #09.5（Workbench Beta 5）

- 目标：合入单一 PR 并发布 `v0.2.0-beta.5` Workbench；仅改产品代码/测试/本记录。D 盘承载所有构建、pytest 与 Playwright，C 盘保持至少 5 GiB；不重拉 Sayobot、不训练、不触碰 `workspace_exp/lora_6_10k_kit/`。
- UI 将 1.0 CPU 低频工具并入底部折叠区，呈现 01 导入 / 02 Timing / 03 V32-LoRA 主流程；批量错误长路径换行，LoRA manifest 底座不符时前后端拦截。
- V32 新增同手相邻双押减胶囊、全曲重复乐段形状复用/镜像、高保真源音频直喂、12/48 拍内细分和可选漏音书签；训练启动器固定 V32 revision 目录名，高星搜索增加定向深采关键词与单测。
- 自定义 LoRA 路径新增 manifest 底座预检；单曲和批量未核验/错配时前端禁用提交，后端生成入口独立拒绝无效清单与错配。Playwright 覆盖单曲、批量与切换底座。
- 真实《探故知》全曲用户 7K 谱与 30 秒 V32-mini 片段分别生成 A/B `.osz`：全曲 1,366 物件 / 582 LN、Torosu pill 138→30；V32-mini 片段 560 / 472、pill 56→15。两包均保时保 LN/物件、零轨道冲突、ZIP CRC 通过，音频哈希分别 `4def832f...c0a00b` / `884a1bc0...57f0a`；产物仅在忽略目录 `workspace_exp/phase09_5/real-music/`。
- 全曲真实音频识别 17 个重复段候选，但 7 段起音网格不一致、10 段跨 LN 边界，安全条件阻止复用；合成重复段复用由单测覆盖。未重新运行模型：固定 Mapperatorinator 上游仍将原始音频转换为 16 kHz 单声道，产品改为原文件直传以避免 ManiaLab 额外预降采样，但不宣称模型保留立体声。
- 全量 pytest/Playwright、本机 Workbench 离线 EXE、PR Windows CI、精确 tag CI 与 Release ZIP/SHA256 校验为发布门禁。
- 最终本地全量 pytest `2771 passed, 76 skipped, 1 warning`（247.79s）；全量 Playwright `112 passed`（3.7m）。外部 V32 上游音频格式限制已在候选报告和本记录如实标注。
- 本机 `workbench` 便携包及离线 EXE 校验通过；包内 Torosu、FFmpeg、V32 安装器、LoRA 能力与 6–10K 导出均通过验证。
- 本地验收后 C/D 盘可用空间为 20.11/83.00 GiB；所有便携构建、验证、pytest、Playwright 与真实音乐包均在 D 盘或忽略目录，训练数据目录未改动。

## 阶段 #10（Workbench Beta 6）

- 基于 `main`/`12ae7d8` 的唯一分支为 `feat/beta6-chimera-descriptors-calibration`；唯一 worktree 为 `D:\project\ManiaLab`。本轮不重拉 Sayobot、不启动训练、不触碰 LoRA kit。
- V32 descriptor/negative descriptor/`year=2024`/`CFG=1.6` 已接入 presets、CLI、路由和单曲/批量 UI；`style/LN mixed ` 精确尾随空格保留。Rosu-pp 本地星级依赖锁为 `rosu-pp-py==4.0.2`，导出 Version 标注键型风格。
- V32 单曲/批量切到 Fast Timing Only；传统 CPU 模式提供补跑完整采音，后端拒绝使用极速结果进行传统生谱。低置信极速 Timing 可供 V32 生成，并记录门禁绕过状态。
- AI 拍格碰撞清理会退缩同轨重叠 LN 尾一个拍格或保留起音降 tap，记录修剪数。自动锁星严格超 `±1★`/`±25pp` 最多补跑一次并保留较优候选。
- 温和段落护栏用逐拍 RMS 与 4 小节聚合；仅在明显倒挂、存在未覆盖拍格证据、轨道安全并且 Rosu 局部星级变化 `<=0.5★` 时补少量 tap。其余情况不改谱并在 report 记录原因。
- 真实《探故知》201.6 秒 V32-mini 7K 全曲推理完成：固定 revision、`year=2024`、`CFG=1.6` 与精确 `style/LN mixed ` 生效；推理 `953.5s`、峰值 RSS `1,384,738,816` bytes（`1,320.59 MiB`）。原始输出 1,949 物件 / 1,876 LN；清理 5 个零长度 LN 并修复同轨尾端后为 1,949 / 1,863，结构有效、零离线。
- 全曲 V32 谱上记忆点复用实测 `6` 段 / `158` 物件 / `103` 起音；29 个不安全起音组合被拒绝，复用输出时刻/LN 起止保持且零成品冲突。四难度包 `workspace_exp/phase10/full-song-v32/Tan Gu Zhi - Beta6 Full Song V32 Motif A-B.osz` CRC 通过，pill `224→220`；capsule reducer 未移动轨道（`notes_moved=0`），真实音乐质量仍待 osu! 实打。
- 20 秒 CPU `v32-mini` 短测耗时 `145.75s`、峰值 RSS `1,104,220,160` bytes（`1,053.07 MiB`），整曲线性估算约 `24分29秒`；全曲实跑 `15分53.5秒`，超过 3 分钟警戒，已如实记录。
- 最终全量 pytest `2,839 passed, 76 skipped, 1 warning`（264.89s）；批量分析响应新增的 `fast_timing_only=false` 回归断言已同步。全量 Playwright `116 passed`（约 3.9m）。
- 本机 Workbench Beta 6 新 run 的便携包与离线 EXE verifier/关停检查通过；V32 安装器状态、FFmpeg、Torosu 与 6–10K 导出均确认，PyInstaller 收入 `rosu_pp_py.cp312-win_amd64.pyd`。精确发布资产 SHA/体积以 tag Windows CI 构建为准。
- C 盘仍高于 5 GiB 停止线；pytest、Playwright、模型与便携构建都在 D 盘忽略目录。Windows PR CI、合并、beta.6 tag CI 与公开 Pre-Release 尚待完成。
