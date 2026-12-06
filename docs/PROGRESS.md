# ManiaLab 2.0 续接进度

更新：2026-12-06。当前版本 `v0.2.0-rc.13` Workbench（v5 Chroma+多频段 Foote 段落与重复副歌引擎 + Worker 内闭环防倒挂重抽 + 人声长条连贯性修复）。禁止重拉 Sayobot、启动 LoRA 训练或修改 `workspace_exp/lora_6_10k_kit/`。

## 当前基线

- 唯一开发目录 `D:\project\ManiaLab`；分支 `feat/v020-rc13-structure-arc-and-ln-coherence` 基于 `main/ffd8a99`（`v0.2.0-rc.12`），单一 worktree。合并后删除特性分支并保持干净 `main`。
- C 盘停止线 5 GiB；缓存、临时文件、pytest、Playwright、构建与真实歌曲实验均置于 D 盘忽略目录。不提交用户素材、模型或实验产物。
- 阶段 #03 用户实打冠军：FullMix → v32-mini 7K → Torosu dense 10K。

## 阶段 #10（Workbench Beta 6）

- V32 键型标签、CFG、LN 安全、减胶囊与布局检查交付；真实整曲 CPU 推理超过 3 分钟警戒，已保留实测记录。
- `v0.2.0-beta.6` PR #291 已合并并发布。

## 阶段 #11（Workbench RC 1）

- 交付 V32 原生 Timing、多红线保留、单曲/批量生成与零重叠布局门禁；真实 30 秒 CPU 推理 `1411.328s`，全曲不在本机执行。
- `v0.2.0-rc.1` 已合入 `main/40285f8` 并发布。

## 阶段 #11.5（Workbench RC 2）

- 歧义时启用单轮 Super Timing 回退；真实《探故知》30 秒推理 `147.156s`，相对 RC1 `9.59×`；原生两条 150 BPM 红线保留，7K/10K 各 249 物件 / 179 LN，ZIP 与音频哈希通过。
- 单曲/批量增加 Timing、边生边下、候选导出和几何回归；pytest `2867 passed, 76 skipped, 1 warning`，Playwright `118 passed`。
- PR #293 已合并至 `main/21355d1`；`v0.2.0-rc.2` tag CI 通过，Pre-Release 仅含 Workbench ZIP 与校验文件。ZIP 131,479,643 bytes，SHA-256 `c3485106b28dbc31e37e758bd977a6bfd7460c31f2cdafc3ff7037fa99ef4a93`。

## 阶段 #12（Workbench RC 3）

- `enforce_minimum_ln_gap` 修为合法网格点四舍五入、越过安全边界退一格，并采用项目定义的 3/4/6/8/12/16/48 division。190/132/137.5/93 BPM × 七种 division 共 28 组网格回归通过；网格/放手间隙门禁零违规。
- 默认 `auto` 不再注入描述符、负向标签或 `year=2024`；base 模型可显式选原生风格/标签。LoRA 默认抑制标签与年份，只有明确勾选覆盖才注入；零 HitObjects 错误展示模型、LoRA、标签、year、BPM 和保留的 `inference.log` 路径。
- 默认 Timing 改为本地单红线 `local_timing`，仅保留 `local_timing` / `v32_super` 两个选项；历史 `manual`、`v32_auto` 请求仍兼容。本地 Timing 无需额外确认即可生成，不稳定时温和提示，可编辑/粘贴参考 Timing。
- 真实《探故知》30 秒 CPU 离线实测：快速分析估计 `300 BPM / 3ms` 且不稳定，经同曲参考谱校正为 `150 BPM / 381ms` 后使用 `local_timing`；单次 `[TIMING]`→`[MAP]` 写谱 `57.406s`，相对 RC1 `24.59×`。7K/10K 各 268 物件 / 168 LN；各保留一条红线，`off_grid=0`、LN 间隙零违规；胶囊 38→2 / 30→0，ZIP CRC 与音频 SHA-256 通过。CPU 峰值 RSS `870,436,864 bytes`。试听和 osu! 实打仍需人工验收。
- 全量 pytest `2904 passed, 76 skipped, 1 warning`；全量 Playwright `118 passed`。Workbench ZIP `ManiaLab-0.2.0-rc.3-windows-x64-workbench.zip` 为 `131478129` bytes，SHA-256 `8a5a0a3aac3b76e2d8137d01b39ae06bc47a698f2c3406eaf6f20ad6ea59c5e5`；离线 EXE 与关停 verifier 均通过，EXE SHA-256 `89837022289ab2f1f374c82b5093dae3969aae00cf623a024f8782d64d0592cf`。PR #294 已合并，RC3 tag CI 与 Pre-Release 均通过。

## 阶段 #12.5（Workbench RC 4）

- 批量 `/api/batch/generate` 默认 `local_timing`、兼容 `manual` / `v32_auto` 并规范化持久化；负向过滤默认关闭，严格校验及透传 `force_lora_descriptors`，旧批次续跑兼容。V32 引擎将 `local_timing` 映射为单红线 `[TIMING]` → `[MAP]`。
- 全量 pytest `2912 passed, 76 skipped, 1 warning`；全量 Playwright `119 passed`。新增浏览器 E2E 不 mock 批量生成路由，真实 Flask 批量提交并下载校验有效 `.osz`。
- `v0.2.0-rc.4` Workbench D 盘构建通过离线 EXE 校验及进程关停校验。

## 阶段 #13（Workbench RC 5）

- V32 增加 `timeshift_bias`、局部 `lookback`、`off/dsp/demucs` 喂耳与双路人声/高能断片补洞；单曲与批量参数含续跑贯通，新增真实 Flask/Playwright 单曲、批量与 `/v32/generate` 契约验证；原始音频保持为 OSZ 音频源。
- PCM16 临时喂耳 WAV 兼容 Mapperatorinator 离线 WAV 解码；Demucs 按音频 SHA 缓存，固定权重哈希校验，缺失/离线时 DSP 降级。Workbench 不包含 335 MB 权重。
- 真实《探故知》30 秒 CPU A/B（150 BPM、381 ms、12 等分）：RC4 bias=0/off/false 推理 63.343 s；RC5 bias=0.4/demucs/true 分离 15.579 s、主路 60.937 s、补洞路 34.938 s、总作业 118.18 s，安全补入 18 音。7K/10K 物件 268→301、LN 168→184；四图均单红线、`off_grid=0`、LN 间隙零违规，RC5 胶囊清理后为 0。高能断片检测为 0 段。基于 564 个 Demucs 人声能量帧的覆盖代理为 RC4 93.1%/93.4%、RC5 89.4%/89.5%；该 RMS 代理不是人声转写或主观音质结论，仍待人工 osu! 试听实打。
- A/B `.osz`：`workspace_exp/rc5-real-music-20261202/Tan Gu Zhi - RC4 vs RC5 Vocal Anti-Leak 30s.osz`；原音频 SHA-256 `6032b59c8331054c226e7d3afc61d15863a78e9ad1dbbb4ed229600c739ebff0`，ZIP CRC 与四图音频哈希通过。完整报告留在同目录忽略产物。
- 全量 pytest `2956 passed, 76 skipped, 1 warning`；全量 Playwright `120 passed`；双视口 1440×900 / 1280×800 几何通过。RC5 Workbench 本机便携构建、离线 EXE/关停、PR/tag CI 与 Pre-Release 均纳入本工单验收。

## 阶段 #14（Workbench RC 6）

- RC5 零长 LN 三条真实路由分支均在解析前清理；拍格吸附塌缩 LN 降级 tap；双路融合/断片拼接修复同轨重叠。LoRA 控件默认折叠且旧接口兼容；批量标题和隐私复选框通过 1440×900 / 1280×800 几何检查。
- 新增 `ranked_polish_mode` / `auto_kiai` 单曲、批量、旧任务续跑贯通与不 Mock Flask/Playwright 测试；原生变速红线网格报告逐线校验且忽略 Kiai 绿线，最终 LN 门禁使用实际 division。`off` 模式不运行精雕/人体工学/减胶囊。
- 放手 LN 精雕、四声部段落蓝图/Kiai、副歌重复形状安全联动、纯 vocals F0 与 6–10K 人体工学护栏落地；新增真实 RC5 三分支零长 LN、变速 Timing、单曲/批量导出回归。
- 《探故知》真实 30 秒离线 CPU A/B：RC5 基线 7K/10K 各 301 音 / 184 LN；RC6 7K/10K 各 287 音 / 202 LN，分离缓存命中；主路 `80.282s`、纯人声补洞 `40.188s`，进程树峰值约 `1.224 GB` / `1.159 GB`。推算整曲约 8.7 分钟，未跑整曲。
- RC6 四声部识别 1 段高潮并导出小节线对齐 Kiai 绿线（`25981–29181ms`）；7K F0 重排 16 组、人体工学总移轨 21 音、放手尾端 7 次 Tap-on-Release / 35 次拍线整理 / 12 次重叠修复 / 15 组阶梯；10K 对应 30 组 / 40 音 / 9 次 / 38 次 / 4 次 / 17 组。四谱 `off_grid=0`、LN 间隙/同轨冲突零违规，真实 OSZ CRC 与原音频 SHA-256 通过。最终 OSZ `1313173` bytes，SHA-256 `4149762a638ca1d90801588280689dd89bb490b027269bc6276c20bf4deeeb1e`；报告与 OSZ 位于忽略目录 `workspace_exp/rc6-real-music-20261203/`。
- 全量 pytest `3019 passed, 76 skipped, 1 warning`；全量 Playwright `120 passed`，最终改动后真实 Flask/Playwright Kiai + 原音频 E2E 与双视口几何 `2 passed`。Workbench 最终代码本机便携构建、离线 EXE 与关停校验通过；ZIP `131579728` bytes，SHA-256 `e4ba56ba0bb43c0027d79bcc94ca11f004e8e684ecde9f74cf1c75ab98472cf1`，profile/文件清单校验确认含 V32 安装器且不含 Demucs 权重。RC6 PR/tag Windows CI 与 Pre-Release 已完成。

## 阶段 #15（Workbench RC 7）

- 新增乐句级 `pattern_composer_mode`（默认 `ranked_composer`，兼容旧 `ranked_polish_mode`）贯穿单曲、批量、续跑和前端；新增鼓组重拍补强、双手声部角色、4+4 镜像、音高引导与异轨接力。Demucs 混音权重调整为 vocals 1.35 / piano-melody 0.65 / drums 0.50 / bass 0.15，纯音乐以 other/piano + drums 驱动。
- 段落改由四维声部纹理变点生成稀疏 Bookmarks，保留细粒度高潮检测并桥接不超过 4 小节的 Kiai 短谷。编排后执行减胶囊、放手接力修复、最小 LN 间隙、结构与拍格校验；FLN 保留原 LN 起止。
- 最终离线《探故知》30 秒 RC6 vs RC7 A/B（150 BPM / offset 381ms / division 12，复用缓存 Demucs stems）：指标顺序为 tap-on-release / sync-release / ≥1 拍 LN / 0.25 拍 LN。7K RC6 `39.1/33.2/20.8/16.8%`；RC7 ranked `81.2/57.0/80.5/0.0%`，release `81.9/57.7/81.2/0.0%`。10K RC6 `39.6/34.7/21.3/16.8%`；RC7 ranked `87.5/70.5/86.9/0.0%`，release `87.5/69.3/86.9/0.0%`。四种图 `off_grid=0`、最终 anti-capsule pill `0`、最大同时按键 6，30 秒各 1 条蓝线 / 1 段 Kiai。新图和弦时刻数为单/双/三+ `117/47/29`；mrep4 同节奏槽镜像 `2/21=9.5%`，覆盖偏低，明确保留此限制。
- 最终 A/B `.osz` 覆盖旧中间包：`workspace_exp/rc7-real-music-20261203/Tan Gu Zhi - RC6 vs RC7 Phrase Composer 30s.osz`，`1,317,001` bytes，SHA-256 `ce01c52e9ff5d1e16ad1bd5d37e409ae780ea60a95e44b07df5f1ea08edf443c`；ZIP CRC 通过，原音频 SHA-256 `6032b59c8331054c226e7d3afc61d15863a78e9ad1dbbb4ed229600c739ebff0` 不变。
- 最终全量 pytest `3040 passed, 76 skipped, 1 warning`；最终全量 Playwright `120 passed`，真实 Flask 单曲/批量 E2E、原音频哈希与 Bookmarks/Kiai 校验均通过。
- 离线真实《探故知》30 秒 A/B，150 BPM / offset 381ms / division 12，缓存分轨复用、未重跑推理：指标顺序为 tap-on-release / sync-release / ≥1 拍 LN / 0.25 拍 LN。7K RC6 `39.1/33.2/20.8/16.8%`；RC7 ranked `86.6/57.0/85.2/0.0%`，release `86.6/56.4/85.2/0.0%`。10K RC6 `39.6/34.7/21.3/16.8%`；RC7 ranked `91.0/69.1/89.0/0.0%`，release `90.6/68.9/90.6/0.0%`。7K/10K 两模式均 `off_grid=0`、最大同时按键 5–7、30 秒 1 条蓝线 / 1 段完整 Kiai。单/双/三+押时刻数 RC6 `132/32/29`、RC7 两模式 `117/47/29`；编排器实际逐起音重排 239–273 轨，补入鼓组重拍 15 音，招牌策略实际生效 6–10 乐句；mrep4 在节奏相同的 21 个半拍槽中镜像命中 `2/21 = 9.5%`，仍是低覆盖指标，不宣称镜像率已充分达成。
- A/B `.osz` 位于忽略目录 `workspace_exp/rc7-real-music-20261203/`，ZIP CRC 通过，原音频 SHA-256 `6032b59c8331054c226e7d3afc61d15863a78e9ad1dbbb4ed229600c739ebff0` 保持不变；当前文件 `1,316,944` bytes，SHA-256 `3c3e5118ed044c5f3cb5d0a34b05ae786aae0c977eaf6a6052a062b45b34fa0b`。试听手感仍需用户在 osu! 实打评估。
- 最终 Workbench 本机离线 EXE 校验与关停通过，ZIP `131583183` bytes，SHA-256 `0d05cc9055513a4079f3e8f11f2e8a29d675c3be693a6092aa08bd70c91f66ce`；CRC 与 `SHA256SUMS.txt` 一致，不包含 Demucs 权重。PR / Windows CI、RC7 tag CI 与 Pre-Release 待完成。

## 阶段 #16（Workbench RC 8）

- 真实《探故知》60 秒离线 A/B 使用缓存 Demucs stems；150 BPM / offset 381ms / 12 等分。`v32_raw`、`ranked_composer`、`release_composer` 均在同一 V32 进程各加载模型 1 次；加载约 `0.59–0.62s`，主路+补洞推理分别约 `119.01s` / `125.40s` / `139.22s`，峰值 RSS `878.03 / 879.61 / 876.54 MiB`。声部结构大段为 chorus `381–19581ms`、verse `19581–60000ms`；release 两段条件分别为 diff/LN/temp `6.35/.50/.86` 与 `5.8/.50/.80`，描述符 release + chorus coordination；列温度兼容层实际 logits 调用 `3587 / 4377`（ranked / release）。
- 7K/10K raw 物件 `411/411`、LN `269/269`、fast-jack `13/12`、3+ `2/2`；ranked 物件 `390/390`、LN `296/296`、fast `3/1`、3+ `0/0`；release 物件 `357/357`、LN `280/280`、fast `4/2`、3+ `0/0`。各图左右手偏斜最大 `5.9%`；LN `<1 / 1–2 / >2拍` 占比 raw `56.5/35.7/7.8%`、ranked `71.3/25.0/3.7%`、release `58.2/32.9/8.9%`。Tap-on-Release / Sync-Release ranked `13.2/35.8%`、release `8.6/34.3%`；ranked/release HitObjects 哈希均不同。
- 六图 `off_grid=0`、零同轨重叠、最终未解决 LN 放手碰撞 `0`、短长 LN 桶门禁通过；每图 2 个完整 Kiai 区间与 2 条蓝线。双路人声分别补入 raw/ranked/release `24/9/4` 音，插入前后 fast-jack 数不变；高能断片检测均 `0`。A/B `.osz` 位于 `workspace_exp/rc8-real-music-20261204/final-reassembly-20261205-160214/Tan Gu Zhi RC8 final 60s A-B.osz`，`3,233,411` bytes，ZIP CRC 通过，原 MP3 SHA-256 `4def832f0f2737ee360b592e9db83521cce1693f40580ca68bf9e3faf5c0a00b` 保持一致。
- 代码包括外科手术仅处理碰撞攻击、无空轨则不挪起音、raw 完全跳过镜像/移轨、尊重 anti-capsule 用户选择；列温度只改 mania lane logits 的列内分布并锁定原 nucleus support，同时覆盖 CPU/fast 解码；release 只在有音频能量证据且不破坏 LN 桶时进行 `<=1/8` 拍对齐。自动年份注入已移除，仅显式用户 year 透传。Worktree 仍是唯一 `feat/v020-rc8-single-load-surgical`，当前尚未提交/创建 PR/tag/release。
- 最终源码全量 pytest `3120 passed, 88 skipped, 1 warning`；Playwright `120 passed`（含 1440×900 / 1280×800 Kiai/侧栏边界盒零溢出断言与真实 Flask 单曲/批量 E2E）。
- 本机 Workbench 便携构建通过：`workspace_exp/rc8-real-music-20261204/portable-builds-final/rc8-final-20261205/release/ManiaLab-0.2.0-rc.8-windows-x64-workbench.zip`，`131,595,166` bytes，SHA-256 `566f3d07ea4b2e076c5236435f9b229282d83212dc476ec4144dbac684079582`；ZIP 含单次加载 Worker、Torosu CLI、FFmpeg、V32 按需安装器，不含 Demucs 权重。离线 EXE 校验与独立关停校验均通过。
- 最终 A/B `.osz`：`workspace_exp/rc8-real-music-20261204/final-reassembly-20261205-160214/Tan Gu Zhi RC8 final 60s A-B.osz`，`3,233,411` bytes，6 图；ZIP CRC 通过，音频 SHA-256 与原 MP3 均为 `4def832f0f2737ee360b592e9db83521cce1693f40580ca68bf9e3faf5c0a00b`。硬门禁全过；真实音乐质量仍待用户 osu! 实打。
- 当前仍为唯一 worktree / 分支 `feat/v020-rc8-single-load-surgical`，尚未提交或创建 PR；下一步等待 PR Windows CI 全绿后合入 `main`，再打 `v0.2.0-rc.8` tag、等待 tag CI 后发布仅含 Workbench ZIP 与 SHA256SUMS.txt 的 Pre-Release。

## 阶段 #17（Workbench RC 9）

- 接入用户实测通过的 4 位 V32 旗舰谱师风格（`Mochineko` / `Syrion-` / `Irone OSU` / `Carpihat`，含 `auto` 默认），纯正 `mapper_id` + 自动默认 `CFG 1.6`（不注入冲突标签），单曲/批量/续跑与导出 `Version` 字段全贯通；并在 UI 卡片与指南中如实标注每位谱师特色与 `Irone OSU`/`Carpihat` 采音诠释偏自由的提醒。
- 修复 RC8 两个真实问题：默认关闭劫持原版 `top_p`/`top_k` 的 `v32_column_temperature` 补丁；升级 `detect_abnormal_dropouts` 与 `splice_inpainted_segment` 以识别并裁切遮蔽 `>=3.5s` 无起音黑洞的单条长幽灵 LN。
- 全面重做 2.0 UI 与新手引导：顶部实时 4 步进度条、移走霸屏的老 1.0 段落/建议面板到可选进阶区、右侧从 35 个参数精简为核心 6 项 + 默认折叠高级抽屉、实时谱师特色卡与一键切旗舰版提示、上提 `.osz` 主导出栏、宽敞 20 首批量双栏视图，以及重写 2.0 新手指南弹窗。
- 全量 pytest `3125 passed, 88 skipped, 1 warning`；全量 Playwright `121 passed`（含新增 `ui-onboarding-mapper-styles.spec.cjs` 及 `1440×900` / `1280×800` 双视口零重叠几何验证）。

## 阶段 #17.1（Workbench RC 10 热修）

- 修复便携包 `ManiaLab.exe` 运行独立 V32 分段 Worker 时必现 `退出码 1`（`ModuleNotFoundError: No module named 'manialab.v32_column_temperature'`）的 RC8 遗留打包缺陷：将 `manialab/*.py` 与 `vendor/mapperatorinator/{__init__.py,event.py,template.osu}` 完整镜像打入 `_internal/worker_src/`，`v32_engine.py` / `v32_section_worker.py` 优先解析 `_internal/worker_src`。
- 改进 `v32_process.py` 失败提示：退出码非零时自动附带日志末尾根因行，方便用户与开发者一眼定位问题。
- 在 `scripts/build_windows.py` 与 `scripts/verify_portable.py` 永久加入 `_internal/worker_src` 哈希校验及独立无源码仓子进程导入验收，防止便携包 worker 缺模块回归。

## 阶段 #17.2（Workbench RC 11 热修）

- 修复 RC8 遗留的真实运行期 `KeyError: 'fast_decoder_loop_active'`：`V32Engine.generate_sections()` 返回结构与 `V32Engine.generate()` 完全对齐（补齐 `fast_decoder_loop_active`、结构化 `device`、`model_variant` 与全部条件元数据），并在 `v32_routes.py` 存盘处做防御性 `.get()` 读取，新增真实 `V32Engine.generate_sections()` 贯通 Flask 路由与 `.osz` 导出的端到端回归测试。
- 为 `ManiaLab.log` 补齐精确到秒的时间戳格式，并将损坏/0 字节旧批次 JSON 降级为单行 warning，避免反复刷屏。

## 阶段 #17.3（Workbench RC 12 热修）

- 解除 RC8 在 `v32_routes.py`（单键数与多键数两条保存路径）新增的 `enforce_minimum_ln_gap` 跨桶一票否决门禁：当放手门禁已将少量紧密 LN 尾端贴拍缩短或降级并验证零违规、零偏拍时，直接保存有效候选并在报告中记录 `short_long_buckets_preserved`，不再丢弃整首 GPU 推理结果。
- 新增 `_resolve_lane_overlaps_on_grid` 拍格保底修复，覆盖 pre-trim 与 post-Torosu 极端满轨无法移轨的物理重叠场景，确保结构校验与 `off_grid == 0` 拍格校验双通过。

## 阶段 #18（Workbench RC 13 段落难度闭环与人声长条修复）

- 升级 `v32_structure_arc.py` 为 v5 12 维 Chroma 自相似 + 多频段/起音密度 Foote 段落与重复副歌引擎，搭配连续标准档递进弧线（前奏封顶防倒挂、主歌1→副歌1→主歌2→尾杀递进、安静尾奏自动压低与平响度曲平滑递增兜底）；在 6 首真实用户原谱（《探故知》《白月光与朱砂痣》《如愿》《夜空中最亮的星》《虞兮叹》《错位时空》）上副歌 F1 从 66.3% 提至 75.2%，难度曲线相关性从 +0.654 提至 +0.744，Chroma 重复副歌对齐精度 0.0–0.3s。
- 在 `scripts/v32_section_worker.py` 新增同显存单次加载闭环防倒挂测星与局部重抽（支持 `rosu-pp` 直测与零依赖 Mania Strain 代理双通道，严格单调接受更贴合目标曲线的重抽结果），彻底抑制首段暴走与尾杀泄气。
- 启用 Chroma 高置信度重复副歌的自动镜像骨架呼应，保留最终副歌加难空间；修复便携包 `trim_air_ln_tails` 未复用 Demucs 分轨包络与 `vocal_gap_fill` 向活跃人声长条句内插碎点的问题，并将谱师风格默认 CFG 从 1.6 温和调至 1.3，明确标注「默认平衡」为采音与人声长条最连贯首选。
