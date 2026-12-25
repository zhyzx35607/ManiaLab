# ManiaLab 3.0 续接进度（冷启动快照）

更新：2026-12-26。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#13 已全部完成**。Ticket #13 完成架构翻正：**下限锁死 ≥ ManiaLab 2.0 满血旗舰版 `v32`（`Mapperatorinator-v32-74f2258`）**，LLM 谱师 Agent 退守两个非破坏性手术刀位置（前置弧线微调 + 后置局部精修与安全下限校验），支持 `v32_agent` / `v32_pure` / `ab_compare` 一键切换与同包 A/B 对比。
- **验证状态**：
  - `compileall manialab scripts launcher.py` 0 错误、`node --check` 全过、`git diff --check` 干净；
  - `pytest -q` **865 passed / 1 skipped / 0 failed**（60.07s）；
  - Playwright（Edge）**3 passed / 0 failed**（22.3s，批量轮询不关闭 `<details>` + 「查看详情」跳转完整诊断页）；
  - **RTX 4050 旗舰 `v32` 真曲 `ab_compare` 实测（单次 GPU 推理产出双版，导出至 `workspace_exp/ticket13_ab_compare/`）**：
    - `送你一朵小红花.mp3`（104 BPM, 7K, 277.0s）：
      - 旗舰直出：`1,402` 物、`3.45★`、`LN 70.0%`、左/中/右 `43%/14%/43%`、7 列 `[197,197,205,196,215,197,195]`（最高 `15.3%`）、10 段密度 `[89,134,125,116,107,154,186,158,178,155]`（彻底根除 `47.7%` 断崖）、多声部共存 `43.6%`；
      - 旗舰+精修：`1,402` 物、`3.46★`、短纵连 **`7 → 5`**、多声部共存 **`43.6% → 46.6%`**、应用 `4` 处微雕 / 拦截 `1` 处危险补丁（保留原谱 `70.0%`）。
    - `第57次取消发送.mp3`（86 BPM, 7K, 286.7s）：
      - 旗舰直出：`1,155` 物、`3.16★`、`LN 68.0%`、左/中/右 `43%/15%/42%`、7 列 `[155,169,168,172,171,156,164]`（最高 `14.9%`）、10 段密度 `[55,65,98,116,161,177,159,133,123,68]`、多声部共存 `42.0%`；
      - 旗舰+精修：保留原谱 **`99.48%`**、应用 `1` 处句尾延展、多声部共存 `42.7%`。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree，严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议（等待用户醒来实打对比）

1. 将 `workspace_exp/ticket13_ab_compare/xiaohonghua_flagship_v32_ab_compare.osz` 与 `di57ci_flagship_v32_ab_compare.osz` 拖入 osu! 直接对比 `V32-Flagship-Pure` 与 `V32-Flagship-Surgical` 两个难度。
2. 重启本地工作台（`.\workspace_exp\build-venv\Scripts\python.exe .\launcher.py --port 8080`，已自动探测本机 `torosu-cli.exe`），界面默认已切换为「**V32 旗舰 + LLM 手术刀精修**」，也可直接选「同包 A/B 双版对比」。

## 已锁定关键决策备忘（防后续模型跑偏）

- **绝不推倒重写 V32 人类级键型**：当本地 `v32_engine` 可用时，必须走 2.0 满血旗舰 `v32` 基座（默认 `v32`，仅缺失时才回退 `v32-mini`），后置精修严禁重做 1/4 格量化（保留三连音与多声部时值）。
- **安全下限不可违背**：`validate_surgical_floor` 强制校验总物量波动 ≤ 20%、10 段密度不低于基座 65%、`max_lane_share` 与短纵连不恶化。
- **API Key 安全**：仅存本机 `data_root/user_settings.json`；接口/日志/异常/`.osz` 全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #13 — 恢复 2.0 满血 V32 旗舰基座 + 非破坏性手术刀 LLM Agent + RTX 4050 A/B 实测（当前）
- 新增 `manialab/compiler/surgical_editor.py`（4 类局部微雕 + 非量化冲突修补 + `validate_surgical_floor` 安全下限）与 `manialab/agent/surgical_director.py`（前置弧线微调 + 后置精修导演）。
- `v32/options.py`、`v32/pipeline.py` 接入可选 `section_arc_overrides`；`launcher.py` 自动探测本地 `torosu-cli.exe`。
- `agent/pipeline.py`、`agent_routes.py` 与前端接入 `v32_agent` / `v32_pure` / `ab_compare`（默认启用旗舰 `v32`），`pytest` 865/1 skipped、Playwright Edge 3/3、真曲 RTX 4050 双曲 A/B 实测通过。

### 2. 工单 #12 — CUDA HDemucs 4s、语义降噪与 Studio 诊断面板（`9b32737`）
- 接通 `hdemucs_4s_cuda`、强制单段 ≤ 16 小节、修复批量轮询 `<details>` 塌缩、上线来源健康条/KPI/NPS 柱图/导演报告。

### 3. 工单 #11 — 多曲风基准与 3.0 文档收口（`cbe3cef`）
- 生成 3 风格 6 份基准 `.osz`，复核 Rust 22/22。

### 4. 工单 #10 — 三阶段 LLM 谱师 Agent（`b25f15c`）
- 新增 `manialab/agent/`、`agent_routes.py`、`POST /api/settings/test-llm` 与 ASCII 审谱预览。

### 5. 工单 #09 — 原生 6–10K 编舞编译器（`f841539`）
- 新增 `manialab/compiler/` 子包（无 GPU 离线回退与 ASCII 渲染器）。
