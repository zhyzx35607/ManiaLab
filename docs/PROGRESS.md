# ManiaLab 3.0 / 3.1 续接进度（冷启动快照）

更新：2026-12-28。**请新设备/新大模型先读 `AGENTS.md` → 本文件 → `docs/architecture.md` → `ROADMAP.md`。**
严格封顶 150 行；每完成一张工单必须在本文件同一提交内滚动更新并推送 `origin/main`。

## 当前有效状态

- **阶段**：ManiaLab 3.0 **工单 #06–#18 已全部完成**（已打 `v3.0.0`）；**ManiaLab 3.1 升级（工单 #19–#30）已全部完成并合入 `main`**。
  - **工单 #30 — O2Jam 多风格非破坏性 6 层精修 + 长主歌 A1→A2 爬坡 + 鼓断呼吸口保护 + 主歌补洞**：
    - `manialab/v32/postprocess.py`：高难模式（`difficulty >= 9.0`）自动将 `>= 24s` 长主歌/间奏拆分为 A1（`verse`, `-0.5`）→ A2（`pre_chorus`, `+0.05`）爬坡。
    - `manialab/compiler/high_diff_elevator.py`：升级为 100% 非破坏性 6 层引擎（`retained_original_ratio=1.000`）：
      - Layer 0：活跃人声+鼓轨空洞主歌补洞（《起风了》第一段主歌最大断片 `4,200ms → 1,200ms`）；
      - 通用鼓断过渡口保护器（`drum_rms < drum_p95 * 0.16`），完整保留 `Bar 65 (01:44.386)` 等呼吸留白（`protected_breath_bars=33`）；
      - 选项 A 克制狗啃面尾（副歌混合 `1/8` 错位长条尾）+ 4 套 O2Jam 风格轮换（`o2jam_wave_stair` / `o2jam_chord_release` / `o2jam_split_hand` / `o2jam_dump_accent`）；
      - 前景重音与底流分层（`strong_vs_weak_chord_ratio=2.275`）。
    - **真实《起风了》同基底 A/B `.osz` 校验通过**（`起风了-v31-O2JamTrinity-20261228-131906.osz`，`5.01 MB`，包内每个 `.osu` 均验证 **`386.0ms, 150.000 BPM`**）：
      - `V32-Native-150BPM`：**`6.15★`**（`3,671` 物件）
      - `O2Jam-Release-7.8`：**`7.39★`**（`4,535` 物件，`retained=100%`，`tight_shield=42.9%`）
      - `O2Jam-Release-8.6`：**`7.44★`**（`4,507` 物件，`retained=100%`，`strong/weak=2.28`，`jagged=12.8%`，`tight_shield=42.5%`，`pal=6.5%`，`left=51.2%`；`00:30-00:45`: `1.52★ → 3.60★`，`00:45-01:15`: `2.73★ → 4.90★`，`02:00-02:45`: `3.40★ → 4.30★ → 4.70★`）
- **验证状态**：
  - `pytest -q`：**903 passed, 1 skipped in 70.36s**；`test_high_diff_elevator.py` **13 passed in 5.69s**。
- **分支与工作区**：仅 `main` 单分支、仓库根目录单 worktree；既有 `v3.0.0` 标签已推送；严禁提交 `workspace_exp/`、音频、参考谱、模型权重或 API Key。

## 下一步建议

1. 在 osu! 内实打验收 `起风了-v31-O2JamTrinity-20261228-131906.osz` 的主歌 A1→A2 爬坡、补洞手感、`Bar 65` 呼吸口与 O2Jam 多风格变化。
2. 如需把 `jagged_tail_ratio` 从 `12.8%` 再提到 `30%–35%` 或把整曲进一步冲到 `8.2–8.6★`，可在 GPU 空闲时用高密原生种子底谱（`>= 7.5★`）叠加本工单引擎。

## 已锁定关键决策备忘（防后续模型跑偏）

- **铁律：绝不用规则/束搜索脚本整谱重写 V32 原生键型或给慢歌硬塞空气音撑高星**；默认保持 `musical_grid=False` 与 `hold_note_ratio ≈ 0.58`。
- **反死板原则（Ticket #20 锁定）**：绝不以“没瞬态”乱删乐句内部音符（尊重 Dump/细分/弱音伴奏），只狙击全 5 轨静音死寂区硬写、V32 切片缝吞拍与强证据句首漏拍，并由 LLM 结合上下文裁决。
- **严格只读 & 安全**：`D:\Program Files\osu!\Songs` 仅只读索引；API Key 仅存本机 `data_root/user_settings.json`，全链路脱敏。

## 最近 5 张已完成工单

### 1. 工单 #30 — O2Jam 多风格非破坏性 6 层精修 + 长主歌 A1→A2 爬坡 + 呼吸口保护（当前）
- 新增 Layer 0 主歌补洞、鼓断呼吸口保护、长主歌 A1→A2 切分、4 风格轮换与选项 A 狗啃面尾；`pytest` 903 passed。

### 2. 工单 #29 — 真 `150.0 BPM` 导出同步 + 起音脚校准 + 非破坏性 `Class659`/`Class824` 精修（`3f6b9f5`）
- 修复 `export_routes.py` 单红线残留、校准 `refine_bpm_phase_lock` 起音脚至 `386.0ms`，删除机械楼梯 `_sculpt_climax_bar`。

### 3. 工单 #28 — 高难 `Class659`/`Class824` 锚轨错尾雕琢引擎（`ac9bedc`，机械楼梯已于 #29 移除）
- 修复 `_lane_free` 自碰撞并验证 `rosu-pp` 错尾/锚轨增益规律。

### 4. 工单 #27 — `G:\osu` 应变触发率诊断与错尾选长（`6fbb554`）
- 新增 `measure_osu_strain_triggers` 精确对齐官方 `Class659`/`Class824`。

### 5. 工单 #26 — 5ms 独立归一化起音雷达（`083ca9a`）
- 增强 `high_diff_elevator.py` 分轨 5ms 瞬态通量雷达。
