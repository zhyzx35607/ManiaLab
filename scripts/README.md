# Scripts 索引

| 脚本 | 职责 |
| --- | --- |
| `scripts/build_windows.py` | 构建 Windows x64 `workbench` 便携包与校验清单（含 `torosu-cli`、FFmpeg、`uv`、`_internal/worker_src`） |
| `scripts/package_assets.py` | `workbench` profile 能力定义、资源暂存与 LoRA 清单校验 |
| `scripts/build_provenance.py` | 源码快照哈希、递归 `manialab/**/*.py` worker 镜像暂存/校验与 `torosu-cli` 定位 |
| `scripts/verify_portable.py` | 便携包离线 EXE 烟测与独立无源码仓 worker 导入验证 |
| `scripts/verify_shutdown.py` | 验证便携版 EXE 与子进程优雅停机回收 |
| `scripts/v32_section_worker.py` | 单次加载模型的 V32 全曲分段推理与闭环防倒挂重抽 worker |
| `scripts/v32_separate_vocals.py` | V32 人声凸显用 Demucs 分离 worker |
| `scripts/separate_audio.py` | 通用分轨调用脚本 |
| `scripts/worker_inventory.py` | worker 目录文件哈希清单生成与校验 |
| `scripts/worker_lifetime.py` | 子进程生命周期与清理辅助 |
| `scripts/pytest_provenance.py` | pytest JUnit 溯源旁路文件插件 |

> 一次性离线研究与对比实验脚本应放在 `.gitignore` 的 `workspace_exp/` 目录，不放入 `scripts/`。
