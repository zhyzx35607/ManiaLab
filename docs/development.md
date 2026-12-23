# 开发与验证

主程序使用 `.venv/`（或本地构建环境），CPU 算子线程数设为 2（`OMP_NUM_THREADS=2`、`MKL_NUM_THREADS=2`）。

## 日常检查

```powershell
.\.venv\Scripts\python.exe -m compileall -q manialab launcher.py scripts training
$env:MANIALAB_TOROSU_CLI = '<path-to-torosu-cli.exe>'
.\.venv\Scripts\python.exe -m pytest -q
node --check static\app.js
Get-ChildItem static\js\*.js | ForEach-Object { node --check $_.FullName }
git diff --check
```

若安装了 `node_modules` 与 Playwright，可运行 `npm run test:ui` 执行隔离浏览器回归（失败诊断写入 `tests/artifacts/browser/`）。

## Windows Workbench 构建

当前仅维护唯一的 **`workbench`** 便携包 profile：

```powershell
uv venv .venv --python 3.12
uv pip sync --python .venv\Scripts\python.exe requirements-lock.txt
rustup run stable-x86_64-pc-windows-msvc cargo build --release --locked --manifest-path engines/torosu_cli/Cargo.toml
.\.venv\Scripts\python.exe scripts\build_windows.py --profile workbench
```

`scripts/build_provenance.py` 会递归收集并校验 `manialab/**/*.py`（含 `sculptural/` 与 `v32/` 子包）镜像到 `_internal/worker_src/`。构建期优先使用仓库 `licenses/` 中的本地许可文件，缺省时带 30 秒超时拉取。

## 音乐验收

真实歌曲、对比 `.osz` 包与实验产物统一放在 `.gitignore` 忽略的 `workspace_exp/` 目录，严禁覆盖用户音频或参考谱。自动化测试只证明软件链路完整，最终质量以 osu! 实打手感和听感为准。
