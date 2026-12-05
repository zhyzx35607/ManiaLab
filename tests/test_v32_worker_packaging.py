from __future__ import annotations

from pathlib import Path
import shutil

import pytest

from manialab import v32_process
from scripts import build_provenance, verify_portable


def test_stage_and_verify_v32_worker_source_mirror_and_isolated_imports(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    bundle_root = tmp_path / "ManiaLab"
    internal = bundle_root / "_internal"
    scripts_dir = internal / "scripts"
    scripts_dir.mkdir(parents=True)
    for name in build_provenance.V32_VOCAL_WORKER_FILES:
        shutil.copy2(repo_root / "scripts" / name, scripts_dir / name)

    worker_src = internal / "worker_src"
    inventory = build_provenance.stage_v32_worker_source_mirror(repo_root, worker_src)
    assert "manialab/v32_charts.py" in inventory
    assert "manialab/v32_column_temperature.py" in inventory
    assert "manialab/v32_vocal_fusion.py" in inventory
    assert "vendor/mapperatorinator/event.py" in inventory

    fake_exe = bundle_root / "ManiaLab.exe"
    fake_exe.write_bytes(b"stub")
    result = verify_portable.verify_workbench_worker_imports(fake_exe, source_root=repo_root)
    assert result["probe"]["ok"] is True
    assert result["files"] == len(inventory)

    # Removing a single module must fail verification loudly
    (worker_src / "manialab" / "v32_column_temperature.py").unlink()
    with pytest.raises(ValueError, match="differs"):
        build_provenance.verify_v32_worker_source_mirror(repo_root, worker_src)


def test_run_owned_command_includes_last_log_error_line(tmp_path, monkeypatch):
    class FailingProcess:
        pid = 999
        returncode = 1

        def poll(self):
            return 1

    def start(command, **kwargs):
        kwargs["stdout"].write("Traceback (most recent call last):\n")
        kwargs["stdout"].write("ModuleNotFoundError: No module named 'manialab.v32_charts'\n")
        kwargs["stdout"].flush()
        return FailingProcess()

    monkeypatch.setattr(v32_process, "start_worker", start)
    monkeypatch.setattr(v32_process, "stop_process", lambda *_args, **_kwargs: None)
    log = tmp_path / "fail.log"

    with pytest.raises(v32_process.UserVisibleTaskError) as exc:
        v32_process.run_owned_command(
            ["worker"],
            log_path=log,
            cwd=tmp_path,
            env={},
            progress=lambda *_: None,
            cancelled=lambda: False,
            message="v32 分段推理",
            timeout_seconds=10,
        )

    assert "退出码 1" in str(exc.value)
    assert "ModuleNotFoundError" in str(exc.value)
