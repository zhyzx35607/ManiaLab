from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_4050_runner_is_portable_and_reuses_local_cuda_runtime():
    runner = (ROOT / "training" / "run_train_4050.ps1").read_text(encoding="utf-8")

    assert '"D:\\' not in runner
    assert 'StartsWith("D:' not in runner
    assert "[switch]$NoMirrors" in runner
    assert "MANIALAB_TORCH_INDEX_URL" in runner
    assert "MANIALAB_PYPI_INDEX_URL" in runner
    assert "mapperatorinator-v32\\venv\\Scripts\\python.exe" in runner
    assert "HF_HUB_OFFLINE = \"1\"" in runner
    assert "TRANSFORMERS_OFFLINE = \"1\"" in runner
    assert "gradient-accumulation-steps" in runner
    assert 'models\\mapperatorinator' in runner
    assert 'mapperatorinator-v32\\source' in runner
    assert 'MANIALAB_WHISPER_CONFIG_CACHE' in runner
    assert 'mapperatorinator-v32\\cache\\huggingface' in runner
    assert '$localAppRoot "engines\\torosu_cli\\torosu-cli.exe"' in runner
    assert "function Ensure-UV" in runner
    assert "uv pip install --python $python" in runner
    assert "function Install-PythonPackages" in runner
    assert '"Mapperatorinator-v32-74f2258"' in runner


def test_4050_training_card_uses_actual_script_and_output_paths():
    instructions = (ROOT / "training" / "4050训练说明.txt").read_text(encoding="utf-8")

    assert ".\\training\\run_train_4050.ps1" in instructions
    assert "training\\adapter" in instructions
    assert "progress_osz" in instructions
    assert "training\\progress_osz" not in instructions


def test_cpu_overnight_runner_uses_workspace_drive_without_fixed_d_drive_paths():
    runner = (ROOT / "training" / "run_train_cpu_overnight.ps1").read_text(encoding="utf-8")

    assert "[System.IO.Path]::GetPathRoot($repoRoot)" in runner
    assert "StartsWith($workspaceDrive" in runner
    assert 'Get-PSDrive -Name $workspaceDriveName' in runner
    assert "D:\\" not in runner
