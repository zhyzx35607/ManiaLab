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
    assert "manialab/mania_schema.py" in inventory
    assert "manialab/sculptural/__init__.py" in inventory
    assert "manialab/sculptural/v32_rearrange.py" in inventory
    assert "manialab/v32/__init__.py" in inventory
    assert "manialab/v32/pipeline.py" in inventory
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


def test_real_generate_sections_return_contract_passes_v32_route_end_to_end(tmp_path, monkeypatch):
    """Exercise the REAL V32Engine.generate_sections() dict directly through Flask v32-generate -> OSZ export."""
    import json
    import math
    import struct
    import time
    import wave

    from manialab.domain import Note, export_osu
    from manialab.separation import Separator
    from manialab.server import create_app
    from manialab.v32_engine import DevicePlan, V32Engine

    monkeypatch.setattr(Separator, "status", lambda self: {"available": False, "profiles": {}})
    seen_commands = []

    repo_root = Path(__file__).resolve().parents[1]
    data_root = tmp_path / "data"
    mapper_repo = tmp_path / "mapper_repo"
    mapper_repo.mkdir(parents=True)
    (mapper_repo / "inference.py").write_text("# stub\n", encoding="utf-8")

    # Seed fake model checkpoint directory so ensure_model succeeds offline
    monkeypatch.setenv("MANIALAB_MAPPER_REPO", str(mapper_repo))
    monkeypatch.setenv("MANIALAB_MAPPER_PYTHON", str(Path(__file__)))
    monkeypatch.setenv("MANIALAB_V32_MODEL_CACHE", str(tmp_path / "models"))
    engine = V32Engine(data_root, repo_root, mapper_repo=mapper_repo, python=Path(__file__), model_cache=tmp_path / "models")
    ckpt = engine.model_directory("v32")
    ckpt.mkdir(parents=True)
    for fname in ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json"):
        (ckpt / fname).write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        V32Engine,
        "_device_plan",
        lambda self, requested="auto", runtime=None: DevicePlan("cuda", "RTX 4050", 6.0, "bf16", True, 1, 6),
    )
    monkeypatch.setattr(
        V32Engine,
        "_probe",
        lambda self, refresh=False: {"available": True, "cuda": True, "name": "RTX 4050", "memory_gib": 6.0, "bf16": True},
    )

    def fake_run(self, command, *, log_path, progress, cancelled, message, **kwargs):
        seen_commands.append(list(command))
        if "--request" not in command:
            out_dir = Path(log_path).parent
            map_path = out_dir / "single.osu"
            notes = [Note(500 + i * 500, 500 + i * 500, i % 7, id=f"n{i}") for i in range(12)]
            osu_text = export_osu(
                notes,
                7,
                repo_root / "vendor" / "mapperatorinator" / "template.osu",
                audio="song.wav",
                bpm=120.0,
                offset=0,
                grid_division=12,
            )
            map_path.write_text(osu_text, encoding="utf-8-sig")
            log_path.write_text("ok\n", encoding="utf-8")
            return {"elapsed_seconds": 0.3, "peak_rss_bytes": 123456, "peak_rss_mib": 0.12, "log": "ok\n"}
        req_idx = command.index("--request") + 1
        req = json.loads(Path(command[req_idx]).read_text(encoding="utf-8"))
        out_dir = Path(req["output_dir"])
        map_path = out_dir / "section-final.osu"
        notes = [Note(500 + i * 500, 500 + i * 500, i % 7, id=f"n{i}") for i in range(12)]
        osu_text = export_osu(
            notes,
            7,
            repo_root / "vendor" / "mapperatorinator" / "template.osu",
            audio=Path(req["audio_path"]).name,
            bpm=120.0,
            offset=0,
            grid_division=12,
        )
        map_path.write_text(osu_text, encoding="utf-8-sig")
        flat_sections = [
            {
                "index": idx + 1,
                "role": sec.get("role", "verse"),
                "start_ms": sec["start_ms"],
                "end_ms": sec["end_ms"],
                "map": str(map_path),
            }
            for p in req["passes"]
            for idx, sec in enumerate(p["sections"])
        ]
        (out_dir / "section-report.json").write_text(
            json.dumps({
                "map": str(map_path),
                "passes": [{"name": p["name"], "map": str(map_path), "sections": flat_sections} for p in req["passes"]],
                "sections": flat_sections,
                "device": "cuda",
                "model_variant": req["model_variant"],
                "model_load_count": 1,
                "generation_elapsed_seconds": 0.25,
            }),
            encoding="utf-8",
        )
        log_path.write_text("ok\n", encoding="utf-8")
        return {"elapsed_seconds": 0.3, "peak_rss_bytes": 123456, "peak_rss_mib": 0.12, "log": "ok\n"}

    monkeypatch.setattr(V32Engine, "_run", fake_run)
    monkeypatch.setattr(V32Engine, "_seed_whisper_config_cache", lambda self, env: None)
    monkeypatch.setattr(V32Engine, "ensure_model", lambda self, variant, **kwargs: ckpt)

    app = create_app(repo_root, data_root)
    client = app.test_client()
    import re
    index_html = client.get("/").get_data(as_text=True)
    token = re.search(r'name="manialab-token" content="([^"]+)"', index_html).group(1)
    headers = {"X-ManiaLab-Token": token}

    # Create a 12-second 120 BPM WAV so texture segmentation yields >= 2 sections
    wav_path = tmp_path / "song.wav"
    sr = 22050
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        buf = bytearray()
        for i in range(sr * 12):
            amp = 4000 if i < sr * 6 else 18000
            pos = i % (sr // 2)
            env = max(0.0, 1.0 - pos / (sr * 0.06))
            buf += struct.pack("<h", int(math.sin(2 * math.pi * 440 * i / sr) * env * amp))
        wf.writeframes(buf)

    with wav_path.open("rb") as stream:
        imported = client.post("/api/import", data={"files": (stream, "song.wav")}, headers=headers)
    assert imported.status_code == 200
    pid = imported.get_json()["id"]

    # Run fast timing analysis
    ajob = client.post(
        f"/api/projects/{pid}/analyze",
        json={"engine": "fast_timing", "settings": {"keys": 7}, "audio_shift_ms": 0},
        headers=headers,
    ).get_json()["id"]
    for _ in range(100):
        st = client.get(f"/api/jobs/{ajob}").get_json()
        if st["status"] not in ("queued", "running"):
            break
        time.sleep(0.05)
    assert st["status"] == "done"

    # Force a 2-segment texture arc so ranked_composer deterministically invokes V32Engine.generate_sections()
    from manialab import v32_routes
    monkeypatch.setattr(
        v32_routes,
        "analyze_structure_arc",
        lambda *_args, **_kwargs: {
            "segments": [
                {"start_ms": 0, "end_ms": 6000, "role": "verse", "features": {"vocals_rms": 0.2, "total_rms": 1.0}},
                {"start_ms": 6000, "end_ms": 12000, "role": "chorus", "features": {"vocals_rms": 0.5, "total_rms": 1.0}},
            ],
            "bookmarks": [6000],
            "kiai_intervals": [[6000, 12000]],
            "motif_links": [],
        },
    )

    # Run V32 generate using ranked_composer + Mochineko (hits generate_sections!)
    gjob = client.post(
        f"/api/projects/{pid}/v32-generate",
        json={
            "model_variant": "v32",
            "keys": 7,
            "keysets": [7],
            "key_layout": "7k_3_1_3",
            "preset": "hybrid_adaptive",
            "generation_strategy": "7k_to_torosu",
            "bpm": 120,
            "offset": 0,
            "division": 12,
            "audio_shift_ms": 0,
            "difficulty": 4.0,
            "hold_note_ratio": 0.4,
            "mapper_style": "mochineko",
            "pattern_composer_mode": "ranked_composer",
            "vocal_boost_mode": "off",
            "vocal_gap_fill": False,
            "timing_source": "local_timing",
            "timing_confirmed": True,
        },
        headers=headers,
    ).get_json()["id"]
    for _ in range(120):
        gst = client.get(f"/api/jobs/{gjob}").get_json()
        if gst["status"] not in ("queued", "running"):
            break
        time.sleep(0.05)
    assert gst["status"] == "done", gst
    assert any("v32_section_worker.py" in part for cmd in seen_commands for part in cmd)

    project = client.get(f"/api/projects/{pid}").get_json()
    cand = project["variants"][project["active"]]
    v32_meta = cand["report"]["v32"]
    assert v32_meta["fast_decoder_loop_active"] is True
    assert v32_meta["device"]["device"] == "cuda"
    assert v32_meta["mapper_style"] == "mochineko"
    assert v32_meta["mapper_id"] == 3793196

    osz = client.get(f"/api/projects/{pid}/export/osz?candidate_id={cand['candidate_id']}")
    assert osz.status_code == 200
    assert osz.data[:4] == b"PK\x03\x04"


def test_corrupt_batch_job_file_logs_warning_without_traceback(tmp_path, caplog):
    import logging
    from types import SimpleNamespace
    from manialab.task_service import ProjectTasks

    projects_root = tmp_path / "data" / "projects"
    projects_root.mkdir(parents=True, exist_ok=True)
    batch_dir = tmp_path / "data" / "batch-jobs"
    batch_dir.mkdir(parents=True, exist_ok=True)
    (batch_dir / "corrupt-empty.json").write_text("", encoding="utf-8")

    logger = logging.getLogger("test.manialab.corrupt_batch")
    with caplog.at_level(logging.WARNING, logger=logger.name):
        service = ProjectTasks(SimpleNamespace(root=projects_root), logger=logger)
        try:
            jobs = service.recent_batches()
        finally:
            service.executor.shutdown(wait=True)

    assert jobs == []
    warnings = [rec for rec in caplog.records if rec.name == logger.name and rec.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "corrupt-empty.json" in warnings[0].getMessage()
    assert warnings[0].exc_info is None


def test_launcher_logging_config_includes_timestamps():
    repo_root = Path(__file__).resolve().parents[1]
    launcher_src = (repo_root / "launcher.py").read_text(encoding="utf-8")
    assert "%(asctime)s" in launcher_src
    assert "datefmt=" in launcher_src


def test_resolve_lane_overlaps_on_grid_repairs_full_lane_overlap_off_integer_bpm():
    from manialab.domain import Note, validate
    from manialab.timing import grid_report
    from manialab.v32_routes import _resolve_lane_overlaps_on_grid

    bpm = 138.0
    offset = 17.0
    division = 12
    tick = 60_000.0 / bpm / division
    tempo = {"bpm": bpm, "offset": offset, "division": division}
    t0 = round(offset + tick * 12)   # 1 beat
    t1 = round(offset + tick * 24)   # 2 beats
    t2 = round(offset + tick * 36)   # 3 beats

    # Lane 0 has a hold overlapping t1 AND a duplicate tap at t0
    notes = [
        Note(t0, t2, 0, id="h0"),
        Note(t0, t0, 0, id="dup0"),
        Note(t1, t1, 0, id="next0"),
        *[Note(t1, t1, lane, id=f"wall-{lane}") for lane in range(1, 7)],
    ]
    assert not validate(notes, 7)["valid"]

    repaired, report = _resolve_lane_overlaps_on_grid(
        notes, keycount=7, tempo=tempo, timing_points=None,
    )
    assert report["applied"] is True
    assert report["duplicates_dropped"] == 1
    assert report["trimmed_holds"] == 1
    assert validate(repaired, 7)["valid"] is True
    assert grid_report(repaired, tempo)["off_grid"] == 0


def test_v32_route_saves_candidate_when_ln_gap_repair_crosses_bucket(tmp_path, monkeypatch):
    """RC12 regression: a 1-beat LN shortened to 0.75 beat by enforce_minimum_ln_gap must save, not abort."""
    import json
    import math
    import re
    import struct
    import time
    import wave

    from manialab import v32_routes
    from manialab.domain import Note, export_osu
    from manialab.separation import Separator
    from manialab.server import create_app
    from manialab.v32_engine import DevicePlan, V32Engine

    monkeypatch.setattr(Separator, "status", lambda self: {"available": False, "profiles": {}})
    repo_root = Path(__file__).resolve().parents[1]
    data_root = tmp_path / "data"
    mapper_repo = tmp_path / "mapper_repo"
    mapper_repo.mkdir(parents=True)
    (mapper_repo / "inference.py").write_text("# stub\n", encoding="utf-8")

    monkeypatch.setenv("MANIALAB_MAPPER_REPO", str(mapper_repo))
    monkeypatch.setenv("MANIALAB_MAPPER_PYTHON", str(Path(__file__)))
    monkeypatch.setenv("MANIALAB_V32_MODEL_CACHE", str(tmp_path / "models"))
    engine = V32Engine(data_root, repo_root, mapper_repo=mapper_repo, python=Path(__file__), model_cache=tmp_path / "models")
    ckpt = engine.model_directory("v32")
    ckpt.mkdir(parents=True)
    for fname in ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json"):
        (ckpt / fname).write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        V32Engine,
        "_device_plan",
        lambda self, requested="auto", runtime=None: DevicePlan("cuda", "RTX 4050", 6.0, "bf16", True, 1, 6),
    )
    monkeypatch.setattr(
        V32Engine,
        "_probe",
        lambda self, refresh=False: {"available": True, "cuda": True, "name": "RTX 4050", "memory_gib": 6.0, "bf16": True},
    )

    # At 120 BPM (beat=500ms), lane 0 holds 500->1000 (exact 1.0 beat = bucket 1),
    # immediately followed by a full 7-lane chord at 1000ms so no lane is free for handover.
    # enforce_minimum_ln_gap trims lane 0 hold to 875ms (375ms = bucket 0), crossing bucket 1->0!
    tight_notes = [
        Note(500, 1000, 0, id="tight-ln"),
        *[Note(1000, 1000, lane, id=f"chord-{lane}") for lane in range(7)],
        Note(2000, 2000, 3, id="tail-tap"),
    ]
    tight_osu = export_osu(
        tight_notes,
        7,
        repo_root / "vendor" / "mapperatorinator" / "template.osu",
        audio="song.wav",
        bpm=120.0,
        offset=0,
        grid_division=12,
    )

    def fake_run(self, command, *, log_path, progress, cancelled, message, **kwargs):
        out_dir = Path(log_path).parent
        map_path = out_dir / "single.osu"
        map_path.write_text(tight_osu, encoding="utf-8-sig")
        log_path.write_text("ok\n", encoding="utf-8")
        return {"elapsed_seconds": 0.2, "peak_rss_bytes": 123456, "peak_rss_mib": 0.12, "log": "ok\n"}

    monkeypatch.setattr(V32Engine, "_run", fake_run)
    monkeypatch.setattr(V32Engine, "_seed_whisper_config_cache", lambda self, env: None)
    monkeypatch.setattr(V32Engine, "ensure_model", lambda self, variant, **kwargs: ckpt)
    # Simulate Torosu returning the same tight 1-beat LN + 7-lane chord right before final enforce_minimum_ln_gap
    monkeypatch.setattr(v32_routes, "convert_osu_text", lambda osu_text, *a, **kw: tight_osu)
    monkeypatch.setattr(v32_routes, "analyze_osu_text", lambda osu_text, *a, **kw: {"pill_count": 0})

    app = create_app(repo_root, data_root)
    client = app.test_client()
    token = re.search(r'name="manialab-token" content="([^"]+)"', client.get("/").get_data(as_text=True)).group(1)
    headers = {"X-ManiaLab-Token": token}

    wav_path = tmp_path / "song.wav"
    sr = 22050
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        buf = bytearray()
        for i in range(sr * 6):
            pos = i % (sr // 2)
            env = max(0.0, 1.0 - pos / (sr * 0.06))
            buf += struct.pack("<h", int(math.sin(2 * math.pi * 440 * i / sr) * env * 12000))
        wf.writeframes(buf)

    with wav_path.open("rb") as stream:
        pid = client.post("/api/import", data={"files": (stream, "song.wav")}, headers=headers).get_json()["id"]

    ajob = client.post(
        f"/api/projects/{pid}/analyze",
        json={"engine": "fast_timing", "settings": {"keys": 7}, "audio_shift_ms": 0},
        headers=headers,
    ).get_json()["id"]
    for _ in range(100):
        st = client.get(f"/api/jobs/{ajob}").get_json()
        if st["status"] not in ("queued", "running"):
            break
        time.sleep(0.05)
    assert st["status"] == "done"

    gjob = client.post(
        f"/api/projects/{pid}/v32-generate",
        json={
            "model_variant": "v32",
            "keys": 7,
            "keysets": [7],
            "key_layout": "7k_3_1_3",
            "preset": "hybrid_adaptive",
            "generation_strategy": "7k_to_torosu",
            "bpm": 120,
            "offset": 0,
            "division": 12,
            "audio_shift_ms": 0,
            "difficulty": 4.0,
            "hold_note_ratio": 0.4,
            "mapper_style": "mochineko",
            "pattern_composer_mode": "v32_raw",
            "vocal_boost_mode": "off",
            "vocal_gap_fill": False,
            "timing_source": "local_timing",
            "timing_confirmed": True,
        },
        headers=headers,
    ).get_json()["id"]
    for _ in range(120):
        gst = client.get(f"/api/jobs/{gjob}").get_json()
        if gst["status"] not in ("queued", "running"):
            break
        time.sleep(0.05)
    assert gst["status"] == "done", gst

    project = client.get(f"/api/projects/{pid}").get_json()
    cand = project["variants"][project["active"]]
    min_gap = cand["report"]["v32"]["minimum_ln_gap"]
    assert min_gap["gaps_repaired"] == 1
    assert min_gap["violations_after"] == 0
    assert min_gap["short_long_buckets_preserved"] is False
    assert cand["report"]["grid"]["off_grid"] == 0
    assert cand["report"]["valid"] is True

    osz = client.get(f"/api/projects/{pid}/export/osz?candidate_id={cand['candidate_id']}")
    assert osz.status_code == 200
    assert osz.data[:4] == b"PK\x03\x04"



