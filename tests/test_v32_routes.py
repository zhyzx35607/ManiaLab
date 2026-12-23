from __future__ import annotations

import ast
import hashlib
import io
import json
from datetime import timedelta
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest
from flask import Flask, jsonify

from manialab.audio_cache import sha256_file
from manialab.domain import Note, export_osu, parse_osu, sections, values
from manialab.export_routes import register_export_routes
from manialab.separation import PROFILES
from manialab.storage import Projects as ProjectStore
from manialab.task_service import ProjectTasks
from manialab.v32_engine import MODEL_SPECS, V32Engine
from manialab.v32_charts import clean_snapped_model_collisions, snap_chart_to_grid
from manialab.v32_routes import (
    _dynamic_v32_sections,
    _postprocess_generated_notes,
    _surgical_release_handover,
    build_v32_operation,
    detect_leak_radar_bookmarks,
    register_v32_routes,
    scan_local_loras,
)
from manialab.task_errors import UserVisibleTaskError


ROOT = Path(__file__).parents[1]
_FAKE_TOROSU_CALLS = []
_FAKE_LN_SHAPE_CALLS = []


def test_dynamic_v32_sections_create_distinct_neural_mode_conditions():
    structure = {"segments": [
        {"start_ms": 0, "end_ms": 10000, "role": "intro"},
        {"start_ms": 10000, "end_ms": 20000, "role": "verse"},
        {"start_ms": 20000, "end_ms": 30000, "role": "chorus"},
        {"start_ms": 30000, "end_ms": 35000, "role": "pre_chorus"},
        {"start_ms": 35000, "end_ms": 40000, "role": "chorus"},
    ]}
    shared = {
        "duration_ms": 40000,
        "difficulty": 6.0,
        "hold_note_ratio": 0.4,
        "descriptors": ["style/clean"],
        "lora_active": False,
        "force_lora_descriptors": False,
    }

    ranked = _dynamic_v32_sections(
        structure, pattern_composer_mode="ranked_composer", **shared,
    )
    release = _dynamic_v32_sections(
        structure, pattern_composer_mode="release_composer", **shared,
    )
    raw = _dynamic_v32_sections(
        structure, pattern_composer_mode="v32_raw", **shared,
    )

    assert [row["role"] for row in ranked] == [
        "intro", "verse", "chorus", "pre_chorus", "final_chorus",
    ]
    assert ranked[0]["difficulty"] < ranked[1]["difficulty"] < ranked[2]["difficulty"]
    assert [ranked[index]["difficulty"] for index in (1, 3, 2, 4)] == [
        6.0, 6.25, 6.55, 6.8,
    ]
    assert [release[index]["difficulty"] for index in (1, 3, 2, 4)] == [
        6.0, 6.25, 6.55, 6.8,
    ]
    assert ranked[0]["hold_note_ratio"] > ranked[1]["hold_note_ratio"]
    assert [row["hold_note_ratio"] for row in ranked] == [.48, .4, .4, .4, .4]
    assert [row["mania_column_temperature"] for row in ranked] == [.72, .8, .86, .82, .86]
    assert [row["mania_column_temperature"] for row in release] == [.72, .8, .86, .82, .86]
    assert ranked[-1]["difficulty"] > ranked[2]["difficulty"]
    assert release[-1]["hold_note_ratio"] > ranked[-1]["hold_note_ratio"]
    assert "style/LN release" in release[1]["descriptors"]
    assert ranked[1]["descriptors"] == ["style/clean"]
    assert raw == []

    without_user_descriptors = {**shared, "descriptors": None}
    auto_ranked = _dynamic_v32_sections(
        structure, pattern_composer_mode="ranked_composer", **without_user_descriptors,
    )
    auto_release = _dynamic_v32_sections(
        structure, pattern_composer_mode="release_composer", **without_user_descriptors,
    )
    assert all("descriptors" not in row for row in auto_ranked)
    assert "style/LN release" in auto_release[1]["descriptors"]
    assert "style/LN coordination" in auto_release[2]["descriptors"]
    assert all("year" not in row for row in auto_release)
    explicit_year = _dynamic_v32_sections(
        structure,
        pattern_composer_mode="release_composer",
        **{**without_user_descriptors, "year": 2024},
    )
    assert all(row["year"] == 2024 for row in explicit_year)

    vocal_structure = {"segments": [
        {"start_ms": 0, "end_ms": 10000, "role": "verse",
         "features": {"vocals_rms": 0.30, "total_rms": 0.40}},
        {"start_ms": 10000, "end_ms": 20000, "role": "chorus",
         "features": {"vocals_rms": 0.35, "total_rms": 0.45}},
    ]}
    vocal_release = _dynamic_v32_sections(
        vocal_structure,
        pattern_composer_mode="release_composer",
        **{**shared, "duration_ms": 20000},
    )
    assert vocal_release[0]["hold_note_ratio"] == 0.5
    assert "style/LN release" in vocal_release[0]["descriptors"]
    assert "style/LN coordination" not in vocal_release[0]["descriptors"]
    assert vocal_release[1]["hold_note_ratio"] == 0.5
    assert "style/LN coordination" in vocal_release[1]["descriptors"]
    assert "features" not in vocal_release[0]


def test_dynamic_v32_sections_respect_lora_clean_prefix_and_require_multiple_sections():
    shared = {
        "duration_ms": 20000,
        "difficulty": 5.0,
        "hold_note_ratio": 0.3,
        "pattern_composer_mode": "release_composer",
        "descriptors": ["style/clean"],
        "lora_active": True,
        "force_lora_descriptors": False,
    }
    two_sections = {"segments": [
        {"start_ms": 0, "end_ms": 10000, "role": "verse"},
        {"start_ms": 10000, "end_ms": 20000, "role": "chorus"},
    ]}
    one_section = {"segments": [
        {"start_ms": 0, "end_ms": 20000, "role": "verse"},
    ]}

    sections = _dynamic_v32_sections(two_sections, **shared)

    assert all("descriptors" not in row and "year" not in row for row in sections)
    assert _dynamic_v32_sections(one_section, **shared) == []


def test_production_section_worker_falls_back_when_engine_methods_are_stubbed(monkeypatch):
    import manialab.v32_routes as routes

    engine = object.__new__(V32Engine)
    assert routes._has_production_section_worker(engine, V32Engine) is True

    monkeypatch.setattr(engine, "generate", lambda **_kwargs: {})
    assert routes._has_production_section_worker(engine, V32Engine) is False


def test_v32_raw_skips_surgical_handover(monkeypatch):
    import manialab.v32_routes as routes

    notes = [Note(0, 0, 0), Note(500, 900, 1)]

    def forbidden(*_args, **_kwargs):
        raise AssertionError("raw mode must not move notes")

    monkeypatch.setattr(routes, "repair_release_handovers", forbidden)
    unchanged, report = _surgical_release_handover(
        notes,
        options={"pattern_composer_mode": "v32_raw", "torosu_ln_mode": "keep",
                 "anti_capsule_mode": "moderate"},
        tempo={"bpm": 120.0, "offset": 0.0, "division": 12},
        timing_points=[],
        keycount=7,
    )

    assert unchanged == notes
    assert report["enabled"] is False
    assert report["reason"] == "raw_composer_mode"


def test_v32_raw_bypasses_motifs_but_honors_explicit_capsule_mode(monkeypatch):
    import manialab.anti_capsule as anti_capsule
    import manialab.v32_motifs as motifs

    notes = [Note(0, 0, 0), Note(500, 700, 1)]
    calls = []

    def forbidden(*_args, **_kwargs):
        raise AssertionError("raw mode must not mirror or rewrite phrase lanes")

    def reduce_with_selected_mode(items, _keys, *, mode):
        calls.append(mode)
        return list(items), {"mode": mode}

    monkeypatch.setattr(motifs, "apply_motifs", forbidden)
    monkeypatch.setattr(anti_capsule, "reduce_capsules", reduce_with_selected_mode)
    result, report = _postprocess_generated_notes(
        notes,
        options={
            "pattern_composer_mode": "v32_raw",
            "motif_mode": "mirror",
            "anti_capsule_mode": "moderate",
        },
        audio=np.zeros(100, dtype=np.float32),
        sample_rate=22050,
        bpm=120,
        offset_ms=0,
        keycount=7,
        cancelled=lambda: False,
    )

    assert result == notes
    assert report["motif"]["reason"] == "raw_composer_mode"
    assert calls == ["moderate"]
    assert report["anti_capsule"]["mode"] == "moderate"


def test_snapped_collision_cleanup_can_preserve_true_ln_endpoints_for_surgical_pass():
    from manialab.v32_charts import _format_sections

    chart = _osu(6, notes=[
        Note(500, 1500, 0, id="original-ln"),
        Note(1000, 1000, 1, id="colliding-attack"),
    ])
    parts = sections(chart)
    fields = parts["HitObjects"][1].split(",")
    fields[0] = "42"
    parts["HitObjects"][1] = ",".join(fields)
    chart = _format_sections(parts)

    cleaned, report = clean_snapped_model_collisions(
        chart, model_keys=6, grid_step_ms=1, preserve_ln_endpoints=True,
    )

    notes = parse_osu(cleaned)["notes"]
    assert len(notes) == 2
    assert next(note for note in notes if note.hold).end == 1500
    assert report["preserve_ln_endpoints"] is True
    assert report["overlapping_ln_tails_trimmed"] == 0


def test_precise_offset_grid_snap_never_moves_first_notes_before_audio_start():
    chart = _osu(7, notes=[Note(0, 0, 0, id="opening-onset")])

    snapped, report = snap_chart_to_grid(
        chart,
        bpm=69.976,
        offset_ms=339,
        division=12,
    )

    note = parse_osu(snapped)["notes"][0]
    assert note.start >= 0
    assert note.start == report["adjustments"][0]["new_start_ms"]
    from manialab.timing import grid_report

    assert grid_report(
        [note], {"bpm": 69.976, "offset": 339, "division": 12},
    )["off_grid"] == 0


def _upstream_timing_event_times(reference_path: Path) -> list[int]:
    with zipfile.ZipFile(ROOT / "assets" / "mapperatorinator-source.zip") as archive:
        source = archive.read("osuT5/osuT5/dataset/osu_parser.py").decode("utf-8")
    tree = ast.parse(source)
    parser_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "OsuParser"
    )
    method = next(
        node for node in parser_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "parse_timing"
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            ),
            method,
        ],
        type_ignores=[],
    )
    namespace = {
        "timedelta": timedelta,
        "EventType": SimpleNamespace(
            TIMING_POINT="timing_point",
            MEASURE="measure",
            BEAT="beat",
        ),
    }
    exec(compile(ast.fix_missing_locations(module), "<upstream-parse-timing>", "exec"), namespace)

    parsed = parse_osu(reference_path.read_text(encoding="utf-8-sig"))

    class Beatmap:
        def __init__(self):
            self.timing_points = []
            for line in parsed["timing"]:
                fields = line.split(",")
                if len(fields) < 7:
                    continue
                ms_per_beat = float(fields[1])
                red_line = int(fields[6]) == 1
                self.timing_points.append(SimpleNamespace(
                    offset=timedelta(milliseconds=float(fields[0])),
                    bpm=60000 / ms_per_beat if red_line else None,
                    ms_per_beat=ms_per_beat,
                    meter=int(fields[2]),
                ))
            self._hit_objects = [
                SimpleNamespace(
                    time=timedelta(milliseconds=note.start),
                    **(
                        {"end_time": timedelta(milliseconds=note.end)}
                        if note.hold else {}
                    ),
                )
                for note in parsed["notes"]
            ]

        def hit_objects(self, stacking=False):
            return self._hit_objects

    namespace["Beatmap"] = Beatmap

    class Parser:
        add_timing_points = True

        @staticmethod
        def _add_group(event, time, events, event_times, _beatmap, **_kwargs):
            events.append(event)
            event_times.append(int(time.total_seconds() * 1000 + 1e-5))

    return namespace["parse_timing"](Parser(), Beatmap())[1]


def _osu(keys: int, *, audio: str = "song.wav", notes=None) -> str:
    notes = notes or [Note(500, 1500, 0, id="hold"), Note(1000, 1000, 1, id="tap")]
    return export_osu(
        notes,
        keys,
        ROOT / "vendor" / "mapperatorinator" / "template.osu",
        title="V32 fixture",
        artist="Test",
        audio=audio,
        bpm=120,
        offset=0,
        grid_division=4,
    )


class FakeEngine:
    available = True
    install_available = False
    generate_started = None
    wait_for_cancel = False
    calls = []

    @staticmethod
    def validate_options(**options):
        return V32Engine.validate_options(**options)

    def status(self):
        return {
            "available": self.available,
            "install_available": self.install_available,
        }

    def install_runtime(self, *, progress, cancelled, use_mirrors=False):
        assert not cancelled()
        self.install_use_mirrors = use_mirrors
        progress(100, "V32 推理环境已就绪")
        return {"device": "cuda", "gpu": "RTX 4050"}

    def generate(self, **kwargs):
        call = kwargs.copy()
        reference = parse_osu(
            Path(kwargs["reference_chart"]).read_text(encoding="utf-8-sig")
        )
        call["reference_keys"] = reference["keys"]
        call["reference_note_count"] = len(reference["notes"])
        call["reference_note_times"] = [
            (note.start, note.end) for note in reference["notes"]
        ]
        call["reference_timing_offset"] = float(reference["timing"][0].split(",")[0])
        self.calls.append(call)
        if self.generate_started is not None:
            self.generate_started.set()
        while self.wait_for_cancel:
            if kwargs["cancelled"]():
                raise InterruptedError("已取消，原有候选已保留")
            time.sleep(0.005)
        output = Path(kwargs["output_dir"])
        output.mkdir(parents=True, exist_ok=False)
        chart_path = output / "generated.osu"
        chart_path.write_text(_osu(kwargs["keycount"]), encoding="utf-8")
        variant = kwargs["model_variant"]
        return {
            "map": chart_path,
            "model_variant": variant,
            "model_revision": MODEL_SPECS[variant]["revision"],
            "device": {
                "device": "cpu",
                "name": "CPU",
                "memory_gib": None,
                "precision": "fp32",
                "fast_decoder_loop": False,
                "max_batch_size": 1,
                "cpu_threads": 2,
            },
            "fast_decoder_loop_active": False,
            "lora_loaded": False,
            "lora_path": None,
            "elapsed_seconds": 0.01,
            "peak_rss_bytes": 1024,
        }


class FakeSeparator:
    def __init__(self, _resources, profile):
        assert profile == "six"

    def status(self):
        return {"available": True}

    def separate(self, audio, work, progress, cancelled, *, include_beats):
        assert include_beats is False
        assert not cancelled()
        directory = Path(work) / "stems-six"
        directory.mkdir(parents=True, exist_ok=True)
        for voice in PROFILES["six"]["voices"]:
            np.save(directory / f"{voice}.npy", np.full(90000, 0.2, dtype=np.float32))
        return directory, {
            "audio_sha256": sha256_file(audio),
            "model": "fake-six-source",
            "model_sha256": "a" * 64,
            "profile": "six",
        }


@pytest.fixture
def route_app(tmp_path, monkeypatch):
    import manialab.v32_routes as routes

    original_request_options = routes._request_options

    def request_options(payload, engine):
        if "star_lock_enabled" not in payload or "paragraph_guard_enabled" not in payload:
            payload = {
                **payload,
                "star_lock_enabled": payload.get("star_lock_enabled", False),
                "paragraph_guard_enabled": payload.get("paragraph_guard_enabled", False),
            }
        return original_request_options(payload, engine)

    monkeypatch.setattr(routes, "_request_options", request_options)

    monkeypatch.setattr(routes, "Separator", FakeSeparator)
    monkeypatch.setattr(
        routes,
        "prepare_vocal_boost",
        lambda audio_path, **kwargs: SimpleNamespace(
            inference_path=Path(audio_path),
            stems={},
            sample_rate=22050,
            report={
                "requested_mode": kwargs.get("mode"),
                "effective_mode": "test_fixture",
                "cache_hit": True,
                "separation_seconds": 0.0,
                "fallback_reason": None,
                "audio_sha256": sha256_file(audio_path),
            },
        ),
    )
    monkeypatch.setattr(routes, "convert_osu_text", _fake_torosu)
    monkeypatch.setattr(
        routes,
        "ln_shape_osu_text",
        lambda text, mode: _record_ln_shape(text, mode),
    )
    _FAKE_TOROSU_CALLS.clear()
    _FAKE_LN_SHAPE_CALLS.clear()

    def fake_decode(_audio, work, *, cancelled):
        assert not cancelled()
        path = Path(work) / "preview.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"decoded test preview")
        return np.zeros(90000, dtype=np.float32)

    monkeypatch.setattr(routes, "decode", fake_decode)
    app = Flask(__name__)
    projects = ProjectStore(tmp_path / "projects")
    tasks = ProjectTasks(projects)
    project_id, project_path = projects.create()
    audio_path = project_path / "files" / "song.wav"
    audio_path.write_bytes(b"test audio bytes")
    audio_sha = hashlib.sha256(audio_path.read_bytes()).hexdigest()
    existing = {
        "candidate_id": "a" * 32,
        "mode": "audio",
        "notes": [Note(500, 500, 0, id="old").data()],
        "settings": {"keys": 10, "key_layout": "10k_5_5"},
        "bpm": 120,
        "offset": 0,
        "division": 4,
        "timing_revision": 3,
        "source_audio_sha256": audio_sha,
    }
    projects.save({
        "id": project_id,
        "mode": "audio",
        "title": "Test song",
        "artist": "Test artist",
        "audio": "song.wav",
        "original": None,
        "charts": [],
        "input_notes": [],
        "settings": {"keys": 10, "key_layout": "10k_5_5"},
        "analysis": {
            "revision": 3,
            "audio_sha256": audio_sha,
            "duration": 10,
            "tempo": {"bpm": 120, "offset": 0, "division": 4, "stable": True},
        },
        "variants": [existing],
        "active": 0,
    })
    engine = FakeEngine()
    engine.calls = []

    def current_audio(state):
        return projects.path(state["id"]) / "files" / state["audio"]

    def requested_tempo(payload, state):
        bpm = float(payload.get("bpm", 120))
        offset = float(payload.get("offset", 0))
        division = payload.get("division", 4)
        audio_shift_ms = float(payload.get("audio_shift_ms", 0))
        return {
            "bpm": bpm,
            "offset": offset,
            "division": division,
            "audio_shift_ms": audio_shift_ms,
            "meter": 4,
            "stable": (
                state["analysis"]["tempo"]["stable"]
                and bpm == 120
                and offset == 0
                and audio_shift_ms == 0
            ),
        }

    def submit(pid, operation, *, cleanup=None):
        return jsonify(tasks.submit(pid, operation, cleanup=cleanup))

    @app.errorhandler(Exception)
    def error(err):
        from werkzeug.exceptions import HTTPException

        if isinstance(err, HTTPException):
            return jsonify(error=err.description), err.code
        if isinstance(err, (ValueError, KeyError, FileNotFoundError)):
            return jsonify(error=str(err)), 400
        raise err

    register_v32_routes(
        app,
        engine=engine,
        projects=projects,
        submit=submit,
        current_audio=current_audio,
        requested_tempo=requested_tempo,
        resources=ROOT,
        task_service=tasks,
    )
    app.extensions.update(task_service=tasks, v32_engine=engine)
    register_export_routes(
        app,
        projects=projects,
        resources=ROOT,
        current_audio=current_audio,
    )

    @app.get("/api/jobs/<job_id>")
    def get_job(job_id):
        job = tasks.get(job_id)
        return (jsonify(job), 200) if job else (jsonify(error="任务不存在"), 404)

    @app.post("/api/jobs/<job_id>/cancel")
    def cancel_job(job_id):
        return (jsonify(ok=True), 200) if tasks.cancel(job_id) else (
            jsonify(error="任务不存在"), 404,
        )

    try:
        yield {
            "app": app,
            "client": app.test_client(),
            "projects": projects,
            "tasks": tasks,
            "project_id": project_id,
            "engine": engine,
            "audio_sha": audio_sha,
        }
    finally:
        tasks.shutdown()


def _fake_torosu(
    osu_text,
    keys,
    *,
    density,
    cancelled,
    **_kwargs,
):
    if cancelled():
        raise InterruptedError("Torosu 定轨已取消")
    _FAKE_TOROSU_CALLS.append({
        "keys": keys,
        "density": density,
        "keep_jacks": _kwargs.get("keep_jacks"),
        "playstyle": _kwargs.get("playstyle"),
    })
    parsed = parse_osu(osu_text)
    notes = [
        Note(
            note.start,
            note.end,
            min(keys - 1, note.lane + max(0, keys - parsed["keys"])),
            note.pitch,
            note.strength,
            note.source,
            note.id,
            note.raw,
            note.voice,
        )
        for note in parsed["notes"]
    ]
    return export_osu(notes, keys, None, original=osu_text, version=f"fake {density}")


def _record_ln_shape(osu_text, mode):
    _FAKE_LN_SHAPE_CALLS.append(mode)
    return osu_text


def _wait_job(client, job_id):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200
        job = response.json
        if job["status"] in ("done", "error", "cancelled"):
            return job
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} did not finish")


def test_v32_candidate_uses_torus_task_pipeline_and_existing_osz_export(route_app):
    client = route_app["client"]
    project_id = route_app["project_id"]
    response = client.post(
        f"/api/projects/{project_id}/v32-generate",
        json={
            "model_variant": "v32-mini",
            "generation_strategy": "7k_to_torosu_10k",
            "torosu_density": "dense",
            "difficulty": 5.5,
            "hold_note_ratio": 0.55,
            "mania_column_temperature": 1.0,
            "lora_path": "",
            "timing_confirmed": False,
        },
    )
    assert response.status_code == 200, response.json
    job = _wait_job(client, response.json["id"])
    assert job["status"] == "done", job
    assert route_app["engine"].calls[0]["keycount"] == 7
    assert route_app["engine"].calls[0]["target_keycount"] == 10
    assert route_app["engine"].calls[0]["reference_keys"] == 7
    assert route_app["engine"].calls[0]["reference_note_count"] == 1
    assert Path(route_app["engine"].calls[0]["audio_path"]) == (
        route_app["projects"].path(project_id) / "files" / "song.wav"
    )

    saved = route_app["projects"].load(project_id)
    assert saved["active"] == 1
    assert len(saved["variants"]) == 2
    candidate = saved["variants"][1]
    assert candidate["mode"] == "audio"
    assert candidate["settings"]["keys"] == 10
    assert candidate["timing_revision"] == 3
    assert candidate["source_audio_sha256"] == route_app["audio_sha"]
    assert candidate["report"]["v32"]["separation"]["profile"] == "six"
    assert candidate["report"]["v32"]["collision_cleanup"]["removed_objects"] == 0
    assert candidate["timing_source"] == "local_timing"
    assert candidate["report"]["grid"]["off_grid"] == 0
    exported = route_app["client"].get(
        f"/api/projects/{route_app['project_id']}/export/osu"
    )
    assert exported.status_code == 200, exported.json
    exported_timing = [
        line for line in parse_osu(exported.data.decode("utf-8"))["timing"]
        if line.strip()
    ]
    assert exported_timing == candidate["native_timing_points"]
    assert candidate["report"]["v32"]["torosu"]["keep_jacks"] is True
    assert candidate["report"]["v32"]["audio_input"] == "original_source"
    assert candidate["report"]["v32"]["upstream_audio_preprocessing"] == (
        "16 kHz mono (Mapperatorinator model input)"
    )
    assert candidate["report"]["v32"]["postprocess"]["motif"]["mode"] == "off"
    assert candidate["report"]["v32"]["postprocess"]["anti_capsule"]["mode"] == "off"

    osu_response = client.get(f"/api/projects/{project_id}/export/osu")
    assert osu_response.status_code == 200, osu_response.json
    parsed = parse_osu(osu_response.data.decode("utf-8"))
    assert parsed["keys"] == 10
    osz_response = client.get(f"/api/projects/{project_id}/export/osz")
    assert osz_response.status_code == 200, osz_response.json
    with zipfile.ZipFile(io.BytesIO(osz_response.data)) as archive:
        assert archive.testzip() is None
        chart_name = next(name for name in archive.namelist() if name.endswith(".osu"))
        chart = parse_osu(archive.read(chart_name).decode("utf-8"))
        assert chart["general"]["AudioFilename"] == "song.wav"
        assert [line for line in chart["timing"] if line.strip()] == [
            line for line in candidate["native_timing_points"] if line.strip()
        ]
        assert "song.wav" in archive.namelist()


def test_v32_default_anti_leak_does_two_real_route_passes_and_exports_original_audio(
    route_app, monkeypatch,
):
    import manialab.v32_routes as routes

    project_id = route_app["project_id"]
    projects = route_app["projects"]
    engine = route_app["engine"]
    gap_stems = {
        "vocals": np.full(90000, 0.3, dtype=np.float32),
        "drums": np.full(90000, 0.1, dtype=np.float32),
        "bass": np.zeros(90000, dtype=np.float32),
        "other": np.zeros(90000, dtype=np.float32),
    }

    def prepare(audio_path, **kwargs):
        return SimpleNamespace(
            inference_path=Path(audio_path),
            stems=gap_stems,
            sample_rate=22050,
            report={
                "requested_mode": kwargs["mode"],
                "effective_mode": "demucs",
                "cache_hit": True,
                "separation_seconds": 0.01,
                "fallback_reason": None,
                "audio_sha256": sha256_file(audio_path),
            },
        )

    monkeypatch.setattr(routes, "prepare_vocal_boost", prepare)
    original_generate = engine.generate

    def generate_with_gap(**kwargs):
        result = original_generate(**kwargs)
        if len(engine.calls) == 2:
            result["map"].write_text(
                _osu(
                    kwargs["keycount"],
                    notes=[Note(2000, 2000, lane=4, source="pitch", id="vocal-gap")],
                ),
                encoding="utf-8",
            )
        return result

    monkeypatch.setattr(engine, "generate", generate_with_gap)
    original_audio = projects.path(project_id) / "files" / "song.wav"
    original_digest = sha256_file(original_audio)
    response = route_app["client"].post(
        f"/api/projects/{project_id}/v32/generate",
        json={
            "preset": "hybrid_adaptive",
            "keys": 7,
            "generation_strategy": "native",
            "division": 4,
        },
    )
    assert response.status_code == 200, response.json
    result = _wait_job(route_app["client"], response.json["id"])
    assert result["status"] == "done", result
    assert len(engine.calls) == 2
    primary, vocal = engine.calls
    assert primary["timeshift_bias"] == pytest.approx(.4)
    assert vocal["timeshift_bias"] == pytest.approx(.7)
    assert vocal["difficulty"] == pytest.approx(4.5)
    assert vocal["lookback"] is None
    assert primary["reference_chart"] == vocal["reference_chart"]
    assert Path(vocal["audio_path"]).name == "vocal-gap-feed.wav"

    candidate = projects.load(project_id)["variants"][-1]
    anti_leak = candidate["report"]["v32"]["vocal_anti_leak"]
    assert anti_leak["vocal_boost"]["effective_mode"] == "demucs"
    assert anti_leak["vocal_gap_fill"]["inserted_objects"] == 1
    assert candidate["report"]["grid"]["off_grid"] == 0
    osz = route_app["client"].get(f"/api/projects/{project_id}/export/osz")
    assert osz.status_code == 200, osz.json
    with zipfile.ZipFile(io.BytesIO(osz.data)) as archive:
        assert archive.testzip() is None
        chart_name = next(name for name in archive.namelist() if name.endswith(".osu"))
        chart = parse_osu(archive.read(chart_name).decode("utf-8"))
        audio_name = chart["general"]["AudioFilename"]
        assert hashlib.sha256(archive.read(audio_name)).hexdigest() == original_digest


def test_main_vocal_and_patch_outputs_sanitize_zero_length_holds_before_route_parse(
    route_app, monkeypatch,
):
    import manialab.v32_routes as routes

    engine = route_app["engine"]
    original_generate = engine.generate
    generated_maps = 0

    def generate_with_zero_length_hold(**kwargs):
        nonlocal generated_maps
        result = original_generate(**kwargs)
        generated_maps += 1
        rows = result["map"].read_text(encoding="utf-8").splitlines()
        hit_objects = rows.index("[HitObjects]") + 1
        fields = rows[hit_objects].split(",")
        fields[3] = str(int(fields[3]) | 128)
        tail = fields[5].split(":")
        tail[0] = fields[2]
        fields[5] = ":".join(tail)
        rows[hit_objects] = ",".join(fields)
        result["map"].write_text("\n".join(rows) + "\n", encoding="utf-8")
        return result

    monkeypatch.setattr(engine, "generate", generate_with_zero_length_hold)
    stems = {
        "vocals": np.full(90000, 0.3, dtype=np.float32),
        "drums": np.full(90000, 0.1, dtype=np.float32),
        "bass": np.zeros(90000, dtype=np.float32),
        "other": np.zeros(90000, dtype=np.float32),
    }

    def prepare(audio_path, **kwargs):
        return SimpleNamespace(
            inference_path=Path(audio_path),
            stems=stems,
            sample_rate=22050,
            report={
                "requested_mode": kwargs["mode"],
                "effective_mode": "demucs",
                "cache_hit": True,
                "separation_seconds": 0.0,
                "fallback_reason": None,
                "audio_sha256": sha256_file(audio_path),
            },
        )

    monkeypatch.setattr(routes, "prepare_vocal_boost", prepare)
    monkeypatch.setattr(
        routes,
        "detect_abnormal_dropouts",
        lambda *args, **kwargs: [{
            "core_start_ms": 2000,
            "core_end_ms": 4000,
            "energy_rms": 0.2,
            "threshold_rms": 0.1,
        }],
    )
    original_parse = routes.parse_osu

    def reject_unsanitized_holds(chart):
        in_objects = False
        for line in chart.splitlines():
            if line.strip() == "[HitObjects]":
                in_objects = True
                continue
            if line.startswith("[") and line.endswith("]"):
                in_objects = False
            if not in_objects or not line.strip():
                continue
            fields = line.split(",")
            if len(fields) >= 6 and int(fields[3]) & 128:
                assert int(fields[5].split(":", 1)[0]) > int(fields[2])
        return original_parse(chart)

    monkeypatch.setattr(routes, "parse_osu", reject_unsanitized_holds)
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32/generate",
        json={
            "preset": "hybrid_adaptive",
            "keys": 7,
            "generation_strategy": "native",
            "division": 4,
            "vocal_boost_mode": "demucs",
            "vocal_gap_fill": True,
        },
    )
    assert response.status_code == 200, response.json
    result = _wait_job(route_app["client"], response.json["id"])
    assert result["status"] == "done", result
    assert generated_maps == 3
    candidate = route_app["projects"].load(route_app["project_id"])["variants"][-1]
    anti_leak = candidate["report"]["v32"]["vocal_anti_leak"]
    assert candidate["report"]["v32"]["hold_repair"]["downgraded"] == 1
    assert anti_leak["vocal_gap_fill"]["zero_length_holds_repaired"] == 1
    assert anti_leak["dropout_inpaint"]["segments"][0]["zero_length_holds_repaired"] == 1


def test_v32_ranked_options_add_kiai_without_modifying_the_original_red_line(
    route_app, monkeypatch,
):
    import manialab.v32_routes as routes

    redline = "0.000,500.00000000,4,2,0,70,1,0"
    monkeypatch.setattr(
        routes,
        "analyze_structure_arc",
        lambda *args, **kwargs: {
            "algorithm": "route-test-arc",
            "audio_source": "mixed_audio_rms_fallback",
            "segments": [{
                "role": "chorus", "start_ms": 2000.0, "end_ms": 4000.0,
                "confidence": 0.99, "evidence": ["fixture"],
            }],
            "motif_links": [],
            "timing_modified": False,
        },
    )
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32/generate",
        json={
            "preset": "hybrid_adaptive",
            "keys": 7,
            "generation_strategy": "native",
            "division": 4,
            "ranked_polish_mode": "release_focus",
            "auto_kiai": True,
        },
    )
    assert response.status_code == 200, response.json
    job = _wait_job(route_app["client"], response.json["id"])
    assert job["status"] == "done", job

    candidate = route_app["projects"].load(route_app["project_id"])["variants"][-1]
    report = candidate["report"]["v32"]
    assert report["ranked_polish_mode"] == "release_focus"
    assert report["auto_kiai_enabled"] is True
    assert report["auto_kiai"]["kiai_segments"] == 1
    assert report["ranked_polish"]["mode"] == "release_composer"
    assert report["pattern_composer_mode"] == "release_composer"
    assert candidate["bpm"] == pytest.approx(120)
    assert candidate["offset"] == pytest.approx(0)
    timing = candidate["native_timing_points"]
    assert redline in timing
    assert "2000,-100,4,2,0,100,0,1" in timing
    assert "4000,-100,4,2,0,100,0,0" in timing

    export = route_app["client"].get(
        f"/api/projects/{route_app['project_id']}/export/osu",
    )
    assert export.status_code == 200, export.json
    parsed = parse_osu(export.data.decode("utf-8"))
    assert parsed["timing"] == timing
    assert [line for line in parsed["timing"] if line.split(",")[6].strip() == "1"] == [redline]


def test_v32_star_lock_retries_once_and_keeps_only_the_closer_candidate(route_app, monkeypatch):
    from manialab import v32_difficulty

    readings = iter((
        {"stars": 2.0, "ln_ratio": 0.10, "objects": 3, "holds": 1},
        {"stars": 5.4, "ln_ratio": 0.50, "objects": 3, "holds": 1},
    ))
    monkeypatch.setattr(v32_difficulty, "measure_osu_chart", lambda _text: next(readings))
    client = route_app["client"]
    project_id = route_app["project_id"]
    response = client.post(
        f"/api/projects/{project_id}/v32-generate",
        json={
            "preset": "hybrid_adaptive",
            "model_variant": "v32-mini",
            "generation_strategy": "7k_to_torosu",
            "keys": 10,
            "difficulty": 5.5,
            "hold_note_ratio": 0.55,
            "paragraph_guard_enabled": False,
            "star_lock_enabled": True,
            "timing_confirmed": False,
        },
    )

    assert response.status_code == 200, response.json
    job = _wait_job(client, response.json["id"])
    assert job["status"] == "done", job
    assert len(route_app["engine"].calls) == 2
    state = route_app["projects"].load(project_id)
    assert len(state["variants"]) == 2
    selected = state["variants"][state["active"]]
    lock = selected["report"]["v32"]["star_lock"]
    assert lock["retry_triggered"] is True
    assert lock["selected"] == "retry"
    assert lock["initial"]["measurement"] == {"stars": 2.0, "ln_ratio": 0.1}
    assert lock["retry"]["measurement"] == {"stars": 5.4, "ln_ratio": 0.5}
    assert selected["report"]["v32"]["star_measurement"]["stars"] == 5.4


def test_fast_timing_only_project_requires_explicit_local_timing_confirmation(route_app):
    client = route_app["client"]
    project_id = route_app["project_id"]
    projects = route_app["projects"]
    state = projects.load(project_id)
    state["analysis"]["fast_timing_only"] = True
    state["analysis"]["tempo"]["stable"] = False
    projects.save(state)

    unconfirmed = client.post(
        f"/api/projects/{project_id}/v32-generate",
        json={
            "model_variant": "v32-mini",
            "generation_strategy": "7k_to_torosu",
            "keys": 10,
            "difficulty": 5.5,
            "hold_note_ratio": 0.55,
            "star_lock_enabled": False,
            "timing_confirmed": False,
        },
    )
    assert unconfirmed.status_code == 200, unconfirmed.json
    job = _wait_job(client, unconfirmed.json["id"])
    assert job["status"] == "error", job
    assert "Timing" in job["message"]
    assert route_app["engine"].calls == []

    response = client.post(
        f"/api/projects/{project_id}/v32-generate",
        json={
            "model_variant": "v32-mini",
            "generation_strategy": "7k_to_torosu",
            "keys": 10,
            "difficulty": 5.5,
            "hold_note_ratio": 0.55,
            "star_lock_enabled": False,
            "timing_confirmed": True,
        },
    )
    assert response.status_code == 200, response.json
    job = _wait_job(client, response.json["id"])
    assert job["status"] == "done", job
    saved = projects.load(project_id)
    candidate = saved["variants"][saved["active"]]
    timing = candidate["report"]["v32"]
    assert timing["fast_timing_only"] is True
    assert timing["fast_timing_only_ignored_for_clock"] is False
    assert timing["timing_source"] == "local_timing"
    assert route_app["engine"].calls[-1]["timing_source"] == "manual"
    assert timing["timing_confidence_gate_bypassed"] is True


def test_legacy_v32_auto_maps_to_local_single_redline(route_app):
    import manialab.v32_routes as routes

    options, confirmed = routes._request_options(
        {
            "timing_source": "v32_auto",
            "keys": 7,
            "generation_strategy": "native",
        },
        route_app["engine"],
    )
    assert confirmed is False
    assert options["timing_source"] == "local_timing"
    assert options["engine_timing_source"] == "manual"

    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={
            "timing_source": "v32_auto",
            "timing_confirmed": False,
            "keys": 7,
            "keysets": [7, 10],
        },
    )
    assert response.status_code == 200, response.json
    result = _wait_job(route_app["client"], response.json["id"])
    assert result["status"] == "done", result

    assert route_app["engine"].calls[-1]["timing_source"] == "manual"
    state = route_app["projects"].load(route_app["project_id"])
    candidate = state["variants"][state["active"]]
    assert candidate["timing_source"] == "local_timing"
    assert len(candidate["native_timing_points"]) == 1
    assert candidate["bpm"] == pytest.approx(120)
    assert candidate["offset"] == 0
    report = candidate["report"]["v32"]
    assert report["timing_source"] == "local_timing"
    assert report["timing_generator"] == "local_timing"
    assert report["timing_points"] == 1
    assert candidate["report"]["grid"]["off_grid"] == 0
    assert candidate["settings"]["keys"] == 10
    min_gap = candidate["report"]["v32"]["minimum_ln_gap"]
    assert min_gap["violations_after"] == 0
    exported = route_app["client"].get(
        f"/api/projects/{route_app['project_id']}/export/osu"
    )
    assert exported.status_code == 200, exported.json
    exported_timing = [
        line for line in parse_osu(exported.data.decode("utf-8"))["timing"]
        if line.strip()
    ]
    assert exported_timing == candidate["native_timing_points"]


def test_v32_super_source_is_accepted_and_preserves_its_native_timing(
    route_app, monkeypatch,
):
    import manialab.v32_routes as routes
    from manialab.v32_charts import _format_sections

    engine = route_app["engine"]
    original_generate = engine.generate

    def generate_with_variable_redlines(**kwargs):
        result = original_generate(**kwargs)
        parts = sections(_osu(kwargs["keycount"]))
        first, second = parts["HitObjects"][:2]
        first_fields = first.split(",")
        first_fields[2] = "500"
        first_fields[3] = "128"
        first_tail = first_fields[5].split(":")
        first_tail[0] = "1000"
        first_fields[5] = ":".join(first_tail)
        second_fields = second.split(",")
        second_fields[2] = "2150"
        second_fields[3] = "128"
        second_tail = second_fields[5].split(":")
        second_tail[0] = "2300"
        second_fields[5] = ":".join(second_tail)
        parts["HitObjects"] = [
            ",".join(first_fields), ",".join(second_fields),
        ]
        parts["TimingPoints"] = [
            "0.000,500.00000000,4,2,0,70,1,0",
            "2000.000,600.00000000,3,2,0,70,1,0",
            "2150,-100,4,2,0,100,0,1",
        ]
        result["map"].write_text(_format_sections(parts), encoding="utf-8")
        return result

    monkeypatch.setattr(engine, "generate", generate_with_variable_redlines)

    options, confirmed = routes._request_options(
        {
            "timing_source": "v32_super",
            "keys": 7,
            "generation_strategy": "native",
        },
        route_app["engine"],
    )
    assert confirmed is False
    assert options["timing_source"] == "v32_super"

    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={
            "timing_source": "v32_super",
            "keys": 7,
            "generation_strategy": "native",
        },
    )
    assert response.status_code == 200, response.json
    result = _wait_job(route_app["client"], response.json["id"])
    assert result["status"] == "done", result

    assert route_app["engine"].calls[-1]["timing_source"] == "v32_super"
    state = route_app["projects"].load(route_app["project_id"])
    candidate = state["variants"][state["active"]]
    assert candidate["timing_source"] == "v32_super"
    assert candidate["native_timing_points"]
    assert candidate["report"]["grid"]["native_timing"] is True
    assert candidate["report"]["grid"]["off_grid"] == 0
    assert candidate["report"]["grid"]["timing_source"] == "v32_super"
    assert candidate["report"]["grid"]["redline_count"] == 2
    assert candidate["report"]["v32"]["minimum_ln_gap"]["division"] == 4
    exported = route_app["client"].get(
        f"/api/projects/{route_app['project_id']}/export/osu"
    )
    assert exported.status_code == 200, exported.json
    assert [
        line for line in parse_osu(exported.data.decode("utf-8"))["timing"]
        if line.strip()
    ] == candidate["native_timing_points"]


def test_legacy_ranked_polish_off_maps_to_raw_composer_mode(route_app):
    from manialab import v32_routes

    options, _timing_confirmed = v32_routes._request_options(
        {"ranked_polish_mode": "off"}, route_app["engine"],
    )

    assert options["pattern_composer_mode"] == "v32_raw"
    assert options["ranked_polish_mode"] == "off"


@pytest.mark.parametrize(
    ("mode", "legacy"),
    [("ranked_composer", "balanced"),
     ("release_composer", "release_focus"),
     ("sculptural_legato", "release_focus"),
     ("sculptural_peak", "balanced"),
     ("tourney_release", "release_focus"),
     ("v32_raw", "off")],
)
def test_explicit_phrase_mode_keeps_legacy_report_alias(route_app, mode, legacy):
    from manialab import v32_routes

    options, _timing_confirmed = v32_routes._request_options(
        {"pattern_composer_mode": mode}, route_app["engine"],
    )

    assert options["pattern_composer_mode"] == mode
    assert options["ranked_polish_mode"] == legacy


def test_legacy_v32_auto_does_not_restore_neural_timing_on_octave_ambiguity(route_app):
    state = route_app["projects"].load(route_app["project_id"])
    state["analysis"]["fast_timing_only"] = True
    state["analysis"]["tempo"] = {
        "bpm": 300,
        "offset": 3,
        "stable": False,
        "candidates": [
            {"bpm": 300, "score": .5544, "coverage": .5844, "median_error_ms": 9},
            {"bpm": 150, "score": .4623, "coverage": .6332, "median_error_ms": 20},
        ],
    }
    route_app["projects"].save(state)

    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={
            "timing_source": "v32_auto",
            "timing_confirmed": True,
            "keys": 7,
            "generation_strategy": "native",
        },
    )
    assert response.status_code == 200, response.json
    job = _wait_job(route_app["client"], response.json["id"])
    assert job["status"] == "done", job
    assert route_app["engine"].calls[-1]["timing_source"] == "manual"
    assert route_app["engine"].calls[-1]["auto_timing_fallback"] is False

    state = route_app["projects"].load(route_app["project_id"])
    candidate = state["variants"][state["active"]]
    report = candidate["report"]["v32"]
    assert candidate["timing_source"] == "local_timing"
    assert report["timing_generator"] == "local_timing"
    assert report["timing_fallback"] is None
    assert len(candidate["native_timing_points"]) == 1


def test_legacy_v32_auto_uses_local_redline_if_model_output_has_no_timing(
    route_app, monkeypatch,
):
    import manialab.v32_routes as routes

    engine = route_app["engine"]
    original_generate = engine.generate

    def generate_without_timing(**kwargs):
        result = original_generate(**kwargs)
        path = Path(result["map"])
        parts = routes.sections(path.read_text(encoding="utf-8-sig"))
        parts["TimingPoints"] = []
        path.write_text(routes._format_sections(parts), encoding="utf-8")
        return result

    monkeypatch.setattr(engine, "generate", generate_without_timing)
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={
            "timing_source": "v32_auto",
            "keys": 7,
            "generation_strategy": "native",
        },
    )
    assert response.status_code == 200, response.json
    result = _wait_job(route_app["client"], response.json["id"])

    assert result["status"] == "done", result
    candidate = route_app["projects"].load(route_app["project_id"])["variants"][-1]
    assert candidate["timing_source"] == "local_timing"
    assert len(candidate["native_timing_points"]) == 1


def test_v32_local_timing_does_not_require_explicit_confirmation(route_app):
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={"timing_source": "local_timing", "timing_confirmed": False},
    )
    assert response.status_code == 200
    result = _wait_job(route_app["client"], response.json["id"])
    assert result["status"] == "done", result
    assert route_app["engine"].calls[-1]["timing_source"] == "manual"
    state = route_app["projects"].load(route_app["project_id"])
    candidate = state["variants"][state["active"]]
    assert candidate["timing_source"] == "local_timing"
    assert candidate["report"]["grid"]["off_grid"] == 0


def test_v32_zero_hitobjects_error_identifies_conditions_and_retains_inference_log(
    route_app, monkeypatch,
):
    engine = route_app["engine"]
    original_generate = engine.generate

    def generate_empty_chart(**kwargs):
        result = original_generate(**kwargs)
        chart_path = Path(result["map"])
        chart_path.write_text(
            _osu(7).split("[HitObjects]", 1)[0] + "[HitObjects]\n",
            encoding="utf-8",
        )
        log_path = Path(kwargs["output_dir"]) / "inference.log"
        log_path.write_text("empty chart fixture\n", encoding="utf-8")
        result["log"] = log_path
        return result

    monkeypatch.setattr(engine, "generate", generate_empty_chart)
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={"timing_source": "local_timing", "timing_confirmed": False},
    )
    assert response.status_code == 200, response.json
    result = _wait_job(route_app["client"], response.json["id"])

    assert result["status"] == "error"
    for expected in (
        "HitObjects", "v32-mini", "LoRA：未加载", "正向标签：未注入",
        "负向标签：未注入", "BPM：120.0", "inference.log",
    ):
        assert expected in result["message"]
    log_path = Path(result["message"].rsplit("；日志：", 1)[1])
    assert log_path.is_file()
    assert log_path.read_text(encoding="utf-8") == "empty chart fixture\n"


def test_v32_golden_defaults_are_conservative_and_explicit_style_enables_cfg(route_app):
    import manialab.v32_routes as routes

    automatic, _ = routes._request_options({"key_style": "auto"}, route_app["engine"])
    assert automatic["cfg_scale"] == 1.0
    assert automatic["timing_source"] == "local_timing"
    assert automatic["engine_timing_source"] == "manual"
    assert automatic["descriptors"] is None
    assert automatic["negative_descriptors"] is None
    assert automatic["year"] is None
    assert automatic["star_lock_enabled"] is False
    assert automatic["paragraph_guard_enabled"] is False
    assert automatic["motif_mode"] == "off"
    assert automatic["anti_capsule_mode"] == "off"

    for mode in ("off", "moderate", "strong"):
        selected, _ = routes._request_options(
            {"anti_capsule_mode": mode}, route_app["engine"],
        )
        assert selected["anti_capsule_mode"] == mode

    explicit, _ = routes._request_options(
        {"key_style": "ln_release"}, route_app["engine"],
    )
    assert explicit["cfg_scale"] == 1.5
    assert explicit["descriptors"] == ("style/LN release",)
    assert explicit["negative_descriptors"] is None
    assert explicit["year"] == 2024


def test_ranked_composer_never_retries_with_hidden_strong_capsule_mode(
    route_app, monkeypatch,
):
    import manialab.anti_capsule as anti_capsule
    import manialab.v32_routes as routes

    notes = [Note(1000, 1000, lane=0), Note(1200, 1200, lane=1)]
    reducer_modes = []

    def compose(source, **kwargs):
        return list(source), {"mode": kwargs["mode"]}

    def reduce(source, _keys, *, mode):
        reducer_modes.append(mode)
        return list(source), {"mode": mode, "pill_pairs_after": 1}

    def handover(source, **_kwargs):
        return list(source), {"lane_handover_repairs": 0, "shortened_lns": 0}

    monkeypatch.setattr(routes, "compose_ranked_phrases", compose)
    monkeypatch.setattr(routes, "repair_release_handovers", handover)
    monkeypatch.setattr(anti_capsule, "reduce_capsules", reduce)

    result, report = routes._compose_ranked_phrase_chart(
        notes,
        options={
            "pattern_composer_mode": "ranked_composer",
            "anti_capsule_mode": "moderate",
            "torosu_ln_mode": "keep",
        },
        tempo={"bpm": 150, "offset": 0, "division": 12},
        timing_points=[],
        keycount=7,
        stems={},
        sample_rate=22050,
        structure_report={},
    )

    assert result == notes
    assert reducer_modes == ["moderate", "off"]
    assert "strong" not in reducer_modes
    assert report["anti_capsule"]["mode"] == "moderate"
    assert report["final_capsule_audit"]["pill_pairs_after"] == 1
    assert report["final_handover"]["unresolved_ln_collisions"] == 0
    assert report["final_handover"]["lane_handover_repairs"] == 0


def test_v32_lora_ignores_selected_tags_unless_override_is_explicit(route_app, tmp_path):
    import manialab.v32_routes as routes

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"test")
    (adapter / "lora-manifest.json").write_text(
        json.dumps({"base_model": {"variant": "v32-mini"}}),
        encoding="utf-8",
    )
    payload = {
        "lora_path": str(adapter),
        "key_style": "ln_release",
        "positive_descriptors": ["expression/repetition"],
        "negative_filters_enabled": True,
    }

    protected, _ = routes._request_options(payload, route_app["engine"])
    assert protected["descriptors"] is None
    assert protected["negative_descriptors"] is None
    assert protected["year"] is None
    assert protected["force_lora_descriptors"] is False

    forced, _ = routes._request_options(
        {**payload, "force_lora_descriptors": True}, route_app["engine"],
    )
    assert forced["descriptors"] == (
        "expression/repetition", "style/LN release",
    )
    assert forced["negative_descriptors"] is not None
    assert forced["year"] == 2024
    assert forced["force_lora_descriptors"] is True


def test_v32_legacy_manual_timing_uses_local_single_red_line_and_real_division(route_app):
    client = route_app["client"]
    project_id = route_app["project_id"]
    response = client.post(
        f"/api/projects/{project_id}/v32-generate",
        json={
            "timing_source": "manual",
            "bpm": 150,
            "offset": 3181,
            "division": 8,
            "timing_confirmed": False,
            "star_lock_enabled": False,
        },
    )
    assert response.status_code == 200, response.json
    result = _wait_job(client, response.json["id"])
    assert result["status"] == "done", result

    engine_call = route_app["engine"].calls[-1]
    assert engine_call["timing_source"] == "manual"
    assert engine_call["reference_timing_offset"] == 3181
    state = route_app["projects"].load(project_id)
    candidate = state["variants"][state["active"]]
    assert candidate["timing_source"] == "local_timing"
    assert candidate["native_timing_points"] == [
        "3181.000,400.00000000,4,2,0,70,1,0",
    ]
    assert candidate["report"]["v32"]["minimum_ln_gap"]["division"] == 8
    assert candidate["report"]["grid"]["off_grid"] == 0


def test_v32_accepts_48_subdivision_and_persists_it(route_app):
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={"division": 48},
    )

    assert response.status_code == 200, response.json
    job = _wait_job(route_app["client"], response.json["id"])
    assert job["status"] == "done", job
    candidate = route_app["projects"].load(route_app["project_id"])["variants"][-1]
    assert candidate["division"] == 48
    assert candidate["report"]["grid"]["off_grid"] == 0
    assert candidate["report"]["v32"]["minimum_ln_gap"]["division"] == 48


def test_v32_rejects_lora_with_wrong_base_model_before_queueing(route_app, tmp_path):
    adapter = tmp_path / "mini-adapter"
    adapter.mkdir()
    (adapter / "lora-manifest.json").write_text(
        json.dumps({"base_model": {"variant": "v32-mini"}}),
        encoding="utf-8",
    )
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={"model_variant": "v32", "lora_path": str(adapter)},
    )

    assert response.status_code == 400
    assert "使用 v32-mini 底座" in response.json["error"]
    assert "当前引擎为 v32" in response.json["error"]
    assert not route_app["tasks"].has_active()
    assert route_app["engine"].calls == []


def test_v32_rejects_lora_without_verifiable_base_manifest_before_queueing(route_app, tmp_path):
    adapter = tmp_path / "legacy-adapter"
    adapter.mkdir()
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={"model_variant": "v32-mini", "lora_path": str(adapter)},
    )

    assert response.status_code == 400
    assert "缺少 lora-manifest.json" in response.json["error"]
    assert not route_app["tasks"].has_active()
    assert route_app["engine"].calls == []


def test_custom_lora_base_check_returns_match_status_without_queueing(route_app, tmp_path):
    adapter = tmp_path / "checked-adapter"
    adapter.mkdir()
    (adapter / "lora-manifest.json").write_text(
        json.dumps({"base_model": {"variant": "v32-mini"}}),
        encoding="utf-8",
    )

    matching = route_app["client"].post(
        "/api/v32/lora-check",
        json={"path": str(adapter), "model_variant": "v32-mini"},
    )
    mismatching = route_app["client"].post(
        "/api/v32/lora-check",
        json={"path": str(adapter), "model_variant": "v32"},
    )

    assert matching.status_code == 200
    assert matching.json == {"base_model": "v32-mini", "compatible": True}
    assert mismatching.status_code == 200
    assert mismatching.json == {"base_model": "v32-mini", "compatible": False}
    assert not route_app["tasks"].has_active()
    assert route_app["engine"].calls == []


def test_v32_7k_inference_is_reused_for_multiple_target_keysets(route_app):
    client = route_app["client"]
    project_id = route_app["project_id"]
    response = client.post(
        f"/api/projects/{project_id}/v32-generate",
        json={
            "preset": "hybrid_adaptive",
            "model_variant": "v32-mini",
            "generation_strategy": "7k_to_torosu",
            "keys": 7,
            "keysets": [7, 10],
            "key_layout": "7k_3_1_3",
            "difficulty": 15.0,
            "cfg_scale": 1.4,
            "hold_note_ratio": 0.3,
            "mania_column_temperature": 1.0,
            "torosu_density": "dense",
            "torosu_keep_jacks": True,
            "torosu_ln_mode": "keep",
            "metadata": {"creator": "Mapper", "version_suffix": "v4"},
        },
    )
    assert response.status_code == 200, response.json
    job = _wait_job(client, response.json["id"])
    assert job["status"] == "done", job
    assert len(route_app["engine"].calls) == 1
    inference = route_app["engine"].calls[0]
    assert inference["keycount"] == inference["target_keycount"] == 7
    assert inference["cfg_scale"] == 1.4
    assert [item["keys"] for item in _FAKE_TOROSU_CALLS] == [10]
    assert _FAKE_TOROSU_CALLS[0]["density"] == "dense"

    saved = route_app["projects"].load(project_id)
    generated = [
        item for item in saved["variants"]
        if item.get("candidate_id") != "a" * 32
    ]
    assert [item["settings"]["keys"] for item in generated] == [7, 10]
    assert all(item.get("leak_radar_bookmarks") == [] for item in generated)
    assert generated[0]["report"]["v32"]["torosu"]["retained_model_7k"] is True
    assert generated[0]["report"]["v32"]["torosu"]["density"] == "none"
    assert generated[1]["report"]["v32"]["torosu"]["density"] == "dense"
    assert all(item["report"]["v32"]["difficulty"] == 15.0 for item in generated)
    assert all(item["report"]["v32"]["cfg_scale"] == 1.4 for item in generated)
    assert [item["report"]["v32"]["target_keys"] for item in generated] == [7, 10]

    ids = ",".join(item["candidate_id"] for item in generated)
    export = client.get(
        f"/api/projects/{project_id}/export/osz?candidate_ids={ids}",
    )
    assert export.status_code == 200, export.json
    with zipfile.ZipFile(io.BytesIO(export.data)) as archive:
        assert archive.testzip() is None
        charts = [name for name in archive.namelist() if name.endswith(".osu")]
        assert len(charts) == 2
        assert sum(name.endswith("song.wav") for name in archive.namelist()) == 1
        assert {parse_osu(archive.read(name).decode("utf-8"))["keys"] for name in charts} == {7, 10}


@pytest.mark.parametrize("mode", ["sculptural_legato", "sculptural_peak", "tourney_release"])
def test_v32_sculptural_rearrange_bypasses_torosu_single_and_multi_keyset(route_app, monkeypatch, mode):
    import manialab.v32_routes as routes

    def forbidden_ranked_compose(*_args, **_kwargs):
        raise AssertionError("sculptural rearrange must not run redundant ranked_composer pass")

    monkeypatch.setattr(routes, "compose_ranked_phrases", forbidden_ranked_compose)
    client = route_app["client"]
    project_id = route_app["project_id"]
    _FAKE_TOROSU_CALLS.clear()
    response = client.post(
        f"/api/projects/{project_id}/v32-generate",
        json={
            "preset": "hybrid_adaptive",
            "model_variant": "v32-mini",
            "generation_strategy": "7k_to_torosu",
            "pattern_composer_mode": mode,
            "keys": 7,
            "keysets": [7, 10],
            "key_layout": "7k_3_1_3",
            "difficulty": 5.5,
            "cfg_scale": 1.0,
            "hold_note_ratio": 0.3,
            "mania_column_temperature": 1.0,
            "torosu_density": "dense",
            "torosu_keep_jacks": True,
            "torosu_ln_mode": "keep",
        },
    )
    assert response.status_code == 200, response.json
    job = _wait_job(client, response.json["id"])
    assert job["status"] == "done", job
    assert len(route_app["engine"].calls) == 1
    assert _FAKE_TOROSU_CALLS == []

    saved = route_app["projects"].load(project_id)
    generated = [
        item for item in saved["variants"]
        if item.get("candidate_id") != "a" * 32
    ]
    assert [item["settings"]["keys"] for item in generated] == [7, 10]
    for item, expected_keys in zip(generated, (7, 10)):
        assert item["report"]["valid"] is True
        assert item["report"]["v32"]["pattern_composer_mode"] == mode
        assert item["report"]["v32"]["torosu"]["sculptural_rearrange"] is True
        assert item["report"]["v32"]["torosu"].get("retained_model_7k") is None
        sculpt = item["report"]["v32"]["ranked_polish"]["sculptural"]
        assert sculpt["keys"] == expected_keys
        assert sculpt["algorithm"] == "v32_sculptural_rearrange_v1"
        assert sculpt["choreography_version"] == (
            "tourney_release_v7" if mode == "tourney_release" else "v2_bold_multikey"
        )
        assert sculpt["release_handover"]["surgical_fallback_applied"] is True
        assert "未经过 Torosu" in item["selection"]["message"]

    # Single non-7K target keyset also bypasses Torosu directly.
    _FAKE_TOROSU_CALLS.clear()
    single_resp = client.post(
        f"/api/projects/{project_id}/v32-generate",
        json={
            "preset": "hybrid_adaptive",
            "model_variant": "v32-mini",
            "generation_strategy": "7k_to_torosu",
            "pattern_composer_mode": mode,
            "keys": 8,
            "keysets": [8],
            "key_layout": "8k_4_4",
            "difficulty": 5.5,
            "cfg_scale": 1.0,
            "hold_note_ratio": 0.3,
            "mania_column_temperature": 1.0,
            "torosu_density": "dense",
            "torosu_keep_jacks": True,
            "torosu_ln_mode": "keep",
        },
    )
    assert single_resp.status_code == 200, single_resp.json
    single_job = _wait_job(client, single_resp.json["id"])
    assert single_job["status"] == "done", single_job
    assert _FAKE_TOROSU_CALLS == []
    saved_after = route_app["projects"].load(project_id)
    single_item = saved_after["variants"][-1]
    assert single_item["settings"]["keys"] == 8
    assert single_item["report"]["v32"]["ranked_polish"]["sculptural"]["keys"] == 8
    assert single_item["report"]["v32"]["torosu"]["sculptural_rearrange"] is True
    assert "未经过 Torosu" in single_item["selection"]["message"]


def test_v32_native_route_generates_each_selected_keyset_in_order(route_app):
    client = route_app["client"]
    project_id = route_app["project_id"]
    response = client.post(
        f"/api/projects/{project_id}/v32-generate",
        json={
            "preset": "hybrid_adaptive",
            "model_variant": "v32-mini",
            "generation_strategy": "native",
            "keys": 7,
            "keysets": [7, 10],
            "key_layout": "7k_3_1_3",
            "difficulty": 5.5,
            "cfg_scale": 1.0,
            "hold_note_ratio": 0.3,
            "mania_column_temperature": 1.0,
            "torosu_density": "dense",
            "timing_confirmed": False,
        },
    )
    assert response.status_code == 200, response.json
    job = _wait_job(client, response.json["id"])
    assert job["status"] == "done", job
    assert [call["keycount"] for call in route_app["engine"].calls] == [7, 10]
    saved = route_app["projects"].load(project_id)
    generated = [
        item for item in saved["variants"]
        if item.get("candidate_id") != "a" * 32
    ]
    assert [item["settings"]["keys"] for item in generated] == [7, 10]


def test_v32_runtime_install_uses_shared_task_queue(route_app):
    engine = route_app["engine"]
    engine.install_available = True
    submitted = route_app["client"].post(
        "/api/v32/install",
        json={"use_mirrors": True},
    )
    assert submitted.status_code == 200
    job = _wait_job(route_app["client"], submitted.json["id"])
    assert job["status"] == "done", job
    assert job["global"] is True
    assert job["result"] == {"device": "cuda", "gpu": "RTX 4050"}
    assert engine.install_use_mirrors is True
    status = route_app["client"].get(
        f"/api/v32/install/{submitted.json['id']}"
    )
    assert status.status_code == 200
    assert status.json["global"] is True
    assert route_app["client"].get("/api/v32/status").json["install_available"] is True


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"model_variant": "v31"},
        {"generation_strategy": "not-a-strategy"},
        {"torosu_density": "sparse"},
        {"difficulty": True},
        {"hold_note_ratio": 0.9},
        {"mania_column_temperature": 2.1},
        {"timing_confirmed": 1},
        {"keys": 8, "key_layout": "10k_5_5"},
        {"bpm": True},
        {"bpm": 1001},
        {"offset": 600001},
        {"division": True},
        {"division": 5},
        {"anti_capsule_mode": "max"},
        {"motif_mode": "copy-all"},
        {"leak_radar": 1},
        {"audio_shift_ms": 101},
        {"unexpected": True},
    ],
)
def test_v32_rejects_invalid_requests_before_queueing(route_app, payload):
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json=payload,
    )
    assert response.status_code == 400
    assert not route_app["tasks"].has_active()
    assert route_app["engine"].calls == []


def test_leak_radar_bookmarks_sustained_energy_inside_long_chart_gap():
    sample_rate = 22_050
    samples = np.zeros(sample_rate * 2, dtype=np.float32)
    start, end = round(.7 * sample_rate), round(1.2 * sample_rate)
    samples[start:end] = .6 * np.sin(
        2 * np.pi * 440 * np.arange(end - start) / sample_rate
    )
    notes = [Note(0, 400, 0), Note(1600, 1600, 1)]

    report = detect_leak_radar_bookmarks(samples, sample_rate, notes)

    assert report["examined_gaps"] >= 1
    assert report["bookmarks"]
    assert any(700 <= bookmark <= 1200 for bookmark in report["bookmarks"])


def test_leak_radar_ignores_quiet_long_gap():
    report = detect_leak_radar_bookmarks(
        np.zeros(22_050 * 2, dtype=np.float32),
        22_050,
        [Note(0, 400, 0), Note(1600, 1600, 1)],
    )

    assert report["bookmarks"] == []


def test_leak_radar_writes_editor_bookmarks_and_candidate_report(route_app, monkeypatch):
    import manialab.v32_routes as routes

    sample_rate = 22_050
    samples = np.zeros(sample_rate * 4, dtype=np.float32)
    start, end = round(2.0 * sample_rate), round(3.0 * sample_rate)
    samples[start:end] = .6 * np.sin(
        2 * np.pi * 440 * np.arange(end - start) / sample_rate
    )
    monkeypatch.setattr(routes, "decode", lambda *_args, **_kwargs: samples)
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={"leak_radar": True},
    )
    assert response.status_code == 200, response.json
    job = _wait_job(route_app["client"], response.json["id"])
    assert job["status"] == "done", job

    candidate = route_app["projects"].load(route_app["project_id"])["variants"][-1]
    report = candidate["report"]["v32"]["leak_radar"]
    exported = route_app["client"].get(
        f"/api/projects/{route_app['project_id']}/export/osu"
    )
    assert exported.status_code == 200
    editor = values(sections(exported.data.decode("utf-8")).get("Editor", []))
    bookmarks = [int(value) for value in editor.get("Bookmarks", "").split(",") if value]
    assert report["enabled"] is True
    assert report["bookmarks_written"] == len(bookmarks) > 0
    assert any(2000 <= bookmark <= 3000 for bookmark in bookmarks)


def test_v32_rejects_unavailable_runtime_and_requires_unstable_timing_confirmation(route_app):
    engine = route_app["engine"]
    engine.available = False
    url = f"/api/projects/{route_app['project_id']}/v32-generate"
    unavailable = route_app["client"].post(url, json={})
    assert unavailable.status_code == 400
    assert "未就绪" in unavailable.json["error"]

    engine.available = True
    state = route_app["projects"].load(route_app["project_id"])
    state["analysis"]["tempo"]["stable"] = False
    route_app["projects"].save(state)
    unstable = route_app["client"].post(url, json={"timing_source": "v32_auto"})
    assert unstable.status_code == 200
    generated = _wait_job(route_app["client"], unstable.json["id"])
    assert generated["status"] == "error", generated
    assert "Timing" in generated["message"]

    confirmed = route_app["client"].post(
        url, json={"timing_source": "v32_auto", "timing_confirmed": True},
    )
    assert confirmed.status_code == 200, confirmed.json
    generated = _wait_job(route_app["client"], confirmed.json["id"])
    assert generated["status"] == "done", generated
    assert route_app["engine"].calls[-1]["timing_source"] == "manual"
    state = route_app["projects"].load(route_app["project_id"])
    assert state["active"] == 1
    candidate = state["variants"][state["active"]]
    assert candidate["timing_source"] == "local_timing"
    assert candidate["report"]["v32"]["timing_confidence_gate_bypassed"] is True


def test_v32_rejects_stale_audio_identity(route_app):
    audio = route_app["projects"].path(route_app["project_id"]) / "files" / "song.wav"
    audio.write_bytes(b"changed after analysis")
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={},
    )
    failed = _wait_job(route_app["client"], response.json["id"])
    assert failed["status"] == "error"
    assert "不一致" in failed["message"]
    assert route_app["projects"].load(route_app["project_id"])["active"] == 0


def test_v32_cancel_keeps_candidate_history_unchanged(route_app):
    engine = route_app["engine"]
    engine.wait_for_cancel = True
    engine.generate_started = threading.Event()
    client = route_app["client"]
    submitted = client.post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={},
    )
    assert submitted.status_code == 200
    assert engine.generate_started.wait(3)
    cancelled = client.post(f"/api/jobs/{submitted.json['id']}/cancel")
    assert cancelled.status_code == 200
    job = _wait_job(client, submitted.json["id"])
    assert job["status"] == "cancelled"
    saved = route_app["projects"].load(route_app["project_id"])
    assert saved["active"] == 0
    assert [item["candidate_id"] for item in saved["variants"]] == ["a" * 32]
    remaining = route_app["projects"].path(route_app["project_id"])
    assert not [
        path for path in remaining.glob("v32-*")
        if not path.name.startswith("v32-separation-")
    ]


@pytest.mark.parametrize(
    "keys,preset,model_keys,keep_jacks,density",
    [
        (6, "rice_stream", 7, False, "dense"),
        (7, "rice_jack", 7, True, "more-dense"),
        (8, "hybrid_adaptive", 7, True, "dense"),
        (9, "ln_focus", 7, True, "dense"),
        (10, "rice_stream", 7, False, "dense"),
    ],
)
def test_v32_named_presets_emit_requested_6_to_10k_and_real_torosu_options(
    route_app, keys, preset, model_keys, keep_jacks, density,
):
    client = route_app["client"]
    project_id = route_app["project_id"]
    response = client.post(
        f"/api/projects/{project_id}/v32-generate",
        json={"preset": preset, "keys": keys, "timing_confirmed": False},
    )
    assert response.status_code == 200, response.json
    job = _wait_job(client, response.json["id"])
    assert job["status"] == "done", job
    assert route_app["engine"].calls[0]["keycount"] == model_keys
    assert route_app["engine"].calls[0]["target_keycount"] == keys
    assert route_app["engine"].calls[0]["preset"] == preset

    saved = route_app["projects"].load(project_id)
    candidate = saved["variants"][saved["active"]]
    assert candidate["settings"]["keys"] == keys
    assert candidate["report"]["v32"]["torosu"]["target_keys"] == keys
    assert candidate["report"]["v32"]["torosu"]["keep_jacks"] is keep_jacks
    assert candidate["report"]["v32"]["torosu"]["density"] == density
    assert _FAKE_TOROSU_CALLS[-1] == {
        "keys": keys,
        "density": density,
        "keep_jacks": keep_jacks,
        "playstyle": {
            6: "3+3",
            7: "3+1+3",
            8: "3+2+3",
            9: "4+1+4",
            10: "5+5",
        }[keys],
    }


def test_v32_applies_explicit_clock_and_layout_to_candidate_and_export(route_app):
    client = route_app["client"]
    project_id = route_app["project_id"]
    response = client.post(
        f"/api/projects/{project_id}/v32-generate",
        json={
            "keys": 8,
            "key_layout": "8k_4_4",
            "generation_strategy": "native",
            "bpm": 137.5,
            "offset": -40,
            "division": 6,
            "audio_shift_ms": 10,
            "timing_source": "manual",
            "timing_confirmed": True,
        },
    )
    assert response.status_code == 200, response.json
    job = _wait_job(client, response.json["id"])
    assert job["status"] == "done", job
    candidate = route_app["projects"].load(project_id)["variants"][-1]
    assert candidate["settings"]["keys"] == 8
    assert candidate["settings"]["key_layout"] == "8k_4_4"
    assert candidate["bpm"] == 137.5
    assert candidate["offset"] == -40
    assert candidate["division"] == 6
    assert candidate["audio_shift_ms"] == 10
    assert route_app["engine"].calls[0]["reference_keys"] == 8
    assert route_app["engine"].calls[0]["reference_note_count"] == 1
    assert route_app["engine"].calls[0]["reference_note_times"] == [(4082, 4082)]

    exported = client.get(f"/api/projects/{project_id}/export/osu")
    assert exported.status_code == 200, exported.json
    parsed = parse_osu(exported.data.decode("utf-8"))
    assert parsed["keys"] == 8
    assert parsed["timing"][0].split(",")[0] == "-40.000"
    assert values(sections(exported.data.decode("utf-8")).get("Editor", []))["BeatDivisor"] == "6"


def test_v32_timing_context_covers_180_second_audio_with_upstream_parser(
    route_app, monkeypatch,
):
    import manialab.v32_routes as routes

    def decode_180_seconds(_audio, work, *, cancelled):
        assert not cancelled()
        path = Path(work) / "preview.wav"
        path.write_bytes(b"decoded 180-second preview")
        return np.zeros(180 * 22050, dtype=np.float32)

    monkeypatch.setattr(routes, "decode", decode_180_seconds)
    engine = route_app["engine"]
    original_generate = engine.generate
    parsed_timing = {}

    def parse_reference(**kwargs):
        reference_path = Path(kwargs["reference_chart"])
        notes = parse_osu(reference_path.read_text(encoding="utf-8-sig"))["notes"]
        assert notes[-1].end >= 179_000
        parsed_timing["event_times"] = _upstream_timing_event_times(reference_path)
        return original_generate(**kwargs)

    monkeypatch.setattr(engine, "generate", parse_reference)
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={"timing_confirmed": True},
    )
    assert response.status_code == 200, response.json
    result = _wait_job(route_app["client"], response.json["id"])
    assert result["status"] == "done", result

    event_times = parsed_timing["event_times"]
    assert min(event_times) == 0
    assert max(event_times) >= 179_000
    assert len(event_times) >= 360
    assert max(right - left for left, right in zip(event_times, event_times[1:])) <= 500


def test_v32_route_cleans_snapped_model_collisions_and_reports_drops(
    route_app, monkeypatch,
):
    import manialab.v32_routes as routes

    model_keys = 7
    chart = _osu(model_keys)
    rows = []
    specs = [
        (0, False, 1000),
        (0, True, 2300),
        (1, True, 5000),
        (1, True, 2200),
        (2, False, 1000),
        (3, False, 1000),
        (4, False, 1000),
        (5, False, 1000),
        (6, False, 1000),
    ]
    for lane, hold, end in specs:
        x = int((lane + 0.5) * 512 / model_keys)
        rows.append(
            f"{x},192,1000,{128 if hold else 1},0,"
            f"{end}:0:0:0:0:" if hold else f"{x},192,1000,1,0,0:0:0:0:"
        )
    chart = chart.split("[HitObjects]", 1)[0] + "[HitObjects]\n" + "\n".join(rows) + "\n"

    engine = route_app["engine"]
    original_generate = engine.generate

    def generate_collision_chart(**kwargs):
        result = original_generate(**kwargs)
        Path(result["map"]).write_text(chart, encoding="utf-8")
        return result

    converted_inputs = {}
    original_convert = routes.convert_osu_text

    def capture_torosu_input(osu_text, *args, **kwargs):
        converted_inputs["notes"] = parse_osu(osu_text)["notes"]
        return original_convert(osu_text, *args, **kwargs)

    monkeypatch.setattr(engine, "generate", generate_collision_chart)
    monkeypatch.setattr(routes, "convert_osu_text", capture_torosu_input)
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={"preset": "ln_focus", "keys": 10},
    )
    assert response.status_code == 200, response.json
    result = _wait_job(route_app["client"], response.json["id"])
    assert result["status"] == "done", result

    saved = route_app["projects"].load(route_app["project_id"])
    candidate = saved["variants"][saved["active"]]
    cleanup = candidate["report"]["v32"]["collision_cleanup"]
    assert cleanup["objects_before"] == 9
    assert cleanup["objects_after"] == 7
    assert cleanup["removed_objects"] == 2
    assert cleanup["duplicate_track_objects_removed"] == 2
    assert len(converted_inputs["notes"]) == 7
    lanes_by_start = {}
    for note in converted_inputs["notes"]:
        lanes = lanes_by_start.setdefault(note.start, set())
        assert note.lane not in lanes
        lanes.add(note.lane)


def test_v32_timing_placeholder_does_not_precede_positive_first_red_line(route_app):
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={
            "bpm": 150,
            "offset": 3181,
            "timing_confirmed": True,
        },
    )
    assert response.status_code == 200, response.json
    result = _wait_job(route_app["client"], response.json["id"])
    assert result["status"] == "done", result

    call = route_app["engine"].calls[0]
    assert call["reference_timing_offset"] == 3181
    assert call["reference_note_times"] == [(4082, 4082)]
    assert call["reference_note_times"][0][0] >= call["reference_timing_offset"]


def test_v32_failed_inference_keeps_the_reported_log_path(route_app, monkeypatch):
    engine = route_app["engine"]

    def fail_inference(**kwargs):
        output = Path(kwargs["output_dir"])
        output.mkdir(parents=True)
        log_path = output / "inference.log"
        log_path.write_text("Traceback: model load failed\n", encoding="utf-8")
        raise UserVisibleTaskError("Mapperatorinator 推理失败", log_path=log_path)

    monkeypatch.setattr(engine, "generate", fail_inference)
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={"preset": "ln_focus", "keys": 10},
    )
    assert response.status_code == 200
    result = _wait_job(route_app["client"], response.json["id"])

    log_path = Path(result["message"].split("；日志：", 1)[1])
    assert result["status"] == "error"
    assert log_path.is_file()
    assert log_path.read_text(encoding="utf-8").startswith("Traceback:")


def test_v32_timing_reference_parses_with_upstream_slider(route_app, monkeypatch):
    slider = pytest.importorskip("slider")
    engine = route_app["engine"]
    original_generate = engine.generate

    def parse_upstream_reference(**kwargs):
        reference_path = Path(kwargs["reference_chart"])
        reference_text = reference_path.read_text(encoding="utf-8-sig")
        assert reference_text.count("timing-context-placeholder") == 1
        assert len(parse_osu(reference_text)["notes"]) == 1
        beatmap = slider.Beatmap.from_path(str(reference_path))
        assert beatmap is not None
        return original_generate(**kwargs)

    monkeypatch.setattr(engine, "generate", parse_upstream_reference)
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={"timing_confirmed": True},
    )
    assert response.status_code == 200, response.json
    result = _wait_job(route_app["client"], response.json["id"])
    assert result["status"] == "done", result
    assert route_app["engine"].calls[0]["reference_note_count"] == 1


def test_v32_uses_mixed_rms_fallback_when_six_stem_profile_is_unavailable(
    route_app, monkeypatch,
):
    separator = route_app["app"].extensions["v32_separator"]
    monkeypatch.setattr(separator, "status", lambda: {"available": False})
    monkeypatch.setattr(
        separator,
        "separate",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("unavailable six-stem profile must not be invoked")
        ),
    )
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={"timing_confirmed": True},
    )
    assert response.status_code == 200, response.json
    job = _wait_job(route_app["client"], response.json["id"])
    assert job["status"] == "done", job
    candidate = route_app["projects"].load(route_app["project_id"])["variants"][-1]
    assert candidate["report"]["v32"]["energy_source"] == "mixed_audio_rms"
    assert candidate["report"]["v32"]["separation"]["profile"] == "mixed_rms_fallback"
    status = route_app["client"].get("/api/v32/status")
    assert status.status_code == 200
    assert status.json["available"] is True
    assert status.json["separation_available"] is False


def test_v32_target_conversion_does_not_run_post_conversion_layout_rewrite(route_app):
    response = route_app["client"].post(
        f"/api/projects/{route_app['project_id']}/v32-generate",
        json={
            "keys": 8,
            "key_layout": "8k_4_4",
            "generation_strategy": "native",
            "timing_confirmed": True,
        },
    )
    assert response.status_code == 200, response.json
    result = _wait_job(route_app["client"], response.json["id"])
    assert result["status"] == "done", result
    candidate = route_app["projects"].load(route_app["project_id"])["variants"][-1]
    assert candidate["settings"]["key_layout"] == "8k_4_4"
    assert candidate["settings"]["layout_engine"] == "beam"
    assert candidate["report"]["v32"]["postprocess"]["torosu_target_rewrite"] is False
    assert "target_layout" not in candidate["report"]["v32"]["torosu"]
    assert _FAKE_TOROSU_CALLS[-1]["playstyle"] == "3+2+3"


def test_v32_route_and_registered_factory_share_same_operation_builder(route_app):
    assert route_app["app"].extensions["v32_operation_factory"].func is build_v32_operation


def test_v32_route_validates_and_applies_torosuln_mode(route_app):
    client = route_app["client"]
    project_id = route_app["project_id"]
    bad = client.post(
        f"/api/projects/{project_id}/v32-generate",
        json={"preset": "ln_focus", "keys": 10, "torosu_ln_mode": "unknown"},
    )
    assert bad.status_code == 400
    assert not route_app["tasks"].has_active()

    response = client.post(
        f"/api/projects/{project_id}/v32-generate",
        json={"preset": "ln_focus", "keys": 10, "torosu_ln_mode": "short_ln"},
    )
    assert response.status_code == 200
    job = _wait_job(client, response.json["id"])
    assert job["status"] == "done", job
    assert _FAKE_LN_SHAPE_CALLS == ["short_ln"]
    assert route_app["engine"].calls[0]["torosu_ln_mode"] == "short_ln"
    saved = route_app["projects"].load(project_id)
    candidate = saved["variants"][saved["active"]]
    assert candidate["report"]["v32"]["torosu"]["ln_mode"] == "short_ln"


def test_v32_route_persists_creator_preset_and_version_suffix(route_app):
    client = route_app["client"]
    project_id = route_app["project_id"]
    response = client.post(
        f"/api/projects/{project_id}/v32-generate",
        json={
            "preset": "hybrid_adaptive",
            "keys": 10,
            "metadata": {"creator": "zhyzx35607", "version_suffix": "adaptive-v1"},
        },
    )
    assert response.status_code == 200, response.json
    job = _wait_job(client, response.json["id"])
    assert job["status"] == "done", job
    candidate = route_app["projects"].load(project_id)["variants"][-1]
    assert candidate["preset"] == "hybrid_adaptive"
    assert candidate["metadata"] == {
        "creator": "zhyzx35607",
        "version_suffix": "adaptive-v1",
    }


def test_local_lora_scan_lists_only_valid_direct_child_adapters(tmp_path):
    lora_root = tmp_path / "assets" / "lora"
    valid = lora_root / "tiny"
    valid.mkdir(parents=True)
    (valid / "adapter_config.json").write_text("{}", encoding="utf-8")
    (valid / "adapter_model.safetensors").write_bytes(b"weights")
    (valid / "lora-manifest.json").write_text(
        '{"name":"LN Focus","base_model":{"variant":"v32-mini"}}',
        encoding="utf-8",
    )
    incomplete = lora_root / "incomplete"
    incomplete.mkdir()
    (incomplete / "adapter_config.json").write_text("{}", encoding="utf-8")
    nested = lora_root / "nested"
    nested.mkdir()
    hidden = nested / "child"
    hidden.mkdir()
    (hidden / "adapter_config.json").write_text("{}", encoding="utf-8")
    (hidden / "adapter_model.safetensors").write_bytes(b"weights")

    assert scan_local_loras(tmp_path) == [{
        "id": "tiny",
        "label": "LN Focus",
        "path": str(valid.resolve()),
        "base_model": "v32-mini",
        "location": "bundle",
    }]


def test_frozen_local_lora_overrides_same_named_bundled_adapter(tmp_path, monkeypatch):
    import manialab.v32_routes as routes

    monkeypatch.setattr(routes.sys, "frozen", True, raising=False)
    resources = tmp_path / "_internal"
    bundled = resources / "assets" / "lora" / "focus"
    portable = resources.parent / "assets" / "lora" / "focus"
    for directory, content in ((bundled, b"bundle"), (portable, b"portable")):
        directory.mkdir(parents=True)
        (directory / "adapter_config.json").write_text("{}", encoding="utf-8")
        (directory / "adapter_model.safetensors").write_bytes(content)

    rows = scan_local_loras(resources)

    assert len(rows) == 1
    assert rows[0]["path"] == str(portable.resolve())
    assert rows[0]["location"] == "portable"


@pytest.mark.parametrize("mode", ["sculptural_legato", "sculptural_peak", "tourney_release"])
def test_sculptural_rearrange_succeeds_without_torosu_cli(route_app, monkeypatch, mode):
    import manialab.v32_routes as routes
    from manialab.torosu_bridge import TorosuBridgeError

    def missing_cli(*_args, **_kwargs):
        raise TorosuBridgeError("Torosu CLI 尚未构建")

    monkeypatch.setattr(routes, "analyze_osu_text", missing_cli)
    client = route_app["client"]
    project_id = route_app["project_id"]
    response = client.post(
        f"/api/projects/{project_id}/v32-generate",
        json={
            "preset": "hybrid_adaptive",
            "model_variant": "v32-mini",
            "generation_strategy": "7k_to_torosu",
            "pattern_composer_mode": mode,
            "keys": 7,
            "keysets": [7],
            "key_layout": "7k_3_1_3",
            "difficulty": 5.5,
            "cfg_scale": 1.0,
            "hold_note_ratio": 0.3,
            "timing_confirmed": True,
        },
    )
    assert response.status_code == 200, response.json
    job = _wait_job(client, response.json["id"])
    assert job["status"] == "done", job
    state = route_app["projects"].load(project_id)
    cand = state["variants"][state["active"]]
    torosu = cand["report"]["v32"]["torosu"]
    assert torosu["torosu_cli_available"] is False
    assert isinstance(torosu["pill_count"], int)
