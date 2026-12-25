"""Batch generation and bundle export keep independent project identities."""
import hashlib
import io
import json
from pathlib import Path
import time
from urllib.parse import urlencode
import zipfile

import pytest

from manialab import candidate_routes
from manialab import export_routes
from manialab.arrange import parameters
from manialab.candidate_identity import new_candidate_id
from manialab.domain import Note, parse_osu
from manialab.server import create_app
from manialab.task_errors import UserVisibleTaskError


ROOT = Path(__file__).resolve().parents[1]


def _wait_job(client, job_id):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json
        if job["status"] in ("done", "error", "cancelled"):
            return job
        time.sleep(.01)
    pytest.fail(f"batch job {job_id} did not finish")


def _import_song(client, headers, name):
    content = f"synthetic local audio for {name}".encode()
    response = client.post(
        "/api/import", headers=headers,
        data={"files": (io.BytesIO(content), name)},
    )
    assert response.status_code == 200, response.json
    return response.json, content


def _set_analysis(projects, song, *, bpm=120, offset=115, stable=True, revision=3):
    state = projects.load(song["id"])
    state["audio_shift_ms"] = 22.5
    state["settings"] = parameters({"keys": 7})
    note = Note(1078, 1078, lane=0, pitch=60, source="pitch", id=f"{song['id']}-note")
    digest = hashlib.sha256(
        (projects.path(song["id"]) / "files" / state["audio"]).read_bytes()
    ).hexdigest()
    state["analysis"] = {
        "revision": revision,
        "duration": 8,
        "audio_sha256": digest,
        "candidates": [note.data()],
        "timing_attacks": [note.data()],
        "phrase_candidates": [],
        "tempo": {
            "bpm": bpm,
            "offset": offset,
            "division": 4,
            "stable": stable,
        },
        "waveform": [0] * 40,
    }
    projects.save(state)
    return digest


def _install_fake_generator(monkeypatch, calls, failures=()):
    failures = set(failures)

    def fake_generate(state, payload, prefs, tempo, progress, cancelled):
        calls.append({
            "project": state["id"],
            "settings": dict(prefs),
            "payload": dict(payload),
            "tempo": dict(tempo),
        })
        if state["title"] in failures:
            raise ValueError(f"synthetic generation failure: {state['title']}")
        note = Note(
            int(round(tempo["offset"] + 1000)),
            int(round(tempo["offset"] + 1000)),
            lane=0,
            pitch=60,
            source="pitch",
            id=f"{state['id']}-generated",
        )
        variant = {
            "candidate_id": new_candidate_id(),
            "mode": "audio",
            "timing_revision": 3,
            "settings": dict(prefs),
            "notes": [note.data()],
            "bpm": tempo["bpm"],
            "offset": tempo["offset"],
            "division": tempo["division"],
            "meter": tempo.get("meter", 4),
            "audio_shift_ms": tempo["audio_shift_ms"],
            "source_audio_sha256": state["analysis"]["audio_sha256"],
            "selection": {"structure": {"boundaries": []}},
            "report": {"valid": True, "notes": 1, "ln": 0},
        }
        state["variants"] = (state.get("variants", []) + [variant])[-8:]
        state["active"] = len(state["variants"]) - 1
        state["settings"] = dict(prefs)
        progress(90, "合成测试候选已准备")
        return variant["report"]

    monkeypatch.setattr(candidate_routes, "generate_variant", fake_generate)


def _install_batch_v32_factory(app, calls, *, fail_first=False):
    app.extensions["v32_engine"].status = lambda: {"available": True}
    failed_projects = set()

    def operation_factory(project_id, options):
        calls.append((project_id, dict(options)))

        def operation(state, progress, cancelled):
            if fail_first and project_id not in failed_projects:
                failed_projects.add(project_id)
                raise ValueError("fixture first attempt failure")
            assert not cancelled()
            note = Note(1000, 1000, lane=0, id=f"{project_id}-note")
            variant = {
                "candidate_id": new_candidate_id(),
                "mode": "audio",
                "timing_revision": 3,
                "settings": {"keys": options["keys"], "seed": 42},
                "notes": [note.data()],
                "bpm": 120,
                "offset": 115,
                "division": 4,
                "meter": 4,
                "audio_shift_ms": 22.5,
                "source_audio_sha256": state["analysis"]["audio_sha256"],
                "report": {"valid": True, "notes": 1, "ln": 0, "ln_ratio": 0},
                "v32": {"torosu": {"minijack": 0, "pill": 0}},
            }
            state["variants"] = (state.get("variants", []) + [variant])[-8:]
            state["active"] = len(state["variants"]) - 1
            progress(100, "V32 fixture complete")
            return {"candidate_id": variant["candidate_id"]}

        operation.options = options
        operation.cleanup = lambda _committed: None
        return operation

    app.extensions["v32_operation_factory"] = operation_factory


def _submit_generation(client, headers, projects, *, preset="onset_only",
                       keys=7, key_layout="7k_3_1_3", density=8,
                       division=4, timing_confirmed=False):
    return client.post(
        "/api/batch/generate",
        headers=headers,
        json={
            "projects": projects,
            "preset": preset,
            "keys": keys,
            "key_layout": key_layout,
            "density": density,
            "division": division,
            "timing_confirmed": timing_confirmed,
        },
    )


































def test_batch_v32_keeps_processing_after_a_song_fails(tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    songs = [_import_song(client, headers, f"v32-failure-{index}.wav")[0] for index in range(3)]
    projects = app.extensions["projects"]
    for song in songs:
        _set_analysis(projects, song)
    monkeypatch.setattr(app.extensions["v32_engine"], "status", lambda: {"available": True})
    calls = []
    failing_project = songs[1]["id"]

    def operation_factory(project_id, options):
        def operation(state, progress, cancelled):
            calls.append(project_id)
            assert not cancelled()
            if project_id == failing_project:
                raise ValueError("synthetic V32 item failure")
            note = Note(1000, 1000, lane=0, id=f"{project_id}-note")
            variant = {
                "candidate_id": new_candidate_id(),
                "mode": "audio",
                "timing_revision": 3,
                "settings": {"keys": options["keys"], "seed": 42},
                "notes": [note.data()],
                "bpm": 120,
                "offset": 115,
                "division": 4,
                "meter": 4,
                "audio_shift_ms": 22.5,
                "source_audio_sha256": state["analysis"]["audio_sha256"],
                "report": {"valid": True},
            }
            state["variants"] = (state.get("variants", []) + [variant])[-8:]
            state["active"] = len(state["variants"]) - 1
            return {"candidate_id": variant["candidate_id"]}

        operation.options = options
        operation.cleanup = lambda _committed: None
        return operation

    app.extensions["v32_operation_factory"] = operation_factory
    try:
        response = client.post(
            "/api/batch/generate",
            headers=headers,
            json={
                "projects": [song["id"] for song in songs],
                "preset": "rice_jack",
                "engine": "v32-mini",
                "keys": 8,
            },
        )
        assert response.status_code == 200, response.json
        assert response.json["max_parallel"] == 1
        result = _wait_job(client, response.json["id"])
        assert result["status"] == "error"
        assert [item["status"] for item in result["items"]] == ["done", "error", "done"]
        assert "synthetic V32 item failure" in result["items"][1]["message"]
        assert calls == [song["id"] for song in songs]
        assert [
            app.extensions["projects"].load(song["id"])["active"]
            for song in (songs[0], songs[2])
        ] == [0, 0]
    finally:
        app.extensions["task_service"].shutdown()


def test_batch_v32_stops_after_global_model_download_failure(tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    songs = [
        _import_song(client, headers, f"v32-global-failure-{index}.wav")[0]
        for index in range(3)
    ]
    projects = app.extensions["projects"]
    for song in songs:
        _set_analysis(projects, song)
    monkeypatch.setattr(
        app.extensions["v32_engine"],
        "status",
        lambda: {"available": True},
    )
    calls = []

    def operation_factory(project_id, _options):
        def operation(_state, _progress, _cancelled):
            calls.append(project_id)
            raise UserVisibleTaskError(
                "下载 v32-mini mania 权重失败",
                log_path=Path("D:/ManiaLab/logs/model-download.log"),
                global_failure=True,
            )

        operation.options = {}
        operation.cleanup = lambda _committed: None
        return operation

    app.extensions["v32_operation_factory"] = operation_factory
    try:
        response = client.post(
            "/api/batch/generate",
            headers=headers,
            json={
                "projects": [song["id"] for song in songs],
                "preset": "rice_jack",
                "engine": "v32-mini",
                "keys": 8,
            },
        )
        assert response.status_code == 200, response.json
        result = _wait_job(client, response.json["id"])
        assert result["status"] == "error"
        assert [item["status"] for item in result["items"]] == [
            "error", "cancelled", "cancelled",
        ]
        assert calls == [songs[0]["id"]]
        assert "下载 v32-mini mania 权重失败" in result["message"]
        assert "model-download.log" in result["message"]
    finally:
        app.extensions["task_service"].shutdown()






def test_batch_bundle_rejects_duplicate_and_missing_projects_before_writing(tmp_path):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    try:
        response = client.post(
            "/api/batch/export-osz", headers=headers,
            json={"items": [
                {"project": "a" * 32, "candidate_id": "b" * 32},
                {"project": "a" * 32, "candidate_id": "c" * 32},
            ]},
        )
        assert response.status_code == 400
        assert "重复" in response.json["error"]
    finally:
        app.extensions["task_service"].shutdown()








def test_batch_v32_accepts_tourney_release_mode(tmp_path):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    calls = []
    _install_batch_v32_factory(app, calls)
    song, _audio = _import_song(client, headers, "tourney-batch.wav")
    _set_analysis(app.extensions["projects"], song)

    try:
        submitted = client.post(
            "/api/batch/generate",
            headers=headers,
            json={
                "projects": [song["id"]],
                "preset": "ln_focus",
                "engine": "v32",
                "model_variant": "v32",
                "pattern_composer_mode": "tourney_release",
                "keys": 7,
                "keysets": [7],
                "key_layout": "7k_3_1_3",
                "difficulty": 5.5,
                "hold_note_ratio": 0.55,
                "timing_confirmed": True,
            },
        )
        assert submitted.status_code == 200, submitted.json
        result = _wait_job(client, submitted.json["id"])
        assert result["status"] == "done", result
        assert len(calls) == 1
        assert calls[0][1]["pattern_composer_mode"] == "tourney_release"
        assert calls[0][1]["ranked_polish_mode"] == "release_focus"
    finally:
        app.extensions["task_service"].shutdown()


def test_persistent_batch_pruning_evicts_oldest_by_created_at_not_job_id(tmp_path):
    from types import SimpleNamespace
    from manialab.task_service import ProjectTasks

    projects_root = tmp_path / "data" / "projects"
    projects_root.mkdir(parents=True, exist_ok=True)
    batch_dir = tmp_path / "data" / "batch-jobs"
    batch_dir.mkdir(parents=True, exist_ok=True)
    # Give the NEWEST job the lexicographically SMALLEST id to catch glob/dict order bugs.
    records = [
        ("f" * 20, 100.0),
        ("a" * 20, 300.0),
        ("c" * 20, 200.0),
    ]
    for job_id, created_at in records:
        payload = {
            "schema_version": 1,
            "job": {
                "id": job_id,
                "project": "0" * 32,
                "projects": ["0" * 32],
                "batch": True,
                "status": "done",
                "progress": 100,
                "message": "done",
                "cancel": False,
                "created_at": created_at,
                "persistent": True,
                "items": [],
            },
            "resume_spec": None,
        }
        (batch_dir / f"{job_id}.json").write_text(json.dumps(payload), encoding="utf-8")

    service = ProjectTasks(SimpleNamespace(root=projects_root), completed_job_limit=2)
    try:
        job = service.submit("0" * 32, lambda *_args: {"ok": True})
        assert job["id"]
        service.executor.shutdown(wait=True)
        remaining_ids = {p.stem for p in batch_dir.glob("*.json")}
        assert remaining_ids == {"a" * 20}
    finally:
        service.executor.shutdown(wait=True)
