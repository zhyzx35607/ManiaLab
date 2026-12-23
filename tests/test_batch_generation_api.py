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


def test_batch_generation_uses_each_song_clock_and_returns_candidate_ids(tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    calls = []
    _install_fake_generator(monkeypatch, calls)
    songs = [_import_song(client, headers, f"song-{i}.wav")[0] for i in range(2)]
    projects = app.extensions["projects"]
    _set_analysis(projects, songs[0], bpm=120, offset=115)
    _set_analysis(projects, songs[1], bpm=150, offset=207)

    try:
        response = _submit_generation(
            client, headers, [song["id"] for song in songs], density=17,
        )
        assert response.status_code == 200, response.json
        job = _wait_job(client, response.json["id"])

        assert job["status"] == "done"
        assert [item["status"] for item in job["items"]] == ["done", "done"]
        candidates = [item["result"]["candidate_id"] for item in job["items"]]
        assert all(len(candidate_id) == 32 for candidate_id in candidates)
        assert len(set(candidates)) == 2
        assert [call["tempo"]["bpm"] for call in calls] == [120, 150]
        # Each song's detected offset is shifted independently; no open-project clock leaks in.
        assert [call["tempo"]["offset"] for call in calls] == [93, 185]
        assert [call["tempo"]["audio_shift_ms"] for call in calls] == [22.5, 22.5]
        assert all(call["settings"]["keys"] == 7 for call in calls)
        assert all(call["settings"]["key_layout"] == "7k_3_1_3" for call in calls)
        assert all(call["settings"]["density"] == 17 for call in calls)
        assert all(call["settings"]["ln_ratio"] == 0 for call in calls)
        assert all(call["settings"]["phrase_ln"] == 0 for call in calls)
    finally:
        app.extensions["task_service"].shutdown()


def test_batch_generation_persists_explicit_clock_and_layout_settings(tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    calls = []
    _install_fake_generator(monkeypatch, calls)
    song, _audio = _import_song(client, headers, "explicit-clock.wav")
    _set_analysis(app.extensions["projects"], song, stable=False)

    try:
        response = client.post(
            "/api/batch/generate",
            headers=headers,
            json={
                "projects": [song["id"]],
                "preset": "onset_only",
                "keys": 8,
                "key_layout": "8k_4_4",
                "engine": "traditional",
                "bpm": 137.5,
                "offset": -40,
                "division": 6,
                "audio_shift_ms": 10,
                "timing_confirmed": True,
            },
        )
        assert response.status_code == 200, response.json
        job = _wait_job(client, response.json["id"])
        assert job["status"] == "done", job
        assert calls[0]["tempo"] == {
            "bpm": 137.5,
            "offset": -40,
            "division": 6,
            "audio_shift_ms": 10,
            "stable": False,
            "meter": 4,
        }
        task_service = app.extensions["task_service"]
        spec = task_service.batch_resume_spec(response.json["id"])
        assert spec["payload"]["key_layout"] == "8k_4_4"
        assert spec["settings"]["timing"] == {
            "bpm": 137.5,
            "offset": -40,
            "division": 6,
            "audio_shift_ms": 10,
        }
        assert task_service.get(response.json["id"])["identity"]["settings"]["shared"]["key_layout"] == "8k_4_4"
    finally:
        app.extensions["task_service"].shutdown()


def test_batch_sculptural_generation_forwards_selected_style(tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    calls = []
    _install_fake_generator(monkeypatch, calls)
    song, _audio = _import_song(client, headers, "sculptural-batch.wav")
    _set_analysis(app.extensions["projects"], song)

    try:
        submitted = client.post(
            "/api/batch/generate",
            headers=headers,
            json={
                "projects": [song["id"]],
                "preset": "hybrid_adaptive",
                "engine": "sculptural",
                "keys": 7,
                "key_layout": "7k_3_1_3",
                "difficulty": 6.7,
                "target_difficulty": 6.7,
                "sculptural_style": "legato_release",
                "timing_confirmed": True,
            },
        )
        assert submitted.status_code == 200, submitted.json
        result = _wait_job(client, submitted.json["id"])
        assert result["status"] == "done", result
        assert len(calls) == 1
        assert calls[0]["payload"]["mode"] == "sculptural"
        assert calls[0]["payload"]["sculptural_style"] == "legato_release"
        assert calls[0]["payload"]["target_difficulty"] == 6.7

        spec = app.extensions["task_service"].batch_resume_spec(submitted.json["id"])
        assert spec["payload"]["engine"] == "sculptural"
        assert spec["payload"]["sculptural_style"] == "legato_release"
        assert spec["settings"]["generation_mode"] == "sculptural"
    finally:
        app.extensions["task_service"].shutdown()


def test_batch_generation_emits_multiple_keysets_with_legacy_primary_key(tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    calls = []
    _install_fake_generator(monkeypatch, calls)
    song, _audio = _import_song(client, headers, "multi-keyset.wav")
    _set_analysis(app.extensions["projects"], song)
    try:
        response = client.post(
            "/api/batch/generate",
            headers=headers,
            json={
                "projects": [song["id"]],
                "preset": "hybrid_adaptive",
                "keys": 7,
                "keysets": [7, 10],
                "engine": "traditional",
            },
        )
        assert response.status_code == 200, response.json
        job = _wait_job(client, response.json["id"])
        assert job["status"] == "done", job
        assert [call["settings"]["keys"] for call in calls] == [7, 10]
        item_result = job["items"][0]["result"]
        assert len(item_result["candidate_ids"]) == 2
        state = app.extensions["projects"].load(song["id"])
        generated = [variant for variant in state["variants"]
                     if variant.get("candidate_id") in item_result["candidate_ids"]]
        assert [item["settings"]["keys"] for item in generated] == [7, 10]
        spec = app.extensions["task_service"].batch_resume_spec(response.json["id"])
        assert spec["settings"]["keysets"] == [7, 10]
    finally:
        app.extensions["task_service"].shutdown()


def test_resume_recovers_candidate_saved_before_item_completion_checkpoint(tmp_path, monkeypatch):
    calls = []
    _install_fake_generator(monkeypatch, calls)
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    song, _audio = _import_song(client, headers, "crash-window.wav")
    projects = app.extensions["projects"]
    _set_analysis(projects, song)
    try:
        submitted = _submit_generation(client, headers, [song["id"]])
        assert submitted.status_code == 200, submitted.json
        initial = _wait_job(client, submitted.json["id"])
        assert initial["status"] == "done"
        saved = projects.load(song["id"])
        committed_candidate = saved["variants"][saved["active"]]
        candidate_id = committed_candidate["candidate_id"]
        batch_identity = committed_candidate["batch_identity"]

        # Simulate a crash after Projects.save(candidate) but before the item
        # status/result checkpoint reached the durable batch journal.
        journal_path = (
            projects.root.parent / "batch-jobs" / f"{submitted.json['id']}.json"
        )
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
        journal["job"]["status"] = "running"
        item = journal["job"]["items"][0]
        item.update(status="running", message="正在生成", progress=57)
        item.pop("candidate_id", None)
        item.pop("result", None)
        journal_path.write_text(json.dumps(journal), encoding="utf-8")
    finally:
        app.extensions["task_service"].shutdown()

    reopened = create_app(ROOT, tmp_path)
    try:
        restored_client = reopened.test_client()
        restored_history = restored_client.get("/api/batch/jobs")
        assert restored_history.status_code == 200
        restored = next(
            row for row in restored_history.json["items"]
            if row["id"] == submitted.json["id"]
        )
        assert restored["status"] == "interrupted"
        assert restored["items"][0]["status"] == "interrupted"
        assert restored_client.get(
            f"/api/batch/jobs/{submitted.json['id']}"
        ).json["resume_available"] is True

        resumed = restored_client.post(
            f"/api/batch/jobs/{submitted.json['id']}/resume",
            headers={"X-ManiaLab-Token": reopened.config["TOKEN"]},
            json={},
        )
        assert resumed.status_code == 200, resumed.json
        final = _wait_job(restored_client, resumed.json["id"])
        assert final["status"] == "done", final
        assert final["items"][0]["status"] == "done"
        assert final["items"][0]["recovered"] is True
        assert final["items"][0]["result"]["candidate_id"] == candidate_id
        assert len(calls) == 1

        latest = reopened.extensions["projects"].load(song["id"])
        recovered = [
            candidate for candidate in latest["variants"]
            if candidate.get("batch_identity") == batch_identity
        ]
        assert len(recovered) == 1
        assert recovered[0]["candidate_id"] == candidate_id
    finally:
        reopened.extensions["task_service"].shutdown()


def test_batch_generation_requires_explicit_timing_confirmation_per_song(tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    calls = []
    _install_fake_generator(monkeypatch, calls)
    songs = [_import_song(client, headers, f"timing-{i}.wav")[0] for i in range(2)]
    projects = app.extensions["projects"]
    _set_analysis(projects, songs[0], stable=False)
    _set_analysis(projects, songs[1], stable=True)

    try:
        response = _submit_generation(client, headers, [song["id"] for song in songs])
        assert response.status_code == 200, response.json
        job = _wait_job(client, response.json["id"])
        assert job["status"] == "error"
        assert [item["status"] for item in job["items"]] == ["error", "done"]
        assert "Timing 不可靠" in job["items"][0]["message"]
        assert "timing-0" in job["items"][0]["message"]
        assert len(calls) == 1

        response = _submit_generation(
            client, headers, [song["id"] for song in songs], timing_confirmed=True,
        )
        assert response.status_code == 200, response.json
        confirmed = _wait_job(client, response.json["id"])
        assert [item["status"] for item in confirmed["items"]] == ["done", "done"]
        assert len(calls) == 3
        assert all(call["payload"]["timing_confirmed"] is True for call in calls[1:])
        assert all(call["payload"]["division"] == 4 for call in calls[1:])
    finally:
        app.extensions["task_service"].shutdown()


def test_batch_generation_isolates_generation_errors_and_validates_request(tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    calls = []
    _install_fake_generator(monkeypatch, calls, failures={"failure"})
    songs = [_import_song(client, headers, name)[0]
             for name in ("one.wav", "failure.wav", "three.wav")]
    projects = app.extensions["projects"]
    for song in songs:
        _set_analysis(projects, song)

    try:
        response = _submit_generation(
            client, headers, [song["id"] for song in songs], preset="rhythm",
        )
        assert response.status_code == 200, response.json
        job = _wait_job(client, response.json["id"])
        assert [item["status"] for item in job["items"]] == ["done", "error", "done"]
        assert job["result"] == {"done": 2, "error": 1, "cancelled": 0}
        assert "synthetic generation failure" in job["items"][1]["message"]
        assert len(job["items"][0]["result"]["candidate_id"]) == 32
        assert len(job["items"][2]["result"]["candidate_id"]) == 32
        assert 0 < job["max_parallel"] <= 1
        assert all(call["settings"]["ln_ratio"] == .25 for call in calls)

        for invalid in (
            {"projects": [songs[0]["id"], songs[0]["id"]], "preset": "onset_only", "keys": 7},
            {"projects": [songs[0]["id"], songs[2]["id"]], "preset": "unknown", "keys": 7},
            {"projects": [songs[0]["id"], songs[2]["id"]], "preset": [], "keys": 7},
            {"projects": [songs[0]["id"], songs[2]["id"]], "preset": {}, "keys": 7},
            {"projects": [songs[0]["id"], songs[2]["id"]], "preset": "onset_only", "keys": 11},
            {"projects": [f"{index:032x}" for index in range(11)],
             "preset": "onset_only", "keys": 7},
            {"projects": [f"{index:032x}" for index in range(21)],
             "preset": "onset_only", "keys": 7},
        ):
            result = client.post("/api/batch/generate", headers=headers, json=invalid)
            assert result.status_code == 400
            if len(invalid["projects"]) == 21:
                assert "1–20" in result.json["error"]

        # An analysis batch can leave a single ready song; generation still applies
        # the shared preset and produces a one-member bundle without weakening the
        # analysis route's own minimum of two.
        one = _submit_generation(client, headers, [songs[0]["id"]], preset="onset_only")
        assert one.status_code == 200, one.json
        one_job = _wait_job(client, one.json["id"])
        assert one_job["status"] == "done"
        assert len(one_job["items"]) == 1
        assert one_job["items"][0]["result"]["candidate_id"]
        assert client.post(
            "/api/batch/analyze", headers=headers,
            json={"projects": [songs[0]["id"]]},
        ).status_code == 400

        recent = client.get("/api/batch/jobs")
        assert recent.status_code == 200
        assert any(item["id"] == response.json["id"] for item in recent.json["items"])
        resumable = client.get(f"/api/batch/jobs/{response.json['id']}")
        assert resumable.status_code == 200
        assert resumable.json["resume_available"] is True
        resumed = client.post(
            f"/api/batch/jobs/{response.json['id']}/resume",
            headers=headers,
            json={},
        )
        assert resumed.status_code == 200, resumed.json
        assert [item["project"] for item in resumed.json["attempt_items"]] == [songs[1]["id"]]
        assert {item["project"] for item in resumed.json["items"]} == {
            song["id"] for song in songs
        }
        assert resumed.json["max_parallel"] == 1
        assert _wait_job(client, resumed.json["id"])["result"] == {
            "done": 0, "error": 1, "cancelled": 0,
        }
    finally:
        app.extensions["task_service"].shutdown()


def test_resume_recovers_candidate_saved_before_item_completion_checkpoint(tmp_path, monkeypatch):
    calls = []
    _install_fake_generator(monkeypatch, calls)
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    song, _audio = _import_song(client, headers, "crash-window.wav")
    projects = app.extensions["projects"]
    _set_analysis(projects, song)
    try:
        submitted = _submit_generation(client, headers, [song["id"]])
        assert submitted.status_code == 200, submitted.json
        initial = _wait_job(client, submitted.json["id"])
        assert initial["status"] == "done"
        saved = projects.load(song["id"])
        committed = saved["variants"][saved["active"]]
        candidate_id = committed["candidate_id"]
        batch_identity = committed["batch_identity"]

        # Model a process death after Projects.save(candidate) but before the
        # durable job journal marks this item done and records its result ID.
        journal_path = (
            projects.root.parent / "batch-jobs" / f"{submitted.json['id']}.json"
        )
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
        journal["job"]["status"] = "running"
        item = journal["job"]["items"][0]
        item.update(status="running", message="正在写谱", progress=57)
        item.pop("candidate_id", None)
        item.pop("result", None)
        journal_path.write_text(json.dumps(journal), encoding="utf-8")
    finally:
        app.extensions["task_service"].shutdown()

    reopened = create_app(ROOT, tmp_path)
    try:
        restored_client = reopened.test_client()
        recent = restored_client.get("/api/batch/jobs")
        assert recent.status_code == 200
        snapshot = next(
            item for item in recent.json["items"]
            if item["id"] == submitted.json["id"]
        )
        assert snapshot["status"] == "interrupted"
        assert snapshot["items"][0]["status"] == "interrupted"
        assert restored_client.get(
            f"/api/batch/jobs/{submitted.json['id']}"
        ).json["resume_available"] is True

        resumed = restored_client.post(
            f"/api/batch/jobs/{submitted.json['id']}/resume",
            headers={"X-ManiaLab-Token": reopened.config["TOKEN"]},
            json={},
        )
        assert resumed.status_code == 200, resumed.json
        result = _wait_job(restored_client, resumed.json["id"])
        assert result["status"] == "done", result
        assert result["items"][0]["status"] == "done"
        assert result["items"][0]["recovered"] is True
        assert result["items"][0]["result"]["candidate_id"] == candidate_id
        assert len(calls) == 1

        latest = reopened.extensions["projects"].load(song["id"])
        recovered = [
            item for item in latest["variants"]
            if item.get("batch_identity") == batch_identity
        ]
        assert len(recovered) == 1
        assert recovered[0]["candidate_id"] == candidate_id
    finally:
        reopened.extensions["task_service"].shutdown()


def test_repeated_batch_resume_keeps_all_completed_candidates_for_bundle(
    tmp_path, monkeypatch,
):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    songs = [
        _import_song(client, headers, f"lineage-{index}.wav")[0]
        for index in range(3)
    ]
    projects = app.extensions["projects"]
    for song in songs:
        _set_analysis(projects, song)

    failing_projects = {songs[1]["id"], songs[2]["id"]}
    calls = []

    def generate(state, payload, prefs, tempo, progress, cancelled):
        calls.append(state["title"])
        if state["id"] in failing_projects:
            raise ValueError(f"synthetic generation failure: {state['title']}")
        note = Note(
            int(round(tempo["offset"] + 1000)),
            int(round(tempo["offset"] + 1000)),
            lane=0,
            pitch=60,
            source="pitch",
            id=f"{state['id']}-lineage",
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
            "report": {"valid": True, "notes": 1, "ln": 0},
        }
        state["variants"] = (state.get("variants", []) + [variant])[-8:]
        state["active"] = len(state["variants"]) - 1
        progress(90, "lineage fixture complete")
        return variant["report"]

    monkeypatch.setattr(candidate_routes, "generate_variant", generate)
    try:
        initial = _submit_generation(
            client, headers, [song["id"] for song in songs], preset="onset_only",
        )
        assert initial.status_code == 200, initial.json
        first = _wait_job(client, initial.json["id"])
        assert [item["status"] for item in first["attempt_items"]] == [
            "done", "error", "error",
        ]

        failing_projects.remove(songs[1]["id"])
        resumed = client.post(
            f"/api/batch/jobs/{initial.json['id']}/resume",
            headers=headers,
            json={},
        )
        assert resumed.status_code == 200, resumed.json
        second = _wait_job(client, resumed.json["id"])
        assert [item["status"] for item in second["attempt_items"]] == ["done", "error"]
        assert {item["project"] for item in second["items"]} == {
            song["id"] for song in songs
        }
        assert second["resumed_from"] == initial.json["id"]

        failing_projects.clear()
        resumed_again = client.post(
            f"/api/batch/jobs/{second['id']}/resume",
            headers=headers,
            json={},
        )
        assert resumed_again.status_code == 200, resumed_again.json
        third = _wait_job(client, resumed_again.json["id"])
        assert all(item["status"] == "done" for item in third["items"])
        assert len(third["items"]) == 3
        assert third["attempt_items"][0]["project"] == songs[2]["id"]
        assert third["resume_chain"] == [initial.json["id"], second["id"]]
        assert third["view_results_available"] is True
        history = client.get("/api/batch/jobs").json["items"]
        latest_history = next(item for item in history if item["id"] == third["id"])
        assert latest_history["view_results_available"] is True
        assert latest_history["reconnect_available"] is False

        bundle = client.post(
            "/api/batch/export-osz",
            headers=headers,
            json={"items": [
                {
                    "project": item["project"],
                    "candidate_id": item["candidate_id"],
                }
                for item in third["items"]
            ]},
        )
        assert bundle.status_code == 200, bundle.json
        with zipfile.ZipFile(io.BytesIO(bundle.data)) as archive:
            assert archive.testzip() is None
            assert len(archive.namelist()) == 3
            assert all(name.endswith(".osz") for name in archive.namelist())
        assert calls.count(songs[0]["title"]) == 1
        assert calls.count(songs[1]["title"]) == 2
        assert calls.count(songs[2]["title"]) == 3
    finally:
        app.extensions["task_service"].shutdown()


def test_batch_generation_and_osz_bundle_accept_twenty_songs(tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    calls = []
    _install_fake_generator(monkeypatch, calls)
    songs = [_import_song(client, headers, f"twenty-{index}.wav")[0] for index in range(20)]
    projects = app.extensions["projects"]
    for song in songs:
        _set_analysis(projects, song)

    try:
        submitted = _submit_generation(
            client, headers, [song["id"] for song in songs],
            preset="rice_stream", keys=10, key_layout="10k_5_5",
        )
        assert submitted.status_code == 200, submitted.json
        assert len(submitted.json["items"]) == 20
        assert submitted.json["max_parallel"] == 1
        result = _wait_job(client, submitted.json["id"])
        assert result["status"] == "done"
        assert result["result"] == {"done": 20, "error": 0, "cancelled": 0}
        assert all(item["status"] == "done" for item in result["items"])
        items = [
            {"project": item["project"], "candidate_id": item["result"]["candidate_id"]}
            for item in result["items"]
        ]
        response = client.post(
            "/api/batch/export-osz", headers=headers, json={"items": items},
        )
        assert response.status_code == 200
        with zipfile.ZipFile(io.BytesIO(response.data)) as bundle:
            assert bundle.testzip() is None
            assert len(bundle.namelist()) == 20
            assert all(name.endswith(".osz") for name in bundle.namelist())
            with zipfile.ZipFile(io.BytesIO(bundle.read(bundle.namelist()[0]))) as first_osz:
                chart_name = next(name for name in first_osz.namelist() if name.endswith(".osu"))
                metadata = parse_osu(first_osz.read(chart_name).decode("utf-8"))["metadata"]
                assert metadata["Creator"] == "zhyzx35607"
                assert metadata["Version"] == "Rice Stream"
        encoded_items = ",".join(
            f"{item['project']}:{item['candidate_id']}" for item in items
        )
        direct = client.get(
            "/api/batch/export-osz?" + urlencode({"items": encoded_items}),
        )
        assert direct.status_code == 200
        with zipfile.ZipFile(io.BytesIO(direct.data)) as bundle:
            assert bundle.testzip() is None
            assert len(bundle.namelist()) == 20
        assert len(calls) == 20
        assert all(call["settings"]["ln_ratio"] > 0 for call in calls)
        assert all(call["settings"]["torosu_keep_jacks"] is False for call in calls)
    finally:
        app.extensions["task_service"].shutdown()


def test_batch_v32_uses_shared_operation_factory_and_serializes_projects(tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    songs = [_import_song(client, headers, f"v32-batch-{index}.wav")[0] for index in range(3)]
    projects = app.extensions["projects"]
    for song in songs:
        _set_analysis(projects, song)
    calls = []
    monkeypatch.setattr(app.extensions["v32_engine"], "status", lambda: {"available": True})

    def operation_factory(project_id, options):
        def operation(state, progress, cancelled):
            calls.append((project_id, dict(options)))
            assert not cancelled()
            notes = [Note(1000, 1800, 0, id=f"{project_id}-note")]
            variant = {
                "candidate_id": new_candidate_id(),
                "mode": "audio",
                "timing_revision": 3,
                "settings": {"keys": options["keys"], "seed": 42},
                "notes": [note.data() for note in notes],
                "bpm": 120,
                "offset": 115,
                "division": 4,
                "meter": 4,
                "audio_shift_ms": 22.5,
                "source_audio_sha256": state["analysis"]["audio_sha256"],
                "report": {"valid": True, "notes": 1, "ln": 1, "ln_ratio": 1},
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
    try:
        response = client.post(
            "/api/batch/generate",
            headers=headers,
            json={
                "projects": [song["id"] for song in songs],
                "preset": "ln_focus",
                "engine": "v32-mini",
                "keys": 8,
                "key_layout": "8k_4_4",
                "bpm": 137.5,
                "offset": -40,
                "division": 6,
                "audio_shift_ms": 10,
                "difficulty": 6.1,
                "cfg_scale": 1.7,
                "generation_strategy": "native",
                "hold_note_ratio": 0.6,
                "lora_path": "adapter-path",
                "torosu_ln_mode": "short_ln",
                "scribe": "zhyzx35607",
                "version_suffix": "ln-v1",
                "timing_confirmed": True,
            },
        )
        assert response.status_code == 200, response.json
        assert response.json["max_parallel"] == 1
        result = _wait_job(client, response.json["id"])
        assert result["status"] == "done"
        assert [call[0] for call in calls] == [song["id"] for song in songs]
        assert all(call[1]["keys"] == 8 for call in calls)
        assert all(call[1]["difficulty"] == 6.1 for call in calls)
        assert all(call[1]["cfg_scale"] == 1.7 for call in calls)
        assert all(call[1]["generation_strategy"] == "native" for call in calls)
        assert all(call[1]["model_variant"] == "v32-mini" for call in calls)
        assert all(call[1]["lora_path"] == "adapter-path" for call in calls)
        assert all(call[1]["torosu_ln_mode"] == "short_ln" for call in calls)
        assert all(call[1]["key_layout"] == "8k_4_4" for call in calls)
        assert all(call[1]["bpm"] == 137.5 for call in calls)
        assert all(call[1]["offset"] == -40 for call in calls)
        assert all(call[1]["division"] == 6 for call in calls)
        assert all(call[1]["audio_shift_ms"] == 10 for call in calls)
        spec = app.extensions["task_service"].batch_resume_spec(response.json["id"])
        assert spec["settings"]["key_layout"] == "8k_4_4"
        assert spec["settings"]["cfg_scale"] == 1.7
        assert spec["settings"]["generation_strategy"] == "native"
        assert spec["settings"]["timing"] == {
            "bpm": 137.5,
            "offset": -40,
            "division": 6,
            "audio_shift_ms": 10,
        }
        for song in songs:
            candidate = projects.load(song["id"])["variants"][-1]
            assert candidate["metadata"] == {
                "creator": "zhyzx35607",
                "version_suffix": "ln-v1",
            }
            assert candidate["batch_identity"]
        resumed = client.post(
            f"/api/batch/jobs/{response.json['id']}/resume",
            headers=headers,
            json={},
        )
        assert resumed.status_code == 400
        assert "没有待续跑" in resumed.json["error"]
    finally:
        app.extensions["task_service"].shutdown()


@pytest.mark.parametrize(
    ("overrides", "expected_timing", "expected_force", "expected_negative"),
    [
        (
            {
                "timing_source": "local_timing",
                "force_lora_descriptors": False,
                "positive_descriptors": [],
                "negative_filters_enabled": False,
            },
            "local_timing", False, False,
        ),
        (
            {"timing_source": "v32_super", "force_lora_descriptors": True},
            "v32_super", True, False,
        ),
        ({"timing_source": "manual"}, "local_timing", False, False),
        ({"timing_source": "v32_auto"}, "local_timing", False, False),
        ({}, "local_timing", False, False),
    ],
)
def test_batch_v32_route_accepts_frontend_timing_and_lora_contract(
    tmp_path, overrides, expected_timing, expected_force, expected_negative,
):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    song, _audio = _import_song(client, headers, "batch-contract.wav")
    _set_analysis(app.extensions["projects"], song)
    calls = []
    _install_batch_v32_factory(app, calls)
    payload = {
        "projects": [song["id"]],
        "preset": "hybrid_adaptive",
        "engine": "v32-mini",
        "keys": 7,
        "key_layout": "7k_3_1_3",
        "generation_strategy": "native",
        **overrides,
    }

    try:
        response = client.post("/api/batch/generate", headers=headers, json=payload)
        assert response.status_code == 200, response.json
        result = _wait_job(client, response.json["id"])
        assert result["status"] == "done", result
        assert len(calls) == 1
        options = calls[0][1]
        assert options["timing_source"] == expected_timing
        assert options["force_lora_descriptors"] is expected_force
        assert options["negative_filters_enabled"] is expected_negative
        if "positive_descriptors" in overrides:
            assert options["positive_descriptors"] == []

        spec = app.extensions["task_service"].batch_resume_spec(response.json["id"])
        assert spec["settings"]["timing_source"] == expected_timing
        assert spec["settings"]["force_lora_descriptors"] is expected_force
        assert spec["settings"]["negative_filters_enabled"] is expected_negative
        assert spec["payload"]["timing_source"] == expected_timing
        assert spec["payload"]["force_lora_descriptors"] is expected_force
        assert spec["payload"]["negative_filters_enabled"] is expected_negative
    finally:
        app.extensions["task_service"].shutdown()


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, {
            "timeshift_bias": 0.4,
            "vocal_boost_mode": "demucs",
            "vocal_gap_fill": True,
            "pattern_composer_mode": "ranked_composer",
            "ranked_polish_mode": "balanced",
            "auto_kiai": True,
            "anti_capsule_mode": "off",
        }),
        (
            {"anti_capsule_mode": "moderate"},
            {"anti_capsule_mode": "moderate"},
        ),
        (
            {"anti_capsule_mode": "strong"},
            {"anti_capsule_mode": "strong"},
        ),
        (
            {"timeshift_bias": 1.2, "vocal_boost_mode": "dsp", "vocal_gap_fill": False,
             "ranked_polish_mode": "release_focus", "auto_kiai": False},
            {"timeshift_bias": 1.2, "vocal_boost_mode": "dsp", "vocal_gap_fill": False,
             "pattern_composer_mode": "release_composer",
             "ranked_polish_mode": "release_focus", "auto_kiai": False},
        ),
        (
            {"timeshift_bias": -0.5, "vocal_boost_mode": "off", "vocal_gap_fill": True,
             "ranked_polish_mode": "off", "auto_kiai": True},
            {"timeshift_bias": -0.5, "vocal_boost_mode": "off", "vocal_gap_fill": True,
             "pattern_composer_mode": "v32_raw",
             "ranked_polish_mode": "off", "auto_kiai": True},
        ),
        (
            {"pattern_composer_mode": "release_composer"},
            {"pattern_composer_mode": "release_composer", "ranked_polish_mode": "release_focus"},
        ),
        (
            {"pattern_composer_mode": "sculptural_legato"},
            {"pattern_composer_mode": "sculptural_legato", "ranked_polish_mode": "release_focus"},
        ),
        (
            {"pattern_composer_mode": "sculptural_peak"},
            {"pattern_composer_mode": "sculptural_peak", "ranked_polish_mode": "balanced"},
        ),
        (
            {"pattern_composer_mode": "v32_raw"},
            {"pattern_composer_mode": "v32_raw", "ranked_polish_mode": "off"},
        ),
    ],
)
def test_batch_v32_persists_and_forwards_anti_leak_options(tmp_path, options, expected):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    song, _audio = _import_song(client, headers, "batch-anti-leak.wav")
    _set_analysis(app.extensions["projects"], song)
    calls = []
    _install_batch_v32_factory(app, calls)

    try:
        response = client.post(
            "/api/batch/generate",
            headers=headers,
            json={
                "projects": [song["id"]],
                "preset": "hybrid_adaptive",
                "engine": "v32-mini",
                "keys": 7,
                "key_layout": "7k_3_1_3",
                "generation_strategy": "native",
                **options,
            },
        )
        assert response.status_code == 200, response.json
        result = _wait_job(client, response.json["id"])
        assert result["status"] == "done", result
        assert len(calls) == 1
        for field, value in expected.items():
            assert calls[0][1][field] == value

        spec = app.extensions["task_service"].batch_resume_spec(response.json["id"])
        for field, value in expected.items():
            assert spec["settings"][field] == value
            if field != "anti_capsule_mode" or field in options:
                assert spec["payload"][field] == value
    finally:
        app.extensions["task_service"].shutdown()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("timeshift_bias", 0.45, "timeshift_bias"),
        ("timeshift_bias", 1.6, "timeshift_bias"),
        ("vocal_boost_mode", "invalid", "vocal_boost_mode"),
        ("vocal_gap_fill", 1, "vocal_gap_fill"),
        ("pattern_composer_mode", "invalid", "pattern_composer_mode"),
        ("ranked_polish_mode", "hyper", "ranked_polish_mode"),
        ("auto_kiai", 1, "auto_kiai"),
    ],
)
def test_batch_v32_rejects_invalid_anti_leak_options(tmp_path, field, value, message):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    song, _audio = _import_song(client, headers, f"invalid-{field}.wav")
    _set_analysis(app.extensions["projects"], song)
    _install_batch_v32_factory(app, [])

    try:
        response = client.post(
            "/api/batch/generate",
            headers=headers,
            json={
                "projects": [song["id"]],
                "preset": "hybrid_adaptive",
                "engine": "v32-mini",
                "keys": 7,
                "key_layout": "7k_3_1_3",
                field: value,
            },
        )
        assert response.status_code == 400
        assert message in response.json["error"]
    finally:
        app.extensions["task_service"].shutdown()


def test_batch_v32_route_rejects_non_boolean_lora_descriptor_override(tmp_path):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    song, _audio = _import_song(client, headers, "invalid-lora-override.wav")
    _set_analysis(app.extensions["projects"], song)
    _install_batch_v32_factory(app, [])

    try:
        response = client.post(
            "/api/batch/generate",
            headers=headers,
            json={
                "projects": [song["id"]],
                "preset": "hybrid_adaptive",
                "engine": "v32-mini",
                "keys": 7,
                "key_layout": "7k_3_1_3",
                "force_lora_descriptors": 1,
            },
        )
        assert response.status_code == 400
        assert "LoRA 覆盖选项必须为布尔值" in response.json["error"]
    finally:
        app.extensions["task_service"].shutdown()


@pytest.mark.parametrize("legacy_timing", ["manual", "v32_auto"])
def test_batch_resume_normalizes_legacy_timing_and_missing_lora_flags(
    tmp_path, legacy_timing,
):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    song, _audio = _import_song(client, headers, f"legacy-{legacy_timing}.wav")
    _set_analysis(app.extensions["projects"], song)
    calls = []
    _install_batch_v32_factory(app, calls, fail_first=True)
    payload = {
        "projects": [song["id"]],
        "preset": "hybrid_adaptive",
        "engine": "v32-mini",
        "keys": 7,
        "key_layout": "7k_3_1_3",
        "generation_strategy": "native",
    }

    try:
        submitted = client.post("/api/batch/generate", headers=headers, json=payload)
        assert submitted.status_code == 200, submitted.json
        failed = _wait_job(client, submitted.json["id"])
        assert failed["status"] == "error"

        task_service = app.extensions["task_service"]
        legacy_spec = task_service.batch_resume_spec(submitted.json["id"])
        legacy_spec["payload"]["timing_source"] = legacy_timing
        legacy_spec["payload"].pop("force_lora_descriptors", None)
        legacy_spec["payload"].pop("negative_filters_enabled", None)
        legacy_spec["payload"].pop("timeshift_bias", None)
        legacy_spec["payload"].pop("vocal_boost_mode", None)
        legacy_spec["payload"].pop("vocal_gap_fill", None)
        legacy_spec["payload"].pop("pattern_composer_mode", None)
        legacy_spec["payload"].pop("ranked_polish_mode", None)
        legacy_spec["payload"].pop("auto_kiai", None)
        task_service.jobs[submitted.json["id"]]["_resume_spec"] = legacy_spec
        task_service._resume_specs[submitted.json["id"]] = legacy_spec
        task_service._persist_batch_job(task_service.jobs[submitted.json["id"]])

        resumed = client.post(
            f"/api/batch/jobs/{submitted.json['id']}/resume",
            headers=headers,
            json={},
        )
        assert resumed.status_code == 200, resumed.json
        result = _wait_job(client, resumed.json["id"])
        assert result["status"] == "done", result
        assert len(calls) == 2
        assert calls[-1][1]["timing_source"] == "local_timing"
        assert calls[-1][1]["force_lora_descriptors"] is False
        assert calls[-1][1]["negative_filters_enabled"] is False
        assert calls[-1][1]["timeshift_bias"] == 0.4
        assert calls[-1][1]["vocal_boost_mode"] == "demucs"
        assert calls[-1][1]["vocal_gap_fill"] is True
        assert calls[-1][1]["pattern_composer_mode"] == "ranked_composer"
        assert calls[-1][1]["ranked_polish_mode"] == "balanced"
        assert calls[-1][1]["auto_kiai"] is True
    finally:
        app.extensions["task_service"].shutdown()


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


def test_batch_bundle_contains_only_requested_current_candidates_and_audio(tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    calls = []
    _install_fake_generator(monkeypatch, calls)
    songs_and_audio = [
        _import_song(client, headers, "same title.wav"),
        _import_song(client, headers, "same title copy.wav"),
    ]
    songs = [song for song, _ in songs_and_audio]
    projects = app.extensions["projects"]
    builder_inputs = []
    temp_dirs = []
    build_osz = export_routes._build_osz_file
    temporary_file = export_routes.tempfile.TemporaryFile

    def inspect_builder(*args, **kwargs):
        state, variant = args[3], args[4]
        builder_inputs.append((set(state), set(variant), kwargs.get("temp_dir")))
        return build_osz(*args, **kwargs)

    def inspect_temporary_file(*args, **kwargs):
        temp_dirs.append(kwargs.get("dir"))
        return temporary_file(*args, **kwargs)

    monkeypatch.setattr(export_routes, "_build_osz_file", inspect_builder)
    monkeypatch.setattr(export_routes.tempfile, "TemporaryFile", inspect_temporary_file)
    for song in songs:
        _set_analysis(projects, song)
        state = projects.load(song["id"])
        state["title"] = "same/title"
        projects.save(state)
    try:
        generated = _submit_generation(client, headers, [song["id"] for song in songs])
        assert generated.status_code == 200
        job = _wait_job(client, generated.json["id"])
        items = [
            {"project": row["project"], "candidate_id": row["result"]["candidate_id"]}
            for row in job["items"]
        ]
        response = client.post(
            "/api/batch/export-osz", headers=headers, json={"items": items},
        )
        assert response.status_code == 200, response.json
        assert len(builder_inputs) == 2
        for state_keys, variant_keys, temp_dir in builder_inputs:
            assert state_keys == {"id", "audio"}
            assert variant_keys == {"mode", "source_audio_sha256"}
            assert Path(temp_dir) == projects.root
        assert len(temp_dirs) == 3
        assert all(Path(temp_dir) == projects.root for temp_dir in temp_dirs)
        with zipfile.ZipFile(io.BytesIO(response.data)) as bundle:
            assert bundle.testzip() is None
            names = bundle.namelist()
            assert len(names) == 2
            assert len(set(name.casefold() for name in names)) == 2
            for name, (song, audio) in zip(names, songs_and_audio):
                assert name.endswith(".osz")
                assert "/" not in name and "\\" not in name
                with zipfile.ZipFile(io.BytesIO(bundle.read(name))) as osz:
                    assert osz.testzip() is None
                    chart_name = next(
                        member for member in osz.namelist() if member.endswith(".osu")
                    )
                    audio_name = parse_osu(osz.read(chart_name).decode("utf-8"))[
                        "general"
                    ]["AudioFilename"]
                    assert osz.read(audio_name) == audio
                    parsed = parse_osu(osz.read(chart_name).decode("utf-8"))
                    assert parsed["metadata"]["Title"] in {"same title", "same title copy"}
                    assert len(parsed["notes"]) == 1

        # A previously valid candidate cannot silently resolve to the newly selected variant.
        first_project = items[0]["project"]
        state = projects.load(first_project)
        current = state["variants"][state["active"]]
        replacement = dict(current)
        replacement.pop("candidate_id")
        replacement["notes"] = [Note(2000, 2000, lane=1, source="pitch", id="replacement").data()]
        state["variants"].append(replacement)
        state["active"] = len(state["variants"]) - 1
        projects.save(state)
        stale = client.post(
            "/api/batch/export-osz", headers=headers, json={"items": items},
        )
        assert stale.status_code == 400
        assert "不是当前候选" in stale.json["error"]
    finally:
        app.extensions["task_service"].shutdown()


def test_completed_batch_items_export_while_other_batch_item_is_running(tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    _install_fake_generator(monkeypatch, [])
    songs = [_import_song(client, headers, f"live-export-{index}.wav")[0]
             for index in range(3)]
    projects = app.extensions["projects"]
    for song in songs:
        _set_analysis(projects, song)
    service = app.extensions["task_service"]

    try:
        generated = _submit_generation(client, headers, [song["id"] for song in songs[:2]])
        assert generated.status_code == 200, generated.json
        completed = _wait_job(client, generated.json["id"])
        assert all(item["status"] == "done" for item in completed["items"])

        first_id = completed["items"][0]["result"]["candidate_id"]
        second_first_id = completed["items"][1]["result"]["candidate_id"]
        second_state = projects.load(songs[1]["id"])
        second_variant = dict(second_state["variants"][second_state["active"]])
        second_variant.pop("candidate_id")
        second_variant["settings"] = dict(
            second_variant["settings"], keys=10, key_layout="10k_5_5",
        )
        second_state["variants"].append(second_variant)
        projects.save(second_state)
        second_state = projects.load(songs[1]["id"])
        second_ids = [second_first_id, second_state["variants"][-1]["candidate_id"]]

        with service.lock:
            service.jobs["live-batch"] = {
                "id": "live-batch",
                "project": songs[0]["id"],
                "projects": [song["id"] for song in songs],
                "batch": True,
                "status": "running",
                "items": [
                    {"project": songs[0]["id"], "status": "done"},
                    {"project": songs[1]["id"], "status": "done"},
                    {"project": songs[2]["id"], "status": "running"},
                ],
            }

        assert service.has_active_for(songs[0]["id"]) is False
        assert service.has_active_for(songs[1]["id"]) is False
        assert service.has_active_for(songs[2]["id"]) is True

        one_chart = client.get(
            f"/api/projects/{songs[0]['id']}/export/osz",
            query_string={"candidate_id": first_id},
        )
        assert one_chart.status_code == 200, one_chart.json
        with zipfile.ZipFile(io.BytesIO(one_chart.data)) as archive:
            assert archive.testzip() is None
            assert len([name for name in archive.namelist() if name.endswith(".osu")]) == 1

        two_charts = client.get(
            f"/api/projects/{songs[1]['id']}/export/osz",
            query_string={"candidate_ids": ",".join(second_ids)},
        )
        assert two_charts.status_code == 200, two_charts.json
        with zipfile.ZipFile(io.BytesIO(two_charts.data)) as archive:
            assert archive.testzip() is None
            assert len([name for name in archive.namelist() if name.endswith(".osu")]) == 2

        partial_items = [
            {"project": songs[0]["id"], "candidate_id": first_id},
            {"project": songs[1]["id"], "candidate_ids": second_ids},
        ]
        for endpoint in ("/api/batch/export-osz", "/api/batch/export-pack"):
            partial = client.post(
                endpoint, headers=headers, json={"items": partial_items},
            )
            assert partial.status_code == 200, partial.json
            with zipfile.ZipFile(io.BytesIO(partial.data)) as archive:
                assert archive.testzip() is None
                if endpoint.endswith("export-osz"):
                    assert len(archive.namelist()) == 2
                    difficulty_counts = []
                    for name in archive.namelist():
                        with zipfile.ZipFile(io.BytesIO(archive.read(name))) as nested:
                            assert nested.testzip() is None
                            difficulty_counts.append(len([
                                member for member in nested.namelist()
                                if member.endswith(".osu")
                            ]))
                    assert sorted(difficulty_counts) == [1, 2]
                else:
                    assert len([name for name in archive.namelist() if name.endswith(".osu")]) == 3

        blocked = client.post(
            "/api/batch/export-osz", headers=headers,
            json={"items": [{
                "project": songs[2]["id"],
                "candidate_id": "f" * 32,
            }]},
        )
        assert blocked.status_code == 400
        assert "正在运行" in blocked.json["error"]
    finally:
        with service.lock:
            service.jobs.pop("live-batch", None)
        service.shutdown()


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


def test_batch_bundle_direct_get_download_is_candidate_bound_and_rejects_bad_list(
        tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    calls = []
    _install_fake_generator(monkeypatch, calls)
    song, audio = _import_song(client, headers, "direct-download.wav")
    projects = app.extensions["projects"]
    _set_analysis(projects, song)
    try:
        submitted = _submit_generation(client, headers, [song["id"]])
        assert submitted.status_code == 200
        job = _wait_job(client, submitted.json["id"])
        row = job["items"][0]
        value = f'{row["project"]}:{row["result"]["candidate_id"]}'
        query = urlencode({"items": value})
        response = client.get(f"/api/batch/export-osz?{query}")
        assert response.status_code == 200
        assert response.headers["Content-Disposition"].startswith("attachment;")
        assert "filename*=UTF-8''ManiaLab-" in response.headers["Content-Disposition"]
        with zipfile.ZipFile(io.BytesIO(response.data)) as bundle:
            assert bundle.testzip() is None
            nested = zipfile.ZipFile(io.BytesIO(bundle.read(bundle.namelist()[0])))
            assert nested.testzip() is None
            chart_name = next(name for name in nested.namelist() if name.endswith(".osu"))
            audio_name = parse_osu(nested.read(chart_name).decode("utf-8"))[
                "general"
            ]["AudioFilename"]
            assert nested.read(audio_name) == audio
        assert client.get("/api/batch/export-osz?items=malformed").status_code == 400
        assert client.post(
            "/api/batch/export-osz", headers=headers,
            json={"items": [{"project": row["project"],
                             "candidate_id": "f" * 32}]},
        ).status_code == 400
    finally:
        app.extensions["task_service"].shutdown()


def test_batch_pack_exports_one_osz_with_unique_audio_and_valid_references(tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    _install_fake_generator(monkeypatch, [])
    songs_and_audio = [_import_song(client, headers, "audio.wav") for _ in range(2)]
    projects = app.extensions["projects"]
    try:
        for song, _ in songs_and_audio:
            _set_analysis(projects, song)
        generated = _submit_generation(client, headers, [song["id"] for song, _ in songs_and_audio])
        assert generated.status_code == 200
        job = _wait_job(client, generated.json["id"])
        items = [{"project": row["project"], "candidate_id": row["result"]["candidate_id"]}
                 for row in job["items"]]
        response = client.post("/api/batch/export-pack", headers=headers, json={"items": items})
        assert response.status_code == 200, response.json
        assert response.headers["Content-Disposition"].endswith("ManiaLab-Pack.osz")
        with zipfile.ZipFile(io.BytesIO(response.data)) as pack:
            assert pack.testzip() is None
            charts = [name for name in pack.namelist() if name.endswith(".osu")]
            assert len(charts) == 2 and all(name != "ManiaLab.osu" for name in charts)
            assert len(set(name.casefold() for name in charts)) == 2
            audio_names = []
            for chart_name in charts:
                parsed = parse_osu(pack.read(chart_name).decode("utf-8"))
                audio_name = parsed["general"]["AudioFilename"]
                audio_names.append(audio_name)
                assert audio_name in pack.namelist()
                assert hashlib.sha256(pack.read(audio_name)).hexdigest() in {
                    hashlib.sha256(audio).hexdigest() for _, audio in songs_and_audio
                }
                assert pack.testzip() is None
            assert len(set(name.casefold() for name in audio_names)) == 2
        independent = client.post("/api/batch/export-osz", headers=headers, json={"items": items})
        assert independent.status_code == 200
        with zipfile.ZipFile(io.BytesIO(independent.data)) as bundle:
            assert len(bundle.namelist()) == 2
    finally:
        app.extensions["task_service"].shutdown()


def test_batch_exports_all_keysets_for_each_song_in_pack_and_individual_osz(tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    _install_fake_generator(monkeypatch, [])
    song, audio = _import_song(client, headers, "multi-export.wav")
    projects = app.extensions["projects"]
    _set_analysis(projects, song)
    try:
        generated = _submit_generation(client, headers, [song["id"]])
        assert generated.status_code == 200
        job = _wait_job(client, generated.json["id"])
        first_id = job["items"][0]["result"]["candidate_id"]
        state = projects.load(song["id"])
        first = next(item for item in state["variants"] if item["candidate_id"] == first_id)
        first["settings"] = dict(first["settings"], keys=6, key_layout="6k_3_3")
        first.update(bpm=120, offset=0, division=4, notes=[
            Note(1000, 1000, lane=0, source="pitch", id="first").data(),
        ])
        second = dict(first)
        second.pop("candidate_id")
        second["settings"] = dict(second["settings"], keys=7, key_layout="7k_3_1_3")
        second["notes"] = [Note(2000, 2000, lane=2, source="pitch", id="second").data()]
        state["variants"].append(second)
        projects.save(state)
        variants = projects.load(song["id"])["variants"]
        ids = [
            next(item["candidate_id"] for item in variants if item.get("settings", {}).get("keys") == key)
            for key in (6, 7)
        ]
        items = [{"project": song["id"], "candidate_ids": ids}]

        for route in ("/api/batch/export-pack", "/api/batch/export-osz"):
            response = client.post(route, headers=headers, json={"items": items})
            assert response.status_code == 200, response.json
            with zipfile.ZipFile(io.BytesIO(response.data)) as outer:
                assert outer.testzip() is None
                if route.endswith("export-pack"):
                    osz = outer
                    nested = None
                else:
                    nested_name = outer.namelist()[0]
                    nested = zipfile.ZipFile(io.BytesIO(outer.read(nested_name)))
                    osz = nested
                charts = [name for name in osz.namelist() if name.endswith(".osu")]
                audios = [name for name in osz.namelist() if name.endswith(".wav")]
                assert len(charts) == 2
                assert len(audios) == 1
                parsed = [parse_osu(osz.read(name).decode("utf-8")) for name in charts]
                assert {chart["keys"] for chart in parsed} == {6, 7}
                assert {chart["general"]["AudioFilename"] for chart in parsed} == {audios[0]}
                assert osz.read(audios[0]) == audio
                if nested is not None:
                    nested.close()
        direct_items = f'{song["id"]}:{"+".join(ids)}'
        direct = client.get(
            "/api/batch/export-osz?" + urlencode({"items": direct_items}),
        )
        assert direct.status_code == 200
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
