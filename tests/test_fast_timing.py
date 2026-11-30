from __future__ import annotations

import hashlib
import io
from pathlib import Path
import time

import numpy as np
import pytest

from manialab.domain import Note
from manialab.server import create_app
from manialab import fast_timing


ROOT = Path(__file__).parents[1]


def test_fast_timing_returns_v32_ready_schema_without_basic_pitch(tmp_path, monkeypatch):
    source = tmp_path / "song.wav"
    source.write_bytes(b"audio identity")
    decoded = np.asarray([0.0, -0.5, 0.25, 1.0], dtype=np.float32)
    calls = []
    progress = []

    def fake_decode(path, work, *, cancelled):
        calls.append(("decode", path, work))
        return decoded

    def fake_rhythm(samples, *, estimate, cancelled):
        calls.append(("rhythm", samples, estimate))
        return [Note(100, 100, 0, id="attack")], {
            "bpm": 150.0,
            "offset": -12.0,
            "division": 4,
            "stable": True,
            "confidence": 0.9,
        }

    monkeypatch.setattr(fast_timing, "decode", fake_decode)
    monkeypatch.setattr(fast_timing, "rhythmic_evidence", fake_rhythm)
    result = fast_timing.analyze_fast_timing(
        source,
        tmp_path / "work",
        progress=lambda percent, message: progress.append((percent, message)),
        cancelled=lambda: False,
    )

    assert [call[0] for call in calls] == ["decode", "rhythm"]
    assert result["fast_timing_only"] is True
    assert result["revision"] >= 3
    assert result["audio_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert result["tempo"]["bpm"] == 150
    assert result["tempo"]["offset"] == -12
    assert result["candidates"] == []
    assert result["timing_attacks"][0]["id"] == "attack"
    assert result["waveform"] == [0.0, 0.5, 0.25, 1.0]
    assert progress[-1][0] == 100
    assert "未运行 Basic Pitch" in progress[-1][1]


def test_fast_timing_honors_cancellation_before_decode(tmp_path, monkeypatch):
    source = tmp_path / "song.wav"
    source.write_bytes(b"audio identity")
    decode_called = False

    def fake_decode(*_args, **_kwargs):
        nonlocal decode_called
        decode_called = True
        return np.ones(16, dtype=np.float32)

    monkeypatch.setattr(fast_timing, "decode", fake_decode)
    with pytest.raises(InterruptedError, match="已取消"):
        fast_timing.analyze_fast_timing(source, tmp_path / "work", cancelled=lambda: True)
    assert decode_called is False


def _wait_job(client, job_id):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json
        if job["status"] in ("done", "error", "cancelled"):
            return job
        time.sleep(0.01)
    pytest.fail(f"analysis job {job_id} did not finish")


def test_http_fast_timing_analysis_skips_basic_pitch_and_preserves_traditional_fallback(
    tmp_path, monkeypatch,
):
    from manialab import analysis_routes

    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    fast_calls = []

    def fake_fast(source, _work, _progress, _cancelled):
        fast_calls.append(source.name)
        return {
            "revision": 9,
            "audio_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "tempo": {"bpm": 150, "offset": -20, "division": 4, "stable": True},
            "waveform": [0.0, 1.0],
            "candidates": [],
            "timing_attacks": [],
            "fast_timing_only": True,
        }

    monkeypatch.setattr(analysis_routes, "analyze_fast_timing", fake_fast)
    app.extensions["analysis_services"].analyze = lambda *_args, **_kwargs: pytest.fail(
        "Basic Pitch ran during fast timing analysis"
    )
    imported = client.post(
        "/api/import",
        data={"files": (io.BytesIO(b"synthetic audio"), "song.wav")},
        headers=headers,
    )
    assert imported.status_code == 200, imported.json
    project_id = imported.json["id"]
    started = client.post(
        f"/api/projects/{project_id}/analyze",
        json={"engine": "fast_timing", "settings": {}},
        headers=headers,
    )
    assert started.status_code == 200, started.json
    job = _wait_job(client, started.json["id"])
    assert job["status"] == "done", job
    state = app.extensions["projects"].load(project_id)
    assert state["analysis"]["fast_timing_only"] is True
    assert state["analysis"]["revision"] == 9
    assert fast_calls == ["song.wav"]

    traditional = client.post(
        f"/api/projects/{project_id}/generate",
        json={"mode": "audio", "settings": {"keys": 10}},
        headers=headers,
    )
    assert traditional.status_code == 200, traditional.json
    traditional_job = _wait_job(client, traditional.json["id"])
    assert traditional_job["status"] == "error"
    assert "补跑完整采音分析" in traditional_job["message"]

    batch_traditional = client.post(
        "/api/batch/generate",
        json={
            "projects": [project_id],
            "preset": "hybrid_adaptive",
            "engine": "traditional",
            "keys": 10,
        },
        headers=headers,
    )
    assert batch_traditional.status_code == 400
    assert "补跑完整采音分析" in batch_traditional.json["error"]

    app.extensions["analysis_services"].analyze = lambda *_args, **_kwargs: {
        "revision": 9,
        "audio_sha256": state["analysis"]["audio_sha256"],
        "tempo": state["analysis"]["tempo"],
        "waveform": [0.0, 1.0],
        "candidates": [{"id": "full"}],
        "timing_attacks": [],
    }
    full = client.post(
        f"/api/projects/{project_id}/analyze",
        json={"engine": "basic", "settings": {}},
        headers=headers,
    )
    assert full.status_code == 200, full.json
    full_job = _wait_job(client, full.json["id"])
    assert full_job["status"] == "done", full_job
    full_state = app.extensions["projects"].load(project_id)
    assert full_state["analysis"].get("fast_timing_only") is None
    assert len(full_state["analysis"]["candidates"]) == 1
    app.extensions["task_service"].shutdown()
