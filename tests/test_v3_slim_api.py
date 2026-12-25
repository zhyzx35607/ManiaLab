"""Comprehensive API regression tests for ManiaLab 3.0 Phase 1 slimming."""
from __future__ import annotations

import io
import json
from pathlib import Path
import time
import zipfile

import pytest

from manialab.audio_cache import sha256_file
from manialab.domain import Note, export_osu
from manialab.server import create_app


RESOURCES = Path(__file__).resolve().parent.parent


def _wait_job(client, job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200
        data = res.get_json()
        if data["status"] in ("done", "error", "cancelled"):
            return data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def _make_wav_bytes() -> bytes:
    import struct
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(struct.pack("<" + "h" * 2205, *([0] * 2205)))
    return buf.getvalue()


def _make_osz_bytes(bpm: float = 148.5, offset_ms: float = 250.0, title: str = "Test Song") -> bytes:
    wav = _make_wav_bytes()
    beat_len = 60000.0 / bpm
    osu = (
        "osu file format v14\n\n"
        "[General]\nAudioFilename: track.wav\nMode: 3\n\n"
        "[Metadata]\nTitle: " + title + "\nTitleUnicode: " + title + "\nArtist: Tester\nArtistUnicode: Tester\nVersion: Original\n\n"
        "[Difficulty]\nCircleSize: 7\n\n"
        "[Events]\n0,0,\"bg.png\",0,0\n\n"
        "[TimingPoints]\n"
        f"{offset_ms},{beat_len},4,2,0,100,1,0\n\n"
        "[HitObjects]\n"
        "36,192,1000,1,0,0:0:0:0:\n"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("track.wav", wav)
        zf.writestr("bg.png", b"\x89PNG\r\n\x1a\n")
        zf.writestr("chart.osu", osu)
    return buf.getvalue()


@pytest.fixture
def app_ctx(tmp_path):
    app = create_app(RESOURCES, tmp_path)
    app.config["TESTING"] = True
    token = app.config["TOKEN"]
    headers = {"X-ManiaLab-Token": token}
    client = app.test_client()
    return app, client, headers, tmp_path


def _install_fake_v32(app):
    class FakeEngine:
        def status(self):
            return {"available": True, "source_available": True, "install_available": False}

    app.extensions["v32_engine"] = FakeEngine()

    def fake_factory(pid, options):
        projects = app.extensions["projects"]

        def op(state, progress, cancelled):
            del cancelled
            progress(50, "stub generating")
            draw_count = int(options.get("draw_count") or 1)
            keysets = options.get("keysets") or [options.get("keys", 7)]
            audio_file = projects.path(pid) / "files" / state["audio"]
            audio_sha = sha256_file(audio_file)
            bpm = float((options.get("bpm") or (state.get("manual_timing") or {}).get("bpm")
                         or (state.get("analysis") or {}).get("tempo", {}).get("bpm") or 120.0))
            offset = float((options.get("offset") or (state.get("manual_timing") or {}).get("offset")
                            or (state.get("analysis") or {}).get("tempo", {}).get("offset") or 0.0))
            ids = []
            for take_idx in range(1, draw_count + 1):
                for keys in keysets:
                    notes = [
                        Note(int(round(offset)), int(round(offset)), 0),
                        Note(int(round(offset + 60000 / bpm)), int(round(offset + 2 * 60000 / bpm)), min(keys - 1, 2)),
                    ]
                    cid = f"{take_idx:08x}{keys:08x}{len(state['variants']):016x}"[:32]
                    suffix = str((options.get("metadata") or {}).get("version_suffix") or "").strip()
                    if draw_count > 1:
                        suffix = f"{suffix} Take {take_idx}".strip()
                    variant = {
                        "candidate_id": cid,
                        "mode": "audio",
                        "notes": [n.data() for n in notes],
                        "settings": {"keys": keys, "key_layout": f"{keys}k", "seed": take_idx},
                        "preset": options.get("style_preset", "ai_auto"),
                        "style_preset": options.get("style_preset", "ai_auto"),
                        "director_prompt": options.get("director_prompt", ""),
                        "take_index": take_idx,
                        "metadata": {"creator": (options.get("metadata") or {}).get("creator", "ManiaLab"), "version_suffix": suffix},
                        "bpm": bpm,
                        "offset": offset,
                        "division": 4,
                        "meter": 4,
                        "audio_shift_ms": 0,
                        "timing_revision": 3,
                        "source_audio_sha256": audio_sha,
                        "report": {"v32": {"target_keys": keys, "difficulty": options.get("difficulty", 5.5), "star_measurement": {"stars": options.get("difficulty", 5.5)}}},
                        "creation_notes": [{"time_ms": int(round(offset)), "section": "Intro", "title": "起手设计", "detail": options.get("director_prompt") or "AI 自适应"}],
                        "created": time.time(),
                    }
                    state["variants"].append(variant)
                    state["active"] = len(state["variants"]) - 1
                    ids.append(cid)
            return {"candidate_ids": ids, "draw_count": draw_count}

        op.cleanup = lambda _committed=False: None
        return op

    app.extensions["v32_operation_factory"] = fake_factory


def test_removed_legacy_routes_return_404(app_ctx):
    _app, client, headers, _tmp = app_ctx
    pid = "0" * 32
    assert client.get("/api/loras").status_code == 404
    assert client.post("/api/v32/lora-check", json={}, headers=headers).status_code == 404
    assert client.post(f"/api/projects/{pid}/edit", json={}, headers=headers).status_code == 404
    assert client.post(f"/api/projects/{pid}/audition", json={}, headers=headers).status_code == 404
    assert client.get(f"/api/projects/{pid}/waveform").status_code == 404
    assert client.post(f"/api/projects/{pid}/chart", json={}, headers=headers).status_code == 404
    assert client.post(f"/api/projects/{pid}/reference-style", headers=headers).status_code == 404
    assert client.post(f"/api/projects/{pid}/generate", json={}, headers=headers).status_code == 404
    assert client.post(f"/api/projects/{pid}/timing-refit", json={}, headers=headers).status_code == 404


def test_osz_import_extracts_audio_and_redline_without_remap(app_ctx):
    _app, client, headers, _tmp = app_ctx
    osz = _make_osz_bytes(bpm=148.5, offset_ms=250.0, title="Redline Pack")
    res = client.post(
        "/api/import",
        data={"files": (io.BytesIO(osz), "pack.osz")},
        content_type="multipart/form-data",
        headers=headers,
    )
    assert res.status_code == 200
    proj = res.get_json()
    assert proj["mode"] == "audio"
    assert proj["title"] == "Redline Pack"
    assert proj["audio"] == "track.wav"
    assert proj["cover"] == "bg.png"
    assert proj["osz_timing"]["bpm"] == pytest.approx(148.5, abs=0.01)
    assert proj["osz_timing"]["offset"] == pytest.approx(250.0, abs=0.1)
    assert "input_notes" not in proj
    assert "charts" not in proj


def test_pure_osu_import_is_rejected(app_ctx):
    _app, client, headers, _tmp = app_ctx
    res = client.post(
        "/api/import",
        data={"files": (io.BytesIO(b"osu file format v14\n"), "only.osu")},
        content_type="multipart/form-data",
        headers=headers,
    )
    assert res.status_code == 400


def test_manual_timing_override_and_reset(app_ctx):
    _app, client, headers, _tmp = app_ctx
    res = client.post(
        "/api/import",
        data={"files": (io.BytesIO(_make_osz_bytes(130.0, 100.0)), "song.osz")},
        content_type="multipart/form-data",
        headers=headers,
    )
    pid = res.get_json()["id"]

    upd = client.post(
        f"/api/projects/{pid}/timing",
        json={"bpm": 172.25, "offset": 42.5},
        headers=headers,
    )
    assert upd.status_code == 200
    assert upd.get_json()["manual_timing"]["bpm"] == pytest.approx(172.25)
    assert upd.get_json()["manual_timing"]["offset"] == pytest.approx(42.5)

    reset = client.post(
        f"/api/projects/{pid}/timing",
        json={"reset": True},
        headers=headers,
    )
    assert reset.status_code == 200
    assert reset.get_json()["manual_timing"] is None


def test_settings_api_key_masking_and_persistence(app_ctx):
    _app, client, headers, tmp = app_ctx
    secret = "sk-test-super-secret-value-9876543210"
    put = client.put(
        "/api/settings",
        json={
            "stem_engine": "htdemucs_6s",
            "llm": {
                "provider_preset": "deepseek",
                "base_url": "https://api.deepseek.com/v1",
                "model": "deepseek-chat",
                "api_key": secret,
            },
        },
        headers=headers,
    )
    assert put.status_code == 200
    body = put.get_json()
    assert secret not in json.dumps(body)
    assert body["llm"]["api_key_configured"] is True
    assert body["llm"]["api_key_masked"].startswith("sk-t")
    assert body["stem_engine"] == "htdemucs_6s"

    # GET also never exposes raw secret
    got = client.get("/api/settings").get_json()
    assert secret not in json.dumps(got)
    assert got["llm"]["api_key_configured"] is True

    # Status summary never exposes secret
    status = client.get("/api/status").get_json()
    assert secret not in json.dumps(status)
    assert status["capabilities"]["agent"] is True
    assert "remap" not in status["capabilities"]

    # Saved on disk inside data_root
    raw = (tmp / "user_settings.json").read_text(encoding="utf-8")
    assert secret in raw


def test_batch_heterogeneous_overrides_and_multi_take_osz(app_ctx):
    app, client, headers, _tmp = app_ctx
    _install_fake_v32(app)

    p1 = client.post(
        "/api/import",
        data={"files": (io.BytesIO(_make_osz_bytes(185.0, 0.0, "Fast Track")), "fast.osz")},
        content_type="multipart/form-data",
        headers=headers,
    ).get_json()
    p2 = client.post(
        "/api/import",
        data={"files": (io.BytesIO(_make_osz_bytes(78.0, 0.0, "Ballad Track")), "ballad.osz")},
        content_type="multipart/form-data",
        headers=headers,
    ).get_json()

    resp = client.post(
        "/api/batch/generate",
        json={
            "projects": [p1["id"], p2["id"]],
            "style_preset": "ai_auto",
            "keysets": [7],
            "difficulty": 5.0,
            "draw_count": 1,
            "per_project_overrides": {
                p1["id"]: {"style_preset": "rhythm_percussive", "difficulty": 6.8, "draw_count": 2, "director_prompt": "高能踩鼓"},
                p2["id"]: {"style_preset": "vocal_release", "difficulty": 4.2, "draw_count": 1, "director_prompt": "慢歌放手"},
            },
        },
        headers=headers,
    )
    assert resp.status_code == 200
    batch_job = _wait_job(client, resp.get_json()["id"])
    assert batch_job["status"] == "done"

    s1 = client.get(f"/api/projects/{p1['id']}").get_json()
    s2 = client.get(f"/api/projects/{p2['id']}").get_json()
    assert len(s1["variants"]) == 2
    assert s1["variants"][0]["style_preset"] == "rhythm_percussive"
    assert s1["variants"][0]["director_prompt"] == "高能踩鼓"
    assert len(s2["variants"]) == 1
    assert s2["variants"][0]["style_preset"] == "vocal_release"

    # Multi-take export into a single .osz produces 2 distinct .osu files
    cids = ",".join(v["candidate_id"] for v in s1["variants"])
    osz_res = client.get(f"/api/projects/{p1['id']}/export/osz?candidate_ids={cids}")
    assert osz_res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(osz_res.data)) as zf:
        osu_names = [n for n in zf.namelist() if n.endswith(".osu")]
        assert len(osu_names) == 2
        assert "user_settings.json" not in zf.namelist()
