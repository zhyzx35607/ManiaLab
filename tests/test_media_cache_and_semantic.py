"""Tests for Ticket #08: global audio_sha256 cache, 5-stem engine & semantic music score."""
from __future__ import annotations

import io
import json
from pathlib import Path
import struct
import time
import wave

import numpy as np
import pytest

from manialab import analysis_routes
from manialab.audio_cache import sha256_file
from manialab.media_cache import MediaCache, music_score_key, v32_skeleton_key
from manialab.semantic_score import analyze_or_load_music_score, extract_music_score
from manialab.server import create_app
from manialab.stem_engine import (
    ENGINE_BS_ROFORMER_SW,
    ENGINE_HTDEMUCS_6S,
    ENGINE_SPECTRAL_FALLBACK,
    PRIMARY_ACTORS,
    StemEngine,
    spectral_decompose_5stems,
)


ROOT = Path(__file__).resolve().parents[1]


def _wait_job(client, job_id: str, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200
        data = res.get_json()
        if data["status"] in ("done", "error", "cancelled"):
            return data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out")


def _make_wav_bytes(duration_s: float = 1.0, sr: int = 22050) -> bytes:
    n = int(round(duration_s * sr))
    t = np.linspace(0, duration_s, n, endpoint=False)
    sig = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _synthesize_16s_multistem(sr: int = 22050) -> dict[str, np.ndarray]:
    """16s @ 120 BPM (8 bars, 4/4): bars 0-3 repeat identically on bars 4-7 with strong bass."""
    duration_s = 16.0
    n = int(duration_s * sr)
    t = np.arange(n, dtype=np.float64) / sr

    drums = np.zeros(n, dtype=np.float32)
    vocals = np.zeros(n, dtype=np.float32)
    piano = np.zeros(n, dtype=np.float32)
    guitar = np.zeros(n, dtype=np.float32)
    other = np.zeros(n, dtype=np.float32)
    bass = np.zeros(n, dtype=np.float32)

    rng = np.random.default_rng(42)

    def add_kick(at_s: float, amp: float = 0.9):
        s = int(at_s * sr)
        length = min(int(0.18 * sr), n - s)
        if length <= 0:
            return
        lt = np.arange(length) / sr
        drums[s : s + length] += (amp * np.sin(2 * np.pi * 70.0 * lt) * np.exp(-lt * 22.0)).astype(np.float32)

    def add_snare(at_s: float, amp: float = 0.7):
        s = int(at_s * sr)
        length = min(int(0.12 * sr), n - s)
        if length <= 0:
            return
        lt = np.arange(length) / sr
        tone = np.sin(2 * np.pi * 420.0 * lt)
        noise = rng.normal(0.0, 0.5, length)
        drums[s : s + length] += (amp * (0.6 * tone + 0.4 * noise) * np.exp(-lt * 28.0)).astype(np.float32)

    def add_cymbal(at_s: float, amp: float = 0.45):
        s = int(at_s * sr)
        length = min(int(0.15 * sr), n - s)
        if length <= 0:
            return
        lt = np.arange(length) / sr
        sig = np.sin(2 * np.pi * 7200.0 * lt) * np.exp(-lt * 25.0)
        drums[s : s + length] += (amp * sig).astype(np.float32)

    # 8 bars @ 120 BPM (2.0s per bar): pattern repeats cleanly across bars 0..3 and 4..7.
    for bar in range(8):
        b0 = bar * 2.0
        add_kick(b0 + 0.0)
        add_kick(b0 + 1.0)
        add_snare(b0 + 0.5)
        add_snare(b0 + 1.5)
        add_cymbal(b0 + 0.0)

        # Piano arpeggio pulse on bars 0..7
        for beat in range(4):
            ps = int((b0 + beat * 0.5) * sr)
            plen = min(int(0.25 * sr), n - ps)
            lt = np.arange(plen) / sr
            piano[ps : ps + plen] += (0.28 * np.sin(2 * np.pi * 523.25 * lt) * np.exp(-lt * 6.0)).astype(np.float32)

        # Guitar light strum
        gs = int((b0 + 0.25) * sr)
        glen = min(int(0.35 * sr), n - gs)
        lt = np.arange(glen) / sr
        guitar[gs : gs + glen] += (0.18 * np.sin(2 * np.pi * 329.63 * lt) * np.exp(-lt * 5.0)).astype(np.float32)

        # Vocal phrase with clear pitch contour & breath gap at end of odd bars
        if bar % 2 == 0:
            vs = int((b0 + 0.1) * sr)
            vlen = min(int(0.9 * sr), n - vs)
            lt = np.arange(vlen) / sr
            freq = np.linspace(300.0, 420.0, vlen)
            phase = 2 * np.pi * np.cumsum(freq) / sr
            vocals[vs : vs + vlen] += (0.55 * np.sin(phase)).astype(np.float32)
        else:
            vs = int((b0 + 0.05) * sr)
            vlen = min(int(0.5 * sr), n - vs)
            lt = np.arange(vlen) / sr
            vocals[vs : vs + vlen] += (0.45 * np.sin(2 * np.pi * 392.0 * lt)).astype(np.float32)

    # Loud bass on every bar to prove bass NEVER becomes dominant_actor!
    bass[:] = (0.95 * np.sin(2 * np.pi * 55.0 * t)).astype(np.float32)
    other[:] = (0.05 * np.sin(2 * np.pi * 1200.0 * t)).astype(np.float32)
    return {"vocals": vocals, "drums": drums, "piano": piano, "guitar": guitar, "other": other, "bass": bass}


def test_media_cache_four_layers_validation_stats_and_clear(tmp_path):
    cache = MediaCache(tmp_path / "media_cache")
    sha = "a" * 64

    # Invalid sha256 rejected
    with pytest.raises(ValueError):
        cache.song_dir("../escape")
    with pytest.raises(ValueError):
        cache.get_timing("not-a-sha")

    # Layer 1: timing
    assert cache.get_timing(sha) is None
    cache.put_timing(sha, {"revision": 9, "tempo": {"bpm": 140.0, "offset": 12.0}}, title="Song A")
    assert cache.get_timing(sha)["tempo"]["bpm"] == 140.0

    # Layer 2: stems
    stems = {name: np.zeros(128, dtype=np.float32) for name in (*PRIMARY_ACTORS, "bass")}
    cache.put_stems(sha, ENGINE_BS_ROFORMER_SW, stems, sample_rate=22050, source="bs_roformer_sw", neural=True)
    loaded, manifest = cache.get_stems(sha, ENGINE_BS_ROFORMER_SW)
    assert manifest["cached"] is True
    assert manifest["neural"] is True
    assert set(loaded) == set(PRIMARY_ACTORS) | {"bass"}
    # Schema mismatch invalidates entry
    mpath = cache.song_dir(sha) / "stems" / ENGINE_BS_ROFORMER_SW / "manifest.json"
    bad = json.loads(mpath.read_text(encoding="utf-8"))
    bad["schema_version"] = 999
    mpath.write_text(json.dumps(bad), encoding="utf-8")
    assert cache.get_stems(sha, ENGINE_BS_ROFORMER_SW) is None

    # Layer 3: music score
    sk = music_score_key(ENGINE_BS_ROFORMER_SW, 140.0, 12.0, 4)
    cache.put_music_score(sha, sk, {"schema_version": 1, "bars": []})
    assert cache.get_music_score(sha, sk) == {"schema_version": 1, "bars": []}

    # Layer 4: v32 skeleton
    vk = v32_skeleton_key(
        model_variant="v32-mini", model_keys=7, bpm=140.0, offset_ms=12.0,
        division=4, timing_source="local_timing", difficulty=5.5,
        hold_note_ratio=0.4, vocal_boost_mode="demucs",
    )
    cache.put_v32_skeleton(sha, vk, {"raw_chart": "osu file format v14"})
    assert cache.get_v32_skeleton(sha, vk)["raw_chart"] == "osu file format v14"

    st = cache.stats()
    assert st["songs"] == 1
    assert st["bytes"] > 0

    cleared = cache.clear(sha)
    assert cleared["cleared_songs"] == 1
    assert cleared["freed_bytes"] > 0
    assert cache.stats()["songs"] == 0


def test_extract_music_score_16s_multistem_semantics():
    stems = _synthesize_16s_multistem(sr=22050)
    started = time.perf_counter()
    score = extract_music_score(
        stems, sample_rate=22050, bpm=120.0, offset_ms=0.0, meter=4,
        stem_source=ENGINE_BS_ROFORMER_SW, neural_stems=True,
    )
    elapsed = time.perf_counter() - started
    assert elapsed < 5.0, f"extract_music_score too slow: {elapsed:.2f}s"

    assert score["aux_bass_only"] is True
    assert score["song_profile"]["bar_count"] == 8
    assert score["drum_summary"]["kick_count"] >= 8
    assert score["drum_summary"]["snare_count"] >= 8
    assert score["drum_summary"]["cymbal_count"] >= 4
    assert len(score["vocal_phrases"]) >= 2
    assert any(p["breath_gap_after_ms"] is not None and p["breath_gap_after_ms"] > 300 for p in score["vocal_phrases"])

    # Bass is loud everywhere, yet NEVER allowed to be dominant_actor.
    for bar in score["bars"]:
        assert bar["dominant_actor"] in PRIMARY_ACTORS
        assert bar["dominant_actor"] != "bass"

    # At least one section and repeat-group check runs cleanly.
    assert len(score["sections"]) >= 1
    assert isinstance(score["repeat_groups"], list)


def test_stem_engine_fallback_isolates_cache_slot(tmp_path):
    wav_path = tmp_path / "demo.wav"
    wav_path.write_bytes(_make_wav_bytes(1.0))
    sha = sha256_file(wav_path)
    cache = MediaCache(tmp_path / "media_cache")
    engine = StemEngine(ROOT, tmp_path)

    stems, manifest = engine.separate_to_cache(
        wav_path,
        audio_sha256=sha,
        media_cache=cache,
        engine_id=ENGINE_BS_ROFORMER_SW,
        work_dir=tmp_path,
        allow_fallback=True,
    )
    assert manifest["engine_id"] == ENGINE_SPECTRAL_FALLBACK
    assert manifest["neural"] is False
    assert set(PRIMARY_ACTORS).issubset(stems.keys())
    # Must NEVER populate neural engine cache slots
    assert cache.get_stems(sha, ENGINE_BS_ROFORMER_SW) is None
    assert cache.get_stems(sha, ENGINE_HTDEMUCS_6S) is None
    # Second call hits spectral_fallback cache immediately
    _stems2, manifest2 = engine.separate_to_cache(
        wav_path,
        audio_sha256=sha,
        media_cache=cache,
        engine_id=ENGINE_BS_ROFORMER_SW,
        work_dir=tmp_path,
        allow_fallback=True,
    )
    assert manifest2["cached"] is True
    assert manifest2["engine_id"] == ENGINE_SPECTRAL_FALLBACK


def test_cross_project_global_cache_reuse_and_settings_api(tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    wav = _make_wav_bytes(1.0)
    calls = {"timing": 0}

    def fake_fast_timing(path, work, progress=lambda _p, _m: None, cancelled=lambda: False):
        del path, work, cancelled
        calls["timing"] += 1
        progress(100, "done")
        return {
            "revision": 9,
            "duration": 1.0,
            "audio_sha256": sha256_file(app.extensions["projects"].path(pid_a) / "files" / "song_a.wav"),
            "waveform": [0.0, 0.3],
            "tempo": {"bpm": 128.0, "offset": 0.0, "division": 4, "stable": True},
            "fast_timing_only": True,
            "candidates": [],
            "timing_attacks": [],
        }

    monkeypatch.setattr(analysis_routes, "analyze_fast_timing", fake_fast_timing)

    # Import song into project A
    pa = client.post(
        "/api/import",
        data={"files": (io.BytesIO(wav), "song_a.wav")},
        content_type="multipart/form-data",
        headers=headers,
    ).get_json()
    pid_a = pa["id"]
    assert pa["cache_status"]["cached"] is False

    # Analyze project A -> runs fast timing once
    job_a = _wait_job(client, client.post(
        f"/api/projects/{pid_a}/analyze", json={"engine": "fast_timing", "settings": {}}, headers=headers,
    ).get_json()["id"])
    assert job_a["status"] == "done"
    assert calls["timing"] == 1

    # Import exact same audio into project B -> cache_status immediately True, analysis prefilled!
    pb = client.post(
        "/api/import",
        data={"files": (io.BytesIO(wav), "song_b.wav")},
        content_type="multipart/form-data",
        headers=headers,
    ).get_json()
    assert pb["cache_status"]["cached"] is True
    assert pb["cache_status"]["has_timing"] is True
    assert pb["analysis"]["cached"] is True
    assert calls["timing"] == 1

    # Semantic analyze endpoint on A, then on B (hits cached stems & music_score)
    sem_a = _wait_job(client, client.post(
        f"/api/projects/{pid_a}/semantic-analyze", json={}, headers=headers,
    ).get_json()["id"])
    assert sem_a["status"] == "done"
    assert sem_a["result"]["neural_stems"] is False
    score_res = client.get(f"/api/projects/{pid_a}/semantic-score")
    assert score_res.status_code == 200
    assert "bars" in score_res.get_json()

    sem_b = _wait_job(client, client.post(
        f"/api/projects/{pb['id']}/semantic-analyze", json={}, headers=headers,
    ).get_json()["id"])
    assert sem_b["status"] == "done"
    assert sem_b["result"]["stems_cached"] is True
    assert sem_b["result"]["score_cached"] is True

    # Real cache stats reported via /api/settings and /api/status
    settings = client.get("/api/settings").get_json()
    assert settings["cache"]["songs"] == 1
    assert settings["cache"]["bytes"] > 0
    status = client.get("/api/status").get_json()
    assert status["settings_summary"]["cache_songs"] == 1

    # Clear cache frees bytes
    cleared = client.post("/api/settings/cache/clear", json={}, headers=headers).get_json()
    assert cleared["cleared_songs"] == 1
    assert cleared["freed_bytes"] > 0
    assert client.get("/api/settings").get_json()["cache"]["songs"] == 0
    app.extensions["task_service"].shutdown()


def test_spectral_decompose_handles_short_and_empty_arrays():
    empty = spectral_decompose_5stems(np.empty(0, dtype=np.float32))
    assert set(empty) == set(PRIMARY_ACTORS) | {"bass"}
    short = spectral_decompose_5stems(np.ones(64, dtype=np.float32))
    assert len(short["other"]) == 64
