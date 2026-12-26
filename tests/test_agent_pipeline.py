"""Tests for ManiaLab 3.0 3-Stage LLM Director Agent & routes."""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import struct
import time
from urllib.error import HTTPError
import wave
import zipfile

import pytest

from manialab.agent.llm_client import (
    LLMClientError,
    LLMConfig,
    OpenAICompatibleClient,
    extract_json_object,
    scrub_secret,
)
from manialab.server import create_app


def _make_rhythmic_osz(path: Path, *, bpm: float = 140.0, offset: float = 0.0, duration_s: float = 6.0, title: str = "Agent Song") -> bytes:
    sr = 22050
    total = int(sr * duration_s)
    beat_s = 60.0 / bpm
    samples = []
    for i in range(total):
        t = i / sr
        beat_pos = (t - offset / 1000.0) / beat_s
        in_beat = beat_pos - math.floor(beat_pos)
        env_kick = math.exp(-in_beat * 18.0)
        kick = 0.5 * env_kick * math.sin(2 * math.pi * 70.0 * t)
        snare = 0.35 * math.exp(-max(0.0, in_beat - 0.5) * 28.0) * math.sin(2 * math.pi * 210.0 * t) if in_beat >= 0.5 else 0.0
        vocal = 0.25 * (0.6 + 0.4 * math.sin(2 * math.pi * 0.5 * t)) * math.sin(2 * math.pi * (330.0 + 90.0 * math.sin(2 * math.pi * 0.25 * t)) * t)
        val = max(-0.98, min(0.98, kick + snare + vocal))
        samples.append(int(val * 32767))
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    beat_ms = 60000.0 / bpm
    osu = (
        "osu file format v14\n\n"
        "[General]\nAudioFilename: track.wav\nMode: 3\n\n"
        f"[Metadata]\nTitle: {title}\nTitleUnicode: {title}\nArtist: Tester\nArtistUnicode: Tester\nVersion: Orig\n\n"
        f"[Difficulty]\nCircleSize: 7\n\n"
        f"[TimingPoints]\n{offset},{beat_ms},4,2,0,100,1,0\n\n"
        "[HitObjects]\n36,192,1000,1,0,0:0:0:0:\n"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("track.wav", wav_buf.getvalue())
        zf.writestr("chart.osu", osu)
    data = buf.getvalue()
    path.write_bytes(data)
    return data


def _wait_job(client, token: str, job_id: str, timeout: float = 20.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/api/jobs/{job_id}", headers={"X-ManiaLab-Token": token})
        assert resp.status_code == 200
        snap = resp.get_json()
        if snap["status"] in ("done", "error", "cancelled"):
            return snap
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out")


def test_extract_json_object_strips_think_and_fences():
    raw = """<think>let me design this song carefully {"ignored": true}</think>
Here is my response:
```json
{"approved": true, "verdict": "节奏对比鲜明"}
```
"""
    parsed = extract_json_object(raw)
    assert parsed == {"approved": True, "verdict": "节奏对比鲜明"}


def test_llm_client_scrubs_api_key_on_http_error():
    secret = "sk-super-secret-value-987654"
    cfg = LLMConfig(base_url="https://example.invalid/v1", model="mock-chat", api_key=secret)

    def failing_transport(_endpoint, _body, _cfg):
        raise HTTPError(
            url="https://example.invalid/v1/chat/completions",
            code=401,
            msg="Unauthorized",
            hdrs=None,
            fp=io.BytesIO(f"Invalid key {secret}".encode("utf-8")),
        )

    client = OpenAICompatibleClient(cfg, transport=failing_transport)
    with pytest.raises(LLMClientError) as exc:
        client.chat_json([{"role": "user", "content": "hi"}], retries=0)
    assert secret not in str(exc.value)
    assert "***" in str(exc.value)
    assert secret not in scrub_secret(f"Bearer {secret}", secret)


def test_settings_test_llm_endpoint_masks_key(tmp_path):
    app = create_app(Path(__file__).resolve().parents[1], tmp_path)
    secret = "sk-test-endpoint-key-123456"
    captured = {}

    def mock_transport(endpoint, body, cfg):
        captured["endpoint"] = endpoint
        captured["model"] = body["model"]
        captured["api_key"] = cfg.api_key
        return {
            "choices": [{"message": {"content": '{"ok": true, "message": "pong"}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    app.extensions["llm_test_transport"] = mock_transport
    client = app.test_client()
    token = app.config["TOKEN"]
    resp = client.post(
        "/api/settings/test-llm",
        json={
            "provider_preset": "deepseek",
            "base_url": "https://api.deepseek.com/v1",
            "model": "deepseek-chat",
            "api_key": secret,
        },
        headers={"X-ManiaLab-Token": token},
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["ok"] is True
    assert body["model"] == "deepseek-chat"
    assert secret not in json.dumps(body)
    assert captured["api_key"] == secret


def test_full_three_stage_mock_llm_agent_with_ascii_critique_and_osz_export(tmp_path):
    secret = "sk-agent-secret-token-abcdef"
    repo_root = Path(__file__).resolve().parents[1]
    app = create_app(repo_root, tmp_path)
    seen_prompts: list[str] = []
    critic_calls = {"count": 0}

    def mock_transport(_endpoint, body, _cfg):
        sys_msg = body["messages"][0]["content"]
        usr_msg = body["messages"][1]["content"]
        seen_prompts.append(usr_msg)

        if "主谱师导演" in sys_msg:
            payload = json.loads(usr_msg)
            angle = "放手呼吸取向" if payload["take_index"] == 1 else "打击颗粒对比取向"
            reply = {
                "title": f"Take {payload['take_index']} · {angle}",
                "overall_direction": f"{angle}，全曲层次清晰",
                "take_angle": angle,
                "target_ln_feel": "中等偏长" if payload["take_index"] == 1 else "干脆短条",
                "division": 4,
                "motif_strategy": "重复段落镜像变奏",
                "section_briefs": [],
                "creative_highlights": ["人声起句留白与重拍拉开"],
            }
        elif "编舞蓝图编译器导演" in sys_msg:
            payload = json.loads(usr_msg)
            sections_out = []
            for sec in payload["sections_in_chunk"]:
                sections_out.append({
                    "section_id": sec["section_id"],
                    "role": sec["role"],
                    "start_bar": sec["start_bar"],
                    "end_bar": sec["end_bar"],
                    "concept": "人声主导 + 鼓点支撑",
                    "layer_routing": {
                        "primary_actors": ["vocals", "drums_kick", "bass"],  # verify bass stripped!
                        "secondary_actors": ["drums_snare"],
                        "actor_chord_size": {"drums_kick": 2},
                        "secondary_min_strength": 0.4,
                    },
                    "spatial_topology": {
                        "lane_subset": "all",
                        "motion": "pitch_contour",
                    },
                    "tail_grammar": {
                        "mode": "natural_sustain",
                        "ln_ratio_target": 0.5,
                        "min_ln_beats": 0.5,
                        "release_gap_beats": 0.25,
                    },
                    "density_dynamics": {
                        "density_scale": 1.0,
                        "max_chord_size": 3,
                        "crescendo_bars": 0,
                        "breath_beats_before_end": 0.0,
                    },
                })
            reply = {
                "sections": sections_out,
                "motif_links": [],
                "beat_overrides": [
                    {"bar": 0, "beat": 0.0, "lane": 0, "duration_beats": 1.0, "replace_bar": False, "note_tag": "opening cue"}
                ],
                "creation_notes": [
                    {"time_ms": 0, "section": "S1", "title": "开场落子", "detail": "左外侧长条引出主题"}
                ],
                "closing_state": "中区收束",
            }
        else:
            # Stage 3 Critic must receive ASCII column grid + rosu-pp metrics!
            assert "Time flows TOP -> DOWN" in usr_msg
            parsed_usr = json.loads(usr_msg)
            assert "stars" in parsed_usr["metrics"]
            assert "ln_ratio" in parsed_usr["metrics"]
            critic_calls["count"] += 1
            if critic_calls["count"] == 1:
                first_sec_id = parsed_usr["current_sections"][0]["section_id"]
                reply = {
                    "approved": False,
                    "verdict": "开场密度偏满，建议收紧并延长尾音",
                    "issues": ["开场可以更克制"],
                    "section_patches": [
                        {
                            "section_id": first_sec_id,
                            "density_dynamics": {"density_scale": 0.8},
                            "tail_grammar": {"mode": "phrase_hold", "ln_ratio_target": 0.6},
                        }
                    ],
                    "creation_notes_additions": [
                        {"time_ms": 0, "section": first_sec_id, "title": "审谱修订", "detail": "收紧开场密度以强化段落对比"}
                    ],
                }
            else:
                reply = {
                    "approved": True,
                    "verdict": "层次与手感达标，准予出谱",
                    "issues": [],
                    "section_patches": [],
                    "creation_notes_additions": [],
                }
        return {
            "choices": [{"message": {"content": json.dumps(reply, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 80, "total_tokens": 180},
        }

    cfg = LLMConfig(base_url="https://mock.local/v1", model="mock-director", api_key=secret)
    app.extensions["agent_llm_client"] = OpenAICompatibleClient(cfg, transport=mock_transport)
    client = app.test_client()
    token = app.config["TOKEN"]
    headers = {"X-ManiaLab-Token": token}

    osz_bytes = _make_rhythmic_osz(tmp_path / "song.osz", bpm=140.0, offset=0.0, duration_s=6.0, title="Mock Agent Track")
    imp = client.post(
        "/api/import",
        data={"files": (io.BytesIO(osz_bytes), "song.osz")},
        content_type="multipart/form-data",
        headers=headers,
    )
    assert imp.status_code == 200
    pid = imp.get_json()["id"]

    gen = client.post(
        f"/api/projects/{pid}/agent-generate",
        json={"keysets": [7], "style_preset": "ai_auto", "draw_count": 1, "max_critic_rounds": 2},
        headers=headers,
    )
    assert gen.status_code == 200
    snap = _wait_job(client, token, gen.get_json()["id"])
    assert snap["status"] == "done", snap
    res = snap["result"]
    assert res["agent_mode"] == "llm_agent"
    assert critic_calls["count"] == 2
    assert "Time flows TOP -> DOWN" in res["ascii_preview"]
    assert secret not in json.dumps(res)

    proj = client.get(f"/api/projects/{pid}", headers=headers).get_json()
    variant = proj["variants"][-1]
    assert len(variant["notes"]) > 0
    assert variant["report"]["agent"]["approved"] is True
    assert len(variant["report"]["agent"]["critic_rounds"]) == 2
    assert any(n["title"] == "审谱修订" for n in variant["creation_notes"])

    # Export .osz and verify valid bookmarks, notes & zero leaked API keys.
    cid = res["candidate_id"]
    exp = client.get(f"/api/projects/{pid}/export/osz?candidate_id={cid}", headers=headers)
    assert exp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(exp.data)) as zf:
        osu_files = [n for n in zf.namelist() if n.endswith(".osu")]
        assert len(osu_files) == 1
        osu_text = zf.read(osu_files[0]).decode("utf-8")
        assert "Bookmarks:" in osu_text
        assert "[HitObjects]" in osu_text
        assert secret not in osu_text


def test_agent_fallback_mode_multi_take_and_batch_cache_reuse(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    app = create_app(repo_root, tmp_path)
    client = app.test_client()
    token = app.config["TOKEN"]
    headers = {"X-ManiaLab-Token": token}

    osz_fast = _make_rhythmic_osz(tmp_path / "fast.osz", bpm=180.0, duration_s=5.0, title="Fast")
    osz_slow = _make_rhythmic_osz(tmp_path / "slow.osz", bpm=82.0, duration_s=5.0, title="Slow")
    p1 = client.post("/api/import", data={"files": (io.BytesIO(osz_fast), "fast.osz")}, content_type="multipart/form-data", headers=headers).get_json()["id"]
    p2 = client.post("/api/import", data={"files": (io.BytesIO(osz_slow), "slow.osz")}, content_type="multipart/form-data", headers=headers).get_json()["id"]

    batch = client.post(
        "/api/batch/agent-generate",
        json={
            "projects": [p1, p2],
            "keysets": [7],
            "style_preset": "ai_auto",
            "draw_count": 1,
            "per_project_overrides": {
                p1: {"style_preset": "rhythm_percussive", "draw_count": 2},
                p2: {"style_preset": "vocal_release", "keysets": [10]},
            },
        },
        headers=headers,
    )
    assert batch.status_code == 200
    snap1 = _wait_job(client, token, batch.get_json()["id"], timeout=30.0)
    assert snap1["status"] == "done", snap1
    by_proj = {item["project"]: item["result"] for item in snap1["items"]}
    assert by_proj[p1]["agent_mode"] == "adaptive_fallback"
    assert len(by_proj[p1]["candidate_ids"]) == 2
    assert by_proj[p2]["keysets"] == [10]

    # Second run for p1 must hit global timing/stems/score cache!
    gen2 = client.post(
        f"/api/projects/{p1}/agent-generate",
        json={"keysets": [7], "style_preset": "ai_auto", "draw_count": 1},
        headers=headers,
    )
    assert gen2.status_code == 200
    snap2 = _wait_job(client, token, gen2.get_json()["id"], timeout=20.0)
    assert snap2["status"] == "done", snap2
    hits = snap2["result"]["cache_hits"]
    assert hits["timing_cached"] is True
    assert hits["stems_cached"] is True
    assert hits["score_cached"] is True
    prov = snap2["result"]["provenance"]
    assert "stem_engine" in prov
    assert "rhythm_source" in prov
    assert len(snap2["result"]["reports"][0]["section_blueprint"]) >= 1
    assert len(snap2["result"]["reports"][0]["metrics"]["lane_distribution"]) == 7


def test_long_song_section_splitting_capped_at_16_bars():
    import numpy as np
    from manialab.semantic_score import extract_music_score

    # 120s uniform-ish track @ 120 BPM = 60 bars -> every section MUST be <= 16 bars!
    sr = 8000
    n = sr * 120
    t = np.arange(n, dtype=np.float32) / sr
    steady = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    zeros = np.zeros(n, dtype=np.float32)
    score = extract_music_score(
        {"vocals": steady, "drums": zeros, "piano": zeros, "guitar": zeros, "other": zeros, "bass": zeros},
        sample_rate=sr, bpm=120.0, offset_ms=0.0, meter=4,
    )
    assert len(score["sections"]) >= 4
    for sec in score["sections"]:
        assert (sec["end_bar"] - sec["start_bar"]) <= 16, sec


def test_agent_uses_full_v32_flagship_base_and_ab_compare(tmp_path):
    """Ensure flagship 'v32' is selected by default and ab_compare invokes V32 ONCE."""
    from manialab.domain import Note

    repo_root = Path(__file__).resolve().parents[1]
    app = create_app(repo_root, tmp_path)

    v32_calls = []

    class _FakeFlagshipEngine:
        def status(self):
            return {
                "available": True,
                "source_available": True,
                "models": {
                    "v32": {"ready": True},
                    "v32-mini": {"ready": True},
                },
            }

    def fake_v32_factory(_pid, payload):
        v32_calls.append(dict(payload))

        def op(state, progress, _cancelled):
            progress(60, "fake flagship v32")
            notes = []
            for b in range(4):
                for beat in range(4):
                    t = int(round((b * 4 + beat) * 500))
                    notes.append(Note(start=t, end=t + 375, lane=(b + beat) % 7).data())
            var = {
                "candidate_id": "a" * 32,
                "mode": "audio",
                "notes": notes,
                "settings": {"keys": 7, "key_layout": "7k", "seed": 1},
                "bpm": float(payload["bpm"]),
                "offset": float(payload["offset"]),
                "division": 4,
                "meter": 4,
                "timing_revision": 3,
                "source_audio_sha256": state["audio_sha256"],
                "metadata": {"creator": "ManiaLab", "version_suffix": ""},
                "report": {"v32": {"model_variant": payload["model_variant"], "target_keys": 7}},
                "creation_notes": [],
                "created": time.time(),
            }
            state["variants"] = [var]
            state["active"] = 0
            return {"candidate_id": var["candidate_id"], "report": var["report"]}

        op.cleanup = lambda _committed=False: None
        return op

    app.extensions["v32_engine"] = _FakeFlagshipEngine()
    app.extensions["v32_operation_factory"] = fake_v32_factory

    client = app.test_client()
    token = app.config["TOKEN"]
    headers = {"X-ManiaLab-Token": token}
    osz_bytes = _make_rhythmic_osz(tmp_path / "flagship.osz", bpm=120.0, duration_s=8.0, title="Flagship Test")
    pid = client.post(
        "/api/import",
        data={"files": (io.BytesIO(osz_bytes), "flagship.osz")},
        content_type="multipart/form-data",
        headers=headers,
    ).get_json()["id"]

    resp = client.post(
        f"/api/projects/{pid}/agent-generate",
        json={"keysets": [7], "generation_mode": "ab_compare", "style_preset": "ai_auto"},
        headers=headers,
    )
    assert resp.status_code == 200
    snap = _wait_job(client, token, resp.get_json()["id"])
    assert snap["status"] == "done", snap
    res = snap["result"]
    assert len(v32_calls) == 1
    assert v32_calls[0]["model_variant"] == "v32"  # MUST default to flagship, NOT mini!
    assert v32_calls[0]["vocal_boost_mode"] == "demucs"
    assert 5.0 <= v32_calls[0]["difficulty"] <= 7.6  # mid-high C-Pop anchor prevents low-star collapse
    assert 0.24 <= v32_calls[0]["hold_note_ratio"] <= 0.72  # music-driven LN ratio (never 0/unk rice collapse!)
    assert v32_calls[0]["cfg_scale"] == 1.0  # preserves O(1) CUDA-Graph speed & flagship prior!
    assert v32_calls[0]["musical_grid"] is True
    assert "section_arc_overrides" not in v32_calls[0]  # ab_compare keeps V32-Pure isolated!
    assert res["model_variant"] == "v32"
    assert len(res["candidate_ids"]) == 2

    proj = client.get(f"/api/projects/{pid}", headers=headers).get_json()
    assert proj["variants"][-2]["agent_mode"] == "v32_pure"
    surg_var = proj["variants"][-1]
    assert surg_var["report"]["surgical_report"]["retained_ratio"] >= 0.70
    assert isinstance(surg_var.get("surgical_bookmarks"), list) and surg_var["surgical_bookmarks"]

    # Export .osz and verify Bookmarks line includes surgical bookmarks!
    exp = client.get(f"/api/projects/{pid}/export/osz?candidate_id={surg_var['candidate_id']}", headers=headers)
    assert exp.status_code == 200, exp.get_json()
    with zipfile.ZipFile(io.BytesIO(exp.data)) as zf:
        osu_name = next(n for n in zf.namelist() if n.endswith(".osu"))
        osu_text = zf.read(osu_name).decode("utf-8")
        assert "Bookmarks:" in osu_text


def test_cpop_v32_conditioning_tiers_cover_auto_low_release_and_high_dense():
    from manialab.agent.cpop_profile import resolve_cpop_v32_conditioning

    ballad_score = {
        "song_profile": {"duration_s": 210.0, "vocal_coverage": 0.72, "piano_prominence": 0.65},
        "drum_summary": {"total_drum_nps": 1.6},
        "vocal_phrases": [{"start_ms": 1000, "end_ms": 4800}, {"start_ms": 6000, "end_ms": 11000}],
    }
    fast_drum_score = {
        "song_profile": {"duration_s": 180.0, "vocal_coverage": 0.35, "piano_prominence": 0.15},
        "drum_summary": {"total_drum_nps": 7.5},
        "vocal_phrases": [],
    }
    auto_c = resolve_cpop_v32_conditioning(style_preset="ai_auto", target_stars=None, bpm=86.0, music_score=ballad_score)
    auto_fast = resolve_cpop_v32_conditioning(style_preset="ai_auto", target_stars=None, bpm=155.0, music_score=fast_drum_score)
    assert auto_c["star_tier"] == "auto_natural"
    assert 5.8 <= auto_c["v32_difficulty"] <= 7.6
    assert 0.50 <= auto_c["v32_hold_note_ratio"] <= 0.72
    assert auto_c["v32_hold_note_ratio"] >= auto_fast["v32_hold_note_ratio"]
    assert auto_c["cfg_scale"] == 1.0
    assert auto_c["descriptors"] is None

    low_c = resolve_cpop_v32_conditioning(style_preset="vocal_release", target_stars=2.8, bpm=86.0, music_score=ballad_score)
    assert low_c["star_tier"] == "low_release"
    assert low_c["key_style"] == "ln_release"
    assert low_c["v32_hold_note_ratio"] >= 0.62
    assert low_c["v32_difficulty"] >= 4.4  # melody-complete floor so vocal syllables are never dropped!
    assert low_c["ranked_polish_mode"] == "balanced"

    mid_c = resolve_cpop_v32_conditioning(style_preset="rhythm_percussive", target_stars=5.0, bpm=120.0)
    assert mid_c["star_tier"] == "mid_narrative"
    assert mid_c["v32_hold_note_ratio"] <= 0.20

    high_c = resolve_cpop_v32_conditioning(style_preset="ai_auto", target_stars=8.5, bpm=86.0)
    assert high_c["star_tier"] == "high_dense_ln"
    assert high_c["key_style"] == "ln_density"
    assert high_c["v32_bpm_multiplier"] == 2
    assert 9.5 <= high_c["v32_difficulty"] <= 12.0
    assert high_c["v32_hold_note_ratio"] >= 0.70
