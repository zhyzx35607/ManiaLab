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
    assert 4.8 <= v32_calls[0]["difficulty"] <= 5.8  # golden 20261226-141539 V32 native comfort zone!
    assert 0.24 <= v32_calls[0]["hold_note_ratio"] <= 0.62  # golden 0.58 C-Pop sweet spot
    assert v32_calls[0]["cfg_scale"] == 1.0  # preserves O(1) CUDA-Graph speed & flagship prior!
    assert v32_calls[0]["musical_grid"] is False  # clean division=4 grid without fake 1/12 mis-snapping!
    assert v32_calls[0]["pattern_composer_mode"] == "ranked_composer"
    assert "section_arc_overrides" not in v32_calls[0]  # ab_compare keeps V32-Pure isolated!
    assert res["model_variant"] == "v32"
    assert len(res["candidate_ids"]) == 2

    proj = client.get(f"/api/projects/{pid}", headers=headers).get_json()
    pure_var = proj["variants"][-2]
    assert pure_var["agent_mode"] == "v32_pure"
    # V32-Pure MUST preserve 100% of V32's native notes without post-V32 Python rewriting!
    assert len(pure_var["notes"]) == 16
    surg_var = proj["variants"][-1]
    assert surg_var["report"]["surgical_report"]["retained_ratio"] >= 0.75
    assert isinstance(surg_var.get("surgical_bookmarks"), list) and surg_var["surgical_bookmarks"]

    # Export .osz and verify Bookmarks line includes surgical bookmarks!
    exp = client.get(f"/api/projects/{pid}/export/osz?candidate_id={surg_var['candidate_id']}", headers=headers)
    assert exp.status_code == 200, exp.get_json()
    with zipfile.ZipFile(io.BytesIO(exp.data)) as zf:
        osu_name = next(n for n in zf.namelist() if n.endswith(".osu"))
        osu_text = zf.read(osu_name).decode("utf-8")
        assert "Bookmarks:" in osu_text

    # Verify 2.0 tourney_release (赛图放手 v7) preset routes directly to pattern_composer_mode="tourney_release"!
    resp_tr = client.post(
        f"/api/projects/{pid}/agent-generate",
        json={"keysets": [7], "generation_mode": "v32_pure", "style_preset": "tourney_release"},
        headers=headers,
    )
    assert resp_tr.status_code == 200
    snap_tr = _wait_job(client, token, resp_tr.get_json()["id"])
    assert snap_tr["status"] == "done", snap_tr
    assert v32_calls[-1]["pattern_composer_mode"] == "tourney_release"
    assert v32_calls[-1]["ranked_polish_mode"] == "release_focus"


def test_cpop_v32_conditioning_tiers_cover_golden_pure_v32_and_tourney_release():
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
    # Golden 20261226-141539 exact baseline: 86 BPM -> diff=4.8, ln=0.58; 104 BPM -> diff=5.2, ln=0.58; musical_grid=False!
    auto_86 = resolve_cpop_v32_conditioning(style_preset="ai_auto", target_stars=None, bpm=86.0, music_score=ballad_score)
    auto_104 = resolve_cpop_v32_conditioning(style_preset="ai_auto", target_stars=None, bpm=104.0, music_score=ballad_score)
    auto_fast = resolve_cpop_v32_conditioning(style_preset="ai_auto", target_stars=None, bpm=155.0, music_score=fast_drum_score)
    assert auto_86["star_tier"] == "auto_natural"
    assert auto_86["v32_difficulty"] == 4.8
    assert auto_86["v32_hold_note_ratio"] == 0.58
    assert auto_86["musical_grid"] is False
    assert auto_86["pattern_composer_mode"] == "ranked_composer"
    assert auto_104["v32_difficulty"] == 5.2
    assert auto_104["v32_hold_note_ratio"] == 0.58
    assert auto_86["v32_hold_note_ratio"] > auto_fast["v32_hold_note_ratio"]

    # 2.0 tourney_release (via preset or prompt keyword) routes to pattern_composer_mode="tourney_release"
    tr_preset = resolve_cpop_v32_conditioning(style_preset="tourney_release", target_stars=None, bpm=86.0, music_score=ballad_score)
    tr_prompt = resolve_cpop_v32_conditioning(style_preset="ai_auto", target_stars=None, bpm=104.0, director_prompt="用2.0赛图放手风格")
    assert tr_preset["pattern_composer_mode"] == "tourney_release"
    assert tr_preset["ranked_polish_mode"] == "release_focus"
    assert tr_prompt["pattern_composer_mode"] == "tourney_release"

    mid_rice = resolve_cpop_v32_conditioning(style_preset="rhythm_percussive", target_stars=5.0, bpm=120.0)
    assert mid_rice["v32_hold_note_ratio"] <= 0.20


def test_llm_config_default_timeout_is_180s():
    cfg = LLMConfig(base_url="http://127.0.0.1:8000/v1", model="mock-model")
    assert cfg.timeout_seconds == 180.0


def test_batch_jobs_persists_candidate_ids_and_hydrates_kpis_after_restart(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    app = create_app(repo_root, tmp_path)
    client = app.test_client()
    token = app.config["TOKEN"]
    headers = {"X-ManiaLab-Token": token}

    osz_1 = _make_rhythmic_osz(tmp_path / "persist-1.osz", bpm=148.0, duration_s=5.0, title="Persist One")
    osz_2 = _make_rhythmic_osz(tmp_path / "persist-2.osz", bpm=92.0, duration_s=5.0, title="Persist Two")
    p1 = client.post(
        "/api/import",
        data={"files": (io.BytesIO(osz_1), "persist-1.osz")},
        content_type="multipart/form-data",
        headers=headers,
    ).get_json()["id"]
    p2 = client.post(
        "/api/import",
        data={"files": (io.BytesIO(osz_2), "persist-2.osz")},
        content_type="multipart/form-data",
        headers=headers,
    ).get_json()["id"]

    batch = client.post(
        "/api/batch/agent-generate",
        json={
            "projects": [p1, p2],
            "keysets": [7],
            "style_preset": "ai_auto",
            "draw_count": 1,
            "per_project_overrides": {
                p1: {"draw_count": 2, "style_preset": "rhythm_percussive"},
            },
        },
        headers=headers,
    )
    assert batch.status_code == 200
    batch_id = batch.get_json()["id"]
    snap = _wait_job(client, token, batch_id, timeout=30.0)
    assert snap["status"] == "done", snap
    orig_ids = {
        row["project"]: row["result"]["candidate_ids"]
        for row in snap["items"]
    }
    assert len(orig_ids[p1]) == 2
    assert len(orig_ids[p2]) == 1

    # Simulate a full server restart reading only from disk.
    app.extensions["task_service"].shutdown()

    app2 = create_app(repo_root, tmp_path)
    try:
        client2 = app2.test_client()
        listing = client2.get("/api/batch/jobs?limit=15")
        assert listing.status_code == 200
        jobs = listing.get_json()["items"]
        assert any(j["id"] == batch_id for j in jobs)

        detail_resp = client2.get(f"/api/batch/jobs/{batch_id}")
        assert detail_resp.status_code == 200
        detail = detail_resp.get_json()
        assert detail["view_results_available"] is True
        assert detail["counts"]["total"] == 2
        assert detail["counts"]["done"] == 2

        by_proj = {row["project"]: row for row in detail["items"]}
        assert by_proj[p1]["candidate_ids"] == orig_ids[p1]
        assert by_proj[p2]["candidate_ids"] == orig_ids[p2]
        assert by_proj[p1]["bpm"] == pytest.approx(148.0, abs=0.5)
        assert by_proj[p1]["cached"] is True
        assert by_proj[p1]["override"].get("draw_count") == 2
        assert by_proj[p1]["override"].get("style_preset") == "rhythm_percussive"

        s1 = by_proj[p1]["summary"]
        assert s1["keys"] == 7
        assert isinstance(s1["stars"], (int, float))
        assert s1["total_notes"] > 0
        assert 0.0 <= s1["ln_ratio"] <= 1.0
        assert s1["agent_mode"] == "adaptive_fallback"
        assert s1["variant_count"] == 2
    finally:
        app2.extensions["task_service"].shutdown()


def test_full_visibility_section_comapper_with_ranked_rag_and_before_after_critic_revert(tmp_path):
    import numpy as np
    from manialab.agent.surgical_director import direct_surgical_polish
    from manialab.domain import Note
    from manialab.ranked_atlas import ATLAS_FILENAME, build_ranked_atlas

    # 1. Build a tiny temporary Ranked atlas (7K) so RAG returns real exemplars.
    songs = tmp_path / "Songs"
    beat_ms = 500.0
    lines = [
        "osu file format v14", "", "[General]", "AudioFilename: a.mp3", "Mode: 3", "",
        "[Metadata]", "Title: 范例曲", "TitleUnicode: 范例曲", "Artist: Human", "ArtistUnicode: 人类谱师",
        "Creator: RankedMapper", "Version: 7K LN", "BeatmapSetID: 88888", "",
        "[Difficulty]", "CircleSize: 7", "", "[TimingPoints]", "0,500,4,2,0,100,1,0", "", "[HitObjects]",
    ]
    for b in range(20):
        for s in range(4):
            t = int(b * 2000 + s * 500)
            l1 = (b + s) % 3
            l2 = 6 - ((b + s + 1) % 3)
            x1 = int(round((l1 + 0.5) * 512 / 7))
            x2 = int(round((l2 + 0.5) * 512 / 7))
            lines.append(f"{x1},192,{t},128,0,{t + 500}:0:0:0:0:")
            lines.append(f"{x2},192,{t},128,0,{t + 500}:0:0:0:0:")
    (songs / "ex").mkdir(parents=True)
    (songs / "ex" / "ex.osu").write_text("\n".join(lines) + "\n", encoding="utf-8")
    data_root = tmp_path / "data"
    build_ranked_atlas(songs, data_root / ATLAS_FILENAME, min_notes=50)

    # 2. Synthetic stems: active 0..14s (with 2s vocal rest 4..6s and strong drum hit at 8s seam), dead silence 14..18s.
    sr = 8000
    t = np.arange(sr * 18, dtype=np.float32) / sr
    voc = np.zeros_like(t)
    voc[(t >= 0.5) & (t < 4.0)] = 0.35 * np.sin(2 * np.pi * 330.0 * t[(t >= 0.5) & (t < 4.0)])
    voc[(t >= 6.0) & (t < 13.5)] = 0.40 * np.sin(2 * np.pi * 392.0 * t[(t >= 6.0) & (t < 13.5)])
    drums = np.zeros_like(t)
    drums[t < 14.0] = 0.12 * np.sin(2 * np.pi * 80.0 * t[t < 14.0])
    drums[(t >= 8.0) & (t < 8.15)] = 0.65 * np.sin(2 * np.pi * 65.0 * t[(t >= 8.0) & (t < 8.15)])
    zeros = np.zeros_like(t)
    stems = {"vocals": voc, "drums": drums, "piano": zeros, "guitar": zeros, "other": zeros, "bass": zeros}

    # Base V32 chart: empty at 6000ms (vocal entry), empty at 8000ms (seam), plus outro ghost at 16500ms!
    base_notes = []
    for b in range(7):
        for s in range(4):
            ts = int(b * 2000 + s * 500)
            if ts in (6000, 8000):
                continue
            base_notes.append(Note(start=ts, end=ts, lane=(b + s) % 7))
    base_notes.append(Note(start=16500, end=16500, lane=0))  # outro dead air!

    music_score = {
        "song_profile": {"bpm": 120.0, "offset_ms": 0.0, "meter": 4, "bar_count": 9, "duration_s": 18.0},
        "sections": [
            {"section_id": "S0", "role": "chorus", "start_bar": 0, "end_bar": 7},
        ],
        "bars": [{"bar_index": b, "dominant_actor": "vocals", "section_role": "chorus", "beat_events": []} for b in range(9)],
        "repeat_groups": [],
        "vocal_phrases": [],
    }

    seen_section_payloads = []
    seen_critic_payloads = []

    def mock_transport(_endpoint, body, _cfg):
        sys_msg = body["messages"][0]["content"]
        payload = json.loads(body["messages"][1]["content"])
        if "Ranked 级总谱师" in sys_msg:
            seen_section_payloads.append(payload)
            # Resculpt bars 1..3 (2..6s active music) symmetrically!
            rows = []
            for b in (1, 2):
                rows.extend([
                    {"bar": b, "beat": 0.0, "pattern": ".H..H.."},
                    {"bar": b, "beat": 1.0, "pattern": ".^..^H."},
                    {"bar": b, "beat": 2.0, "pattern": "..H..^."},
                    {"bar": b, "beat": 3.0, "pattern": "..^..o."},
                ])
            reply = {
                "phrase_resculpts": [{
                    "start_bar": 1, "end_bar": 3, "design_intent": "副歌对称压放门", "allow_dump": False, "grid_rows": rows,
                }],
                "leak_fills": [],
                "delete_notes": [],
                "trim_tails": [],
                "motif_links": [],
                "phrase_tail_extensions": [],
                "bar_sculpts": [],
                "creation_notes": [{"time_ms": 2000, "section": "S0", "title": "副歌对称压放", "detail": "重构 1-2 小节"}],
            }
        else:
            seen_critic_payloads.append(payload)
            # Critic inspects Before/After and reverts [1, 3] back to V32!
            reply = {
                "approved": False,
                "verdict": "回退 [1,3] 窗口测试只进不退兜底",
                "revert_window_bars": [[1, 3]],
            }
        return {
            "choices": [{"message": {"content": json.dumps(reply, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 50, "total_tokens": 100},
        }

    cfg = LLMConfig(base_url="https://mock.local/v1", model="mock-comapper", api_key="sk-mock-secret")
    client = OpenAICompatibleClient(cfg, transport=mock_transport)
    out = direct_surgical_polish(
        base_notes,
        music_score,
        {"title": "测试", "overall_direction": "层次鲜明"},
        client=client,
        keys=7,
        bpm=120.0,
        offset_ms=0.0,
        meter=4,
        division=4,
        max_rounds=1,
        stems=stems,
        sample_rate=sr,
        section_boundaries_ms=[8000],
        data_root=data_root,
    )

    # Stage 0 cleaned outro ghost & repaired seam dropout at 8000ms.
    assert out["acoustic_audit"]["fixes"]["removed_dead_air"] == 1
    assert out["acoustic_audit"]["fixes"]["repaired_seams"] == 1
    assert all(n.start <= out["acoustic_audit"]["last_audible_ms"] + 250 for n in out["edited"]["notes"])
    assert any(abs(n.start - 8000) <= 25 for n in out["edited"]["notes"])

    # Stage 2 saw 100% section ASCII + stem energy sidebar + Ranked exemplar!
    assert len(seen_section_payloads) == 1
    sp = seen_section_payloads[0]
    assert "Stem 0-9: V D" in sp["full_section_ascii"]
    assert "[PHRASE_ENTRY_LEAK" in sp["full_section_ascii"]
    assert len(sp["ranked_human_exemplars"]) >= 1
    assert sp["ranked_human_exemplars"][0]["title"] == "范例曲"

    # Stage 3 received BEFORE vs AFTER ASCII and reverted [1, 3] cleanly!
    assert len(seen_critic_payloads) == 1
    cp = seen_critic_payloads[0]
    assert cp["window_comparisons"][0]["before_v32_ascii"]
    assert cp["window_comparisons"][0]["after_agent_ascii"]
    assert out["edited"]["surgical_report"]["phrase_resculpts_count"] == 1
    assert out["edited"]["surgical_report"]["reverted_windows_count"] == 1
    assert out["edited"]["surgical_report"]["section_passes"] == 1
    assert out["edited"]["surgical_report"]["ranked_exemplars_used"] >= 1
    # Verify lane 1 LN from resculpt was actually rolled back!
    assert not any(n.lane == 1 and n.start == 2000 and n.end == 2500 for n in out["edited"]["notes"])


def test_surgical_editor_orthogonal_sculpts_and_mirror_landmark_guard():
    from manialab.compiler.surgical_editor import _apply_bar_sculpt, _validate_resculpt_window
    from manialab.domain import Note

    bpm = 120.0
    beat_ms = 500.0
    bar_ms = 2000.0
    base: list[Note] = []
    # 4 bars: simultaneous 3-LN chords at beat 0, stepped LNs at beat 2..3
    for b in range(4):
        t0 = int(b * bar_ms)
        for l in (0, 2, 4):
            base.append(Note(start=t0, end=t0 + 500, lane=l))
        base.append(Note(start=t0 + 1000, end=t0 + 1250, lane=1))
        base.append(Note(start=t0 + 1250, end=t0 + 1500, lane=3))
        base.append(Note(start=t0 + 1500, end=t0 + 1750, lane=5))

    fan_out, err = _apply_bar_sculpt(
        base, {"kind": "fan_release", "start_bar": 0, "end_bar": 2, "direction": "left_to_right"},
        keys=7, bpm=bpm, offset_ms=0.0, beat_ms=beat_ms, bar_ms=bar_ms,
    )
    assert err == "" and fan_out is not None
    b0_fan = sorted([n for n in fan_out if n.start == 0], key=lambda n: n.lane)
    assert b0_fan[0].end < b0_fan[1].end < b0_fan[2].end

    conv_out, err = _apply_bar_sculpt(
        base, {"kind": "convergent_release", "start_bar": 0, "end_bar": 1},
        keys=7, bpm=bpm, offset_ms=0.0, beat_ms=beat_ms, bar_ms=bar_ms,
    )
    assert err == "" and conv_out is not None
    b0_step = [n for n in conv_out if 1000 <= n.start <= 1500]
    assert len({n.end for n in b0_step}) == 1

    hyb_out, err = _apply_bar_sculpt(
        base, {"kind": "hybrid_texture", "start_bar": 0, "end_bar": 2, "mode": "flip_by_bar"},
        keys=7, bpm=bpm, offset_ms=0.0, beat_ms=beat_ms, bar_ms=bar_ms,
    )
    assert err == "" and hyb_out is not None
    b0_ch = [n for n in hyb_out if n.start == 0]
    assert any(n.end > n.start for n in b0_ch) and any(n.end == n.start for n in b0_ch)

    bad_ml, bad_err = _apply_bar_sculpt(
        base, {"kind": "mirror_landmark", "start_bar": 0, "end_bar": 3},
        keys=7, bpm=bpm, offset_ms=0.0, beat_ms=beat_ms, bar_ms=bar_ms,
    )
    assert bad_ml is None and bad_err == "mirror_landmark_max_2_bars"

    # allow_mirror_landmark permits <= 2 bars with >= 3 distinct shapes, rejects >= 3 bars.
    sym_rows = [
        Note(start=0, end=0, lane=0), Note(start=0, end=0, lane=6),
        Note(start=250, end=250, lane=1), Note(start=250, end=250, lane=5),
        Note(start=500, end=500, lane=2), Note(start=500, end=500, lane=4),
        Note(start=750, end=750, lane=0), Note(start=750, end=750, lane=6),
        Note(start=1000, end=1000, lane=1), Note(start=1000, end=1000, lane=5),
        Note(start=1250, end=1250, lane=2), Note(start=1250, end=1250, lane=4),
    ]
    ok2, _ = _validate_resculpt_window(
        sym_rows, sym_rows, keys=7, allow_dump=False, allow_mirror_landmark=True, window_bars=2,
    )
    assert ok2 is True
    ok4, r4 = _validate_resculpt_window(
        sym_rows, sym_rows, keys=7, allow_dump=False, allow_mirror_landmark=True, window_bars=4,
    )
    assert ok4 is False and "resculpt_robotic_symmetry" in r4
