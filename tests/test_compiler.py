"""Tests for Ticket #09: template-free native 6-10K choreography compiler."""
from __future__ import annotations

import pytest

from manialab.compiler import (
    build_adaptive_blueprint,
    compile_chart,
    enforce_guardrails,
    render_bars_ascii,
    render_key_moments_ascii,
    validate_blueprint,
)
from manialab.domain import Note, parse_osu, validate


def _synthetic_score(
    *,
    bpm: float = 132.0,
    bar_count: int = 32,
    meter: int = 4,
    tempo_feel: str = "upbeat_pop",
    drum_density: float = 6.0,
    piano_prom: float = 0.65,
    guitar_prom: float = 0.3,
    vocal_cov: float = 0.75,
) -> dict:
    beat_ms = 60000.0 / bpm
    bar_ms = beat_ms * meter
    bars = []
    for b in range(bar_count):
        b_start = b * bar_ms
        events = []
        for beat in range(meter):
            t_ms = b_start + beat * beat_ms
            if beat in (0, 2):
                events.append({"actor": "drums_kick", "time_ms": t_ms, "end_ms": t_ms, "strength": 0.9, "bar": b, "beat": beat})
            if beat in (1, 3):
                events.append({"actor": "drums_snare", "time_ms": t_ms, "end_ms": t_ms, "strength": 0.85, "bar": b, "beat": beat})
            events.append({
                "actor": "vocals",
                "time_ms": t_ms,
                "end_ms": t_ms + beat_ms * 0.85,
                "strength": 0.8,
                "bar": b,
                "beat": beat,
                "pitch_hz": 240.0 + ((b + beat) % 6) * 65.0,
            })
            events.append({
                "actor": "piano",
                "time_ms": t_ms + beat_ms * 0.5,
                "end_ms": t_ms + beat_ms * 0.95,
                "strength": 0.7,
                "bar": b,
                "beat": beat + 0.5,
            })
        bars.append({
            "bar_index": b,
            "start_ms": b_start,
            "end_ms": b_start + bar_ms,
            "bpm": bpm,
            "meter": meter,
            "section_id": "S1" if b < 8 else "S2" if b < 16 else "S3" if b < 24 else "S4",
            "section_role": "intro" if b < 8 else "verse" if b < 16 else "chorus" if b < 24 else "outro",
            "energy_norm": 0.35 if b < 8 else 0.6 if b < 16 else 0.95 if b < 24 else 0.4,
            "dominant_actor": "vocals",
            "active_actors": ["vocals", "drums", "piano"],
            "actor_energy": {"vocals": 0.75, "drums": 0.7, "piano": piano_prom, "guitar": guitar_prom, "other": 0.2},
            "bass_rms": 0.9,
            "bass_drop_cue": b == 16,
            "beat_events": events,
        })
    sections = [
        {"section_id": "S1", "role": "intro", "start_bar": 0, "end_bar": 8, "start_ms": 0.0, "end_ms": 8 * bar_ms, "energy_mean": 0.35},
        {"section_id": "S2", "role": "verse", "start_bar": 8, "end_bar": 16, "start_ms": 8 * bar_ms, "end_ms": 16 * bar_ms, "energy_mean": 0.6},
        {"section_id": "S3", "role": "chorus", "start_bar": 16, "end_bar": 24, "start_ms": 16 * bar_ms, "end_ms": 24 * bar_ms, "energy_mean": 0.95},
        {"section_id": "S4", "role": "outro", "start_bar": 24, "end_bar": 32, "start_ms": 24 * bar_ms, "end_ms": 32 * bar_ms, "energy_mean": 0.4},
    ]
    return {
        "schema_version": 1,
        "stem_source": "bs_roformer_sw",
        "neural_stems": True,
        "primary_actors": ["vocals", "drums", "piano", "guitar", "other"],
        "aux_bass_only": True,
        "song_profile": {
            "bpm": bpm,
            "offset_ms": 0.0,
            "meter": meter,
            "tempo_feel": tempo_feel,
            "duration_s": round(bar_count * bar_ms / 1000.0, 2),
            "bar_count": bar_count,
            "vocal_coverage": vocal_cov,
            "piano_prominence": piano_prom,
            "guitar_prominence": guitar_prom,
            "drum_density_per_bar": drum_density,
            "dynamic_range": 0.6,
        },
        "sections": sections,
        "repeat_groups": [{"group_id": "G1", "role": "verse", "instances": ["S2", "S4"], "similarity": 0.92}],
        "vocal_phrases": [{"phrase_id": "P1", "start_ms": 0.0, "end_ms": beat_ms * 3.85, "start_bar": 0, "end_bar": 0, "syllable_count": 4, "breath_gap_after_ms": 800.0, "pickup_beats_before_bar": 0.0}],
        "drum_summary": {"kick_count": bar_count * 2, "snare_count": bar_count * 2, "cymbal_count": 0},
        "bars": bars,
    }


def test_validate_blueprint_rejects_bass_and_out_of_range():
    with pytest.raises(ValueError, match="bass"):
        validate_blueprint({
            "keys": 7,
            "sections": [{"start_bar": 0, "end_bar": 4, "layer_routing": {"primary_actors": ["bass"]}}],
        })
    with pytest.raises(ValueError, match="键数"):
        validate_blueprint({"keys": 5, "sections": []})
    with pytest.raises(ValueError, match="lane"):
        validate_blueprint({
            "keys": 7,
            "beat_overrides": [{"bar": 0, "beat": 0.0, "lane": 7, "duration_beats": 1.0}],
        })


@pytest.mark.parametrize("keys", [6, 7, 8, 9, 10])
def test_compile_all_6_to_10k_valid_fast_with_bookmarks_and_stars(keys):
    score = _synthetic_score(bar_count=32)
    bp = build_adaptive_blueprint(score, keys=keys, style_preset="ai_auto")
    res = compile_chart(score, bp, title=f"Synth {keys}K")

    assert res["compile_ms"] < 500.0, f"{keys}K compile too slow: {res['compile_ms']}ms"
    assert validate(res["notes"], keys)["valid"] is True
    assert len(res["notes"]) > 30
    assert res["metrics"]["stars"] >= 0.0
    assert "Bookmarks:" in res["osu_text"]
    parsed = parse_osu(res["osu_text"])
    assert parsed["keys"] == keys
    assert validate(parsed["notes"], keys)["valid"] is True


def test_six_orthogonal_dimensions_act_independently():
    score = _synthetic_score(bpm=120.0, bar_count=8)

    # Dim 1: actor_chord_size (kick=2, snare=3)
    res_d1 = compile_chart(score, {
        "keys": 7,
        "sections": [{
            "start_bar": 0, "end_bar": 4,
            "layer_routing": {
                "primary_actors": ["drums_kick", "drums_snare"],
                "actor_chord_size": {"drums_kick": 2, "drums_snare": 3},
            },
            "tail_grammar": {"mode": "staccato_tap", "ln_ratio_target": 0.0},
            "density_dynamics": {"max_chord_size": 4},
        }],
    })
    assert res_d1["metrics"]["max_chord_size"] == 3
    assert res_d1["metrics"]["ln_ratio"] == 0.0

    # Dim 2: polarity subset + polarity_shift_at_bar
    res_d2 = compile_chart(score, {
        "keys": 7,
        "sections": [{
            "start_bar": 0, "end_bar": 4,
            "layer_routing": {"primary_actors": ["drums_kick"]},
            "spatial_topology": {"lane_subset": "even_polarity", "polarity_shift_at_bar": 2},
            "tail_grammar": {"mode": "staccato_tap", "ln_ratio_target": 0.0},
        }],
    })
    bar_ms = 2000.0
    lanes_before = {n.lane for n in res_d2["notes"] if n.start < 2 * bar_ms}
    lanes_after = {n.lane for n in res_d2["notes"] if 2 * bar_ms <= n.start < 4 * bar_ms}
    assert lanes_before and all(l % 2 == 0 for l in lanes_before)
    assert lanes_after and all(l % 2 == 1 for l in lanes_after)

    # Dim 3: staccato_tap vs phrase_hold contrast
    res_tap = compile_chart(score, {
        "keys": 7,
        "sections": [{"start_bar": 0, "end_bar": 4, "tail_grammar": {"mode": "staccato_tap", "ln_ratio_target": 0.0}}],
    })
    res_hold = compile_chart(score, {
        "keys": 7,
        "sections": [{"start_bar": 0, "end_bar": 4, "tail_grammar": {"mode": "phrase_hold", "ln_ratio_target": 1.0}}],
    })
    assert res_tap["metrics"]["ln_ratio"] == 0.0
    assert res_hold["metrics"]["ln_ratio"] >= 0.5
    assert res_hold["metrics"]["ln_ratio"] > res_tap["metrics"]["ln_ratio"] + 0.4

    # Dim 4: breath_beats_before_end leaves quiet tail before bar 4
    res_d4 = compile_chart(score, {
        "keys": 7,
        "sections": [{
            "start_bar": 0, "end_bar": 4,
            "layer_routing": {"primary_actors": ["drums_kick", "drums_snare"]},
            "tail_grammar": {"mode": "staccato_tap", "ln_ratio_target": 0.0},
            "density_dynamics": {"breath_beats_before_end": 2.0},
        }],
    })
    assert all(n.start < 4 * bar_ms - 950 for n in res_d4["notes"] if n.start < 4 * bar_ms)

    # Dim 5: motif_links horizontal_mirror natively on 10K
    res_d5 = compile_chart(score, {
        "keys": 10,
        "sections": [{
            "start_bar": 0, "end_bar": 8,
            "layer_routing": {"primary_actors": ["drums_kick"]},
            "spatial_topology": {"lane_subset": [0, 1, 2]},
            "tail_grammar": {"mode": "staccato_tap", "ln_ratio_target": 0.0},
        }],
        "motif_links": [{"source_start_bar": 0, "source_end_bar": 2, "target_start_bar": 4, "transform": "horizontal_mirror"}],
    })
    src = [(n.start, 9 - n.lane) for n in res_d5["notes"] if n.start < 2 * bar_ms]
    tgt = [(n.start - 4 * bar_ms, n.lane) for n in res_d5["notes"] if 4 * bar_ms <= n.start < 6 * bar_ms]
    assert src and sorted(src) == sorted(tgt)

    # Dim 6: manual beat_overrides with replace_bar
    res_d6 = compile_chart(score, {
        "keys": 7,
        "sections": [{"start_bar": 0, "end_bar": 4, "layer_routing": {"primary_actors": ["drums_kick"]}}],
        "beat_overrides": [
            {"bar": 1, "beat": 0.0, "lane": 6, "duration_beats": 4.0, "replace_bar": True, "note_tag": "pick1"},
            {"bar": 1, "beat": 1.0, "lane": 4, "duration_beats": 3.0, "replace_bar": False, "note_tag": "pick2"},
            {"bar": 1, "beat": 2.0, "lane": 2, "duration_beats": 2.0, "replace_bar": False, "note_tag": "pick3"},
            {"bar": 2, "beat": 0.0, "lane": 1, "duration_beats": 1.0, "replace_bar": True, "note_tag": "drop"},
        ],
    })
    bar1_lanes = sorted(n.lane for n in res_d6["notes"] if int(n.start // bar_ms) == 1)
    assert bar1_lanes == [2, 4, 6]
    assert validate(res_d6["notes"], 7)["valid"] is True


def test_guardrails_repair_malicious_overlaps_and_hand_caps():
    bad = [Note(1000, 4000, lane=l) for l in range(7)]  # 7 simultaneous holds!
    bad.append(Note(1000, 1000, lane=0))  # exact same start+lane collision
    bad.append(Note(2000, 3500, lane=1))  # overlapping inside hold
    fixed, report = enforce_guardrails(
        bad, keys=7, bpm=120.0, offset_ms=0.0, division=4,
        max_simultaneous_holds=4, max_holds_per_hand=2,
    )
    assert validate(fixed, 7)["valid"] is True
    assert report["deduped_or_relocated"] >= 1
    assert report["trimmed_overlaps"] >= 1 or report["released_for_hand_cap"] >= 1


def test_ascii_renderer_outputs_readable_grid():
    notes = [Note(0, 0, 0), Note(500, 1500, 2), Note(500, 1500, 6)]
    text = render_bars_ascii(notes, keys=7, bpm=120.0, offset_ms=0.0, start_bar=0, end_bar=1, division=4)
    assert "Time flows TOP -> DOWN | 7K" in text
    assert "=== Bar 00" in text
    assert "o" in text and "H" in text and "|" in text and "^" in text

    score = _synthetic_score(bar_count=8)
    windows = render_key_moments_ascii(notes, score, keys=10, max_windows=2, window_bars=1, highlight_bars=[0])
    assert "10K" in windows


def test_adaptive_blueprint_differentiates_fast_vs_ballad():
    fast = _synthetic_score(bpm=185.0, tempo_feel="high_bpm_fast", drum_density=9.0, piano_prom=0.2, guitar_prom=0.8, vocal_cov=0.4)
    ballad = _synthetic_score(bpm=74.0, tempo_feel="slow_ballad", drum_density=2.0, piano_prom=0.85, guitar_prom=0.2, vocal_cov=0.9)
    bp_fast = build_adaptive_blueprint(fast, keys=7, style_preset="ai_auto")
    bp_ballad = build_adaptive_blueprint(ballad, keys=7, style_preset="ai_auto")

    assert bp_fast["sections"][1]["density_dynamics"]["density_scale"] > bp_ballad["sections"][1]["density_dynamics"]["density_scale"]
    assert bp_ballad["sections"][1]["tail_grammar"]["ln_ratio_target"] > bp_fast["sections"][1]["tail_grammar"]["ln_ratio_target"]
    assert "guitar" in bp_fast["sections"][0]["layer_routing"]["primary_actors"]
    assert "piano" in bp_ballad["sections"][0]["layer_routing"]["primary_actors"]


def test_86bpm_anchor_plus_active_no_center_jack_wall():
    """Regression for user's real 86 BPM ballad: no center-column jack wall or blind jack metric."""
    score = _synthetic_score(bpm=86.0, bar_count=12, tempo_feel="slow_ballad")
    res = compile_chart(score, {
        "keys": 7,
        "division": 4,
        "sections": [{
            "section_id": "S1",
            "role": "chorus",
            "start_bar": 0,
            "end_bar": 12,
            "layer_routing": {
                "primary_actors": ["vocals", "drums_kick", "drums_snare", "piano"],
                "actor_chord_size": {"drums_kick": 2},
            },
            "spatial_topology": {
                "lane_subset": "all",
                "motion": "anchor_plus_active",
                "anchor_lane": 3,
            },
            "tail_grammar": {"mode": "natural_sustain", "ln_ratio_target": 0.4},
            "density_dynamics": {"density_scale": 1.0, "max_chord_size": 3},
        }],
    })
    m = res["metrics"]
    assert validate(res["notes"], 7)["valid"] is True
    assert m["short_jack_threshold_ms"] > 300.0  # BPM-adaptive threshold catches 1/4-beat jacks at 86 BPM
    assert m["short_jack_count"] == 0, m
    assert m["max_lane_share"] <= 0.30, m
    assert m["max_consecutive_same_lane"] <= 2, m


def test_compile_uses_v32_skeleton_as_truth_source_without_hallucinating_silence():
    """When skeleton_notes are present, notes must align to skeleton timestamps (silent bars stay empty)."""
    score = _synthetic_score(bpm=120.0, bar_count=8)
    # Provide skeleton events ONLY in bars 0..1 (0..4000ms); bars 2..7 MUST stay empty.
    skel = [
        Note(start=0, end=500, lane=1),
        Note(start=500, end=500, lane=4),
        Note(start=1000, end=1500, lane=2),
        Note(start=2000, end=2000, lane=0),
        Note(start=2000, end=2000, lane=6),
        Note(start=2500, end=3000, lane=3),
    ]
    res = compile_chart(score, {
        "keys": 7,
        "sections": [{
            "section_id": "S1", "role": "verse", "start_bar": 0, "end_bar": 8,
            "layer_routing": {"primary_actors": ["vocals", "drums_kick", "piano"]},
            "spatial_topology": {"lane_subset": "all", "motion": "free_flow"},
            "tail_grammar": {"mode": "natural_sustain", "ln_ratio_target": 0.4},
            "density_dynamics": {"density_scale": 1.0, "max_chord_size": 3},
        }],
    }, skeleton_notes=skel)
    assert res["used_skeleton"] is True
    assert validate(res["notes"], 7)["valid"] is True
    assert len(res["notes"]) == len(skel)
    assert all(n.start < 4000 for n in res["notes"])


def test_surgical_editor_preserves_v32_patterns_and_enforces_safety_floor():
    """Verify non-destructive motif mirror, tail extension, and rollback of cliff-creating edits."""
    from manialab.compiler import apply_surgical_edits

    score = _synthetic_score(bpm=120.0, bar_count=8)
    bar_ms = 2000.0
    # Create realistic polyphonic V32-like base chart across all 8 bars.
    base_notes = []
    for b in range(8):
        b0 = b * bar_ms
        for beat in range(4):
            t = int(round(b0 + beat * 500))
            lane_a = (b + beat * 2) % 7
            lane_b = (lane_a + 3) % 7
            base_notes.append(Note(start=t, end=t + (400 if beat % 2 == 0 else 0), lane=lane_a))
            if beat in (0, 2):
                base_notes.append(Note(start=t, end=t, lane=lane_b))

    # 1. Valid gentle edit: mirror bar 0..1 -> bar 4..5 + extend one note tail + 1 bar override
    res = apply_surgical_edits(
        base_notes,
        score,
        {
            "motif_links": [{"source_start_bar": 0, "source_end_bar": 2, "target_start_bar": 4, "transform": "horizontal_mirror"}],
            "phrase_tail_extensions": [{"time_ms": 1900.0, "breath_gap_ms": 800.0}],
            "beat_overrides": [{"bar": 7, "beat": 0.0, "lane": 3, "duration_beats": 1.0, "replace_bar": False, "note_tag": "ending"}],
            "creation_notes": [{"time_ms": 8000, "section": "S2", "title": "镜像呼应", "detail": "复用首段并水平镜像"}],
        },
        keys=7,
        bpm=120.0,
        offset_ms=0.0,
        meter=4,
    )
    sr = res["surgical_report"]
    assert validate(res["notes"], 7)["valid"] is True
    assert sr["applied_count"] >= 2
    assert sr["retained_ratio"] >= 0.60
    assert "Bookmarks:" in res["osu_text"]

    # 2. Malicious cliff-creating edit: wiping bar 0..3 with replace_bar=True MUST be rejected!
    malicious = apply_surgical_edits(
        base_notes,
        score,
        {
            "beat_overrides": [
                {"bar": b, "beat": 0.0, "lane": 0, "duration_beats": 0.0, "replace_bar": True, "note_tag": "wipe"}
                for b in range(4)
            ],
        },
        keys=7,
        bpm=120.0,
        offset_ms=0.0,
        meter=4,
    )
    msr = malicious["surgical_report"]
    assert msr["rejected_count"] >= 1
    assert msr["retained_ratio"] == 1.0
    assert len(malicious["notes"]) == len(base_notes)

    # 3. Verify polarize_window & sustain_freeze preserve timing & record edit_timestamps_ms
    sculpted = apply_surgical_edits(
        base_notes,
        score,
        {
            "bar_sculpts": [
                {"kind": "polarize_window", "start_bar": 2, "end_bar": 4, "lane_subset": "even_polarity"},
                {"kind": "sustain_freeze", "start_bar": 6, "end_bar": 7},
            ],
        },
        keys=7,
        bpm=120.0,
        offset_ms=0.0,
        meter=4,
    )
    ssr = sculpted["surgical_report"]
    assert validate(sculpted["notes"], 7)["valid"] is True
    assert ssr["applied_count"] == 2
    assert len(ssr["edit_timestamps_ms"]) >= 2
    assert int(round(2 * bar_ms)) in sculpted["bookmarks"]
    assert int(round(6 * bar_ms)) in sculpted["bookmarks"]
    # Every note in bars 2..3 mapped to even polarity (0, 2, 4, 6) whenever collision-free.
    bar2_lanes = [n.lane for n in sculpted["notes"] if 2 * bar_ms <= n.start < 4 * bar_ms]
    assert bar2_lanes and all(l % 2 == 0 for l in bar2_lanes)
    # Bar 6 notes stretched into holds.
    bar6_holds = [n for n in sculpted["notes"] if 6 * bar_ms <= n.start < 7 * bar_ms and n.end > n.start]
    assert len(bar6_holds) >= 2


def test_musical_grid_accepts_4_8_3_6_12_and_rejects_1_9():
    from manialab.timing import grid_report, snap_musical_ms

    bpm, offset = 75.0, 0.0  # 800 ms/beat — C-Pop slow ballad
    beat_ms = 60000.0 / bpm
    valid_fracs = (0.0, 0.25, 0.5, 0.75, 1 / 8, 3 / 8, 5 / 8, 7 / 8, 1 / 3, 2 / 3, 1 / 6, 5 / 6, 1 / 12, 11 / 12)
    valid_notes = [Note(start=round(offset + (i + f) * beat_ms), end=round(offset + (i + f) * beat_ms), lane=i % 7) for i, f in enumerate(valid_fracs)]
    rep = grid_report(valid_notes, {"bpm": bpm, "offset": offset, "division": 4}, musical_grid=True)
    assert rep["off_grid"] == 0, rep
    assert rep["musical_grid"] is True

    # 1/9 beat is not an authentic C-Pop subdivision and MUST fail musical_grid check!
    ninth_ms = round(offset + (2 + 1 / 9.0) * beat_ms)
    bad_rep = grid_report([Note(start=ninth_ms, end=ninth_ms, lane=0)], {"bpm": bpm, "offset": offset, "division": 4}, musical_grid=True)
    assert bad_rep["off_grid"] == 1

    # Quarter-note bias pulls slight drift (+7ms from 1/4) onto exact 1/4 instead of 1/12.
    q_ms = offset + 1.25 * beat_ms
    assert snap_musical_ms(q_ms + 7.0, bpm, offset) == round(q_ms)


def test_leak_radar_fills_single_bar_sculpt_and_per_bar_override_isolation():
    from manialab.compiler.surgical_editor import apply_surgical_edits, detect_unmapped_onsets

    score = _synthetic_score(bpm=120.0, bar_count=10)
    beat_ms = 500.0
    bar_ms = 2000.0
    base_notes = [
        Note(start=int(b * bar_ms + step * beat_ms), end=int(b * bar_ms + step * beat_ms), lane=(b + step) % 7)
        for b in range(10) if b != 4
        for step in range(4)
    ]
    # Add high-energy vocal onset inside empty bar 4 -> radar MUST detect it!
    score["vocal_events"] = [
        {"start_ms": 4 * bar_ms + 500.0, "end_ms": 4 * bar_ms + 1000.0, "energy": 0.88},
        {"start_ms": 1 * bar_ms + 500.0, "end_ms": 1 * bar_ms + 750.0, "energy": 0.90},  # already mapped!
    ]
    leaks = detect_unmapped_onsets(base_notes, score, keys=7, bpm=120.0, offset_ms=0.0, meter=4, musical_grid=True)
    assert any(lk["actor"] == "vocals" and abs(lk["time_ms"] - (4 * bar_ms + 500.0)) <= 10 for lk in leaks), leaks
    assert not any(abs(lk["time_ms"] - (1 * bar_ms + 500.0)) <= 65 for lk in leaks), leaks

    # Single-bar sculpt (end_bar == start_bar), leak fill, AND 1 good + 1 bad (wiping) bar override!
    res = apply_surgical_edits(
        base_notes,
        score,
        {
            "leak_fills": [{"time_ms": 4 * bar_ms + 500.0, "lane": 3, "duration_beats": 1.0, "reason": "补漏人声"}],
            "bar_sculpts": [{"kind": "breath_cutout", "start_bar": 2, "end_bar": 2, "beats": 0.75}],
            "beat_overrides": [
                {"bar": 7, "beat": 0.0, "lane": 0, "duration_beats": 1.0, "replace_bar": False, "note_tag": "ok"},
                {"bar": 0, "beat": 0.0, "lane": 0, "duration_beats": 0.0, "replace_bar": True, "note_tag": "wipe"},
            ],
        },
        keys=7,
        bpm=120.0,
        offset_ms=0.0,
        meter=4,
        musical_grid=True,
    )
    sr = res["surgical_report"]
    assert validate(res["notes"], 7)["valid"] is True
    assert sr["leaks_filled_count"] == 1
    assert any(op["kind"] == "bar_sculpt" and "breath_cutout@2-2" in op["label"] for op in sr["applied_ops"]), sr
    assert any(op["kind"] == "beat_overrides" and "bar 7" in op["label"] for op in sr["applied_ops"]), sr
    assert int(round(4 * bar_ms + 500.0)) in res["bookmarks"]


def test_tourney_release_v7_and_surgical_primitives_preserve_clean_grid():
    from manialab.compiler.surgical_editor import apply_surgical_edits
    from manialab.sculptural_composer import rearrange_v32_notes_sculptural

    bpm = 86.0
    beat_ms = 60000.0 / bpm
    bar_ms = beat_ms * 4.0
    score = _synthetic_score(bpm=bpm, bar_count=12)
    score["sections"] = [
        {"section_id": "S1", "role": "intro", "start_bar": 0, "end_bar": 2},
        {"section_id": "S2", "role": "verse", "start_bar": 2, "end_bar": 6},
        {"section_id": "S3", "role": "chorus", "start_bar": 6, "end_bar": 12},
    ]
    base_notes = []
    for b in range(12):
        for step in range(4):
            t = int(round(b * bar_ms + step * beat_ms))
            l1 = (b + step * 2) % 7
            base_notes.append(Note(start=t, end=t + int(round(beat_ms * 0.5)), lane=l1))

    # 1. ManiaLab 2.0 tourney_release v7 produces valid long-rail balanced 7K LN chart
    tr_notes, tr_rep = rearrange_v32_notes_sculptural(
        base_notes,
        keys=7,
        bpm=bpm,
        offset_ms=0.0,
        division=4,
        style="tourney_release",
        target_ln_ratio=0.58,
    )
    assert validate(tr_notes, 7)["valid"] is True
    assert tr_rep["mode"] == "tourney_release"
    assert tr_rep["choreography_version"] == "tourney_release_v7"
    assert sum(1 for n in tr_notes if n.end > n.start) > len(tr_notes) * 0.4

    # 2. Surgical primitives: release_cascade & anchor_counterpoint
    surg = apply_surgical_edits(
        base_notes,
        score,
        {
            "bar_sculpts": [
                {"kind": "release_cascade", "start_bar": 2, "end_bar": 4},
                {"kind": "anchor_counterpoint", "start_bar": 6, "end_bar": 8, "anchor_side": "alternate"},
            ],
        },
        keys=7,
        bpm=bpm,
        offset_ms=0.0,
        meter=4,
    )
    assert validate(surg["notes"], 7)["valid"] is True
    assert surg["surgical_report"]["applied_count"] == 2


def test_align_ln_tails_to_musical_grid_fixes_fln_29ms_gap():
    from manialab.timing import grid_report
    from manialab.v32_charts import align_ln_tails_to_musical_grid

    bpm, offset = 86.0, 489.0
    beat_ms = 60000.0 / bpm
    s1 = round(offset)
    s2 = round(offset + beat_ms)
    # 29ms (~1/24 beat) before s2 is off the {1/4,1/8,1/3,1/6,1/12} grid.
    bad_end = s2 - 29
    osu = (
        "osu file format v14\n\n[General]\nMode:3\n\n[Difficulty]\nCircleSize:7\n\n"
        f"[TimingPoints]\n{offset},{beat_ms:.6f},4,2,0,100,1,0\n\n[HitObjects]\n"
        f"36,192,{s1},128,0,{bad_end}:0:0:0:0:\n"
        f"36,192,{s2},1,0,0:0:0:0:\n"
    )
    fixed = align_ln_tails_to_musical_grid(osu, bpm=bpm, offset_ms=offset)
    from manialab.domain import parse_osu
    parsed = parse_osu(fixed)
    assert validate(parsed["notes"], 7)["valid"] is True
    assert grid_report(parsed["notes"], {"bpm": bpm, "offset": offset, "division": 4}, musical_grid=True)["off_grid"] == 0


def test_phrase_resculpt_ascii_parsing_symmetry_and_ergonomic_rejection():
    import numpy as np
    from manialab.compiler.surgical_editor import apply_surgical_edits

    score = _synthetic_score(bpm=120.0, bar_count=12)
    beat_ms = 500.0
    bar_ms = 2000.0
    # 12 bars @ 120 BPM = 24s; populate bars 0..11 with 4 notes/bar.
    base_notes = [
        Note(start=int(b * bar_ms + step * beat_ms), end=int(b * bar_ms + step * beat_ms), lane=(b + step) % 7)
        for b in range(12)
        for step in range(4)
    ]
    # Audio active 0..16s, complete dead air 16..24s.
    sr = 8000
    t = np.arange(sr * 24, dtype=np.float32) / sr
    voc = np.where(t < 16.0, 0.35 * np.sin(2 * np.pi * 330.0 * t), 0.0).astype(np.float32)
    zeros = np.zeros_like(voc)
    stems = {"vocals": voc, "drums": zeros, "piano": zeros, "guitar": zeros, "other": zeros, "bass": zeros}

    # Valid 4-bar asymmetric interlocking shift + release-on-press gate on bars 2..6 (4..12s, active audio!)
    good_rows = []
    for b in range(2, 6):
        good_rows.extend([
            {"bar": b, "beat": 0.0, "pattern": ".H..H.."},
            {"bar": b, "beat": 1.0, "pattern": ".^..^H."},
            {"bar": b, "beat": 2.0, "pattern": "..H..^."},
            {"bar": b, "beat": 3.0, "pattern": "..^..o."},
        ])
    # Wait: bar b beat 2.0 has lane 3 '^' closing lane 3 'H' from beat 1.0; lane 2 & 4 start 'H'.
    # Bad resculpt 1: rapid 3-jack flood on lane 0 (< 155ms gap -> 0.25 beat = 125ms)
    jack_rows = [
        {"bar": 6, "beat": 0.0, "pattern": "o......"},
        {"bar": 6, "beat": 0.25, "pattern": "o......"},
        {"bar": 6, "beat": 0.5, "pattern": "o......"},
        {"bar": 7, "beat": 0.0, "pattern": "...o..."},
    ]
    # Bad resculpt 2: dead-air hallucination on bars 9..11 (18..22s, total silence!)
    dead_rows = [
        {"bar": 9, "beat": 0.0, "pattern": "o.....o"},
        {"bar": 9, "beat": 1.0, "pattern": ".o...o."},
        {"bar": 10, "beat": 0.0, "pattern": "..o.o.."},
        {"bar": 10, "beat": 1.0, "pattern": "...o..."},
    ]

    res = apply_surgical_edits(
        base_notes,
        score,
        {
            "phrase_resculpts": [
                {"start_bar": 2, "end_bar": 6, "design_intent": "对称压放门", "allow_dump": False, "grid_rows": good_rows},
                {"start_bar": 6, "end_bar": 8, "design_intent": "连打测试", "allow_dump": False, "grid_rows": jack_rows},
                {"start_bar": 9, "end_bar": 11, "design_intent": "静音鬼音", "allow_dump": False, "grid_rows": dead_rows},
            ],
        },
        keys=7,
        bpm=120.0,
        offset_ms=0.0,
        meter=4,
        stems=stems,
        sample_rate=sr,
    )
    sr_rep = res["surgical_report"]
    assert validate(res["notes"], 7)["valid"] is True
    assert sr_rep["phrase_resculpts_count"] == 1
    assert any("jack_flood" in op.get("reason", "") for op in sr_rep["rejected_ops"]), sr_rep["rejected_ops"]
    assert any("dead_air" in op.get("reason", "") for op in sr_rep["rejected_ops"]), sr_rep["rejected_ops"]
    # Verify LN head/tail parsed cleanly inside bar 2 (lane 1: 4000 -> 4500).
    assert any(n.lane == 1 and n.start == 4000 and n.end == 4500 for n in res["notes"])


def test_resculpt_anti_symmetry_and_pitch_faithful_jack_guardrails():
    from manialab.compiler.surgical_editor import apply_surgical_edits

    score = _synthetic_score(bpm=120.0, bar_count=10)
    beat_ms = 500.0
    bar_ms = 2000.0
    base_notes = [
        Note(start=int(b * bar_ms + step * beat_ms), end=int(b * bar_ms + step * beat_ms), lane=(b + step) % 7)
        for b in range(10)
        for step in range(4)
    ]

    # 1. Robotic palindromic Christmas tree MUST be rejected.
    sym_rows = []
    for b in range(0, 2):
        sym_rows.extend([
            {"bar": b, "beat": 0.0, "pattern": "H.....H"},
            {"bar": b, "beat": 1.0, "pattern": "^.o.o.^"},
            {"bar": b, "beat": 2.0, "pattern": ".H...H."},
            {"bar": b, "beat": 3.0, "pattern": ".^.o.^."},
        ])
    # 2. Pitch-faithful comfortable 4-note jack (0.25 beat = 125ms >= 105ms) allowed when allow_pitch_jack=True.
    pitch_jack_rows = [
        {"bar": 2, "beat": 0.0, "pattern": ".o....."},
        {"bar": 2, "beat": 0.25, "pattern": ".o....."},
        {"bar": 2, "beat": 0.50, "pattern": ".o....."},
        {"bar": 2, "beat": 0.75, "pattern": ".o....."},
        {"bar": 2, "beat": 2.0, "pattern": "....o.."},
        {"bar": 3, "beat": 0.0, "pattern": "..H..o."},
        {"bar": 3, "beat": 1.0, "pattern": "..^..o."},
        {"bar": 3, "beat": 2.0, "pattern": "....o.."},
    ]
    # 3. 5-note jack flood MUST be rejected even with allow_pitch_jack=True.
    jack5_rows = [
        {"bar": 5, "beat": 0.0, "pattern": ".o....."},
        {"bar": 5, "beat": 0.25, "pattern": ".o....."},
        {"bar": 5, "beat": 0.50, "pattern": ".o....."},
        {"bar": 5, "beat": 0.75, "pattern": ".o....."},
        {"bar": 5, "beat": 1.0, "pattern": ".o....."},
        {"bar": 6, "beat": 0.0, "pattern": "....o.."},
    ]

    res = apply_surgical_edits(
        base_notes,
        score,
        {
            "phrase_resculpts": [
                {"start_bar": 0, "end_bar": 2, "design_intent": "对称圣诞树", "allow_dump": False, "grid_rows": sym_rows},
                {"start_bar": 2, "end_bar": 4, "design_intent": "同音四连纵连", "allow_dump": False, "allow_pitch_jack": True, "grid_rows": pitch_jack_rows},
                {"start_bar": 5, "end_bar": 7, "design_intent": "五连超标", "allow_dump": False, "allow_pitch_jack": True, "grid_rows": jack5_rows},
            ],
        },
        keys=7,
        bpm=120.0,
        offset_ms=0.0,
        meter=4,
    )
    sr_rep = res["surgical_report"]
    assert any("robotic_symmetry" in op.get("reason", "") for op in sr_rep["rejected_ops"]), sr_rep["rejected_ops"]
    assert any("jack_flood_5plus" in op.get("reason", "") for op in sr_rep["rejected_ops"]), sr_rep["rejected_ops"]
    assert sr_rep["phrase_resculpts_count"] == 1
    assert any("resculpt@2-4" in op.get("label", "") for op in sr_rep["applied_ops"])
