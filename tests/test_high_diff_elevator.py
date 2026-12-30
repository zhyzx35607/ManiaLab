"""Tests for Ticket #24 High-Difficulty Release/Hybrid mode & real-star version naming."""
from __future__ import annotations

import numpy as np

from manialab.agent.cpop_profile import resolve_cpop_v32_conditioning
from manialab.compiler.high_diff_elevator import elevate_to_high_diff_release
from manialab.domain import Note, validate
from manialab.mapper_metadata import _v32_version


def test_cpop_conditioning_routes_high_diff_release_preset_and_high_stars():
    c1 = resolve_cpop_v32_conditioning(style_preset="high_diff_release", target_stars=None, bpm=149.5)
    assert c1["star_tier"] == "high_diff_release"
    assert c1["v32_difficulty"] == 9.5
    assert c1["v32_hold_note_ratio"] == 0.62
    assert c1["descriptors"] == ("style/LN release", "style/LN density")
    assert c1["negative_descriptors"] == ("gimmick/LN inverse",)
    assert c1["high_diff_target_stars"] == 7.8

    c2 = resolve_cpop_v32_conditioning(style_preset="ai_auto", target_stars=8.8, bpm=150.0)
    assert c2["star_tier"] == "high_diff_release"
    assert c2["high_diff_target_stars"] == 8.8


def test_v32_version_prefers_real_measured_stars_over_requested_difficulty():
    notes = [Note(start=0, end=500, lane=0), Note(start=500, end=500, lane=1)]
    variant = {
        "settings": {"keys": 7},
        "report": {
            "v32": {"target_keys": 7, "difficulty": 9.25},
            "metrics": {"stars": 4.03},
        },
    }
    ver = _v32_version(variant, notes, "ai_auto", "")
    assert "4.0sr" in ver
    assert "9.2sr" not in ver


def test_elevate_to_high_diff_release_7k_and_10k_valid_and_no_dead_air():
    # Synthetic 150 BPM 7K ~4.0★ base chart (24 bars: intro 0..2, verse 2..8, chorus 8..22, dead outro 22..24)
    bpm = 150.0
    beat_ms = 60000.0 / bpm
    bar_ms = beat_ms * 4.0
    notes: list[Note] = []
    for b in range(22):
        for s in range(4):
            t0 = int(round(b * bar_ms + s * beat_ms))
            l1 = (b + s) % 7
            l2 = (l1 + 2) % 7
            if s % 2 == 0:
                notes.append(Note(start=t0, end=int(round(t0 + beat_ms * 0.5)), lane=l1))
                notes.append(Note(start=t0, end=t0, lane=l2))
            else:
                notes.append(Note(start=t0, end=t0, lane=l1))

    music_score = {
        "sections": [
            {"role": "intro", "start_bar": 0, "end_bar": 2},
            {"role": "verse", "start_bar": 2, "end_bar": 8},
            {"role": "chorus", "start_bar": 8, "end_bar": 22},
            {"role": "outro", "start_bar": 22, "end_bar": 24},
        ],
    }
    sr = 8000
    t = np.arange(int(sr * (24 * bar_ms / 1000.0)), dtype=np.float32) / sr
    active = t < (22 * bar_ms / 1000.0)
    voc = np.where(active, 0.35 * np.sin(2 * np.pi * 330.0 * t), 0.0).astype(np.float32)
    zeros = np.zeros_like(voc)
    stems = {"vocals": voc, "drums": zeros, "piano": zeros, "guitar": zeros, "other": zeros}

    r7 = elevate_to_high_diff_release(
        notes, keys=7, bpm=bpm, offset_ms=0.0, target_stars=7.8, music_score=music_score, stems=stems, sample_rate=sr, seed=1,
    )
    assert validate(r7["notes"], 7)["valid"] is True
    rep = r7["report"]
    assert rep["applied"] is True
    assert rep["elevated_stars"] > rep["base_stars"] + 1.0
    assert 0.40 <= rep["ln_ratio"] <= 0.80
    assert rep["palindromic_ratio"] < 0.45
    assert 0.35 <= rep["left_ratio"] <= 0.65
    # Zero notes added past active audio end (bar 22 = 35200ms).
    assert all(n.start <= int(22 * bar_ms) + 50 for n in r7["notes"])

    # 10K compatibility check
    notes_10k = [Note(start=n.start, end=n.end, lane=(n.lane * 10) // 7) for n in notes]
    r10 = elevate_to_high_diff_release(
        notes_10k, keys=10, bpm=bpm, offset_ms=0.0, target_stars=7.8, music_score=music_score, stems=stems, sample_rate=sr, seed=2,
    )
    assert validate(r10["notes"], 10)["valid"] is True


def test_refine_bpm_phase_lock_recovers_exact_150_bpm_at_22050hz():
    from manialab.timing_fitting import refine_bpm_phase_lock

    sr = 22050  # specifically tests 22050 * 0.005 = 110.25 truncation bug!
    dur_s = 120.0
    n = int(sr * dur_s)
    drums = np.zeros(n, dtype=np.float32)
    beat_ms = 60000.0 / 150.0  # 400.0ms exact
    off_ms = 376.0
    k = 0
    while True:
        t_ms = off_ms + k * beat_ms
        if t_ms >= dur_s * 1000.0 - 200.0:
            break
        i0 = int(round(t_ms * sr / 1000.0))
        i1 = min(n, i0 + int(sr * 0.04))
        drums[i0:i1] = 0.8 * np.exp(-np.linspace(0, 4, i1 - i0)).astype(np.float32)
        k += 1
    res = refine_bpm_phase_lock({"drums": drums}, sr, coarse_bpm=149.5, coarse_offset=316.0)
    assert res["refined"] is True
    assert res["bpm"] == 150.0, res
    assert res["max_err_after_ms"] <= 15.0, res


def test_elevate_onset_locking_prevents_blind_eighth_burst_stuffing():
    bpm = 150.0
    beat_ms = 60000.0 / bpm  # 400ms
    bar_ms = beat_ms * 4.0
    notes: list[Note] = []
    for b in range(16):
        for s in range(4):
            t0 = int(round(b * bar_ms + s * beat_ms))
            notes.append(Note(start=t0, end=t0, lane=(b + s) % 7))
    music_score = {
        "sections": [{"role": "chorus", "start_bar": 0, "end_bar": 16}],
    }
    sr = 8000
    n = int(sr * 16 * bar_ms / 1000.0)
    t = np.arange(n, dtype=np.float32) / sr
    # Smooth constant vocal sine everywhere, decaying kick impulses ONLY on whole beats (0, 400, 800...)
    voc = 0.15 * np.sin(2 * np.pi * 330.0 * t).astype(np.float32)
    drums = np.zeros(n, dtype=np.float32)
    for k in range(64):
        i0 = int(round(k * beat_ms * sr / 1000.0))
        i1 = min(n, i0 + int(sr * 0.03))
        drums[i0:i1] = (0.7 * np.exp(-np.linspace(0, 6, i1 - i0))).astype(np.float32)
    stems = {"vocals": voc, "drums": drums, "piano": np.zeros_like(voc), "guitar": np.zeros_like(voc), "other": np.zeros_like(voc)}
    res = elevate_to_high_diff_release(
        notes, keys=7, bpm=bpm, offset_ms=0.0, target_stars=7.8, music_score=music_score, stems=stems, sample_rate=sr, seed=7,
    )
    rep = res["report"]
    assert validate(res["notes"], 7)["valid"] is True
    assert rep["onset_aligned_ratio"] == 1.0
    assert rep["elevated_stars"] > rep["base_stars"]


def test_measure_osu_strain_triggers_matches_class659_and_class824():
    from manialab.compiler.high_diff_elevator import measure_osu_strain_triggers

    # Simultaneous-end LNs: zero staggered overlap (closestEndTime=0)
    sim = [Note(start=0, end=500, lane=0), Note(start=0, end=500, lane=1)]
    r_sim = measure_osu_strain_triggers(sim, 7)
    assert r_sim["staggered_overlap_ratio"] == 0.0

    # Anchor rail (0..1000) + staggered overlapping LN (100..600) + longer staggered LN (200..800)
    # Note (200..800) is enclosed by (0..1000) [1.25x] AND staggers past (100..600) [+1.0] -> double bonus!
    stag = [
        Note(start=0, end=1000, lane=0),
        Note(start=100, end=600, lane=2),
        Note(start=200, end=800, lane=4),
    ]
    r_stag = measure_osu_strain_triggers(stag, 7)
    assert r_stag["hold_factor_ratio"] > 0.0
    assert r_stag["staggered_overlap_ratio"] > 0.0
    assert r_stag["double_bonus_ratio"] > 0.0


def test_elevate_preserves_original_notes_non_destructively():
    bpm = 150.0
    beat_ms = 60000.0 / bpm
    step_ms = beat_ms / 4.0
    bar_ms = beat_ms * 4.0
    notes: list[Note] = []
    # Dense 12-row/bar chorus simulating realistic 7K V32 output
    for b in range(16):
        for s in range(0, 16, 1):
            if b < 4 and s % 4 != 0:
                continue
            if b >= 4 and s % 2 == 1 and (b + s) % 3 != 0:
                continue
            t0 = int(round(b * bar_ms + s * step_ms))
            l1 = (b * 2 + s) % 7
            l2 = (l1 + 3) % 7
            if s % 4 == 0:
                notes.append(Note(start=t0, end=int(round(t0 + step_ms * 2)), lane=l1))
                notes.append(Note(start=t0, end=int(round(t0 + step_ms * 2)), lane=l2))
            else:
                notes.append(Note(start=t0, end=t0, lane=l1))
    music_score = {
        "sections": [
            {"role": "verse", "start_bar": 0, "end_bar": 4},
            {"role": "chorus", "start_bar": 4, "end_bar": 16},
        ],
    }
    res = elevate_to_high_diff_release(
        notes, keys=7, bpm=bpm, offset_ms=0.0, target_stars=8.8, music_score=music_score, stems=None, seed=42,
    )
    rep = res["report"]
    assert validate(res["notes"], 7)["valid"] is True
    assert rep["retained_original_ratio"] >= 0.98
    assert rep["elevated_stars"] > rep["base_stars"] + 0.5
    assert rep["tight_shield_ratio"] <= 0.45
    assert rep["palindromic_ratio"] < 0.25


def test_refine_bpm_phase_lock_walks_back_to_attack_foot():
    from manialab.timing_fitting import refine_bpm_phase_lock

    sr = 22050
    dur_s = 120.0
    n = int(sr * dur_s)
    drums = np.zeros(n, dtype=np.float32)
    beat_ms = 60000.0 / 150.0  # 400.0ms exact
    off_ms = 376.0
    rise_samples = int(sr * 0.024)
    fall_samples = int(sr * 0.045)
    env = np.concatenate([
        np.linspace(0.0, 0.85, rise_samples, dtype=np.float32) ** 1.5,
        0.85 * np.exp(-np.linspace(0, 4.5, fall_samples, dtype=np.float32)),
    ])
    k = 0
    while True:
        t_ms = off_ms + k * beat_ms
        if t_ms >= dur_s * 1000.0 - 200.0:
            break
        i0 = int(round(t_ms * sr / 1000.0))
        i1 = min(n, i0 + len(env))
        drums[i0:i1] = env[: i1 - i0]
        k += 1
    res = refine_bpm_phase_lock({"drums": drums}, sr, coarse_bpm=149.5, coarse_offset=316.0)
    assert res["refined"] is True
    assert res["bpm"] == 150.0, res
    assert abs(res["offset"] - 376.0) <= 12.0, res


def test_export_syncs_stale_single_redline_native_timing_points():
    from manialab.export_routes import sync_single_redline_timing_points

    stale = [
        "316.000,401.33779264,4,2,0,70,1,0",
        "70951,-100,4,2,0,100,0,1",
        "109480,-100,4,2,0,100,0,0",
    ]
    synced = sync_single_redline_timing_points(stale, bpm=150.0, offset=380.0, meter=4)
    assert synced[0].startswith("380.000,400.00000000,4,2,0,70,1,0")
    assert synced[1:] == stale[1:]

    # Multi-redline variable-BPM chart must remain untouched.
    multi = [
        "316.000,401.33779264,4,2,0,70,1,0",
        "60000.000,375.00000000,4,2,0,70,1,0",
        "70951,-100,4,2,0,100,0,1",
    ]
    assert sync_single_redline_timing_points(multi, bpm=150.0, offset=380.0, meter=4) == multi


def test_long_verse_splits_into_a1_breath_and_a2_buildup_and_preserves_drum_break():
    bpm = 150.0
    beat_ms = 60000.0 / bpm
    bar_ms = beat_ms * 4.0
    step_ms = beat_ms / 4.0
    total_bars = 36  # 0..24 long verse, 24..36 chorus with bar 30 drum break!
    notes: list[Note] = []
    for b in range(total_bars):
        if b == 30:
            # Breath pocket bar: only 2 gentle notes
            t0 = int(round(b * bar_ms))
            notes.append(Note(start=t0, end=int(round(t0 + beat_ms * 2)), lane=0))
            notes.append(Note(start=t0, end=int(round(t0 + beat_ms * 2)), lane=6))
            continue
        for s in range(0, 16, 4 if b < 24 else 2):
            t0 = int(round(b * bar_ms + s * step_ms))
            notes.append(Note(start=t0, end=int(round(t0 + step_ms * 2)), lane=(b + s) % 7))
            if b >= 24 and s % 4 == 0:
                notes.append(Note(start=t0, end=int(round(t0 + step_ms * 2)), lane=(b + s + 3) % 7))

    sr = 8000
    n = int(sr * total_bars * bar_ms / 1000.0)
    t = np.arange(n, dtype=np.float32) / sr
    # Amplitude-modulated vocal & drums; bar 30 drums drop to ~0 (transition breath!)
    voc = (0.35 + 0.15 * np.sin(2 * np.pi * 1.5 * t)) * np.sin(2 * np.pi * 330.0 * t)
    drums = np.zeros(n, dtype=np.float32)
    for b in range(total_bars):
        if b == 30:
            continue
        amp = 0.25 if b < 12 else (0.50 if b < 24 else 0.85)
        for s in range(4):
            i0 = int(round((b * bar_ms + s * beat_ms) * sr / 1000.0))
            i1 = min(n, i0 + int(sr * 0.04))
            drums[i0:i1] = (amp * np.exp(-np.linspace(0, 4, i1 - i0))).astype(np.float32)
    stems = {"vocals": voc.astype(np.float32), "drums": drums, "piano": np.zeros(n, dtype=np.float32), "guitar": np.zeros(n, dtype=np.float32), "other": np.zeros(n, dtype=np.float32)}
    music_score = {
        "sections": [
            {"role": "verse", "start_bar": 0, "end_bar": 24},
            {"role": "chorus", "start_bar": 24, "end_bar": 36},
        ],
    }
    res = elevate_to_high_diff_release(
        notes, keys=7, bpm=bpm, offset_ms=0.0, target_stars=8.2, music_score=music_score, stems=stems, sample_rate=sr, seed=11,
    )
    rep = res["report"]
    assert validate(res["notes"], 7)["valid"] is True
    assert rep["protected_breath_bars"] >= 1
    assert rep["retained_original_ratio"] >= 0.98
    # Breath bar 30 must keep its original gentle 2 notes untouched!
    b30_notes = [x for x in res["notes"] if 30 * bar_ms <= x.start < 31 * bar_ms]
    assert len(b30_notes) == 2
    # Verse A1 < Verse A2 < Chorus density ramp!
    c_a1 = sum(1 for x in res["notes"] if 0 <= x.start < 12 * bar_ms)
    c_a2 = sum(1 for x in res["notes"] if 12 * bar_ms <= x.start < 24 * bar_ms)
    c_ch = sum(1 for x in res["notes"] if 24 * bar_ms <= x.start < 36 * bar_ms)
    assert c_a1 < c_a2 < c_ch


def test_jagged_tail_sculpting_hits_option_a_range_with_low_shields():
    bpm = 150.0
    beat_ms = 60000.0 / bpm
    bar_ms = beat_ms * 4.0
    step_ms = beat_ms / 4.0
    notes: list[Note] = []
    for b in range(16):
        for s in range(0, 16, 2):
            t0 = int(round(b * bar_ms + s * step_ms))
            l1 = (b + s) % 7
            l2 = (l1 + 3) % 7
            notes.append(Note(start=t0, end=int(round(t0 + step_ms * 2)), lane=l1))
            if s % 4 == 0:
                notes.append(Note(start=t0, end=int(round(t0 + step_ms * 2)), lane=l2))
    music_score = {"sections": [{"role": "chorus", "start_bar": 0, "end_bar": 16}]}
    res = elevate_to_high_diff_release(
        notes, keys=7, bpm=bpm, offset_ms=0.0, target_stars=8.6, music_score=music_score, stems=None, seed=7,
    )
    rep = res["report"]
    assert validate(res["notes"], 7)["valid"] is True
    assert rep["retained_original_ratio"] >= 0.98
    assert 0.15 <= rep["jagged_tail_ratio"] <= 0.60, rep
    assert rep["tight_shield_ratio"] <= 0.45, rep


def test_accent_contrast_foreground_heavier_than_background_flow():
    bpm = 150.0
    beat_ms = 60000.0 / bpm
    bar_ms = beat_ms * 4.0
    step_ms = beat_ms / 4.0
    notes: list[Note] = []
    for b in range(16):
        for s in range(0, 16, 4):
            t0 = int(round(b * bar_ms + s * step_ms))
            l1 = (b + s) % 7
            l2 = (l1 + 2) % 7
            notes.append(Note(start=t0, end=int(round(t0 + step_ms * 2)), lane=l1))
            notes.append(Note(start=t0, end=int(round(t0 + step_ms * 2)), lane=l2))
    music_score = {"sections": [{"role": "chorus", "start_bar": 0, "end_bar": 16}]}
    res = elevate_to_high_diff_release(
        notes, keys=7, bpm=bpm, offset_ms=0.0, target_stars=8.4, music_score=music_score, stems=None, seed=19,
    )
    rep = res["report"]
    assert validate(res["notes"], 7)["valid"] is True
    assert rep["strong_vs_weak_chord_ratio"] >= 1.25, rep


def test_active_vocal_dropout_rescue_fills_hollow_verse_bar():
    bpm = 150.0
    beat_ms = 60000.0 / bpm
    bar_ms = beat_ms * 4.0
    total_bars = 12
    notes: list[Note] = []
    # Bars 0..1 and 5..10 have normal notes; bars 2..4 are a 4.8s hollow dropout; bar 10..12 silent outro
    for b in (0, 1, 5, 6, 7, 8, 9):
        for s in range(4):
            t0 = int(round(b * bar_ms + s * beat_ms))
            notes.append(Note(start=t0, end=t0, lane=(b + s) % 7))
    sr = 8000
    n = int(sr * total_bars * bar_ms / 1000.0)
    t = np.arange(n, dtype=np.float32) / sr
    active = t < (10 * bar_ms / 1000.0)
    voc = np.where(active, (0.35 + 0.15 * np.sin(2 * np.pi * 2.0 * t)) * np.sin(2 * np.pi * 330.0 * t), 0.0).astype(np.float32)
    drums = np.where(active, 0.30 * np.sin(2 * np.pi * 90.0 * t), 0.0).astype(np.float32)
    stems = {"vocals": voc, "drums": drums, "piano": np.zeros(n, dtype=np.float32), "guitar": np.zeros(n, dtype=np.float32), "other": np.zeros(n, dtype=np.float32)}
    music_score = {
        "sections": [
            {"role": "verse", "start_bar": 0, "end_bar": 10},
            {"role": "outro", "start_bar": 10, "end_bar": 12},
        ],
    }
    res = elevate_to_high_diff_release(
        notes, keys=7, bpm=bpm, offset_ms=0.0, target_stars=7.8, music_score=music_score, stems=stems, sample_rate=sr, seed=5,
    )
    rep = res["report"]
    assert validate(res["notes"], 7)["valid"] is True
    assert rep["rescued_verse_notes"] >= 6, rep
    # Dead-air outro (bars 10..12) must remain completely empty!
    assert all(x.start < int(10 * bar_ms) + 50 for x in res["notes"])


def test_elevate_reaches_8plus_stars_with_active_eighth_dumps_and_option_a_jagged():
    bpm = 150.0
    beat_ms = 60000.0 / bpm
    bar_ms = beat_ms * 4.0
    step_ms = beat_ms / 4.0
    notes: list[Note] = []
    # 16 bars of realistic 150 BPM 7K chorus with inner long holds & strong-beat chords
    for b in range(16):
        for s in range(0, 16, 2):
            t0 = int(round(b * bar_ms + s * step_ms))
            l1 = (b * 2 + s) % 7
            l2 = (l1 + 3) % 7
            notes.append(Note(start=t0, end=int(round(t0 + step_ms * (4 if l1 in (2, 3, 4) else 2))), lane=l1))
            if s % 4 == 0:
                notes.append(Note(start=t0, end=int(round(t0 + step_ms * 2)), lane=l2))
    music_score = {"sections": [{"role": "chorus", "start_bar": 0, "end_bar": 16}]}
    res = elevate_to_high_diff_release(
        notes, keys=7, bpm=bpm, offset_ms=0.0, target_stars=8.6, music_score=music_score, stems=None, seed=42,
    )
    rep = res["report"]
    assert validate(res["notes"], 7)["valid"] is True
    assert rep["retained_original_ratio"] >= 0.98
    assert rep["added_dump_notes"] > 0, rep
    assert 0.20 <= rep["jagged_tail_ratio"] <= 0.55, rep
    assert rep["elevated_stars"] >= rep["base_stars"] + 4.0, rep
    assert rep["tight_shield_ratio"] <= 0.45, rep
    assert rep["strong_vs_weak_chord_ratio"] >= 1.25, rep


def test_elevate_never_creates_fast_jacks_or_lane_spam_chains():
    bpm = 150.0
    beat_ms = 60000.0 / bpm
    bar_ms = beat_ms * 4.0
    step_ms = beat_ms / 4.0
    notes: list[Note] = []
    for b in range(16):
        for s in range(0, 16, 2):
            t0 = int(round(b * bar_ms + s * step_ms))
            l1 = (b + s) % 7
            l2 = (l1 + 3) % 7
            notes.append(Note(start=t0, end=int(round(t0 + step_ms * 2)), lane=l1))
            if s % 4 == 0:
                notes.append(Note(start=t0, end=int(round(t0 + step_ms * 2)), lane=l2))
    music_score = {"sections": [{"role": "chorus", "start_bar": 0, "end_bar": 16}]}
    res = elevate_to_high_diff_release(
        notes, keys=7, bpm=bpm, offset_ms=0.0, target_stars=8.8, music_score=music_score, stems=None, seed=99,
    )
    rep = res["report"]
    assert validate(res["notes"], 7)["valid"] is True
    assert rep["retained_original_ratio"] >= 0.98
    assert rep["retained_onset_ratio"] >= 0.98
    assert rep["retained_lane_ratio"] < 0.85, rep
    assert rep["choreographed_bars"] > 0, rep
    assert rep["jack_chains_3plus"] == 0, rep
    assert rep["fast_jack_pairs"] == 0, rep
    assert rep["max_jack_chain"] <= 1, rep
    assert rep["elevated_stars"] >= rep["base_stars"] + 3.0, rep


def test_split_hand_alternates_left_and_right_hands_evenly():
    bpm = 150.0
    beat_ms = 60000.0 / bpm
    bar_ms = beat_ms * 4.0
    step_ms = beat_ms / 4.0
    notes: list[Note] = []
    # 32 bars ensures o2jam_split_hand hits both (b // 8) % 2 == 0 (L) and == 1 (R)
    for b in range(32):
        for s in range(0, 16, 4):
            t0 = int(round(b * bar_ms + s * step_ms))
            l1 = (b + s) % 7
            notes.append(Note(start=t0, end=int(round(t0 + step_ms * 2)), lane=l1))
    music_score = {"sections": [{"role": "chorus", "start_bar": 0, "end_bar": 32}]}
    res = elevate_to_high_diff_release(
        notes, keys=7, bpm=bpm, offset_ms=0.0, target_stars=8.2, music_score=music_score, stems=None, seed=17,
    )
    rep = res["report"]
    assert validate(res["notes"], 7)["valid"] is True
    assert 0.47 <= rep["left_ratio"] <= 0.53, rep
    choreo_notes = [n for n in res["notes"] if str(n.source or "").startswith("ch_")]
    assert any(n.lane in (0, 1, 2) for n in choreo_notes)
    assert any(n.lane in (4, 5, 6) for n in choreo_notes)


def test_plan_v32_section_arc_enforces_monotonic_chorus_progression():
    from manialab.agent.surgical_director import plan_v32_section_arc

    class _MockClient:
        def chat_json(self, *_args, **_kwargs):
            return {
                "section_arc_overrides": [
                    {"start_ms": 60000, "end_ms": 90000, "difficulty_delta": 0.65, "hold_note_ratio": None},
                    {"start_ms": 180000, "end_ms": 210000, "difficulty_delta": 0.10, "hold_note_ratio": None},
                    {"start_ms": 210000, "end_ms": 250000, "difficulty_delta": 0.15, "hold_note_ratio": None},
                ],
            }

    score = {
        "sections": [
            {"role": "chorus", "start_ms": 60000, "end_ms": 90000},
            {"role": "chorus", "start_ms": 180000, "end_ms": 210000},
            {"role": "final_chorus", "start_ms": 210000, "end_ms": 250000},
        ],
    }
    ov = plan_v32_section_arc(score, {}, client=_MockClient())
    assert len(ov) == 3
    assert ov[0]["difficulty_delta"] <= 0.25
    assert ov[1]["difficulty_delta"] >= ov[0]["difficulty_delta"] + 0.15
    assert ov[2]["difficulty_delta"] >= ov[1]["difficulty_delta"] + 0.15


def test_cancel_generation_buttons_present_in_html():
    from pathlib import Path

    html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="singleCancelBtn"' in html
    assert 'id="batchCancelBtn"' in html
    assert "取消生成" in html
    batch_js = (Path(__file__).resolve().parents[1] / "static" / "js" / "batch-ui.js").read_text(encoding="utf-8")
    assert "batchCancelBtn" in batch_js
    assert "/api/jobs/" in batch_js and "/cancel" in batch_js


def test_sculpted_ln_geometry_hybrid_chords_fan_convergent_and_breath_pockets():
    bpm = 150.0
    beat_ms = 60000.0 / bpm
    bar_ms = beat_ms * 4.0
    step_ms = beat_ms / 4.0
    notes: list[Note] = []
    # 24 bars of chorus with 3K chords, 3-LN simultaneous stacks, and a clean 1.5-beat breath pocket at bar 12.
    for b in range(24):
        for s in range(0, 16, 4):
            t0 = int(round(b * bar_ms + s * step_ms))
            if b == 12 and s in (8, 12):
                continue
            if s == 0:
                # 3-LN stack on beat 1 (tests flat/fan/hybrid preservation)
                for l in (0, 2, 4):
                    notes.append(Note(start=t0, end=int(round(t0 + step_ms * 3)), lane=l))
            elif s == 8:
                # Stepped LNs near bar end (tests convergent release on b % 8 == 7)
                notes.append(Note(start=t0, end=int(round(t0 + step_ms * 2)), lane=1))
                notes.append(Note(start=int(round(t0 + step_ms)), end=int(round(t0 + step_ms * 3)), lane=3))
                notes.append(Note(start=int(round(t0 + step_ms * 2)), end=int(round(t0 + step_ms * 4)), lane=5))
            else:
                notes.append(Note(start=t0, end=int(round(t0 + step_ms * 2)), lane=(b + s) % 7))
                notes.append(Note(start=t0, end=t0, lane=(b + s + 3) % 7))

    music_score = {"sections": [{"role": "chorus", "start_bar": 0, "end_bar": 24}]}
    res = elevate_to_high_diff_release(
        notes, keys=7, bpm=bpm, offset_ms=0.0, target_stars=8.4, music_score=music_score, stems=None, seed=35,
    )
    rep = res["report"]
    assert validate(res["notes"], 7)["valid"] is True
    assert rep["retained_original_ratio"] >= 0.98
    assert rep["retained_onset_ratio"] >= 0.98
    assert rep["retained_lane_ratio"] < 0.85, rep
    assert rep["choreographed_bars"] > 0, rep
    assert rep["jack_chains_3plus"] == 0, rep
    assert rep["hybrid_chord_ratio"] >= 0.30, rep
    assert rep["sim_flat_release_ratio"] >= 0.15, rep
    assert rep["convergent_releases_aligned"] >= 1, rep
    assert rep["protected_breath_pockets"] >= 1, rep
    assert rep["palindromic_ratio"] < 0.25, rep
    assert 0.45 <= rep["left_ratio"] <= 0.55, rep
    assert "mirror_landmark_bars" in rep
    assert "blackout_breaths_per_min" in rep
    assert "macro_ln_std" in rep

