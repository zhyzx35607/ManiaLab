"""Tests for Ticket #20 non-destructive 5-stem acoustic boundary audit & fixes."""
from __future__ import annotations

import numpy as np

from manialab.acoustic_audit import (
    apply_acoustic_boundary_fixes,
    audit_chart_acoustics,
    compute_tick_energy_profile,
)
from manialab.compiler.ascii_render import render_bars_ascii
from manialab.compiler.surgical_editor import apply_surgical_edits, detect_unmapped_onsets
from manialab.domain import Note


def _make_song_stems(sr: int = 8000, duration_s: float = 16.0):
    """Build synthetic stems:
    - 0..11s active singing + drums (with a 2.0s vocal rest from 4.0s..6.0s!)
    - 11..16s complete dead silence (outro dead-air zone)
    """
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / sr
    vocals = np.zeros(n, dtype=np.float32)
    drums = np.zeros(n, dtype=np.float32)
    zeros = np.zeros(n, dtype=np.float32)

    # Vocal active 0.5..4.0s and 6.0..10.5s (sustained smooth sine wave!)
    m1 = (t >= 0.5) & (t < 4.0)
    m2 = (t >= 6.0) & (t < 10.5)
    vocals[m1] = 0.35 * np.sin(2 * np.pi * 330.0 * t[m1])
    vocals[m2] = 0.40 * np.sin(2 * np.pi * 392.0 * t[m2])

    # Drums active 0.0..11.0s with strong hit at 8.0s (chunk seam!)
    d_active = t < 11.0
    drums[d_active] = 0.12 * np.sin(2 * np.pi * 90.0 * t[d_active])
    seam = (t >= 8.0) & (t < 8.15)
    drums[seam] = 0.65 * np.sin(2 * np.pi * 65.0 * t[seam])

    return {
        "vocals": vocals,
        "drums": drums,
        "piano": zeros,
        "guitar": zeros,
        "other": zeros,
        "bass": zeros,
    }, sr


def test_outro_dead_air_cleaned_while_mid_song_dump_preserved():
    stems, sr = _make_song_stems(sr=8000, duration_s=16.0)
    # BPM 120 -> 1/4 beat = 125ms. Place a 1/8 Dump (every 62.5ms) over sustained smooth vocal sine 2.0..2.75s!
    notes = [
        Note(start=int(round(2000 + i * 62.5)), end=int(round(2000 + i * 62.5)), lane=i % 7)
        for i in range(12)
    ]
    # Add normal note + trailing LN that drags past 11.0s silence into 14.5s!
    notes.append(Note(start=10000, end=14500, lane=2))
    # Add dead-air outro hallucination notes at 13.0s and 15.0s!
    notes.append(Note(start=13000, end=13000, lane=0))
    notes.append(Note(start=15000, end=15500, lane=5))

    audit = audit_chart_acoustics(notes, stems=stems, sample_rate=sr, bpm=120.0, offset_ms=0.0, meter=4, division=4, keys=7)
    assert audit["available"] is True
    assert audit["summary"]["outro_dead_air_count"] == 2
    assert audit["summary"]["dead_air_tail_count"] == 1
    assert audit["summary"]["true_silence_count"] == 0  # Dump over sustained sine MUST NOT be flagged!

    fixed, rep = apply_acoustic_boundary_fixes(notes, audit, keys=7, bpm=120.0, offset_ms=0.0, division=4)
    assert rep["removed_dead_air"] == 2
    assert rep["trimmed_dead_air_tails"] == 1
    # Every single mid-song Dump note MUST remain untouched!
    dump_kept = [n for n in fixed if 2000 <= n.start <= 2750]
    assert len(dump_kept) == 12
    # No note starts after last audible + 250ms, and no LN drags past last audible + 400ms!
    assert all(n.start <= audit["last_audible_ms"] + 250 for n in fixed)
    assert all(n.end <= audit["last_audible_ms"] + 400 for n in fixed)


def test_seam_dropout_and_post_gap_vocal_entry_detection_and_repair():
    stems, sr = _make_song_stems(sr=8000, duration_s=16.0)
    # Place notes at 1.0s and 9.5s ONLY -> 6.0s vocal entry (after 2.0s gap) and 8.0s seam (loud kick+voc) are empty!
    notes = [
        Note(start=1000, end=1000, lane=1),
        Note(start=9500, end=9500, lane=4),
    ]
    audit = audit_chart_acoustics(
        notes,
        stems=stems,
        sample_rate=sr,
        bpm=120.0,
        offset_ms=0.0,
        meter=4,
        division=4,
        keys=7,
        section_boundaries_ms=[8000],
    )
    assert audit["summary"]["seam_dropout_count"] == 1
    assert abs(audit["seam_dropouts"][0]["time_ms"] - 8000) <= 20
    assert any(abs(e["time_ms"] - 6000) <= 30 for e in audit["phrase_entry_leaks"]), audit["phrase_entry_leaks"]

    fixed, rep = apply_acoustic_boundary_fixes(
        notes,
        audit,
        keys=7,
        bpm=120.0,
        offset_ms=0.0,
        division=4,
        auto_fill_high_conf_entries=True,
    )
    assert rep["repaired_seams"] == 1
    assert rep["filled_entries"] >= 1
    assert any(abs(n.start - 8000) <= 25 for n in fixed)
    assert any(abs(n.start - 6000) <= 30 for n in fixed)


def test_detect_unmapped_onsets_reads_vocal_events_from_beat_events():
    score = {
        "song_profile": {"bpm": 120.0, "offset_ms": 0.0, "meter": 4, "bar_count": 4, "duration_s": 8.0},
        "bars": [
            {
                "bar_index": 1,
                "beat_events": [
                    {"actor": "vocals", "time_ms": 2500.0, "end_ms": 3000.0, "strength": 0.72},
                ],
            },
        ],
    }
    base_notes = [Note(start=0, end=0, lane=0), Note(start=4000, end=4000, lane=3)]
    leaks = detect_unmapped_onsets(base_notes, score, keys=7, bpm=120.0, offset_ms=0.0, meter=4, musical_grid=False)
    assert any(lk["actor"] == "vocals" and abs(lk["time_ms"] - 2500) <= 10 for lk in leaks), leaks


def test_surgical_editor_delete_notes_and_trim_tails():
    score = {
        "song_profile": {"bpm": 120.0, "offset_ms": 0.0, "meter": 4, "bar_count": 6, "duration_s": 12.0},
        "sections": [{"section_id": "S0", "role": "verse", "start_bar": 0, "end_bar": 6}],
        "bars": [],
    }
    base_notes = [
        Note(start=b * 500, end=b * 500 + (1500 if b == 2 else 0), lane=b % 7)
        for b in range(20)
    ]
    res = apply_surgical_edits(
        base_notes,
        score,
        {
            "delete_notes": [{"time_ms": 19 * 500, "lane": 19 % 7, "reason": "redundant"}],
            "trim_tails": [{"start_ms": 2 * 500, "lane": 2, "new_end_ms": 2 * 500 + 500}],
        },
        keys=7,
        bpm=120.0,
        offset_ms=0.0,
        meter=4,
    )
    assert len(res["notes"]) == 19
    trimmed = next(n for n in res["notes"] if n.start == 1000 and n.lane == 2)
    assert trimmed.end == 1500
    assert any(op["kind"] == "delete_notes" for op in res["surgical_report"]["applied_ops"])
    assert any(op["kind"] == "trim_tails" for op in res["surgical_report"]["applied_ops"])


def test_compute_tick_pitch_contour_detects_rising_and_repeated_pitch():
    from manialab.acoustic_audit import compute_tick_pitch_contour

    sr = 8000
    beat_s = 0.5  # 120 BPM
    total_s = 2.0
    t = np.arange(int(sr * total_s), dtype=np.float32) / sr
    voc = np.zeros_like(t)
    # 4 beats: 261.6Hz (C4), 261.6Hz (C4 repeated), 392.0Hz (G4 rising), 523.2Hz (C5 rising)
    freqs = [261.63, 261.63, 392.0, 523.25]
    for i, f in enumerate(freqs):
        m = (t >= i * beat_s) & (t < (i + 1) * beat_s)
        voc[m] = 0.4 * np.sin(2 * np.pi * f * t[m])
    zeros = np.zeros_like(voc)
    stems = {"vocals": voc, "drums": zeros, "piano": zeros, "guitar": zeros, "other": zeros}
    pmap = compute_tick_pitch_contour(stems, sr, bpm=120.0, offset_ms=0.0, meter=4, division=1, start_bar=0, end_bar=1)
    assert len(pmap) == 4
    assert pmap[(0, 1)].endswith("=")
    assert pmap[(0, 2)].endswith("↑")
    assert pmap[(0, 3)].endswith("↑")


def test_detect_phrase_repeats_finds_repeating_4_bar_twins():
    from manialab.acoustic_audit import detect_phrase_repeats

    sr = 8000
    bar_s = 2.0  # 120 BPM, 4/4
    total_bars = 8
    t = np.arange(int(sr * bar_s * total_bars), dtype=np.float32) / sr
    # Identical 4-bar chord progression repeated in bars 0..3 and 4..7
    prog = [261.63, 293.66, 329.63, 392.0]
    sig = np.zeros_like(t)
    for b in range(total_bars):
        f = prog[b % 4]
        m = (t >= b * bar_s) & (t < (b + 1) * bar_s)
        sig[m] = 0.35 * np.sin(2 * np.pi * f * t[m])
    zeros = np.zeros_like(sig)
    stems = {"vocals": sig, "drums": zeros, "piano": zeros, "guitar": zeros, "other": zeros}
    reps = detect_phrase_repeats(stems, sr, bpm=120.0, offset_ms=0.0, meter=4, bar_count=total_bars)
    assert any(r["length_bars"] == 4 and r["source_start_bar"] == 0 and r["target_start_bar"] == 4 and r["similarity"] >= 0.86 for r in reps), reps


def test_ascii_sidebar_with_energy_and_audit_markers():
    stems, sr = _make_song_stems(sr=8000, duration_s=10.0)
    emap = compute_tick_energy_profile(stems, sr, bpm=120.0, offset_ms=0.0, meter=4, division=4, start_bar=2, end_bar=4)
    text = render_bars_ascii(
        [Note(start=4500, end=4750, lane=2)],
        keys=7,
        bpm=120.0,
        offset_ms=0.0,
        meter=4,
        start_bar=2,
        end_bar=4,
        division=4,
        stem_energy_map=emap,
        audit_markers={(3, 0): "[PHRASE_ENTRY_LEAK]"},
    )
    assert "Time flows TOP -> DOWN" in text
    assert "Stem 0-9: V D" in text
    assert "<-- [PHRASE_ENTRY_LEAK]" in text
