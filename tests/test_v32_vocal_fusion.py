"""Pure-policy tests for human-vocal additions and dropout patch splicing."""
import numpy as np
import pytest

from manialab.domain import Note
from manialab.v32_vocal_fusion import (
    detect_abnormal_dropouts,
    merge_vocal_gap_fill,
    splice_inpainted_segment,
)
from manialab.v32_phrase_composer import measure_release_metrics


def _audible_samples(*, sample_rate=1000, seconds=8, amplitude=0.4):
    return np.full(sample_rate * seconds, amplitude, dtype=np.float32)


def test_merge_keeps_one_longest_ln_per_grid_onset_and_finds_safe_lane():
    samples = np.zeros(8000, dtype=np.float32)
    samples[900:2100] = 0.2
    main = [
        Note(500, 500, lane=0, id="before"),
        Note(3000, 3000, lane=0, id="after"),
    ]
    vocals = [
        Note(1000, 1000, lane=4, strength=0.9, id="tap"),
        Note(1002, 1900, lane=3, strength=0.7, id="short-ln"),
        Note(1001, 2200, lane=5, strength=0.8, id="long-ln"),
    ]

    merged, report = merge_vocal_gap_fill(
        main, vocals, samples, 1000,
        keys=6, bpm=120, offset_ms=0, division=12,
    )

    additions = [note for note in merged if note.source == "vocal_gap_fill"]
    assert len(additions) == 1
    assert additions[0].id.endswith("long-ln")
    assert additions[0].hold
    assert additions[0].start == 1000
    assert 0 <= additions[0].lane < 6
    assert additions[0].lane not in (3, 4, 5)
    assert report["onset_groups"] == 1
    assert report["inserted_objects"] == 1
    assert report["skipped"]["main_nearby"] == 0
    assert [(note.start, note.lane) for note in merged] == sorted(
        (note.start, note.lane) for note in merged
    )


def test_merge_skips_main_nearby_events_and_below_gate_vocals():
    vocals = [Note(1000, 1000, lane=4, id="near"), Note(3000, 3000, lane=4, id="quiet")]
    main = [Note(1030, 1030, lane=0, id="main-neighbor")]
    samples = np.zeros(6000, dtype=np.float32)
    samples[2900:3100] = 0.001

    merged, report = merge_vocal_gap_fill(
        main, vocals, samples, 1000,
        keys=6, bpm=120, offset_ms=0, division=12,
    )

    assert merged == main
    assert report["inserted_objects"] == 0
    assert report["skipped"]["main_nearby"] == 1
    assert report["skipped"]["below_vocal_rms"] == 1


def test_merge_never_inserts_onto_an_active_ln_and_avoids_adjacent_capsule():
    samples = _audible_samples()
    all_lanes_busy = [
        Note(500, 2500, lane=lane, id=f"hold-{lane}")
        for lane in range(6)
    ]
    no_lane, report = merge_vocal_gap_fill(
        all_lanes_busy, [Note(1000, 1000, lane=0, id="vocal")],
        samples, 1000, keys=6, bpm=120, offset_ms=0, division=12,
    )
    assert no_lane == all_lanes_busy
    assert report["skipped"]["no_safe_lane"] == 1

    nearby = [Note(900, 900, lane=0, id="near-left")]
    merged, report = merge_vocal_gap_fill(
        nearby, [Note(1000, 1000, lane=0, id="vocal")],
        samples, 1000, keys=6, bpm=120, offset_ms=0, division=12,
    )
    added = next(note for note in merged if note.source == "vocal_gap_fill")
    assert added.lane not in (0, 1)
    assert report["inserted_objects"] == 1


@pytest.mark.parametrize(
    ("bpm", "division", "main_start", "gap_ms", "expected_skip"),
    [
        (150, 4, 2000, 100, True),
        (300, 4, 2000, 200, True),
        (240, 4, 2000, 250, True),
        (1000, 4, 1995, 255, False),
    ],
)
def test_vocal_merge_fast_jack_guard_uses_inclusive_250ms_start_gap(
    bpm, division, main_start, gap_ms, expected_skip,
):
    samples = _audible_samples()
    candidate_start = main_start + gap_ms
    main = [Note(main_start, main_start, lane=0, id="existing")] + [
        Note(candidate_start - 500, candidate_start + 500, lane=lane,
             id=f"blocking-ln-{lane}")
        for lane in range(1, 6)
    ]
    original = [(note.id, note.start, note.end, note.lane) for note in main]
    vocals = [Note(candidate_start, candidate_start, lane=0, id="vocal")]
    before = measure_release_metrics(main, bpm=bpm, keys=6)["fast_jacks_250ms"]

    merged, report = merge_vocal_gap_fill(
        main, vocals, samples, 1000,
        keys=6, bpm=bpm, offset_ms=0, division=division,
    )

    after = measure_release_metrics(merged, bpm=bpm, keys=6)["fast_jacks_250ms"]
    existing_after = [
        (note.id, note.start, note.end, note.lane)
        for note in merged if note.source != "vocal_gap_fill"
    ]
    assert sorted(existing_after) == sorted(original)
    assert [(note.id, note.start, note.end, note.lane) for note in main] == original
    assert after <= before
    assert report["fast_jack_window_ms"] == 250
    assert report["fast_jacks_before_insertions"] == before
    assert report["fast_jacks_after_insertions"] == after
    if expected_skip:
        assert report["inserted_objects"] == 0
        assert report["skipped"]["fast_jack_guard"] == 1
        assert report["skipped"]["no_safe_lane"] == 0
    else:
        assert report["inserted_objects"] == 1
        assert report["skipped"]["fast_jack_guard"] == 0
        assert after == before


def test_vocal_merge_uses_an_alternate_lane_before_skipping_fast_jack_candidate():
    samples = _audible_samples()
    main = [Note(2000, 2000, lane=0, id="existing")]

    merged, report = merge_vocal_gap_fill(
        main, [Note(2200, 2200, lane=0, id="vocal")], samples, 1000,
        keys=6, bpm=300, offset_ms=0, division=4,
    )

    added = next(note for note in merged if note.source == "vocal_gap_fill")
    assert added.lane != 0
    assert report["inserted_objects"] == 1
    assert report["skipped"]["fast_jack_guard"] == 0
    assert report["fast_jacks_before_insertions"] == 0
    assert report["fast_jacks_after_insertions"] == 0
    assert main == [Note(2000, 2000, lane=0, id="existing")]


def test_dropout_detection_returns_only_energetic_interior_gaps_and_context_hint():
    samples = np.full(30000, 0.4, dtype=np.float32)
    notes = [
        Note(1000, 1500, lane=0),
        Note(9000, 9000, lane=1),
        Note(21000, 21000, lane=2),
        Note(29000, 29000, lane=3),
    ]

    gaps = detect_abnormal_dropouts(
        notes, samples, 1000, duration_ms=30000,
    )

    assert len(gaps) == 3
    assert [(gap["core_start_ms"], gap["core_end_ms"]) for gap in gaps] == [
        (1500, 9000), (9000, 21000), (21000, 29000),
    ]
    assert all(gap["start_ms"] == gap["core_start_ms"] for gap in gaps)
    assert all(gap["end_ms"] == gap["core_end_ms"] for gap in gaps)
    assert all(gap["suggested_context_buffer_ms"] == 1000 for gap in gaps)
    assert all(gap["audio_rms"] > 0.3 for gap in gaps)


def test_dropout_detection_rejects_quiet_breaks_and_respects_segment_limit():
    samples = np.full(30000, 0.4, dtype=np.float32)
    samples[6000:13000] = 0.01
    notes = [
        Note(1000, 1000, lane=0),
        Note(6000, 6000, lane=1),
        Note(13000, 13000, lane=2),
        Note(25000, 25000, lane=3),
        Note(29000, 29000, lane=4),
    ]

    gaps = detect_abnormal_dropouts(
        notes, samples, 1000, duration_ms=30000, max_segments=2,
    )

    cores = [(gap["core_start_ms"], gap["core_end_ms"]) for gap in gaps]
    assert (6000, 13000) not in cores
    assert cores == [(1000, 6000), (13000, 25000)]
    assert all(gap["energetic_frame_fraction"] >= 0.5 for gap in gaps)


def test_splice_keeps_core_attacks_clips_ln_to_core_and_drops_outside_objects():
    main = [Note(1000, 1000, lane=0, id="left"), Note(6000, 6000, lane=0, id="right")]
    patches = [
        Note(1500, 1500, lane=1, id="before-core"),
        Note(2500, 2500, lane=2, id="inside-core"),
        Note(4400, 5500, lane=3, id="crosses-core-end"),
        Note(5000, 5000, lane=4, id="at-end-exclusive"),
    ]

    merged, report = splice_inpainted_segment(
        main, patches, keys=7, core_start_ms=2000, core_end_ms=5000,
    )

    additions = [note for note in merged if note.source == "vocal_dropout_inpaint"]
    assert [(note.start, note.end, note.lane) for note in additions] == [
        (2500, 2500, 2), (4400, 5000, 3),
    ]
    assert report["outside_core"] == 2
    assert report["boundary_ln_clipped"] == 1
    assert report["inserted_objects"] == 2
    assert main == [Note(1000, 1000, lane=0, id="left"), Note(6000, 6000, lane=0, id="right")]


def test_splice_rejects_patch_that_collides_with_boundary_active_ln_or_existing_attack():
    main = [
        Note(1000, 3200, lane=1, id="active-boundary-ln"),
        Note(4500, 4500, lane=2, id="existing-in-core"),
    ]
    patches = [
        Note(3000, 3000, lane=1, id="hits-active-ln"),
        Note(4520, 4520, lane=2, id="same-track-nearby"),
        Note(3500, 3500, lane=3, id="safe"),
    ]

    merged, report = splice_inpainted_segment(
        main, patches, keys=7, core_start_ms=2500, core_end_ms=5000,
    )

    additions = [note for note in merged if note.source == "vocal_dropout_inpaint"]
    assert [(note.start, note.lane) for note in additions] == [(3500, 3)]
    assert report["same_lane_conflict"] == 2
    assert report["inserted_objects"] == 1


def test_splice_never_truncates_an_ln_to_zero_length():
    merged, report = splice_inpainted_segment(
        [], [Note(4950, 5100, lane=0, id="too-short-after-clip")],
        keys=7, core_start_ms=4000, core_end_ms=5000,
    )
    assert merged == []
    assert report["boundary_conflict"] == 1


def test_vocal_merge_reassigns_a_preexisting_same_lane_ln_overlap_without_dropping_attacks():
    vocal = np.full(20000, 0.5, dtype=np.float32)
    main = [
        Note(1000, 3000, lane=6, id="hold"),
        Note(2000, 2000, lane=6, id="overlapping-attack"),
    ]
    merged, report = merge_vocal_gap_fill(
        main,
        [],
        vocal,
        1000,
        keys=7,
        bpm=120,
        offset_ms=0,
        division=4,
    )
    assert len(merged) == 2
    assert {note.id for note in merged} == {"hold", "overlapping-attack"}
    assert merged[0].lane == 6
    assert merged[1].lane != 6
    assert report["preexisting_overlaps_reassigned"] == 1
    by_lane = {}
    for note in merged:
        by_lane.setdefault(note.lane, []).append(note)
    assert all(
        left.end <= right.start
        for lane_notes in by_lane.values()
        for left, right in zip(sorted(lane_notes, key=lambda row: row.start),
                               sorted(lane_notes, key=lambda row: row.start)[1:])
    )


def test_vocal_merge_reassigns_same_track_same_onset_taps():
    samples = np.full(4000, 0.4, dtype=np.float32)
    main = [
        Note(1000, 1000, lane=2, id="first"),
        Note(1000, 1000, lane=2, id="second"),
    ]

    merged, report = merge_vocal_gap_fill(
        main, [], samples, 1000, keys=7, bpm=120, offset_ms=0, division=4,
    )

    assert len(merged) == 2
    assert {note.id for note in merged} == {"first", "second"}
    assert len({note.lane for note in merged}) == 2
    assert report["preexisting_overlaps_reassigned"] == 1


def test_splice_rejects_lane_outside_model_keycount():
    merged, report = splice_inpainted_segment(
        [], [Note(2500, 2500, lane=8)], keys=7,
        core_start_ms=2000, core_end_ms=3000,
    )
    assert merged == []
    assert report["invalid_lane"] == 1


def test_vocal_merge_preserves_active_vocal_hold_against_stray_tap():
    samples = _audible_samples()
    # Main chart holds a clean vocal LN from 1000..1800ms (120 BPM -> beat=500ms)
    main = [Note(1000, 1800, lane=0, id="vocal-hold")]
    # Stray tap candidate at 1250ms (250ms <= 1 beat after hold start, inside active hold)
    # plus a genuine vocal hold gap at 2500ms outside the hold
    vocals = [
        Note(1250, 1250, lane=3, id="stray-tap"),
        Note(2500, 3000, lane=4, id="real-gap-hold"),
    ]
    merged, report = merge_vocal_gap_fill(
        main, vocals, samples, 1000,
        keys=7, bpm=120, offset_ms=0, division=12,
        preserve_active_vocal_holds=True,
    )
    added = [n for n in merged if n.source == "vocal_gap_fill"]
    assert len(added) == 1
    assert added[0].start == 2500
    assert report["skipped"]["active_vocal_hold_guard"] == 1

