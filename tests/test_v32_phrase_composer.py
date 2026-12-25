import numpy as np
import pytest

from manialab.v32_phrase_composer import _pill_pairs
from manialab.domain import Note, validate
from manialab.v32_phrase_composer import (
    compose_ranked_phrases,
    count_unresolved_release_collisions,
    measure_release_metrics,
    repair_release_handovers,
)


_TIMING = ["0,400,4,2,0,70,1,0"]


def _chart_with_release_collision():
    notes = [
        Note(0, 1000, 0, id="hold", raw="original-hold"),
        Note(1000, 1000, 0, id="attack", raw="original-attack"),
        Note(0, 0, 1, id="balance-l1"),
        Note(0, 0, 2, id="balance-l2"),
        Note(0, 0, 4, id="balance-r1"),
        Note(0, 0, 5, id="balance-r2"),
        Note(0, 0, 6, id="balance-r3"),
    ]
    return notes


def test_ranked_and_release_modes_preserve_native_layout_without_collision():
    source = [
        Note(0, 1200, 0, id="short-ln"),
        Note(200, 800, 1, id="long-ln"),
        Note(600, 600, 2, id="tap"),
        Note(1000, 2200, 5, id="very-long-ln"),
        Note(1600, 1600, 6, id="chord"),
    ]

    for mode in ("ranked_composer", "release_composer"):
        result, report = compose_ranked_phrases(
            source, keys=7, bpm=150, offset_ms=0, division=12,
            mode=mode, timing_points=_TIMING,
        )
        assert result == source
        assert report["status"] == "surgical_passthrough"
        assert report["lanes_reassigned"] == 0
        assert report["added_drum_accent_notes"] == 0
        health = report["surgical_health"]
        assert health["fast_jacks_250ms_after"] == health["fast_jacks_250ms_before"]
        assert health["triple_plus_jacks_after"] == health["triple_plus_jacks_before"]
        assert health["hand_imbalance_pct_after"] <= health["hand_imbalance_pct_before"]
        assert [(n.start, n.end, n.lane) for n in result] == [
            (n.start, n.end, n.lane) for n in source
        ]


def test_surgical_handover_moves_only_the_colliding_attack():
    source = _chart_with_release_collision()
    original_by_id = {note.id: note for note in source}
    result, report = repair_release_handovers(
        source, keys=7, bpm=150, offset_ms=0, timing_points=_TIMING,
    )
    result_by_id = {note.id: note for note in result}

    assert report["lane_handover_repairs"] == 1
    assert report["shortened_lns"] == 0
    assert len(result) == len(source)
    assert result_by_id["attack"].lane == 1
    assert result_by_id["attack"].start == 1000
    assert result_by_id["attack"].end == 1000
    assert result_by_id["attack"].raw == ""
    assert result_by_id["hold"].lane == original_by_id["hold"].lane
    assert result_by_id["hold"].end == original_by_id["hold"].end
    assert all(
        (result_by_id[note.id].start, result_by_id[note.id].end)
        == (note.start, note.end)
        for note in source
    )
    assert validate(result, 7)["valid"]
    assert original_by_id["attack"].lane == 0
    assert original_by_id["attack"].raw == "original-attack"


def test_surgical_handover_can_repair_a_real_overlapping_ln_without_editing_end():
    source = [
        Note(0, 1500, 0, id="hold"),
        Note(1000, 1000, 0, id="overlapping-attack"),
    ]

    result, report = repair_release_handovers(
        source, keys=7, bpm=150, offset_ms=0, timing_points=_TIMING,
    )

    by_id = {note.id: note for note in result}
    assert report["lane_handover_repairs"] == 1
    assert by_id["overlapping-attack"].lane != 0
    assert by_id["hold"].end == 1500
    assert validate(result, 7)["valid"]


def test_surgical_handover_moves_attack_when_released_ln_gap_is_too_short():
    source = [
        Note(0, 900, 0, id="hold"),
        Note(950, 950, 0, id="post-release-attack"),
    ]

    result, report = repair_release_handovers(
        source, keys=7, bpm=150, offset_ms=0, timing_points=_TIMING,
    )

    by_id = {note.id: note for note in result}
    assert report["lane_handover_repairs"] == 1
    assert by_id["post-release-attack"].lane != 0
    assert by_id["hold"].end == 900
    assert report["unresolved_ln_collisions"] == 0
    assert validate(result, 7)["valid"]


def test_surgical_handover_preserves_subbeat_and_long_ln_durations():
    source = [
        Note(0, 200, 2, id="subbeat-ln"),
        Note(0, 1200, 0, id="long-ln"),
        Note(1200, 1200, 0, id="colliding-attack"),
    ]
    source_metrics = measure_release_metrics(
        source, bpm=150, timing_points=_TIMING, keys=7,
    )

    result, report = repair_release_handovers(
        source, keys=7, bpm=150, offset_ms=0, timing_points=_TIMING,
    )

    by_id = {note.id: note for note in result}
    result_metrics = measure_release_metrics(
        result, bpm=150, timing_points=_TIMING, keys=7,
    )
    assert report["lane_handover_repairs"] == 1
    assert by_id["colliding-attack"].lane != 0
    assert (by_id["subbeat-ln"].start, by_id["subbeat-ln"].end) == (0, 200)
    assert (by_id["long-ln"].start, by_id["long-ln"].end) == (0, 1200)
    assert result_metrics["ln_duration_distribution"] == source_metrics[
        "ln_duration_distribution"
    ]
    assert validate(result, 7)["valid"]


@pytest.mark.parametrize("keys", [6, 7, 8, 9, 10])
def test_surgical_handover_works_across_all_supported_keycounts(keys):
    source = [Note(0, 1000, 0, id="hold"), Note(1000, 1000, 0, id="attack")]

    result, report = repair_release_handovers(
        source, keys=keys, bpm=150, offset_ms=0, timing_points=_TIMING,
    )

    assert report["lane_handover_repairs"] == 1
    assert {note.id: note.lane for note in result}["attack"] == 1
    assert [(note.start, note.end) for note in result] == [(0, 1000), (1000, 1000)]
    assert validate(result, keys)["valid"]


def test_handover_stays_put_when_every_alternate_lane_is_active():
    source = [Note(0, 1000, 0, id="hold"), Note(1000, 1000, 0, id="attack")]
    source.extend(Note(0, 1800, lane, id=f"active-{lane}") for lane in range(1, 6))

    result, report = repair_release_handovers(
        source, keys=6, bpm=150, offset_ms=0, timing_points=_TIMING,
    )

    assert result == source
    assert report["lane_handover_repairs"] == 0
    assert report["unresolved_ln_collisions"] == 1
    assert validate(result, 6)["valid"]


def test_handover_does_not_insert_an_attack_into_a_fast_jack_window():
    source = [
        Note(0, 1000, 0, id="hold"),
        Note(1000, 1000, 0, id="attack"),
        Note(800, 800, 1, id="near-before"),
        Note(1300, 1300, 1, id="near-after"),
    ]
    source.extend(Note(0, 1800, lane, id=f"active-{lane}")
                  for lane in range(2, 6))

    result, report = repair_release_handovers(
        source, keys=6, bpm=150, offset_ms=0, timing_points=_TIMING,
    )

    assert result == source
    assert report["lane_handover_repairs"] == 0
    assert report["unresolved_ln_collisions"] == 1
    assert validate(result, 6)["valid"]


@pytest.mark.parametrize("gap_ms", [200, 250, 300, 359])
def test_handover_respects_both_250ms_and_local_beat_jack_guards(gap_ms):
    source = [
        Note(0, 1000, 0, id="hold"),
        Note(1000, 1000, 0, id="attack"),
        Note(1000 - gap_ms, 1000 - gap_ms, 1, id="near-target"),
    ]
    source.extend(Note(0, 1800, lane, id=f"active-{lane}")
                  for lane in range(2, 6))

    result, report = repair_release_handovers(
        source, keys=6, bpm=100, offset_ms=0,
        timing_points=["0,600,4,2,0,70,1,0"],
    )

    assert result == source
    assert report["lane_handover_repairs"] == 0
    assert report["timing_handover_repairs"] == 0
    assert report["unresolved_ln_collisions"] == 1


def test_handover_uses_the_collision_tempo_for_the_release_gap():
    source = [
        Note(0, 950, 0, id="hold"),
        Note(1100, 1100, 0, id="attack"),
    ]

    result, report = repair_release_handovers(
        source, keys=6, bpm=150, offset_ms=0,
        timing_points=["0,400,4,2,0,70,1,0", "1000,800,4,2,0,70,1,0"],
    )

    assert report["lane_handover_repairs"] == 1
    assert {note.id: note.lane for note in result}["attack"] == 1
    assert [(note.start, note.end) for note in result] == [(0, 950), (1100, 1100)]


def test_unresolved_release_collision_audit_is_read_only_and_uses_local_tempo():
    source = [Note(0, 900, 0, id="hold"), Note(950, 950, 0, id="attack")]
    before = [(note.start, note.end, note.lane) for note in source]

    unresolved = count_unresolved_release_collisions(
        source,
        bpm=150,
        offset_ms=0,
        timing_points=_TIMING,
    )

    assert unresolved == 1
    assert [(note.start, note.end, note.lane) for note in source] == before


def test_handover_does_not_create_a_fast_jack_or_worsen_hand_balance():
    # All alternate lanes except the center are occupied; the center is the
    # only candidate, but moving a left-hand attack there would unbalance 7K.
    source = [
        Note(0, 1000, 0, id="hold"),
        Note(1000, 1000, 0, id="attack"),
        Note(0, 1800, 1, id="block-1"),
        Note(0, 1800, 2, id="block-2"),
        Note(0, 1800, 4, id="block-4"),
        Note(200, 1800, 5, id="block-5"),
        Note(0, 1800, 6, id="block-6"),
        Note(2500, 2500, 4, id="balance-r"),
        Note(3000, 3000, 6, id="balance-r-2"),
    ]
    # Lane 3 is the only open lane, and putting the left-hand attack there
    # would worsen the existing 3:4 side imbalance.
    result, report = repair_release_handovers(
        source, keys=7, bpm=150, offset_ms=0, timing_points=_TIMING,
    )

    assert result == source
    assert report["lane_handover_repairs"] == 0
    assert validate(result, 7)["valid"]


@pytest.mark.parametrize("division", [3, 4, 6, 8, 12, 16, 48])
def test_full_chord_collision_preserves_all_onsets_and_ln_durations(division):
    source = [
        Note(0, 400, 0, id="prior-ln"),
        Note(400, 800, 0, id="colliding-ln"),
    ]
    source.extend(Note(400, 400, lane, id=f"full-chord-{lane}")
                  for lane in range(1, 6))
    before = measure_release_metrics(source, bpm=150, timing_points=_TIMING, keys=6)

    result, report = repair_release_handovers(
        source, keys=6, bpm=150, offset_ms=0, timing_points=_TIMING,
        division=division,
    )

    by_id = {note.id: note for note in result}
    after = measure_release_metrics(result, bpm=150, timing_points=_TIMING, keys=6)
    assert report["lane_handover_repairs"] == 0
    assert report["timing_handover_repairs"] == 0
    assert report["timing_handover_details"] == []
    assert result == source
    assert (by_id["colliding-ln"].start, by_id["colliding-ln"].end) == (400, 800)
    assert after["fast_jacks_250ms"] == before["fast_jacks_250ms"]
    assert after["ln_duration_distribution"] == before["ln_duration_distribution"]
    assert report["unresolved_ln_collisions"] == 1
    assert validate(result, 6)["valid"]


def test_collision_is_left_untouched_with_a_nearby_following_release():
    source = [
        Note(0, 400, 0, id="prior-ln"),
        Note(400, 800, 0, id="colliding-ln"),
        Note(900, 900, 0, id="future-release-blocker"),
    ]
    source.extend(Note(400, 400, lane, id=f"full-chord-{lane}")
                  for lane in range(1, 6))

    result, report = repair_release_handovers(
        source, keys=6, bpm=150, offset_ms=0, timing_points=_TIMING, division=12,
    )

    assert result == source
    assert report["timing_handover_repairs"] == 0
    assert report["unresolved_ln_collisions"] == 1
    assert {note.id: note for note in result}["colliding-ln"].end == 800
    assert validate(result, 6)["valid"]


def test_handover_may_use_a_balanced_lane_when_final_hand_skew_stays_within_eight_percent():
    source = [
        Note(0, 1000, 0, id="hold"),
        Note(1000, 1000, 0, id="attack"),
    ]
    source.extend(Note(0, 1800, lane, id=f"active-{lane}")
                  for lane in (1, 2, 3, 4, 6))
    source.extend(Note(3000 + index * 400, 3000 + index * 400, 1,
                       id=f"left-{index}") for index in range(10))
    source.extend(Note(3000 + index * 400, 3000 + index * 400, 4,
                       id=f"right-4-{index}") for index in range(10))
    source.extend(Note(3000 + index * 400, 3000 + index * 400, 6,
                       id=f"right-6-{index}") for index in range(2))
    before = measure_release_metrics(
        source, bpm=150, offset_ms=0, timing_points=_TIMING, keys=7,
    )

    result, report = repair_release_handovers(
        source, keys=7, bpm=150, offset_ms=0, timing_points=_TIMING,
    )

    attack = next(note for note in result if note.id == "attack")
    after = measure_release_metrics(
        result, bpm=150, offset_ms=0, timing_points=_TIMING, keys=7,
    )
    assert report["lane_handover_repairs"] == 1
    assert attack.lane == 5
    assert after["hand_imbalance_pct"] <= 8
    assert after["fast_jacks_250ms"] <= before["fast_jacks_250ms"]
    assert after["triple_plus_jacks"] <= before["triple_plus_jacks"]
    assert validate(result, 7)["valid"]


def test_handover_never_adds_250ms_or_triple_plus_jacks():
    source = [
        Note(0, 1000, 0, id="hold"),
        Note(1000, 1000, 0, id="attack"),
        Note(600, 600, 1, id="target-before-1"),
        Note(800, 800, 1, id="target-before-2"),
    ]
    before = measure_release_metrics(
        source, bpm=150, timing_points=_TIMING, keys=6,
    )

    result, report = repair_release_handovers(
        source, keys=6, bpm=150, offset_ms=0, timing_points=_TIMING,
    )
    after = measure_release_metrics(
        result, bpm=150, timing_points=_TIMING, keys=6,
    )

    assert report["lane_handover_repairs"] == 1
    assert {note.id: note.lane for note in result}["attack"] == 2
    assert after["fast_jacks_250ms"] <= before["fast_jacks_250ms"]
    assert after["triple_plus_jacks"] <= before["triple_plus_jacks"]


@pytest.mark.parametrize("anti_capsule_mode", ["moderate", "strong"])
def test_handover_respects_capsule_setting_and_preserves_fln_endpoints(anti_capsule_mode):
    source = [
        Note(0, 1000, 6, id="hold"),
        Note(1000, 1000, 6, id="attack"),
        Note(1000, 1000, 0, id="left-note-a"),
        Note(1000, 1000, 2, id="left-note-b"),
        Note(0, 1800, 3, id="block-center"),
        Note(0, 1800, 4, id="block-4"),
        Note(0, 1800, 5, id="block-5"),
    ]
    original_hold_endpoints = [(note.start, note.end) for note in source if note.hold]

    off_result, off_report = repair_release_handovers(
        source, keys=7, bpm=150, offset_ms=0, timing_points=_TIMING,
        preserve_fln=True, anti_capsule_mode="off",
    )
    protected_result, protected_report = repair_release_handovers(
        source, keys=7, bpm=150, offset_ms=0, timing_points=_TIMING,
        preserve_fln=True, anti_capsule_mode=anti_capsule_mode,
    )

    assert off_report["lane_handover_repairs"] == 1
    assert {note.id: note.lane for note in off_result}["attack"] == 1
    assert _pill_pairs(off_result, 7) == 4
    assert protected_report["lane_handover_repairs"] == 0
    assert protected_result == source
    assert [(note.start, note.end) for note in off_result if note.hold] == original_hold_endpoints
    assert [(note.start, note.end) for note in protected_result if note.hold] == original_hold_endpoints


def test_release_alignment_is_a_noop_without_audio_evidence():
    source = [
        Note(0, 995, 0, id="long-ln"),
        Note(1000, 1000, 3, id="release-attack"),
    ]
    ranked, ranked_report = compose_ranked_phrases(
        source, keys=6, bpm=150, offset_ms=0, division=12,
        mode="ranked_composer", timing_points=_TIMING,
    )
    release, release_report = compose_ranked_phrases(
        source, keys=6, bpm=150, offset_ms=0, division=12,
        mode="release_composer", timing_points=_TIMING,
    )

    assert {note.id: note.end for note in ranked}["long-ln"] == 995
    assert ranked_report["release_handover"]["release_alignments"] == 0
    assert {note.id: note.end for note in release}["long-ln"] == 995
    assert release_report["release_handover"]["release_alignments"] == 0
    assert validate(release, 6)["valid"]


def test_release_alignment_accepts_audio_confirmed_tap_or_ln_start():
    audio = np.ones(3000, dtype=np.float32)
    sources = (
        [Note(0, 995, 0, id="long-ln"), Note(1000, 1000, 3, id="release-tap")],
        [Note(0, 995, 0, id="long-ln"), Note(1000, 1600, 3, id="release-ln")],
    )

    for source in sources:
        result, report = repair_release_handovers(
            source, keys=6, bpm=150, offset_ms=0, timing_points=_TIMING,
            align_releases=True, audio=audio, sample_rate=1000,
        )
        assert {note.id: note.end for note in result}["long-ln"] == 1000
        assert report["release_alignments"] == 1
        assert validate(result, 6)["valid"]


def test_release_composer_passes_stems_and_sample_clock_to_alignment():
    audio = np.ones(3000, dtype=np.float32)
    source = [Note(0, 995, 0, id="long-ln"), Note(1000, 1600, 3, id="release-ln")]

    result, report = compose_ranked_phrases(
        source, keys=6, bpm=150, offset_ms=0, division=12,
        mode="release_composer", timing_points=_TIMING,
        stems={"vocals": np.vstack((audio, audio))}, sample_rate=1000,
        audio_offset_ms=0,
    )

    assert {note.id: note.end for note in result}["long-ln"] == 1000
    assert report["release_handover"]["release_alignments"] == 1


def test_release_alignment_checks_audio_crop_offset_and_does_not_align_into_silence():
    source = [
        Note(0, 995, 0, id="long-ln"),
        Note(1000, 1000, 3, id="release-tap"),
    ]
    audio = np.zeros(1500, dtype=np.float32)
    audio[450:550] = 0.5

    cropped, crop_report = repair_release_handovers(
        source, keys=6, bpm=150, offset_ms=0, timing_points=_TIMING,
        align_releases=True, audio=audio, sample_rate=1000,
        audio_offset_ms=500,
    )
    silent, silent_report = repair_release_handovers(
        source, keys=6, bpm=150, offset_ms=0, timing_points=_TIMING,
        align_releases=True, audio=np.concatenate((np.ones(500), np.zeros(2500))),
        sample_rate=1000,
    )

    assert {note.id: note.end for note in cropped}["long-ln"] == 1000
    assert crop_report["release_alignments"] == 1
    assert {note.id: note.end for note in silent}["long-ln"] == 995
    assert silent_report["release_alignments"] == 0


def test_release_alignment_requires_audio_activity_and_valid_minimum_hold():
    too_short = [
        Note(0, 80, 0, id="short-ln"),
        Note(99, 99, 3, id="release-tap"),
    ]
    crosses_bucket = [
        Note(0, 390, 0, id="subbeat-ln"),
        Note(420, 420, 3, id="release-tap"),
    ]
    active_following_hold = [
        Note(0, 995, 0, id="long-ln"),
        Note(1000, 1000, 3, id="release-tap"),
        Note(1090, 1090, 0, id="same-lane-following-tap"),
    ]
    active_following_hold.extend(
        Note(0, 1800, lane, id=f"blocker-{lane}")
        for lane in (1, 2, 4, 5, 6)
    )
    audio = np.ones(3000, dtype=np.float32)

    for source, keys in ((too_short, 6), (crosses_bucket, 6),
                         (active_following_hold, 7)):
        result, report = repair_release_handovers(
            source, keys=keys, bpm=150, offset_ms=0, timing_points=_TIMING,
            align_releases=True, audio=audio, sample_rate=1000,
        )
        assert result == source
        assert report["release_alignments"] == 0


@pytest.mark.parametrize(
    ("sample_rate", "audio_offset_ms"),
    [(0, 0), (1000, float("nan")), (1000, float("inf"))],
)
def test_release_alignment_validates_sample_clock(sample_rate, audio_offset_ms):
    source = [Note(0, 995, 0, id="long-ln"), Note(1000, 1000, 3, id="release-tap")]

    with pytest.raises(ValueError):
        repair_release_handovers(
            source, keys=6, bpm=150, offset_ms=0, timing_points=_TIMING,
            align_releases=True, audio=np.ones(3000, dtype=np.float32),
            sample_rate=sample_rate, audio_offset_ms=audio_offset_ms,
        )


def test_release_alignment_validates_timing_offset_even_with_redlines():
    source = [Note(0, 995, 0, id="long-ln"), Note(1000, 1000, 3, id="release-tap")]

    with pytest.raises(ValueError, match="offset_ms"):
        repair_release_handovers(
            source, keys=6, bpm=150, offset_ms=float("nan"),
            timing_points=_TIMING, align_releases=True,
            audio=np.ones(3000, dtype=np.float32), sample_rate=1000,
        )


@pytest.mark.parametrize("keys", [6, 7, 8, 9, 10])
def test_ranked_composer_preserves_every_native_note_for_all_keycounts(keys):
    source = [
        Note(0, 300, lane, id=f"ln-{lane}") if lane % 2 == 0
        else Note(0, 0, lane, id=f"tap-{lane}")
        for lane in range(keys)
    ]
    result, report = compose_ranked_phrases(
        source, keys=keys, bpm=150, offset_ms=0, division=12,
        mode="ranked_composer", timing_points=_TIMING,
    )

    assert result == source
    assert report["status"] == "surgical_passthrough"
    assert report["objects_after"] == len(source)
    assert validate(result, keys)["valid"]


def test_raw_mode_is_a_non_mutating_compatibility_path():
    source = _chart_with_release_collision()
    result, report = compose_ranked_phrases(
        source, keys=7, bpm=150, offset_ms=0, division=12,
        mode="v32_raw",
    )

    assert result == source
    assert report["status"] == "raw_passthrough"
    assert report["lanes_reassigned"] == 0
    assert report["surgical_health"]["triple_plus_jacks_before"] == (
        report["surgical_health"]["triple_plus_jacks_after"]
    )


@pytest.mark.parametrize("keys", [6, 7, 8, 9, 10])
def test_release_metrics_report_hands_jacks_and_true_ln_duration(keys):
    left_lanes = range(0, keys // 2)
    if keys % 2:
        right_lanes = range(keys // 2 + 1, keys)
    else:
        right_lanes = range(keys // 2, keys)
    notes = []
    for lane in range(keys):
        notes.append(Note(0, 200, lane, id=f"short-{lane}"))
        notes.append(Note(200, 200, lane, id=f"tap1-{lane}"))
        notes.append(Note(400, 400, lane, id=f"tap2-{lane}"))
    notes.extend((
        Note(1000, 1600, 0, id="one-and-half-beat"),
        Note(2000, 3200, 1, id="three-beat"),
    ))

    metrics = measure_release_metrics(
        notes, bpm=150, timing_points=_TIMING, keys=keys,
    )

    assert metrics["left_notes"] > 0
    assert metrics["right_notes"] > 0
    assert metrics["hand_imbalance_pct"] <= 100
    assert metrics["lane_counts"] == [sum(note.lane == lane for note in notes)
                                      for lane in range(keys)]
    assert metrics["fast_jacks_250ms"] == keys * 2
    assert metrics["triple_plus_jacks"] == keys
    assert metrics["ln_duration_distribution"]["lt_1_beat"]["count"] == keys
    assert metrics["ln_duration_distribution"]["1_to_2_beats"]["count"] == 1
    assert metrics["ln_duration_distribution"]["gt_2_beats"]["count"] == 1
    assert list(left_lanes) and list(right_lanes)
