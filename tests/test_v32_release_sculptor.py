from __future__ import annotations

import pytest

from manialab.domain import Note
from manialab.timing import grid_report
from manialab.v32_release_sculptor import sculpt_ranked_releases


def _clock(bpm=120.0, offset=0.0, division=12):
    return dict(bpm=bpm, offset_ms=offset, division=division)


def _grid(index, *, bpm=120.0, offset=0.0, division=12):
    tick = 60000 / bpm / division
    return round(offset + index * tick)


def _sculpt(notes, *, keys=7, mode="balanced", allow_fl_n=False,
            timing_points=None, **clock):
    values = _clock() | clock
    return sculpt_ranked_releases(
        notes,
        keys=keys,
        bpm=values["bpm"],
        offset_ms=values["offset_ms"],
        division=values["division"],
        timing_points=timing_points,
        mode=mode,
        allow_fl_n=allow_fl_n,
    )


def _assert_grid(notes, *, bpm, offset_ms, division):
    tick = 60000 / bpm / division
    for note in notes:
        for time_ms in ((note.start, note.end) if note.hold else (note.start,)):
            ideal = round(offset_ms + round((time_ms - offset_ms) / tick) * tick)
            assert abs(ideal - time_ms) <= 0.501


def _assert_lane_safe(notes, gap_ms):
    lanes = {}
    for note in notes:
        lanes.setdefault(note.lane, []).append(note)
    for lane_notes in lanes.values():
        lane_notes.sort(key=lambda note: (note.start, note.end))
        for note, following in zip(lane_notes, lane_notes[1:]):
            assert note.start < following.start
            assert not note.hold or note.end + gap_ms <= following.start


def _assert_preserved(original, polished):
    assert len(polished) == len(original)
    assert [(note.id, note.start, note.lane) for note in polished] == [
        (note.id, note.start, note.lane) for note in original
    ]


def test_off_mode_is_a_true_noop_with_full_report():
    notes = [Note(0, 200, 0, id="hold"), Note(200, 200, 1, id="tap")]
    result, report = _sculpt(notes, mode="off")

    assert result == notes
    assert result is not notes
    assert report["status"] == "disabled"
    assert report["attacks_moved"] == 0
    assert report["object_count_preserved"] is True
    assert report["start_times_preserved"] is True


def test_ant_hold_cleanup_downgrades_short_unsupported_hold_without_losing_attack():
    start = _grid(1)
    end = _grid(3)
    notes = [Note(start, end, 0, id="ant", raw="old-ln"), Note(_grid(12), _grid(12), 2, id="later")]

    result, report = _sculpt(notes)

    _assert_preserved(notes, result)
    assert result[0].start == start and result[0].end == start and not result[0].hold
    assert result[0].raw == ""
    assert report["ant_hold_downgrades"] == 1
    assert report["attacks_before"] == report["attacks_after"] == 2
    _assert_grid(result, bpm=120, offset_ms=0, division=12)


def test_non_fln_short_hold_with_strong_tail_evidence_is_not_ant_cleared():
    # 90 ms is below the 95 ms ant-line threshold, but meets the 90 ms minimum
    # hold floor at this beat length and has explicit sustain evidence.
    note = Note(0, 90, 0, id="supported", support_coverage=0.8)
    result, report = _sculpt([note], bpm=166.6666666667, division=48)

    assert result[0].hold
    assert result[0].end == note.end
    assert report["strong_short_holds_preserved"] == 1
    assert report["ant_hold_downgrades"] == 0
    assert report["minimum_hold_violations_after"] == 0


def test_fln_mode_does_not_apply_ant_threshold():
    # At BPM=166.6667 and 48-division, tick=7.5 ms: this hold is 90 ms,
    # longer than the legal minimum but intentionally below the ant threshold.
    note = Note(0, _grid(12, bpm=166.6666666667, division=48), 0, id="fln", phrase=True)
    result, report = _sculpt([note], bpm=166.6666666667, division=48, allow_fl_n=True)

    assert result[0].hold
    assert result[0].end == note.end
    assert report["ant_hold_downgrades"] == 0
    assert report["fln_short_holds_preserved"] == 1


def test_fln_mode_preserves_short_intentional_hold_below_standard_minimum():
    note = Note(0, _grid(6, bpm=166.6666666667, division=48), 0,
                id="very-short-fln", phrase=True)
    result, report = _sculpt(
        [note], bpm=166.6666666667, division=48, allow_fl_n=True,
    )

    assert result[0].hold
    assert result[0].end == note.end
    assert result[0].end - result[0].start < report["minimum_hold_ms"]
    assert report["ant_hold_downgrades"] == 0
    assert report["forced_short_hold_downgrades"] == 0
    assert report["minimum_hold_violations_after"] == 0


def test_tap_on_release_prefers_nearby_other_lane_attack():
    start, original_end = _grid(2), _grid(8)
    target = _grid(9)
    notes = [
        Note(start, original_end, 0, id="release"),
        Note(target, target, 3, id="next-main"),
        Note(_grid(18), _grid(18), 0, id="same-lane-boundary"),
    ]

    result, report = _sculpt(notes)

    _assert_preserved(notes, result)
    assert result[0].end == target
    assert result[0].hold
    assert report["tap_on_release_alignments"] == 1
    assert report["minimum_gap_violations_after"] == 0
    assert report["same_lane_overlaps_after"] == 0


def test_coarse_grid_alignment_uses_nearest_safe_quarter_beat_line():
    # 167 ms is a legal 1/12-beat point but not a clean 1/4- or 1/2-beat
    # release; 125 ms is the nearest safe quarter-beat point.
    notes = [Note(0, _grid(4), 0, id="hold"), Note(_grid(20), _grid(20), 2, id="later")]
    result, report = _sculpt(notes)

    assert result[0].end == _grid(3)
    assert report["clean_grid_alignments"] == 1
    assert report["tap_on_release_alignments"] == 0
    _assert_grid(result, bpm=120, offset_ms=0, division=12)


def test_faraway_tail_is_not_pulled_to_an_unrelated_cross_lane_attack():
    notes = [
        Note(_grid(1), _grid(12), 0, id="hold"),
        Note(_grid(20), _grid(20), 3, id="far-attack"),
    ]

    result, report = _sculpt(notes)

    assert result[0].end == _grid(12)
    assert report["tap_on_release_alignments"] == 0
    assert report["clean_grid_alignments"] == 0
    assert report["skipped_release_alignments"] == 0


def test_release_overlap_is_repaired_on_grid_without_moving_the_following_attack():
    start, following = _grid(1), _grid(22)
    notes = [
        Note(start, _grid(24), 0, id="long"),
        Note(following, following, 0, id="next"),
    ]

    result, report = _sculpt(notes)

    _assert_preserved(notes, result)
    assert result[0].end <= following - report["minimum_gap_ms"]
    assert result[0].hold
    assert report["release_overlap_repairs"] == 1
    assert report["minimum_gap_violations_after"] == 0
    _assert_lane_safe(result, report["minimum_gap_ms"])
    _assert_grid(result, bpm=120, offset_ms=0, division=12)


def test_hold_is_downgraded_when_no_legal_minimum_hold_fits_before_next_attack():
    start, following = _grid(10), _grid(14)
    notes = [Note(start, _grid(13), 0, id="crowded-hold"), Note(following, following, 0, id="next")]

    result, report = _sculpt(notes)

    assert result[0].start == start and result[0].end == start and not result[0].hold
    assert result[1].start == following
    assert report["forced_short_hold_downgrades"] == 1
    assert report["minimum_gap_violations_after"] == 0
    assert report["minimum_hold_violations_after"] == 0


def test_release_focus_staggers_coincident_ln_releases_only_within_safe_grid_window():
    notes = [
        Note(0, _grid(60), 0, id="left-anchor"),
        Note(0, _grid(60), 1, id="left-second"),
    ]

    result, report = _sculpt(notes, mode="release_focus")

    _assert_preserved(notes, result)
    assert result[0].end != result[1].end
    assert report["release_stair_groups"] == 1
    assert report["release_stair_notes"] == 1
    assert report["same_lane_overlaps_after"] == 0
    assert report["minimum_gap_violations_after"] == 0
    _assert_grid(result, bpm=120, offset_ms=0, division=12)


def test_release_focus_refuses_stairs_when_one_grid_tick_exceeds_tolerance():
    # Division=3 yields a 133.3 ms tick, too coarse for the 50 ms stair limit.
    notes = [Note(0, _grid(4, division=3), 0, id="a"), Note(0, _grid(4, division=3), 1, id="b")]

    result, report = _sculpt(notes, mode="release_focus", division=3)

    assert [note.end for note in result] == [note.end for note in notes]
    assert report["release_stair_groups"] == 0
    assert report["release_stair_rejections"] == 1


@pytest.mark.parametrize("changes", [
    {"keys": 5},
    {"bpm": 0},
    {"bpm": float("nan")},
    {"offset_ms": float("inf")},
    {"division": 5},
    {"mode": "aggressive"},
    {"allow_fl_n": 1},
])
def test_rejects_invalid_clock_and_options(changes):
    options = dict(keys=7, bpm=120, offset_ms=0, division=12, mode="balanced", allow_fl_n=False)
    options.update(changes)
    with pytest.raises(ValueError):
        sculpt_ranked_releases([Note(0, 0, 0)], **options)


def test_rejects_duplicate_same_lane_attack_and_off_grid_attack_instead_of_moving_them():
    with pytest.raises(ValueError, match="重复起音"):
        _sculpt([Note(0, 0, 1, id="a"), Note(0, 0, 1, id="b")])
    with pytest.raises(ValueError, match="起音未落"):
        _sculpt([Note(1, 1, 1, id="off-grid")])


def test_nearby_off_grid_tail_snaps_and_far_unsafe_tail_is_reported_without_raising():
    nearby, nearby_report = _sculpt(
        [Note(0, 151, 0, id="nearby-tail")], division=3,
    )
    assert nearby[0].end == _grid(1, division=3)
    assert nearby_report["off_grid_tail_snaps"] == 1
    assert nearby_report["off_grid_tail_skips"] == 0

    # A large sub-grid drift must not be silently pulled to another phrase
    # point. It remains visible to the caller and the LN start stays fixed.
    far, far_report = _sculpt([Note(0, 245, 0, id="far-tail")], division=3)
    assert far[0].start == 0
    assert far[0].end == 245
    assert far_report["off_grid_tail_skips"] == 1
    assert far_report["off_grid_endpoints"] == 1


def test_variable_redlines_use_local_bpm_offset_meter_and_ignore_kiai_green_lines():
    # 1000ms begins a 200 BPM / 3-4 timing section. A Kiai green line at
    # 1200ms must not reset beat phase or become a redline.
    redlines = [
        "0,500.00000000,4,2,0,70,1,0",
        "1000,300.00000000,3,2,0,70,1,0",
        "1200,-100,4,2,0,100,0,1",
    ]
    notes = [
        Note(1050, 1176, 0, id="local-ln"),
        Note(1200, 1200, 3, id="kiai-attack"),
        Note(1300, 1300, 0, id="same-lane-next"),
    ]

    result, report = sculpt_ranked_releases(
        notes,
        keys=7,
        bpm=120,
        offset_ms=0,
        division=12,
        timing_points=redlines,
    )

    assert result[0].end == 1200
    assert report["timing_source"] == "timing_points"
    assert report["timing_redline_count"] == 2
    assert [line["meter"] for line in report["timing_redlines"]] == [4, 3]
    assert report["off_grid_tail_snaps"] == 1
    assert report["tap_on_release_alignments"] == 1
    assert report["minimum_gap_by_redline"]["1000.0"] == 75
    assert report["minimum_hold_by_redline"]["1000.0"] == 90
    assert report["minimum_gap_violations_after"] == 0
    assert report["off_grid_endpoints"] == 0
    _assert_preserved(notes, result)


def test_local_meter_guides_clean_bar_subdivision_choice():
    # At 200 BPM, meter=3 and division=12, quarter-bar is 225 ms (9 ticks).
    # The incoming endpoint is slightly off-grid; the nearest safe clean bar
    # subdivision is preferred over an arbitrary neighboring division tick.
    redlines = ["0,300,3,2,0,70,1,0"]
    notes = [Note(0, 480, 0, id="three-four-ln"), Note(900, 900, 2, id="later")]
    result, report = sculpt_ranked_releases(
        notes,
        keys=7,
        bpm=120,
        offset_ms=0,
        division=12,
        timing_points=redlines,
    )

    assert result[0].end == 450
    assert report["timing_redlines"][0]["meter"] == 3
    assert report["bar_subdivision_alignments"] >= 1
    assert report["off_grid_endpoints"] == 0


def test_all_modes_keep_identity_attack_lane_and_object_count():
    notes = [
        Note(_grid(1), _grid(3), 0, id="ant", pitch=53, strength=.4, voice="vocals"),
        Note(_grid(12), _grid(12), 4, id="tap", pitch=67, raw="tap-raw"),
    ]
    for mode in ("off", "balanced", "release_focus"):
        result, report = _sculpt(notes, mode=mode)
        _assert_preserved(notes, result)
        assert report["attacks_moved"] == 0
        assert report["lanes_moved"] == 0
        assert report["objects_before"] == report["objects_after"] == 2
        assert [(n.pitch, n.voice, n.strength) for n in result] == [
            (n.pitch, n.voice, n.strength) for n in notes
        ]


def test_result_is_grid_safe_and_reports_no_release_or_hold_violations():
    notes = [
        Note(_grid(1), _grid(24), 0, id="long"),
        Note(_grid(22), _grid(22), 0, id="following"),
        Note(_grid(3), _grid(3), 2, id="cross-lane"),
    ]
    result, report = _sculpt(notes, mode="release_focus")

    _assert_grid(result, bpm=120, offset_ms=0, division=12)
    _assert_lane_safe(result, report["minimum_gap_ms"])
    assert grid_report(result, dict(bpm=120, offset=0, division=12))["off_grid"] == 0
    assert report["off_grid_endpoints"] == 0
    assert report["minimum_gap_violations_after"] == 0
    assert report["minimum_hold_violations_after"] == 0
    assert report["same_lane_overlaps_after"] == 0
