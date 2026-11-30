from itertools import combinations

import pytest

from manialab.anti_capsule import reduce_capsules
from manialab.domain import Note, validate


def _note(start, lane, *, end=None, identity=None, **kwargs):
    return Note(
        start=start,
        end=start if end is None else end,
        lane=lane,
        id=identity or f"n-{start}-{lane}",
        **kwargs,
    )


def _fingerprint(notes):
    return sorted(
        (
            note.id,
            note.start,
            note.end,
            note.lane,
            note.pitch,
            note.strength,
            note.source,
            note.raw,
            note.voice,
            note.phrase,
            note.support,
            note.support_coverage,
            note.evidence_start,
            note.evidence_end,
            note.release_reason,
            note.instrument_id,
            note.audio_start,
        )
        for note in notes
    )


def test_off_mode_is_noop_and_reports_torus_pill_row_count():
    notes = [_note(1000, 0), _note(1000, 1), _note(1500, 3)]

    result, report = reduce_capsules(notes, 6, "off")

    assert result == notes
    assert report["pill_before"] == report["pill_after"] == 1
    assert report["pill_pairs_before"] == report["pill_pairs_after"] == 1
    assert report["notes_moved"] == 0


def test_moderate_spreads_pill_and_prefers_moving_tap_over_ln():
    notes = [
        _note(1000, 0, end=1800, identity="sustain", source="audio", pitch=64),
        _note(1000, 1, identity="tap", source="v32", pitch=68, strength=0.7),
        _note(1500, 3, identity="later", raw="raw-data"),
    ]
    before = _fingerprint(notes)

    result, report = reduce_capsules(notes, 6, "moderate")

    assert report["pill_before"] == 1
    assert report["pill_after"] == 0
    assert report["pill_reduction"] == 1
    assert report["notes_moved"] == 1
    assert validate(result, 6)["valid"]
    assert _fingerprint(result) != before
    by_id = {note.id: note for note in result}
    assert by_id["sustain"].lane == 0
    assert by_id["sustain"].start == 1000 and by_id["sustain"].end == 1800
    assert by_id["tap"].lane not in (0, 1, 2)
    assert by_id["tap"].start == 1000 and by_id["tap"].end == 1000
    assert by_id["tap"].pitch == 68 and by_id["tap"].source == "v32"
    assert by_id["later"].lane == 3 and by_id["later"].raw == "raw-data"
    assert {note.id for note in result} == {note.id for note in notes}


def test_destination_cannot_overlap_an_active_long_note():
    notes = [
        _note(500, 3, end=1300, identity="blocking-ln"),
        _note(1000, 0, identity="pill-left"),
        _note(1000, 1, identity="pill-right"),
    ]

    result, report = reduce_capsules(notes, 6, "moderate")

    assert validate(result, 6)["valid"]
    assert next(note for note in result if note.id == "blocking-ln").end == 1300
    assert report["pill_after"] == 0
    assert next(note for note in result if note.id == "pill-right").lane != 3
    assert report["rejected_lane_conflict"] > 0


def test_no_free_nonadjacent_lane_leaves_dense_chord_unchanged():
    notes = [_note(1000, lane) for lane in range(6)]
    before = _fingerprint(notes)

    result, report = reduce_capsules(notes, 6, "strong")

    assert _fingerprint(result) == before
    assert report["notes_moved"] == 0
    assert report["pill_before"] == report["pill_after"] == 1
    assert report["status"] == "unchanged_no_safe_improvement"


def test_all_legal_six_key_chords_preserve_objects_and_never_add_pills():
    for size in range(1, 7):
        for lanes in combinations(range(6), size):
            notes = [_note(1000, lane) for lane in lanes]
            for mode in ("moderate", "strong"):
                result, report = reduce_capsules(notes, 6, mode)
                assert len(result) == len(notes)
                assert {
                    note.id: (note.start, note.end)
                    for note in result
                } == {
                    note.id: (note.start, note.end)
                    for note in notes
                }
                assert report["pill_after"] <= report["pill_before"]
                assert report["pill_pairs_after"] <= report["pill_pairs_before"]
                assert validate(result, 6)["valid"]


def test_move_does_not_create_a_short_destination_minijack():
    notes = [
        _note(1000, 0, identity="pill-left"),
        _note(1000, 1, identity="pill-right"),
        _note(1100, 3, identity="nearby"),
    ]

    result, report = reduce_capsules(notes, 6, "strong")

    assert validate(result, 6)["valid"]
    assert report["rejected_minijack_risk"] > 0
    for lane in range(6):
        starts = sorted(note.start for note in result if note.lane == lane)
        assert all(right - left >= 125 for left, right in zip(starts, starts[1:]))


@pytest.mark.parametrize("keycount", [6, 7, 8, 9, 10])
def test_default_torosu_layout_pill_groups_for_each_supported_keycount(keycount):
    # The last pair straddles hands (or the thumb on 7K/9K) and is not a pill.
    left, right = {
        6: (2, 3),
        7: (2, 4),
        8: (3, 4),
        9: (3, 5),
        10: (4, 5),
    }[keycount]
    notes = [_note(1000, left), _note(1000, right)]

    result, report = reduce_capsules(notes, keycount, "off")

    assert report["pill_before"] == report["pill_pairs_before"] == 0
    assert result == notes


@pytest.mark.parametrize("mode", ["unknown", "OFF", None])
def test_invalid_mode_is_rejected(mode):
    with pytest.raises(ValueError, match="模式"):
        reduce_capsules([_note(0, 0)], 6, mode)
