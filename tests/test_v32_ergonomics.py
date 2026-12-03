from __future__ import annotations

import numpy as np
import pytest

from manialab.domain import Note
from manialab.v32_ergonomics import (
    apply_ranked_ergonomics,
    estimate_vocal_f0,
    polish_ergonomics,
)


RATE = 22050


def _tone_track(changes, seconds=2.0, *, rate=RATE, amplitude=.35):
    """Build contiguous (start_ms, frequency_hz) voice spans."""
    count = round(seconds * rate)
    samples = np.zeros(count, dtype=np.float32)
    spans = sorted(changes)
    for index, (start_ms, frequency) in enumerate(spans):
        end_ms = spans[index + 1][0] if index + 1 < len(spans) else round(seconds * 1000)
        start = round(start_ms * rate / 1000)
        end = min(count, round(end_ms * rate / 1000))
        t = np.arange(end - start, dtype=np.float64) / rate
        samples[start:end] = amplitude * np.sin(2 * np.pi * frequency * t)
    return samples


def _count_signature(notes):
    return sorted((n.id, n.start, n.end) for n in notes)


def test_f0_estimator_reads_confident_voice_and_rejects_silence():
    voice = _tone_track([(0, 220.0)])
    reading = estimate_vocal_f0(voice, RATE, 200)
    assert reading["voiced"] is True
    assert reading["confidence"] >= .72
    assert reading["frequency_hz"] == pytest.approx(220, rel=.03)
    assert reading["midi"] == pytest.approx(57, abs=.6)

    silence = estimate_vocal_f0(np.zeros(RATE, dtype=np.float32), RATE, 100)
    assert silence["voiced"] is False
    assert silence["midi"] is None
    assert silence["confidence"] == 0


@pytest.mark.parametrize(
    ("frequencies", "initial_lane", "direction", "expected_lanes"),
    [
        ([220, 293.66, 392], 1, 1, [1, 2, 3]),
        ([392, 293.66, 220], 4, -1, [4, 3, 2]),
    ],
)
def test_confident_rising_and_falling_phrases_guide_lanes_without_time_changes(
    frequencies, initial_lane, direction, expected_lanes,
):
    onsets = [0, 500, 1000]
    voice = _tone_track(list(zip(onsets, frequencies)), seconds=1.5)
    notes = [Note(t, t, initial_lane, strength=.8, id=f"n{i}")
             for i, t in enumerate(onsets)]

    polished, report = polish_ergonomics(
        notes, keys=7, bpm=120, division=4, vocal_samples=voice,
        sample_rate=RATE,
    )

    by_id = {note.id: note for note in polished}
    assert [by_id[f"n{i}"].lane for i in range(3)] == expected_lanes
    assert _count_signature(polished) == _count_signature(notes)
    assert report["f0"]["voiced_onsets"] == 3
    assert report["f0"]["notes_reassigned"] == 2
    assert report["safety_after"]["overlaps"] == 0
    assert report["safety_after"]["fast_same_lane_retriggers"] <= (
        report["safety_before"]["fast_same_lane_retriggers"]
    )
    assert direction in (-1, 1)


def test_flat_pitch_repetition_prefers_alternating_hands_when_safe():
    voice = _tone_track([(0, 261.63)], seconds=1.6)
    notes = [Note(t, t, 1, strength=.8, id=f"flat-{i}") for i, t in enumerate((0, 500, 1000))]
    polished, report = polish_ergonomics(
        notes, keys=7, bpm=120, division=4, vocal_samples=voice,
        sample_rate=RATE,
    )
    lanes = [note.lane for note in sorted(polished, key=lambda note: note.start)]
    assert lanes == [1, 4, 1]
    assert report["f0"]["groups_reassigned"] == 1
    assert _count_signature(polished) == _count_signature(notes)
    assert report["safety_after"]["capsule_pairs"] <= report["safety_before"]["capsule_pairs"]


def test_low_confidence_voice_leaves_lanes_untouched():
    notes = [Note(100, 100, 1, id="a"), Note(600, 600, 1, id="b")]
    polished, report = polish_ergonomics(
        notes, keys=7, bpm=120, division=4,
        vocal_samples=np.zeros(RATE, dtype=np.float32), sample_rate=RATE,
    )
    assert [note.lane for note in polished] == [1, 1]
    assert report["f0"]["voiced_onsets"] == 0
    assert report["f0"]["low_confidence_skips"] == 2
    assert report["notes_reassigned"] == 0


def test_7k_strong_beat_kick_uses_safe_center_thumb_anchor():
    notes = [Note(0, 0, 1, strength=.9, id="kick-anchor"),
             Note(500, 500, 6, strength=.6, id="other")]
    drums = np.zeros(RATE, dtype=np.float32)
    drums[:round(.08 * RATE)] = .9
    polished, report = polish_ergonomics(
        notes, keys=7, bpm=120, division=4, offset_ms=0,
        drum_samples=drums, sample_rate=RATE,
    )
    assert next(note for note in polished if note.id == "kick-anchor").lane == 3
    assert report["central_anchor"]["moved"] == 1
    assert _count_signature(polished) == _count_signature(notes)


@pytest.mark.parametrize("keys", range(6, 11))
def test_outer_long_holds_move_inward_without_changing_endpoints(keys):
    notes = [Note(0, 900, 0, strength=.95, id="outer"),
             Note(1200, 1200, keys - 1, strength=.6, id="far-tap")]
    polished, report = polish_ergonomics(
        notes, keys=keys, bpm=120, division=4,
    )
    outer = next(note for note in polished if note.id == "outer")
    assert (outer.start, outer.end, outer.lane) == (0, 900, 1)
    assert report["outer_lane_ln"]["moved"] == 1
    assert _count_signature(polished) == _count_signature(notes)
    assert report["safety_after"]["overlaps"] == 0


def test_two_active_ln_same_hand_fast_retrigger_moves_to_free_hand_safely():
    notes = [
        Note(0, 600, 0, strength=.8, id="hold-left-1"),
        Note(0, 600, 1, strength=.8, id="hold-left-2"),
        Note(100, 100, 2, id="tap-before"),
        Note(220, 220, 2, id="pressured-tap"),
    ]
    polished, report = polish_ergonomics(
        notes, keys=6, bpm=120, division=4,
    )
    pressure = next(note for note in polished if note.id == "pressured-tap")
    assert pressure.lane in (3, 4, 5)
    assert report["high_pressure_patterns"]["detected"] == 1
    assert report["high_pressure_patterns"]["repaired"] == 1
    assert report["safety_after"]["overlaps"] == 0
    assert report["safety_after"]["fast_same_lane_retriggers"] == 0
    assert _count_signature(polished) == _count_signature(notes)


def test_all_keycounts_keep_lane_boundaries_and_decline_unsafe_capsule_moves():
    for keys in range(6, 11):
        notes = [Note(0, 0, 0, id="left-edge"),
                 Note(500, 500, keys - 1, id="right-edge")]
        polished, report = polish_ergonomics(
            notes, keys=keys, bpm=120, division=4,
            vocal_samples=_tone_track([(0, 220)], seconds=1.0), sample_rate=RATE,
        )
        assert all(0 <= note.lane < keys for note in polished)
        assert len(polished) == len(notes)
        assert _count_signature(polished) == _count_signature(notes)
        assert report["safety_after"]["capsule_pairs"] <= report["safety_before"]["capsule_pairs"]

    # A same-onset adjacent chord already has a capsule; no trajectory move may
    # make its count worse or introduce a duplicate lane.
    chord = [Note(500, 500, 0, id="chord-a"), Note(500, 500, 1, id="chord-b")]
    polished, report = polish_ergonomics(
        chord, keys=7, bpm=120, division=4,
        vocal_samples=_tone_track([(0, 220)], seconds=1.0), sample_rate=RATE,
    )
    assert len(polished) == 2
    assert report["safety_after"]["capsule_pairs"] <= report["safety_before"]["capsule_pairs"]
    assert report["safety_after"]["overlaps"] == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"keys": 5, "bpm": 120, "division": 4},
        {"keys": 7, "bpm": 0, "division": 4},
        {"keys": 7, "bpm": 120, "division": 5},
        {"keys": 7, "bpm": 120, "division": 4, "meter": 0},
    ],
)
def test_invalid_clock_and_keycount_are_rejected(kwargs):
    required = dict(keys=7, bpm=120, division=4)
    required.update(kwargs)
    with pytest.raises(ValueError):
        polish_ergonomics([Note(0, 0, 0)], **required)


def test_named_ranked_integration_entry_point_returns_notes_and_audit():
    notes = [Note(100, 100, 2, id="one")]
    polished, report = apply_ranked_ergonomics(
        notes, keys=7, bpm=120, division=4,
    )
    assert polished[0].id == "one"
    assert report["objects_after"] == 1
    assert report["safety_after"]["overlaps"] == 0
