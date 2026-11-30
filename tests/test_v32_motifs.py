from __future__ import annotations

import numpy as np

from manialab.domain import Note, validate
import manialab.v32_motifs as motifs
from manialab.v32_motifs import apply_motifs, detect_repeated_motifs


def _repeating_audio(*, bars: int = 8, bpm: int = 120, sample_rate: int = 8_000):
    beat_samples = sample_rate * 60 // bpm
    bar_samples = beat_samples * 4
    base = np.zeros(bar_samples, dtype=np.float32)
    # Four on-beat accents with different spectral envelopes create a stable
    # bar signature. Repeating the exact bar creates obvious chorus candidates.
    for beat, frequency in enumerate((110, 440, 880, 220)):
        start = beat * beat_samples + 500
        end = start + 700
        times = np.arange(end - start, dtype=np.float32) / sample_rate
        base[start:end] += 0.6 * np.sin(2 * np.pi * frequency * times)
    return np.tile(base, bars)


def _bar_notes(bar: int, lanes: list[int], *, bpm: int = 120, holds=()):
    result = []
    beat_ms = 60_000 / bpm
    for beat, lane in enumerate(lanes):
        start = round((bar * 4 + beat) * beat_ms)
        end = start + 180 if beat in holds else start
        result.append(Note(start, end, lane, id=f"b{bar}-n{beat}"))
    return result


def _phrase_notes(start_beat: int, lanes: list[int], *, bpm: int = 120):
    beat_ms = 60_000 / bpm
    return [
        Note(
            round((start_beat + beat) * beat_ms),
            round((start_beat + beat) * beat_ms),
            lane,
            id=f"beat{start_beat + beat}",
        )
        for beat, lane in enumerate(lanes)
    ]


def test_detect_repeated_audio_motifs_on_bar_grid():
    audio = _repeating_audio()
    repeats = detect_repeated_motifs(
        audio,
        sample_rate=8_000,
        bpm=120,
        offset_ms=0,
    )

    assert repeats
    assert all(item["phrase_beats"] in (8, 16) for item in repeats)
    assert all(item["target_start_beat"] % 4 == 0 for item in repeats)
    assert all(item["similarity"] >= 0.86 for item in repeats)


def test_mirror_reuses_shape_and_preserves_note_timing_and_length():
    notes = _phrase_notes(0, [0, 1, 2, 3, 0, 2, 4, 6]) + _phrase_notes(
        8, [4, 5, 6, 7, 1, 3, 5, 7]
    )
    before = [(n.id, n.start, n.end) for n in notes]

    result, report = apply_motifs(
        notes,
        audio=_repeating_audio(bars=4),
        sample_rate=8_000,
        bpm=120,
        offset_ms=0,
        keycount=8,
        mode="mirror",
    )

    assert len(result) == len(notes)
    assert [(n.id, n.start, n.end) for n in result] == before
    assert [n.lane for n in result[8:]] == [7, 6, 5, 4, 7, 5, 3, 1]
    assert report["reused_sections"] == 1
    assert report["mirrored_sections"] == 1
    assert validate(result, 8)["valid"]


def test_repeat_mode_reuses_shape_without_mirroring():
    notes = _phrase_notes(0, [0, 2, 4, 6, 1, 3, 5, 7]) + _phrase_notes(
        8, [1, 3, 5, 7, 0, 2, 4, 6]
    )
    result, report = apply_motifs(
        notes,
        audio=_repeating_audio(bars=4),
        sample_rate=8_000,
        bpm=120,
        offset_ms=0,
        keycount=8,
        mode="repeat",
    )

    assert [n.lane for n in result[8:]] == [0, 2, 4, 6, 1, 3, 5, 7]
    assert report["repeat_sections"] == 1
    assert report["mirrored_sections"] == 0


def test_repeat_is_skipped_when_target_has_different_onset_rhythm():
    notes = _phrase_notes(0, [0, 1, 2, 3, 0, 2, 4, 6]) + [
        Note(4_000 + beat * 500 + 200, 4_000 + beat * 500 + 200, lane, id=f"target-{beat}")
        for beat, lane in enumerate([4, 5, 6, 7, 0, 2, 4, 6])
    ]
    result, report = apply_motifs(
        notes,
        audio=_repeating_audio(bars=4),
        sample_rate=8_000,
        bpm=120,
        offset_ms=0,
        keycount=8,
        mode="mirror",
    )

    assert [note.lane for note in result] == [note.lane for note in notes]
    assert report["skipped_onset_mismatch"] >= 1
    assert report["reused_sections"] == 0


def test_mirror_reuses_other_attacks_when_a_hold_crosses_phrase_boundary():
    notes = _phrase_notes(0, [0, 1, 2, 3, 0, 2, 4, 6]) + _phrase_notes(
        8, [4, 5, 6, 7, 1, 3, 5, 7]
    )
    # A long note active at the target phrase boundary stays on its source
    # lane, but must not prevent reuse of the phrase's other attacks.
    notes.append(Note(3_900, 4_100, 2, id="boundary-hold"))
    result, report = apply_motifs(
        notes,
        audio=_repeating_audio(bars=4),
        sample_rate=8_000,
        bpm=120,
        offset_ms=0,
        keycount=8,
        mode="mirror",
    )

    assert len(result) == len(notes)
    assert [(note.id, note.start, note.end) for note in result] == [
        (note.id, note.start, note.end) for note in notes
    ]
    assert [note.lane for note in result[:8]] == [note.lane for note in notes[:8]]
    assert [note.lane for note in result[8:16]] != [note.lane for note in notes[8:16]]
    boundary_index = next(i for i, note in enumerate(notes) if note.id == "boundary-hold")
    assert result[boundary_index].lane == notes[boundary_index].lane
    assert report["skipped_boundary_holds"] >= 1
    assert report["reused_sections"] == 1
    assert validate(result, 8)["valid"]


def test_loose_matching_reuses_only_attacks_within_35ms_and_preserves_notes(monkeypatch):
    monkeypatch.setattr(motifs, "detect_repeated_motifs", lambda *_args, **_kwargs: [{
        "source_start_ms": 0.0,
        "target_start_ms": 4_000.0,
        "phrase_beats": 8,
        "similarity": .91,
    }])
    source = _phrase_notes(0, [0, 1, 2, 3, 0, 2, 4, 6])
    target_starts = [4_000, 4_500, 5_030, 5_500, 6_000, 6_500, 7_036, 7_500]
    target = [
        Note(start, 8_100 if beat == 7 else start, lane, id=f"target-{beat}")
        for beat, (start, lane) in enumerate(zip(target_starts, [1, 2, 3, 4, 1, 3, 5, 7]))
    ]
    target[-1].end = 8_100  # Crosses the phrase end at 8000ms.
    original = source + target

    result, report = apply_motifs(
        original,
        audio=_repeating_audio(bars=4),
        sample_rate=8_000,
        bpm=120,
        offset_ms=0,
        keycount=8,
        mode="mirror",
    )

    assert [(note.id, note.start, note.end) for note in result] == [
        (note.id, note.start, note.end) for note in original
    ]
    assert len(result) == len(original)
    assert [note.lane for note in result[8:14]] == [7, 6, 5, 4, 7, 5]
    assert [note.lane for note in result[14:]] == [5, 7]
    assert report["reused_sections"] == 1
    assert report["reused_onsets"] == 6
    assert report["partial_sections"] == 1
    assert report["skipped_boundary_holds"] >= 1
    assert report["motifs"][0]["onset_match_ratio"] >= .65
    assert report["onset_tolerance_ms"] == 35.0
    assert validate(result, 8)["valid"]


def test_matching_below_65_percent_does_not_change_a_phrase(monkeypatch):
    monkeypatch.setattr(motifs, "detect_repeated_motifs", lambda *_args, **_kwargs: [{
        "source_start_ms": 0.0,
        "target_start_ms": 4_000.0,
        "phrase_beats": 8,
        "similarity": .91,
    }])
    source = _phrase_notes(0, [0, 1, 2, 3, 0, 2, 4, 6])
    target = [
        Note(start, start, lane, id=f"target-{beat}")
        for beat, (start, lane) in enumerate(zip(
            [4_000, 4_500, 5_000, 5_500, 6_000, 6_540, 7_040, 7_540],
            [1, 2, 3, 4, 1, 3, 5, 7],
        ))
    ]
    original = source + target

    result, report = apply_motifs(
        original,
        audio=_repeating_audio(bars=4),
        sample_rate=8_000,
        bpm=120,
        offset_ms=0,
        keycount=8,
        mode="repeat",
    )

    assert [note.lane for note in result] == [note.lane for note in original]
    assert report["reused_sections"] == 0
    assert report["skipped_onset_mismatch"] == 1
    assert report["motifs"][0]["onset_match_ratio"] == .625


def test_unsafe_onset_is_skipped_without_discarding_other_safe_reuse(monkeypatch):
    monkeypatch.setattr(motifs, "detect_repeated_motifs", lambda *_args, **_kwargs: [{
        "source_start_ms": 0.0,
        "target_start_ms": 4_000.0,
        "phrase_beats": 8,
        "similarity": .91,
    }])
    source = _phrase_notes(0, [0, 1, 2, 3, 0, 2, 4, 6])
    target = _phrase_notes(8, [1, 2, 3, 4, 1, 3, 5, 7])
    blocker = Note(4_530, 4_530, 6, id="jack-blocker")
    original = source + target + [blocker]

    result, report = apply_motifs(
        original,
        audio=_repeating_audio(bars=4),
        sample_rate=8_000,
        bpm=120,
        offset_ms=0,
        keycount=8,
        mode="mirror",
    )

    assert result[9].lane == target[1].lane
    assert result[8].lane == 7
    assert report["reused_sections"] == 1
    assert report["reused_onsets"] == 7
    assert report["skipped_conflicts"] >= 1
    assert len(result) == len(original)
    assert [(note.id, note.start, note.end) for note in result] == [
        (note.id, note.start, note.end) for note in original
    ]
    assert validate(result, 8)["valid"]


def test_off_mode_does_not_decode_or_change_notes():
    notes = _bar_notes(0, [0, 1, 2, 3])
    result, report = apply_motifs(
        notes,
        audio=np.array([np.nan]),
        sample_rate=0,
        bpm=120,
        offset_ms=0,
        keycount=8,
        mode="off",
    )

    assert result == notes
    assert report["reused_sections"] == 0
