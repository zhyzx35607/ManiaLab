import numpy as np
import pytest

from manialab.domain import Note, validate
from manialab.v32_phrase_composer import (
    _release_targets,
    compose_ranked_phrases,
    measure_release_metrics,
)


def _chart(keys=7, *, steps=48, step_ms=200):
    notes = []
    for index in range(steps):
        start = index * step_ms
        if index % 3 == 0:
            notes.append(Note(start, start + 1000, (index * 2) % keys,
                              id=f"h{index}", strength=1.0))
        else:
            notes.append(Note(start, start, (index * 2) % keys,
                              id=f"t{index}", strength=0.8))
        if index % 8 == 0:
            notes.append(Note(start, start, (index * 2 + 3) % keys,
                              id=f"c{index}", strength=0.6))
    return notes


def _audio(duration_seconds=12, sample_rate=22050):
    samples = np.arange(int(duration_seconds * sample_rate), dtype=np.float32) / sample_rate
    vocals = 0.15 * np.sin(2 * np.pi * 440 * samples)
    piano = 0.2 * np.sin(2 * np.pi * 660 * samples)
    drums = np.zeros_like(samples)
    for start in np.arange(0, duration_seconds, 0.4):
        left = int(start * sample_rate)
        right = min(len(drums), left + int(0.045 * sample_rate))
        drums[left:right] = 0.6 * np.sin(2 * np.pi * 100 * samples[left:right])
    # Alternate vocal- and piano-led phrases to exercise role swaps.
    for phrase in range(int(duration_seconds // 3)):
        left, right = int(phrase * 3 * sample_rate), int((phrase + 1) * 3 * sample_rate)
        if phrase % 2:
            vocals[left:right] *= 0.15
            piano[left:right] *= 2.5
        else:
            piano[left:right] *= 0.15
            vocals[left:right] *= 2.5
    return {"vocals": vocals, "other": piano, "drums": drums,
            "bass": np.full_like(samples, 0.8)}


def test_ranked_composer_rewrites_lanes_and_release_skeleton_on_full_phrases():
    source = _chart()
    result, report = compose_ranked_phrases(
        source, keys=7, bpm=150, offset_ms=0, division=12,
        mode="ranked_composer", stems=_audio(), sample_rate=22050,
        timing_points=["0,400,4,2,0,70,1,0"],
    )

    assert report["attacks_preserved"]
    assert report["lanes_reassigned"] >= len(source) // 3
    assert report["phrase_count"] >= 2
    assert report["instrument_event_counts"]["vocals"] > 0
    assert report["instrument_event_counts"]["piano_melody"] > 0
    assert report["playbook_phrases"]["hand_role_split_and_swap"] > 0
    assert len(result) == len(source) + report["added_drum_accent_notes"]
    assert validate(result, 7)["valid"]
    assert all(note.raw == "" for note in result)
    metrics = measure_release_metrics(
        result, bpm=150, timing_points=["0,400,4,2,0,70,1,0"],
    )
    assert metrics["tap_on_rel_pct"] >= 50
    assert metrics["ln_ge_1beat_pct"] >= 75
    assert metrics["ln_0_25beat_pct"] == 0


def test_pure_music_uses_melody_and_drums_without_bass_as_skeleton():
    stems = _audio()
    stems["vocals"] = np.zeros_like(stems["vocals"])
    stems["bass"] = np.full_like(stems["bass"], 10.0)
    result, report = compose_ranked_phrases(
        _chart(), keys=7, bpm=150, offset_ms=0, division=12,
        mode="release_composer", stems=stems, sample_rate=22050,
        timing_points=["0,400,4,2,0,70,1,0"],
    )

    assert report["instrument_event_counts"].get("vocals", 0) == 0
    assert report["instrument_event_counts"]["piano_melody"] > 0
    assert "bass" not in report["instrument_event_counts"]
    assert report["instrument_event_counts"].get("kick", 0) > 0
    assert validate(result, 7)["valid"]


def test_raw_mode_is_a_non_mutating_compatibility_path():
    source = _chart(steps=8)
    result, report = compose_ranked_phrases(
        source, keys=7, bpm=150, offset_ms=0, division=12,
        mode="v32_raw",
    )

    assert result == source
    assert report["status"] == "raw_passthrough"
    assert report["lanes_reassigned"] == 0


def test_fln_preserves_every_original_hold_endpoint():
    source = _chart(steps=24)
    result, report = compose_ranked_phrases(
        source, keys=7, bpm=150, offset_ms=0, division=12,
        mode="release_composer", stems=_audio(), sample_rate=22050,
        timing_points=["0,400,4,2,0,70,1,0"], preserve_fln=True,
    )

    original_holds = sorted((note.start, note.end) for note in source if note.hold)
    result_holds = sorted((note.start, note.end) for note in result if note.hold)
    assert result_holds == original_holds
    assert report["preserved_fln"] is True


def test_release_target_planner_pairs_two_holds_on_a_shared_attack():
    notes = [
        Note(0, 1200, 0, id="left"),
        Note(200, 1200, 2, id="right"),
        Note(600, 600, 4, id="tap"),
    ]
    targets, _taps = _release_targets(
        notes, mode="ranked_composer", redlines=[(0.0, 400.0, 4)],
        division=12, sections=[(0.0, 3000.0)], preserve_holds=False,
    )

    assert targets[id(notes[0])] == targets[id(notes[1])] == 600


@pytest.mark.parametrize("keys", [6, 7, 8, 9, 10])
def test_ranked_composer_covers_six_through_ten_keys(keys):
    result, report = compose_ranked_phrases(
        _chart(keys=keys, steps=40), keys=keys, bpm=150, offset_ms=0,
        division=12, mode="ranked_composer", stems=_audio(),
        sample_rate=22050, timing_points=["0,400,4,2,0,70,1,0"],
    )

    assert report["attacks_preserved"]
    assert report["status"] == "applied"
    assert len(result) >= 40
    assert validate(result, keys)["valid"]
