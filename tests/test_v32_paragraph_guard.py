from __future__ import annotations

import numpy as np

from manialab.v32_paragraph_guard import analyze_paragraph_guard, apply_paragraph_guard


def _audio_by_four_bar_section(amplitudes, *, sample_rate=8_000, bpm=120):
    section_seconds = 16 * 60 / bpm
    section_samples = round(section_seconds * sample_rate)
    return np.concatenate([
        np.full(section_samples, amplitude, dtype=np.float32)
        for amplitude in amplitudes
    ])


def _notes_with_section_densities(densities, *, section_seconds=8):
    notes = []
    for section, density in enumerate(densities):
        count = round(density * section_seconds)
        for index in range(count):
            notes.append({
                "start": round((section * section_seconds + index / density) * 1000),
                "end": round((section * section_seconds + index / density) * 1000),
                "lane": index % 8,
            })
    return notes


def test_guard_detects_intro_density_inversion_and_bounds_mild_section_targets():
    report = analyze_paragraph_guard(
        _audio_by_four_bar_section([0.1, 0.2, 0.7, 0.9]),
        8_000,
        _notes_with_section_densities([8, 7, 1, 1]),
        bpm=120,
        offset_ms=0,
    )

    assert report["enabled"] is True
    assert report["status"] == "inversion_detected"
    assert report["inversion_detected"] is True
    assert report["scan_windows"] == 64
    assert report["scan_window_seconds"] == 0.5
    assert report["low_energy_density"] > report["high_energy_density"]
    assert report["sections"][0]["difficulty_delta"] < 0
    assert report["sections"][3]["difficulty_delta"] > 0
    assert all(abs(section["difficulty_delta"]) <= 0.5 for section in report["sections"])
    assert report["max_abs_difficulty_delta"] <= 0.5


def test_guard_leaves_naturally_rising_density_unchanged():
    report = analyze_paragraph_guard(
        _audio_by_four_bar_section([0.1, 0.2, 0.7, 0.9]),
        8_000,
        _notes_with_section_densities([1, 2, 7, 8]),
        bpm=120,
        offset_ms=0,
    )

    assert report["inversion_detected"] is False
    assert report["status"] == "no_density_inversion"
    assert report["max_abs_difficulty_delta"] == 0
    assert all(section["difficulty_delta"] == 0 for section in report["sections"])


def test_guard_off_skips_audio_decoding_and_returns_no_adjustments():
    report = analyze_paragraph_guard(
        np.asarray([np.nan], dtype=np.float32),
        8_000,
        [],
        bpm=120,
        offset_ms=0,
        enabled=False,
    )

    assert report["enabled"] is False
    assert report["status"] == "disabled"
    assert report["sections"] == []
    assert report["scan_windows"] == 0


def test_apply_guard_adds_only_supported_grid_taps_and_caps_local_star_delta():
    audio = _audio_by_four_bar_section([0.1, 0.2, 0.7, 0.9])
    notes = _notes_with_section_densities([16, 14, 4, 4])
    attacks = [
        {"start": start, "strength": 0.6}
        for start in range(0, len(audio) * 1000 // 8_000, 125)
    ]
    measurements = []

    def measure_section(before, after):
        measurements.append((len(before), len(after)))
        return {"before_stars": 4.0, "after_stars": 4.4}

    changed, report = apply_paragraph_guard(
        notes,
        audio=audio,
        sample_rate=8_000,
        bpm=120,
        offset_ms=0,
        division=4,
        keycount=8,
        timing_attacks=attacks,
        enabled=True,
        measure_section=measure_section,
    )

    added = [note for note in changed if note.get("source") == "paragraph_guard"]
    assert report["inversion_detected"] is True
    assert report["status"] == "applied"
    assert 0 < len(added) <= 6
    assert len(changed) == len(notes) + len(added)
    assert all(note["start"] == note["end"] for note in added)
    assert all(note["start"] % 125 == 0 for note in added)
    assert all(abs(note["start"] - old["start"]) > 25
               for note in added for old in notes)
    assert measurements
    assert all(row["added"] <= row["requested"]
               for row in report["section_repairs"])
    assert all(abs(row["stars_delta"]) <= 0.5 for row in report["section_repairs"]
               if row["reason"] == "applied")


def test_apply_guard_fails_closed_when_local_star_change_exceeds_half_star():
    audio = _audio_by_four_bar_section([0.1, 0.2, 0.7, 0.9])
    notes = _notes_with_section_densities([16, 14, 4, 4])
    attacks = [
        {"start": start, "strength": 0.6}
        for start in range(0, len(audio) * 1000 // 8_000, 125)
    ]

    changed, report = apply_paragraph_guard(
        notes,
        audio=audio,
        sample_rate=8_000,
        bpm=120,
        offset_ms=0,
        division=4,
        keycount=8,
        timing_attacks=attacks,
        enabled=True,
        measure_section=lambda before, after: (4.0, 4.7),
    )

    assert changed == notes
    assert report["added_objects"] == 0
    assert report["status"] == "no_safe_evidence"
    assert any(row["reason"] == "difficulty_cap" for row in report["section_repairs"])
