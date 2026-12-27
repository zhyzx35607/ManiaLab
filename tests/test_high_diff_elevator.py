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
