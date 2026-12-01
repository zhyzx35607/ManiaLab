from __future__ import annotations

import pytest

from manialab.v32_timing import (
    clock_from_timing_points,
    fast_timing_octave_fallback,
)


def test_fast_timing_octave_ambiguity_selects_single_pass_super_fallback():
    analysis = {
        "fast_timing_only": True,
        "tempo": {
            "stable": False,
            "candidates": [
                {"bpm": 300, "score": .5544, "coverage": .5844, "median_error_ms": 9},
                {"bpm": 150, "score": .4623, "coverage": .6332, "median_error_ms": 20},
            ],
        },
    }

    fallback = fast_timing_octave_fallback(analysis)

    assert fallback == {
        "kind": "octave_ambiguous_fast_timing",
        "lower_bpm": 150,
        "higher_bpm": 300,
        "lower_coverage": .6332,
        "higher_coverage": .5844,
    }


@pytest.mark.parametrize(
    "analysis",
    [
        {"fast_timing_only": False, "tempo": {"stable": False, "candidates": []}},
        {"fast_timing_only": True, "tempo": {"stable": True, "candidates": []}},
        {
            "fast_timing_only": True,
            "tempo": {
                "stable": False,
                "candidates": [
                    {"bpm": 180, "score": .6, "coverage": .7, "median_error_ms": 8},
                    {"bpm": 150, "score": .4, "coverage": .62, "median_error_ms": 20},
                ],
            },
        },
    ],
)
def test_fast_timing_octave_fallback_requires_fast_unstable_and_supported_candidates(analysis):
    assert fast_timing_octave_fallback(analysis) is None


def test_v32_auto_clock_uses_first_native_redline_and_clears_manual_shift():
    fallback = {"bpm": 120, "offset": 15, "audio_shift_ms": 22.5, "division": 12}

    clock = clock_from_timing_points(
        [
            "377,400,4,2,0,70,1,0",
            "500,-100,4,2,0,70,0,0",
            "1179,400,4,2,0,70,1,0",
        ],
        fallback,
        source="v32_auto",
    )

    assert clock == {
        "bpm": 150,
        "offset": 377,
        "audio_shift_ms": 0,
        "division": 12,
        "meter": 4,
        "stable": True,
        "native_timing_source": "v32_auto",
    }


def test_manual_clock_preserves_confirmed_audio_shift():
    clock = clock_from_timing_points(
        ["1179,400,3,2,0,70,1,0"],
        {"bpm": 120, "audio_shift_ms": -8.5},
        source="manual",
    )

    assert clock["bpm"] == 150
    assert clock["offset"] == 1179
    assert clock["meter"] == 3
    assert clock["audio_shift_ms"] == -8.5
    assert clock["native_timing_source"] == "manual"


def test_v32_super_clock_uses_native_redlines_and_clears_unconfirmed_shift():
    clock = clock_from_timing_points(
        ["377,400,2,2,0,70,1,0", "1179,400,4,2,0,70,1,0"],
        {"bpm": 300, "offset": 3, "audio_shift_ms": 22.5, "division": 12},
        source="v32_super",
    )

    assert clock["bpm"] == 150
    assert clock["offset"] == 377
    assert clock["audio_shift_ms"] == 0
    assert clock["native_timing_source"] == "v32_super"


@pytest.mark.parametrize(
    "timing_points",
    [[], ["100,500,4,2,0,70,0,0"], ["NaN,500,4,2,0,70,1,0"]],
)
def test_clock_rejects_missing_or_invalid_redlines(timing_points):
    with pytest.raises(ValueError, match="有效红线 TimingPoints"):
        clock_from_timing_points(timing_points, {}, source="v32_auto")


def test_v32_auto_missing_redlines_has_a_user_actionable_fallback():
    with pytest.raises(ValueError, match="超级测拍或确认手动拍线"):
        clock_from_timing_points([], {}, source="v32_auto")
