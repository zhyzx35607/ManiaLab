from __future__ import annotations

import pytest

from manialab.v32_timing import clock_from_timing_points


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


@pytest.mark.parametrize(
    "timing_points",
    [[], ["100,500,4,2,0,70,0,0"], ["NaN,500,4,2,0,70,1,0"]],
)
def test_clock_rejects_missing_or_invalid_redlines(timing_points):
    with pytest.raises(ValueError, match="缺少有效红线"):
        clock_from_timing_points(timing_points, {}, source="v32_auto")
