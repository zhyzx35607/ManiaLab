"""Timing-point validation and clock metadata for V32 generation."""
from __future__ import annotations

import math


def clock_from_timing_points(timing_points, fallback: dict, *, source: str) -> dict:
    """Build the chart clock from V32-native or explicitly locked red lines."""
    if source not in ("v32_auto", "manual"):
        raise ValueError("Timing 来源必须为 v32_auto 或 manual")

    red_lines = []
    for line in timing_points:
        fields = line.split(",")
        if len(fields) < 7 or fields[6].strip() != "1":
            continue
        try:
            offset = float(fields[0])
            beat_length = float(fields[1])
            meter = int(fields[2])
        except (ValueError, IndexError):
            continue
        if (
            math.isfinite(offset)
            and math.isfinite(beat_length)
            and beat_length > 0
            and meter > 0
        ):
            red_lines.append((offset, beat_length, meter))

    if not red_lines:
        raise ValueError(f"V32 {source} 输出缺少有效红线 TimingPoints")

    offset, beat_length, meter = red_lines[0]
    return {
        **fallback,
        "bpm": round(60000 / beat_length, 6),
        "offset": offset,
        "meter": meter,
        "stable": True,
        "audio_shift_ms": 0 if source == "v32_auto" else fallback.get("audio_shift_ms", 0),
        "native_timing_source": source,
    }
