"""Timing-point validation and clock metadata for V32 generation."""
from __future__ import annotations

import math


def fast_timing_octave_fallback(analysis: dict) -> dict | None:
    """Flag low-confidence fast analysis with a strong octave-rate alternate."""
    if not isinstance(analysis, dict) or analysis.get("fast_timing_only") is not True:
        return None
    tempo = analysis.get("tempo")
    if not isinstance(tempo, dict) or tempo.get("stable") is not False:
        return None
    candidates = tempo.get("candidates")
    if not isinstance(candidates, list):
        return None

    parsed = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        try:
            bpm = float(candidate["bpm"])
            score = float(candidate["score"])
            coverage = float(candidate["coverage"])
            error = float(candidate["median_error_ms"])
        except (KeyError, TypeError, ValueError):
            continue
        if all(math.isfinite(value) for value in (bpm, score, coverage, error)):
            parsed.append({
                "bpm": bpm,
                "score": score,
                "coverage": coverage,
                "median_error_ms": error,
            })

    if len(parsed) < 2:
        return None
    top = parsed[0]
    for alternate in parsed[1:]:
        high, low = (top, alternate) if top["bpm"] > alternate["bpm"] else (alternate, top)
        ratio = high["bpm"] / low["bpm"] if low["bpm"] > 0 else 0
        if (
            80 <= low["bpm"] <= 180
            and 180 <= high["bpm"] <= 360
            and abs(ratio - 2) <= 0.04
            and high["score"] >= 0.5
            and high["coverage"] >= 0.5
            and low["score"] >= 0.45
            and low["coverage"] >= 0.6
            and low["coverage"] >= high["coverage"] + 0.02
            and high["median_error_ms"] <= 20
            and low["median_error_ms"] <= 25
        ):
            return {
                "kind": "octave_ambiguous_fast_timing",
                "lower_bpm": low["bpm"],
                "higher_bpm": high["bpm"],
                "lower_coverage": low["coverage"],
                "higher_coverage": high["coverage"],
            }
    return None


def clock_from_timing_points(timing_points, fallback: dict, *, source: str) -> dict:
    """Build the chart clock from V32-native or explicitly locked red lines."""
    if source not in ("v32_auto", "v32_super", "manual"):
        raise ValueError("Timing 来源必须为 v32_auto、v32_super 或 manual")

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
        if source == "v32_auto":
            raise ValueError(
                "V32 原生快速测拍未产出有效红线 TimingPoints；"
                "请切换 V32 超级测拍或确认手动拍线后重试"
            )
        if source == "v32_super":
            raise ValueError(
                "V32 超级测拍未产出有效红线 TimingPoints；请确认手动拍线后重试"
            )
        raise ValueError("手动 Timing 未提供有效红线 TimingPoints")

    offset, beat_length, meter = red_lines[0]
    return {
        **fallback,
        "bpm": round(60000 / beat_length, 6),
        "offset": offset,
        "meter": meter,
        "stable": True,
        "audio_shift_ms": 0 if source != "manual" else fallback.get("audio_shift_ms", 0),
        "native_timing_source": source,
    }
