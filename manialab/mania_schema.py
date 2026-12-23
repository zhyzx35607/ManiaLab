"""Shared 6-10K osu!mania schema: hand partitions, composer modes, and redlines."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math
from typing import Any


SUPPORTED_KEYS = range(6, 11)

HAND_LANES: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {
    6: (tuple(range(0, 3)), tuple(range(3, 6))),
    7: (tuple(range(0, 3)), tuple(range(4, 7))),
    8: (tuple(range(0, 4)), tuple(range(4, 8))),
    9: (tuple(range(0, 4)), tuple(range(5, 9))),
    10: (tuple(range(0, 5)), tuple(range(5, 10))),
}


def hand_partition(
    keys: int,
    *,
    error_message: str = "目标键数必须为 6–10",
) -> tuple[set[int], set[int], int | None]:
    if type(keys) is not int or keys not in HAND_LANES:
        raise ValueError(error_message)
    left, right = HAND_LANES[keys]
    center = keys // 2 if keys % 2 == 1 else None
    return set(left), set(right), center


LEGACY_POLISH_TO_COMPOSER_MODE: dict[str, str] = {
    "off": "v32_raw",
    "balanced": "ranked_composer",
    "release_focus": "release_composer",
}

COMPOSER_MODE_TO_LEGACY_POLISH: dict[str, str] = {
    "v32_raw": "off",
    "ranked_composer": "balanced",
    "release_composer": "release_focus",
    "sculptural_composer": "release_focus",
    "sculptural_legato": "release_focus",
    "sculptural_peak": "balanced",
    "tourney_release": "release_focus",
}

PATTERN_COMPOSER_MODES = frozenset(COMPOSER_MODE_TO_LEGACY_POLISH)
SCULPTURAL_REARRANGE_MODES = frozenset((
    "sculptural_legato",
    "sculptural_peak",
    "tourney_release",
))
PATTERN_COMPOSER_MODE_ERROR = (
    "pattern_composer_mode 必须为 ranked_composer、release_composer、"
    "sculptural_composer、sculptural_legato、sculptural_peak、"
    "tourney_release 或 v32_raw"
)


def resolve_pattern_composer_mode(
    payload: dict[str, Any],
    *,
    default_polish: str = "balanced",
) -> tuple[str, str]:
    """Normalize (pattern_composer_mode, ranked_polish_mode) with strict legacy support."""
    pattern_composer_mode = payload.get("pattern_composer_mode")
    if pattern_composer_mode is None:
        ranked_polish_mode = payload.get("ranked_polish_mode", default_polish)
        if ranked_polish_mode not in LEGACY_POLISH_TO_COMPOSER_MODE:
            raise ValueError(
                "ranked_polish_mode 必须为 off、balanced 或 release_focus"
            )
        pattern_composer_mode = LEGACY_POLISH_TO_COMPOSER_MODE[ranked_polish_mode]
    elif pattern_composer_mode not in COMPOSER_MODE_TO_LEGACY_POLISH:
        raise ValueError(PATTERN_COMPOSER_MODE_ERROR)
    ranked_polish_mode = COMPOSER_MODE_TO_LEGACY_POLISH[pattern_composer_mode]
    return pattern_composer_mode, ranked_polish_mode


def sculptural_rearrange_style(mode: str) -> str:
    """Map a V32 sculptural rearrange mode to sculptural_composer's style key."""
    if mode == "tourney_release":
        return "tourney_release"
    if mode == "sculptural_legato":
        return "legato_release"
    if mode == "sculptural_peak":
        return "ranked_peak"
    raise ValueError(PATTERN_COMPOSER_MODE_ERROR)


@dataclass(frozen=True)
class RedLine:
    offset_ms: float
    beat_ms: float
    meter: int


def parse_redlines(
    timing_points,
    *,
    bpm: float,
    offset_ms: float,
    meter: int = 4,
    strict_lines: bool = False,
    validate_fallback: bool = True,
) -> list[RedLine]:
    """Parse uninherited osu! TimingPoints redlines sorted by offset.

    When ``strict_lines`` is True, malformed ``timing_points`` containers,
    non-string lines, or invalid redline fields raise ``ValueError``.
    Otherwise malformed rows are skipped and a single fallback redline is
    constructed from ``bpm``/``offset_ms``/``meter``.
    """
    points: dict[float, RedLine] = {}
    if strict_lines:
        if timing_points is not None:
            if not isinstance(timing_points, (list, tuple)):
                raise ValueError("timing_points 必须为 TimingPoints 行列表")
            for line in timing_points:
                if not isinstance(line, str):
                    raise ValueError("timing_points 行必须为字符串")
                fields = line.split(",")
                if len(fields) < 7 or fields[6].strip() != "1":
                    continue
                try:
                    red_offset = float(fields[0])
                    beat_ms = float(fields[1])
                    beats_per_bar = int(fields[2])
                except (ValueError, IndexError) as error:
                    raise ValueError("TimingPoints 含无效红线") from error
                if (
                    not math.isfinite(red_offset)
                    or not math.isfinite(beat_ms)
                    or beat_ms <= 0
                    or beats_per_bar <= 0
                ):
                    raise ValueError("TimingPoints 含无效红线 BPM / Offset / Meter")
                points[red_offset] = RedLine(red_offset, beat_ms, beats_per_bar)
    else:
        for line in timing_points or ():
            if not isinstance(line, str):
                continue
            fields = line.split(",")
            if len(fields) < 7 or fields[6].strip() != "1":
                continue
            try:
                red_offset = float(fields[0])
                beat_ms = float(fields[1])
                beats_per_bar = int(fields[2])
            except (ValueError, IndexError):
                continue
            if (
                math.isfinite(red_offset)
                and math.isfinite(beat_ms)
                and beat_ms > 0
                and beats_per_bar > 0
            ):
                points[red_offset] = RedLine(red_offset, beat_ms, beats_per_bar)

    if points:
        return [points[offset] for offset in sorted(points)]

    if validate_fallback:
        try:
            bpm_value = float(bpm)
            offset_value = float(offset_ms)
            meter_value = int(meter)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("缺少有效红线且 BPM / Offset / Meter 备援值无效") from error
        if (
            isinstance(bpm, bool)
            or isinstance(offset_ms, bool)
            or not math.isfinite(bpm_value)
            or not 10 <= bpm_value <= 1000
            or not math.isfinite(offset_value)
            or meter_value <= 0
        ):
            raise ValueError("BPM / Offset / Meter 超出有效范围")
        return [RedLine(offset_value, 60_000.0 / bpm_value, meter_value)]

    return [RedLine(float(offset_ms), 60_000.0 / float(bpm), int(meter))]


def redline_at(time_ms: float, redlines: list[RedLine]) -> RedLine:
    """Return the active redline at ``time_ms`` (clamping to the first redline)."""
    if not redlines:
        raise ValueError("缺少有效红线")
    index = bisect_right([row.offset_ms for row in redlines], time_ms) - 1
    return redlines[0 if index < 0 else index]
