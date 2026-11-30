"""Conservative beat-energy profile and evidence-backed section repair."""
from __future__ import annotations

import math
from typing import Any, Callable, Iterable

import numpy as np


_DIVISIONS = frozenset((3, 4, 6, 8, 12, 16, 48))
_MIN_ENERGY_CONTRAST = 1.5
_INVERSION_FLOOR_NPS = 0.25
_EVIDENCE_STRENGTH = 0.10
_SECTION_REPAIR_FRACTION = 0.12
_MAX_STAR_CHANGE = 0.5


def _mono_audio(audio: Any, sample_rate: int) -> np.ndarray:
    wave = np.asarray(audio)
    if wave.ndim == 2:
        if wave.shape[0] <= 8 < wave.shape[1]:
            wave = wave.T
        if wave.shape[1] > 8:
            raise ValueError("段落护栏音频声道数无效")
        wave = wave.mean(axis=1)
    if wave.ndim != 1 or not len(wave) or sample_rate <= 0:
        raise ValueError("段落护栏音频必须为非空 mono/stereo 与正采样率")
    if np.issubdtype(wave.dtype, np.integer):
        limits = np.iinfo(wave.dtype)
        scale = float(max(abs(limits.min), limits.max))
        wave = wave.astype(np.float32) / scale
    else:
        wave = wave.astype(np.float32, copy=False)
    if not np.isfinite(wave).all():
        raise ValueError("段落护栏音频包含 NaN 或 Inf")
    return wave


def _note_value(note: Any, field: str) -> int:
    value = note.get(field) if isinstance(note, dict) else getattr(note, field)
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"段落护栏音符 {field} 必须为整数")
    return int(value)


def _note_strength(note: Any) -> float:
    value = note.get("strength", 1.0) if isinstance(note, dict) else getattr(note, "strength", 1.0)
    try:
        strength = float(value)
    except (TypeError, ValueError):
        return 0.0
    return strength if math.isfinite(strength) else 0.0


def _check_parameters(
    sample_rate: int,
    *,
    bpm: float,
    offset_ms: float,
    division: int,
    max_adjustment: float,
) -> tuple[float, float]:
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("段落护栏采样率必须为正整数")
    if isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or not math.isfinite(float(bpm)):
        raise ValueError("段落护栏 BPM 无效")
    if isinstance(offset_ms, bool) or not isinstance(offset_ms, (int, float)) or not math.isfinite(float(offset_ms)):
        raise ValueError("段落护栏 Offset 无效")
    if type(division) is not int or division not in _DIVISIONS:
        raise ValueError("段落护栏拍内细分无效")
    if (isinstance(max_adjustment, bool) or not isinstance(max_adjustment, (int, float))
            or not math.isfinite(float(max_adjustment)) or not 0 <= max_adjustment <= _MAX_STAR_CHANGE):
        raise ValueError("段落难度微调上限必须在 0–0.5★ 之间")
    return float(bpm), float(offset_ms)


def _beat_aligned_windows(
    wave: np.ndarray,
    sample_rate: int,
    *,
    bpm: float,
    offset_ms: float,
) -> list[dict[str, float | int]]:
    """Measure RMS for every clipped beat, including leading/trailing cells."""
    beat_ms = 60_000.0 / bpm
    duration_ms = len(wave) * 1000.0 / sample_rate
    first_beat = math.floor(-offset_ms / beat_ms + 1e-10)
    last_exclusive = math.ceil((duration_ms - offset_ms) / beat_ms - 1e-10)
    windows = []
    for beat in range(first_beat, last_exclusive):
        start_ms = max(0.0, offset_ms + beat * beat_ms)
        end_ms = min(duration_ms, offset_ms + (beat + 1) * beat_ms)
        if end_ms <= start_ms:
            continue
        left = max(0, min(len(wave), math.floor(start_ms * sample_rate / 1000)))
        right = max(left, min(len(wave), math.ceil(end_ms * sample_rate / 1000)))
        if right <= left:
            continue
        block = wave[left:right].astype(np.float64, copy=False)
        windows.append({
            "start_ms": start_ms,
            "end_ms": end_ms,
            "rms": math.sqrt(float(np.mean(np.square(block)))),
            "first_beat": beat,
        })
    return windows


def _section_profile(
    audio: Any,
    sample_rate: int,
    notes: list[Any],
    *,
    bpm: float,
    offset_ms: float,
    division: int,
    enabled: bool,
    max_adjustment: float,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    if type(enabled) is not bool:
        raise ValueError("段落护栏开关必须为布尔值")
    bpm, offset_ms = _check_parameters(
        sample_rate, bpm=bpm, offset_ms=offset_ms, division=division,
        max_adjustment=max_adjustment,
    )
    starts = [_note_value(note, "start") for note in notes]
    if any(start < 0 for start in starts):
        raise ValueError("段落护栏音符起点不能小于 0")
    beat_seconds = 60_000.0 / bpm / 1000.0
    report = {
        "enabled": enabled,
        "status": "disabled" if not enabled else "insufficient_sections",
        "reason": "disabled" if not enabled else "insufficient_sections",
        "inversion_detected": False,
        "scan_window_seconds": round(beat_seconds, 6),
        "scan_windows": 0,
        "section_bars": 4,
        "low_energy_density": 0.0,
        "high_energy_density": 0.0,
        "energy_contrast_ratio": 0.0,
        "density_inversion_gap": 0.0,
        "max_abs_difficulty_delta": 0.0,
        "sections": [],
    }
    if not enabled:
        return report
    if cancelled and cancelled():
        raise InterruptedError("已取消段落护栏")
    # This feature is deliberately best-effort outside the valid app clock.
    if not 10 <= bpm <= 1000:
        report.update(status="unsupported_bpm", reason="unsupported_bpm")
        return report

    wave = _mono_audio(audio, sample_rate)
    windows = _beat_aligned_windows(wave, sample_rate, bpm=bpm, offset_ms=offset_ms)
    report["scan_windows"] = len(windows)
    beats_per_section = 4 * 4
    sections: dict[int, list[dict[str, float | int]]] = {}
    for window in windows:
        if cancelled and cancelled():
            raise InterruptedError("已取消段落护栏")
        beat = int(window["first_beat"])
        section_index = max(0, beat // beats_per_section)
        sections.setdefault(section_index, []).append(window)

    rows = []
    for section_index, section_windows in sorted(sections.items()):
        start_ms = float(section_windows[0]["start_ms"])
        end_ms = float(section_windows[-1]["end_ms"])
        duration_seconds = max(0.001, (end_ms - start_ms) / 1000.0)
        rms = math.sqrt(float(np.mean([
            float(window["rms"]) ** 2 for window in section_windows
        ])))
        count = sum(start_ms <= start < end_ms for start in starts)
        rows.append({
            "index": section_index,
            "start_ms": round(start_ms),
            "end_ms": round(end_ms),
            "duration_seconds": round(duration_seconds, 6),
            "rms": round(rms, 7),
            "onsets": count,
            "density_per_second": round(count / duration_seconds, 6),
            "difficulty_delta": 0.0,
        })
    report["sections"] = rows
    if len(rows) < 3:
        report["reason"] = "insufficient_sections"
        return report

    energies = np.asarray([row["rms"] for row in rows], dtype=np.float64)
    low_cut, high_cut = np.quantile(energies, (1 / 3, 2 / 3))
    low_rows = [row for row in rows if row["rms"] <= low_cut]
    high_rows = [row for row in rows if row["rms"] >= high_cut]
    if not low_rows or not high_rows:
        report["reason"] = "insufficient_energy_groups"
        return report
    low_density = float(np.median([row["density_per_second"] for row in low_rows]))
    high_density = float(np.median([row["density_per_second"] for row in high_rows]))
    low_rms = float(np.median([row["rms"] for row in low_rows]))
    high_rms = float(np.median([row["rms"] for row in high_rows]))
    contrast = high_rms / max(low_rms, 1e-8)
    threshold = max(_INVERSION_FLOOR_NPS, high_density * 0.15)
    gap = low_density - high_density - threshold
    inversion = contrast >= _MIN_ENERGY_CONTRAST and gap > 0
    report.update(
        low_energy_density=round(low_density, 6),
        high_energy_density=round(high_density, 6),
        energy_contrast_ratio=round(contrast, 4),
        density_inversion_gap=round(max(0.0, gap), 6),
        inversion_detected=inversion,
    )
    if not inversion:
        report.update(status="no_density_inversion", reason="no_density_inversion")
        return report
    if max_adjustment == 0:
        report.update(status="inversion_no_adjustment", reason="inversion_no_adjustment")
        return report

    severity = gap / max(1.0, low_density, high_density)
    magnitude = min(float(max_adjustment), float(max_adjustment) * (0.25 + severity))
    low_indices = {row["index"] for row in low_rows}
    high_indices = {row["index"] for row in high_rows}
    for row in rows:
        if row["index"] in low_indices:
            row["difficulty_delta"] = round(-magnitude, 3)
        elif row["index"] in high_indices:
            row["difficulty_delta"] = round(magnitude, 3)
    report["max_abs_difficulty_delta"] = round(magnitude, 3)
    report.update(status="inversion_detected", reason="inversion_detected")
    return report


def analyze_paragraph_guard(
    audio: Any,
    sample_rate: int,
    notes: Iterable[Any],
    *,
    bpm: float,
    offset_ms: float,
    division: int = 4,
    enabled: bool = True,
    max_adjustment: float = 0.5,
) -> dict:
    """Diagnose strong energy/density inversions; never changes notes."""
    return _section_profile(
        audio, sample_rate, list(notes), bpm=bpm, offset_ms=offset_ms,
        division=division, enabled=enabled, max_adjustment=max_adjustment,
    )


def _attack_start(attack: Any) -> int | None:
    try:
        value = _note_value(attack, "start")
    except (AttributeError, KeyError, ValueError):
        return None
    return value if value >= 0 else None


def _rosu_delta(measure_section, before: list[Any], after: list[Any]) -> tuple[float | None, dict]:
    """Accept a paired-measurement callback result, failing closed otherwise."""
    if not callable(measure_section):
        return None, {"reason": "measurement_unavailable"}
    try:
        result = measure_section(before, after)
    except Exception as error:
        return None, {
            "reason": "measurement_failed",
            "error": f"{type(error).__name__}: {str(error).splitlines()[0][:200]}",
        }
    before_stars = after_stars = None
    if isinstance(result, dict):
        before_stars = result.get("before_stars")
        after_stars = result.get("after_stars")
        if before_stars is None and isinstance(result.get("before"), dict):
            before_stars = result["before"].get("stars")
        if after_stars is None and isinstance(result.get("after"), dict):
            after_stars = result["after"].get("stars")
        if before_stars is None and "stars_delta" in result:
            delta = result.get("stars_delta")
            before_stars, after_stars = 0.0, delta
    elif isinstance(result, (tuple, list)) and len(result) == 2:
        before_stars, after_stars = result
    else:
        delta = result
        try:
            delta = float(delta)
        except (TypeError, ValueError):
            delta = float("nan")
        if math.isfinite(delta):
            return delta, {"stars_delta": round(delta, 4)}
        return None, {"reason": "invalid_measurement"}
    try:
        before_stars, after_stars = float(before_stars), float(after_stars)
    except (TypeError, ValueError):
        return None, {"reason": "invalid_measurement"}
    if not math.isfinite(before_stars) or not math.isfinite(after_stars):
        return None, {"reason": "invalid_measurement"}
    return after_stars - before_stars, {
        "before_stars": round(before_stars, 4),
        "after_stars": round(after_stars, 4),
        "stars_delta": round(after_stars - before_stars, 4),
    }


def _make_tap(template: Any, start: int, lane: int, index: int) -> Any:
    if isinstance(template, dict):
        return {
            "start": start,
            "end": start,
            "lane": lane,
            "pitch": 60,
            "strength": 1.0,
            "source": "paragraph_guard",
            "id": f"guard:{start}:{lane}:{index}",
            "raw": "",
        }
    from .domain import Note

    return Note(
        start=start, end=start, lane=lane, pitch=60, strength=1.0,
        source="paragraph_guard", id=f"guard:{start}:{lane}:{index}",
    )


def apply_paragraph_guard(
    notes: Iterable[Any],
    *,
    audio: Any,
    sample_rate: int,
    bpm: float,
    offset_ms: float,
    division: int,
    keycount: int,
    timing_attacks: Iterable[Any],
    enabled: bool,
    measure_section: Callable[[list[Any], list[Any]], Any] | None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[list[Any], dict]:
    """Add a few safe, grid-aligned taps only to clearly inverted loud sections.

    ``measure_section(before_notes, after_notes)`` must return either a star
    delta, a pair ``(before_stars, after_stars)``, or a mapping with those
    measurements. Unknown or failed measurements reject the proposed edit.
    Existing notes are immutable; the function only appends taps.
    """
    chart = list(notes)
    report = _section_profile(
        audio, sample_rate, chart, bpm=bpm, offset_ms=offset_ms,
        division=division, enabled=enabled, max_adjustment=_MAX_STAR_CHANGE,
        cancelled=cancelled,
    )
    report.update(
        added_objects=0,
        proposed_objects=0,
        rest=0,
        maximum_added_fraction=_SECTION_REPAIR_FRACTION,
        maximum_star_change=_MAX_STAR_CHANGE,
        section_repairs=[],
    )
    if not enabled or not report["inversion_detected"]:
        return chart, report
    if type(keycount) is not int or not 6 <= keycount <= 10:
        raise ValueError("段落护栏目标键数必须为 6–10")
    if cancelled and cancelled():
        raise InterruptedError("已取消段落护栏")
    tick_ms = 60_000.0 / float(bpm) / division
    first_tick = math.ceil(-float(offset_ms) / tick_ms - 1e-10)
    duration_ms = len(_mono_audio(audio, sample_rate)) * 1000.0 / sample_rate
    attack_rows = []
    for attack in timing_attacks or ():
        start = _attack_start(attack)
        if start is None or start >= duration_ms or _note_strength(attack) < _EVIDENCE_STRENGTH:
            continue
        tick_index = max(first_tick, round((start - offset_ms) / tick_ms))
        snapped = round(offset_ms + tick_index * tick_ms)
        if not 0 <= snapped < duration_ms:
            continue
        attack_rows.append((snapped, _note_strength(attack), attack))
    attack_rows.sort(key=lambda item: (-item[1], item[0]))
    if not attack_rows:
        report.update(status="no_safe_evidence", reason="no_safe_evidence")
        return chart, report

    starts = [_note_value(note, "start") for note in chart]
    ends = [_note_value(note, "end") for note in chart]
    lanes = [_note_value(note, "lane") for note in chart]
    if any(lane < 0 or lane >= keycount for lane in lanes):
        report.update(status="no_safe_evidence", reason="invalid_existing_lane")
        return chart, report
    notes_by_section: dict[int, list[Any]] = {}
    section_rows = {int(row["index"]): row for row in report["sections"]}
    for note in chart:
        note_start = _note_value(note, "start")
        for section_index, row in section_rows.items():
            if row["start_ms"] <= note_start < row["end_ms"]:
                notes_by_section.setdefault(section_index, []).append(note)
                break
    low_density = float(report["low_energy_density"])
    threshold = max(_INVERSION_FLOOR_NPS, float(report["high_energy_density"]) * 0.15)
    proposals: list[tuple[int, Any]] = []
    repairs = []
    accepted_starts: list[int] = []
    energy_values = [float(row["rms"]) for row in report["sections"]]
    high_energy_cut = float(np.quantile(energy_values, 2 / 3))
    for row in report["sections"]:
        if cancelled and cancelled():
            raise InterruptedError("已取消段落护栏")
        section_index = int(row["index"])
        if float(row["rms"]) < high_energy_cut:
            continue
        section_density = float(row["density_per_second"])
        deficit = max(0.0, low_density - section_density - threshold)
        original_count = int(row["onsets"])
        cap = math.floor(original_count * _SECTION_REPAIR_FRACTION)
        requested = min(cap, math.floor(deficit * float(row["duration_seconds"])))
        if requested <= 0:
            continue
        section_attacks = [item for item in attack_rows
                           if row["start_ms"] <= item[0] < row["end_ms"]]
        available = []
        for snapped, strength, attack in section_attacks:
            if any(abs(snapped - start) < tick_ms * 0.2 for start in starts):
                continue
            if any(abs(snapped - start) < tick_ms * 0.5 for start in accepted_starts):
                continue
            available.append((snapped, strength, attack))
        section_taps = []
        lane_usage = [sum(
            _note_value(note, "lane") == lane
            and row["start_ms"] <= _note_value(note, "start") < row["end_ms"]
            for note in chart
        ) for lane in range(keycount)]
        for snapped, _strength, _attack in available:
            if len(section_taps) >= requested:
                break
            if cancelled and cancelled():
                raise InterruptedError("已取消段落护栏")
            lane_order = sorted(range(keycount), key=lambda lane: (lane_usage[lane], lane))
            lane = next((candidate_lane for candidate_lane in lane_order if not any(
                _note_value(note, "lane") == candidate_lane
                and _note_value(note, "start") <= snapped <= _note_value(note, "end")
                for note in chart + section_taps
            )), None)
            if lane is None:
                continue
            tap = _make_tap(chart[0] if chart else {}, snapped, lane, len(chart) + len(section_taps))
            section_taps.append(tap)
            lane_usage[lane] += 1
        if not section_taps:
            repairs.append({
                "section": section_index,
                "requested": requested,
                "added": 0,
                "reason": "no_safe_evidence_or_lane",
            })
            continue

        before = notes_by_section.get(section_index, [])
        before_stars = after_stars = None
        while section_taps:
            if cancelled and cancelled():
                raise InterruptedError("已取消段落护栏")
            delta, measurement = _rosu_delta(measure_section, before, before + section_taps)
            if delta is None:
                section_taps.clear()
                repairs.append({
                    "section": section_index,
                    "requested": requested,
                    "added": 0,
                    **measurement,
                })
                break
            if abs(delta) <= _MAX_STAR_CHANGE:
                before_stars = measurement.get("before_stars")
                after_stars = measurement.get("after_stars")
                break
            section_taps.pop()
        if section_taps:
            proposals.extend((section_index, tap) for tap in section_taps)
            accepted_starts.extend(_note_value(tap, "start") for tap in section_taps)
            repairs.append({
                "section": section_index,
                "requested": requested,
                "added": len(section_taps),
                "before_stars": before_stars,
                "after_stars": after_stars,
                "stars_delta": round(after_stars - before_stars, 4)
                    if before_stars is not None and after_stars is not None else None,
                "reason": "applied",
            })
        elif not any(item.get("section") == section_index for item in repairs):
            repairs.append({
                "section": section_index,
                "requested": requested,
                "added": 0,
                "reason": "difficulty_cap",
            })

    result = chart + [tap for _, tap in proposals]
    result.sort(key=lambda note: (_note_value(note, "start"), _note_value(note, "lane")))
    report["section_repairs"] = repairs
    report["added_objects"] = len(proposals)
    report["proposed_objects"] = sum(int(item["requested"]) for item in repairs)
    report["rest"] = max(0, report["proposed_objects"] - report["added_objects"])
    if proposals:
        report.update(status="applied", reason="applied")
    else:
        report.update(status="no_safe_evidence", reason="no_safe_evidence")
    return result, report
