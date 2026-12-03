"""Conservative Ranked-release shaping for V32 note charts.

Only LN tails may move. Attacks, lanes, note count, and note identity remain
fixed; unsafe or unsupported edits are skipped or reported rather than
silently changing the chart's rhythm.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace
import math

from .domain import Note, note_from
from .timing import DIVISIONS


_MODES = frozenset(("off", "balanced", "release_focus"))
_MIN_GAP_FLOOR_MS = 75
_MIN_HOLD_FLOOR_MS = 90
_GRID_SERIALIZATION_TOLERANCE_MS = 0.501


class _TimingMap:
    """Read immutable osu! redlines and expose note-local legal subdivisions."""

    def __init__(self, *, bpm: float, offset_ms: float, timing_points=None):
        rows: dict[float, tuple[float, int]] = {}
        if timing_points is not None:
            if not isinstance(timing_points, (list, tuple)):
                raise ValueError("timing_points 必须为 TimingPoints 行列表")
            for line in timing_points:
                if not isinstance(line, str):
                    raise ValueError("timing_points 行必须为字符串")
                fields = line.split(",")
                if len(fields) < 7:
                    continue
                if fields[6].strip() != "1":
                    continue
                try:
                    red_offset = float(fields[0])
                    beat_ms = float(fields[1])
                    meter = int(fields[2])
                except (ValueError, IndexError) as error:
                    raise ValueError("TimingPoints 含无效红线") from error
                if (not math.isfinite(red_offset) or not math.isfinite(beat_ms)
                        or beat_ms <= 0 or meter <= 0):
                    raise ValueError("TimingPoints 含无效红线 BPM / Offset / Meter")
                rows[red_offset] = (beat_ms, meter)
        if not rows:
            rows[float(offset_ms)] = (60000.0 / float(bpm), 4)
            self.source = "single_red_line_fallback"
        else:
            self.source = "timing_points"
        self.offsets = sorted(rows)
        self.lines = [
            (offset, rows[offset][0], rows[offset][1])
            for offset in self.offsets
        ]

    def at(self, time_ms: float) -> tuple[float, float, int]:
        index = bisect_right(self.offsets, time_ms) - 1
        if index < 0:
            index = 0
        offset, beat_ms, meter = self.lines[index]
        return offset, beat_ms, meter

    def beat_ms(self, time_ms: float) -> float:
        return self.at(time_ms)[1]

    def tick_ms(self, time_ms: float, division: int) -> float:
        return self.beat_ms(time_ms) / division

    def grid_time(self, index: int, line: tuple[float, float, int], division: int) -> int:
        offset, beat_ms, _meter = line
        return int(round(offset + index * beat_ms / division))

    def grid_index(self, time_ms: float, line: tuple[float, float, int], division: int) -> int:
        offset, beat_ms, _meter = line
        return int(round((time_ms - offset) * division / beat_ms))

    def is_grid_time(self, time_ms: int, division: int) -> bool:
        line = self.at(time_ms)
        index = self.grid_index(time_ms, line, division)
        return abs(self.grid_time(index, line, division) - time_ms) <= _GRID_SERIALIZATION_TOLERANCE_MS

    def _segments(self, lower: float, upper: float):
        for index, line in enumerate(self.lines):
            start = lower if index == 0 else max(lower, line[0])
            end = upper if index + 1 == len(self.lines) else min(upper, self.lines[index + 1][0] - 1e-7)
            if start <= end:
                yield start, end, line

    def grid_points_near(
        self,
        time_ms: int,
        *,
        division: int,
        radius_ms: float,
        clean_subdivisions: bool = False,
    ) -> list[int]:
        lower, upper = time_ms - radius_ms, time_ms + radius_ms
        result = {}
        for segment_start, segment_end, line in self._segments(lower, upper):
            offset, beat_ms, meter = line
            tick = beat_ms / division
            first = math.ceil((segment_start - offset) / tick - 1e-9)
            last = math.floor((segment_end - offset) / tick + 1e-9)
            for grid_index in range(first, last + 1):
                is_bar_subdivision = False
                if clean_subdivisions:
                    # Half/quarter-beat and half/quarter-bar points, filtered
                    # through the configured division so no new grid is made.
                    beat_intervals = set()
                    bar_intervals = set()
                    for numerator in (2, 4):
                        if division % numerator == 0:
                            beat_intervals.add(division // numerator)
                        bar_ticks = meter * division
                        if bar_ticks % numerator == 0:
                            bar_intervals.add(bar_ticks // numerator)
                    is_bar_subdivision = any(
                        grid_index % step == 0 for step in bar_intervals
                    )
                    is_beat_subdivision = any(
                        grid_index % step == 0 for step in beat_intervals
                    )
                    if not is_bar_subdivision and not is_beat_subdivision:
                        continue
                point = self.grid_time(grid_index, line, division)
                if lower - _GRID_SERIALIZATION_TOLERANCE_MS <= point <= upper + _GRID_SERIALIZATION_TOLERANCE_MS:
                    priority = 0 if is_bar_subdivision else 1
                    result[point] = min(priority, result.get(point, priority))
        return sorted(result, key=lambda point: (result[point], abs(point - time_ms), point))

    def is_bar_subdivision(self, time_ms: int, division: int) -> bool:
        line = self.at(time_ms)
        grid_index = self.grid_index(time_ms, line, division)
        _offset, _beat_ms, meter = line
        return any(
            (meter * division) % numerator == 0
            and grid_index % ((meter * division) // numerator) == 0
            for numerator in (2, 4)
        )

    def release_grid_end(
        self,
        *,
        desired_end: int,
        minimum_end: int,
        maximum_end: int,
        division: int,
    ) -> int | None:
        best = None
        for segment_start, segment_end, line in self._segments(minimum_end, maximum_end):
            offset, beat_ms, _meter = line
            tick = beat_ms / division
            first = math.ceil((max(minimum_end, segment_start) - offset) / tick - 1e-9)
            last = math.floor((min(maximum_end, segment_end) - offset) / tick + 1e-9)
            if first > last:
                continue
            desired_index = int(round((desired_end - offset) / tick))
            selected = min(max(desired_index, first), last)
            point = self.grid_time(selected, line, division)
            rank = (abs(point - desired_end), -point)
            if best is None or rank < best[0]:
                best = (rank, point)
        return None if best is None else best[1]


def _normalize_notes(values) -> list[Note]:
    if not isinstance(values, (list, tuple)):
        raise ValueError("notes 必须为音符列表")
    result = []
    for value in values:
        try:
            note = value if isinstance(value, Note) else note_from(value)
        except (TypeError, ValueError) as error:
            raise ValueError("notes 含无效音符") from error
        if (type(note.start) is not int or type(note.end) is not int
                or type(note.lane) is not int or note.start < 0
                or note.end < note.start or note.end > 24 * 3600 * 1000
                or not isinstance(note.strength, (int, float))
                or isinstance(note.strength, bool)
                or not math.isfinite(note.strength)
                or not isinstance(note.support_coverage, (int, float))
                or isinstance(note.support_coverage, bool)
                or not math.isfinite(note.support_coverage)):
            raise ValueError("notes 含无效时间、轨道或置信度")
        result.append(note)
    return result


def _validate_clock(*, keys, bpm, offset_ms, division, mode, allow_fl_n,
                    minimum_gap_floor_ms, minimum_hold_floor_ms) -> None:
    if type(keys) is not int or keys not in range(6, 11):
        raise ValueError("keys 必须为 6–10")
    if (isinstance(bpm, bool) or not isinstance(bpm, (int, float))
            or not math.isfinite(bpm) or not 10 <= bpm <= 1000):
        raise ValueError("bpm 超出有效范围")
    if (isinstance(offset_ms, bool) or not isinstance(offset_ms, (int, float))
            or not math.isfinite(offset_ms)):
        raise ValueError("offset_ms 必须为有限数值")
    if type(division) is not int or division not in DIVISIONS:
        raise ValueError("division 必须为 3、4、6、8、12、16 或 48")
    if not isinstance(mode, str) or mode not in _MODES:
        raise ValueError("ranked_polish_mode 必须为 off、balanced 或 release_focus")
    if type(allow_fl_n) is not bool:
        raise ValueError("allow_fl_n 必须为布尔值")
    if type(minimum_gap_floor_ms) is not int or minimum_gap_floor_ms < _MIN_GAP_FLOOR_MS:
        raise ValueError("minimum_gap_floor_ms 不得低于 75ms")
    if type(minimum_hold_floor_ms) is not int or minimum_hold_floor_ms < _MIN_HOLD_FLOOR_MS:
        raise ValueError("minimum_hold_floor_ms 不得低于 90ms")


def _clean_grid_candidates(
    time_ms: int,
    *,
    timing: _TimingMap,
    division: int,
    radius_ms: float,
) -> list[int]:
    """Return local half/quarter-beat and half/quarter-bar subdivisions."""
    return timing.grid_points_near(
        time_ms,
        division=division,
        radius_ms=radius_ms,
        clean_subdivisions=True,
    )


def _has_strong_sustain(note: Note, *, short_limit_ms: int) -> bool:
    """Use tail-specific evidence; onset strength alone is not sustain evidence."""
    if note.phrase or note.support_coverage >= 0.7:
        return True
    if (type(note.evidence_end) is int
            and note.evidence_end - note.start >= short_limit_ms):
        return True
    return False


def _report_template(mode: str, notes: list[Note], *, bpm: float, division: int) -> dict:
    return {
        "algorithm": "v32_release_sculptor_v1",
        "mode": mode,
        "keys": None,
        "bpm": float(bpm),
        "division": division,
        "objects_before": len(notes),
        "objects_after": len(notes),
        "attacks_before": len(notes),
        "attacks_after": len(notes),
        "attacks_moved": 0,
        "lanes_moved": 0,
        "holds_before": sum(note.hold for note in notes),
        "holds_after": sum(note.hold for note in notes),
        "ant_hold_downgrades": 0,
        "forced_short_hold_downgrades": 0,
        "strong_short_holds_preserved": 0,
        "off_grid_tail_snaps": 0,
        "tap_on_release_alignments": 0,
        "clean_grid_alignments": 0,
        "bar_subdivision_alignments": 0,
        "release_overlap_repairs": 0,
        "release_stair_groups": 0,
        "release_stair_notes": 0,
        "release_stair_rejections": 0,
        "off_grid_tail_skips": 0,
        "skipped_release_alignments": 0,
        "fln_short_holds_preserved": 0,
        "minimum_gap_ms": 0,
        "minimum_hold_ms": 0,
        "off_grid_endpoints": 0,
        "same_lane_overlaps_after": 0,
        "minimum_gap_violations_after": 0,
        "minimum_hold_violations_after": 0,
        "start_times_preserved": True,
        "object_count_preserved": True,
        "status": "unchanged" if mode == "off" else "applied",
    }


def _lane_neighbors(notes: list[Note], keys: int) -> dict[int, tuple[Note, Note | None]]:
    by_lane: dict[int, list[Note]] = defaultdict(list)
    for note in notes:
        if not 0 <= note.lane < keys:
            raise ValueError(f"{note.start}ms 轨道超出 {keys}K 范围")
        by_lane[note.lane].append(note)
    result = {}
    for lane_notes in by_lane.values():
        lane_notes.sort(key=lambda note: (note.start, note.end, note.id))
        for current, following in zip(lane_notes, lane_notes[1:]):
            if current.start == following.start:
                raise ValueError(f"{current.start}ms 同轨有重复起音，精雕不能移动起音修复")
        for index, note in enumerate(lane_notes):
            result[id(note)] = (
                note,
                lane_notes[index + 1] if index + 1 < len(lane_notes) else None,
            )
    return result


def _release_grid_end(
    note: Note,
    following_same_lane: Note | None,
    *,
    desired_end: int,
    timing: _TimingMap,
    division: int,
    gap_ms: int,
    hold_ms: int,
) -> int | None:
    ceiling = (following_same_lane.start - gap_ms
               if following_same_lane is not None else 24 * 3600 * 1000)
    minimum = note.start + hold_ms
    return timing.release_grid_end(
        desired_end=desired_end,
        minimum_end=minimum,
        maximum_end=ceiling,
        division=division,
    )


def _apply_release_stairs(
    notes: list[Note],
    *,
    timing: _TimingMap,
    division: int,
    minimum_gap_floor_ms: int,
    minimum_hold_floor_ms: int,
    report: dict,
) -> list[Note]:
    """Stagger coincident chord releases by nearby legal ticks when safe."""
    groups: dict[int, list[int]] = defaultdict(list)
    for index, note in enumerate(notes):
        if note.hold:
            groups[note.start].append(index)
    result = list(notes)
    for indices in groups.values():
        if len(indices) < 2:
            continue
        original_ends = {result[index].end for index in indices}
        if len(original_ends) != 1:
            continue
        old_end = next(iter(original_ends))
        beat_ms = timing.beat_ms(old_end)
        tick_ms = timing.tick_ms(old_end, division)
        tolerance_ms = beat_ms / 8
        old_line = timing.at(old_end)
        old_index = timing.grid_index(old_end, old_line, division)
        candidate_indices = [old_index]
        steps = max(1, math.floor(tolerance_ms / tick_ms + 1e-9))
        for delta in range(-steps, steps + 1):
            candidate_indices.append(candidate_indices[0] + delta)
        # Keep the longest same-start note as the upper release anchor and
        # distribute the remaining releases down adjacent legal grid ticks.
        ordered = sorted(indices, key=lambda i: (result[i].lane, i))
        choices = [
            timing.grid_time(index, old_line, division)
            for index in sorted(set(candidate_indices))
        ]
        choices = [value for value in choices if value <= old_end
                   and old_end - value <= tolerance_ms + 1e-9
                   and timing.is_grid_time(value, division)]
        choices = sorted(set(choices))
        if len(choices) < len(ordered):
            report["release_stair_rejections"] += 1
            continue
        proposals = list(zip(ordered, choices[-len(ordered):]))
        safe = True
        for note_index, end in proposals:
            note = result[note_index]
            note_hold_ms = max(round(timing.beat_ms(note.start) / 4), minimum_hold_floor_ms)
            same_lane = [
                other for other_index, other in enumerate(result)
                if other_index != note_index and other.lane == note.lane
            ]
            previous = max((other for other in same_lane if other.start < note.start),
                           key=lambda other: other.start, default=None)
            following = min((other for other in same_lane if other.start > note.start),
                            key=lambda other: other.start, default=None)
            if previous is not None and previous.hold:
                previous_gap = max(
                    round(timing.beat_ms(note.start) / 4), minimum_gap_floor_ms,
                )
            else:
                previous_gap = 0
            note_gap_ms = 0
            if (previous is not None and previous.hold
                    and previous.end + previous_gap > note.start):
                safe = False
                break
            if following is not None:
                note_gap_ms = max(
                    round(timing.beat_ms(following.start) / 4), minimum_gap_floor_ms,
                )
            if end - note.start < note_hold_ms or (
                    following is not None and end + note_gap_ms > following.start):
                safe = False
                break
        if not safe:
            report["release_stair_rejections"] += 1
            continue
        moved = 0
        for note_index, end in proposals:
            note = result[note_index]
            if end != note.end:
                result[note_index] = replace(note, end=end, raw="")
                moved += 1
        if moved >= 1:
            report["release_stair_groups"] += 1
            report["release_stair_notes"] += moved
    return result


def sculpt_ranked_releases(
    notes,
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    division: int,
    timing_points: list[str] | tuple[str, ...] | None = None,
    mode: str = "balanced",
    allow_fl_n: bool = False,
    minimum_gap_floor_ms: int = _MIN_GAP_FLOOR_MS,
    minimum_hold_floor_ms: int = _MIN_HOLD_FLOOR_MS,
) -> tuple[list[Note], dict]:
    """Polish LN endings while strictly preserving all onsets and note count.

    When ``timing_points`` is supplied, only original red lines are read; green
    inherited points are ignored and no TimingPoint is ever rewritten. Attacks
    must already lie on their local red-line grid. An LN tail is moved only to a
    safe point on the actual local grid; if no nearby safe point exists, its
    unchanged endpoint is retained and explicitly counted in the report.
    """
    source = _normalize_notes(notes)
    _validate_clock(
        keys=keys,
        bpm=bpm,
        offset_ms=offset_ms,
        division=division,
        mode=mode,
        allow_fl_n=allow_fl_n,
        minimum_gap_floor_ms=minimum_gap_floor_ms,
        minimum_hold_floor_ms=minimum_hold_floor_ms,
    )
    timing = _TimingMap(bpm=float(bpm), offset_ms=float(offset_ms), timing_points=timing_points)
    report_bpm = 60000.0 / timing.beat_ms(0)
    first_offset = timing.lines[0][0]
    report = _report_template(mode, source, bpm=report_bpm, division=division)
    redline_summary = [
        {
            "offset_ms": offset,
            "beat_length_ms": beat_ms,
            "bpm": 60000.0 / beat_ms,
            "meter": meter,
        }
        for offset, beat_ms, meter in timing.lines
    ]
    first_beat_ms = timing.beat_ms(0)
    first_gap_ms = max(round(first_beat_ms / 4), minimum_gap_floor_ms)
    first_hold_ms = max(round(first_beat_ms / 4), minimum_hold_floor_ms)
    report.update({
        "keys": keys,
        "offset_ms": first_offset if timing.source == "timing_points" else float(offset_ms),
        "timing_source": timing.source,
        "timing_redline_count": len(timing.lines),
        "timing_redlines": redline_summary,
        "tap_on_release_tolerance_ms": round(first_beat_ms / 8, 3),
        "short_hold_limit_ms": max(round(first_beat_ms / 4), 95),
        "minimum_gap_ms": first_gap_ms,
        "minimum_hold_ms": first_hold_ms,
        "minimum_gap_by_redline": {
            str(offset): max(round(beat_ms / 4), minimum_gap_floor_ms)
            for offset, beat_ms, _meter in timing.lines
        },
        "minimum_hold_by_redline": {
            str(offset): max(round(beat_ms / 4), minimum_hold_floor_ms)
            for offset, beat_ms, _meter in timing.lines
        },
        "fln_mode": allow_fl_n,
    })

    if mode == "off":
        report["off_grid_endpoints"] = sum(
            not timing.is_grid_time(time_ms, division)
            for note in source
            for time_ms in ([note.start, note.end] if note.hold else [note.start])
        )
        report["off_grid_tail_skips"] = sum(
            note.hold and not timing.is_grid_time(note.end, division) for note in source
        )
        report["status"] = "disabled"
        return list(source), report

    for note in source:
        if not 0 <= note.lane < keys:
            raise ValueError(f"{note.start}ms 轨道超出 {keys}K 范围")
        if not timing.is_grid_time(note.start, division):
            raise ValueError(f"{note.start}ms 起音未落在 division={division} 网格上")
    neighbors = _lane_neighbors(source, keys)

    result = list(source)
    for index, note in enumerate(source):
        if not note.hold:
            continue
        duration = note.end - note.start
        note_beat_ms = timing.beat_ms(note.start)
        short_limit_ms = max(round(note_beat_ms / 4), 95)
        hold_ms = max(round(note_beat_ms / 4), minimum_hold_floor_ms)
        if allow_fl_n and duration < short_limit_ms:
            report["fln_short_holds_preserved"] += 1
            continue
        if duration < short_limit_ms and not allow_fl_n:
            strong_tail = _has_strong_sustain(note, short_limit_ms=short_limit_ms)
            if strong_tail and duration >= hold_ms:
                report["strong_short_holds_preserved"] = report.get(
                    "strong_short_holds_preserved", 0,
                ) + 1
            elif not strong_tail:
                result[index] = replace(note, end=note.start, raw="")
                report["ant_hold_downgrades"] += 1
                continue
        note = result[index]
        if note.end - note.start < hold_ms and not allow_fl_n:
            result[index] = replace(note, end=note.start, raw="")
            report["forced_short_hold_downgrades"] += 1

    def is_short_fln(note: Note) -> bool:
        return (allow_fl_n and note.hold
                and note.end - note.start < max(round(timing.beat_ms(note.start) / 4), 95))

    # Resolve same-lane overhangs first so tap-on-release candidates cannot
    # consume space reserved for the following object on that lane.
    lane_rows: dict[int, list[int]] = defaultdict(list)
    for index, note in enumerate(result):
        lane_rows[note.lane].append(index)
    for indices in lane_rows.values():
        indices.sort(key=lambda index: (result[index].start, index))
        for position, note_index in enumerate(indices):
            note = result[note_index]
            if not note.hold:
                continue
            following = result[indices[position + 1]] if position + 1 < len(indices) else None
            gap_ms = (max(round(timing.beat_ms(following.start) / 4), minimum_gap_floor_ms)
                      if following is not None else minimum_gap_floor_ms)
            hold_ms = max(round(timing.beat_ms(note.start) / 4), minimum_hold_floor_ms)
            if following is None or note.end + gap_ms <= following.start:
                continue
            was_off_grid = not timing.is_grid_time(note.end, division)
            safe_end = _release_grid_end(
                note,
                following,
                desired_end=note.end,
                timing=timing,
                division=division,
                gap_ms=gap_ms,
                hold_ms=hold_ms,
            )
            if safe_end is None:
                result[note_index] = replace(note, end=note.start, raw="")
                report["forced_short_hold_downgrades"] += 1
            else:
                result[note_index] = replace(note, end=safe_end, raw="")
                if safe_end != note.end:
                    report["release_overlap_repairs"] += 1
                    if was_off_grid:
                        report["off_grid_tail_snaps"] += 1
                    if timing.is_bar_subdivision(safe_end, division):
                        report["bar_subdivision_alignments"] += 1

    # Off-grid tails may occur at a variable-redline boundary. Snap them only
    # when an actual local grid point is close and fits both LN guards.
    for note_index, note in enumerate(list(result)):
        if not note.hold or is_short_fln(note) or timing.is_grid_time(note.end, division):
            continue
        following = neighbors.get(id(source[note_index]), (None, None))[1]
        gap_ms = (max(round(timing.beat_ms(following.start) / 4), minimum_gap_floor_ms)
                  if following is not None else minimum_gap_floor_ms)
        hold_ms = max(round(timing.beat_ms(note.start) / 4), minimum_hold_floor_ms)
        cap = following.start - gap_ms if following is not None else 24 * 3600 * 1000
        tolerance_ms = timing.beat_ms(note.end) / 8
        safe_points = [
            point for point in timing.grid_points_near(
                note.end, division=division, radius_ms=tolerance_ms,
            )
            if note.start + hold_ms <= point <= cap
        ]
        if safe_points:
            snapped = min(safe_points, key=lambda point: (abs(point - note.end), point))
            result[note_index] = replace(note, end=snapped, raw="")
            report["off_grid_tail_snaps"] += 1
            if timing.is_bar_subdivision(snapped, division):
                report["bar_subdivision_alignments"] += 1

    # Follow another lane's next attack when the old tail is already close;
    # otherwise align a nearby tail to a clean half/quarter-beat subdivision.
    attacks_by_time = sorted((note.start, note.lane, index) for index, note in enumerate(result))
    for note_index, note in enumerate(list(result)):
        if not note.hold or is_short_fln(note):
            continue
        following = neighbors.get(id(source[note_index]), (None, None))[1]
        beat_ms = timing.beat_ms(note.end)
        tolerance_ms = beat_ms / 8
        hold_ms = max(round(timing.beat_ms(note.start) / 4), minimum_hold_floor_ms)
        gap_ms = (max(round(timing.beat_ms(following.start) / 4), minimum_gap_floor_ms)
                  if following is not None else minimum_gap_floor_ms)
        cap = following.start - gap_ms if following is not None else 24 * 3600 * 1000
        candidates = [
            (abs(start - note.end), start, target_index)
            for start, lane, target_index in attacks_by_time
            if lane != note.lane and start > note.start
            and abs(start - note.end) <= tolerance_ms + 1e-9
            and note.start + hold_ms <= start <= cap
        ]
        chosen = None
        if candidates:
            _, target, _ = min(candidates)
            chosen = target
        else:
            coarse = [
                value for value in _clean_grid_candidates(
                    note.end,
                    timing=timing,
                    division=division,
                    radius_ms=tolerance_ms,
                )
                if note.start + hold_ms <= value <= cap
                and abs(value - note.end) <= tolerance_ms + 1e-9
            ]
            if coarse:
                chosen = coarse[0]

        if chosen is not None and chosen != note.end:
            result[note_index] = replace(note, end=chosen, raw="")
            if timing.is_bar_subdivision(chosen, division):
                report["bar_subdivision_alignments"] += 1
            if candidates:
                report["tap_on_release_alignments"] += 1
            else:
                report["clean_grid_alignments"] += 1

    if mode == "release_focus":
        result = _apply_release_stairs(
            result,
            timing=timing,
            division=division,
            minimum_gap_floor_ms=minimum_gap_floor_ms,
            minimum_hold_floor_ms=minimum_hold_floor_ms,
            report=report,
        )

    report["objects_after"] = len(result)
    report["attacks_after"] = len(result)
    report["holds_after"] = sum(note.hold for note in result)
    report["attacks_moved"] = sum(
        before.start != after.start for before, after in zip(source, result)
    )
    report["lanes_moved"] = sum(
        before.lane != after.lane for before, after in zip(source, result)
    )
    report["off_grid_endpoints"] = sum(
        not timing.is_grid_time(time, division)
        for note in result
        for time in ([note.start, note.end] if note.hold else [note.start])
    )
    report["same_lane_overlaps_after"] = _same_lane_overlap_count(result)
    report["minimum_gap_violations_after"] = _minimum_gap_violations(
        result, timing=timing, minimum_gap_floor_ms=minimum_gap_floor_ms,
    )
    report["minimum_hold_violations_after"] = 0 if allow_fl_n else sum(
        note.hold and note.end - note.start < max(
            round(timing.beat_ms(note.start) / 4), minimum_hold_floor_ms,
        ) for note in result
    )
    report["start_times_preserved"] = all(
        before.start == after.start for before, after in zip(source, result)
    )
    report["object_count_preserved"] = len(source) == len(result)
    report["off_grid_tail_skips"] = sum(
        note.hold and not timing.is_grid_time(note.end, division)
        for note in result
    )
    report["status"] = "applied" if any((
        report["ant_hold_downgrades"], report["forced_short_hold_downgrades"],
        report["off_grid_tail_snaps"], report["tap_on_release_alignments"],
        report["clean_grid_alignments"], report["release_overlap_repairs"],
        report["release_stair_groups"],
    )) else "unchanged_no_safe_improvement"
    return result, report


def _same_lane_overlap_count(notes: list[Note]) -> int:
    by_lane: dict[int, list[Note]] = defaultdict(list)
    for note in notes:
        by_lane[note.lane].append(note)
    count = 0
    for rows in by_lane.values():
        rows.sort(key=lambda note: (note.start, note.end))
        previous = None
        for note in rows:
            if previous is not None and (note.start == previous.start or previous.end > note.start):
                count += 1
            if previous is None or note.end >= previous.end:
                previous = note
    return count


def _minimum_gap_violations(
    notes: list[Note], *, timing: _TimingMap, minimum_gap_floor_ms: int,
) -> int:
    by_lane: dict[int, list[Note]] = defaultdict(list)
    for note in notes:
        by_lane[note.lane].append(note)
    violations = 0
    for rows in by_lane.values():
        rows.sort(key=lambda note: (note.start, note.end))
        for note, following in zip(rows, rows[1:]):
            gap_ms = max(
                round(timing.beat_ms(following.start) / 4), minimum_gap_floor_ms,
            )
            if note.hold and note.end + gap_ms > following.start:
                violations += 1
    return violations
