"""Conservatively spread same-hand adjacent-key chords.

The pill counter mirrors Torosu's default 6K--10K layouts: a row is a pill row
when any adjacent keys belonging to the same hand start at the same time.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from math import inf
from typing import Iterable


_HAND_LANES = {
    6: (tuple(range(0, 3)), tuple(range(3, 6))),
    7: (tuple(range(0, 3)), tuple(range(4, 7))),  # lane 4 is the either-hand thumb
    8: (tuple(range(0, 4)), tuple(range(4, 8))),
    9: (tuple(range(0, 4)), tuple(range(5, 9))),  # center thumb is lane 5
    10: (tuple(range(0, 5)), tuple(range(5, 10))),
}
_MIN_SAFE_ONSET_GAP_MS = 125


def _pill_pairs(notes: Iterable, keys: int) -> int:
    rows: dict[int, set[int]] = defaultdict(set)
    for note in notes:
        rows[int(note.start)].add(int(note.lane))
    pairs = 0
    for lanes in rows.values():
        pairs += sum(
            lane + 1 in lanes
            for group in _HAND_LANES[keys]
            for lane in group[:-1]
            if lane in lanes
        )
    return pairs


def _pill_rows(notes: Iterable, keys: int) -> int:
    rows: dict[int, set[int]] = defaultdict(set)
    for note in notes:
        rows[int(note.start)].add(int(note.lane))
    return sum(
        any(lane in lanes and lane + 1 in lanes for group in _HAND_LANES[keys]
            for lane in group[:-1])
        for lanes in rows.values()
    )


def _lane_conflict_free(notes: Iterable, keys: int) -> bool:
    per_lane: list[list[tuple[int, int]]] = [[] for _ in range(keys)]
    for note in notes:
        lane = int(note.lane)
        if not 0 <= lane < keys:
            return False
        start, end = int(note.start), int(note.end)
        if start < 0 or end < start:
            return False
        per_lane[lane].append((start, end))
    for lane_notes in per_lane:
        lane_notes.sort()
        previous_start = None
        busy_until = -1
        for start, end in lane_notes:
            if start == previous_start or busy_until > start:
                return False
            previous_start = start
            busy_until = max(busy_until, end)
    return True


def _minimum_start_gap(notes: Iterable, lane: int) -> float:
    starts = sorted(int(note.start) for note in notes if int(note.lane) == lane)
    return min((right - left for left, right in zip(starts, starts[1:])), default=inf)


def _destination_is_safe(notes: list, source_index: int, target_lane: int, keys: int) -> tuple[bool, str | None]:
    source = notes[source_index]
    old_gap = _minimum_start_gap(notes, target_lane)
    try:
        moved = replace(source, lane=target_lane)
    except TypeError:
        return False, "unsupported_note_type"
    candidate = list(notes)
    candidate[source_index] = moved
    if not _lane_conflict_free(candidate, keys):
        return False, "lane_conflict_or_active_ln"
    new_gap = _minimum_start_gap(candidate, target_lane)
    if new_gap < _MIN_SAFE_ONSET_GAP_MS or (old_gap != inf and new_gap < old_gap):
        return False, "minijack_gap_worsened"
    return True, None


def _hand_balance(lanes: set[int], keys: int) -> int:
    left, right = _HAND_LANES[keys]
    left_count = sum(lane in lanes for lane in left)
    right_count = sum(lane in lanes for lane in right)
    return abs(left_count - right_count)


def _report(mode: str, notes: list, keys: int, *, moved: int = 0,
            rejected_minijack: int = 0, rejected_conflict: int = 0) -> dict:
    return {
        "mode": mode,
        "pill_before": _pill_rows(notes, keys),
        "pill_after": _pill_rows(notes, keys),
        "pill_pairs_before": _pill_pairs(notes, keys),
        "pill_pairs_after": _pill_pairs(notes, keys),
        "notes_moved": moved,
        "pill_reduction": 0,
        "rejected_minijack_risk": rejected_minijack,
        "rejected_lane_conflict": rejected_conflict,
    }


def reduce_capsules(notes: Iterable, keycount: int, mode: str = "moderate") -> tuple[list, dict]:
    """Reduce same-hand adjacent-key chords without changing note identity or time.

    Notes must be ``manialab.domain.Note``-compatible objects. ``off`` returns a
    shallow list copy. The two active modes only move a note when doing so
    strictly reduces adjacent same-hand pairs on that row, yields a legal chart,
    and does not shorten the destination lane's minimum inter-onset gap.
    """
    if type(keycount) is not int or keycount not in _HAND_LANES:
        raise ValueError("减胶囊只支持 6K–10K")
    if mode not in {"off", "moderate", "strong"}:
        raise ValueError("减胶囊模式必须为 off、moderate 或 strong")
    result = list(notes)
    if not _lane_conflict_free(result, keycount):
        report = _report(mode, result, keycount)
        report["status"] = "input_chart_invalid"
        report["pill_before"] = _pill_rows(result, keycount)
        report["pill_after"] = report["pill_before"]
        report["pill_pairs_before"] = _pill_pairs(result, keycount)
        report["pill_pairs_after"] = report["pill_pairs_before"]
        return result, report

    pills_before = _pill_rows(result, keycount)
    pairs_before = _pill_pairs(result, keycount)
    report = _report(mode, result, keycount)
    report.update({
        "pill_before": pills_before,
        "pill_after": pills_before,
        "pill_pairs_before": pairs_before,
        "pill_pairs_after": pairs_before,
    })
    if mode == "off" or not result:
        return result, report

    rejected_minijack = 0
    rejected_conflict = 0
    moved_count = 0
    rows: dict[int, list[int]] = defaultdict(list)
    for index, note in enumerate(result):
        rows[int(note.start)].append(index)

    for start in sorted(rows):
        row_indices = rows[start]
        initial_pairs = _pill_pairs((result[i] for i in row_indices), keycount)
        if initial_pairs == 0:
            continue
        # Moderate fixes the easy, obvious shapes. Strong continues until no
        # safe strictly-improving lane assignment remains on the row.
        move_limit = max(1, min(2, initial_pairs)) if mode == "moderate" else initial_pairs
        row_moves = 0
        while row_moves < move_limit:
            row_notes = [result[i] for i in row_indices]
            before_pairs = _pill_pairs(row_notes, keycount)
            if before_pairs == 0:
                break
            occupied = {int(note.lane) for note in row_notes}
            candidates = []
            for index in row_indices:
                note = result[index]
                lane = int(note.lane)
                participates = any(
                    (lane - 1 in group and lane - 1 in occupied)
                    or (lane + 1 in group and lane + 1 in occupied)
                    for group in _HAND_LANES[keycount]
                )
                if not participates:
                    continue
                # Preserve the sustaining lane wherever a tap can be moved.
                note_kind_rank = 0 if not bool(note.hold) else 1
                for target in range(keycount):
                    if target in occupied:
                        continue
                    safe, reason = _destination_is_safe(result, index, target, keycount)
                    if not safe:
                        if reason == "minijack_gap_worsened":
                            rejected_minijack += 1
                        else:
                            rejected_conflict += 1
                        continue
                    candidate = list(result)
                    candidate[index] = replace(note, lane=target)
                    after_row = [candidate[i] for i in row_indices]
                    after_pairs = _pill_pairs(after_row, keycount)
                    if after_pairs >= before_pairs:
                        continue
                    after_lanes = {int(item.lane) for item in after_row}
                    # Prefer eliminating the last pill row, then lowering the
                    # number of adjacent pairs, balancing hands, and mirroring.
                    row_still_pill = _pill_rows(after_row, keycount)
                    mirror_distance = abs(target - (keycount - 1 - lane))
                    score = (
                        row_still_pill,
                        after_pairs,
                        _hand_balance(after_lanes, keycount),
                        note_kind_rank,
                        mirror_distance,
                        target,
                        index,
                    )
                    candidates.append((score, candidate))
            if not candidates:
                break
            _, result = min(candidates, key=lambda item: item[0])
            row_moves += 1
            moved_count += 1

    report.update({
        "pill_after": _pill_rows(result, keycount),
        "pill_pairs_after": _pill_pairs(result, keycount),
        "notes_moved": moved_count,
        "pill_reduction": pills_before - _pill_rows(result, keycount),
        "rejected_minijack_risk": rejected_minijack,
        "rejected_lane_conflict": rejected_conflict,
        "status": "applied" if moved_count else "unchanged_no_safe_improvement",
    })
    return result, report
