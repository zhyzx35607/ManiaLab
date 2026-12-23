"""Conservative sculptural post-processing for generated V32/Torosu charts."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import math

from ..domain import Note, validate
from .common import _hand_partition

def sculpt_v32_chart(
    notes: list[Note],
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    division: int = 12,
    structure_report: dict | None = None,
    stems=None,
    audio=None,
    sample_rate: int = 22050,
    timing_points=(),
    preserve_fln: bool = False,
) -> tuple[list[Note], dict]:
    """Post-process an existing V32/Torosu chart: eliminate rapid minijacks & optionally extend choppy 0.5b holds."""
    del structure_report, stems, audio, sample_rate
    left_set, right_set, _ = _hand_partition(keys)
    hand_width = len(left_set)
    result = sorted(list(notes), key=lambda n: (n.start, n.lane))
    if not result:
        return result, {
            "algorithm": "v32_sculptural_composer_v1",
            "mode": "sculptural_composer",
            "status": "empty_passthrough",
            "objects_before": 0,
            "objects_after": 0,
            "minijack_repairs": 0,
            "legato_extensions": 0,
        }

    beat_ms = 60000.0 / float(bpm)
    for line in timing_points or ():
        if isinstance(line, str):
            f = line.split(",")
            if len(f) >= 7 and f[6].strip() == "1":
                try:
                    bm = float(f[1])
                    if bm > 0 and math.isfinite(bm):
                        beat_ms = bm
                        break
                except ValueError:
                    pass
    work_beat_ms = beat_ms * 0.5 if beat_ms > 630.0 else beat_ms  # double-time ballad check
    min_ioi_ms = round(0.47 * work_beat_ms)
    min_gap_ms = max(75, round(0.24 * work_beat_ms))

    # 1) Eliminate rapid same-lane minijacks (< 0.48 * work_beat_ms) by shifting the second attack
    minijack_repairs = 0
    for idx in range(len(result)):
        cur = result[idx]
        same_lane_prev = max(
            (n.start for j, n in enumerate(result) if j != idx and n.lane == cur.lane and n.start <= cur.start),
            default=-100_000,
        )
        same_lane_prev_end = max(
            (n.end for j, n in enumerate(result) if j != idx and n.lane == cur.lane and n.start < cur.start),
            default=-100_000,
        )
        if cur.start - same_lane_prev >= min_ioi_ms and cur.start - same_lane_prev_end >= min_gap_ms:
            continue

        lh_tot = sum(n.lane in left_set for n in result)
        rh_tot = sum(n.lane in right_set for n in result)
        cands = sorted(
            (l for l in range(keys) if l != cur.lane),
            key=lambda l: (
                abs(l - cur.lane) + (0.6 if ((l in right_set and rh_tot > lh_tot) or (l in left_set and lh_tot > rh_tot)) else 0.0),
                l,
            ),
        )
        for target_lane in cands:
            conflict = False
            for j, other in enumerate(result):
                if j == idx or other.lane != target_lane:
                    continue
                if not (cur.end <= other.start or cur.start >= other.end):
                    conflict = True
                    break
                if abs(other.start - cur.start) < min_ioi_ms:
                    conflict = True
                    break
                if other.end <= cur.start and (cur.start - other.end) < min_gap_ms:
                    conflict = True
                    break
                if cur.end <= other.start and (other.start - cur.end) < min_gap_ms:
                    conflict = True
                    break
            if conflict:
                continue
            # Check hand capacity at cur.start
            act = {other.lane for j, other in enumerate(result) if j != idx and (other.start == cur.start or (other.hold and other.start <= cur.start < other.end))} | {target_lane}
            if len(act & left_set) > hand_width or len(act & right_set) > hand_width:
                continue
            result[idx] = replace(cur, lane=target_lane, raw="")
            minijack_repairs += 1
            break

    # 2) On moderate-density/ballad charts, extend choppy <0.85b holds onto next clean onset (~1.0-1.5b)
    dur_s = max(1.0, (result[-1].end - result[0].start) / 1000.0)
    avg_nps = len(result) / dur_s
    legato_extensions = 0
    if not preserve_fln and work_beat_ms <= 550.0 and avg_nps < 14.0:
        onset_times = sorted({n.start for n in result})
        by_lane: dict[int, list[int]] = defaultdict(list)
        for i, n in enumerate(result):
            by_lane[n.lane].append(i)
        ballad_gap = max(min_gap_ms, round(0.47 * work_beat_ms))
        for i, n in enumerate(tuple(result)):
            if not n.hold:
                continue
            dur_b = (n.end - n.start) / work_beat_ms
            if dur_b >= 0.85:
                continue
            next_same_start = min(
                (result[j].start for j in by_lane[n.lane] if j != i and result[j].start > n.start),
                default=10**9,
            )
            max_end = min(next_same_start - ballad_gap, n.start + round(1.55 * work_beat_ms))
            targets = [t for t in onset_times if n.start + round(0.95 * work_beat_ms) <= t <= max_end]
            if not targets:
                continue
            new_end = targets[0]
            if new_end > n.end:
                result[i] = replace(n, end=new_end, raw="")
                legato_extensions += 1

    result = sorted(result, key=lambda n: (n.start, n.lane))
    val = validate(result, keys)
    report = {
        "algorithm": "v32_sculptural_composer_v1",
        "mode": "sculptural_composer",
        "status": "applied" if (minijack_repairs or legato_extensions) else "surgical_passthrough",
        "objects_before": len(notes),
        "objects_after": len(result),
        "attacks_preserved": True,
        "lanes_reassigned": minijack_repairs,
        "minijack_repairs": minijack_repairs,
        "legato_extensions": legato_extensions,
        "release_handover": {
            "lane_handover_repairs": minijack_repairs,
            "shortened_lns": 0,
            "release_alignments": legato_extensions,
            "timing_handover_repairs": 0,
            "timing_handover_details": [],
            "unresolved_ln_collisions": 0,
        },
        "final_validation": {
            "valid": val["valid"],
            "same_lane_overlaps": val["issue_count"],
            "objects": val["notes"],
            "ln": val["ln"],
        },
    }
    return result, report

