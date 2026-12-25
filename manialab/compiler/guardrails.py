"""Physical & ergonomic hard guardrails plus chart evaluation for LLM Critic."""
from __future__ import annotations

from collections import defaultdict
import math

from ..domain import Note, validate
from ..mania_schema import hand_partition
from ..v32_difficulty import measure_osu_chart


def _snap_ms(value_ms: float, *, offset_ms: float, grid_ms: float) -> int:
    if grid_ms <= 0:
        return max(0, int(round(value_ms)))
    steps = round((value_ms - offset_ms) / grid_ms)
    return max(0, int(round(offset_ms + steps * grid_ms)))


def enforce_guardrails(
    notes: list[Note],
    *,
    keys: int,
    bpm: float,
    offset_ms: float = 0.0,
    meter: int = 4,
    division: int = 4,
    max_simultaneous_holds: int = 4,
    max_holds_per_hand: int = 3,
    min_ln_ms: float | None = None,
) -> tuple[list[Note], dict]:
    """Guarantee grid-aligned, collision-free, ergonomically playable mania charts."""
    del meter
    beat_ms = 60000.0 / max(10.0, float(bpm))
    grid_ms = beat_ms / max(1, int(division))
    min_release_gap = max(45, int(round(grid_ms * 0.6)))
    min_ln = int(round(min_ln_ms if min_ln_ms is not None else max(90.0, grid_ms * 0.9)))
    max_total = max(1, min(int(max_simultaneous_holds), keys - 1))
    max_hand = max(1, int(max_holds_per_hand))
    left_lanes, right_lanes, center_lane = hand_partition(keys)

    stats = {
        "input_objects": len(notes),
        "deduped_or_relocated": 0,
        "trimmed_overlaps": 0,
        "downgraded_short_lns": 0,
        "released_for_hand_cap": 0,
        "output_objects": 0,
    }

    # 1. Quantize to strict grid & clamp lane bounds.
    quantized: list[Note] = []
    for n in notes:
        lane = max(0, min(keys - 1, int(n.lane)))
        start = _snap_ms(float(n.start), offset_ms=offset_ms, grid_ms=grid_ms)
        if int(n.end) > int(n.start):
            end = _snap_ms(float(n.end), offset_ms=offset_ms, grid_ms=grid_ms)
            if end - start < min_ln:
                end = start
                stats["downgraded_short_lns"] += 1
        else:
            end = start
        quantized.append(Note(start=start, end=end, lane=lane, strength=n.strength, source=n.source, id=n.id, raw="", voice=n.voice))

    # 2. Deduplicate same (start, lane) collisions by preferring longest duration or safe relocate.
    quantized.sort(key=lambda item: (item.start, -(item.end - item.start), item.lane))
    occupied_starts: dict[int, set[int]] = defaultdict(set)
    deduped: list[Note] = []
    for n in quantized:
        lane = n.lane
        if lane in occupied_starts[n.start]:
            stats["deduped_or_relocated"] += 1
            free_lanes = sorted(
                (l for l in range(keys) if l not in occupied_starts[n.start]),
                key=lambda l: (abs(l - lane), l),
            )
            if not free_lanes:
                continue
            lane = free_lanes[0]
        occupied_starts[n.start].add(lane)
        deduped.append(Note(start=n.start, end=n.end, lane=lane, strength=n.strength, source=n.source, id=n.id, raw="", voice=n.voice))

    # 3. Enforce zero same-lane overlap & minimum release gap.
    per_lane: dict[int, list[Note]] = defaultdict(list)
    for n in deduped:
        per_lane[n.lane].append(n)
    lane_clean: list[Note] = []
    for lane, items in per_lane.items():
        items.sort(key=lambda item: (item.start, item.end))
        for idx, curr in enumerate(items):
            end = curr.end
            if idx + 1 < len(items) and end > curr.start:
                nxt_start = items[idx + 1].start
                limit = nxt_start - min_release_gap
                if end > limit:
                    new_end = _snap_ms(limit, offset_ms=offset_ms, grid_ms=grid_ms)
                    if new_end > limit:
                        new_end = max(curr.start, int(round(new_end - grid_ms)))
                    if new_end - curr.start < min_ln:
                        end = curr.start
                        stats["downgraded_short_lns"] += 1
                    else:
                        end = new_end
                    stats["trimmed_overlaps"] += 1
            lane_clean.append(Note(start=curr.start, end=end, lane=lane, strength=curr.strength, source=curr.source, id=curr.id, raw="", voice=curr.voice))

    # 4. Enforce global & per-hand simultaneous LN caps by early-releasing earliest holds.
    lane_clean.sort(key=lambda item: (item.start, item.lane))
    active_holds: list[int] = []  # indices into lane_clean
    for idx, curr in enumerate(lane_clean):
        active_holds = [h for h in active_holds if lane_clean[h].end > curr.start]
        if curr.end <= curr.start:
            continue

        def _hand_count(hand_set: set[int]) -> int:
            return sum(1 for h in active_holds if lane_clean[h].lane in hand_set)

        def _release_candidate(candidates: list[int]) -> None:
            nonlocal active_holds
            if not candidates:
                return
            victim = min(candidates, key=lambda h: (lane_clean[h].start, lane_clean[h].lane))
            vn = lane_clean[victim]
            cut = max(vn.start, curr.start - min_release_gap)
            snapped = _snap_ms(cut, offset_ms=offset_ms, grid_ms=grid_ms)
            if snapped > cut:
                snapped = max(vn.start, int(round(snapped - grid_ms)))
            new_end = snapped if snapped - vn.start >= min_ln else vn.start
            lane_clean[victim] = Note(start=vn.start, end=new_end, lane=vn.lane, strength=vn.strength, source=vn.source, id=vn.id, raw="", voice=vn.voice)
            active_holds.remove(victim)
            stats["released_for_hand_cap"] += 1

        while len(active_holds) >= max_total:
            _release_candidate(list(active_holds))
        if curr.lane in left_lanes:
            while _hand_count(left_lanes) >= max_hand:
                _release_candidate([h for h in active_holds if lane_clean[h].lane in left_lanes])
        elif curr.lane in right_lanes:
            while _hand_count(right_lanes) >= max_hand:
                _release_candidate([h for h in active_holds if lane_clean[h].lane in right_lanes])
        elif center_lane is not None and curr.lane == center_lane:
            pass
        active_holds.append(idx)

    # Final safety sort & strict validation assertion.
    lane_clean.sort(key=lambda item: (item.start, item.lane, item.end))
    check = validate(lane_clean, keys)
    if not check["valid"]:
        raise ValueError("编舞编译器护栏未通过结构校验：" + "; ".join(check["issues"][:3]))
    stats["output_objects"] = len(lane_clean)
    return lane_clean, stats


def evaluate_compiled_chart(
    notes: list[Note],
    *,
    osu_text: str,
    keys: int,
    bpm: float,
    offset_ms: float = 0.0,
    sections: list[dict] | tuple[dict, ...] = (),
) -> dict:
    """Compute objective difficulty, hand-load, contrast & ergonomic metrics."""
    del bpm, offset_ms
    total = len(notes)
    if total == 0:
        return {
            "stars": 0.0,
            "total_notes": 0,
            "hold_count": 0,
            "ln_ratio": 0.0,
            "avg_nps": 0.0,
            "peak_nps": 0.0,
            "left_hand_ratio": 0.0,
            "right_hand_ratio": 0.0,
            "center_ratio": 0.0,
            "max_simultaneous_holds": 0,
            "max_chord_size": 0,
            "short_jack_count": 0,
            "section_nps": [],
            "section_nps_contrast": 0.0,
        }

    try:
        measured = measure_osu_chart(osu_text)
        stars = float(measured["stars"])
    except Exception:
        stars = 0.0

    holds = sum(1 for n in notes if n.end > n.start)
    span_s = max(1.0, (notes[-1].end - notes[0].start) / 1000.0)
    left_lanes, right_lanes, center_lane = hand_partition(keys)
    left_cnt = sum(1 for n in notes if n.lane in left_lanes)
    right_cnt = sum(1 for n in notes if n.lane in right_lanes)
    center_cnt = sum(1 for n in notes if center_lane is not None and n.lane == center_lane)

    # Peak 1s NPS and chord size.
    starts_by_ms: dict[int, int] = defaultdict(int)
    by_sec: dict[int, int] = defaultdict(int)
    last_lane_start: dict[int, int] = {}
    short_jacks = 0
    for n in notes:
        starts_by_ms[n.start] += 1
        by_sec[n.start // 1000] += 1
        prev = last_lane_start.get(n.lane)
        if prev is not None and 0 < n.start - prev < 120:
            short_jacks += 1
        last_lane_start[n.lane] = n.start

    # Sweep-line max simultaneous holds.
    events = []
    for n in notes:
        if n.end > n.start:
            events.append((n.start, 1))
            events.append((n.end, -1))
    events.sort(key=lambda e: (e[0], e[1]))
    curr_h = 0
    max_h = 0
    for _, delta in events:
        curr_h += delta
        if curr_h > max_h:
            max_h = curr_h

    section_nps = []
    for sec in sections:
        s_ms = float(sec.get("start_ms", 0.0))
        e_ms = float(sec.get("end_ms", s_ms + 1000.0))
        dur = max(0.5, (e_ms - s_ms) / 1000.0)
        cnt = sum(1 for n in notes if s_ms <= n.start < e_ms)
        section_nps.append({
            "section_id": sec.get("section_id", ""),
            "role": sec.get("role", ""),
            "nps": round(cnt / dur, 2),
        })
    nps_vals = [item["nps"] for item in section_nps]
    contrast = round(max(nps_vals) - min(nps_vals), 2) if len(nps_vals) >= 2 else 0.0

    return {
        "stars": round(stars, 3),
        "total_notes": total,
        "hold_count": holds,
        "ln_ratio": round(holds / total, 4),
        "avg_nps": round(total / span_s, 2),
        "peak_nps": round(float(max(by_sec.values(), default=0)), 2),
        "left_hand_ratio": round(left_cnt / total, 3),
        "right_hand_ratio": round(right_cnt / total, 3),
        "center_ratio": round(center_cnt / total, 3),
        "max_simultaneous_holds": max_h,
        "max_chord_size": max(starts_by_ms.values(), default=0),
        "short_jack_count": short_jacks,
        "section_nps": section_nps,
        "section_nps_contrast": contrast,
    }
