"""Non-destructive surgical post-editor for flagship Mapperatorinator V32 charts.

Preserves 90%+ of V32's human-grade lane patterns and polyphonic hold/tap
independence while applying localized micro-design edits under strict safety
floor invariants (preventing density cliffs, lane hoarding, or jack floods).
"""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import time

from ..domain import Note, export_osu
from ..mania_schema import hand_partition
from ..timing import snap_musical_ms
from .guardrails import enforce_guardrails, evaluate_compiled_chart


def _snap_endpoint(
    value_ms: float,
    *,
    bpm: float,
    offset_ms: float,
    grid_ms: float,
    musical_grid: bool,
    quarter_bias_ms: float = 0.0,
) -> float:
    if musical_grid:
        return float(snap_musical_ms(value_ms, bpm, offset_ms, quarter_bias_ms=quarter_bias_ms))
    return float(offset_ms + round((value_ms - offset_ms) / grid_ms) * grid_ms)


def _snap_floor_endpoint(value_ms: float, *, bpm: float, offset_ms: float, grid_ms: float, musical_grid: bool) -> float:
    if not musical_grid:
        return float(offset_ms + math.floor((value_ms - offset_ms) / grid_ms) * grid_ms)
    from ..timing import MUSICAL_BEAT_FRACTIONS

    beat_ms = 60000.0 / max(10.0, float(bpm))
    beats = (value_ms - offset_ms) / beat_ms
    base = math.floor(beats)
    best = 0.0
    for b in (base - 1, base, base + 1):
        for frac in MUSICAL_BEAT_FRACTIONS:
            cand = offset_ms + (b + frac) * beat_ms
            if cand <= value_ms + 0.5 and cand >= best:
                best = cand
    return float(max(0, int(round(best))))


def density_profile_10(notes: list[Note], duration_ms: float | None = None) -> list[int]:
    """Return 10-bin chronological note counts across the song span."""
    if not notes:
        return [0] * 10
    span_end = float(duration_ms if (duration_ms and duration_ms > 0) else max(n.end for n in notes))
    span_start = min(0.0, float(min(n.start for n in notes)))
    span = max(1.0, span_end - span_start)
    bins = [0] * 10
    for n in notes:
        idx = int(max(0.0, min(9.999, ((n.start - span_start) / span) * 10.0)))
        bins[idx] += 1
    return bins


def _retained_note_ratio(base_notes: list[Note], edited_notes: list[Note]) -> float:
    if not base_notes:
        return 1.0
    base_keys = {(n.start, n.lane, n.end) for n in base_notes}
    edited_keys = {(n.start, n.lane, n.end) for n in edited_notes}
    kept = len(base_keys & edited_keys)
    return round(kept / max(1, len(base_keys)), 4)


def validate_surgical_floor(
    base_metrics: dict,
    candidate_metrics: dict,
    base_bins: list[int],
    candidate_bins: list[int],
    *,
    star_tier: str = "mid_narrative",
    allow_outro_cliff: bool = False,
) -> tuple[bool, str]:
    """Verify a localized edit does not degrade density continuity or playability."""
    base_total = int(base_metrics.get("total_notes") or 0)
    cand_total = int(candidate_metrics.get("total_notes") or 0)
    if base_total == 0:
        return True, ""
    if abs(cand_total - base_total) / float(base_total) > 0.28:
        return False, f"total_notes_drift ({base_total}->{cand_total})"

    for idx, (b_val, c_val) in enumerate(zip(base_bins, candidate_bins)):
        if allow_outro_cliff and idx == 9:
            continue
        if b_val >= 8 and c_val < b_val * 0.65:
            return False, f"density_cliff_bin_{idx} ({b_val}->{c_val})"

    base_max_share = float(base_metrics.get("max_lane_share") or 0.0)
    cand_max_share = float(candidate_metrics.get("max_lane_share") or 0.0)
    share_cap = max(0.28, base_max_share + 0.05)
    if cand_max_share > share_cap + 1e-6:
        return False, f"max_lane_share ({cand_max_share:.3f}>{share_cap:.3f})"

    base_jacks = int(base_metrics.get("short_jack_count") or 0)
    cand_jacks = int(candidate_metrics.get("short_jack_count") or 0)
    allowed_jack_delta = (
        max(18, int(base_total * 0.025))
        if star_tier in ("high_dense_ln", "high_diff_release")
        else max(6, int(base_total * 0.008))
    )
    if cand_jacks > base_jacks + allowed_jack_delta:
        return False, f"short_jack_spike ({base_jacks}->{cand_jacks})"

    return True, ""


def detect_unmapped_onsets(
    base_notes: list[Note],
    music_score: dict,
    *,
    keys: int,
    bpm: float,
    offset_ms: float = 0.0,
    meter: int = 4,
    musical_grid: bool = True,
    max_items: int = 24,
) -> list[dict]:
    """Identify acoustic vocal / lead-instrument onsets missing from base V32 notes."""
    beat_ms = 60000.0 / max(10.0, float(bpm))
    grid_ms = beat_ms / 4.0
    raw_cands: list[dict] = []

    for ve in music_score.get("vocal_events") or []:
        if not isinstance(ve, dict):
            continue
        energy = float(ve.get("energy") or 0.0)
        if energy < 0.28:
            continue
        s_ms = float(ve.get("start_ms") or 0.0)
        e_ms = float(ve.get("end_ms") or s_ms)
        dur_beats = max(0.0, (e_ms - s_ms) / beat_ms)
        raw_cands.append({
            "start_ms": s_ms,
            "actor": "vocals",
            "energy": energy,
            "suggested_duration_beats": round(min(2.0, dur_beats), 2) if dur_beats >= 0.4 else 0.0,
        })

    for bar in music_score.get("bars") or []:
        for ev in (bar.get("beat_events") or []):
            if not isinstance(ev, dict):
                continue
            actor = str(ev.get("actor") or "")
            if actor not in ("vocals", "piano", "guitar"):
                continue
            strength = float(ev.get("strength") if ev.get("strength") is not None else ev.get("energy") or 0.0)
            min_thr = 0.28 if actor == "vocals" else 0.45
            if strength < min_thr:
                continue
            s_ms = float(ev.get("time_ms") or ev.get("start_ms") or 0.0)
            e_ms = float(ev.get("end_ms") or s_ms)
            dur_beats = max(0.0, (e_ms - s_ms) / beat_ms) if actor == "vocals" else 0.0
            raw_cands.append({
                "start_ms": s_ms,
                "actor": actor,
                "energy": strength,
                "suggested_duration_beats": round(min(2.0, dur_beats), 2) if dur_beats >= 0.4 else 0.0,
            })

    # Prioritize vocals then highest energy before deduplicating snapped slots.
    raw_cands.sort(key=lambda c: (0 if c["actor"] == "vocals" else 1, -c["energy"]))
    snapped_seen: list[int] = []
    results: list[dict] = []
    for cand in raw_cands:
        s_ms = cand["start_ms"]
        if s_ms < 0:
            continue
        if any(abs(n.start - s_ms) <= 65.0 for n in base_notes):
            continue
        if cand["actor"] != "vocals" or cand["energy"] < 0.48:
            if any(n.end > n.start and n.start <= s_ms + 25.0 and n.end >= s_ms - 25.0 for n in base_notes):
                continue
        snapped = int(round(_snap_endpoint(s_ms, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)))
        if any(abs(prev - snapped) <= 60 for prev in snapped_seen):
            continue
        free_lanes = [
            lane for lane in range(keys)
            if not any(n.lane == lane and n.start <= snapped + 70 and n.end >= snapped - 70 for n in base_notes)
        ]
        if not free_lanes:
            continue
        snapped_seen.append(snapped)
        beats_from_off = max(0.0, (snapped - offset_ms) / beat_ms)
        bar_idx = int(beats_from_off // max(1, int(meter)))
        beat_in_bar = round(beats_from_off - bar_idx * max(1, int(meter)), 3)
        results.append({
            "time_ms": snapped,
            "bar": bar_idx,
            "beat": beat_in_bar,
            "actor": cand["actor"],
            "energy": round(cand["energy"], 3),
            "suggested_duration_beats": cand["suggested_duration_beats"],
            "free_lanes": free_lanes,
        })
        if len(results) >= max_items:
            break
    return results


def _apply_leak_fills(
    notes: list[Note],
    fills: list[dict],
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    division: int,
    musical_grid: bool,
) -> tuple[list[Note], int, list[int]]:
    if not fills:
        return notes, 0, []
    beat_ms = 60000.0 / max(10.0, float(bpm))
    grid_ms = beat_ms / max(1, int(division))
    min_gap = max(35, int(round(beat_ms * 0.10)))
    min_ln = max(80.0, beat_ms * 0.22)
    out = list(notes)
    filled_ts: list[int] = []
    added = 0

    for item in fills[:24]:
        if not isinstance(item, dict):
            continue
        raw_t = item.get("time_ms")
        if raw_t is None:
            continue
        try:
            t_val = float(raw_t)
            dur_beats = max(0.0, min(4.0, float(item.get("duration_beats") or 0.0)))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(t_val) or t_val < 0:
            continue
        snapped_start = max(
            0,
            int(round(_snap_endpoint(t_val, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid, quarter_bias_ms=10.0))),
        )
        if any(abs(n.start - snapped_start) <= 45 for n in out):
            continue
        free_lanes = [
            l for l in range(keys)
            if not any(n.lane == l and n.start <= snapped_start + 60 and n.end >= snapped_start - 60 for n in out)
        ]
        if not free_lanes:
            continue
        req_lane = item.get("lane")
        if isinstance(req_lane, int) and req_lane in free_lanes:
            chosen = req_lane
        elif isinstance(req_lane, int) and 0 <= req_lane < keys:
            chosen = min(free_lanes, key=lambda l: (abs(l - req_lane), l))
        else:
            chosen = free_lanes[len(free_lanes) // 2]
        snapped_end = snapped_start
        if dur_beats >= 0.25:
            raw_end = _snap_endpoint(
                snapped_start + dur_beats * beat_ms,
                bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid,
            )
            nxt = min((n.start for n in out if n.lane == chosen and n.start > snapped_start), default=None)
            if nxt is not None and raw_end > nxt - min_gap:
                raw_end = _snap_floor_endpoint(
                    nxt - min_gap, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid,
                )
            if raw_end - snapped_start >= min_ln:
                snapped_end = int(round(raw_end))
        out.append(Note(
            start=snapped_start,
            end=snapped_end,
            lane=chosen,
            strength=0.95,
            source="surgical_leak_fill",
            voice=str(item.get("reason") or "leak_fill")[:120],
        ))
        filled_ts.append(snapped_start)
        added += 1
    return out, added, filled_ts


def _safe_run_guardrails(
    notes: list[Note],
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    meter: int,
    division: int,
    musical_grid: bool = False,
) -> tuple[list[Note], dict]:
    """Preserve exact millisecond timing of untouched V32 notes (incl. triplets/1/6/1/8).

    Only repairs genuine duplicate starts, same-lane overlaps, and tiny gaps
    introduced by surgical edits — NEVER re-snaps V32 notes onto a coarse 1/4 grid.
    """
    del meter
    from ..domain import validate

    beat_ms = 60000.0 / max(10.0, float(bpm))
    grid_ms = beat_ms / max(1, int(division))
    min_gap = max(25, int(round(beat_ms * 0.08)))
    min_ln = 60

    cleaned: list[Note] = []
    stats = {
        "input_objects": len(notes),
        "deduped_or_relocated": 0,
        "trimmed_overlaps": 0,
        "downgraded_short_lns": 0,
        "released_for_hand_cap": 0,
        "broken_unintended_jacks": 0,
        "output_objects": 0,
    }

    # 1. Clamp lanes & dedup identical (start, lane) collisions.
    ordered = sorted(
        (
            Note(
                start=max(0, int(n.start)),
                end=max(max(0, int(n.start)), int(n.end)),
                lane=max(0, min(keys - 1, int(n.lane))),
                strength=float(n.strength),
                source=n.source,
                id=n.id,
                raw="",
                voice=n.voice,
            )
            for n in notes
        ),
        key=lambda item: (item.start, -(item.end - item.start), item.lane),
    )
    occupied_starts: dict[int, set[int]] = defaultdict(set)
    deduped: list[Note] = []
    for n in ordered:
        lane = n.lane
        if lane in occupied_starts[n.start]:
            stats["deduped_or_relocated"] += 1
            free = sorted((l for l in range(keys) if l not in occupied_starts[n.start]), key=lambda l: abs(l - lane))
            if not free:
                continue
            lane = free[0]
        occupied_starts[n.start].add(lane)
        deduped.append(Note(start=n.start, end=n.end, lane=lane, strength=n.strength, source=n.source, id=n.id, raw="", voice=n.voice))

    # 2. Trim only real same-lane overlaps (preserves untouched holds verbatim).
    per_lane: dict[int, list[Note]] = defaultdict(list)
    for n in deduped:
        per_lane[n.lane].append(n)
    for lane, items in per_lane.items():
        items.sort(key=lambda item: (item.start, item.end))
        for i, curr in enumerate(items):
            end = curr.end
            if i + 1 < len(items) and end > curr.start:
                limit = items[i + 1].start - min_gap
                if end > limit:
                    snapped_limit = int(round(_snap_floor_endpoint(
                        limit, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid,
                    )))
                    if snapped_limit - curr.start < min_ln:
                        end = curr.start
                        stats["downgraded_short_lns"] += 1
                    else:
                        end = snapped_limit
                    stats["trimmed_overlaps"] += 1
            cleaned.append(Note(start=curr.start, end=end, lane=lane, strength=curr.strength, source=curr.source, id=curr.id, raw="", voice=curr.voice))

    cleaned.sort(key=lambda item: (item.start, item.lane, item.end))
    check = validate(cleaned, keys)
    if not check["valid"]:
        raise ValueError("手术刀精修结构校验失败：" + "; ".join(check["issues"][:3]))
    stats["output_objects"] = len(cleaned)
    return cleaned, stats


def _quick_metrics(
    notes: list[Note],
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    sections_eval: list[dict],
) -> dict:
    return evaluate_compiled_chart(
        notes,
        osu_text="",
        keys=keys,
        bpm=bpm,
        offset_ms=offset_ms,
        sections=sections_eval,
    )


def _apply_motif_link(
    notes: list[Note],
    link: dict,
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    bar_ms: float,
    grid_ms: float,
    musical_grid: bool = False,
) -> tuple[list[Note] | None, str]:
    try:
        ss = int(link["source_start_bar"])
        se = int(link["source_end_bar"])
        ts = int(link["target_start_bar"])
    except (KeyError, TypeError, ValueError):
        return None, "invalid_indices"
    transform = str(link.get("transform") or "exact")
    if transform not in ("exact", "horizontal_mirror", "plane_shift"):
        transform = "exact"
    if ss < 0 or se <= ss or ts < 0 or se - ss > 16:
        return None, "invalid_span"
    src_start = offset_ms + ss * bar_ms
    src_end = offset_ms + se * bar_ms
    span_ms = src_end - src_start
    tgt_start = offset_ms + ts * bar_ms
    tgt_end = tgt_start + span_ms
    if not (tgt_end <= src_start or tgt_start >= src_end):
        return None, "overlapping_window"

    src_notes = [n for n in notes if src_start - 0.6 <= n.start < src_end - 0.6]
    tgt_notes = [n for n in notes if tgt_start - 0.6 <= n.start < tgt_end - 0.6]
    if not src_notes or not tgt_notes:
        return None, "empty_window"
    ratio = len(src_notes) / float(max(1, len(tgt_notes)))
    if not (0.55 <= ratio <= 1.85):
        return None, f"density_mismatch ({ratio:.2f})"

    shift = tgt_start - src_start
    kept = [n for n in notes if not (tgt_start - 0.6 <= n.start < tgt_end - 0.6)]
    copied = []
    for n in src_notes:
        lane = n.lane
        if transform == "horizontal_mirror":
            lane = (keys - 1) - lane
        elif transform == "plane_shift":
            lane = (lane + 1) % keys
        snapped_s = int(round(_snap_endpoint(
            n.start + shift,
            bpm=bpm,
            offset_ms=offset_ms,
            grid_ms=grid_ms,
            musical_grid=musical_grid,
            quarter_bias_ms=0.0,
        )))
        snapped_e = (
            int(round(_snap_endpoint(
                n.end + shift,
                bpm=bpm,
                offset_ms=offset_ms,
                grid_ms=grid_ms,
                musical_grid=musical_grid,
                quarter_bias_ms=0.0,
            )))
            if n.end > n.start
            else snapped_s
        )
        copied.append(Note(
            start=snapped_s,
            end=max(snapped_s, snapped_e),
            lane=lane,
            strength=n.strength,
            source=f"surgical_motif:{transform}",
            id=n.id,
            raw="",
            voice=n.voice,
        ))
    return kept + copied, ""


def _apply_phrase_tail_extensions(
    notes: list[Note],
    extensions: list[dict],
    *,
    bpm: float,
    offset_ms: float,
    meter: int,
    musical_grid: bool = False,
) -> tuple[list[Note], int]:
    if not extensions:
        return notes, 0
    beat_ms = 60000.0 / max(10.0, bpm)
    min_gap = max(60.0, beat_ms * 0.20)
    grid_ms = beat_ms / 4.0
    by_lane: dict[int, list[int]] = defaultdict(list)
    out = [Note(start=n.start, end=n.end, lane=n.lane, strength=n.strength, source=n.source, id=n.id, raw="", voice=n.voice) for n in notes]
    out.sort(key=lambda n: (n.start, n.lane, n.end))
    for i, n in enumerate(out):
        by_lane[n.lane].append(i)

    changed = 0
    for ext in extensions[:16]:
        if not isinstance(ext, dict):
            continue
        target_ms = ext.get("time_ms")
        if target_ms is None and ext.get("bar") is not None:
            bar = int(ext["bar"])
            beat = float(ext.get("beat") or 0.0)
            target_ms = offset_ms + (bar * meter + beat) * beat_ms
        if target_ms is None:
            continue
        target_ms = float(target_ms)
        gap_ms = float(ext.get("breath_gap_ms") or ext.get("target_extend_ms") or (beat_ms * 1.1))
        extend_cap = min(beat_ms * 1.5, max(beat_ms * 0.5, gap_ms * 0.72))

        # Find closest note near phrase end within 220 ms.
        best_idx = None
        best_dist = 220.0
        for idx, n in enumerate(out):
            dist = abs(n.end - target_ms)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx is None:
            continue
        cand = out[best_idx]
        desired_end = max(float(cand.end), float(cand.start) + extend_cap)
        # Snap ONLY the newly extended endpoint onto the musical/beat grid.
        desired_end = _snap_endpoint(desired_end, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)
        # Never collide with next note in the same lane.
        lane_indices = by_lane[cand.lane]
        pos = lane_indices.index(best_idx)
        if pos + 1 < len(lane_indices):
            nxt_start = float(out[lane_indices[pos + 1]].start)
            if desired_end > nxt_start - min_gap:
                snapped_cap = _snap_floor_endpoint(nxt_start - min_gap, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)
                desired_end = snapped_cap
        if desired_end > cand.end + 40.0 and desired_end - cand.start >= max(90.0, beat_ms * 0.35):
            out[best_idx] = Note(
                start=cand.start,
                end=int(round(desired_end)),
                lane=cand.lane,
                strength=cand.strength,
                source="surgical_tail",
                id=cand.id,
                raw="",
                voice=cand.voice,
            )
            changed += 1
    return out, changed


def _apply_bar_sculpt(
    notes: list[Note],
    sculpt: dict,
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    beat_ms: float,
    bar_ms: float,
    musical_grid: bool = False,
) -> tuple[list[Note] | None, str]:
    kind = str(sculpt.get("kind") or "")
    try:
        sb = int(sculpt["start_bar"])
        eb = int(sculpt.get("end_bar", sb + 1))
    except (KeyError, TypeError, ValueError):
        return None, "invalid_bar_range"
    if eb == sb and sb >= 0:
        eb = sb + 1
    if sb < 0 or eb <= sb or eb - sb > 16:
        return None, "invalid_bar_span"
    w_start = offset_ms + sb * bar_ms
    w_end = offset_ms + eb * bar_ms
    left, right, _center = hand_partition(keys)

    if kind == "horizontal_mirror":
        res = []
        for n in notes:
            if w_start <= n.start < w_end:
                res.append(Note(start=n.start, end=n.end, lane=(keys - 1) - n.lane, strength=n.strength, source="surgical_mirror", id=n.id, raw="", voice=n.voice))
            else:
                res.append(n)
        return res, ""

    if kind == "accent_downbeats":
        res = list(notes)
        active_by_time: dict[int, set[int]] = defaultdict(set)
        for n in notes:
            active_by_time[n.start].add(n.lane)
        for bar in range(sb, eb):
            t = int(round(offset_ms + bar * bar_ms))
            near = [n for n in notes if abs(n.start - t) <= beat_ms * 0.15]
            if not near or len(near) >= min(4, keys - 1):
                continue
            occupied = {
                n.lane for n in notes
                if n.start <= t <= n.end + 40
            }
            used_left = any(n.lane in left for n in near)
            preferred = sorted(right if used_left else left)
            cand_lane = next((l for l in preferred if l not in occupied), None)
            if cand_lane is None:
                cand_lane = next((l for l in range(keys) if l not in occupied), None)
            if cand_lane is not None:
                res.append(Note(start=near[0].start, end=near[0].start, lane=cand_lane, strength=1.0, source="surgical_accent"))
        return res, ""

    if kind == "breath_cutout":
        beats = max(0.5, min(1.0, float(sculpt.get("beats") or 0.75)))
        grid_ms = beat_ms / 4.0
        cut_start = w_end - beats * beat_ms
        res = []
        for n in notes:
            if cut_start <= n.start < w_end:
                continue
            if n.start < cut_start < n.end:
                new_end = _snap_floor_endpoint(cut_start - 40.0, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)
                res.append(Note(start=n.start, end=max(n.start, int(round(new_end))), lane=n.lane, strength=n.strength, source="surgical_breath", id=n.id, raw="", voice=n.voice))
            else:
                res.append(n)
        return res, ""

    if kind == "polarize_window":
        if eb - sb > 4:
            return None, "polarize_window_max_4_bars"
        subset = str(sculpt.get("lane_subset") or "even_polarity")
        if subset == "even_polarity":
            pool = [l for l in range(keys) if l % 2 == 0]
        elif subset == "odd_polarity":
            pool = [l for l in range(keys) if l % 2 == 1]
        elif subset == "outer":
            half = max(1, keys // 3)
            pool = sorted(set(range(0, half)) | set(range(keys - half, keys)))
        elif subset == "inner":
            margin = max(1, keys // 5)
            inner = list(range(margin, keys - margin))
            pool = inner if len(inner) >= 2 else list(range(keys))
        else:
            return None, f"unknown_lane_subset:{subset}"
        if not pool:
            return None, "empty_lane_pool"

        outside = [n for n in notes if not (w_start <= n.start < w_end)]
        inside = sorted([n for n in notes if w_start <= n.start < w_end], key=lambda n: (n.start, n.lane, n.end))
        min_gap = max(25, int(round(beat_ms * 0.08)))
        # Track active holds per lane inside window (initialized from holds entering the window).
        lane_busy_until: dict[int, float] = {l: -100000.0 for l in range(keys)}
        for n in outside:
            if n.start < w_start < n.end:
                lane_busy_until[n.lane] = max(lane_busy_until[n.lane], float(n.end))
        # Group simultaneous starts inside the window so chords stay collision-free.
        by_start: dict[int, list[Note]] = defaultdict(list)
        for n in inside:
            by_start[n.start].append(n)
        remapped: list[Note] = []
        for t_start in sorted(by_start):
            chord = by_start[t_start]
            used_now: set[int] = set()
            for n in chord:
                free_pool = [l for l in pool if l not in used_now and lane_busy_until[l] <= t_start - min_gap]
                if free_pool:
                    chosen = min(free_pool, key=lambda l: (abs(l - n.lane), l))
                else:
                    free_any = [l for l in range(keys) if l not in used_now and lane_busy_until[l] <= t_start - min_gap]
                    chosen = min(free_any, key=lambda l: (abs(l - n.lane), l)) if free_any else n.lane
                used_now.add(chosen)
                lane_busy_until[chosen] = max(lane_busy_until[chosen], float(n.end))
                remapped.append(Note(
                    start=n.start, end=n.end, lane=chosen,
                    strength=n.strength, source=f"surgical_polarize:{subset}",
                    id=n.id, raw="", voice=n.voice,
                ))
        return outside + remapped, ""

    if kind == "sustain_freeze":
        if eb - sb > 2:
            return None, "sustain_freeze_max_2_bars"
        min_gap = max(35, int(round(beat_ms * 0.10)))
        grid_ms = beat_ms / 4.0
        release_ms = _snap_floor_endpoint(w_end - min_gap, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)
        # Build per-lane next start timestamps so stretched holds never collide downstream.
        lane_starts: dict[int, list[int]] = defaultdict(list)
        for n in notes:
            lane_starts[n.lane].append(n.start)
        for l in lane_starts:
            lane_starts[l].sort()
        res = []
        for n in notes:
            if w_start <= n.start < w_end - min_gap:
                nxt = next((ts for ts in lane_starts[n.lane] if ts > n.start), None)
                cap = min(release_ms, _snap_floor_endpoint(nxt - min_gap, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)) if nxt is not None else release_ms
                new_end = max(n.end, int(round(cap))) if cap - n.start >= max(90, int(round(beat_ms * 0.35))) else n.end
                res.append(Note(
                    start=n.start, end=new_end, lane=n.lane,
                    strength=n.strength, source="surgical_freeze",
                    id=n.id, raw="", voice=n.voice,
                ))
            else:
                res.append(n)
        return res, ""

    if kind == "release_cascade":
        if eb - sb > 4:
            return None, "release_cascade_max_4_bars"
        min_gap = max(75, int(round(beat_ms / 8.0)))
        min_hold = max(95, int(round(beat_ms * 0.22)))
        grid_ms = beat_ms / 4.0
        outside = [n for n in notes if not (w_start <= n.start < w_end)]
        inside = sorted([n for n in notes if w_start <= n.start < w_end], key=lambda n: (n.start, n.lane, n.end))
        if len(inside) < 2:
            return None, "empty_cascade_window"
        all_lane_starts: dict[int, list[int]] = defaultdict(list)
        for n in notes:
            all_lane_starts[n.lane].append(n.start)
        for l in all_lane_starts:
            all_lane_starts[l].sort()
        by_t: dict[int, list[int]] = defaultdict(list)
        for idx, n in enumerate(inside):
            by_t[n.start].append(idx)
        times = sorted(by_t)
        ends = [n.end for n in inside]
        for r_i, t in enumerate(times[:-1]):
            for idx in by_t[t]:
                n = inside[idx]
                nxt_same = next((ts for ts in all_lane_starts[n.lane] if ts > n.start), None)
                cap = (
                    int(round(_snap_floor_endpoint(nxt_same - min_gap, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)))
                    if nxt_same is not None
                    else int(round(w_end))
                )
                for hop in (1, 2):
                    if r_i + hop >= len(times):
                        continue
                    t_rel = times[r_i + hop]
                    if n.start + min_hold <= t_rel <= cap and any(inside[j].lane != n.lane for j in by_t[t_rel]):
                        ends[idx] = t_rel
                        break
        cascaded = [
            Note(
                start=n.start, end=max(n.start, ends[i]), lane=n.lane,
                strength=n.strength, source="surgical_release_cascade",
                id=n.id, raw="", voice=n.voice,
            )
            for i, n in enumerate(inside)
        ]
        return outside + cascaded, ""

    if kind == "anchor_counterpoint":
        if eb - sb > 4:
            return None, "anchor_counterpoint_max_4_bars"
        side = str(sculpt.get("anchor_side") or "alternate")
        if side not in ("left_outer", "right_outer", "alternate"):
            side = "alternate"
        min_gap = max(65, int(round(beat_ms / 8.0)))
        grid_ms = beat_ms / 4.0
        outside = [n for n in notes if not (w_start <= n.start < w_end)]
        inside = sorted([n for n in notes if w_start <= n.start < w_end], key=lambda n: (n.start, n.lane, n.end))
        if not inside:
            return None, "empty_anchor_window"
        remapped: list[Note] = []
        for b_cur in range(sb, eb):
            b0 = offset_ms + b_cur * bar_ms
            b1 = b0 + bar_ms
            b_notes = [n for n in inside if b0 <= n.start < b1]
            if not b_notes:
                continue
            anc_lane = (
                0 if side == "left_outer"
                else (keys - 1) if side == "right_outer"
                else (0 if (b_cur - sb) % 2 == 0 else (keys - 1))
            )
            # Check downstream note after b1 in anc_lane
            nxt_after = min((n.start for n in notes if n.lane == anc_lane and n.start >= b1), default=None)
            anc_start = b_notes[0].start
            raw_anc_end = min(b1 - min_gap, (nxt_after - min_gap) if nxt_after is not None else (b1 - min_gap))
            anc_end = int(round(_snap_floor_endpoint(raw_anc_end, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)))
            if anc_end - anc_start < max(120, int(round(beat_ms * 0.5))):
                remapped.extend(b_notes)
                continue
            remapped.append(Note(start=anc_start, end=anc_end, lane=anc_lane, strength=1.0, source="surgical_anchor"))
            by_t_bar: dict[int, list[Note]] = defaultdict(list)
            for n in b_notes:
                by_t_bar[n.start].append(n)
            inner_pool = [l for l in range(keys) if l != anc_lane]
            for idx_n, (t_s, row) in enumerate(sorted(by_t_bar.items())):
                used_now = {anc_lane} if t_s <= anc_end + min_gap else set()
                for item_i, n in enumerate(row):
                    if t_s == anc_start and item_i == 0 and len(row) == 1:
                        continue  # first note became the outer anchor!
                    lane = n.lane
                    if lane in used_now:
                        free = [l for l in inner_pool if l not in used_now]
                        if not free:
                            continue
                        lane = min(free, key=lambda l: (abs(l - n.lane), (l + idx_n) % keys))
                    used_now.add(lane)
                    remapped.append(Note(
                        start=n.start, end=n.end, lane=lane,
                        strength=n.strength, source="surgical_counterpoint",
                        id=n.id, raw="", voice=n.voice,
                    ))
        return outside + remapped, ""

    if kind == "fan_release":
        if eb - sb > 4:
            return None, "fan_release_max_4_bars"
        direction = str(sculpt.get("direction") or "outward")
        if direction not in ("outward", "inward", "left_to_right", "right_to_left"):
            direction = "outward"
        grid_ms = beat_ms / 4.0
        min_gap = max(35, int(round(beat_ms * 0.10)))
        step_ms = grid_ms
        all_lane_starts: dict[int, list[int]] = defaultdict(list)
        for n in notes:
            all_lane_starts[n.lane].append(n.start)
        for l in all_lane_starts:
            all_lane_starts[l].sort()
        outside = [n for n in notes if not (w_start <= n.start < w_end)]
        inside = [n for n in notes if w_start <= n.start < w_end]
        by_t: dict[int, list[int]] = defaultdict(list)
        for i, n in enumerate(inside):
            if n.end > n.start:
                by_t[round(n.start / 15) * 15].append(i)
        mid = (keys - 1) / 2.0
        changed = 0
        for _rt, idxs in sorted(by_t.items()):
            if len(idxs) < 2:
                continue
            if direction == "left_to_right":
                idxs.sort(key=lambda i: inside[i].lane)
            elif direction == "right_to_left":
                idxs.sort(key=lambda i: -inside[i].lane)
            elif direction == "inward":
                idxs.sort(key=lambda i: -abs(inside[i].lane - mid))
            else:
                idxs.sort(key=lambda i: abs(inside[i].lane - mid))
            base_e = min(inside[i].end for i in idxs)
            for k, idx in enumerate(idxs):
                n = inside[idx]
                cand_e = _snap_endpoint(base_e + k * step_ms, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)
                nxt = next((ts for ts in all_lane_starts[n.lane] if ts > n.start), None)
                if nxt is not None and cand_e > nxt - min_gap:
                    cand_e = _snap_floor_endpoint(nxt - min_gap, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)
                if cand_e >= n.start + max(60, int(step_ms * 0.6)):
                    inside[idx] = Note(start=n.start, end=int(round(cand_e)), lane=n.lane, strength=n.strength, source="surgical_fan_release", id=n.id, raw="", voice=n.voice)
                    changed += 1
        if changed == 0:
            return None, "no_simultaneous_lns_for_fan"
        return outside + inside, ""

    if kind == "convergent_release":
        if eb - sb > 2:
            return None, "convergent_release_max_2_bars"
        grid_ms = beat_ms / 4.0
        min_gap = max(35, int(round(beat_ms * 0.10)))
        align_beat = sculpt.get("align_beat")
        target_end = (
            _snap_endpoint(offset_ms + (sb * (bar_ms / beat_ms) + float(align_beat)) * beat_ms, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)
            if isinstance(align_beat, (int, float))
            else _snap_floor_endpoint(w_end - grid_ms, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)
        )
        all_lane_starts = defaultdict(list)
        for n in notes:
            all_lane_starts[n.lane].append(n.start)
        for l in all_lane_starts:
            all_lane_starts[l].sort()
        outside = [n for n in notes if not (w_start <= n.start < w_end)]
        inside = [n for n in notes if w_start <= n.start < w_end]
        changed = 0
        for i, n in enumerate(inside):
            if n.end <= n.start or n.start >= target_end - max(60, grid_ms * 0.6):
                continue
            nxt = next((ts for ts in all_lane_starts[n.lane] if ts > n.start), None)
            cap = min(target_end, _snap_floor_endpoint(nxt - min_gap, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)) if nxt is not None else target_end
            if cap >= n.start + max(60, int(grid_ms * 0.6)):
                inside[i] = Note(start=n.start, end=int(round(cap)), lane=n.lane, strength=n.strength, source="surgical_convergent_release", id=n.id, raw="", voice=n.voice)
                changed += 1
        if changed < 2:
            return None, "convergent_release_too_few_lns"
        return outside + inside, ""

    if kind == "hybrid_texture":
        if eb - sb > 4:
            return None, "hybrid_texture_max_4_bars"
        mode = str(sculpt.get("mode") or "flip_by_bar")
        if mode not in ("outer_ln", "inner_ln", "alternate_ln", "flip_by_bar"):
            mode = "flip_by_bar"
        grid_ms = beat_ms / 4.0
        min_gap = max(35, int(round(beat_ms * 0.10)))
        mid = (keys - 1) / 2.0
        all_lane_starts = defaultdict(list)
        for n in notes:
            all_lane_starts[n.lane].append(n.start)
        for l in all_lane_starts:
            all_lane_starts[l].sort()
        outside = [n for n in notes if not (w_start <= n.start < w_end)]
        inside = [n for n in notes if w_start <= n.start < w_end]
        by_t = defaultdict(list)
        for i, n in enumerate(inside):
            by_t[round(n.start / 15) * 15].append(i)
        changed = 0
        for rt, idxs in sorted(by_t.items()):
            if len(idxs) < 3:
                continue
            b_cur = int((rt - offset_ms) // bar_ms)
            eff_mode = ("outer_ln" if (b_cur - sb) % 2 == 0 else "inner_ln") if mode == "flip_by_bar" else mode
            for i in idxs:
                n = inside[i]
                want_rice = (
                    (abs(n.lane - mid) <= (1.1 if keys <= 7 else 1.6)) if eff_mode == "outer_ln"
                    else (abs(n.lane - mid) >= (2.1 if keys <= 7 else 2.6)) if eff_mode == "inner_ln"
                    else ((n.lane % 2) == 1)
                )
                if want_rice and n.end > n.start:
                    inside[i] = Note(start=n.start, end=n.start, lane=n.lane, strength=n.strength, source="surgical_hybrid_rice", id=n.id, raw="", voice=n.voice)
                    changed += 1
                elif (not want_rice) and n.end == n.start:
                    nxt = next((ts for ts in all_lane_starts[n.lane] if ts > n.start), None)
                    cand_e = _snap_endpoint(n.start + beat_ms * 0.5, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)
                    if nxt is not None and cand_e > nxt - min_gap:
                        cand_e = _snap_floor_endpoint(nxt - min_gap, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)
                    if cand_e >= n.start + max(60, int(grid_ms * 0.7)):
                        inside[i] = Note(start=n.start, end=int(round(cand_e)), lane=n.lane, strength=n.strength, source="surgical_hybrid_ln", id=n.id, raw="", voice=n.voice)
                        changed += 1
        if changed == 0:
            return None, "no_hybrid_chords_changed"
        return outside + inside, ""

    if kind == "mirror_landmark":
        if eb - sb > 2:
            return None, "mirror_landmark_max_2_bars"
        outside = [n for n in notes if not (w_start <= n.start < w_end)]
        inside = sorted([n for n in notes if w_start <= n.start < w_end], key=lambda n: (n.start, n.lane, n.end))
        if len(inside) < 2:
            return None, "empty_mirror_landmark"
        hand_cap = 3 if keys <= 7 else 4
        by_t = defaultdict(list)
        for n in inside:
            by_t[round(n.start / 15) * 15].append(n)
        out_in: list[Note] = []
        for _rt, row in sorted(by_t.items()):
            used_l: set[int] = set()
            for n in row:
                if n.lane not in used_l:
                    used_l.add(n.lane)
                    out_in.append(Note(start=n.start, end=n.end, lane=n.lane, strength=n.strength, source="surgical_mirror_landmark", id=n.id, raw="", voice=n.voice))
                m_lane = (keys - 1) - n.lane
                if m_lane != n.lane and m_lane not in used_l and len(used_l) < min(keys, hand_cap * 2):
                    l_cnt = sum(1 for l in used_l | {m_lane} if l in left)
                    r_cnt = sum(1 for l in used_l | {m_lane} if l in right)
                    if l_cnt <= hand_cap and r_cnt <= hand_cap:
                        used_l.add(m_lane)
                        out_in.append(Note(start=n.start, end=n.end, lane=m_lane, strength=n.strength, source="surgical_mirror_landmark", id=n.id, raw="", voice=n.voice))
        return outside + out_in, ""

    if kind == "choreograph_window":
        if not (2 <= eb - sb <= 4):
            return None, "choreograph_window_must_be_2_to_4_bars"
        from .sculpted_choreographer import GRAMMAR_NAMES, choreograph_section

        grammar = str(sculpt.get("grammar") or "wave_pillar_sea")
        if grammar not in GRAMMAR_NAMES:
            grammar = "wave_pillar_sea"
        outside = [n for n in notes if not (w_start - 1.0 <= n.start < w_end - 1.0)]
        ch_notes, _rep = choreograph_section(
            notes,
            start_bar=sb,
            end_bar=eb,
            grammar=grammar,
            keys=keys,
            bpm=bpm,
            offset_ms=offset_ms,
            meter=max(1, int(round(bar_ms / max(1.0, beat_ms)))),
            division=4,
            intensity=0.55,
            target_density_mode="normal",
        )
        if not ch_notes:
            return None, "empty_choreograph_window"
        return outside + ch_notes, ""

    return None, f"unknown_sculpt:{kind}"


def _apply_delete_notes(
    notes: list[Note],
    deletions: list[dict],
    *,
    keys: int,
    base_total: int,
) -> tuple[list[Note], int, list[int]]:
    if not deletions:
        return notes, 0, []
    cap = max(8, int(base_total * 0.08))
    targets: list[tuple[float, int]] = []
    for item in deletions[:cap]:
        if not isinstance(item, dict):
            continue
        raw_t = item.get("time_ms")
        lane = item.get("lane")
        if raw_t is None or type(lane) is not int or not (0 <= lane < keys):
            continue
        try:
            t_val = float(raw_t)
        except (TypeError, ValueError):
            continue
        if math.isfinite(t_val) and t_val >= 0:
            targets.append((t_val, lane))
    if not targets:
        return notes, 0, []

    used = set()
    kept: list[Note] = []
    removed_ts: list[int] = []
    for n in notes:
        hit = next(
            (i for i, (t_val, l) in enumerate(targets) if i not in used and n.lane == l and abs(n.start - t_val) <= 25.0),
            None,
        )
        if hit is not None:
            used.add(hit)
            removed_ts.append(int(n.start))
            continue
        kept.append(n)
    return kept, len(removed_ts), removed_ts


def _apply_trim_tails(
    notes: list[Note],
    trims: list[dict],
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    division: int,
    musical_grid: bool,
) -> tuple[list[Note], int, list[int]]:
    if not trims:
        return notes, 0, []
    beat_ms = 60000.0 / max(10.0, float(bpm))
    grid_ms = beat_ms / max(1, int(division))
    specs: list[tuple[float, int, float]] = []
    for item in trims[:24]:
        if not isinstance(item, dict):
            continue
        raw_s = item.get("start_ms")
        raw_e = item.get("new_end_ms")
        lane = item.get("lane")
        if raw_s is None or raw_e is None or type(lane) is not int or not (0 <= lane < keys):
            continue
        try:
            s_val, e_val = float(raw_s), float(raw_e)
        except (TypeError, ValueError):
            continue
        if math.isfinite(s_val) and math.isfinite(e_val) and s_val >= 0 and e_val >= s_val:
            specs.append((s_val, lane, e_val))
    if not specs:
        return notes, 0, []

    out: list[Note] = []
    used = set()
    changed_ts: list[int] = []
    for n in notes:
        if n.end <= n.start:
            out.append(n)
            continue
        hit = next(
            (i for i, (sv, l, ev) in enumerate(specs) if i not in used and n.lane == l and abs(n.start - sv) <= 25.0 and ev < n.end - 15),
            None,
        )
        if hit is not None:
            used.add(hit)
            _, _, ev = specs[hit]
            snapped = int(round(_snap_floor_endpoint(ev, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)))
            new_end = int(n.start) if snapped < n.start + 60 else min(int(n.end), snapped)
            if new_end < n.end:
                changed_ts.append(new_end)
                out.append(Note(start=n.start, end=new_end, lane=n.lane, strength=n.strength, source="surgical_trim_tail", id=n.id, raw="", voice=n.voice))
                continue
        out.append(n)
    return out, len(changed_ts), changed_ts


def _mix_rms_envelope_for_guard(stems, sample_rate: int):
    import numpy as np

    if not stems or not isinstance(stems, dict) or sample_rate <= 0:
        return None, 0.0
    hop = max(1, int(round(sample_rate * 0.025)))
    sq = None
    min_len = None
    for name in ("vocals", "drums", "piano", "guitar", "other", "bass"):
        arr = stems.get(name)
        if arr is None:
            continue
        mono = np.asarray(arr)
        if mono.size == 0:
            continue
        if mono.ndim > 1:
            mono = mono.mean(axis=1)
        mono = mono.astype(np.float32, copy=False)
        n_frames = len(mono) // hop
        if n_frames <= 0:
            continue
        e = np.mean(mono[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1)
        min_len = len(e) if min_len is None else min(min_len, len(e))
        sq = e[:min_len] if sq is None else (sq[:min_len] + e[:min_len])
    if sq is None or not min_len:
        return None, 0.0
    mix = np.sqrt(sq + 1e-12)
    peak = float(np.percentile(mix, 99))
    thr = max(0.0025, peak * 0.015)
    return mix, thr


def _validate_resculpt_window(
    new_window: list[Note],
    base_window: list[Note],
    *,
    keys: int,
    allow_dump: bool,
    allow_pitch_jack: bool = False,
    allow_mirror_landmark: bool = False,
    window_bars: int = 4,
    stems=None,
    sample_rate: int = 22050,
) -> tuple[bool, str]:
    if not new_window:
        return False, "empty_resculpt"
    min_notes = max(2, int(len(base_window) * 0.62)) if base_window else 2
    max_notes = int(max(len(base_window) * (2.2 if allow_dump else 1.75), len(base_window) + 12)) if base_window else 64
    if len(new_window) < min_notes:
        return False, f"resculpt_too_sparse ({len(new_window)}<{min_notes})"
    if len(new_window) > max_notes:
        return False, f"resculpt_too_dense ({len(new_window)}>{max_notes})"

    # Dead-air acoustic check (allows expressive Dumps over active sound!).
    if stems is not None:
        mix_env, silence_thr = _mix_rms_envelope_for_guard(stems, sample_rate)
        if mix_env is not None and silence_thr > 0:
            for n in new_window:
                i0 = max(0, int((n.start - 200) // 25))
                i1 = min(len(mix_env), int((n.start + 200) // 25) + 1)
                if i1 > i0 and float(mix_env[i0:i1].max()) < silence_thr:
                    return False, f"resculpt_dead_air@{n.start}ms"

    # Ergonomic checks: single-lane hoarding, anti-symmetry, pitch-faithful jacks, single-hand overload.
    if len(new_window) >= 12:
        lane_counts: dict[int, int] = defaultdict(int)
        for n in new_window:
            lane_counts[n.lane] += 1
        top_share = max(lane_counts.values()) / float(len(new_window))
        if top_share > 0.40:
            return False, f"resculpt_lane_hoard ({top_share:.2f})"

    by_lane: dict[int, list[int]] = defaultdict(list)
    by_time: dict[int, list[int]] = defaultdict(list)
    for n in new_window:
        by_lane[n.lane].append(n.start)
        by_time[n.start].append(n.lane)

    row_times = sorted(by_time)
    if len(row_times) >= 6:
        palindromic_rows = 0
        for rt in row_times:
            lanes = set(by_time[rt])
            if len(lanes) >= 2 and all((keys - 1 - l) in lanes for l in lanes):
                palindromic_rows += 1
        pal_ratio = palindromic_rows / float(len(row_times))
        if pal_ratio >= 0.55:
            distinct_shapes = len({tuple(sorted(set(by_time[rt]))) for rt in row_times})
            if not (allow_mirror_landmark and window_bars <= 2 and distinct_shapes >= 3):
                return False, f"resculpt_robotic_symmetry ({pal_ratio:.2f})"

    for times in by_lane.values():
        times.sort()
        run_unplayable = 1
        run_jack = 1
        for a, b in zip(times, times[1:]):
            dt = b - a
            if dt < 105:
                run_unplayable += 1
                if run_unplayable >= 3:
                    return False, "resculpt_rapid_jack_flood"
            else:
                run_unplayable = 1
            if dt < 200:
                run_jack += 1
                if run_jack >= 5:
                    return False, "resculpt_jack_flood_5plus"
                if not allow_pitch_jack and run_jack >= 3 and dt < 155:
                    return False, "resculpt_rapid_jack_flood"
            else:
                run_jack = 1

    left, right, _center = hand_partition(keys)
    hand_cap = 3 if keys <= 7 else 4
    for lanes in by_time.values():
        if sum(1 for l in lanes if l in left) > hand_cap:
            return False, "resculpt_left_hand_overload"
        if sum(1 for l in lanes if l in right) > hand_cap:
            return False, "resculpt_right_hand_overload"
    return True, ""


def _parse_ascii_phrase_resculpt(
    resculpt: dict,
    base_notes: list[Note],
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    meter: int,
    division: int,
    musical_grid: bool,
    stems=None,
    sample_rate: int = 22050,
) -> tuple[list[Note] | None, str]:
    """Parse a rhythm-locked 2D ASCII phrase resculpt into notes with strict guardrails."""
    if not isinstance(resculpt, dict):
        return None, "invalid_resculpt"
    try:
        sb = int(resculpt["start_bar"])
        eb = int(resculpt["end_bar"])
    except (KeyError, TypeError, ValueError):
        return None, "invalid_bar_range"
    if sb < 0 or not (2 <= eb - sb <= 8):
        return None, "resculpt_span_must_be_2_to_8_bars"
    raw_rows = resculpt.get("grid_rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        return None, "empty_grid_rows"

    valid_chars = frozenset({".", "o", "O", "H", "[", "|", "^", "]"})
    parsed_rows: list[tuple[int, float, int, str]] = []
    beat_ms = 60000.0 / max(10.0, float(bpm))
    bar_ms = beat_ms * max(1, int(meter))
    grid_ms = beat_ms / max(1, int(division))
    min_gap = max(35, int(round(beat_ms * 0.10)))
    min_ln = max(75, int(round(beat_ms * 0.20)))

    for row in raw_rows:
        if not isinstance(row, dict):
            return None, "invalid_row_object"
        try:
            r_bar = int(row["bar"])
            r_beat = float(row["beat"])
        except (KeyError, TypeError, ValueError):
            return None, "invalid_row_position"
        if not (sb <= r_bar < eb) or not math.isfinite(r_beat) or not (0.0 <= r_beat < float(meter)):
            continue
        pat = str(row.get("pattern") or "").replace(" ", "")
        if len(pat) != keys:
            return None, f"pattern_len_mismatch ({len(pat)}!={keys})"
        if any(ch not in valid_chars for ch in pat):
            return None, "invalid_pattern_char"
        raw_t = offset_ms + (r_bar * meter + r_beat) * beat_ms
        t_ms = max(0, int(round(_snap_endpoint(raw_t, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid))))
        parsed_rows.append((r_bar, r_beat, t_ms, pat))

    if not parsed_rows:
        return None, "no_in_window_rows"
    parsed_rows.sort(key=lambda item: (item[2], item[0], item[1]))
    # Merge duplicate timestamps (keep latest entry).
    dedup_rows: list[tuple[int, float, int, str]] = []
    for item in parsed_rows:
        if dedup_rows and dedup_rows[-1][2] == item[2]:
            dedup_rows[-1] = item
        else:
            dedup_rows.append(item)
    parsed_rows = dedup_rows

    w_start = offset_ms + sb * bar_ms
    w_end = offset_ms + eb * bar_ms

    # Build notes from lane state machine across sorted rows.
    open_holds: dict[int, int] = {}
    new_window: list[Note] = []

    def _close_hold(lane: int, end_t: int) -> None:
        start_t = open_holds.pop(lane, None)
        if start_t is None:
            return
        if end_t - start_t >= min_ln:
            new_window.append(Note(start=start_t, end=end_t, lane=lane, strength=1.0, source="phrase_resculpt"))
        else:
            new_window.append(Note(start=start_t, end=start_t, lane=lane, strength=1.0, source="phrase_resculpt"))

    for idx, (_rb, _rt, t_ms, pat) in enumerate(parsed_rows):
        prev_t = parsed_rows[idx - 1][2] if idx > 0 else t_ms
        for lane, ch in enumerate(pat):
            if ch in ("o", "O"):
                if lane in open_holds:
                    _close_hold(lane, max(open_holds[lane], t_ms - min_gap))
                new_window.append(Note(start=t_ms, end=t_ms, lane=lane, strength=1.0, source="phrase_resculpt"))
            elif ch in ("H", "["):
                if lane in open_holds:
                    _close_hold(lane, max(open_holds[lane], t_ms - min_gap))
                open_holds[lane] = t_ms
            elif ch in ("^", "]"):
                if lane in open_holds:
                    _close_hold(lane, t_ms)
                else:
                    new_window.append(Note(start=t_ms, end=t_ms, lane=lane, strength=1.0, source="phrase_resculpt"))
            elif ch == "|":
                if lane not in open_holds:
                    open_holds[lane] = t_ms
            else:  # '.'
                if lane in open_holds:
                    # Only auto-close if the next row for this lane does NOT continue ('|' or '^'/']').
                    nxt_ch = None
                    for j in range(idx + 1, len(parsed_rows)):
                        c_nxt = parsed_rows[j][3][lane]
                        if c_nxt != ".":
                            nxt_ch = c_nxt
                            break
                    if nxt_ch not in ("|", "^", "]"):
                        close_t = prev_t if prev_t > open_holds[lane] else t_ms
                        _close_hold(lane, close_t)

    # Close any holds still open at window end cleanly before downstream notes.
    for lane in list(open_holds):
        start_t = open_holds[lane]
        nxt_down = min((n.start for n in base_notes if n.lane == lane and n.start >= w_end - 1.0), default=None)
        cap = w_end - min_gap
        if nxt_down is not None:
            cap = min(cap, nxt_down - min_gap)
        snapped_cap = int(round(_snap_floor_endpoint(cap, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)))
        _close_hold(lane, max(start_t, snapped_cap))

    new_window.sort(key=lambda n: (n.start, n.lane, n.end))
    base_window = [n for n in base_notes if w_start - 1.0 <= n.start < w_end - 1.0]
    ok, reason = _validate_resculpt_window(
        new_window,
        base_window,
        keys=keys,
        allow_dump=bool(resculpt.get("allow_dump", False)),
        allow_pitch_jack=bool(resculpt.get("allow_pitch_jack", False)),
        allow_mirror_landmark=bool(resculpt.get("allow_mirror_landmark", False)),
        window_bars=eb - sb,
        stems=stems,
        sample_rate=sample_rate,
    )
    if not ok:
        return None, reason

    # Preserve notes outside [w_start, w_end), trimming only incoming holds crossing into new notes.
    earliest_new_by_lane: dict[int, int] = {}
    for n in new_window:
        if n.lane not in earliest_new_by_lane or n.start < earliest_new_by_lane[n.lane]:
            earliest_new_by_lane[n.lane] = n.start

    outside: list[Note] = []
    for n in base_notes:
        if w_start - 1.0 <= n.start < w_end - 1.0:
            continue
        if n.start < w_start - 1.0 and n.end > w_start - min_gap and n.lane in earliest_new_by_lane:
            limit = earliest_new_by_lane[n.lane] - min_gap
            if n.end > limit:
                snapped = int(round(_snap_floor_endpoint(limit, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)))
                new_end = n.start if snapped < n.start + min_ln else snapped
                outside.append(Note(start=n.start, end=new_end, lane=n.lane, strength=n.strength, source=n.source, id=n.id, raw="", voice=n.voice))
                continue
        outside.append(n)
    return outside + new_window, ""


def _apply_beat_overrides(
    notes: list[Note],
    overrides: list[dict],
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    beat_ms: float,
    meter: int,
    bar_ms: float,
    musical_grid: bool = False,
) -> tuple[list[Note], int, int]:
    """Allow hand-drawn micro-design overrides on at most 12 distinct bars."""
    if not overrides:
        return notes, 0, 0
    grid_ms = beat_ms / 4.0
    allowed_bars: list[int] = []
    accepted: list[dict] = []
    rejected = 0
    for ov in overrides:
        if not isinstance(ov, dict):
            rejected += 1
            continue
        try:
            bar = int(ov["bar"])
            beat = float(ov.get("beat", 0.0))
            lane = int(ov["lane"])
            dur = float(ov.get("duration_beats", 0.0))
        except (KeyError, TypeError, ValueError):
            rejected += 1
            continue
        if bar < 0 or not (0 <= lane < keys) or not math.isfinite(beat) or beat < 0 or not math.isfinite(dur) or dur < 0:
            rejected += 1
            continue
        if bar not in allowed_bars:
            if len(allowed_bars) >= 12:
                rejected += 1
                continue
            allowed_bars.append(bar)
        accepted.append({
            "bar": bar,
            "beat": beat,
            "lane": lane,
            "duration_beats": min(8.0, dur),
            "replace_bar": bool(ov.get("replace_bar", False)),
            "note_tag": str(ov.get("note_tag") or "")[:120],
        })
    if not accepted:
        return notes, 0, rejected

    replace_bars = {ov["bar"] for ov in accepted if ov["replace_bar"]}
    out = [
        n for n in notes
        if int((n.start - offset_ms) // bar_ms) not in replace_bars
    ] if replace_bars else list(notes)

    for ov in accepted:
        t_start = max(0.0, offset_ms + (ov["bar"] * meter + ov["beat"]) * beat_ms)
        t_start = _snap_endpoint(t_start, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)
        t_end = (
            _snap_endpoint(t_start + ov["duration_beats"] * beat_ms, bpm=bpm, offset_ms=offset_ms, grid_ms=grid_ms, musical_grid=musical_grid)
            if ov["duration_beats"] > 0
            else t_start
        )
        out.append(Note(
            start=int(round(t_start)),
            end=max(int(round(t_start)), int(round(t_end))),
            lane=ov["lane"],
            strength=1.0,
            source="override",
            voice=ov["note_tag"],
        ))
    return out, len(accepted), rejected


def apply_surgical_edits(
    base_notes: list[Note],
    music_score: dict,
    plan: dict | None,
    *,
    keys: int,
    bpm: float,
    offset_ms: float = 0.0,
    meter: int = 4,
    division: int = 4,
    title: str = "Untitled",
    artist: str = "Unknown",
    creator: str = "ManiaLab",
    version: str = "ManiaLab 3.0",
    audio: str = "audio.ogg",
    template_path: str | Path | None = None,
    bookmarks_extra: tuple[int, ...] | list[int] = (),
    musical_grid: bool = False,
    star_tier: str = "mid_narrative",
    stems=None,
    sample_rate: int = 22050,
    allow_outro_cliff: bool = False,
) -> dict:
    """Apply localized micro-design edits onto flagship V32 ``base_notes`` with hard safety floor."""
    t0 = time.perf_counter()
    beat_ms = 60000.0 / max(10.0, float(bpm))
    bar_ms = beat_ms * max(1, int(meter))
    plan = plan if isinstance(plan, dict) else {}

    profile = music_score.get("song_profile") or {}
    dur_ms = float(profile.get("duration_s") or 0.0) * 1000.0
    if dur_ms <= 0 and base_notes:
        dur_ms = float(max(n.end for n in base_notes))

    sec_eval = [
        {
            "section_id": s["section_id"],
            "role": s["role"],
            "start_ms": offset_ms + s["start_bar"] * bar_ms,
            "end_ms": offset_ms + s["end_bar"] * bar_ms,
        }
        for s in (music_score.get("sections") or [])
    ]

    clean_base = [
        Note(start=int(n.start), end=int(n.end), lane=max(0, min(keys - 1, int(n.lane))), strength=float(n.strength), source=n.source, id=n.id, raw="", voice=n.voice)
        for n in sorted(base_notes, key=lambda item: (item.start, item.lane, item.end))
    ]
    base_metrics = _quick_metrics(clean_base, keys=keys, bpm=bpm, offset_ms=offset_ms, sections_eval=sec_eval)
    base_bins = density_profile_10(clean_base, dur_ms)

    current = list(clean_base)
    current_metrics = base_metrics
    current_bins = base_bins
    applied_ops: list[dict] = []
    rejected_ops: list[dict] = []
    edit_timestamps_ms: list[int] = []
    guardrail_report = {"input_objects": len(clean_base), "output_objects": len(clean_base), "broken_unintended_jacks": 0, "trimmed_overlaps": 0}

    def _try_commit(op_kind: str, label: str, proposed: list[Note] | None, skip_reason: str = "", *, timestamp_ms: int | None = None) -> None:
        nonlocal current, current_metrics, current_bins, guardrail_report
        if proposed is None:
            rejected_ops.append({"kind": op_kind, "label": label, "reason": skip_reason or "invalid"})
            return
        try:
            repaired, rep = _safe_run_guardrails(
                proposed, keys=keys, bpm=bpm, offset_ms=offset_ms, meter=meter, division=division, musical_grid=musical_grid,
            )
        except Exception as exc:
            rejected_ops.append({"kind": op_kind, "label": label, "reason": f"guardrail:{exc}"[:120]})
            return
        cand_metrics = _quick_metrics(repaired, keys=keys, bpm=bpm, offset_ms=offset_ms, sections_eval=sec_eval)
        cand_bins = density_profile_10(repaired, dur_ms)
        ok, reason = validate_surgical_floor(
            base_metrics, cand_metrics, base_bins, cand_bins,
            star_tier=star_tier, allow_outro_cliff=allow_outro_cliff,
        )
        if not ok:
            rejected_ops.append({"kind": op_kind, "label": label, "reason": reason})
            return False
        current = repaired
        current_metrics = cand_metrics
        current_bins = cand_bins
        guardrail_report = rep
        entry = {"kind": op_kind, "label": label}
        if timestamp_ms is not None:
            ts_int = max(0, int(round(timestamp_ms)))
            entry["time_ms"] = ts_int
            edit_timestamps_ms.append(ts_int)
        applied_ops.append(entry)
        return True

    # 1. Motif links (exact / horizontal_mirror / plane_shift)
    for link in (plan.get("motif_links") or [])[:10]:
        if not isinstance(link, dict):
            continue
        label = f"S:{link.get('source_start_bar')}-{link.get('source_end_bar')}->T:{link.get('target_start_bar')}({link.get('transform', 'exact')})"
        proposed, err = _apply_motif_link(
            current,
            link,
            keys=keys,
            bpm=bpm,
            offset_ms=offset_ms,
            bar_ms=bar_ms,
            grid_ms=beat_ms / max(1, int(division)),
            musical_grid=musical_grid,
        )
        ts = offset_ms + int(link["target_start_bar"]) * bar_ms if "target_start_bar" in link and isinstance(link.get("target_start_bar"), (int, float)) else None
        _try_commit("motif_link", label, proposed, err, timestamp_ms=ts)

    # 1b. Surgical deletions (capped) & LN tail trims
    raw_dels = plan.get("delete_notes") or []
    if isinstance(raw_dels, list) and raw_dels:
        proposed, del_cnt, del_ts = _apply_delete_notes(current, raw_dels, keys=keys, base_total=len(clean_base))
        if del_cnt > 0:
            if _try_commit("delete_notes", f"删除冗余/静音音符 {del_cnt} 个", proposed, timestamp_ms=del_ts[0]):
                edit_timestamps_ms.extend(del_ts)

    raw_trims = plan.get("trim_tails") or []
    if isinstance(raw_trims, list) and raw_trims:
        proposed, trim_cnt, trim_ts = _apply_trim_tails(
            current, raw_trims, keys=keys, bpm=bpm, offset_ms=offset_ms, division=division, musical_grid=musical_grid,
        )
        if trim_cnt > 0:
            if _try_commit("trim_tails", f"收短拖尾长条 {trim_cnt} 根", proposed, timestamp_ms=trim_ts[0]):
                edit_timestamps_ms.extend(trim_ts)

    # 2. Acoustic-radar LLM leak fills (grouped by 4 so one spike never discards others)
    leaks_filled_count = 0
    raw_leaks = plan.get("leak_fills") or []
    if isinstance(raw_leaks, list) and raw_leaks:
        for i in range(0, min(24, len(raw_leaks)), 4):
            chunk = raw_leaks[i : i + 4]
            proposed, added, ts_list = _apply_leak_fills(
                current, chunk, keys=keys, bpm=bpm, offset_ms=offset_ms, division=division, musical_grid=musical_grid,
            )
            if added > 0:
                committed = _try_commit("leak_fills", f"补漏音 {added} 处", proposed, timestamp_ms=ts_list[0])
                if committed:
                    leaks_filled_count += added
                    edit_timestamps_ms.extend(ts_list)

    # 3. Phrase tail extensions (vocal breath releases)
    tail_exts = plan.get("phrase_tail_extensions") or []
    if isinstance(tail_exts, list) and tail_exts:
        proposed, count = _apply_phrase_tail_extensions(
            current, tail_exts, bpm=bpm, offset_ms=offset_ms, meter=meter, musical_grid=musical_grid,
        )
        if count > 0:
            first_ts = next((float(e["time_ms"]) for e in tail_exts if isinstance(e, dict) and e.get("time_ms") is not None), None)
            if _try_commit("phrase_tail_extensions", f"{count} 个句尾放手延展", proposed, timestamp_ms=first_ts):
                for e in tail_exts[:12]:
                    if isinstance(e, dict) and e.get("time_ms") is not None:
                        edit_timestamps_ms.append(max(0, int(round(float(e["time_ms"])))))

    # 4. Bar sculpts (mirror / accent_downbeats / breath_cutout / polarize_window / sustain_freeze)
    for sculpt in (plan.get("bar_sculpts") or [])[:16]:
        if not isinstance(sculpt, dict):
            continue
        label = f"{sculpt.get('kind')}@{sculpt.get('start_bar')}-{sculpt.get('end_bar')}"
        proposed, err = _apply_bar_sculpt(
            current, sculpt, keys=keys, bpm=bpm, offset_ms=offset_ms, beat_ms=beat_ms, bar_ms=bar_ms, musical_grid=musical_grid,
        )
        ts = offset_ms + int(sculpt["start_bar"]) * bar_ms if isinstance(sculpt.get("start_bar"), (int, float)) else None
        _try_commit("bar_sculpt", label, proposed, err, timestamp_ms=ts)

    # 4b. Full-visibility 2D ASCII phrase resculpts (rhythm-locked Ranked geometry elevation)
    phrase_resculpts_count = 0
    for rs in (plan.get("phrase_resculpts") or [])[:10]:
        if not isinstance(rs, dict):
            continue
        sb_lbl = rs.get("start_bar")
        eb_lbl = rs.get("end_bar")
        intent = str(rs.get("design_intent") or "乐句重塑")[:48]
        label = f"resculpt@{sb_lbl}-{eb_lbl} ({intent})"
        proposed, err = _parse_ascii_phrase_resculpt(
            rs,
            current,
            keys=keys,
            bpm=bpm,
            offset_ms=offset_ms,
            meter=meter,
            division=division,
            musical_grid=musical_grid,
            stems=stems,
            sample_rate=sample_rate,
        )
        ts = offset_ms + int(sb_lbl) * bar_ms if isinstance(sb_lbl, (int, float)) else None
        if _try_commit("phrase_resculpt", label, proposed, err, timestamp_ms=ts):
            phrase_resculpts_count += 1

    # 5. Beat overrides grouped PER BAR (up to 12 distinct bars; one rejected bar never cancels others)
    raw_ovs = plan.get("beat_overrides") or []
    if isinstance(raw_ovs, list) and raw_ovs:
        by_bar: dict[int, list[dict]] = defaultdict(list)
        invalid_ov = 0
        for ov in raw_ovs:
            if not isinstance(ov, dict) or not isinstance(ov.get("bar"), (int, float)) or isinstance(ov.get("bar"), bool):
                invalid_ov += 1
                continue
            b_idx = int(ov["bar"])
            if b_idx < 0:
                invalid_ov += 1
                continue
            by_bar[b_idx].append(ov)
        # Commit destructive replace_bar=True overrides atomically so a multi-bar wipe cannot slip in piece by piece;
        # commit additive replace_bar=False overrides independently per bar so one bad bar never cancels others.
        replace_bars_group = [ov for b in sorted(by_bar) for ov in by_bar[b] if ov.get("replace_bar")]
        additive_by_bar = {
            b: [ov for ov in by_bar[b] if not ov.get("replace_bar")]
            for b in sorted(by_bar)
        }
        additive_by_bar = {b: grp for b, grp in additive_by_bar.items() if grp}
        committed_bars = 0
        if replace_bars_group:
            rep_bar_ids = sorted({int(ov["bar"]) for ov in replace_bars_group})[:12]
            rep_filtered = [ov for ov in replace_bars_group if int(ov["bar"]) in rep_bar_ids]
            proposed, ok_cnt, rej_cnt = _apply_beat_overrides(
                current, rep_filtered, keys=keys, bpm=bpm, offset_ms=offset_ms, beat_ms=beat_ms, meter=meter, bar_ms=bar_ms, musical_grid=musical_grid,
            )
            if ok_cnt > 0:
                first_ts = offset_ms + rep_bar_ids[0] * bar_ms
                if _try_commit("beat_overrides", f"替换 {len(rep_bar_ids)} 小节 ({ok_cnt} 拍)", proposed, timestamp_ms=first_ts):
                    committed_bars += len(rep_bar_ids)
                    for b_idx in rep_bar_ids:
                        edit_timestamps_ms.append(max(0, int(round(offset_ms + b_idx * bar_ms))))
            if rej_cnt > 0:
                rejected_ops.append({"kind": "beat_overrides", "label": f"替换组 ({rej_cnt} 条无效)", "reason": "bar_cap_or_invalid"})
        for b_idx in sorted(additive_by_bar):
            if committed_bars >= 12:
                rejected_ops.append({"kind": "beat_overrides", "label": f"bar {b_idx} 超出 12 小节上限", "reason": "bar_cap"})
                continue
            group = additive_by_bar[b_idx]
            proposed, ok_cnt, rej_cnt = _apply_beat_overrides(
                current, group, keys=keys, bpm=bpm, offset_ms=offset_ms, beat_ms=beat_ms, meter=meter, bar_ms=bar_ms, musical_grid=musical_grid,
            )
            if ok_cnt > 0:
                ts = offset_ms + b_idx * bar_ms
                if _try_commit("beat_overrides", f"bar {b_idx} 手绘 {ok_cnt} 拍", proposed, timestamp_ms=ts):
                    committed_bars += 1
                    edit_timestamps_ms.append(max(0, int(round(ts))))
            if rej_cnt > 0:
                rejected_ops.append({"kind": "beat_overrides", "label": f"bar {b_idx} ({rej_cnt} 条无效)", "reason": "bar_cap_or_invalid"})
        if invalid_ov > 0:
            rejected_ops.append({"kind": "beat_overrides", "label": f"{invalid_ov} 条无效", "reason": "invalid_override"})

    creation_notes = []
    for item in (plan.get("creation_notes") or []):
        if isinstance(item, dict):
            creation_notes.append({
                "time_ms": max(0, int(round(float(item.get("time_ms", 0) or 0)))),
                "section": str(item.get("section") or "")[:64],
                "title": str(item.get("title") or "手术刀精修")[:120],
                "detail": str(item.get("detail") or "")[:400],
            })
    creation_notes.sort(key=lambda x: x["time_ms"])

    bookmarks = sorted({
        *(int(round(offset_ms + s["start_bar"] * bar_ms)) for s in (music_score.get("sections") or [])),
        *(int(t) for t in edit_timestamps_ms),
        *(int(n["time_ms"]) for n in creation_notes),
        *(int(b) for b in bookmarks_extra),
    })

    tpl = Path(template_path) if template_path is not None else (
        Path(__file__).resolve().parents[2] / "vendor" / "mapperatorinator" / "template.osu"
    )
    osu_text = export_osu(
        current,
        keys,
        tpl if tpl.is_file() else None,
        title=title,
        artist=artist,
        creator=creator,
        version=version,
        audio=audio,
        bpm=bpm,
        offset=offset_ms,
        meter=meter,
        bookmarks=bookmarks,
    )
    final_metrics = evaluate_compiled_chart(
        current, osu_text=osu_text, keys=keys, bpm=bpm, offset_ms=offset_ms, sections=sec_eval,
    )
    retained = _retained_note_ratio(clean_base, current)
    surgical_report = {
        "retained_ratio": retained,
        "base_note_count": len(clean_base),
        "edited_note_count": len(current),
        "base_density_bins": base_bins,
        "edited_density_bins": current_bins,
        "applied_ops": applied_ops,
        "rejected_ops": rejected_ops,
        "edit_timestamps_ms": sorted(set(edit_timestamps_ms)),
        "applied_count": len(applied_ops),
        "rejected_count": len(rejected_ops),
        "leaks_filled_count": leaks_filled_count,
        "phrase_resculpts_count": phrase_resculpts_count,
    }
    return {
        "notes": current,
        "osu_text": osu_text,
        "bookmarks": bookmarks,
        "creation_notes": creation_notes,
        "metrics": final_metrics,
        "guardrail_report": guardrail_report,
        "surgical_report": surgical_report,
        "compile_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
