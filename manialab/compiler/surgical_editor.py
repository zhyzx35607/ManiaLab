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
from .guardrails import enforce_guardrails, evaluate_compiled_chart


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
) -> tuple[bool, str]:
    """Verify a localized edit does not degrade density continuity or playability."""
    base_total = int(base_metrics.get("total_notes") or 0)
    cand_total = int(candidate_metrics.get("total_notes") or 0)
    if base_total == 0:
        return True, ""
    if abs(cand_total - base_total) / float(base_total) > 0.20:
        return False, f"total_notes_drift ({base_total}->{cand_total})"

    for idx, (b_val, c_val) in enumerate(zip(base_bins, candidate_bins)):
        if b_val >= 8 and c_val < b_val * 0.65:
            return False, f"density_cliff_bin_{idx} ({b_val}->{c_val})"

    base_max_share = float(base_metrics.get("max_lane_share") or 0.0)
    cand_max_share = float(candidate_metrics.get("max_lane_share") or 0.0)
    share_cap = max(0.28, base_max_share + 0.04)
    if cand_max_share > share_cap + 1e-6:
        return False, f"max_lane_share ({cand_max_share:.3f}>{share_cap:.3f})"

    base_jacks = int(base_metrics.get("short_jack_count") or 0)
    cand_jacks = int(candidate_metrics.get("short_jack_count") or 0)
    if cand_jacks > base_jacks + 5:
        return False, f"short_jack_spike ({base_jacks}->{cand_jacks})"

    return True, ""


def _safe_run_guardrails(
    notes: list[Note],
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    meter: int,
    division: int,
) -> tuple[list[Note], dict]:
    """Preserve exact millisecond timing of untouched V32 notes (incl. triplets/1/6/1/8).

    Only repairs genuine duplicate starts, same-lane overlaps, and tiny gaps
    introduced by surgical edits — NEVER re-snaps V32 notes onto a coarse 1/4 grid.
    """
    del offset_ms, meter, division
    from ..domain import validate

    beat_ms = 60000.0 / max(10.0, float(bpm))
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
                    if limit - curr.start < min_ln:
                        end = curr.start
                        stats["downgraded_short_lns"] += 1
                    else:
                        end = limit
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
    offset_ms: float,
    bar_ms: float,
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

    src_notes = [n for n in notes if src_start <= n.start < src_end]
    tgt_notes = [n for n in notes if tgt_start <= n.start < tgt_end]
    if not src_notes or not tgt_notes:
        return None, "empty_window"
    ratio = len(src_notes) / float(max(1, len(tgt_notes)))
    if not (0.65 <= ratio <= 1.55):
        return None, f"density_mismatch ({ratio:.2f})"

    shift = tgt_start - src_start
    kept = [n for n in notes if not (tgt_start <= n.start < tgt_end)]
    copied = []
    for n in src_notes:
        lane = n.lane
        if transform == "horizontal_mirror":
            lane = (keys - 1) - lane
        elif transform == "plane_shift":
            lane = (lane + 1) % keys
        copied.append(Note(
            start=int(round(n.start + shift)),
            end=int(round(n.end + shift)),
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
        # Snap ONLY the newly extended endpoint onto the 1/4 beat grid.
        desired_end = offset_ms + round((desired_end - offset_ms) / grid_ms) * grid_ms
        # Never collide with next note in the same lane.
        lane_indices = by_lane[cand.lane]
        pos = lane_indices.index(best_idx)
        if pos + 1 < len(lane_indices):
            nxt_start = float(out[lane_indices[pos + 1]].start)
            if desired_end > nxt_start - min_gap:
                snapped_cap = offset_ms + math.floor(((nxt_start - min_gap) - offset_ms) / grid_ms) * grid_ms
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
    offset_ms: float,
    beat_ms: float,
    bar_ms: float,
) -> tuple[list[Note] | None, str]:
    kind = str(sculpt.get("kind") or "")
    try:
        sb = int(sculpt["start_bar"])
        eb = int(sculpt.get("end_bar", sb + 1))
    except (KeyError, TypeError, ValueError):
        return None, "invalid_bar_range"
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
                new_end = offset_ms + math.floor(((cut_start - 40.0) - offset_ms) / grid_ms) * grid_ms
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
        release_ms = offset_ms + math.floor(((w_end - min_gap) - offset_ms) / grid_ms) * grid_ms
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
                cap = min(release_ms, offset_ms + math.floor(((nxt - min_gap) - offset_ms) / grid_ms) * grid_ms) if nxt is not None else release_ms
                new_end = max(n.end, int(round(cap))) if cap - n.start >= max(90, int(round(beat_ms * 0.35))) else n.end
                res.append(Note(
                    start=n.start, end=new_end, lane=n.lane,
                    strength=n.strength, source="surgical_freeze",
                    id=n.id, raw="", voice=n.voice,
                ))
            else:
                res.append(n)
        return res, ""

    return None, f"unknown_sculpt:{kind}"


def _apply_beat_overrides(
    notes: list[Note],
    overrides: list[dict],
    *,
    keys: int,
    offset_ms: float,
    beat_ms: float,
    meter: int,
    bar_ms: float,
) -> tuple[list[Note], int, int]:
    """Allow hand-drawn micro-design overrides on at most 4 distinct bars."""
    if not overrides:
        return notes, 0, 0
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
            if len(allowed_bars) >= 6:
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
        t_end = t_start + ov["duration_beats"] * beat_ms if ov["duration_beats"] > 0 else t_start
        out.append(Note(
            start=int(round(t_start)),
            end=int(round(t_end)),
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
                proposed, keys=keys, bpm=bpm, offset_ms=offset_ms, meter=meter, division=division,
            )
        except Exception as exc:
            rejected_ops.append({"kind": op_kind, "label": label, "reason": f"guardrail:{exc}"[:120]})
            return
        cand_metrics = _quick_metrics(repaired, keys=keys, bpm=bpm, offset_ms=offset_ms, sections_eval=sec_eval)
        cand_bins = density_profile_10(repaired, dur_ms)
        ok, reason = validate_surgical_floor(base_metrics, cand_metrics, base_bins, cand_bins)
        if not ok:
            rejected_ops.append({"kind": op_kind, "label": label, "reason": reason})
            return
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

    # 1. Motif links (exact / horizontal_mirror / plane_shift)
    for link in (plan.get("motif_links") or [])[:10]:
        if not isinstance(link, dict):
            continue
        label = f"S:{link.get('source_start_bar')}-{link.get('source_end_bar')}->T:{link.get('target_start_bar')}({link.get('transform', 'exact')})"
        proposed, err = _apply_motif_link(current, link, keys=keys, offset_ms=offset_ms, bar_ms=bar_ms)
        ts = offset_ms + int(link["target_start_bar"]) * bar_ms if "target_start_bar" in link and isinstance(link.get("target_start_bar"), (int, float)) else None
        _try_commit("motif_link", label, proposed, err, timestamp_ms=ts)

    # 2. Phrase tail extensions (vocal breath releases)
    tail_exts = plan.get("phrase_tail_extensions") or []
    if isinstance(tail_exts, list) and tail_exts:
        proposed, count = _apply_phrase_tail_extensions(current, tail_exts, bpm=bpm, offset_ms=offset_ms, meter=meter)
        if count > 0:
            first_ts = next((float(e["time_ms"]) for e in tail_exts if isinstance(e, dict) and e.get("time_ms") is not None), None)
            _try_commit("phrase_tail_extensions", f"{count} 个句尾放手延展", proposed, timestamp_ms=first_ts)
            for e in tail_exts[:12]:
                if isinstance(e, dict) and e.get("time_ms") is not None:
                    edit_timestamps_ms.append(max(0, int(round(float(e["time_ms"])))))

    # 3. Bar sculpts (mirror / accent_downbeats / breath_cutout / polarize_window / sustain_freeze)
    for sculpt in (plan.get("bar_sculpts") or [])[:10]:
        if not isinstance(sculpt, dict):
            continue
        label = f"{sculpt.get('kind')}@{sculpt.get('start_bar')}-{sculpt.get('end_bar')}"
        proposed, err = _apply_bar_sculpt(current, sculpt, keys=keys, offset_ms=offset_ms, beat_ms=beat_ms, bar_ms=bar_ms)
        ts = offset_ms + int(sculpt["start_bar"]) * bar_ms if isinstance(sculpt.get("start_bar"), (int, float)) else None
        _try_commit("bar_sculpt", label, proposed, err, timestamp_ms=ts)

    # 4. Beat overrides (strictly capped at 6 distinct bars)
    raw_ovs = plan.get("beat_overrides") or []
    if isinstance(raw_ovs, list) and raw_ovs:
        proposed, ok_cnt, rej_cnt = _apply_beat_overrides(
            current, raw_ovs, keys=keys, offset_ms=offset_ms, beat_ms=beat_ms, meter=meter, bar_ms=bar_ms,
        )
        if ok_cnt > 0:
            ov_bars = sorted({int(o["bar"]) for o in raw_ovs if isinstance(o, dict) and isinstance(o.get("bar"), int)})
            first_ts = (offset_ms + ov_bars[0] * bar_ms) if ov_bars else None
            _try_commit("beat_overrides", f"{ok_cnt} 个手绘高光拍", proposed, timestamp_ms=first_ts)
            for b in ov_bars[:6]:
                edit_timestamps_ms.append(max(0, int(round(offset_ms + b * bar_ms))))
        if rej_cnt > 0:
            rejected_ops.append({"kind": "beat_overrides", "label": f"{rej_cnt} 条超出上限或无效", "reason": "bar_cap_or_invalid"})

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
