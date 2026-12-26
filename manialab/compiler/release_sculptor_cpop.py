"""Low-star (2.0–3.8★) C-Pop coordinated Release sculptor.

Solves the two classic failure modes of low-star neural mania generation:
1. **No missed vocal notes**: V32 runs at a melody-complete difficulty (>= 4.4)
   so every vocal syllable is captured; this sculptor preserves **100% of unique
   attack timestamps** while gently thinning dense 3–4K chords down to comfortable
   1–2K shapes calibrated to ``target_stars`` via ``rosu-pp``.
2. **Authentic osu!mania Release feel**: connects taps and isolated holds into
   smooth finger-to-finger & hand-to-hand ``press-while-releasing`` (``H`` paired
   with ``^``) handover chains without exceeding comfortable active-finger limits
   or crossing silent breath pauses.
"""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path

from ..domain import Note, export_osu, validate
from ..mania_schema import hand_partition
from ..timing import MUSICAL_BEAT_FRACTIONS, snap_musical_ms
from ..v32_difficulty import measure_osu_chart


def _musical_floor_ms(value_ms: float, bpm: float, offset_ms: float) -> int:
    beat_ms = 60000.0 / max(10.0, float(bpm))
    beats = (value_ms - offset_ms) / beat_ms
    base = math.floor(beats)
    best = -1.0
    for b in (base - 1, base, base + 1):
        for frac in MUSICAL_BEAT_FRACTIONS:
            cand = offset_ms + (b + frac) * beat_ms
            if cand <= value_ms + 0.5 and cand > best:
                best = cand
    return max(0, int(round(best))) if best >= 0 else 0


def _measure_stars(
    notes: list[Note],
    keys: int,
    bpm: float,
    offset_ms: float,
    meter: int,
    tpl: Path | None,
) -> float:
    if not notes:
        return 0.0
    osu_txt = export_osu(
        notes,
        keys,
        tpl if (tpl and tpl.is_file()) else None,
        title="release-probe",
        artist="ManiaLab",
        creator="ManiaLab",
        version="probe",
        audio="audio.ogg",
        bpm=float(bpm),
        offset=float(offset_ms),
        meter=int(meter),
    )
    return float(measure_osu_chart(osu_txt)["stars"])


def _section_role_by_bar(music_score: dict | None) -> dict[int, str]:
    roles: dict[int, str] = {}
    if not isinstance(music_score, dict):
        return roles
    for sec in music_score.get("sections") or []:
        role = str(sec.get("role") or "verse")
        for b in range(int(sec.get("start_bar", 0)), int(sec.get("end_bar", 0))):
            roles[b] = role
    return roles


def _thin_chords_preserving_every_timestamp(
    notes: list[Note],
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    meter: int,
    role_map: dict[int, str],
    thin_level: int,
) -> list[Note]:
    """Thin chord thickness while keeping >= 1 note at EVERY original timestamp."""
    if thin_level <= 0:
        return list(notes)
    beat_ms = 60000.0 / max(10.0, float(bpm))
    bar_ms = beat_ms * max(1, int(meter))
    left_set, right_set, center_lane = hand_partition(keys)

    by_t: dict[int, list[Note]] = defaultdict(list)
    for n in sorted(notes, key=lambda x: (x.start, x.lane, x.end)):
        by_t[n.start].append(n)

    kept: list[Note] = []
    last_kept_lane = -99
    for idx, t in enumerate(sorted(by_t)):
        row = by_t[t]
        b_idx = max(0, int((t - offset_ms) // bar_ms))
        role = role_map.get(b_idx, "verse")
        beat_pos = ((t - offset_ms) / beat_ms) % max(1, int(meter))
        is_bar_downbeat = beat_pos < 0.08 or abs(beat_pos - meter) < 0.08
        is_beat = abs(beat_pos - round(beat_pos)) < 0.08
        is_chorus = role in ("chorus", "final_chorus")

        if thin_level == 1:
            cap = 3 if is_beat else 2
        elif thin_level == 2:
            cap = 3 if (is_chorus and is_bar_downbeat) else 2
        elif thin_level == 3:
            cap = 2 if (is_beat or is_chorus) else 1
        elif thin_level == 4:
            cap = 2 if (is_bar_downbeat or (is_chorus and idx % 2 == 0 and is_beat)) else 1
        else:
            cap = 2 if (is_chorus and is_bar_downbeat) else 1

        if len(row) <= cap:
            kept.extend(row)
            last_kept_lane = row[0].lane
            continue

        # Score notes in row: prefer holds, avoid immediate minijack with last_kept_lane,
        # and when keeping 2 notes prefer 1 Left + 1 Right (open two-hand balance, zero pills!).
        def _note_priority(item: Note) -> tuple:
            is_hold = 1 if item.end > item.start else 0
            no_jack = 1 if item.lane != last_kept_lane else 0
            # Prefer comfortable index/outer lanes over center clutter
            comfort = 0 if item.lane == center_lane else 1
            return (no_jack, is_hold, comfort, item.end - item.start)

        ordered = sorted(row, key=_note_priority, reverse=True)
        chosen: list[Note] = [ordered[0]]
        for cand in ordered[1:]:
            if len(chosen) >= cap:
                break
            # Avoid same-hand adjacent pill (abs(l1 - l2) == 1 on same hand) in low-star Release!
            first_l = chosen[0].lane
            same_hand_adj = (
                abs(cand.lane - first_l) == 1
                and ((cand.lane in left_set and first_l in left_set)
                     or (cand.lane in right_set and first_l in right_set))
            )
            if same_hand_adj and any(
                abs(other.lane - first_l) > 1 and other not in chosen for other in ordered[1:]
            ):
                continue
            chosen.append(cand)
        while len(chosen) < cap and len(chosen) < len(ordered):
            nxt = next((x for x in ordered if x not in chosen), None)
            if nxt is None:
                break
            chosen.append(nxt)
        chosen.sort(key=lambda x: x.lane)
        kept.extend(chosen)
        last_kept_lane = chosen[0].lane

    kept.sort(key=lambda x: (x.start, x.lane, x.end))
    return kept


def _sculpt_release_handover_chains(
    notes: list[Note],
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    meter: int,
    target_stars: float,
    role_map: dict[int, str],
) -> list[Note]:
    """Connect notes into smooth H <-> ^ release handovers across fingers & hands."""
    if not notes:
        return []
    beat_ms = 60000.0 / max(10.0, float(bpm))
    bar_ms = beat_ms * max(1, int(meter))
    min_gap = max(85, int(round(beat_ms / 8.0)))
    min_hold = max(110, int(round(beat_ms * 0.24)))
    max_hold = int(round(beat_ms * 2.5))
    max_active_holds = 2 if target_stars <= 2.9 else 3
    if keys >= 9:
        max_active_holds += 1

    # Snap cleanly & index by row and lane
    cleaned: list[Note] = []
    occ_start: set[tuple[int, int]] = set()
    for n in sorted(notes, key=lambda x: (x.start, x.lane, x.end)):
        lane = max(0, min(keys - 1, int(n.lane)))
        s = snap_musical_ms(n.start, bpm, offset_ms, quarter_bias_ms=0.0)
        e = snap_musical_ms(n.end, bpm, offset_ms, quarter_bias_ms=0.0) if n.end > n.start else s
        if e - s < min_hold:
            e = s
        if (s, lane) in occ_start:
            continue
        occ_start.add((s, lane))
        cleaned.append(Note(start=s, end=e, lane=lane, strength=n.strength, source=n.source, id=n.id, raw="", voice=n.voice))

    by_lane_starts: dict[int, list[int]] = defaultdict(list)
    by_t_indices: dict[int, list[int]] = defaultdict(list)
    for idx, n in enumerate(cleaned):
        by_lane_starts[n.lane].append(n.start)
        by_t_indices[n.start].append(idx)
    for l in by_lane_starts:
        by_lane_starts[l].sort()

    times = sorted(by_t_indices)
    time_to_row = {t: r_i for r_i, t in enumerate(times)}
    # First clamp any pre-existing same-lane overhang strictly.
    ends = [n.end for n in cleaned]
    for idx, n in enumerate(cleaned):
        l_starts = by_lane_starts[n.lane]
        pos = next((i for i, sv in enumerate(l_starts) if sv > n.start), None)
        if pos is not None:
            cap = _musical_floor_ms(l_starts[pos] - min_gap, bpm, offset_ms)
            if ends[idx] > cap:
                ends[idx] = cap if cap - n.start >= min_hold else n.start

    # Track how many active holds span across each row timestamp t_r.
    active_holds_at_row = [0] * len(times)
    for idx, n in enumerate(cleaned):
        if ends[idx] > n.start:
            r0 = time_to_row[n.start]
            for r_k in range(r0 + 1, len(times)):
                if times[r_k] >= ends[idx] - 8:
                    break
                active_holds_at_row[r_k] += 1

    # Walk rows chronologically and sculpt clean release-on-press handovers!
    for r_i, t in enumerate(times):
        if r_i + 1 >= len(times):
            break
        dt_next = times[r_i + 1] - t
        # Do not bridge across a long silent vocal breath pause (> 2.2 beats).
        if dt_next > beat_ms * 2.2:
            continue
        b_idx = max(0, int((t - offset_ms) // bar_ms))
        role = role_map.get(b_idx, "verse")
        row_idxs = by_t_indices[t]
        # Prefer sculpting 1–2 notes per row into staggered/handover holds so LN% ~ 64-74%
        candidates_in_row = sorted(
            row_idxs,
            key=lambda i_n: (1 if ends[i_n] > cleaned[i_n].start else 0, (i_n + r_i) % 3),
            reverse=True,
        )
        # Keep ~25% crisp rhythmic breathing taps on weak sub-beats so LN% sits in natural 64-76%
        beat_pos = ((t - offset_ms) / beat_ms) % max(1, int(meter))
        is_offbeat = abs(beat_pos - round(beat_pos)) > 0.12
        if is_offbeat and len(row_idxs) == 1 and r_i % 3 == 2:
            continue
        promoted_in_row = 0
        row_cap = 1 if len(row_idxs) == 1 else (2 if role in ("chorus", "final_chorus", "pre_chorus") else 1)
        used_release_targets: set[int] = set()

        for offset_rank, idx in enumerate(candidates_in_row):
            if promoted_in_row >= row_cap:
                break
            n = cleaned[idx]
            l_starts = by_lane_starts[n.lane]
            nxt_same_lane = next((sv for sv in l_starts if sv > n.start), None)
            hard_cap = (
                _musical_floor_ms(nxt_same_lane - min_gap, bpm, offset_ms)
                if nxt_same_lane is not None
                else n.start + max_hold
            )
            hard_cap = min(hard_cap, n.start + max_hold)
            if hard_cap - n.start < min_hold:
                continue

            # Find a clean cross-lane future row timestamp t_target in [r_i+1 .. r_i+4]
            # so releasing this hold coincides directly with pressing another finger!
            chosen_end: int | None = None
            preferred_hops = (1, 2, 3) if offset_rank == 0 else (2, 3, 1)
            for hop in preferred_hops:
                if r_i + hop >= len(times):
                    continue
                t_cand = times[r_i + hop]
                if not (n.start + min_hold <= t_cand <= hard_cap):
                    continue
                if t_cand in used_release_targets and len(row_idxs) >= 2:
                    continue
                cross_lanes = [cleaned[j].lane for j in by_t_indices[t_cand] if cleaned[j].lane != n.lane]
                if not cross_lanes:
                    continue
                # Ensure active holds never clog the player's hands between r_i and r_i + hop
                overloaded = any(
                    active_holds_at_row[r_check] + (0 if (ends[idx] > times[r_check] + 8) else 1) > max_active_holds
                    for r_check in range(r_i + 1, r_i + hop)
                )
                if overloaded:
                    continue
                chosen_end = t_cand
                break

            if chosen_end is not None:
                # Update active_holds_at_row accounting cleanly
                old_e = ends[idx]
                if old_e > n.start:
                    for r_k in range(r_i + 1, len(times)):
                        if times[r_k] >= old_e - 8:
                            break
                        active_holds_at_row[r_k] = max(0, active_holds_at_row[r_k] - 1)
                ends[idx] = chosen_end
                used_release_targets.add(chosen_end)
                for r_k in range(r_i + 1, len(times)):
                    if times[r_k] >= chosen_end - 8:
                        break
                    active_holds_at_row[r_k] += 1
                promoted_in_row += 1

    out = [
        Note(
            start=n.start,
            end=max(n.start, ends[idx]),
            lane=n.lane,
            strength=n.strength,
            source=n.source,
            id=n.id,
            raw="",
            voice=n.voice,
        )
        for idx, n in enumerate(cleaned)
    ]
    out.sort(key=lambda x: (x.start, x.lane, x.end))
    return out


def sculpt_cpop_low_release(
    base_notes: list[Note],
    music_score: dict | None,
    *,
    keys: int,
    bpm: float,
    offset_ms: float = 0.0,
    meter: int = 4,
    target_stars: float = 2.8,
    wants_rice: bool = False,
    template_path: str | Path | None = None,
) -> tuple[list[Note], dict]:
    """Calibrate low-star (2.0–3.8★) C-Pop chart with 0 dropped attacks + rich Release feel."""
    if not base_notes:
        return [], {"applied": False, "reason": "empty"}
    tpl = Path(template_path) if template_path is not None else (
        Path(__file__).resolve().parents[2] / "vendor" / "mapperatorinator" / "template.osu"
    )
    role_map = _section_role_by_bar(music_score)
    orig_timestamps = len({n.start for n in base_notes})
    base_sr = _measure_stars(base_notes, keys, bpm, offset_ms, meter, tpl)

    best_notes: list[Note] | None = None
    best_sr = base_sr
    best_level = 0
    attempts = []

    start_level = 1 if target_stars <= 3.5 else 0
    for level in range(start_level, 6):
        thinned = _thin_chords_preserving_every_timestamp(
            base_notes,
            keys=keys,
            bpm=bpm,
            offset_ms=offset_ms,
            meter=meter,
            role_map=role_map,
            thin_level=level,
        )
        cand = (
            thinned
            if wants_rice
            else _sculpt_release_handover_chains(
                thinned,
                keys=keys,
                bpm=bpm,
                offset_ms=offset_ms,
                meter=meter,
                target_stars=float(target_stars),
                role_map=role_map,
            )
        )
        if not validate(cand, keys)["valid"]:
            continue
        sr = _measure_stars(cand, keys, bpm, offset_ms, meter, tpl)
        ln_ratio = sum(1 for n in cand if n.end > n.start) / max(1, len(cand))
        attempts.append({
            "thin_level": level,
            "notes": len(cand),
            "timestamps": len({n.start for n in cand}),
            "ln_ratio": round(ln_ratio, 3),
            "stars": round(sr, 3),
        })
        if best_notes is None or abs(sr - target_stars) < abs(best_sr - target_stars):
            best_notes = cand
            best_sr = sr
            best_level = level
        if sr <= target_stars + 0.12:
            break

    final_notes = best_notes if best_notes is not None else list(base_notes)
    kept_timestamps = len({n.start for n in final_notes})
    return final_notes, {
        "applied": best_notes is not None,
        "base_stars": round(base_sr, 3),
        "final_stars": round(best_sr, 3),
        "target_stars": round(float(target_stars), 2),
        "thin_level": best_level,
        "timestamp_retention_ratio": round(kept_timestamps / max(1, orig_timestamps), 4),
        "attempts": attempts,
    }
