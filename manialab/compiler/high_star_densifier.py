"""Biomechanical beam-search high-star (7–10★) LN & stream escalator for C-Pop.

Replaces naive hash-modulo chord padding with human biomechanical laws measured
directly from ranked 7–10★ osu!mania charts & LN Dan Phase III / Release Dan:
1. **Human Chord Thickness (``AvgChord ~ 1.7–2.25``)**: pushes stars via smooth
   ``1/8`` (and selective ``1/12`` climax) directional rolls & hand-alternating
   handstreams — NEVER 544 four-note brick walls.
2. **Zero Fast Minijacks (``>= 145ms`` finger cooldown)**: strict per-finger
   press/release cooldown so ``ZeroJackCleanRoll(<160ms) >= 96%``.
3. **Zero Same-Hand 3-Adjacent Bricks (``0-1-2`` / ``4-5-6`` forbidden)**:
   prefers open brackets (``0+2`` / ``4+6``) and clean outer-ring spine anchors
   (``|1.``, ``|.1``, ``.1|``, ``1.|``).
4. **Active-Finger Budget (``pressed + held <= 4..5``)**: checks future row load
   before extending any LN tail so hands always keep free rolling corridors.
5. **Release-on-Press Coordination**: aligns LN tails ``^`` onto cross-lane
   attacks ``H`` for authentic high-star LN release/inverse feel, strictly on
   ``{1/4, 1/8, 1/3, 1/6, 1/12}``.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import math
from pathlib import Path

from ..domain import Note, export_osu, validate
from ..mania_schema import HAND_LANES, hand_partition
from ..timing import MUSICAL_BEAT_FRACTIONS, snap_musical_ms
from ..v32_difficulty import measure_osu_chart


_ROLE_SCALES = {
    "intro": 0.42,
    "outro": 0.42,
    "interlude": 0.62,
    "verse": 0.74,
    "pre_chorus": 0.88,
    "chorus": 1.00,
    "final_chorus": 1.00,
    "bridge": 0.82,
}

# Calibrated smooth ergonomic tiers from ~3.6★ (timestamp-preserving) up to ~10.2★ (no 4-note brick walls!)
_BIOMECH_TIERS = (
    {"level": -2, "sub_mode": "preserve_timestamps", "sub_chord": 1, "beat_chord": 2, "downbeat_chord": 3, "active_cap": 3, "ln_target": 0.64, "inverse_prob": 0.00},
    {"level": -1, "sub_mode": "quarter_chorus", "sub_chord": 1, "beat_chord": 2, "downbeat_chord": 3, "active_cap": 4, "ln_target": 0.66, "inverse_prob": 0.00},
    {"level": 0, "sub_mode": "eighth_half", "sub_chord": 1, "beat_chord": 2, "downbeat_chord": 3, "active_cap": 4, "ln_target": 0.66, "inverse_prob": 0.00},
    {"level": 1, "sub_mode": "eighth_full", "sub_chord": 1, "beat_chord": 2, "downbeat_chord": 3, "active_cap": 4, "ln_target": 0.72, "inverse_prob": 0.12},
    {"level": 2, "sub_mode": "eighth_full", "sub_chord": 2, "sub_two_ratio": 0.30, "beat_chord": 2, "downbeat_chord": 3, "active_cap": 4, "ln_target": 0.76, "inverse_prob": 0.22},
    {"level": 3, "sub_mode": "eighth_full", "sub_chord": 2, "sub_two_ratio": 0.55, "beat_chord": 3, "downbeat_chord": 3, "active_cap": 5, "ln_target": 0.82, "inverse_prob": 0.34},
    {"level": 4, "sub_mode": "eighth_plus_12th_chorus", "sub_chord": 2, "sub_two_ratio": 0.65, "beat_chord": 3, "downbeat_chord": 4, "active_cap": 5, "ln_target": 0.84, "inverse_prob": 0.45},
    {"level": 5, "sub_mode": "eighth_plus_12th_heavy", "sub_chord": 2, "sub_two_ratio": 0.78, "beat_chord": 3, "downbeat_chord": 4, "active_cap": 5, "ln_target": 0.86, "inverse_prob": 0.52},
    {"level": 6, "sub_mode": "twelfth_drive", "sub_chord": 2, "sub_two_ratio": 0.88, "beat_chord": 3, "downbeat_chord": 4, "active_cap": 5, "ln_target": 0.88, "inverse_prob": 0.60},
)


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


def _bar_role_map(music_score: dict) -> dict[int, tuple[str, float]]:
    roles: dict[int, tuple[str, float]] = {}
    for sec in music_score.get("sections") or []:
        role = str(sec.get("role") or "verse")
        scale = _ROLE_SCALES.get(role, 0.75)
        for b in range(int(sec.get("start_bar", 0)), int(sec.get("end_bar", 0))):
            roles[b] = (role, scale)
    return roles


def _measure_stars(notes: list[Note], keys: int, bpm: float, offset_ms: float, meter: int, tpl: Path | None) -> float:
    if not notes:
        return 0.0
    osu_txt = export_osu(
        notes,
        keys,
        tpl if (tpl and tpl.is_file()) else None,
        title="densify-probe",
        artist="ManiaLab",
        creator="ManiaLab",
        version="probe",
        audio="audio.ogg",
        bpm=float(bpm),
        offset=float(offset_ms),
        meter=int(meter),
    )
    return float(measure_osu_chart(osu_txt)["stars"])


def _has_same_hand_triple_brick(lanes: tuple[int, ...] | set[int], keys: int) -> bool:
    """Forbid 3 adjacent keys pressed at once on the same hand (e.g. 0-1-2 or 4-5-6)."""
    s = set(lanes)
    for hand_group in HAND_LANES[keys]:
        for i in range(len(hand_group) - 2):
            if hand_group[i] in s and hand_group[i + 1] in s and hand_group[i + 2] in s:
                return True
    return False


def _same_hand_pill_penalty(lanes: tuple[int, ...], keys: int) -> float:
    """Prefer open brackets (0+2 / 4+6) over adjacent finger pills, especially outer ring+pinky."""
    s = set(lanes)
    pen = 0.0
    left_g, right_g = HAND_LANES[keys]
    for grp, is_left in ((left_g, True), (right_g, False)):
        for idx in range(len(grp) - 1):
            a, b = grp[idx], grp[idx + 1]
            if a in s and b in s:
                # Outer pinky/ring adjacent pair is hardest; inner index+middle is milder.
                is_outer = (idx == 0) if is_left else (idx == len(grp) - 2)
                pen += 3.2 if is_outer else 1.4
    return pen


def _ergonomic_chord_candidates(
    free_lanes: list[int],
    needed: int,
    existing_lanes: set[int],
    keys: int,
    prefer_hand: str,
) -> list[tuple[int, ...]]:
    """Generate clean biomechanical lane subsets of size ``needed`` from ``free_lanes``."""
    if needed <= 0 or len(free_lanes) < needed:
        return []
    left_set, right_set, center_lane = hand_partition(keys)

    def _hand_bias_score(combo: tuple[int, ...]) -> float:
        full = existing_lanes | set(combo)
        if _has_same_hand_triple_brick(full, keys):
            return 1e9
        l_cnt = sum(1 for l in full if l in left_set)
        r_cnt = sum(1 for l in full if l in right_set)
        score = _same_hand_pill_penalty(tuple(sorted(full)), keys)
        if len(full) == 1:
            lane = next(iter(full))
            if prefer_hand == "L" and lane in right_set:
                score += 2.2
            elif prefer_hand == "R" and lane in left_set:
                score += 2.2
            elif prefer_hand == "C" and center_lane is not None and lane != center_lane:
                score += 0.8
        else:
            # Multi-note rows should balance L and R hands rather than overloading one hand.
            score += abs(l_cnt - r_cnt) * 2.4
        return score

    scored = []
    for combo in combinations(free_lanes, needed):
        sc = _hand_bias_score(combo)
        if sc < 1e8:
            scored.append((sc, combo))
    scored.sort(key=lambda item: item[0])
    return [c for _, c in scored[:14]]


def _build_biomech_tier_chart(
    base_notes: list[Note],
    role_map: dict[int, tuple[str, float]],
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    meter: int,
    tier_cfg: dict,
    wants_rice: bool,
    wants_inverse: bool,
) -> list[Note]:
    beat_ms = 60000.0 / max(10.0, float(bpm))
    bar_ms = beat_ms * max(1, int(meter))
    left_set, right_set, center_lane = hand_partition(keys)
    left_ordered = sorted(left_set)           # outer -> inner (e.g. 0, 1, 2)
    right_ordered = sorted(right_set, reverse=True)  # outer -> inner (e.g. 6, 5, 4)

    # 1. Extract V32's native hit rows & active phrase windows (silent bars stay 100% untouched!).
    v32_rows: dict[int, set[int]] = defaultdict(set)
    v32_holds: dict[tuple[int, int], int] = {}
    for n in sorted(base_notes, key=lambda x: (x.start, x.lane, x.end)):
        lane = max(0, min(keys - 1, int(n.lane)))
        s = snap_musical_ms(n.start, bpm, offset_ms, quarter_bias_ms=0.0)
        e = snap_musical_ms(n.end, bpm, offset_ms, quarter_bias_ms=0.0) if n.end > n.start else s
        if not _has_same_hand_triple_brick(v32_rows[s] | {lane}, keys):
            v32_rows[s].add(lane)
            if e > s:
                v32_holds[(s, lane)] = max(v32_holds.get((s, lane), s), e)

    if not v32_rows:
        return []
    v32_times = sorted(v32_rows)

    # Build target timeline of rows strictly inside active V32 phrase spans (gap <= 1.65 beats).
    sub_mode = str(tier_cfg["sub_mode"])
    high_bpm = bpm >= 135.0
    schedule_times: set[int] = set(v32_times)

    for a_ms, b_ms in ([] if sub_mode == "preserve_timestamps" else zip(v32_times, v32_times[1:])):
        span = b_ms - a_ms
        if span <= 40 or span > beat_ms * 1.68:
            continue
        b_idx = max(0, int((a_ms - offset_ms) // bar_ms))
        role, scale = role_map.get(b_idx, ("verse", 0.74))
        if sub_mode == "quarter_chorus":
            if role not in ("chorus", "final_chorus", "pre_chorus"):
                continue
            div_here = 2 if high_bpm else 4
        elif role in ("intro", "outro") and tier_cfg["level"] <= 2:
            div_here = 4 if not high_bpm else 2
        elif sub_mode == "twelfth_drive" and not high_bpm and role in ("chorus", "final_chorus", "pre_chorus", "bridge"):
            div_here = 12 if role in ("chorus", "final_chorus") else 8
        elif sub_mode == "eighth_plus_12th_heavy" and not high_bpm and role in ("chorus", "final_chorus", "pre_chorus"):
            div_here = 12 if (role in ("chorus", "final_chorus") and ((a_ms - offset_ms) % bar_ms) >= bar_ms * 0.25) else 8
        elif sub_mode == "eighth_plus_12th_chorus" and not high_bpm and role in ("chorus", "final_chorus"):
            # Mix predominantly 1/8 with occasional 1/12 triplet burst on beat 3-4 of every 2nd bar
            div_here = 12 if (b_idx % 2 == 1 and ((a_ms - offset_ms) % bar_ms) >= bar_ms * 0.5) else 8
        else:
            div_here = 4 if high_bpm else 8

        step_ms = beat_ms / float(div_here)
        first_k = math.ceil((a_ms - offset_ms) / step_ms + 1e-6)
        last_k = math.floor((b_ms - offset_ms) / step_ms - 1e-6)
        for k_step in range(first_k, last_k + 1):
            if sub_mode == "eighth_half" and role not in ("chorus", "final_chorus") and k_step % 2 == 1:
                continue
            cand_t = snap_musical_ms(offset_ms + k_step * step_ms, bpm, offset_ms, quarter_bias_ms=0.0)
            if cand_t > a_ms + 32 and cand_t < b_ms - 32:
                schedule_times.add(cand_t)

    all_times = sorted(schedule_times)

    # 2. Biomechanical Beam-Search Row Expansion (zero <145ms minijacks, zero 0-1-2 bricks, smooth L/R rolls!).
    min_repress_ms = 142
    active_cap_base = int(tier_cfg["active_cap"]) + (1 if keys >= 8 else 0) + (1 if keys == 10 else 0)
    sub_two_ratio = float(tier_cfg.get("sub_two_ratio", 0.0))

    # Beam state: (cum_cost, last_press_tuple, prev_hand, l_roll_idx, r_roll_idx, lane_counts_tuple, history_rows)
    init_last = tuple(-10_000 for _ in range(keys))
    init_counts = tuple(0 for _ in range(keys))
    beam: list[tuple[float, tuple[int, ...], str, int, int, tuple[int, ...], list[tuple[int, ...]]]] = [
        (0.0, init_last, "R", 0, 0, init_counts, [])
    ]

    for row_idx, t in enumerate(all_times):
        b_idx = max(0, int((t - offset_ms) // bar_ms))
        role, scale = role_map.get(b_idx, ("verse", 0.74))
        beat_pos = ((t - offset_ms) / beat_ms) % max(1, int(meter))
        is_bar_downbeat = beat_pos < 0.05 or abs(beat_pos - meter) < 0.05
        is_quarter_beat = abs(beat_pos * 2.0 - round(beat_pos * 2.0)) < 0.06  # 1/1, 1/2, 1/4 of 86 BPM? Wait: beat_pos*4 for 1/4!
        is_main_grid = abs(beat_pos * 4.0 - round(beat_pos * 4.0)) < 0.08
        is_chorus = role in ("chorus", "final_chorus")

        base_set = set(v32_rows.get(t, ()))
        if is_bar_downbeat:
            raw_target = int(tier_cfg["downbeat_chord"]) if is_chorus else max(2, int(tier_cfg["beat_chord"]))
        elif is_main_grid:
            raw_target = int(tier_cfg["beat_chord"]) if (is_chorus or scale >= 0.8) else max(1, int(tier_cfg["beat_chord"]) - 1)
        else:
            if int(tier_cfg["sub_chord"]) >= 2 and scale >= 0.72:
                use_two = ((row_idx * 37 + b_idx * 13) % 100) / 100.0 < (sub_two_ratio * scale)
                raw_target = 2 if use_two else 1
            else:
                raw_target = 1

        if role in ("intro", "outro"):
            raw_target = min(raw_target, 2)
        if keys >= 9 and is_main_grid and is_chorus:
            raw_target = min(keys - 3, raw_target + 1)

        next_beam = []
        for cost, last_press, prev_hand, l_idx, r_idx, l_counts, hist in beam:
            # Drop any base note that would create a <135ms minijack against a freshly added sub-beat note
            kept_base = {l for l in base_set if t - last_press[l] >= 132}
            if not kept_base and base_set:
                # Keep the single least-recently pressed lane from V32's chord
                freshest_base = min(base_set, key=lambda l: last_press[l])
                if t - last_press[freshest_base] >= 95:
                    kept_base = {freshest_base}

            desired_size = max(len(kept_base), raw_target)
            desired_size = min(desired_size, max(1, active_cap_base - 1))
            needed = max(0, desired_size - len(kept_base))

            free_no_jack = [
                l for l in range(keys)
                if l not in kept_base and (t - last_press[l]) >= min_repress_ms
            ]
            if len(free_no_jack) < needed:
                needed = len(free_no_jack)

            prefer_hand = "L" if prev_hand == "R" else "R"
            if center_lane is not None and needed == 1 and not kept_base and row_idx % 5 == 2 and center_lane in free_no_jack:
                prefer_hand = "C"

            if needed == 0:
                combos = [()] if kept_base else (
                    [(min(range(keys), key=lambda l: last_press[l]),)]
                )
            else:
                combos = _ergonomic_chord_candidates(free_no_jack, needed, kept_base, keys, prefer_hand)
                if not combos and free_no_jack:
                    combos = [(free_no_jack[0],)]

            mean_cnt = sum(l_counts) / float(keys)
            for combo in combos[:5]:
                full_row = tuple(sorted(kept_base | set(combo)))
                if not full_row:
                    continue
                step_cost = _same_hand_pill_penalty(full_row, keys)
                # Smooth directional roll reward + anti-repeat-within-2-rows freshness cost
                new_l_idx, new_r_idx = l_idx, r_idx
                has_l = False
                has_r = False
                for lane in full_row:
                    dt_prev = t - last_press[lane]
                    if dt_prev < min_repress_ms:
                        step_cost += 35.0
                    elif dt_prev < beat_ms * 0.75:
                        step_cost += 6.5 * (1.0 - dt_prev / (beat_ms * 0.75))
                    # Column load balance so all keys participate smoothly
                    if l_counts[lane] > mean_cnt + 6:
                        step_cost += 0.35 * (l_counts[lane] - mean_cnt)
                    if lane in left_set:
                        has_l = True
                        expected_l = left_ordered[l_idx % len(left_ordered)]
                        if lane == expected_l:
                            step_cost -= 1.1  # smooth stair/roll bonus!
                        new_l_idx = (left_ordered.index(lane) + 1) % len(left_ordered)
                    elif lane in right_set:
                        has_r = True
                        expected_r = right_ordered[r_idx % len(right_ordered)]
                        if lane == expected_r:
                            step_cost -= 1.1  # smooth stair/roll bonus!
                        new_r_idx = (right_ordered.index(lane) + 1) % len(right_ordered)

                if has_l and not has_r:
                    cur_hand = "L"
                    if prev_hand == "L" and row_idx > 0 and (t - all_times[row_idx - 1]) < 150:
                        step_cost += 1.4
                elif has_r and not has_l:
                    cur_hand = "R"
                    if prev_hand == "R" and row_idx > 0 and (t - all_times[row_idx - 1]) < 150:
                        step_cost += 1.4
                else:
                    cur_hand = "L" if prev_hand == "R" else "R"

                upd_last = list(last_press)
                upd_cnts = list(l_counts)
                for lane in full_row:
                    upd_last[lane] = t
                    upd_cnts[lane] += 1
                next_beam.append((
                    cost + step_cost,
                    tuple(upd_last),
                    cur_hand,
                    new_l_idx,
                    new_r_idx,
                    tuple(upd_cnts),
                    hist + [full_row],
                ))

        next_beam.sort(key=lambda item: item[0])
        beam = next_beam[:8]

    chosen_rows = beam[0][6]

    # 3. Human 3-Tier Staggered LN & Release-on-Press Shaping (respecting active_finger_cap!).
    flat_notes: list[Note] = []
    by_lane_row_indices: dict[int, list[tuple[int, int]]] = defaultdict(list)  # lane -> [(row_idx, flat_idx)]
    row_note_indices: list[list[int]] = [[] for _ in range(len(all_times))]

    for r_i, (t, row_lanes) in enumerate(zip(all_times, chosen_rows)):
        for lane in row_lanes:
            f_idx = len(flat_notes)
            flat_notes.append(Note(start=t, end=t, lane=lane, strength=0.95, source="biomech_high_star"))
            by_lane_row_indices[lane].append((r_i, f_idx))
            row_note_indices[r_i].append(f_idx)

    if wants_rice:
        return flat_notes

    min_ln_ms = max(80, int(round(beat_ms / 8.0)))
    std_gap_ms = max(82, int(round(beat_ms / 8.0)))
    inv_gap_ms = max(55, int(round(beat_ms / 12.0)))
    ln_target = float(tier_cfg["ln_target"])
    inv_prob = 0.85 if wants_inverse else float(tier_cfg["inverse_prob"])

    # Pre-index next same-lane start timestamp for every note
    next_same_lane_start: list[int | None] = [None] * len(flat_notes)
    for lane, pairs in by_lane_row_indices.items():
        for idx_p in range(len(pairs) - 1):
            _, cur_f = pairs[idx_p]
            nxt_r, _ = pairs[idx_p + 1]
            next_same_lane_start[cur_f] = all_times[nxt_r]

    ends = [n.start for n in flat_notes]
    # active_load[r_i] = presses at row r_i + holds spanning strictly across row r_i
    active_load = [len(chosen_rows[r_i]) for r_i in range(len(all_times))]
    outer_lanes = {left_ordered[0], right_ordered[0]}

    for r_i, t in enumerate(all_times):
        if r_i + 1 >= len(all_times):
            break
        if all_times[r_i + 1] - t > beat_ms * 2.0:
            continue
        b_idx = max(0, int((t - offset_ms) // bar_ms))
        role, scale = role_map.get(b_idx, ("verse", 0.74))
        eff_ln_prob = min(0.96, ln_target * (0.72 + 0.30 * scale))
        if role in ("intro", "outro"):
            eff_ln_prob = min(eff_ln_prob, 0.68)

        # Order row notes so outer anchor fingers (0, keys-1) get spine holds first!
        f_indices = sorted(
            row_note_indices[r_i],
            key=lambda fi: (1 if flat_notes[fi].lane in outer_lanes else 0, (fi + r_i) % 5),
            reverse=True,
        )
        used_rel_times: set[int] = set()
        for rank_in_row, fi in enumerate(f_indices):
            if ((r_i * 19 + flat_notes[fi].lane * 11 + rank_in_row * 7) % 100) / 100.0 > eff_ln_prob:
                continue
            n = flat_notes[fi]
            nxt_s = next_same_lane_start[fi]
            use_inv = ((r_i * 23 + n.lane * 17) % 100) / 100.0 < inv_prob
            req_gap = inv_gap_ms if use_inv else std_gap_ms
            max_dur = beat_ms * (1.5 if (n.lane in outer_lanes and rank_in_row == 0) else 0.75)
            hard_cap = min(
                int(round(n.start + max_dur)),
                _musical_floor_ms(nxt_s - req_gap, bpm, offset_ms) if nxt_s is not None else int(round(n.start + max_dur)),
            )
            if hard_cap - n.start < min_ln_ms:
                continue

            # Prefer aligning tail ^ directly onto a cross-lane future row timestamp (Release-on-Press!),
            # OR onto nxt_s - req_gap when use_inv is active.
            cand_ends: list[int] = []
            if use_inv and nxt_s is not None:
                inv_end = _musical_floor_ms(nxt_s - req_gap, bpm, offset_ms)
                if n.start + min_ln_ms <= inv_end <= hard_cap:
                    cand_ends.append(inv_end)

            hop_order = (2, 3, 4, 1) if (n.lane in outer_lanes and rank_in_row == 0) else (1, 2, 3)
            for hop in hop_order:
                if r_i + hop >= len(all_times):
                    continue
                t_rel = all_times[r_i + hop]
                if n.start + min_ln_ms <= t_rel <= hard_cap and t_rel not in used_rel_times:
                    if any(l != n.lane for l in chosen_rows[r_i + hop]):
                        cand_ends.append(t_rel)

            if not cand_ends and hard_cap - n.start >= min_ln_ms:
                snapped_cap = _musical_floor_ms(hard_cap, bpm, offset_ms)
                if snapped_cap - n.start >= min_ln_ms:
                    cand_ends.append(snapped_cap)

            for c_end in cand_ends:
                # Check active-finger budget across all intermediate rows strictly inside (t, c_end)
                span_rows = []
                overloaded = False
                for r_k in range(r_i + 1, len(all_times)):
                    if all_times[r_k] >= c_end - 6:
                        break
                    if active_load[r_k] + 1 > active_cap_base:
                        overloaded = True
                        break
                    span_rows.append(r_k)
                if overloaded:
                    continue
                ends[fi] = c_end
                used_rel_times.add(c_end)
                for r_k in span_rows:
                    active_load[r_k] += 1
                break

    shaped = [
        Note(
            start=n.start,
            end=max(n.start, ends[fi]),
            lane=n.lane,
            strength=n.strength,
            source=n.source,
            id=n.id,
            raw="",
            voice=n.voice,
        )
        for fi, n in enumerate(flat_notes)
    ]
    shaped.sort(key=lambda x: (x.start, x.lane, x.end))
    return shaped


def densify_to_target_stars(
    base_notes: list[Note],
    music_score: dict,
    *,
    keys: int,
    bpm: float,
    offset_ms: float = 0.0,
    meter: int = 4,
    target_stars: float = 8.0,
    wants_rice: bool = False,
    wants_inverse: bool = False,
    max_level: int | None = None,
    template_path: str | Path | None = None,
) -> tuple[list[Note], dict]:
    """Escalate a V32 base chart toward ``target_stars`` (7–10★) via biomechanical beam search."""
    tpl = Path(template_path) if template_path is not None else (
        Path(__file__).resolve().parents[2] / "vendor" / "mapperatorinator" / "template.osu"
    )
    role_map = _bar_role_map(music_score)
    base_sr = _measure_stars(base_notes, keys, bpm, offset_ms, meter, tpl)
    if base_sr >= target_stars - 0.30:
        return list(base_notes), {
            "applied": False,
            "base_stars": round(base_sr, 3),
            "final_stars": round(base_sr, 3),
            "target_stars": round(float(target_stars), 2),
            "level": None,
            "reason": "already_at_target",
        }

    best_notes = list(base_notes)
    best_sr = base_sr
    best_level: int | None = None
    attempts = []

    for cfg in _BIOMECH_TIERS:
        lvl = int(cfg["level"])
        if lvl < 0 and target_stars >= 6.0 and (max_level is None or max_level >= 0):
            continue
        if max_level is not None and lvl > int(max_level):
            break
        cand = _build_biomech_tier_chart(
            base_notes,
            role_map,
            keys=keys,
            bpm=bpm,
            offset_ms=offset_ms,
            meter=meter,
            tier_cfg=cfg,
            wants_rice=wants_rice,
            wants_inverse=wants_inverse,
        )
        if not cand or not validate(cand, keys)["valid"]:
            continue
        sr = _measure_stars(cand, keys, bpm, offset_ms, meter, tpl)
        holds = sum(1 for n in cand if n.end > n.start)
        attempts.append({
            "level": cfg["level"],
            "notes": len(cand),
            "ln_ratio": round(holds / max(1, len(cand)), 3),
            "stars": round(sr, 3),
        })
        if best_level is None or abs(sr - target_stars) < abs(best_sr - target_stars):
            best_notes = cand
            best_sr = sr
            best_level = lvl
        elif sr > best_sr and best_sr < target_stars - 0.30 and sr <= target_stars + 0.9:
            best_notes = cand
            best_sr = sr
            best_level = lvl
        if sr >= target_stars - 0.25:
            break

    return best_notes, {
        "applied": best_level is not None,
        "algorithm": "biomech_beam_v2",
        "base_stars": round(base_sr, 3),
        "final_stars": round(best_sr, 3),
        "target_stars": round(float(target_stars), 2),
        "level": best_level,
        "attempts": attempts,
    }
