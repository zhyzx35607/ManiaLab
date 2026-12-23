"""Zero-fake-note tournament Release/Coordination (tourney_release v7) choreography."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import math

from ..domain import Note, validate
from .analysis import _build_stem_evidence_index, _build_v32_sections, _has_musical_candidates
from .common import (
    _FALLBACK_RINGS,
    _extract_redlines,
    _hand_partition,
    _mapper_choreo_profile,
    _target_chorus_chord_size,
    _work_beat_for_raw,
)
from .metrics import _compute_composition_metrics, compute_coordination_load_profile

def _tourney_phrase_lanes(
    pattern: str,
    *,
    keys: int,
    ev_in_phrase: int,
    local_slot: int,
    bar_flip: bool,
    is_climax: bool,
    is_harmonic_db: bool,
    releasing_lanes: set[int] | frozenset[int] = frozenset(),
    held_lanes: set[int] | frozenset[int] = frozenset(),
) -> list[int]:
    """Generate clean, breathable, two-hand balanced 6-10K LN-choreography geometries."""
    def mir(l: int) -> int:
        return (keys - 1 - l) if bar_flip else l

    left_l = list(range(0, keys // 2))
    right_l = list(range((keys + 1) // 2, keys))
    left_set = set(left_l)
    right_set = set(right_l)
    center = keys // 2 if keys % 2 == 1 else None
    sub = local_slot % 8

    def same_hand_neighbors(lane: int) -> list[int]:
        out_n: list[int] = []
        for delta in (-1, 1):
            nb = lane + delta
            if 0 <= nb < keys and ((lane in left_set and nb in left_set) or (lane in right_set and nb in right_set)):
                out_n.append(nb)
        return out_n

    def interleave_lr(l_cands: list[int], r_cands: list[int], *, r_first: bool = False) -> list[int]:
        ld: list[int] = []
        rd: list[int] = []
        for x in l_cands:
            if x in left_set and x not in held_lanes and x not in ld:
                ld.append(x)
        for x in r_cands:
            if x in right_set and x not in held_lanes and x not in rd:
                rd.append(x)
        res: list[int] = []
        a_list, b_list = (rd, ld) if r_first else (ld, rd)
        for i in range(max(len(a_list), len(b_list))):
            if i < len(a_list):
                res.append(a_list[i])
            if i < len(b_list):
                res.append(b_list[i])
        return res

    r_first = bool((ev_in_phrase % 2 == 1) ^ bar_flip)
    prefs: list[int] = []
    if pattern == "airy_wave":
        # Clean ExNeko-style spacious alternating melody/chord wave with wide negative space
        l_idx = ev_in_phrase % len(left_l)
        r_idx = (len(right_l) - 1 - (ev_in_phrase % len(right_l))) if not bar_flip else (ev_in_phrase % len(right_l))
        l_alt = left_l[(l_idx + 2) % len(left_l)] if len(left_l) >= 3 else left_l[(l_idx + 1) % len(left_l)]
        r_alt = right_l[(r_idx + 2) % len(right_l)] if len(right_l) >= 3 else right_l[(r_idx + 1) % len(right_l)]
        prefs = interleave_lr([left_l[l_idx], l_alt], [right_l[r_idx], r_alt], r_first=r_first)
        if center is not None and (is_harmonic_db or ev_in_phrase % 3 == 0):
            prefs.insert(min(2, len(prefs)), center)
    elif pattern == "scissor_swap":
        # Crisp release-to-adjacent-press swaps on both hands alternately (clean, never clogged!)
        l_nbs: list[int] = []
        r_nbs: list[int] = []
        for ln in sorted(releasing_lanes):
            for nb in same_hand_neighbors(ln):
                if nb in left_set:
                    l_nbs.append(nb)
                elif nb in right_set:
                    r_nbs.append(nb)
        l_nbs.extend([left_l[(ev_in_phrase + 1) % len(left_l)], left_l[ev_in_phrase % len(left_l)]])
        r_nbs.extend([right_l[(ev_in_phrase + 1) % len(right_l)], right_l[ev_in_phrase % len(right_l)]])
        prefs = interleave_lr(l_nbs, r_nbs, r_first=r_first)
        if center is not None and sub % 2 == 1:
            prefs.insert(min(2, len(prefs)), center)
    elif pattern == "hand_offset_lock":
        # One hand carries long spine anchors while the other plays crisp staggered releases (zero fake notes!)
        l_anc = left_l[0 if not bar_flip else -1]
        r_anc = right_l[-1 if not bar_flip else 0]
        l_pop = [x for x in left_l if x != l_anc] or left_l
        r_pop = [x for x in right_l if x != r_anc] or right_l
        if not bar_flip:
            prefs = interleave_lr(
                [l_anc, l_pop[ev_in_phrase % len(l_pop)]],
                [r_pop[ev_in_phrase % len(r_pop)], r_pop[(ev_in_phrase + 1) % len(r_pop)]],
                r_first=(ev_in_phrase % 2 == 1),
            )
        else:
            prefs = interleave_lr(
                [l_pop[ev_in_phrase % len(l_pop)], l_pop[(ev_in_phrase + 1) % len(l_pop)]],
                [r_anc, r_pop[ev_in_phrase % len(r_pop)]],
                r_first=(ev_in_phrase % 2 == 0),
            )
        if center is not None:
            prefs.insert(min(2, len(prefs)), center)
    elif pattern == "stagger_ladder":
        # Visual staircase across both hands pairing alternating long & short LN tails
        if ev_in_phrase % 2 == 0:
            l_pos = (ev_in_phrase // 2) % len(left_l)
            r_pos = (len(right_l) - 1) - ((ev_in_phrase // 2) % len(right_l))
        else:
            l_pos = (len(left_l) - 1) - ((ev_in_phrase // 2) % len(left_l))
            r_pos = (ev_in_phrase // 2) % len(right_l)
        if bar_flip:
            l_pos = len(left_l) - 1 - l_pos
            r_pos = len(right_l) - 1 - r_pos
        prefs = interleave_lr(
            [left_l[l_pos], left_l[(l_pos + 1) % len(left_l)]],
            [right_l[r_pos], right_l[(r_pos + 1) % len(right_l)]],
            r_first=r_first,
        )
        if center is not None:
            prefs.insert(min(2, len(prefs)), center)
    elif pattern == "gate_plus_pierce":
        # Balanced chord silhouettes designed for flat release gates pierced by 1 long anchor hold
        if keys == 10:
            frames = [[0, 9, 2, 7], [1, 8, 4, 5], [0, 8, 3, 6], [1, 9, 2, 7], [0, 9, 1, 8, 4, 5], [2, 7, 3, 6]]
            if is_climax and is_harmonic_db:
                frames[0] = [0, 9, 1, 8, 2, 7, 4, 5]
        elif keys == 9:
            frames = [[0, 8, 2, 6], [1, 7, 4], [0, 7, 3, 8], [1, 8, 2, 6, 4], [0, 8, 1, 7, 4], [2, 6, 3, 5]]
            if is_climax and is_harmonic_db:
                frames[0] = [0, 8, 1, 7, 3, 5, 4]
        elif keys == 8:
            frames = [[0, 7, 2, 5], [1, 6, 3, 4], [0, 6, 2, 7], [1, 7, 3, 5], [0, 7, 1, 6], [2, 5, 3, 4]]
        elif keys == 6:
            frames = [[0, 5, 2, 3], [1, 4], [0, 4, 2, 5], [1, 3], [0, 5, 1, 4], [2, 3]]
        else:
            frames = [[0, 6, 2, 4], [1, 5, 3], [0, 5, 2, 6], [1, 4, 3], [0, 6, 1, 5], [2, 4, 3]]
        prefs = [mir(l) for l in frames[sub % len(frames)]]
    elif pattern == "pinky_anchor_gate" and keys >= 8:
        # 8K-10K signature: independent pinky paired cleanly with opposite hand (never glued to ring!)
        pinky_left = (sub < 4) ^ bar_flip
        p_anc = 0 if pinky_left else (keys - 1)
        p_opp = (keys - 1) - p_anc
        r_opp = (keys - 2) if pinky_left else 1
        in_a = ([2, 3, 4] if keys >= 9 else [2, 3]) if pinky_left else ([keys - 3, keys - 4, keys - 5] if keys >= 9 else [keys - 3, keys - 4])
        in_b = ([keys - 3, keys - 4, keys - 5] if keys >= 9 else [keys - 3, keys - 4]) if pinky_left else ([2, 3, 4] if keys >= 9 else [2, 3])
        if sub % 4 == 0:
            prefs = [p_anc, in_b[ev_in_phrase % len(in_b)], in_a[ev_in_phrase % len(in_a)], p_opp]
        elif sub % 4 == 1:
            prefs = [p_opp, in_a[ev_in_phrase % len(in_a)], in_b[(ev_in_phrase + 1) % len(in_b)], p_anc]
        elif sub % 4 == 2:
            prefs = [p_anc, r_opp, in_a[(ev_in_phrase + 1) % len(in_a)], p_opp]
        else:
            prefs = [in_b[ev_in_phrase % len(in_b)], p_anc, p_opp, in_a[ev_in_phrase % len(in_a)]]
    else:
        l_pick = left_l[ev_in_phrase % len(left_l)]
        r_pick = right_l[(ev_in_phrase + 1) % len(right_l)]
        prefs = interleave_lr([l_pick, left_l[(ev_in_phrase + 2) % len(left_l)]], [r_pick, right_l[ev_in_phrase % len(right_l)]], r_first=r_first)
        if center is not None:
            prefs.insert(min(2, len(prefs)), center)

    ring = _FALLBACK_RINGS[keys]
    ordered_ring = tuple(reversed(ring)) if bar_flip else ring
    out: list[int] = []
    for lane in (*prefs, *ordered_ring):
        li = max(0, min(keys - 1, int(lane)))
        if li not in out:
            out.append(li)
    return out


def _rearrange_tourney_release(
    notes: list[Note],
    *,
    keys: int,
    model_keys: int | None,
    bpm: float,
    offset_ms: float,
    division: int,
    timing_points,
    structure_report: dict | None,
    preserve_fln: bool,
    target_ln_ratio: float | None,
    analysis: dict | None,
    audio_shift_ms: float,
    mapper_style: str,
) -> tuple[list[Note], dict]:
    """Faithful zero-fake-note tournament Release/Coordination composer.

    Respects V32/source attack timings, chord counts, and section hierarchy (calm airy
    intro/interlude vs braided locked chorus!). Builds coordination & visual patterns
    PURELY through sculptural LN tail-length combinations (short/mid/anchor/inverse-bite)
    and balanced two-hand lane choreography — NEVER stuffing ghost taps into empty space.
    """
    import bisect

    left_set, right_set, center_lane = _hand_partition(keys)
    grid_div = max(1, int(division)) if isinstance(division, int) and division > 0 else 12
    src_keys = int(model_keys) if model_keys is not None and int(model_keys) >= 2 else max(
        keys, max((n.lane for n in notes), default=0) + 1,
    )
    redlines = _extract_redlines(timing_points, fallback_bpm=bpm, fallback_offset_ms=offset_ms)
    primary_off, primary_raw_beat = redlines[0]
    primary_work_beat, work_mult = _work_beat_for_raw(primary_raw_beat)
    mapper_profile = _mapper_choreo_profile(mapper_style)

    def local_clock(t_ms: int) -> tuple[float, float, float]:
        chosen_off, chosen_raw = redlines[0]
        for off, bms in redlines:
            if off <= t_ms + 1e-6:
                chosen_off, chosen_raw = off, bms
            else:
                break
        wbeat, _ = _work_beat_for_raw(chosen_raw)
        return chosen_off, wbeat, chosen_raw

    def grid_error(t_ms: int) -> float:
        chosen_off, _wbeat, chosen_raw = local_clock(t_ms)
        tick = chosen_raw / float(grid_div)
        return abs((t_ms - chosen_off + tick / 2.0) % tick - tick / 2.0)

    def snap_to_grid(t_ms: int, *, min_ms: int, max_ms: int, fallback: int) -> int:
        if max_ms < min_ms:
            return fallback
        chosen_off, _wbeat, chosen_raw = local_clock(t_ms)
        tick = chosen_raw / float(grid_div)
        base_k = round((t_ms - chosen_off) / tick)
        for delta in (0, -1, 1, -2, 2, -3, 3):
            cand = round(chosen_off + (base_k + delta) * tick)
            if min_ms <= cand <= max_ms and grid_error(cand) <= 0.501:
                return cand
        return fallback

    def is_same_hand_adj(a: int, b: int) -> bool:
        if abs(a - b) != 1:
            return False
        if (a in left_set and b in left_set) or (a in right_set and b in right_set):
            return True
        return center_lane is not None and (a == center_lane or b == center_lane)

    events_at: dict[int, list[Note]] = defaultdict(list)
    for note in sorted(notes, key=lambda n: (n.start, n.lane, n.end)):
        if note.start >= 0:
            events_at[int(note.start)].append(note)
    event_times = sorted(events_at)
    if not event_times:
        return [], {
            "algorithm": "v32_sculptural_rearrange_v1",
            "choreography_version": "tourney_release_v7",
            "mode": "tourney_release",
            "style_used": "tourney_release",
            "keys": keys,
            "objects": 0,
            "objects_before": len(notes),
            "v32_timestamps": 0,
            "output_timestamps": 0,
            "v32_timestamp_preserved_pct": 100.0,
        }

    sections = _build_v32_sections(
        event_times,
        events_at,
        keys=keys,
        primary_offset_ms=primary_off,
        primary_work_beat_ms=primary_work_beat,
        structure_report=structure_report,
        analysis=analysis,
        audio_shift_ms=audio_shift_ms,
    )
    sec_bounds = sorted({s["start_ms"] for s in sections} | {s["end_ms"] for s in sections})

    # Detect phrase breaks ("句中不断、句间断"): stem vocal rests (if available) + chart onset rests!
    stem_breaks_ms: list[int] = []
    if _has_musical_candidates(analysis):
        _ev_cues, stem_breaks_ms, _pickups, _arch = _build_stem_evidence_index(
            analysis, event_times, local_clock=lambda t: local_clock(t)[:2], audio_shift_ms=audio_shift_ms,
        )
    phrase_break_ms: set[int] = {int(b) for b in stem_breaks_ms}
    for i_ev in range(len(event_times) - 1):
        t_cur = event_times[i_ev]
        t_nxt = event_times[i_ev + 1]
        _off_e, wb_e, _raw_e = local_clock(t_cur)
        gap_e = t_nxt - t_cur
        if gap_e >= round(1.35 * wb_e):
            # Close active holds cleanly before the next phrase begins (never bleed across rests!)
            cut_ms = snap_to_grid(
                t_nxt - round(0.50 * wb_e),
                min_ms=t_cur + max(90, round(0.25 * wb_e)),
                max_ms=t_nxt - 75,
                fallback=t_cur,
            )
            phrase_break_ms.add(max(t_cur, cut_ms))
    all_ceilings = sorted(set(sec_bounds) | phrase_break_ms)

    # Detect genuine sparse interludes directly from onset density so they stay calm & readable!
    sec_is_sparse: dict[int, bool] = {}
    for s_idx, sec in enumerate(sections):
        dur_s = max(1.0, (sec["end_ms"] - sec["start_ms"]) / 1000.0)
        obj_cnt = sum(len(events_at[t]) for t in event_times if sec["start_ms"] <= t < sec["end_ms"])
        sec_nps = obj_cnt / dur_s
        sec_is_sparse[s_idx] = (sec["role"] in ("quiet_intro", "outro", "interlude")) or (sec["role"] == "verse" and sec_nps < 2.35)

    def section_info_at(t_ms: int) -> tuple[int, dict, bool]:
        for s_idx, sec in enumerate(sections):
            if sec["start_ms"] <= t_ms < sec["end_ms"]:
                return s_idx, sec, sec_is_sparse[s_idx]
        return len(sections) - 1, sections[-1], sec_is_sparse[len(sections) - 1]

    def sec_cap_for(start_ms: int) -> int:
        cap = event_times[-1]
        pos = bisect.bisect_right(all_ceilings, start_ms + 15)
        if pos < len(all_ceilings):
            cap = min(cap, all_ceilings[pos])
        return cap

    eff_slider = 0.80 if target_ln_ratio is None else max(0.0, min(0.95, float(target_ln_ratio)))
    pure_rice = (eff_slider <= 0.0) and (not preserve_fln)
    added_ln_mates = 0
    added_tap_mates = 0

    chorus_pool = (
        ("hand_offset_lock", "stagger_ladder", "scissor_swap", "pinky_anchor_gate", "gate_plus_pierce")
        if keys >= 8
        else ("hand_offset_lock", "stagger_ladder", "scissor_swap", "gate_plus_pierce")
    )
    verse_pool = ("airy_wave", "stagger_ladder", "hand_offset_lock", "scissor_swap")
    bar_pattern_cache: dict[int, str] = {}
    chorus_pattern_mem: dict[int, str] = {}
    phrase_ev_counter: dict[int, int] = defaultdict(int)
    pattern_counts: Counter[str] = Counter()
    pool_cursor = 0
    verse_cursor = 0
    prev_pat: str | None = None

    active_holds: list[tuple[int, int, int]] = []
    scheduled_rel: Counter[int] = Counter()
    last_start_ms: dict[int, int] = {l: -100_000 for l in range(keys)}
    last_end_ms: dict[int, int] = {l: -100_000 for l in range(keys)}
    lane_hits: dict[int, int] = {l: 0 for l in range(keys)}
    recent_lr_rows: list[tuple[int, int]] = []
    last_dom_side: str | None = None
    dom_streak = 0
    out: list[Note] = []

    def grid_cands_in_range(lo: int, hi: int) -> list[int]:
        i0 = bisect.bisect_left(event_times, lo)
        i1 = bisect.bisect_right(event_times, hi)
        cands: list[int] = []
        seen_c: set[int] = set()
        for t_ev in event_times[i0:i1]:
            err = grid_error(t_ev)
            if err <= 0.501:
                cand_t = t_ev
            elif err <= 1.05:
                cand_t = snap_to_grid(t_ev, min_ms=max(lo, t_ev - 2), max_ms=min(hi, t_ev + 2), fallback=-1)
                if cand_t < 0:
                    continue
            else:
                continue
            if cand_t not in seen_c:
                seen_c.add(cand_t)
                cands.append(cand_t)
        return cands

    def choose_release_end(
        start_ms: int,
        wb_l: float,
        *,
        sec_cap: int,
        desired_b: float,
        max_b: float,
        role_dur: str,  # "short" | "mid" | "anchor" | "rail" | "bite"
        active_snapshot: list[tuple[int, int, int]],
        row_target_end: int | None,
        forbidden_ends: set[int] = frozenset(),
    ) -> int:
        min_hold = max(90, round(0.42 * wb_l))
        lo = start_ms + min_hold
        hi = min(sec_cap, start_ms + round(max_b * wb_l))
        if hi < lo:
            lo = start_ms + max(90, round(0.25 * wb_l))
            if hi < lo:
                return start_ms
        desired_ms = start_ms + round(desired_b * wb_l)

        # Long-tail spine priority: spine_long rails NEVER snap early onto a short-pop gate!
        if (
            role_dur in ("short", "mid")
            and row_target_end is not None
            and lo <= row_target_end <= hi
            and row_target_end not in forbidden_ends
            and grid_error(row_target_end) <= 0.501
        ):
            return row_target_end

        cands = grid_cands_in_range(lo, hi)
        if cands:
            max_sim = 4 if keys <= 7 else (5 if keys <= 9 else 6)

            def score_end(t_end: int) -> tuple[float, int]:
                dur_b = (t_end - start_ms) / wb_l
                dist_pen = abs(t_end - desired_ms) / wb_l
                rel_cnt = scheduled_rel[t_end]
                survivors = sum(1 for h in active_snapshot if h[2] > t_end + 10)
                if role_dur in ("anchor", "rail", "bite"):
                    # Keep spine rails genuinely LONG (3.0-7.5b) so pops tuck cleanly underneath!
                    forb_p = 2.8 if t_end in forbidden_ends else 0.0
                    sync_p = -0.55 if (rel_cnt == 1 and survivors >= 1) else (0.9 if rel_cnt >= 2 else 0.0)
                    short_p = 2.4 if dur_b < max(1.5, desired_b * 0.72) else 0.0
                    return (dist_pen + forb_p + sync_p + short_p, -t_end)
                # Short/mid pops: crisp simultaneous release gates (vv||v|vv) under pinned rails!
                sync_bonus = (
                    -2.3 if (rel_cnt == 1 and survivors >= 1) else
                    -1.7 if (rel_cnt == 2 and survivors >= 1) else
                    -1.1 if (rel_cnt == 3 and survivors >= 1) else
                    (-0.8 if rel_cnt == 1 else (-0.3 if rel_cnt < max_sim else 1.8))
                )
                forb_p = 1.6 if t_end in forbidden_ends else 0.0
                return (dist_pen + sync_bonus + forb_p, -t_end)

            return min(cands, key=score_end)

        return snap_to_grid(desired_ms, min_ms=lo, max_ms=hi, fallback=start_ms)

    # Modeled directly on Mei Gui Hua De Zang Li (ExNeko):
    # ~24% crisp 0.50b pops | ~18% 1.00b | ~37% 1.50-2.00b | ~16% 2.50-3.50b | ~4% 4.00-7.50b spine rails!
    duration_motifs: dict[str, tuple[tuple[str, float, float], ...]] = {
        "stagger_ladder": (
            ("rail", 4.00, 5.50),
            ("short", 0.50, 0.90),
            ("anchor", 2.50, 3.75),
            ("mid", 1.50, 2.25),
        ),
        "hand_offset_lock": (
            ("rail", 4.25, 5.75),
            ("short", 0.50, 0.90),
            ("anchor", 3.00, 4.50),
            ("short", 0.50, 1.00),
        ),
        "scissor_swap": (
            ("anchor", 2.75, 4.00),
            ("mid", 1.50, 2.25),
            ("rail", 3.50, 5.00),
            ("short", 0.50, 1.00),
        ),
        "gate_plus_pierce": (
            ("rail", 4.50, 6.00),
            ("short", 0.50, 1.00),
            ("mid", 1.50, 2.00),
            ("anchor", 3.00, 4.25),
        ),
        "airy_wave": (
            ("rail", 3.50, 5.00),
            ("mid", 1.75, 2.50),
            ("anchor", 2.75, 4.00),
            ("short", 0.75, 1.25),
        ),
        "pinky_anchor_gate": (
            ("rail", 4.25, 6.00),
            ("short", 0.50, 1.00),
            ("anchor", 3.00, 4.25),
            ("mid", 1.50, 2.25),
        ),
    }

    for ev_idx, t_ms in enumerate(event_times):
        grp = events_at[t_ms]
        off_l, wb_l, _raw_b = local_clock(t_ms)
        _s_idx, sec, is_sparse = section_info_at(t_ms)
        role = sec["role"]
        is_ch = role in ("chorus", "final_chorus", "coda_chorus")
        is_climax = role == "final_chorus"
        bar_idx = math.floor((t_ms - off_l) / (wb_l * 4.0))
        sec_start_bar = math.floor((sec["start_ms"] - off_l) / (wb_l * 4.0))
        local_b = max(0, bar_idx - sec_start_bar)
        pair_idx = local_b // 2
        pair_bar = sec_start_bar + pair_idx * 2
        ev_in_phrase = phrase_ev_counter[pair_bar]
        phrase_ev_counter[pair_bar] += 1
        flip = (local_b % 2 == 1)

        if bar_idx not in bar_pattern_cache:
            if is_sparse:
                pat = "airy_wave"
            elif is_ch and pair_idx in chorus_pattern_mem and sec.get("chorus_tier", 1) >= 2:
                pat = chorus_pattern_mem[pair_idx]
            elif is_ch:
                if is_climax and keys >= 8 and (pair_idx % 2 == 1) and prev_pat != "pinky_anchor_gate":
                    pat = "pinky_anchor_gate"
                else:
                    pat = chorus_pool[pool_cursor % len(chorus_pool)]
                    pool_cursor += 1
                    if pat == prev_pat:
                        pat = chorus_pool[pool_cursor % len(chorus_pool)]
                        pool_cursor += 1
                if sec.get("chorus_tier", 1) == 1:
                    chorus_pattern_mem.setdefault(pair_idx, pat)
            else:
                pat = verse_pool[verse_cursor % len(verse_pool)]
                verse_cursor += 1
                if pat == prev_pat:
                    pat = verse_pool[verse_cursor % len(verse_pool)]
                    verse_cursor += 1
            bar_pattern_cache[pair_bar] = pat
            bar_pattern_cache[pair_bar + 1] = pat
            pattern_counts[pat] += 2
            prev_pat = pat
        pat = bar_pattern_cache[bar_idx]

        beat_pos = (t_ms - off_l) / wb_l
        local_slot = int(math.floor((beat_pos % 4.0) * 2.0)) % 8
        is_harmonic_db = abs(beat_pos % 4.0) < 0.14 or abs((beat_pos % 4.0) - 4.0) < 0.14

        releasing_now = [h for h in active_holds if h[2] <= t_ms]
        continuing_holds = [h for h in active_holds if h[2] > t_ms]
        releasing_lanes = {h[0] for h in releasing_now}
        held_lanes = {h[0] for h in continuing_holds}
        active_holds = continuing_holds
        held_lh = sum(1 for h in continuing_holds if h[0] in left_set)
        held_rh = sum(1 for h in continuing_holds if h[0] in right_set)

        # Mei Gui Hua-modeled lock capacity: deep 2-4 pinned rails across the WHOLE song (even verse/interlude!),
        # keeping max_held_per_hand=2 on 7K so >=3 balanced lanes stay open (zero [||o|||o||] traps!).
        if is_sparse:
            max_held_per_hand = 2 if keys <= 8 else 3
            bg_cap = 3 if keys <= 7 else 4
        elif not is_ch:
            max_held_per_hand = 2 if keys <= 7 else 3
            bg_cap = 4 if keys <= 7 else 5
        else:
            max_held_per_hand = 2 if keys <= 7 else 3
            bg_cap = 4 if keys <= 7 else (5 if keys <= 9 else 6)
        free_hold_slots = max(0, bg_cap - len(continuing_holds))
        hand_free_holds = max(0, max_held_per_hand - held_lh) + max(0, max_held_per_hand - held_rh)

        # MODEST, LN-ONLY chord harmony: add at most +1 LN mate on strong beats when room is open!
        # NEVER adds fake taps (any added slot that fails to sustain as an LN is dropped below!).
        raw_len = len(grp)
        mother_holds_cnt = sum(1 for n in grp if n.hold)
        is_beat = abs(beat_pos % 1.0) < 0.14 or abs((beat_pos % 1.0) - 1.0) < 0.14
        next_gap_ms = (event_times[ev_idx + 1] - t_ms) if (ev_idx + 1 < len(event_times)) else round(wb_l * 2.0)
        can_add_ln_pair = (not pure_rice) and free_hold_slots >= 2 and hand_free_holds >= 2

        if keys >= 8 and is_ch and raw_len >= 2:
            want_sz = _target_chorus_chord_size(
                raw_len,
                keys=keys,
                role=role,
                shape="release_gate_anchors" if pat == "gate_plus_pierce" else pat,
                slot=local_slot,
                is_harmonic_db=is_harmonic_db,
                mapper_profile=mapper_profile,
                work_beat_ms=wb_l,
                next_gap_ms=next_gap_ms,
            )
            target_presses = max(1, min(keys - len(continuing_holds), want_sz))
        else:
            target_presses = raw_len
            if is_sparse:
                # Sparse intro/interlude/outro: gentle +1 long-rail harmony on beats (NOT barren!)
                if raw_len == 1 and (is_harmonic_db or (is_beat and ev_idx % 2 == 0)) and next_gap_ms >= round(0.75 * wb_l) and can_add_ln_pair:
                    target_presses = 2
            elif not is_ch:
                # Verse/pre-chorus: turn sparse singles into coordinated 1L+1R long+short LN pairs!
                if raw_len == 1 and (is_harmonic_db or is_beat or ev_idx % 2 == 0) and next_gap_ms >= round(0.45 * wb_l) and can_add_ln_pair:
                    target_presses = 2
            else:
                # Chorus/final chorus: moderate +1 LN harmony (1->2 on beats, 2->3 on downbeats)
                if raw_len == 1 and (is_beat or ev_idx % 2 == 0) and next_gap_ms >= round(0.42 * wb_l) and can_add_ln_pair:
                    target_presses = 2
                elif raw_len == 2 and (is_harmonic_db or local_slot % 4 == 0) and next_gap_ms >= round(0.45 * wb_l) and free_hold_slots >= 3 and hand_free_holds >= 3:
                    target_presses = 3
            target_presses = max(1, min(keys - len(continuing_holds), target_presses))

        pref_lanes = _tourney_phrase_lanes(
            pat,
            keys=keys,
            ev_in_phrase=ev_in_phrase,
            local_slot=local_slot,
            bar_flip=flip,
            is_climax=is_climax,
            is_harmonic_db=is_harmonic_db,
            releasing_lanes=releasing_lanes,
            held_lanes=held_lanes,
        )

        # Tighter Mei Gui Hua-style release gaps (~36% within 0.50b!) while keeping ZERO minijacks!
        min_ioi_ms = round(0.47 * wb_l)
        min_gap_ms = max(75, round((0.24 if is_ch else 0.29) * wb_l))
        cur_step_lanes: set[int] = set()
        lh_tot = sum(lane_hits[x] for x in left_set)
        rh_tot = sum(lane_hits[x] for x in right_set)
        win_lh = sum(x[0] for x in recent_lr_rows[-6:])
        win_rh = sum(x[1] for x in recent_lr_rows[-6:])
        avg_hit = sum(lane_hits.values()) / max(1.0, float(keys))
        bal_pen = 1.6 if abs(lh_tot - rh_tot) >= 10 else (0.65 if abs(lh_tot - rh_tot) >= 5 else 0.12)

        def is_legal(l: int, *, strict_ioi: bool = True, strict_gap: bool = True) -> bool:
            if l in cur_step_lanes or l in held_lanes:
                return False
            g_need = min_gap_ms if strict_gap else max(75, round(0.22 * wb_l))
            if last_end_ms[l] > t_ms - g_need:
                return False
            if strict_ioi and last_start_ms[l] > t_ms - min_ioi_ms:
                return False
            na = cur_step_lanes | held_lanes | {l}
            if len(na & left_set) > len(left_set) or len(na & right_set) > len(right_set):
                return False
            return True

        chosen_lanes: list[int] = []
        for slot_i in range(max(1, target_presses)):
            pref = pref_lanes[slot_i % len(pref_lanes)]
            step_lh = sum(1 for cl in cur_step_lanes if cl in left_set)
            step_rh = sum(1 for cl in cur_step_lanes if cl in right_set)

            def score_lane(x: int) -> tuple[int, float, int, int]:
                dist = abs(x - pref) * 0.35 + (pref_lanes.index(x) * 0.28 if x in pref_lanes else 3.6)
                jack_p = 10 if (t_ms - last_start_ms[x] < min_ioi_ms) else 0
                # Light scissor release cue ONLY in chorus / pre-chorus — keep intro/interlude airy!
                coord_p = 0.0
                if not is_sparse and pat == "scissor_swap":
                    if any(is_same_hand_adj(x, rl) for rl in releasing_lanes):
                        coord_p -= 0.75
                if is_sparse:
                    # Prefer clean visual separation & avoid repeating the same lane in calm interludes!
                    if any(is_same_hand_adj(x, hl) for hl in held_lanes):
                        coord_p += 0.65
                    if last_start_ms[x] == (event_times[ev_idx - 1] if ev_idx > 0 else -1):
                        coord_p += 2.2
                    elif t_ms - last_start_ms[x] < round(2.5 * wb_l):
                        coord_p += 0.9

                # Two-hand balance: 2-key -> 1L+1R, 3-key -> 2+1 / 1+C+1, rolling alternating singles!
                row_hand_p = 0.0
                if x in left_set:
                    if step_lh > step_rh:
                        row_hand_p += 3.5 + 1.4 * (step_lh - step_rh)
                    if held_lh > held_rh:
                        row_hand_p += 0.75 * (held_lh - held_rh)
                    if win_lh > win_rh:
                        row_hand_p += 0.60 * min(5, win_lh - win_rh)
                    if last_dom_side == "L" and step_lh == step_rh:
                        row_hand_p += 1.05 + (1.20 if dom_streak >= 2 else 0.0)
                elif x in right_set:
                    if step_rh > step_lh:
                        row_hand_p += 3.5 + 1.4 * (step_rh - step_lh)
                    if held_rh > held_lh:
                        row_hand_p += 0.75 * (held_rh - held_lh)
                    if win_rh > win_lh:
                        row_hand_p += 0.60 * min(5, win_rh - win_lh)
                    if last_dom_side == "R" and step_rh == step_lh:
                        row_hand_p += 1.05 + (1.20 if dom_streak >= 2 else 0.0)
                else:
                    row_hand_p += 0.25 if (len(cur_step_lanes) == 0 and dom_streak == 0) else 0.0

                bal_p = bal_pen if ((lh_tot > rh_tot + 3 and x in left_set) or (rh_tot > lh_tot + 3 and x in right_set)) else 0.0
                under_p = max(-1.0, min(1.5, (lane_hits[x] - avg_hit) * 0.14))
                return (jack_p, dist + coord_p + row_hand_p + bal_p + under_p, lane_hits[x], x)

            cand_order = sorted(range(keys), key=score_lane)
            picked = next((c for c in cand_order if is_legal(c, strict_ioi=True, strict_gap=True)), None)
            if picked is None:
                picked = next((c for c in cand_order if is_legal(c, strict_ioi=True, strict_gap=False)), None)
            if picked is None and not cur_step_lanes:
                picked = next((c for c in cand_order if is_legal(c, strict_ioi=False, strict_gap=False)), None)
            if picked is None:
                continue
            chosen_lanes.append(picked)
            cur_step_lanes.add(picked)

        row_lp = sum(1 for l in chosen_lanes if l in left_set)
        row_rp = sum(1 for l in chosen_lanes if l in right_set)
        recent_lr_rows.append((row_lp, row_rp))
        if row_lp > row_rp:
            dom_streak = (dom_streak + 1) if last_dom_side == "L" else 1
            last_dom_side = "L"
        elif row_rp > row_lp:
            dom_streak = (dom_streak + 1) if last_dom_side == "R" else 1
            last_dom_side = "R"
        else:
            dom_streak = 0
            last_dom_side = "B" if (row_lp + row_rp) > 0 else last_dom_side

        # PURE LN DECISION: Keep mother holds + make added mates LNs + tuck crisp 0.50b pops under rails!
        extra_mates = max(0, len(chosen_lanes) - raw_len)
        if pure_rice:
            want_holds_in_row = 0
        else:
            base_holds = mother_holds_cnt + extra_mates
            if eff_slider >= 0.72 and base_holds < len(chosen_lanes):
                if is_ch:
                    base_holds = len(chosen_lanes) if (ev_idx % 5 != 4 or len(continuing_holds) <= 1) else max(base_holds, len(chosen_lanes) - 1)
                elif is_sparse:
                    # Keep lush overlapping pads/holds in intro & interlude too (never water down!)
                    base_holds = len(chosen_lanes) if (ev_idx % 3 != 2 or mother_holds_cnt > 0 or extra_mates > 0) else base_holds
                elif is_harmonic_db or ev_idx % 3 != 2:
                    base_holds = max(base_holds, len(chosen_lanes) - (0 if len(chosen_lanes) == 1 else 1))
            want_holds_in_row = min(free_hold_slots, len(chosen_lanes), base_holds)
            if mother_holds_cnt > 0 and want_holds_in_row == 0 and free_hold_slots > 0:
                want_holds_in_row = 1

        # Pick which lanes hold (balanced L/R & respecting max_held_per_hand!)
        new_h_l = 0
        new_h_r = 0
        ranked_h = sorted(
            range(len(chosen_lanes)),
            key=lambda i: (
                (held_lh - held_rh) if chosen_lanes[i] in left_set else ((held_rh - held_lh) if chosen_lanes[i] in right_set else 0),
                i,
            ),
        )
        hold_indices: list[int] = []
        for idx_h in ranked_h:
            if len(hold_indices) >= want_holds_in_row:
                break
            ln_h = chosen_lanes[idx_h]
            if ln_h in left_set and (held_lh + new_h_l) >= max_held_per_hand:
                continue
            if ln_h in right_set and (held_rh + new_h_r) >= max_held_per_hand:
                continue
            hold_indices.append(idx_h)
            if ln_h in left_set:
                new_h_l += 1
            elif ln_h in right_set:
                new_h_r += 1
        hold_set = set(hold_indices)
        ordered_hold_indices = [i for i in hold_indices if i < len(chosen_lanes)]
        sec_cap = sec_cap_for(t_ms)
        motif = duration_motifs.get(pat, duration_motifs["stagger_ladder"])

        # Pre-compute the crisp short release line for flat-gate mates inside real chords
        row_gate_end: int | None = None
        if len(ordered_hold_indices) >= 2:
            gate_end = choose_release_end(
                t_ms,
                wb_l,
                sec_cap=sec_cap,
                desired_b=0.75 if is_ch else 1.00,
                max_b=1.25 if is_ch else 1.50,
                role_dur="short",
                active_snapshot=active_holds,
                row_target_end=None,
            )
            if gate_end > t_ms:
                row_gate_end = gate_end

        # Assign distinct, LONG Mei Gui Hua LN-length combinations (never chop long mother holds!)
        for ci, lane in enumerate(chosen_lanes):
            make_hold = (ci in hold_set) and (not pure_rice)
            if make_hold:
                raw_d = max(0, grp[ci].end - grp[ci].start) if (ci < len(grp) and grp[ci].hold) else 0
                raw_d_b = raw_d / max(1.0, wb_l)
                if preserve_fln and raw_d >= 90 and grid_error(t_ms + raw_d) <= 0.501:
                    end_ms = t_ms + raw_d
                else:
                    if pat == "hand_offset_lock":
                        # Explicit L/R tail-length contrast! One hand pins 3.5-5.75b rail, other snaps 0.50-1.00b!
                        anchor_left = not flip
                        is_anc_hand = (lane in left_set) if anchor_left else (lane in right_set)
                        if is_anc_hand and (is_ch or ev_idx % 2 == 0 or len(continuing_holds) <= 1):
                            role_d, des_b, max_b = ("rail", 4.25, 5.75) if is_ch else ("anchor", 3.25, 4.75)
                        else:
                            role_d, des_b, max_b = "short", 0.50, 1.00
                    elif pat == "gate_plus_pierce" and len(ordered_hold_indices) >= 2:
                        # Mei Gui Hua move: 1-2 rails pierce 4.5-6.0b while mates drop flat at 0.50-1.00b!
                        is_pierce = (ci == ordered_hold_indices[0])
                        if is_pierce:
                            role_d, des_b, max_b = ("rail", 4.50, 6.00) if is_ch else ("anchor", 3.25, 4.75)
                        else:
                            role_d, des_b, max_b = "short", 0.50, 1.00
                    else:
                        role_d, des_b, max_b = motif[(ev_in_phrase + ci) % len(motif)]
                        if is_sparse and role_d == "rail":
                            role_d, des_b, max_b = "anchor", 3.50, 5.00
                        elif is_climax and role_d == "rail":
                            des_b, max_b = 4.75, 6.50
                        elif (not is_ch) and role_d == "rail":
                            des_b, max_b = 3.50, 5.00
                        elif (not is_ch) and role_d == "anchor":
                            des_b, max_b = 2.75, 4.00
                    # NEVER shorten an existing long mother hold (e.g. 4.00b interlude pad -> keep >=4.00b!)
                    if raw_d_b >= 1.75 and raw_d_b > des_b:
                        role_d = "rail" if raw_d_b >= 3.0 else "anchor"
                        des_b = min(7.50, raw_d_b)
                        max_b = max(max_b, min(8.50, raw_d_b + 0.50))

                    forb = (
                        {row_gate_end}
                        if (role_d in ("anchor", "rail") and row_gate_end is not None and len(ordered_hold_indices) >= 2)
                        else frozenset()
                    )
                    end_ms = choose_release_end(
                        t_ms,
                        wb_l,
                        sec_cap=sec_cap,
                        desired_b=des_b,
                        max_b=max_b,
                        role_dur=role_d,
                        active_snapshot=active_holds,
                        row_target_end=(row_gate_end if role_d in ("short", "mid") else None),
                        forbidden_ends=forb,
                    )
                if end_ms - t_ms < 90 or grid_error(end_ms) > 0.501:
                    end_ms = t_ms
            else:
                end_ms = t_ms
            # IRON LAW: NEVER emit an added fake tap! Added harmony mates MUST sustain as real LNs.
            if ci >= raw_len and end_ms <= t_ms:
                continue
            if ci >= raw_len:
                if end_ms > t_ms:
                    added_ln_mates += 1
                else:
                    added_tap_mates += 1
            out.append(Note(start=t_ms, end=end_ms, lane=lane, raw=""))
            last_start_ms[lane] = t_ms
            last_end_ms[lane] = max(last_end_ms[lane], end_ms)
            lane_hits[lane] += 1
            if end_ms > t_ms:
                active_holds.append((lane, t_ms, end_ms))
                scheduled_rel[end_ms] += 1

    out.sort(key=lambda n: (n.start, n.lane, n.end))
    val = validate(out, keys)
    if not val["valid"]:
        raise RuntimeError("赛图放手模式未能通过基础结构校验：" + val["issues"][0])

    metrics = _compute_composition_metrics(
        out, keys=keys, work_beat_ms=primary_work_beat, sections=sections,
    )
    out_times = {n.start for n in out}
    preserved_pct = round(100.0 * len(out_times & set(event_times)) / max(1, len(event_times)), 1)
    holds = [n for n in out if n.hold]
    ends_map: dict[int, set[int]] = defaultdict(set)
    rows_out: dict[int, list[Note]] = defaultdict(list)
    for n in out:
        rows_out[n.start].append(n)
        if n.hold:
            ends_map[n.end].add(n.lane)
    sim_rel_pct = round(
        100.0 * sum(len(v) for v in ends_map.values() if len(v) >= 2) / max(1, len(holds)), 1,
    )
    all_ln_rows = sum(1 for grp_r in rows_out.values() if all(x.hold for x in grp_r))
    mix_rows = sum(1 for grp_r in rows_out.values() if any(x.hold for x in grp_r) and not all(x.hold for x in grp_r))
    tap_rows = len(rows_out) - all_ln_rows - mix_rows
    n_rows = max(1, len(rows_out))
    cp = compute_coordination_load_profile(out, keys=keys, work_beat_ms=primary_work_beat)
    raws = [p["raw_load"] for p in cp]
    effs = [p["eff_load"] for p in cp]
    mean_e = sum(effs) / max(1, len(effs))
    eff_std = round(math.sqrt(sum((e - mean_e) ** 2 for e in effs) / max(1, len(effs))), 2)
    by_t_cnt = {t: len(grp_r) for t, grp_r in rows_out.items()}
    adj_rows = 0
    adj_vs_hold_rows = 0
    scissor_rows = 0
    same_hand_lock_rows = 0
    bg_zero_rows = 0
    asymm_rows = 0
    pinky_indep = 0
    for t_r, grp_r in rows_out.items():
        ls = {x.lane for x in grp_r}
        act_h = {h.lane for h in holds if h.start < t_r - 10 and h.end > t_r + 10}
        rel_h = {h.lane for h in holds if abs(h.end - t_r) <= 10}
        if not act_h:
            bg_zero_rows += 1
        if any(is_same_hand_adj(a, b) for a in ls for b in ls if a < b):
            adj_rows += 1
        if any(is_same_hand_adj(p, h) for p in ls for h in act_h):
            adj_vs_hold_rows += 1
        if any(is_same_hand_adj(p, r) for p in ls for r in rel_h):
            scissor_rows += 1
        if act_h and any((p in left_set and any(h in left_set for h in act_h)) or (p in right_set and any(h in right_set for h in act_h)) for p in ls):
            same_hand_lock_rows += 1
        lh_a = sum(1 for x in (act_h | ls) if x in left_set)
        rh_a = sum(1 for x in (act_h | ls) if x in right_set)
        if max(lh_a, rh_a) >= 2 and abs(lh_a - rh_a) >= 2:
            asymm_rows += 1
        if keys >= 8:
            if 0 in ls and 1 not in ls:
                pinky_indep += 1
            if (keys - 1) in ls and (keys - 2) not in ls:
                pinky_indep += 1
    ch_hold_rows = [grp_r for grp_r in rows_out.values() if sum(x.hold for x in grp_r) >= 2]
    mixed_len_pct = round(
        100.0 * sum(1 for grp_r in ch_hold_rows if len({x.end for x in grp_r if x.hold}) >= 2) / max(1, len(ch_hold_rows)),
        1,
    )
    avg_ln_beats = round(
        sum((n.end - n.start) / local_clock(n.start)[1] for n in holds) / max(1, len(holds)), 2,
    ) if holds else 0.0
    elastic_short = sum(1 for n in holds if ((n.end - n.start) / local_clock(n.start)[1]) < 0.5)
    report = {
        "algorithm": "v32_sculptural_rearrange_v1",
        "choreography_version": "tourney_release_v7",
        "mode": "tourney_release",
        "style_used": "tourney_release",
        "mapper_style": str(mapper_style or "auto"),
        "status": "applied",
        "keys": keys,
        "model_keys": src_keys,
        "objects_before": len(notes),
        "objects_after": len(out),
        "added_ln_mates": added_ln_mates,
        "added_tap_mates": added_tap_mates,
        "phrase_break_count": len(phrase_break_ms),
        "work_bpm": round(60000.0 / primary_work_beat, 3),
        "work_multiplier": work_mult,
        "v32_timestamps": len(event_times),
        "output_timestamps": len(out_times),
        "v32_timestamp_preserved_pct": preserved_pct,
        "target_ln_ratio": target_ln_ratio,
        "ln_decision_source": "tourney_release_mei_gui_hua_v7",
        "avg_ln_beats": avg_ln_beats,
        "elastic_short_ln_count": elastic_short,
        "sim_rel_pct": sim_rel_pct,
        "mixed_len_hold_chord_pct": mixed_len_pct,
        "bg_zero_pct": round(100.0 * bg_zero_rows / n_rows, 1),
        "adj_vs_hold_pct": round(100.0 * adj_vs_hold_rows / n_rows, 1),
        "scissor_pct": round(100.0 * scissor_rows / n_rows, 1),
        "same_hand_lock_pct": round(100.0 * same_hand_lock_rows / n_rows, 1),
        "asymm_row_pct": round(100.0 * asymm_rows / n_rows, 1),
        "all_ln_row_pct": round(100.0 * all_ln_rows / n_rows, 1),
        "mix_row_pct": round(100.0 * mix_rows / n_rows, 1),
        "all_tap_row_pct": round(100.0 * tap_rows / n_rows, 1),
        "same_hand_adj_pct": round(100.0 * adj_rows / n_rows, 1),
        "max_raw_load": round(max(raws, default=0.0), 1),
        "eff_load_std": eff_std,
        "max_chord": max(by_t_cnt.values(), default=0),
        "chords_5plus_pct": round(100.0 * sum(1 for c in by_t_cnt.values() if c >= 5) / n_rows, 1),
        "chords_7plus_count": sum(1 for c in by_t_cnt.values() if c >= 7),
        "pinky_solo_or_indep_count": pinky_indep,
        "final_chorus_lifted_notes": 0,
        "tourney_pattern_counts": dict(sorted(pattern_counts.items())),
        "attacks_preserved": preserved_pct >= 99.0,
        "lanes_reassigned": len(out),
        "minijack_repairs": 0,
        "legato_extensions": 0,
        "release_handover": {
            "lane_handover_repairs": 0,
            "shortened_lns": 0,
            "release_alignments": sum(1 for v in ends_map.values() if len(v) >= 2),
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
        **metrics,
    }
    return out, report

