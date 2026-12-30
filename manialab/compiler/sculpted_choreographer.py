"""Rhythm-locked section-level sculpted LN choreographer (6–10K generic).

Core design (Ticket #36):
- **Axis 1 (LOCKED)**: preserves exact native V32 + 5-stem onset timestamps,
  accent hierarchy (0..4), sustain intent, pitch direction, and breath pockets.
- **Axis 2 (RE-CHOREOGRAPHED)**: replaces V32's tangled low-star lane assignments
  and overly long holds across cohesive 4–8 bar sections with 6 distinct,
  immediately legible LN grammars:
    1. ``rice_hybrid_groove``      — crisp lower-LN (35–48%) groove for verse B.
    2. ``prechorus_lock_buildup``  — one-hand anchor rail + free-hand buildup
                                     ending in a convergent flat release gate.
    3. ``wave_pillar_sea``         — short-bullet wave staircase (parallel
                                     diagonal release bands) pierced by 1–2
                                     structural long pillars.
    4. ``hand_block_fan``          — alternating L/R 3-lane hand blocks with
                                     monotonic fan-wing staggered releases.
    5. ``sculpt_contrast_suite``   — isolated 2–4 bar mirror-landmark frames
                                     with outer/inner hybrid texture flipping,
                                     breath cutouts, and rice mini-stairs.
    6. ``climax_dump_release``     — dense 1.2–2.0 step short-bullet climax with
                                     option-A 1/8 jagged tails & safe 1/8 rolls.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import random
from typing import Any

from ..domain import Note
from ..mania_schema import hand_partition


GRAMMAR_NAMES = (
    "rice_hybrid_groove",
    "prechorus_lock_buildup",
    "wave_pillar_sea",
    "hand_block_fan",
    "sculpt_contrast_suite",
    "climax_dump_release",
)


@dataclass
class BeatSlot:
    time_ms: int
    bar: int
    step: int  # 0..bar_steps-1 for 1/4 grid; -1 for off-grid native 1/8
    native_count: int
    native_ln_count: int
    native_max_dur_ms: int
    accent_level: int  # 0=rest/breath, 1=active flow, 2=melody, 3=strong accent, 4=climax/drop
    pitch_dir: int  # -1, 0, +1
    hf_flux: float
    sustain_ratio: float


def _in_pockets(t_ms: int, pockets: list[tuple[int, int]] | None) -> bool:
    if not pockets:
        return False
    for p0, p1 in pockets:
        if (p0 + 5) < t_ms < (p1 - 5):
            return True
    return False


def _local_radar_stats(
    radar: dict[str, Any] | None,
    t_ms: int,
    *,
    win_ms: float = 30.0,
) -> tuple[float, float, float, float]:
    """Return (rms_rel, flux_rel, hf_flux_rel, sustain_ratio) at ``t_ms``."""
    if radar is None:
        return 0.65, 1.0, 0.9, 1.0
    hop_ms = float(radar["hop_ms"])
    mix_env = radar["mix_env"]
    flux = radar["flux"]
    hf_flux = radar.get("hf_flux")
    p70 = max(1e-4, float(radar.get("p70") or 0.1))
    i0 = max(0, int((t_ms - win_ms) / hop_ms))
    i1 = min(len(mix_env), int((t_ms + win_ms) / hop_ms) + 1)
    if i1 <= i0:
        return 0.0, 0.0, 0.0, 0.5
    r = float(mix_env[i0:i1].mean())
    rms_rel = min(2.0, r / p70)
    flux_rel = float(flux[i0:i1].max()) if i1 <= len(flux) else 0.0
    hf_rel = float(hf_flux[i0:i1].max()) if (hf_flux is not None and i1 <= len(hf_flux)) else flux_rel
    j0 = max(0, int((t_ms + 60.0) / hop_ms))
    j1 = min(len(mix_env), int((t_ms + 260.0) / hop_ms) + 1)
    sust = (float(mix_env[j0:j1].mean()) / max(p70 * 0.12, r)) if j1 > j0 else 0.8
    return rms_rel, flux_rel, hf_rel, min(2.0, sust)


def extract_rhythm_skeleton(
    base_notes: list[Note],
    *,
    start_bar: int,
    end_bar: int,
    bpm: float,
    offset_ms: float = 0.0,
    meter: int = 4,
    division: int = 4,
    radar: dict[str, Any] | None = None,
    pitch_map: dict[tuple[int, int], str] | None = None,
    breath_pockets: list[tuple[int, int]] | None = None,
    include_flow_slots: bool = True,
    is_synth_kick_only: bool = False,
) -> list[BeatSlot]:
    """Extract locked onset timestamps and accent weights across ``[start_bar, end_bar)``."""
    beat_ms = 60000.0 / max(10.0, float(bpm))
    step_ms = beat_ms / max(1, int(division))
    bar_steps = max(4, int(meter) * int(division))
    bar_ms = beat_ms * max(1, int(meter))
    w0 = offset_ms + start_bar * bar_ms
    w1 = offset_ms + end_bar * bar_ms
    half_b = beat_ms * 0.5
    pm = pitch_map or {}

    # Group native notes inside the window into tight timestamp rows (±16ms).
    in_win = sorted(
        [n for n in base_notes if w0 - 20.0 <= n.start < w1 - 15.0],
        key=lambda n: (n.start, n.lane, n.end),
    )
    nat_rows: list[tuple[int, list[Note]]] = []
    for n in in_win:
        if not nat_rows or n.start - nat_rows[-1][0] > 16:
            nat_rows.append((int(n.start), [n]))
        else:
            nat_rows[-1][1].append(n)

    slots: list[BeatSlot] = []
    covered_ts: list[int] = []
    for t_ms, grp in nat_rows:
        if _in_pockets(t_ms, breath_pockets):
            continue
        b_idx = max(start_bar, min(end_bar - 1, int((t_ms - offset_ms) // max(1.0, bar_ms))))
        s_idx = int(round((t_ms - offset_ms - b_idx * bar_ms) / step_ms))
        s_idx = max(0, min(bar_steps - 1, s_idx))
        rms_r, flux_r, hf_r, sust_r = _local_radar_stats(radar, t_ms)
        rem_h = (t_ms - offset_ms) % half_b
        is_strong = min(rem_h, half_b - rem_h) <= 22.0
        n_cnt = len(grp)
        n_ln = sum(1 for x in grp if x.end > x.start)
        max_dur = max((x.end - x.start) for x in grp)
        if s_idx == 0 and (flux_r >= 1.15 or n_cnt >= 3):
            accent = 4
        elif is_strong and (n_cnt >= 2 or flux_r >= 0.85 or s_idx % division == 0):
            accent = 3
        else:
            accent = 2
        p_tok = pm.get((b_idx, s_idx), "")
        p_dir = 1 if p_tok.endswith("↑") else (-1 if p_tok.endswith("↓") else 0)
        slots.append(BeatSlot(
            time_ms=t_ms,
            bar=b_idx,
            step=s_idx,
            native_count=n_cnt,
            native_ln_count=n_ln,
            native_max_dur_ms=max_dur,
            accent_level=accent,
            pitch_dir=p_dir,
            hf_flux=hf_r,
            sustain_ratio=sust_r,
        ))
        covered_ts.append(t_ms)

    # Optional active background 1/4 grid slots (only for high_diff mode, never synth kick-only blind fill).
    if include_flow_slots:
        for b in range(start_bar, end_bar):
            b0 = offset_ms + b * bar_ms
            for s in range(bar_steps):
                t_ms = int(round(b0 + s * step_ms))
                if _in_pockets(t_ms, breath_pockets):
                    continue
                if any(abs(ct - t_ms) <= 22 for ct in covered_ts):
                    continue
                rms_r, flux_r, hf_r, sust_r = _local_radar_stats(radar, t_ms)
                if radar is not None:
                    sil = float(radar.get("silence_thr") or 0.0)
                    p70 = float(radar.get("p70") or 0.1)
                    if rms_r * p70 < sil * 1.4:
                        continue
                    if is_synth_kick_only and flux_r < float(radar.get("onset_thr") or 0.08):
                        continue
                p_tok = pm.get((b, s), "")
                p_dir = 1 if p_tok.endswith("↑") else (-1 if p_tok.endswith("↓") else 0)
                slots.append(BeatSlot(
                    time_ms=t_ms,
                    bar=b,
                    step=s,
                    native_count=0,
                    native_ln_count=0,
                    native_max_dur_ms=0,
                    accent_level=1,
                    pitch_dir=p_dir,
                    hf_flux=hf_r,
                    sustain_ratio=sust_r,
                ))

    slots.sort(key=lambda sl: sl.time_ms)
    return slots


def _structural_pillars(keys: int) -> list[int]:
    if keys <= 5:
        return [0, keys - 1]
    out = [0, keys - 1]
    if keys % 2 == 1:
        out.append(keys // 2)
    return sorted(set(out))


def _clamp_end_for_pockets(start_ms: int, end_ms: int, pockets: list[tuple[int, int]] | None) -> int:
    if end_ms <= start_ms or not pockets:
        return end_ms
    for p0, _p1 in pockets:
        if start_ms < p0 < end_ms:
            end_ms = p0
    return end_ms if end_ms >= start_ms + 55 else start_ms


def choreograph_section(
    base_notes: list[Note],
    *,
    start_bar: int,
    end_bar: int,
    grammar: str,
    keys: int,
    bpm: float,
    offset_ms: float = 0.0,
    meter: int = 4,
    division: int = 4,
    intensity: float = 0.78,
    target_density_mode: str = "high_diff",
    radar: dict[str, Any] | None = None,
    pitch_map: dict[tuple[int, int], str] | None = None,
    breath_pockets: list[tuple[int, int]] | None = None,
    is_synth_kick_only: bool = False,
    seed: int = 0,
    hand_bias_state: list[int] | None = None,
) -> tuple[list[Note], dict[str, Any]]:
    """Re-choreograph ``[start_bar, end_bar)`` using locked onsets & one cohesive LN grammar.

    ``hand_bias_state`` is an optional mutable ``[left_count, right_count]`` accumulator
    shared across consecutive sections to keep whole-song hand balance strictly ~50/50.
    """
    if grammar not in GRAMMAR_NAMES:
        grammar = "wave_pillar_sea"
    rng = random.Random(seed + start_bar * 31)
    beat_ms = 60000.0 / max(10.0, float(bpm))
    step_ms = beat_ms / max(1, int(division))
    half_step = step_ms * 0.5
    bar_ms = beat_ms * max(1, int(meter))
    bar_steps = max(4, int(meter) * int(division))
    w_end = int(round(offset_ms + end_bar * bar_ms))

    left_set, right_set, center_lane = hand_partition(keys)
    center_set = {center_lane} if center_lane is not None else set()
    left_lanes = sorted(left_set)
    right_lanes = sorted(right_set)
    pillars = _structural_pillars(keys)
    hand_cap = 3 if keys <= 7 else 4
    min_same_lane_gap = max(55, int(round(step_ms * 0.55)))
    min_jack_gap = max(165, int(round(step_ms * 1.65)))
    is_normal = (target_density_mode == "normal")
    jagged_prob = 0.0 if is_normal else min(0.45, 0.24 + intensity * 0.21)

    slots = extract_rhythm_skeleton(
        base_notes,
        start_bar=start_bar,
        end_bar=end_bar,
        bpm=bpm,
        offset_ms=offset_ms,
        meter=meter,
        division=division,
        radar=radar,
        pitch_map=pitch_map,
        breath_pockets=breath_pockets,
        include_flow_slots=(not is_normal),
        is_synth_kick_only=is_synth_kick_only,
    )
    if not slots:
        return [], {"grammar": grammar, "added_dump_notes": 0, "convergent_aligned": 0, "fan_shaped": 0}

    hb = hand_bias_state if (hand_bias_state is not None and len(hand_bias_state) == 2) else [0, 0]
    lane_last_end: list[int] = [-100000] * keys
    lane_last_start: list[int] = [-100000] * keys
    lane_counts: list[int] = [0] * keys
    out: list[Note] = []
    added_dump = 0
    fan_shaped = 0
    convergent_aligned = 0

    def _active_hand_counts(t_ms: int, used_now: set[int]) -> tuple[int, int]:
        lc = sum(1 for l in used_now if l in left_set)
        rc = sum(1 for l in used_now if l in right_set)
        for l in range(keys):
            if l in used_now:
                continue
            if lane_last_end[l] > t_ms + 2:
                if l in left_set:
                    lc += 1
                elif l in right_set:
                    rc += 1
        return lc, rc

    def _can_place(lane: int, t_ms: int, used_now: set[int], *, allow_tight: bool = False) -> bool:
        if lane in used_now or not (0 <= lane < keys):
            return False
        if t_ms - lane_last_start[lane] < min_jack_gap:
            return False
        gap = min_same_lane_gap if not allow_tight else max(42, int(step_ms * 0.42))
        if lane_last_end[lane] + gap > t_ms:
            return False
        lc, rc = _active_hand_counts(t_ms, used_now)
        if lane in left_set and lc >= hand_cap:
            return False
        if lane in right_set and rc >= hand_cap:
            return False
        return True

    def _place(lane: int, t_ms: int, end_ms: int, source: str, used_now: set[int]) -> None:
        e_clamped = _clamp_end_for_pockets(t_ms, min(int(end_ms), w_end - min_same_lane_gap), breath_pockets)
        if e_clamped < t_ms + 55:
            e_clamped = t_ms
        out.append(Note(start=t_ms, end=e_clamped, lane=lane, strength=0.92, source=source))
        lane_last_start[lane] = t_ms
        lane_last_end[lane] = e_clamped
        lane_counts[lane] += 1
        used_now.add(lane)
        if lane in left_set:
            hb[0] += 1
        elif lane in right_set:
            hb[1] += 1

    def _pick_balanced(pool: list[int], t_ms: int, used_now: set[int]) -> int | None:
        free = [l for l in pool if _can_place(l, t_ms, used_now)]
        if not free:
            free = [l for l in range(keys) if _can_place(l, t_ms, used_now)]
        if not free:
            return None
        free.sort(key=lambda l: (
            0 if ((hb[0] <= hb[1] and l in left_set) or (hb[1] < hb[0] and l in right_set)) else 1,
            lane_counts[l],
        ))
        return free[0]

    def _maybe_jag_dur(base_steps: float, allow_jag: bool = True) -> int:
        # Clean integer 1/4 tail by default; option-A jagged 1/8 tail only at jagged_prob!
        clean_steps = float(max(1, round(base_steps)))
        if allow_jag and jagged_prob > 0 and rng.random() < jagged_prob:
            return int(round(max(1.0, clean_steps + rng.choice((-0.5, 0.5))) * step_ms))
        return int(round(clean_steps * step_ms))

    # Next-slot timestamp lookup for natural density throttling.
    slot_cursor = 0
    wave_pos = 0 if hb[0] <= hb[1] else (keys - 1)
    wave_dir = 1 if wave_pos == 0 else -1
    block_side = 0 if hb[0] <= hb[1] else 1
    bar_lns_for_conv: dict[int, list[int]] = defaultdict(list)

    for idx_sl, sl in enumerate(slots):
        t_ms = sl.time_ms
        b_rel = sl.bar - start_bar
        is_last_bar = (sl.bar == end_bar - 1)
        used_now: set[int] = set()

        # Skip low-intensity background flow slots in high-diff when intensity is low.
        if sl.accent_level == 1:
            if intensity < 0.30 and sl.step % 4 != 0:
                continue
            if intensity < 0.58 and sl.step % 2 != 0:
                continue

        # ---------------- Grammar 1: rice_hybrid_groove (verse B) ----------------
        if grammar == "rice_hybrid_groove":
            if is_normal:
                target_k = max(1, min(keys - 1, sl.native_count))
            elif sl.accent_level >= 3:
                target_k = 2 if intensity < 0.55 else 3
            else:
                target_k = 1
            mode_outer = ((b_rel // 2) % 2 == 0)
            mid = (keys - 1) / 2.0
            for k_i in range(target_k):
                if k_i == 0:
                    if sl.pitch_dir != 0:
                        wave_dir = sl.pitch_dir
                    wave_pos = (wave_pos + wave_dir) % keys
                    order = [wave_pos] + [l for l in range(keys) if l != wave_pos]
                else:
                    order = list(right_lanes if (hb[0] > hb[1]) else left_lanes) + list(range(keys))
                lp = _pick_balanced(order, t_ms, used_now)
                if lp is None:
                    break
                # Keep LN low (35-48%) for sharp contrast with LN-heavy choruses!
                is_ln_slot = (sl.accent_level >= 3 and (
                    (abs(lp - mid) > 1.2) if mode_outer else (abs(lp - mid) <= 1.2)
                ))
                end_ms = (t_ms + int(round(2.0 * step_ms))) if is_ln_slot else t_ms
                _place(lp, t_ms, end_ms, "ch_rice_groove", used_now)

        # ---------------- Grammar 2: prechorus_lock_buildup ----------------
        elif grammar == "prechorus_lock_buildup":
            anchor_left = ((b_rel // 2) % 2 == 0)
            anchor_pool = [0, 1] if anchor_left else [keys - 2, keys - 1]
            melody_pool = sorted(set(range(keys)) - set(anchor_pool))
            if is_normal:
                target_k = max(1, min(keys - 1, sl.native_count))
            elif sl.accent_level >= 3:
                target_k = 2 if intensity < 0.6 else 3
            else:
                target_k = 1

            # Place 1 sustained anchor pillar on downbeat (beat 0) of each bar!
            if sl.step == 0 and not is_last_bar:
                ap = _pick_balanced(anchor_pool, t_ms, used_now)
                if ap is not None:
                    _place(ap, t_ms, t_ms + int(round(beat_ms * 1.75)), "ch_prechorus_anchor", used_now)
                    target_k -= 1
            for _ in range(max(0, target_k)):
                if sl.pitch_dir != 0:
                    wave_dir = sl.pitch_dir
                wave_pos = max(0, min(len(melody_pool) - 1, (wave_pos + wave_dir) % max(1, len(melody_pool))))
                ordered_m = melody_pool[wave_pos:] + melody_pool[:wave_pos]
                lp = _pick_balanced(ordered_m, t_ms, used_now)
                if lp is None:
                    break
                if is_last_bar and sl.step >= bar_steps - 8:
                    # Short stepped LNs to be aligned by convergent flat release!
                    _place(lp, t_ms, t_ms + int(round(step_ms * 2.0)), "ch_prechorus_conv", used_now)
                    bar_lns_for_conv[sl.bar].append(len(out) - 1)
                else:
                    end_ms = (t_ms + int(round(step_ms * 2.0))) if (sl.accent_level >= 3 and rng.random() < 0.55) else t_ms
                    _place(lp, t_ms, end_ms, "ch_prechorus_flow", used_now)

        # ---------------- Grammar 3: wave_pillar_sea ----------------
        elif grammar == "wave_pillar_sea":
            if is_normal:
                target_k = max(1, min(keys - 1, sl.native_count))
            elif sl.accent_level >= 4:
                target_k = 4 if (intensity >= 0.72 and keys >= 7) else 3
            elif sl.accent_level >= 3:
                target_k = 3 if intensity >= 0.45 else 2
            else:
                target_k = 2 if (intensity >= 0.85 and sl.step % 4 == 0) else 1

            # Smooth adjacent wave roll (parallel diagonal release band!)
            if sl.pitch_dir != 0 and sl.step % 2 == 0:
                wave_dir = sl.pitch_dir
            if wave_pos <= 0:
                wave_dir = 1
            elif wave_pos >= keys - 1:
                wave_dir = -1
            wave_pos = max(0, min(keys - 1, wave_pos + wave_dir))
            wave_order = [wave_pos] + [((wave_pos + k) % keys) for k in range(1, keys)]

            for k_i in range(target_k):
                if k_i == 0:
                    lp = next((l for l in wave_order if _can_place(l, t_ms, used_now)), None)
                else:
                    lp = _pick_balanced(
                        [l for l in range(keys) if l != wave_pos and abs(l - wave_pos) >= 2],
                        t_ms, used_now,
                    )
                if lp is None:
                    break
                # Structural pillar piercing every 4 steps on pillar lanes!
                if lp in pillars and (sl.step % 4 == 0) and (sl.sustain_ratio >= 0.78 or radar is None):
                    end_ms = t_ms + int(round(step_ms * 4.0))
                elif (k_i >= 1 and sl.accent_level >= 3 and not is_normal and rng.random() < 0.40) or (sl.accent_level == 1 and sl.step % 2 == 1 and not is_normal):
                    end_ms = t_ms  # crisp hybrid rice note inside chord or off-beat flow!
                else:
                    # Unified short bullet length (2.0 steps clean 1/4, occasional 1/8 jagged)
                    end_ms = t_ms + _maybe_jag_dur(2.0, allow_jag=(sl.step % 4 != 0))
                _place(lp, t_ms, end_ms, "ch_wave_pillar", used_now)

        # ---------------- Grammar 4: hand_block_fan ----------------
        elif grammar == "hand_block_fan":
            if sl.accent_level >= 3:
                block_side = 0 if hb[0] <= hb[1] else (1 if hb[1] < hb[0] else (1 - block_side))
            active_block = left_lanes[:3] if block_side == 0 else right_lanes[-3:]
            other_block = right_lanes[-3:] if block_side == 0 else left_lanes[:3]
            if is_normal:
                target_k = max(1, min(keys - 1, sl.native_count))
            elif sl.accent_level >= 4:
                target_k = min(4, len(active_block) + 1)
            elif sl.accent_level >= 3:
                target_k = min(3, len(active_block)) if intensity >= 0.45 else 2
            else:
                target_k = 1

            placed_block: list[tuple[int, int]] = []
            if target_k >= 2 and sl.accent_level >= 3:
                # 3-lane hand block with monotonic FAN-WING staggered releases (齐按梯放)!
                fan_lanes = active_block if block_side == 0 else list(reversed(active_block))
                free_fan = [l for l in fan_lanes if _can_place(l, t_ms, used_now)]
                picks = free_fan[:target_k]
                if len(picks) < target_k:
                    for extra in other_block + sorted(center_set):
                        if len(picks) >= target_k:
                            break
                        if extra not in picks and _can_place(extra, t_ms, used_now):
                            picks.append(extra)
                fan_step = half_step if (intensity >= 0.60 and rng.random() < jagged_prob) else step_ms
                for f_i, lp in enumerate(picks):
                    if f_i == 0 and len(picks) >= 4 and not is_normal:
                        _place(lp, t_ms, t_ms, "ch_hand_fan_rice", used_now)
                    else:
                        dur_f = int(round(step_ms * 2.0 + f_i * fan_step))
                        _place(lp, t_ms, t_ms + dur_f, "ch_hand_fan", used_now)
                        placed_block.append((lp, len(out) - 1))
                if len(placed_block) >= 3:
                    fan_shaped += 1
            else:
                pool = other_block + sorted(center_set) + active_block
                lp = _pick_balanced(pool, t_ms, used_now)
                if lp is not None:
                    end_ms = t_ms if (not is_normal and sl.accent_level == 1 and rng.random() < 0.45) else (t_ms + _maybe_jag_dur(2.0))
                    _place(lp, t_ms, end_ms, "ch_hand_fan_flow", used_now)

        # ---------------- Grammar 5: sculpt_contrast_suite (2-4 bars) ----------------
        elif grammar == "sculpt_contrast_suite":
            # Bars 0..1: mirror-symmetric hybrid frame (flips outer_ln <-> inner_ln per beat/bar!)
            # Bar 2+: clean negative space breath + crisp rice mini-stair / diamond + flat wall
            if b_rel <= 1 and sl.accent_level >= 3:
                # Choose 1-3 mirror pairs (within hand_cap!)
                pairs = [(i, keys - 1 - i) for i in range(keys // 2)]
                use_pairs = pairs[:2] if (sl.accent_level == 3 or is_normal) else pairs[:3]
                outer_ln = ((b_rel + (sl.step // 4)) % 2 == 0)
                for p_idx, (l_a, l_b) in enumerate(use_pairs):
                    if _can_place(l_a, t_ms, used_now) and _can_place(l_b, t_ms, used_now):
                        want_ln = (p_idx == 0) if outer_ln else (p_idx != 0)
                        end_ms = (t_ms + int(round(step_ms * 2.0))) if want_ln else t_ms
                        _place(l_a, t_ms, end_ms, "ch_sculpt_mirror", used_now)
                        _place(l_b, t_ms, end_ms, "ch_sculpt_mirror", used_now)
                if not used_now:
                    lp = _pick_balanced(list(range(keys)), t_ms, used_now)
                    if lp is not None:
                        _place(lp, t_ms, t_ms, "ch_sculpt_mirror", used_now)
            elif b_rel >= 2 and sl.step in (6, 7):
                # Keep subtle breathing pause inside contrast suite if non-native flow slot
                if sl.accent_level >= 2:
                    lp = _pick_balanced(sorted(center_set) + [2, keys - 3], t_ms, used_now)
                    if lp is not None:
                        _place(lp, t_ms, t_ms, "ch_sculpt_rice", used_now)
            elif b_rel >= 2 and sl.accent_level >= 4 and not is_normal:
                # Exclamation flat wall (capped to hand_cap * 2 <= 6)
                for lp in range(keys):
                    if _can_place(lp, t_ms, used_now):
                        _place(lp, t_ms, t_ms + int(round(step_ms * 2.0)), "ch_sculpt_wall", used_now)
            else:
                # Crisp pure-rice mini-staircase / diamond
                lp = _pick_balanced(sorted(center_set) + [2, keys - 3, 1, keys - 2], t_ms, used_now)
                if lp is not None:
                    end_ms = t_ms if (b_rel >= 2 or sl.accent_level <= 2) else (t_ms + int(round(step_ms * 1.5)))
                    _place(lp, t_ms, end_ms, "ch_sculpt_rice", used_now)

        # ---------------- Grammar 6: climax_dump_release (final chorus 8.2-9.0★) ----------------
        else:
            if is_normal:
                target_k = max(1, min(keys - 1, sl.native_count))
            elif sl.accent_level >= 4:
                target_k = 4 if keys <= 7 else 5
            elif sl.accent_level >= 3:
                target_k = 3 if intensity >= 0.45 else 2
            else:
                target_k = 2 if (intensity >= 0.78 and sl.step % 4 == 0) else 1

            # Alternating wave/hand-block core with short 1.3-2.0 step bullets + option-A jagged tails!
            if sl.step % 8 < 4:
                wave_pos = max(0, min(keys - 1, wave_pos + wave_dir))
                if wave_pos in (0, keys - 1):
                    wave_dir = -wave_dir
                order = [wave_pos] + [((wave_pos + k) % keys) for k in range(1, keys)]
            else:
                block_side = 1 - block_side
                order = (left_lanes if block_side == 0 else right_lanes) + list(range(keys))

            for k_i in range(target_k):
                lp = _pick_balanced(order if k_i == 0 else list(range(keys)), t_ms, used_now)
                if lp is None:
                    break
                # Crisp hybrid rice on 3rd/4th chord note!
                if k_i >= 2 and not is_normal and rng.random() < 0.55:
                    end_ms = t_ms
                else:
                    end_ms = t_ms + _maybe_jag_dur(1.4 if intensity >= 0.72 else 1.8, allow_jag=True)
                _place(lp, t_ms, end_ms, "ch_climax_bullet", used_now)

            # Safe 1/8 rolling Dump accent in climax (strictly non-synth-kick-only & jack-free!)
            if (not is_normal) and (not is_synth_kick_only) and intensity >= 0.42 and sl.accent_level >= 2:
                t_e8 = int(round(t_ms + half_step))
                if t_e8 < w_end - min_same_lane_gap and not _in_pockets(t_e8, breath_pockets):
                    nxt_slot_t = slots[idx_sl + 1].time_ms if idx_sl + 1 < len(slots) else w_end
                    if nxt_slot_t - t_e8 >= int(round(half_step * 0.7)):
                        used_e8: set[int] = set(used_now)
                        d_pool = [l for l in range(keys) if l not in used_now and _can_place(l, t_e8, used_e8)]
                        if d_pool and (sl.step % 2 == 0 or intensity >= 0.75):
                            ld = d_pool[slot_cursor % len(d_pool)]
                            slot_cursor += 1
                            e_d = t_e8 + _maybe_jag_dur(1.0, allow_jag=True) if rng.random() < 0.55 else t_e8
                            _place(ld, t_e8, e_d, "hd_dump", used_e8)
                            added_dump += 1

        # Guarantee locked native onset retention (>= 0.98) when all lanes hit strict spacing!
        if sl.accent_level >= 2 and not used_now:
            fb_lanes = [l for l in range(keys) if _can_place(l, t_ms, used_now, allow_tight=True)]
            if not fb_lanes:
                fb_lanes = sorted(range(keys), key=lambda l: (t_ms - lane_last_end[l]), reverse=True)
            if fb_lanes:
                _place(fb_lanes[0], t_ms, t_ms, "ch_onset_lock", used_now)

    # Post-pass for prechorus_lock_buildup: convergent flat release gate (梯按齐放) on last bar!
    if grammar == "prechorus_lock_buildup":
        last_b = end_bar - 1
        idxs_c = [i for i in (bar_lns_for_conv.get(last_b) or []) if out[i].start <= int(round(offset_ms + end_bar * bar_ms - step_ms * 1.5))]
        if len(idxs_c) >= 2:
            target_e = int(round(offset_ms + end_bar * bar_ms - step_ms))
            for i in idxs_c[-4:]:
                n = out[i]
                if target_e >= n.start + 55:
                    out[i] = Note(start=n.start, end=target_e, lane=n.lane, strength=n.strength, source=n.source)
            convergent_aligned += 1

    out.sort(key=lambda n: (n.start, n.lane, n.end))
    return out, {
        "grammar": grammar,
        "added_dump_notes": added_dump,
        "fan_shaped": fan_shaped,
        "convergent_aligned": convergent_aligned,
        "choreographed_notes": len(out),
    }
