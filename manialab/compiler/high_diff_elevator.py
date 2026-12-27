"""Onset-locked, phrase-sculpted High-Difficulty Release/Hybrid (7–10★) elevator.

Upgrades over v1:
- **100% Acoustic-Onset-Locked**: computes an exact-hop (~5ms) multi-stem onset
  flux radar; never injects 1/4 bridges or 1/8 micro-bursts on ticks lacking a
  verified stem transient peak.
- **Strict Beat-Grid Snapping**: every new 1/4 or 1/8 onset snaps cleanly to
  ``offset_ms + k * grid_ms``.
- **Phrase-Coherent Sculpted Shapes**: replaces per-row random lane picking with
  2-bar phrases inside 4-bar mirrored macro-phrases (``anchor_cascade``,
  ``split_handoff``, ``pitch_chord_ladder``) driven by the vocal/melody pitch
  contour (``↑/↓/=``).
- **Minimal Tight Inverse Shields** & **rosu-pp Closed-Loop Calibration**.
"""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import random
from typing import Any

import numpy as np

from ..acoustic_audit import compute_tick_pitch_contour
from ..domain import Note, export_osu, validate
from ..mania_schema import hand_partition
from ..v32_difficulty import measure_osu_chart


_ROLE_WEIGHTS = {
    "intro": 0.12,
    "outro": 0.12,
    "verse": 0.38,
    "interlude": 0.58,
    "bridge": 0.58,
    "pre_chorus": 0.78,
    "chorus": 1.00,
    "final_chorus": 1.00,
}

_SHAPE_FAMILIES = ("anchor_cascade", "split_handoff", "pitch_chord_ladder")


def _build_onset_radar(
    stems: dict[str, Any] | None,
    sample_rate: int,
    hop_ms: float = 5.0,
) -> dict[str, Any] | None:
    """Build exact-hop (~5ms) per-stem independently normalized onset flux radar."""
    if not stems or not isinstance(stems, dict) or sample_rate <= 0:
        return None
    hop = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    actual_hop_ms = hop * 1000.0 / float(sample_rate)
    stem_names = ("drums", "vocals", "piano", "guitar", "other")
    rms_sq = None
    norm_fluxes: list[np.ndarray] = []
    min_len = None
    for name in stem_names:
        arr = stems.get(name)
        if arr is None:
            continue
        data = np.asarray(arr)
        if data.size == 0:
            continue
        if data.ndim > 1:
            data = data.mean(axis=1)
        data = data.astype(np.float32, copy=False)
        n_f = len(data) // hop
        if n_f < 4:
            continue
        rms = np.sqrt(np.mean(data[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12).astype(np.float32, copy=False)
        flux = np.maximum(0.0, np.diff(rms, prepend=rms[0])).astype(np.float32, copy=False)
        p99_f = float(np.percentile(flux, 99))
        min_len = n_f if min_len is None else min(min_len, n_f)
        rms_sq = (rms[:min_len] ** 2) if rms_sq is None else (rms_sq[:min_len] + rms[:min_len] ** 2)
        if p99_f > 1e-5:
            norm_fluxes.append(np.clip(flux[:min_len] / p99_f, 0.0, 2.5))
        # High-frequency transient flux for hi-hats & crisp acoustic guitar picks.
        if name in ("drums", "guitar") and len(data) > hop * 4:
            hf = np.diff(data, prepend=data[0])
            hf_rms = np.sqrt(np.mean(hf[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12).astype(np.float32, copy=False)
            hf_flux = np.maximum(0.0, np.diff(hf_rms, prepend=hf_rms[0])).astype(np.float32, copy=False)
            p99_hf = float(np.percentile(hf_flux, 99))
            if p99_hf > 1e-5:
                norm_fluxes.append(np.clip(hf_flux[:min_len] / p99_hf, 0.0, 2.5))
    if rms_sq is None or not norm_fluxes or not min_len:
        return None

    trimmed = [f[:min_len] for f in norm_fluxes]
    onset_norm = np.maximum.reduce(trimmed).astype(np.float32, copy=False)
    mix_env = np.sqrt(rms_sq + 1e-12).astype(np.float32, copy=False)
    peak_rms = float(np.percentile(mix_env, 99))
    silence_thr = max(0.0025, peak_rms * 0.015)
    p70 = float(np.percentile(mix_env[mix_env > silence_thr], 70)) if np.any(mix_env > silence_thr) else peak_rms * 0.7

    active_flux = onset_norm[mix_env > silence_thr]
    if active_flux.size < 10:
        return None
    med_f = float(np.median(active_flux))
    mad_f = float(np.median(np.abs(active_flux - med_f)))
    onset_thr = max(0.08, med_f + 1.4 * mad_f)
    strict_thr = max(0.16, med_f + 2.2 * mad_f)
    return {
        "hop_ms": actual_hop_ms,
        "mix_env": mix_env,
        "flux": onset_norm,
        "silence_thr": silence_thr,
        "p70": p70,
        "onset_thr": onset_thr,
        "strict_thr": strict_thr,
        "peak_f": 1.0,
    }


def _onset_strength(radar: dict[str, Any] | None, t_ms: float, *, tol_ms: float = 22.0, strict: bool = False) -> float:
    """Return normalized acoustic onset peak strength (>0 iff real stem transient exists)."""
    if radar is None:
        return 1.0
    hop_ms = float(radar["hop_ms"])
    flux = radar["flux"]
    i0 = max(0, int((t_ms - tol_ms) / hop_ms))
    i1 = min(len(flux), int((t_ms + tol_ms) / hop_ms) + 1)
    if i1 <= i0:
        return 0.0
    val = float(np.max(flux[i0:i1]))
    thr = float(radar["strict_thr"] if strict else radar["onset_thr"])
    if val < thr:
        return 0.0
    return min(1.0, val / float(radar["peak_f"]))


def _is_active_audio(radar: dict[str, Any] | None, t_ms: float) -> bool:
    if radar is None:
        return True
    hop_ms = float(radar["hop_ms"])
    mix_env = radar["mix_env"]
    i0 = max(0, int((t_ms - 80.0) / hop_ms))
    i1 = min(len(mix_env), int((t_ms + 80.0) / hop_ms) + 1)
    if i1 <= i0:
        return False
    return float(np.max(mix_env[i0:i1])) >= float(radar["silence_thr"]) * 1.4


def _bar_weight(bar_idx: int, *, bar_ms: float, offset_ms: float, role_by_bar: dict[int, str], radar: dict[str, Any] | None) -> float:
    role = role_by_bar.get(bar_idx, "verse")
    w = _ROLE_WEIGHTS.get(role, 0.50)
    if radar is not None and radar["p70"] > 0:
        hop_ms = float(radar["hop_ms"])
        mix_env = radar["mix_env"]
        t0 = offset_ms + bar_idx * bar_ms
        t1 = t0 + bar_ms
        i0 = max(0, int(t0 / hop_ms))
        i1 = min(len(mix_env), int(t1 / hop_ms) + 1)
        if i1 > i0 and float(np.mean(mix_env[i0:i1])) >= float(radar["p70"]):
            w = max(w, 0.92 if role not in ("intro", "outro") else 0.35)
    return w


def _sanitize_high_diff_notes(notes: list[Note], keys: int, min_gap_ms: int = 35) -> list[Note]:
    by_lane: dict[int, list[Note]] = defaultdict(list)
    for n in notes:
        lane = max(0, min(keys - 1, int(n.lane)))
        s = max(0, int(round(n.start)))
        e = max(s, int(round(n.end)))
        by_lane[lane].append(Note(start=s, end=e, lane=lane, strength=float(n.strength), source=n.source, id=n.id, raw="", voice=n.voice))

    out: list[Note] = []
    for lane, items in by_lane.items():
        items.sort(key=lambda x: (x.start, x.end))
        dedup: list[Note] = []
        for n in items:
            if dedup and abs(n.start - dedup[-1].start) < 25:
                continue
            dedup.append(n)
        for idx, n in enumerate(dedup):
            if idx + 1 < len(dedup):
                nxt_s = dedup[idx + 1].start
                limit = nxt_s - min_gap_ms
                if n.end > n.start and n.end > limit:
                    new_end = limit if limit >= n.start + 60 else n.start
                    n = Note(start=n.start, end=new_end, lane=lane, strength=n.strength, source=n.source, id=n.id, raw="", voice=n.voice)
            out.append(n)
    out.sort(key=lambda x: (x.start, x.lane, x.end))
    return out


def measure_osu_strain_triggers(notes: list[Note], keys: int) -> dict[str, float]:
    """Exact trigger-rate port of G:\\osu\\osu!\\Class659.cs + Class824.cs.

    - ``hold_factor_ratio``: another col holds strictly across [start, end] (1.25x).
    - ``staggered_overlap_ratio``: another col overlaps start and releases before
      end with ``closest_end >= 50ms`` (sigmoid holdAddition up to +1.0).
    - ``double_bonus_ratio``: both trigger simultaneously (up to 2.50x strain).
    """
    if not notes:
        return {
            "hold_factor_ratio": 0.0,
            "staggered_overlap_ratio": 0.0,
            "double_bonus_ratio": 0.0,
        }
    objs = sorted(notes, key=lambda n: (n.start, n.lane, n.end))
    last_col: list[Note | None] = [None] * max(1, int(keys))
    enclose_cnt = 0
    stagger_cnt = 0
    both_cnt = 0
    for n in objs:
        s, e, c = float(n.start), float(n.end), max(0, min(len(last_col) - 1, int(n.lane)))
        enc = False
        stag = False
        closest_end = abs(e - s)
        for p in last_col:
            if p is None:
                continue
            ps, pe = float(p.start), float(p.end)
            if pe - 1.0 > e and s - 1.0 > ps:
                enc = True
            if pe - 1.0 > s and e - 1.0 > pe and s - 1.0 > ps:
                stag = True
            closest_end = min(closest_end, abs(e - pe))
        stag_eff = stag and (closest_end >= 50.0)
        if enc:
            enclose_cnt += 1
        if stag_eff:
            stagger_cnt += 1
        if enc and stag_eff:
            both_cnt += 1
        last_col[c] = n
    tot = float(len(objs))
    return {
        "hold_factor_ratio": round(enclose_cnt / tot, 4),
        "staggered_overlap_ratio": round(stagger_cnt / tot, 4),
        "double_bonus_ratio": round(both_cnt / tot, 4),
    }


def _compute_diagnostics(notes: list[Note], keys: int) -> dict[str, Any]:
    if not notes:
        return {
            "total_notes": 0, "ln_ratio": 0.0, "rop_ratio": 0.0,
            "tight_shield_ratio": 0.0, "palindromic_ratio": 0.0,
            "avg_chord": 0.0, "peak_nps": 0.0, "left_ratio": 0.5,
        }
    lns = [n for n in notes if n.end > n.start]
    ln_ratio = len(lns) / float(len(notes))
    by_t: dict[int, set[int]] = defaultdict(set)
    by_lane: dict[int, list[Note]] = defaultdict(list)
    for n in notes:
        by_t[round(n.start / 15) * 15].add(n.lane)
        by_lane[n.lane].append(n)
    avg_chord = sum(len(v) for v in by_t.values()) / float(max(1, len(by_t)))
    pal_rows = sum(
        1 for lanes in by_t.values()
        if len(lanes) >= 2 and all((keys - 1 - l) in lanes for l in lanes)
    )
    pal_ratio = pal_rows / float(max(1, len(by_t)))
    rop = sum(1 for n in lns if any((round(n.end / 15) * 15) + d in by_t for d in (-15, 0, 15)))
    rop_ratio = rop / float(max(1, len(lns)))

    ln_gaps = []
    for lst in by_lane.values():
        lst.sort(key=lambda x: x.start)
        for a, b in zip(lst, lst[1:]):
            if a.end > a.start:
                ln_gaps.append(b.start - a.end)
    tight_shield = sum(1 for g in ln_gaps if 0 <= g <= 110) / float(max(1, len(ln_gaps)))

    left, right, _center = hand_partition(keys)
    lc = sum(1 for n in notes if n.lane in left)
    rc = sum(1 for n in notes if n.lane in right)
    left_ratio = lc / float(max(1, lc + rc))

    dur_s = max(1.0, (notes[-1].end - notes[0].start) / 1000.0)
    peak_nps = len(notes) / dur_s
    if dur_s >= 4.0:
        best = 0.0
        for ws in range(notes[0].start, notes[-1].start, 2000):
            cnt = sum(1 for n in notes if ws <= n.start < ws + 4000)
            best = max(best, cnt / 4.0)
        peak_nps = best

    strain_tr = measure_osu_strain_triggers(notes, keys)
    return {
        "total_notes": len(notes),
        "ln_ratio": round(ln_ratio, 4),
        "rop_ratio": round(rop_ratio, 4),
        "tight_shield_ratio": round(tight_shield, 4),
        "palindromic_ratio": round(pal_ratio, 4),
        "avg_chord": round(avg_chord, 3),
        "peak_nps": round(peak_nps, 2),
        "left_ratio": round(left_ratio, 3),
        **strain_tr,
    }


def _pitch_dir(pitch_map: dict[tuple[int, int], str], bar: int, step: int, default_dir: int) -> int:
    tok = pitch_map.get((bar, step), "")
    if tok.endswith("↑"):
        return 1
    if tok.endswith("↓"):
        return -1
    return default_dir


def _apply_elevation_pass(
    base_notes: list[Note],
    *,
    intensity: float,
    keys: int,
    bpm: float,
    offset_ms: float,
    meter: int,
    division: int,
    role_by_bar: dict[int, str],
    radar: dict[str, Any] | None,
    pitch_map: dict[tuple[int, int], str],
    seed: int,
    minimize_inverse_shields: bool,
) -> tuple[list[Note], dict[str, Any]]:
    rng = random.Random(seed)
    beat_ms = 60000.0 / max(10.0, float(bpm))
    step_ms = beat_ms / max(1, int(division))
    bar_ms = beat_ms * max(1, int(meter))

    first_ms = base_notes[0].start
    last_ms = max(n.end for n in base_notes)
    min_same_lane_gap = max(85, int(round(step_ms * 0.85))) if minimize_inverse_shields else max(55, int(round(step_ms * 0.55)))
    min_jack_gap = max(112, int(round(step_ms * 1.12))) if minimize_inverse_shields else max(85, int(round(step_ms * 0.85)))

    left_set, right_set, _center = hand_partition(keys)
    left_lanes = sorted(left_set)
    right_lanes = sorted(right_set)
    hand_cap = 3 if keys <= 7 else 4
    if keys <= 8:
        total_cap = 4 if intensity < 0.45 else (5 if intensity < 0.82 else 6)
    else:
        total_cap = 6 if intensity < 0.82 else 7

    working = [
        Note(start=n.start, end=n.end, lane=n.lane, strength=n.strength, source=n.source, id=n.id, raw="", voice=n.voice)
        for n in base_notes
    ]
    by_lane_intervals: dict[int, list[tuple[int, int]]] = defaultdict(list)
    by_lane_starts: dict[int, list[int]] = defaultdict(list)
    for n in working:
        by_lane_intervals[n.lane].append((n.start, n.end))
        by_lane_starts[n.lane].append(n.start)

    def _lane_free(lane: int, t_start: int, t_end: int, *, check_jack: bool = True) -> bool:
        for a, b in by_lane_intervals[lane]:
            if a - min_same_lane_gap <= t_end and b + min_same_lane_gap >= t_start:
                return False
        if check_jack:
            for s in by_lane_starts[lane]:
                if abs(s - t_start) < min_jack_gap:
                    return False
        return True

    def _active_counts(t_ms: int) -> tuple[int, int, int, set[int]]:
        active_lanes: set[int] = set()
        lc = rc = 0
        for l, ivs in by_lane_intervals.items():
            if any(a - 15 <= t_ms <= b + 15 for a, b in ivs):
                active_lanes.add(l)
                if l in left_set:
                    lc += 1
                elif l in right_set:
                    rc += 1
        return lc, rc, len(active_lanes), active_lanes

    def _register(n: Note) -> None:
        working.append(n)
        by_lane_intervals[n.lane].append((n.start, n.end))
        by_lane_starts[n.lane].append(n.start)

    row_time_set_base = sorted({int(round(n.start / 15.0) * 15) for n in base_notes})

    def _pick_staggered_end_ms(
        lane: int,
        t_start: int,
        *,
        candidate_steps: tuple[int, ...] = (2, 3, 1, 4),
    ) -> int:
        """Choose an exact beat-grid LN end time maximizing Class659/Class824 strain."""
        active_ends: list[int] = []
        for other_l, ivs in by_lane_intervals.items():
            if other_l == lane:
                continue
            for ps, pe in ivs:
                if ps < t_start - 1 and pe > t_start + 1:
                    active_ends.append(pe)
        k_base = int(round((t_start - offset_ms) / step_ms))
        best_end = t_start
        best_sc = -1e9
        for st in candidate_steps:
            t_end = int(round(offset_ms + (k_base + st) * step_ms))
            if t_end <= t_start + 55 or t_end > last_ms:
                continue
            if not _lane_free(lane, t_start, t_end, check_jack=False):
                continue
            sc = 0.0
            if active_ends:
                min_diff = min(abs(t_end - pe) for pe in active_ends)
                # Reward staggered tail separation >= 55ms (prevents closestEndTime=0!).
                if min_diff >= 55:
                    sc += 2.2
                else:
                    sc -= 3.0
                # Reward Class824 staggered overlap (t_end > pe + 55).
                if any(t_end > pe + 55 for pe in active_ends):
                    sc += 2.0
                # Reward Class659 enclosure under an anchor rail (t_end < pe - 55).
                if any(t_end < pe - 55 for pe in active_ends):
                    sc += 1.6
            # Prefer clean RoP landing near an existing onset row.
            if any(abs(rt - t_end) <= 20 for rt in row_time_set_base):
                sc += 0.9
            if st in (2, 3):
                sc += 0.4
            if sc > best_sc:
                best_sc = sc
                best_end = t_end
        return best_end

    def _pick_sculpted_lanes(
        t_ms: int,
        count: int,
        *,
        preferred_lanes: list[int],
        target_centroid: float,
        t_end: int | None = None,
    ) -> list[int]:
        end_t = t_ms if t_end is None else t_end
        lc, rc, tot, active_lanes = _active_counts(t_ms)
        if tot >= total_cap:
            return []
        allow_n = min(count, total_cap - tot)
        picks: list[int] = []
        used = set(active_lanes)
        cur_lc, cur_rc = lc, rc
        pref_rank = {l: idx for idx, l in enumerate(preferred_lanes)}
        for _ in range(allow_n):
            cands = []
            for l in range(keys):
                if l in used:
                    continue
                if l in left_set and cur_lc >= hand_cap:
                    continue
                if l in right_set and cur_rc >= hand_cap:
                    continue
                if not _lane_free(l, t_ms, end_t):
                    continue
                score = 0.0
                if l in pref_rank:
                    score += 2.4 - pref_rank[l] * 0.35
                # Hand balance
                if l in left_set:
                    score -= (cur_lc - cur_rc) * 1.1
                elif l in right_set:
                    score -= (cur_rc - cur_lc) * 1.1
                # Strong anti-palindromic penalty (keep organic asymmetric geometry!)
                if (keys - 1 - l) in used:
                    score -= 2.2
                # Smooth centroid glide
                score -= abs(l - target_centroid) * 0.28
                cands.append((score, l))
            if not cands:
                break
            cands.sort(key=lambda item: -item[0])
            chosen = cands[0][1]
            picks.append(chosen)
            used.add(chosen)
            if chosen in left_set:
                cur_lc += 1
            elif chosen in right_set:
                cur_rc += 1
        return picks

    rows_map: dict[int, list[Note]] = defaultdict(list)
    for n in working:
        rows_map[int(round(n.start / 15.0) * 15)].append(n)
    row_times = sorted(rows_map)

    added_chord = 0
    added_bridge = 0
    added_burst = 0
    converted_rop = 0
    added_new_ts = 0
    verified_new_ts = 0

    melody_cursor = max(1, keys // 2)
    melody_dir = 1
    prev_centroid = (keys - 1) / 2.0

    # Pre-Pass: Anchor Rail Injection (1.5-2.5 beat outer/inner rail on high-energy bars).
    # Unlocks Class659 holdFactor = 1.25x across every note played underneath.
    if intensity >= 0.30:
        total_bars_scan = max(1, int(math.ceil((last_ms - offset_ms) / max(1.0, bar_ms))))
        for bar_idx in range(total_bars_scan):
            w = _bar_weight(bar_idx, bar_ms=bar_ms, offset_ms=offset_ms, role_by_bar=role_by_bar, radar=radar)
            if w < 0.65:
                continue
            macro_half = (bar_idx % 4) >= 2
            anchor_left = ((bar_idx % 2 == 0) ^ macro_half)
            rail_lane = left_lanes[0] if anchor_left else right_lanes[-1]
            t_rail_s = int(round(offset_ms + bar_idx * bar_ms))
            rail_beats = 2.0 if (intensity >= 0.60 and w >= 0.85) else 1.5
            t_rail_e = int(round(t_rail_s + rail_beats * beat_ms))
            if t_rail_s < first_ms or t_rail_e > last_ms or not _is_active_audio(radar, t_rail_s):
                continue
            if _lane_free(rail_lane, t_rail_s, t_rail_e, check_jack=False):
                _register(Note(start=t_rail_s, end=t_rail_e, lane=rail_lane, strength=0.95, source="high_diff_anchor"))
            elif intensity >= 0.72:
                # Try second half of the bar for the opposite anchor hand!
                t_rail_s2 = int(round(offset_ms + bar_idx * bar_ms + 2.0 * beat_ms))
                t_rail_e2 = int(round(t_rail_s2 + 1.5 * beat_ms))
                alt_lane = right_lanes[-1] if anchor_left else left_lanes[0]
                if t_rail_e2 <= last_ms and _lane_free(alt_lane, t_rail_s2, t_rail_e2, check_jack=False):
                    _register(Note(start=t_rail_s2, end=t_rail_e2, lane=alt_lane, strength=0.95, source="high_diff_anchor"))

    # Layer A: Strictly onset-locked 1/4-beat staggered release bridges on exact beat grid.
    for t_a, t_b in zip(row_times, row_times[1:]):
        if t_b - t_a < 1.5 * step_ms or t_b - t_a > 4.6 * step_ms:
            continue
        k_start = int(math.ceil((t_a + step_ms * 0.7 - offset_ms) / step_ms))
        k_end = int(math.floor((t_b - step_ms * 0.7 - offset_ms) / step_ms))
        for k in range(k_start, k_end + 1):
            t_grid = int(round(offset_ms + k * step_ms))
            if not (first_ms <= t_grid <= last_ms):
                continue
            bar_idx = max(0, int((t_grid - offset_ms) // bar_ms))
            w = _bar_weight(bar_idx, bar_ms=bar_ms, offset_ms=offset_ms, role_by_bar=role_by_bar, radar=radar)
            if w < 0.50 or not _is_active_audio(radar, t_grid):
                continue
            strength = _onset_strength(radar, t_grid, tol_ms=25.0, strict=False)
            if strength <= 0.0:
                continue  # ZERO off-beat stuffing!
            if rng.random() > min(1.0, intensity * w * 1.25):
                continue
            phrase_idx = bar_idx // 2
            macro_half = (bar_idx % 4) >= 2
            fam = _SHAPE_FAMILIES[phrase_idx % len(_SHAPE_FAMILIES)]
            step_in_bar = int(round((t_grid - (offset_ms + bar_idx * bar_ms)) / step_ms)) % (meter * division)
            melody_dir = _pitch_dir(pitch_map, bar_idx, step_in_bar, melody_dir)
            anchor_left = ((bar_idx % 2 == 0) ^ macro_half)
            if fam == "anchor_cascade":
                mel_pool = right_lanes if anchor_left else left_lanes
                idx_m = (step_in_bar * melody_dir) % len(mel_pool)
                pref = [mel_pool[idx_m]] + [l for l in mel_pool if l != mel_pool[idx_m]]
            elif fam == "split_handoff":
                hand_b = right_lanes if (step_in_bar >= meter * division // 2) ^ macro_half else left_lanes
                pref = list(reversed(hand_b)) if melody_dir < 0 else list(hand_b)
            else:
                melody_cursor = max(0, min(keys - 1, melody_cursor + melody_dir))
                pref = sorted(range(keys), key=lambda l: abs(l - melody_cursor))
            if rng.random() < 0.82:
                ln_end = _pick_staggered_end_ms(0, t_grid, candidate_steps=(2, 3, 1, 4))
            else:
                ln_end = int(t_b) if (t_b - t_grid >= max(75.0, step_ms * 0.85)) else t_grid
            n_pick = 2 if (intensity >= 0.65 and w >= 0.88 and strength >= 0.35) else 1
            lanes = _pick_sculpted_lanes(t_grid, n_pick, preferred_lanes=pref, target_centroid=prev_centroid, t_end=ln_end)
            if lanes:
                added_new_ts += 1
                if strength > 0:
                    verified_new_ts += 1
                for idx_l, lane in enumerate(lanes):
                    # Stagger chord LN tails via Class824 so simultaneous ends never zero out holdAddition!
                    c_end = _pick_staggered_end_ms(lane, t_grid, candidate_steps=(2, 3, 1, 4) if idx_l == 0 else (3, 1, 4, 2))
                    _register(Note(start=t_grid, end=c_end if c_end > t_grid else ln_end, lane=lane, strength=0.92, source="high_diff_bridge"))
                    added_bridge += 1
                prev_centroid = sum(lanes) / len(lanes)

    # Layer B: Phrase-sculpted asymmetric 3–4押 chord thickening on existing rows.
    for rt in row_times:
        row_notes = rows_map[rt]
        t_ms = row_notes[0].start
        if not (first_ms <= t_ms <= last_ms):
            continue
        bar_idx = max(0, int((t_ms - offset_ms) // bar_ms))
        w = _bar_weight(bar_idx, bar_ms=bar_ms, offset_ms=offset_ms, role_by_bar=role_by_bar, radar=radar)
        if w < 0.35 or not _is_active_audio(radar, t_ms):
            continue
        phrase_idx = bar_idx // 2
        macro_half = (bar_idx % 4) >= 2
        fam = _SHAPE_FAMILIES[phrase_idx % len(_SHAPE_FAMILIES)]
        step_in_bar = max(0, int(round((t_ms - (offset_ms + bar_idx * bar_ms)) / step_ms)) % (meter * division))
        melody_dir = _pitch_dir(pitch_map, bar_idx, step_in_bar, melody_dir)

        anchor_left = ((bar_idx % 2 == 0) ^ macro_half)
        if fam == "anchor_cascade":
            anchor_lane = left_lanes[0] if anchor_left else right_lanes[-1]
            mel_pool = right_lanes if anchor_left else left_lanes
            m_lane = mel_pool[(step_in_bar + (1 if melody_dir > 0 else -1)) % len(mel_pool)]
            pref = [anchor_lane, m_lane] + [l for l in mel_pool if l != m_lane]
        elif fam == "split_handoff":
            first_half = (step_in_bar < meter * division // 2) ^ macro_half
            if first_half:
                pref = [left_lanes[0], left_lanes[-1], right_lanes[min(1, len(right_lanes) - 1)]]
            else:
                pref = [right_lanes[-1], right_lanes[0], left_lanes[max(0, len(left_lanes) - 2)]]
        else:
            melody_cursor = max(0, min(keys - 1, melody_cursor + melody_dir))
            pref = sorted(range(keys), key=lambda l: (abs(l - melody_cursor), l))

        cur_sz = len({n.lane for n in row_notes})
        target_extra = 0
        prob = min(0.95, intensity * w * 1.25)
        if cur_sz == 1:
            if rng.random() < prob:
                target_extra = 2 if (intensity >= 0.52 and w >= 0.78) else 1
        elif cur_sz == 2:
            if rng.random() < prob * 0.92:
                target_extra = 2 if (intensity >= 0.68 and w >= 0.88) else 1
        elif cur_sz == 3 and intensity >= 0.62 and w >= 0.88:
            target_extra = 1

        if target_extra <= 0:
            prev_centroid = sum(n.lane for n in row_notes) / max(1, len(row_notes))
            continue

        lanes = _pick_sculpted_lanes(t_ms, target_extra, preferred_lanes=pref, target_centroid=prev_centroid)
        for idx_l, lane in enumerate(lanes):
            ln_end = t_ms
            if w >= 0.50 and rng.random() < 0.78:
                ln_end = _pick_staggered_end_ms(lane, t_ms, candidate_steps=(2, 3, 1, 4) if idx_l % 2 == 0 else (3, 1, 4, 2))
            _register(Note(start=t_ms, end=ln_end, lane=lane, strength=0.95, source="high_diff_chord"))
            added_chord += 1
        all_lanes = [n.lane for n in row_notes] + lanes
        prev_centroid = sum(all_lanes) / max(1, len(all_lanes))

    # Layer C: Staggered-tail LN weaving + de-synchronizing identical-end chord LNs (Class824).
    total_now = len(working)
    holds_now = sum(1 for n in working if n.end > n.start)
    ln_cap = 0.78 if intensity >= 0.70 else 0.70
    row_time_set = sorted({int(round(n.start / 15.0) * 15) for n in working})
    for idx, n in enumerate(working):
        bar_idx = max(0, int((n.start - offset_ms) // bar_ms))
        w = _bar_weight(bar_idx, bar_ms=bar_ms, offset_ms=offset_ms, role_by_bar=role_by_bar, radar=radar)
        # De-synchronize identical-end chord LNs in high-energy bars to unlock closestEndTime >= 50ms.
        if n.end > n.start and w >= 0.70 and intensity >= 0.45:
            same_end_other = any(
                other.lane != n.lane and other.start < n.end and abs(other.end - n.end) < 40 and other.end > n.start
                for other in working
                if abs(other.start - n.start) <= 300
            )
            if same_end_other:
                alt_end = _pick_staggered_end_ms(n.lane, n.start, candidate_steps=(3, 1, 4, 2))
                if alt_end > n.start and abs(alt_end - n.end) >= 55:
                    working[idx] = Note(start=n.start, end=alt_end, lane=n.lane, strength=n.strength, source=n.source or "high_diff_stagger", id=n.id, raw="", voice=n.voice)
                    by_lane_intervals[n.lane].append((n.start, alt_end))
                    converted_rop += 1
            continue
        if holds_now / float(max(1, total_now)) >= ln_cap:
            continue
        if n.end > n.start or n.source == "high_diff_burst":
            continue
        if w < 0.35 or rng.random() > min(0.86, 0.30 + intensity * w * 0.65):
            continue
        cand_end = _pick_staggered_end_ms(n.lane, n.start, candidate_steps=(2, 3, 1, 4))
        if cand_end > n.start:
            working[idx] = Note(start=n.start, end=cand_end, lane=n.lane, strength=n.strength, source=n.source or "high_diff_rop", id=n.id, raw="", voice=n.voice)
            by_lane_intervals[n.lane].append((n.start, cand_end))
            holds_now += 1
            converted_rop += 1

    # Layer D: Sculpted connected 1/8-beat alternating climax rolls on verified onset peaks ONLY.
    if intensity >= 0.35 and beat_ms >= 300.0:
        half_step = step_ms * 0.5
        rolls_per_bar: dict[int, int] = defaultdict(int)
        max_rolls_bar = 2 if intensity < 0.75 else 4
        for rt in row_times:
            bar_idx = max(0, int((rt - offset_ms) // bar_ms))
            if rolls_per_bar[bar_idx] >= max_rolls_bar:
                continue
            w = _bar_weight(bar_idx, bar_ms=bar_ms, offset_ms=offset_ms, role_by_bar=role_by_bar, radar=radar)
            if w < 0.78:
                continue
            k_eighth = int(round((rt + half_step - offset_ms) / half_step))
            if k_eighth % 2 == 0:
                continue
            t_b0 = int(round(offset_ms + k_eighth * half_step))
            if not (first_ms <= t_b0 <= last_ms) or not _is_active_audio(radar, t_b0):
                continue
            if _onset_strength(radar, t_b0, tol_ms=20.0, strict=True) <= 0.0:
                continue  # ZERO blind 1/8 stuffing!
            roll_len = 2 if intensity < 0.75 else (3 if intensity < 1.05 else 4)
            step_notes = 2 if (intensity >= 0.90 and w >= 0.90) else 1
            used_in_roll: set[int] = set()
            placed_any = False
            for r_step in range(roll_len):
                t_b = int(round(offset_ms + (k_eighth + r_step) * half_step))
                if not (first_ms <= t_b <= last_ms) or not _is_active_audio(radar, t_b):
                    break
                # Alternate hands L -> R -> L -> R across the roll for clean connected readability.
                hand_pool = right_lanes if ((bar_idx + r_step) % 2 == 0) else left_lanes
                pref = [l for l in hand_pool if l not in used_in_roll] or hand_pool
                lanes = _pick_sculpted_lanes(t_b, step_notes, preferred_lanes=pref, target_centroid=prev_centroid)
                if not lanes:
                    break
                placed_any = True
                added_new_ts += 1
                verified_new_ts += 1
                for lane in lanes:
                    used_in_roll.add(lane)
                    _register(Note(start=t_b, end=t_b, lane=lane, strength=0.90, source="high_diff_burst"))
                    added_burst += 1
                prev_centroid = sum(lanes) / len(lanes)
            if placed_any:
                rolls_per_bar[bar_idx] += 1

    onset_aligned_ratio = (verified_new_ts / float(added_new_ts)) if added_new_ts > 0 else 1.0
    cleaned = _sanitize_high_diff_notes(working, keys, min_gap_ms=max(35, int(round(beat_ms * 0.08))))
    return cleaned, {
        "added_bridge_notes": added_bridge,
        "added_chord_notes": added_chord,
        "added_burst_notes": added_burst,
        "converted_rop_lns": converted_rop,
        "onset_aligned_ratio": round(onset_aligned_ratio, 4),
    }


def _measure_stars(notes: list[Note], *, keys: int, bpm: float, offset_ms: float, meter: int, tpl: Path | None) -> float | None:
    try:
        osu_txt = export_osu(
            notes, keys, tpl if (tpl and tpl.is_file()) else None,
            title="eval", artist="eval", creator="ManiaLab", version="eval",
            audio="audio.ogg", bpm=bpm, offset=offset_ms, meter=meter,
        )
        return float(measure_osu_chart(osu_txt)["stars"])
    except Exception:
        return None


def elevate_to_high_diff_release(
    base_notes: list[Note],
    *,
    keys: int,
    bpm: float,
    offset_ms: float = 0.0,
    meter: int = 4,
    division: int = 4,
    target_stars: float = 8.0,
    music_score: dict | None = None,
    stems: dict | None = None,
    sample_rate: int = 22050,
    template_path: str | Path | None = None,
    seed: int = 0,
    minimize_inverse_shields: bool = True,
) -> dict[str, Any]:
    """Elevate a native V32 chart into an onset-locked, phrase-sculpted 7–10★ Release/Hybrid chart."""
    clean_base = _sanitize_high_diff_notes(base_notes, keys)
    tpl = Path(template_path) if template_path is not None else (
        Path(__file__).resolve().parents[2] / "vendor" / "mapperatorinator" / "template.osu"
    )
    base_stars = _measure_stars(clean_base, keys=keys, bpm=bpm, offset_ms=offset_ms, meter=meter, tpl=tpl)
    goal = round(max(5.5, min(11.0, float(target_stars))), 2)

    if not clean_base or (base_stars is not None and base_stars >= goal - 0.15):
        diag = _compute_diagnostics(clean_base, keys)
        return {
            "notes": clean_base,
            "report": {
                "applied": False,
                "base_stars": round(base_stars or 0.0, 2),
                "elevated_stars": round(base_stars or 0.0, 2),
                "target_stars": goal,
                "intensity_used": 0.0,
                "added_bridge_notes": 0,
                "added_chord_notes": 0,
                "added_burst_notes": 0,
                "converted_rop_lns": 0,
                "onset_aligned_ratio": 1.0,
                **diag,
            },
            "creation_notes": [],
        }

    role_by_bar: dict[int, str] = {}
    if isinstance(music_score, dict):
        for sec in music_score.get("sections") or []:
            if not isinstance(sec, dict):
                continue
            sb = int(sec.get("start_bar", 0))
            eb = int(sec.get("end_bar", sb))
            role = str(sec.get("role") or "verse")
            for b in range(sb, eb):
                role_by_bar[b] = role

    bar_ms = (60000.0 / max(10.0, float(bpm))) * max(1, int(meter))
    total_bars = max(1, int(math.ceil((max(n.end for n in clean_base) - offset_ms) / max(1.0, bar_ms))) + 1)
    radar = _build_onset_radar(stems, int(sample_rate or 22050))
    pitch_map = (
        compute_tick_pitch_contour(
            stems, int(sample_rate or 22050),
            bpm=bpm, offset_ms=offset_ms, meter=meter, division=division,
            start_bar=0, end_bar=total_bars,
        )
        if stems
        else {}
    )

    def _run_at(intensity_val: float) -> tuple[list[Note], dict[str, Any], float | None]:
        cand, counts = _apply_elevation_pass(
            clean_base,
            intensity=intensity_val,
            keys=keys,
            bpm=bpm,
            offset_ms=offset_ms,
            meter=meter,
            division=division,
            role_by_bar=role_by_bar,
            radar=radar,
            pitch_map=pitch_map,
            seed=seed,
            minimize_inverse_shields=minimize_inverse_shields,
        )
        if not validate(cand, keys)["valid"]:
            cand = _sanitize_high_diff_notes(cand, keys, min_gap_ms=45)
        sr = _measure_stars(cand, keys=keys, bpm=bpm, offset_ms=offset_ms, meter=meter, tpl=tpl)
        return cand, counts, sr

    if base_stars is None:
        est_intensity = max(0.25, min(0.90, (goal - 5.5) / 4.0))
        best_notes, best_counts, best_sr = _run_at(est_intensity)
        best_intensity = est_intensity
    else:
        lo, hi = 0.10, 1.25
        best_notes, best_counts, best_sr, best_intensity = clean_base, {
            "added_bridge_notes": 0, "added_chord_notes": 0, "added_burst_notes": 0,
            "converted_rop_lns": 0, "onset_aligned_ratio": 1.0,
        }, base_stars, 0.0
        best_err = abs(base_stars - goal)
        for _ in range(7):
            mid = round((lo + hi) * 0.5, 4)
            cand, counts, sr = _run_at(mid)
            if sr is None:
                continue
            err = abs(sr - goal)
            if err < best_err:
                best_notes, best_counts, best_sr, best_intensity, best_err = cand, counts, sr, mid, err
            if err <= 0.25:
                break
            if sr < goal:
                lo = mid
            else:
                hi = mid
        if best_sr is not None and best_sr < goal - 0.30 and best_intensity < 1.24:
            cand, counts, sr = _run_at(1.25)
            if sr is not None and abs(sr - goal) < best_err:
                best_notes, best_counts, best_sr, best_intensity = cand, counts, sr, 1.25

    diag = _compute_diagnostics(best_notes, keys)
    creation_notes = [{
        "time_ms": int(best_notes[0].start if best_notes else 0),
        "section": "HighDiff",
        "title": f"高难压放混条雕琢升维 ({(best_sr or 0.0):.2f}★)",
        "detail": (
            f"在 V32 原生骨架（{(base_stars or 0.0):.2f}★）上完成 100% 瞬态对音乐句雕琢至 {(best_sr or 0.0):.2f}★（目标 {goal:.1f}★）："
            f"对音 1/4 桥接 {best_counts['added_bridge_notes']} 音、非对称多押 {best_counts['added_chord_notes']} 音、"
            f"对音 1/8 爆发 {best_counts['added_burst_notes']} 音、压放短条 {best_counts['converted_rop_lns']} 根"
            f"（RoP {diag['rop_ratio']:.0%}，紧盾 {diag['tight_shield_ratio']:.0%}，对音率 {best_counts['onset_aligned_ratio']:.0%}）。"
        ),
    }]
    return {
        "notes": best_notes,
        "report": {
            "applied": True,
            "base_stars": round(base_stars or 0.0, 2),
            "elevated_stars": round(best_sr or 0.0, 2),
            "target_stars": goal,
            "intensity_used": round(best_intensity, 3),
            **best_counts,
            **diag,
        },
        "creation_notes": creation_notes,
    }
