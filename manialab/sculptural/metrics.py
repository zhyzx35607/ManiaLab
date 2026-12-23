"""Coordination load and sculptural composition metrics."""
from __future__ import annotations

from collections import Counter, defaultdict
import math

from ..domain import Note
from .common import _hand_partition

def compute_coordination_load_profile(
    notes: list[Note],
    *,
    keys: int,
    work_beat_ms: float,
) -> list[dict]:
    """Compute per-event finger-action coordination load: raw (1*press + 1*release + 0.5*hold) & ergonomic eff."""
    if not notes:
        return []
    left_set, right_set, _ = _hand_partition(keys)
    holds = [n for n in notes if n.hold]
    ev_times = sorted({n.start for n in notes} | {n.end for n in holds})
    beat_ms = max(1.0, float(work_beat_ms))
    profile: list[dict] = []
    for t in ev_times:
        press_lanes = {n.lane for n in notes if abs(n.start - t) <= 15}
        release_lanes = {h.lane for h in holds if abs(h.end - t) <= 15}
        hold_notes = [h for h in holds if h.start < t - 15 and h.end > t + 15]
        raw_load = 1.0 * len(press_lanes) + 1.0 * len(release_lanes) + 0.5 * len(hold_notes)

        sustain_bonus = 0.0
        for h in hold_notes:
            dur_wb = (h.end - h.start) / beat_ms
            if dur_wb >= 2.0:
                sustain_bonus += 0.15
            if dur_wb >= 3.5:
                sustain_bonus += 0.10
            if keys >= 8 and h.lane in (0, 1, keys - 2, keys - 1):
                sustain_bonus += 0.10

        same_hand_bonus = 0.0
        for hset, is_left in ((left_set, True), (right_set, False)):
            h_holds = {h.lane for h in hold_notes if h.lane in hset}
            h_press = press_lanes & hset
            h_rel = release_lanes & hset
            if h_holds and (h_press or h_rel):
                same_hand_bonus += 0.35
            if h_rel and h_press:
                same_hand_bonus += 0.40
            pinky_l = 0 if is_left else (keys - 1)
            if keys >= 8 and pinky_l in h_holds and (h_press or h_rel):
                same_hand_bonus += 0.25

        eff_load = raw_load + sustain_bonus + same_hand_bonus
        profile.append({
            "time_ms": int(t),
            "raw_load": round(raw_load, 2),
            "eff_load": round(eff_load, 2),
            "presses": len(press_lanes),
            "releases": len(release_lanes),
            "holds": len(hold_notes),
        })
    return profile


def _compute_composition_metrics(
    notes: list[Note],
    *,
    keys: int,
    work_beat_ms: float,
    sections: list[dict],
) -> dict:
    left_set, right_set, _ = _hand_partition(keys)
    coord_profile = compute_coordination_load_profile(notes, keys=keys, work_beat_ms=work_beat_ms)
    raw_loads = sorted(p["raw_load"] for p in coord_profile)
    eff_loads = sorted(p["eff_load"] for p in coord_profile)
    mean_raw_load = round(sum(raw_loads) / len(raw_loads), 2) if raw_loads else 0.0
    p90_raw_load = round(raw_loads[int(0.9 * (len(raw_loads) - 1))], 2) if raw_loads else 0.0
    mean_eff_load = round(sum(eff_loads) / len(eff_loads), 2) if eff_loads else 0.0
    p90_eff_load = round(eff_loads[int(0.9 * (len(eff_loads) - 1))], 2) if eff_loads else 0.0
    by_lane: dict[int, list[Note]] = defaultdict(list)
    times: set[int] = set()
    holds = [n for n in notes if n.hold]
    for n in notes:
        by_lane[n.lane].append(n)
        times.add(n.start)
    sorted_t = sorted(times)

    ioi_lt_half = 0
    gap_lt_quarter = 0
    tap_jacks_05b = 0
    short_holds_lt_90 = sum(1 for h in holds if (h.end - h.start) < 90)
    half_ms_floor = round(0.47 * work_beat_ms)
    quarter_ms_floor = max(72, round(0.24 * work_beat_ms))

    for rows in by_lane.values():
        rows.sort(key=lambda x: (x.start, x.end))
        for a, b in zip(rows, rows[1:]):
            if b.start - a.start < half_ms_floor:
                ioi_lt_half += 1
            if b.start - a.end < quarter_ms_floor:
                gap_lt_quarter += 1
            if not a.hold and not b.hold and (b.start - a.start) < round(0.55 * work_beat_ms):
                tap_jacks_05b += 1

    durs_wb = [(h.end - h.start) / max(1.0, work_beat_ms) for h in holds]
    ln_0_5b_pct = round(100.0 * sum(1 for d in durs_wb if d < 0.72) / max(1, len(holds)), 1)
    rel_on_hit = round(
        100.0 * sum(
            1 for h in holds
            if any(abs(t - h.end) <= 15 for t in sorted_t)
        ) / max(1, len(holds)),
        1,
    ) if holds else 100.0

    lh = sum(1 for n in notes if n.lane in left_set)
    rh = sum(1 for n in notes if n.lane in right_set)
    hand_imbal = round(100.0 * abs(lh - rh) / max(1, lh + rh), 1)

    sec_reports = []
    for sec in sections:
        s_ms, e_ms = sec["start_ms"], sec["end_ms"]
        sec_notes = [n for n in notes if s_ms <= n.start < e_ms]
        dur_s = max(1.0, (e_ms - s_ms) / 1000.0)
        sec_holds = sum(1 for n in sec_notes if n.hold)
        sec_cp = [p for p in coord_profile if s_ms <= p["time_ms"] < e_ms]
        sec_raw_vals = sorted(p["raw_load"] for p in sec_cp)
        sec_eff_vals = [p["eff_load"] for p in sec_cp]
        sec_reports.append({
            "index": sec["index"],
            "role": sec["role"],
            "section_style": sec.get("section_style"),
            "chorus_tier": sec.get("chorus_tier", 0),
            "is_instrumental": sec.get("is_instrumental", False),
            "intensity": sec["intensity"],
            "motif_group_id": sec["motif_group_id"],
            "start_ms": s_ms,
            "end_ms": e_ms,
            "objects": len(sec_notes),
            "nps": round(len(sec_notes) / dur_s, 2),
            "ln_pct": round(100.0 * sec_holds / max(1, len(sec_notes)), 1),
            "mean_raw_load": round(sum(sec_raw_vals) / len(sec_raw_vals), 2) if sec_raw_vals else 0.0,
            "p90_raw_load": round(sec_raw_vals[int(0.9 * (len(sec_raw_vals) - 1))], 2) if sec_raw_vals else 0.0,
            "mean_eff_load": round(sum(sec_eff_vals) / len(sec_eff_vals), 2) if sec_eff_vals else 0.0,
        })

    # Same-hand independence & outer pinky-anchor telemetry (critical for 8K/9K/10K craft!)
    by_t_cnt: Counter[int] = Counter(n.start for n in notes)
    chord_4plus_pct = round(
        100.0 * sum(1 for c in by_t_cnt.values() if c >= 4) / max(1, len(by_t_cnt)), 1
    )
    same_hand_indep = 0
    pinky_anchor_indep = 0
    active_peaks: list[int] = []
    for t in sorted_t:
        act_holds_t = [h for h in holds if h.start < t - 15 and h.end > t + 15]
        act_lanes_t = {h.lane for h in act_holds_t}
        active_peaks.append(len(act_holds_t) + by_t_cnt[t])
    for n in notes:
        hset = left_set if n.lane in left_set else (right_set if n.lane in right_set else set())
        if not hset:
            continue
        act_l_same = {h.lane for h in holds if h.start < n.start - 15 and h.end > n.start + 15 and h.lane in hset}
        if act_l_same:
            same_hand_indep += 1
            pinky_l = 0 if n.lane in left_set else (keys - 1)
            if pinky_l in act_l_same and n.lane != pinky_l:
                pinky_anchor_indep += 1
    p90_active = sorted(active_peaks)[int(0.9 * (len(active_peaks) - 1))] if active_peaks else 0

    return {
        "objects": len(notes),
        "taps": len(notes) - len(holds),
        "holds": len(holds),
        "ln_pct": round(100.0 * len(holds) / max(1, len(notes)), 1),
        "ln_0_5b_pct": ln_0_5b_pct,
        "rel_on_hit_pct": rel_on_hit,
        "hand_imbalance_pct": hand_imbal,
        "same_hand_indep_pct": round(100.0 * same_hand_indep / max(1, len(notes)), 1),
        "pinky_anchor_indep_pct": round(100.0 * pinky_anchor_indep / max(1, len(notes)), 1),
        "p90_active": p90_active,
        "mean_raw_load": mean_raw_load,
        "p90_raw_load": p90_raw_load,
        "mean_eff_load": mean_eff_load,
        "p90_eff_load": p90_eff_load,
        "chord_4plus_pct": chord_4plus_pct,
        "minijacks_lt_half_beat": ioi_lt_half,
        "same_lane_gap_lt_quarter_beat": gap_lt_quarter,
        "tap_jacks_05b": tap_jacks_05b,
        "short_holds_lt_90ms": short_holds_lt_90,
        "sections": sec_reports,
    }

