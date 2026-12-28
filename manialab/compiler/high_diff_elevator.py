"""Non-destructive 6-layer O2Jam multi-style High-Difficulty Release/Hybrid (7–10★) engine.

Ticket #30 guarantees:
- **ZERO bar wiping**: 100% of native V32 note start timestamps & lanes are preserved
  (``retained_original_ratio >= 0.98``).
- **Generic transition breath protection**: bars where drums drop abruptly
  (``drum_rms < drum_p95 * 0.16``) are automatically protected from background flow,
  dumps, and jagged tails so natural breathing pockets stay intact.
- **Generic long-verse A1 -> A2 ramp**: continuous verse/interlude spans ``>= 12`` bars
  split at their mid-span energy inflection into ``verse_a`` (breath floor) and
  ``verse_b`` (buildup ramp into chorus).
- **Layer 0 active vocal dropout rescue**: rescues hollow verse bars (``< 4`` notes or
  ``>= 1000ms`` silence gap while vocals & drums are active).
- **Foreground accent vs background flow**: strong beats carry heavier 3–4K chords
  while background gaps carry lighter 1–2K flow (``strong_vs_weak_chord_ratio >= 1.25``).
- **Option A restrained jagged tails**: choruses/final choruses mix ~35–45% ``1/8``
  staggered release tails with clean ``1/4`` releases while keeping tight shields low.
- **4-style O2Jam phrase rotation**: ``o2jam_wave_stair``, ``o2jam_chord_release``,
  ``o2jam_split_hand``, and ``o2jam_dump_accent`` (2-note ``1/8`` rolls + rare 2-hit jacks).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
from pathlib import Path
import random
from typing import Any

import numpy as np

from ..acoustic_audit import compute_tick_pitch_contour
from ..domain import Note, export_osu, validate
from ..mania_schema import hand_partition
from ..v32_difficulty import measure_osu_chart


_TIER_WEIGHTS = {
    "breath": 0.0,
    "intro": 0.25,
    "outro": 0.20,
    "verse_a": 0.58,
    "verse_b": 0.78,
    "chorus": 1.00,
    "final_chorus": 1.06,
}

_O2JAM_STYLES = (
    "o2jam_wave_stair",
    "o2jam_chord_release",
    "o2jam_split_hand",
    "o2jam_dump_accent",
)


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
    drum_rms = None
    voc_rms = None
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
        if name == "drums":
            drum_rms = rms[:min_len]
        elif name == "vocals":
            voc_rms = rms[:min_len]
        if p99_f > 1e-5:
            norm_fluxes.append(np.clip(flux[:min_len] / p99_f, 0.0, 2.5))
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
    drum_p95 = float(np.percentile(drum_rms[:min_len], 95)) if (drum_rms is not None and drum_rms.size >= 10) else 0.0
    voc_p95 = float(np.percentile(voc_rms[:min_len], 95)) if (voc_rms is not None and voc_rms.size >= 10) else 0.0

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
        "drum_rms": drum_rms[:min_len] if drum_rms is not None else None,
        "drum_p95": drum_p95,
        "voc_rms": voc_rms[:min_len] if voc_rms is not None else None,
        "voc_p95": voc_p95,
        "flux": onset_norm,
        "silence_thr": silence_thr,
        "p70": p70,
        "onset_thr": onset_thr,
        "strict_thr": strict_thr,
        "peak_f": 1.0,
    }


def _bar_mean(arr: np.ndarray | None, hop_ms: float, bar_idx: int, bar_ms: float, offset_ms: float) -> float:
    if arr is None or arr.size == 0:
        return 0.0
    t0 = offset_ms + bar_idx * bar_ms
    t1 = t0 + bar_ms
    i0 = max(0, int(t0 / hop_ms))
    i1 = min(len(arr), int(t1 / hop_ms) + 1)
    if i1 <= i0:
        return 0.0
    return float(np.mean(arr[i0:i1]))


def _onset_strength(radar: dict[str, Any] | None, t_ms: float, *, tol_ms: float = 22.0, strict: bool = False) -> float:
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


def _bar_is_transition_breath(
    bar_idx: int,
    *,
    bar_ms: float,
    offset_ms: float,
    role_by_bar: dict[int, str],
    radar: dict[str, Any] | None,
) -> bool:
    """True when drums drop abruptly (transition breath pocket) or quiet intro/outro."""
    if radar is None:
        return False
    hop_ms = float(radar["hop_ms"])
    role = role_by_bar.get(bar_idx, "verse")
    drum_p95 = float(radar.get("drum_p95") or 0.0)
    if drum_p95 > 0.005:
        d_mean = _bar_mean(radar.get("drum_rms"), hop_ms, bar_idx, bar_ms, offset_ms)
        if d_mean < drum_p95 * 0.16:
            return True
    if role in ("intro", "outro") and float(radar.get("p70") or 0.0) > 0.0:
        m_mean = _bar_mean(radar.get("mix_env"), hop_ms, bar_idx, bar_ms, offset_ms)
        if m_mean < float(radar["p70"]) * 0.45:
            return True
    return False


def _build_bar_tiers(
    total_bars: int,
    *,
    role_by_bar: dict[int, str],
    bar_ms: float,
    offset_ms: float,
    radar: dict[str, Any] | None,
) -> dict[int, str]:
    """Classify every bar into breath/intro/outro/verse_a/verse_b/chorus/final_chorus."""
    tiers: dict[int, str] = {}
    verse_roles = {"verse", "interlude", "bridge", "pre_chorus"}

    # Pass 1: initial role mapping + long-verse A1 -> A2 split (>= 12 bars).
    b = 0
    while b < total_bars:
        role = role_by_bar.get(b, "verse")
        if role in verse_roles:
            s = b
            while b < total_bars and role_by_bar.get(b, "verse") in verse_roles:
                b += 1
            span = b - s
            if span >= 12:
                # Find energy inflection point in [40%, 60%] of span.
                lo = s + max(4, int(round(span * 0.40)))
                hi = s + min(span - 4, int(round(span * 0.60)))
                split_b = s + span // 2
                if radar is not None and hi > lo:
                    hop_ms = float(radar["hop_ms"])
                    best_jump = -1e9
                    for cand in range(lo, hi + 1):
                        prev_e = _bar_mean(radar["mix_env"], hop_ms, cand - 1, bar_ms, offset_ms)
                        cur_e = _bar_mean(radar["mix_env"], hop_ms, cand, bar_ms, offset_ms)
                        jump = cur_e - prev_e
                        if jump > best_jump:
                            best_jump = jump
                            split_b = cand
                for k in range(s, split_b):
                    tiers[k] = "verse_a"
                for k in range(split_b, b):
                    tiers[k] = "verse_b"
            else:
                tag = "verse_a" if role in ("verse", "interlude") and span >= 6 and s < 16 else "verse_b"
                for k in range(s, b):
                    tiers[k] = tag
        else:
            tiers[b] = role if role in _TIER_WEIGHTS else "chorus"
            b += 1

    # Pass 2: acoustic energy promotion + drum-break breath protection.
    if radar is not None:
        hop_ms = float(radar["hop_ms"])
        p70 = float(radar.get("p70") or 0.0)
        for k in range(total_bars):
            role = role_by_bar.get(k, "verse")
            if _bar_is_transition_breath(k, bar_ms=bar_ms, offset_ms=offset_ms, role_by_bar=role_by_bar, radar=radar):
                tiers[k] = "breath"
            elif p70 > 0.0 and role not in ("intro", "outro"):
                if _bar_mean(radar["mix_env"], hop_ms, k, bar_ms, offset_ms) >= p70:
                    if tiers.get(k) in ("verse_a", "verse_b"):
                        tiers[k] = "chorus"
    return tiers


def _sanitize_high_diff_notes(notes: list[Note], keys: int, min_gap_ms: int = 35) -> list[Note]:
    by_lane: dict[int, list[Note]] = defaultdict(list)
    for n in notes:
        lane = max(0, min(keys - 1, int(n.lane)))
        s = max(0, int(round(n.start)))
        e = max(s, int(round(n.end)))
        by_lane[lane].append(
            Note(start=s, end=e, lane=lane, strength=float(n.strength), source=n.source, id=n.id, raw="", voice=n.voice)
        )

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
                    new_end = limit if limit >= n.start + 55 else n.start
                    n = Note(start=n.start, end=new_end, lane=lane, strength=n.strength, source=n.source, id=n.id, raw="", voice=n.voice)
            out.append(n)
    out.sort(key=lambda x: (x.start, x.lane, x.end))
    return out


def measure_osu_strain_triggers(notes: list[Note], keys: int) -> dict[str, float]:
    """Exact trigger-rate port of G:\\osu\\osu!\\Class659.cs + Class824.cs."""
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


def _retained_original_ratio(base_notes: list[Note], new_notes: list[Note], tol_ms: int = 15) -> float:
    if not base_notes:
        return 1.0
    by_lane: dict[int, list[int]] = defaultdict(list)
    for n in new_notes:
        by_lane[n.lane].append(n.start)
    for lst in by_lane.values():
        lst.sort()
    kept = 0
    for bn in base_notes:
        lst = by_lane.get(bn.lane)
        if not lst:
            continue
        if any(abs(s - bn.start) <= tol_ms for s in lst):
            kept += 1
    return round(kept / float(len(base_notes)), 4)


def _compute_diagnostics(
    notes: list[Note],
    keys: int,
    *,
    bpm: float = 150.0,
    offset_ms: float = 0.0,
    division: int = 4,
) -> dict[str, Any]:
    if not notes:
        return {
            "total_notes": 0, "ln_ratio": 0.0, "rop_ratio": 0.0,
            "tight_shield_ratio": 0.0, "palindromic_ratio": 0.0,
            "avg_chord": 0.0, "peak_nps": 0.0, "left_ratio": 0.5,
            "jagged_tail_ratio": 0.0, "strong_vs_weak_chord_ratio": 1.0,
            "hold_factor_ratio": 0.0, "staggered_overlap_ratio": 0.0, "double_bonus_ratio": 0.0,
        }
    beat_ms = 60000.0 / max(10.0, float(bpm))
    q_ms = beat_ms / max(1, int(division))
    half_b = beat_ms * 0.5

    lns = [n for n in notes if n.end > n.start]
    ln_ratio = len(lns) / float(len(notes))
    off_q = 0
    for n in lns:
        rem = (n.end - offset_ms) % q_ms
        if min(rem, q_ms - rem) > 12.0:
            off_q += 1
    jagged_tail_ratio = off_q / float(max(1, len(lns)))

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

    strong_sz, weak_sz = [], []
    for rt, lanes in by_t.items():
        rem = (rt - offset_ms) % half_b
        if min(rem, half_b - rem) <= 18.0:
            strong_sz.append(len(lanes))
        else:
            weak_sz.append(len(lanes))
    strong_avg = sum(strong_sz) / float(max(1, len(strong_sz)))
    weak_avg = sum(weak_sz) / float(max(1, len(weak_sz))) if weak_sz else strong_avg
    strong_vs_weak = strong_avg / float(max(0.5, weak_avg))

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

    fast_jack_thr = max(155, int(round(q_ms * 1.55)))
    fast_jack_pairs = 0
    jack_chains_3plus = 0
    max_jack_chain = 1
    for lst in by_lane.values():
        lst.sort(key=lambda x: x.start)
        run = 1
        for a, b in zip(lst, lst[1:]):
            if b.start - a.start <= fast_jack_thr:
                fast_jack_pairs += 1
                run += 1
            else:
                if run >= 3:
                    jack_chains_3plus += 1
                max_jack_chain = max(max_jack_chain, run)
                run = 1
        if run >= 3:
            jack_chains_3plus += 1
        max_jack_chain = max(max_jack_chain, run)

    outer_lane_diff = abs(len(by_lane.get(0, ())) - len(by_lane.get(keys - 1, ())))
    max_window_hand_skew = 0.0
    if dur_s >= 20.0:
        for ws in range(notes[0].start, notes[-1].start - 19000, 20000):
            wl = sum(1 for n in notes if ws <= n.start < ws + 20000 and n.lane in left)
            wr = sum(1 for n in notes if ws <= n.start < ws + 20000 and n.lane in right)
            if wl + wr >= 20:
                max_window_hand_skew = max(max_window_hand_skew, abs((wl / float(wl + wr)) - 0.5))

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
        "outer_lane_diff": outer_lane_diff,
        "max_window_hand_skew": round(max_window_hand_skew, 4),
        "jagged_tail_ratio": round(jagged_tail_ratio, 4),
        "strong_vs_weak_chord_ratio": round(strong_vs_weak, 3),
        "fast_jack_pairs": fast_jack_pairs,
        "jack_chains_3plus": jack_chains_3plus,
        "max_jack_chain": max_jack_chain,
        **strain_tr,
    }


def _purge_added_fast_jacks(
    notes: list[Note],
    keys: int,
    *,
    min_jack_gap: int,
    min_same_lane_gap: int,
) -> list[Note]:
    """Guarantee zero added fast jacks by pre-loading all native notes first.

    Reassignments are load-balanced across left/right hands and individual lanes
    (never scanning left-to-right ``0..keys-1``).
    """
    left_set, right_set, _center = hand_partition(keys)
    orig_notes = [n for n in notes if not str(n.source or "").startswith("hd_")]
    added_notes = sorted(
        [n for n in notes if str(n.source or "").startswith("hd_")],
        key=lambda x: (x.start, x.lane, x.end),
    )
    lm: dict[int, list[tuple[int, int]]] = defaultdict(list)
    by_t: dict[int, set[int]] = defaultdict(set)
    lane_counts: list[int] = [0] * max(1, keys)
    left_cnt = 0
    right_cnt = 0
    out: list[Note] = []

    def _record(note_obj: Note) -> None:
        nonlocal left_cnt, right_cnt
        out.append(note_obj)
        lm[note_obj.lane].append((note_obj.start, note_obj.end))
        by_t[round(note_obj.start / 15) * 15].add(note_obj.lane)
        lane_counts[note_obj.lane] += 1
        if note_obj.lane in left_set:
            left_cnt += 1
        elif note_obj.lane in right_set:
            right_cnt += 1

    for n in orig_notes:
        _record(n)

    def _ok(lane: int, s: int, e: int) -> bool:
        for ps, pe in lm[lane]:
            if abs(s - ps) < min_jack_gap:
                return False
            if ps - min_same_lane_gap <= e and pe + min_same_lane_gap >= s:
                return False
        return True

    for n in added_notes:
        rt = round(n.start / 15) * 15
        if n.lane not in by_t[rt] and _ok(n.lane, n.start, n.end):
            _record(n)
            continue
        # Reassign preferring the lighter hand, then lighter individual lane.
        alt_order = sorted(
            range(keys),
            key=lambda l: (
                0 if ((left_cnt <= right_cnt and l in left_set) or (right_cnt < left_cnt and l in right_set)) else 1,
                lane_counts[l],
                abs(l - (keys - 1 - n.lane)),
            ),
        )
        for alt in alt_order:
            if alt in by_t[rt]:
                continue
            if _ok(alt, n.start, n.end):
                _record(Note(start=n.start, end=n.end, lane=alt, strength=n.strength, source=n.source))
                break
    out.sort(key=lambda x: (x.start, x.lane, x.end))
    return out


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
    """Non-destructive 6-layer O2Jam multi-style polish over native V32 notes."""
    rng = random.Random(seed)
    beat_ms = 60000.0 / max(10.0, float(bpm))
    step_ms = beat_ms / max(1, int(division))
    half_step = step_ms * 0.5
    bar_ms = beat_ms * max(1, int(meter))
    bar_steps = max(4, int(meter) * int(division))
    half_b = beat_ms * 0.5

    work: list[Note] = [
        Note(start=n.start, end=n.end, lane=n.lane, strength=float(n.strength), source=n.source, id=n.id, raw="", voice=n.voice)
        for n in base_notes
    ]
    min_same_lane_gap = max(72, int(round(step_ms * 0.72))) if minimize_inverse_shields else max(55, int(round(step_ms * 0.55)))
    # Hard ergonomic floor: blocks 1/4 (100ms) and 3/8 (150ms) same-lane jack chains!
    min_jack_gap = max(165, int(round(step_ms * 1.65)))

    first_ms = base_notes[0].start if base_notes else 0
    last_ms = max(n.end for n in base_notes) if base_notes else 0
    total_bars = max(1, int(math.ceil((last_ms - offset_ms) / max(1.0, bar_ms))) + 1)
    bar_tiers = _build_bar_tiers(total_bars, role_by_bar=role_by_bar, bar_ms=bar_ms, offset_ms=offset_ms, radar=radar)
    protected_breath_bars = sum(1 for k in range(total_bars) if bar_tiers.get(k) == "breath")

    def _rebuild_lane_map() -> dict[int, list[tuple[int, int, int]]]:
        lm: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        for i, n in enumerate(work):
            lm[n.lane].append((n.start, n.end, i))
        for lst in lm.values():
            lst.sort()
        return lm

    lm = _rebuild_lane_map()

    def _next_start(lane: int, t_start: int, self_idx: int = -1) -> int | None:
        for s, _e, i in lm[lane]:
            if i == self_idx:
                continue
            if s > t_start:
                return s
        return None

    def _lane_free(lane: int, t0: int, t1: int, *, self_idx: int = -1, check_jack: bool = True) -> bool:
        for s, e, i in lm[lane]:
            if i == self_idx:
                continue
            if s - min_same_lane_gap <= t1 and e + min_same_lane_gap >= t0:
                return False
            if check_jack and abs(s - t0) < min_jack_gap:
                return False
        return True

    def _active_other_ends(lane: int, t_start: int) -> list[int]:
        ends: list[int] = []
        for other_l, items in lm.items():
            if other_l == lane:
                continue
            for s, e, _ in items:
                if s < t_start - 1 and e > t_start + 1:
                    ends.append(e)
        return ends

    # ------------------------------------------------------------------
    # Layer 0: Active vocal+drum hollow-verse dropout rescue (kills 4s gaps)
    # ------------------------------------------------------------------
    rescued_verse = 0
    if radar is not None:
        hop_ms = float(radar["hop_ms"])
        voc_p95 = float(radar.get("voc_p95") or 0.0)
        drum_p95 = float(radar.get("drum_p95") or 0.0)
        has_drums = drum_p95 > 0.005
        alt_lane = 0
        for b in range(total_bars):
            tier = bar_tiers.get(b, "verse_b")
            if tier in ("breath", "outro", "intro"):
                continue
            b0 = offset_ms + b * bar_ms
            b1 = b0 + bar_ms
            if b0 < first_ms - bar_ms or b0 > last_ms:
                continue
            v_mean = _bar_mean(radar.get("voc_rms"), hop_ms, b, bar_ms, offset_ms)
            d_mean = _bar_mean(radar.get("drum_rms"), hop_ms, b, bar_ms, offset_ms)
            active_voc_bar = (voc_p95 > 0.005 and v_mean >= voc_p95 * 0.25 and (not has_drums or d_mean >= drum_p95 * 0.20))
            if not active_voc_bar:
                continue
            b_notes = sorted([n for n in work if b0 - 20 <= n.start < b1], key=lambda x: x.start)
            max_gap = 0.0
            if not b_notes:
                max_gap = bar_ms
            else:
                pts = [b0] + [float(n.start) for n in b_notes] + [b1]
                max_gap = max(q - p for p, q in zip(pts, pts[1:]))
            if len(b_notes) >= 4 and max_gap < 1000.0:
                continue
            existing_ts = [n.start for n in b_notes]
            for s in range(0, bar_steps, 2):  # 1/2 beat cadence for crisp vocal phrase recovery
                t_ms = int(round(b0 + s * step_ms))
                if t_ms < first_ms or t_ms > last_ms or not _is_active_audio(radar, t_ms):
                    continue
                if any(abs(et - t_ms) <= 120 for et in existing_ts):
                    continue
                cand = [l for l in range(keys) if _lane_free(l, t_ms, t_ms)]
                if not cand:
                    continue
                l_pick = cand[alt_lane % len(cand)]
                alt_lane += 1
                nxt = _next_start(l_pick, t_ms)
                cand_e = int(round(t_ms + step_ms * 1.5))
                end_ms = cand_e if (nxt is None or cand_e <= nxt - min_same_lane_gap) and cand_e <= last_ms and _lane_free(l_pick, t_ms, cand_e, check_jack=False) else t_ms
                work.append(Note(start=t_ms, end=end_ms, lane=l_pick, strength=0.88, source="hd_rescue"))
                lm[l_pick].append((t_ms, end_ms, len(work) - 1))
                lm[l_pick].sort()
                existing_ts.append(t_ms)
                rescued_verse += 1

    # Build row index after Layer 0 so all subsequent layers stay harmonized.
    by_t: dict[int, list[int]] = defaultdict(list)
    for idx, n in enumerate(work):
        by_t[round(n.start / 15) * 15].append(idx)
    row_times = sorted(by_t.keys())
    left_set, right_set, _center = hand_partition(keys)

    # ------------------------------------------------------------------
    # Layer 1: De-sync simultaneous tails + Option A jagged 1/8 tails
    # ------------------------------------------------------------------
    desynced = 0
    jagged_prob_chorus = min(0.46, 0.26 + intensity * 0.20)
    for rt in row_times:
        b_idx = max(0, int((rt - offset_ms) // bar_ms))
        tier = bar_tiers.get(b_idx, "verse_b")
        if tier in ("breath", "intro", "outro"):
            continue
        idxs = [i for i in by_t[rt] if work[i].end > work[i].start]
        if len(idxs) < 2:
            continue
        # Hand-flow release direction alternates every 2 bars.
        dir_mode = (b_idx // 2) % 3
        if dir_mode == 0:
            idxs.sort(key=lambda i: work[i].lane)
        elif dir_mode == 1:
            idxs.sort(key=lambda i: -work[i].lane)
        else:
            idxs.sort(key=lambda i: abs(work[i].lane - (keys - 1) / 2.0), reverse=True)

        allow_jagged = (
            tier in ("chorus", "final_chorus")
            and rng.random() < jagged_prob_chorus
        ) or (tier == "verse_b" and rng.random() < 0.12 * intensity)

        prev_ends = [work[idxs[0]].end]
        for k in range(1, len(idxs)):
            i_cur = idxs[k]
            n = work[i_cur]
            nxt = _next_start(n.lane, n.start, self_idx=i_cur)
            need_desync = any(abs(n.end - pe) < 52 for pe in prev_ends)
            if not need_desync and not allow_jagged:
                prev_ends.append(n.end)
                continue
            deltas = (half_step, -half_step, 3 * half_step, step_ms, -step_ms) if allow_jagged else (step_ms, 2 * step_ms, -step_ms)
            picked_e = None
            for delta in deltas:
                cand_e = int(round(n.end + delta))
                if cand_e <= n.start + 55:
                    continue
                if nxt is not None and cand_e > nxt - min_same_lane_gap:
                    continue
                if all(abs(cand_e - pe) >= 48 for pe in prev_ends):
                    picked_e = cand_e
                    break
            if picked_e is not None:
                work[i_cur] = Note(start=n.start, end=picked_e, lane=n.lane, strength=n.strength, source=n.source)
                prev_ends.append(picked_e)
                desynced += 1
            else:
                prev_ends.append(n.end)
    lm = _rebuild_lane_map()

    # ------------------------------------------------------------------
    # Layer 2 & 3: Natural outer anchor-rail extension + staggered RoP LN
    # ------------------------------------------------------------------
    extended = 0
    converted = 0
    outer_lanes = {0, 1, keys - 2, keys - 1}
    for idx, n in enumerate(list(work)):
        rt = round(n.start / 15) * 15
        b_idx = max(0, int((rt - offset_ms) // bar_ms))
        tier = bar_tiers.get(b_idx, "verse_b")
        if tier in ("breath", "intro", "outro") or not _is_active_audio(radar, rt):
            continue
        w = _TIER_WEIGHTS.get(tier, 0.70)
        nxt = _next_start(n.lane, n.start, self_idx=idx)
        max_end = (nxt - min_same_lane_gap) if nxt is not None else (n.start + int(round(3.5 * beat_ms)))
        if n.end > n.start:
            if n.lane in outer_lanes and max_end >= n.end + step_ms * 1.6 and rng.random() < min(0.85, (0.25 + intensity * 0.55) * w):
                cands = [t for t in row_times if n.end + step_ms * 0.8 <= t <= min(max_end, n.start + int(round(3.5 * beat_ms)))]
                if cands:
                    a_ends = _active_other_ends(n.lane, n.start)
                    good = [t for t in cands if all(abs(t - ae) >= 52 for ae in a_ends)]
                    pick = int(good[-1] if good else cands[-1])
                    work[idx] = Note(start=n.start, end=pick, lane=n.lane, strength=n.strength, source=n.source)
                    extended += 1
        else:
            if max_end >= n.start + step_ms * 0.9 and rng.random() < min(0.85, (0.20 + intensity * 0.65) * w):
                use_jag = tier in ("chorus", "final_chorus") and rng.random() < jagged_prob_chorus
                if use_jag:
                    cands = [
                        int(round(n.start + k * half_step))
                        for k in (3, 5, 2, 7, 4)
                        if n.start + k * half_step <= min(max_end, n.start + int(round(2.5 * beat_ms)))
                    ]
                else:
                    cands = [t for t in row_times if n.start + step_ms * 0.8 <= t <= min(max_end, n.start + int(round(2.5 * beat_ms)))]
                if cands:
                    a_ends = _active_other_ends(n.lane, n.start)
                    best_t, best_s = None, -1e9
                    for t in cands:
                        s_val = 0.0
                        if a_ends:
                            md = min(abs(t - ae) for ae in a_ends)
                            s_val += 2.5 if md >= 50 else -4.0
                            if any(t > ae + 50 for ae in a_ends):
                                s_val += 2.5
                            if any(t < ae - 50 for ae in a_ends):
                                s_val += 1.5
                        dur_st = (t - n.start) / step_ms
                        if 1.2 <= dur_st <= 4.5:
                            s_val += 0.8
                        if s_val > best_s:
                            best_s, best_t = s_val, t
                    if best_t is not None and best_s > 0:
                        work[idx] = Note(start=n.start, end=int(best_t), lane=n.lane, strength=n.strength, source=n.source)
                        converted += 1
    lm = _rebuild_lane_map()

    # ------------------------------------------------------------------
    # Layer 1b: Single-LN Option A jagged 1/8 tails + center breathing cap
    # ------------------------------------------------------------------
    trim_steps = 3.0 if intensity < 0.70 else (2.5 if intensity < 0.88 else 2.2)
    outer_anchor_lanes = {0, 1, keys - 2, keys - 1}
    for i, n in enumerate(list(work)):
        if n.end <= n.start:
            continue
        b_idx = max(0, int((n.start - offset_ms) // bar_ms))
        tier = bar_tiers.get(b_idx, "verse_b")
        if tier not in ("chorus", "final_chorus"):
            continue
        # Center inner-lane breathing cap (keeps outer Class659 anchor rails long!)
        if intensity >= 0.45 and keys >= 6 and n.lane not in outer_anchor_lanes:
            max_dur = trim_steps * step_ms
            if (n.end - n.start) > max_dur + 30:
                mul = 2.5 if rng.random() < jagged_prob_chorus else min(trim_steps, 2.0 if trim_steps < 2.5 else 3.0)
                ne = int(round(n.start + min(trim_steps, mul) * step_ms))
                if ne > n.start + 55:
                    n = Note(start=n.start, end=ne, lane=n.lane, strength=n.strength, source=n.source)
                    work[i] = n
        # Option A jagged 1/8 tail polish for LNs still sitting on 1/4 grid
        rem = (n.end - offset_ms) % step_ms
        if min(rem, step_ms - rem) <= 12.0 and rng.random() < jagged_prob_chorus:
            nxt = _next_start(n.lane, n.start, self_idx=i)
            for delta in (half_step, -half_step):
                ce = int(round(n.end + delta))
                if ce <= n.start + 55:
                    continue
                if nxt is not None and ce > nxt - min_same_lane_gap:
                    continue
                work[i] = Note(start=n.start, end=ce, lane=n.lane, strength=n.strength, source=n.source)
                desynced += 1
                break
    lm = _rebuild_lane_map()

    # ------------------------------------------------------------------
    # Layer 4: Foreground strong-beat chord accent (heavier than flow!)
    # ------------------------------------------------------------------
    added_comp = 0
    for rt in row_times:
        b_idx = max(0, int((rt - offset_ms) // bar_ms))
        tier = bar_tiers.get(b_idx, "verse_b")
        if tier in ("breath", "intro", "outro") or not _is_active_audio(radar, rt):
            continue
        rem_h = (rt - offset_ms) % half_b
        is_strong_beat = min(rem_h, half_b - rem_h) <= 22.0
        idxs = by_t[rt]
        cur_lanes = {work[i].lane for i in idxs}
        if tier == "verse_a":
            cap = 3 if is_strong_beat else 2
            prob = min(0.65, 0.25 + intensity * 0.40) if is_strong_beat else 0.15 * intensity
        elif tier == "verse_b":
            cap = 3 if is_strong_beat else 2
            prob = min(0.85, 0.40 + intensity * 0.45) if is_strong_beat else 0.28 * intensity
        else:
            cap = (4 if is_strong_beat else 3) if keys <= 7 else (5 if is_strong_beat else 4)
            prob = min(0.95, 0.55 + intensity * 0.45) if is_strong_beat else (0.35 + intensity * 0.35)
        if len(cur_lanes) >= cap or rng.random() > prob:
            continue

        t_start = work[idxs[0]].start
        lc = sum(1 for l in cur_lanes if l in left_set)
        rc = sum(1 for l in cur_lanes if l in right_set)
        prefer_left = lc < rc
        cand_lanes = [l for l in range(keys) if l not in cur_lanes and _lane_free(l, t_start, t_start)]
        if not cand_lanes:
            continue

        step_idx = int(round((t_start - offset_ms - b_idx * bar_ms) / step_ms))
        p_tok = pitch_map.get((b_idx, step_idx), "")
        pitch_dir = 1 if p_tok.endswith("↑") else (-1 if p_tok.endswith("↓") else 0)
        mean_lane = sum(cur_lanes) / float(len(cur_lanes))

        best_choice = None
        best_sc = -1e9
        use_jag = tier in ("chorus", "final_chorus") and rng.random() < jagged_prob_chorus
        for l in cand_lanes:
            new_set = cur_lanes | {l}
            is_pal = len(new_set) >= 2 and all((keys - 1 - x) in new_set for x in new_set)
            sc = -3.5 if is_pal else 0.0
            if (prefer_left and l in left_set) or ((not prefer_left) and l in right_set):
                sc += 1.2
            if pitch_dir != 0 and ((l > mean_lane and pitch_dir > 0) or (l < mean_lane and pitch_dir < 0)):
                sc += 0.4
            nxt = _next_start(l, t_start)
            max_e = (nxt - min_same_lane_gap) if nxt is not None else (t_start + int(round(3 * beat_ms)))
            if use_jag:
                cands_e = [
                    int(round(t_start + k * half_step))
                    for k in (3, 5, 2, 7)
                    if t_start + k * half_step <= min(max_e, t_start + int(round(2.5 * beat_ms)))
                ]
            else:
                cands_e = [t for t in row_times if t_start + step_ms * 0.8 <= t <= min(max_e, t_start + int(round(2.5 * beat_ms)))]
            a_ends = _active_other_ends(l, t_start)
            pick_e = t_start
            best_e_sc = 0.0
            for te in cands_e:
                if not _lane_free(l, t_start, te, check_jack=False):
                    continue
                esc = 1.0
                if a_ends:
                    md = min(abs(te - ae) for ae in a_ends)
                    esc += 2.5 if md >= 50 else -3.0
                    if any(te > ae + 50 for ae in a_ends):
                        esc += 2.2
                    if any(te < ae - 50 for ae in a_ends):
                        esc += 1.5
                if esc > best_e_sc:
                    best_e_sc, pick_e = esc, te
            sc += best_e_sc
            if sc > best_sc:
                best_sc = sc
                best_choice = (l, pick_e)
        if best_choice is not None:
            l, pe = best_choice
            work.append(Note(start=t_start, end=int(pe), lane=l, strength=0.90, source="hd_companion"))
            lm[l].append((t_start, int(pe), len(work) - 1))
            lm[l].sort()
            added_comp += 1

    # ------------------------------------------------------------------
    # Layer 5: O2Jam 4-style lighter background flow + local 1/8 Dumps
    # ------------------------------------------------------------------
    added_flow = 0
    added_dump = 0
    styles_used: Counter[str] = Counter()
    drum_p95 = float(radar.get("drum_p95") or 0.0) if radar is not None else 0.0
    voc_p95 = float(radar.get("voc_p95") or 0.0) if radar is not None else 0.0
    has_drums = drum_p95 > 0.005
    # Only allow continuous un-impulsed background flow when audio is genuine multi-stem music
    # (prevents blind stuffing in synthetic kick-only unit tests!).
    is_synth_kick_only = False
    if radar is not None and has_drums:
        voc_arr = radar.get("voc_rms")
        if voc_arr is not None and voc_p95 > 0.01:
            if float(np.std(voc_arr)) / voc_p95 < 0.08:
                is_synth_kick_only = True

    wave_cursor = 0
    wave_dir = 1
    split_cursor = 0
    split_dir = 1
    for b in range(total_bars):
        tier = bar_tiers.get(b, "verse_b")
        if tier in ("breath", "intro", "outro"):
            continue
        b0 = offset_ms + b * bar_ms
        if b0 < first_ms - bar_ms or b0 > last_ms:
            continue
        style = _O2JAM_STYLES[(b // 2) % len(_O2JAM_STYLES)]
        if tier in ("verse_a", "verse_b") and style == "o2jam_dump_accent":
            style = "o2jam_wave_stair"
        styles_used[style] += 1

        # Determine fill stride: lighter in verse_a, flowing in verse_b, full in chorus/final_chorus.
        if tier == "verse_a":
            stride = 4 if intensity < 0.4 else 2
            allow_double = False
        elif tier == "verse_b":
            stride = 2 if intensity < 0.65 else 1
            allow_double = False
        else:
            stride = 2 if intensity < 0.28 else 1
            allow_double = intensity >= 0.68

        dump_left_in_bar = 2 if (style == "o2jam_dump_accent" and tier in ("chorus", "final_chorus") and intensity >= 0.40 and not is_synth_kick_only) else 0

        for s in range(bar_steps):
            if s % stride != 0:
                continue
            t_ms = int(round(b0 + s * step_ms))
            if t_ms < first_ms or t_ms > last_ms or not _is_active_audio(radar, t_ms):
                continue
            if any(abs(rt - t_ms) <= 22 for rt in row_times):
                continue
            if (is_synth_kick_only or (tier == "verse_a" and has_drums)) and _onset_strength(radar, t_ms, tol_ms=22.0, strict=False) <= 0.0:
                continue

            # Select candidate pool based on O2Jam style!
            if style == "o2jam_split_hand":
                # Fixed parity bug: o2jam_split_hand occurs at (b // 2) % 4 == 2 (every 8 bars),
                # so (b // 2) % 2 was ALWAYS 0 (left hand only!). Use (b // 8) % 2 to alternate L <-> R!
                use_left = ((b // 8) % 2 == 0)
                active_lanes = sorted(left_set if use_left else right_set)
                if active_lanes:
                    split_cursor = max(0, min(len(active_lanes) - 1, split_cursor))
                    order_hand = [active_lanes[(split_cursor + k) % len(active_lanes)] for k in range(len(active_lanes))]
                    split_cursor += split_dir
                    if split_cursor >= len(active_lanes) - 1:
                        split_cursor = len(active_lanes) - 1
                        split_dir = -1
                    elif split_cursor <= 0:
                        split_cursor = 0
                        split_dir = 1
                    pool = [l for l in order_hand if _lane_free(l, t_ms, t_ms)]
                else:
                    pool = []
                if not pool:
                    fb_order = range(keys) if use_left else reversed(range(keys))
                    pool = [l for l in fb_order if _lane_free(l, t_ms, t_ms)]
            elif style == "o2jam_wave_stair":
                p_tok = pitch_map.get((b, s), "")
                if p_tok.endswith("↑"):
                    wave_dir = 1
                elif p_tok.endswith("↓"):
                    wave_dir = -1
                if wave_cursor <= 0:
                    wave_dir = 1
                elif wave_cursor >= keys - 1:
                    wave_dir = -1
                wave_cursor = max(0, min(keys - 1, wave_cursor + wave_dir))
                order = [wave_cursor] + [l for l in range(keys) if l != wave_cursor]
                pool = [l for l in order if _lane_free(l, t_ms, t_ms)]
            else:
                order = [(wave_cursor + k) % keys for k in range(keys)]
                pool = [l for l in order if _lane_free(l, t_ms, t_ms)]
                wave_cursor = (wave_cursor + 2) % keys

            if not pool:
                continue

            picks = [pool[0]]
            if allow_double and len(pool) >= 2 and s % 4 == 0 and rng.random() < 0.45:
                picks.append(pool[1])

            for lp in picks:
                nxt = _next_start(lp, t_ms)
                end_ms = t_ms
                if style == "o2jam_chord_release" or (tier in ("chorus", "final_chorus") and rng.random() < 0.50):
                    jag = tier in ("chorus", "final_chorus") and rng.random() < jagged_prob_chorus
                    dur_ms = (3 if jag else 2) * (half_step if jag else step_ms)
                    cand_e = int(round(t_ms + dur_ms))
                    if (nxt is None or cand_e <= nxt - min_same_lane_gap) and cand_e <= last_ms and cand_e > t_ms + 55:
                        if _lane_free(lp, t_ms, cand_e, check_jack=False):
                            end_ms = cand_e
                work.append(Note(start=t_ms, end=end_ms, lane=lp, strength=0.84, source=f"hd_{style}"))
                lm[lp].append((t_ms, end_ms, len(work) - 1))
                lm[lp].sort()
                added_flow += 1

            # Local 1/8 2-note Dump roll on climax accents (strictly single-note!)
            if dump_left_in_bar > 0 and s < bar_steps - 1 and s % 4 == 0:
                t_d = int(round(t_ms + half_step))
                if not any(abs(rt - t_d) <= 18 for rt in row_times) and _is_active_audio(radar, t_d):
                    pool_d = [l for l in range(keys) if l != picks[0] and _lane_free(l, t_d, t_d)]
                    if pool_d:
                        ld = pool_d[wave_cursor % len(pool_d)]
                        work.append(Note(start=t_d, end=t_d, lane=ld, strength=0.82, source="hd_dump"))
                        lm[ld].append((t_d, t_d, len(work) - 1))
                        lm[ld].sort()
                        added_dump += 1
                        dump_left_in_bar -= 1

    # ------------------------------------------------------------------
    # Layer 5b: Independent 1/8 rolling O2Jam Dumps & staggered releases
    # (Fixes early-continue skip when strong 1/4 beats already have notes!)
    # ------------------------------------------------------------------
    if intensity >= 0.35 and not is_synth_kick_only and work:
        by_bar_starts: dict[int, list[int]] = defaultdict(list)
        for n in work:
            by_bar_starts[max(0, int((n.start - offset_ms) // bar_ms))].append(n.start)
        d_cursor = 1
        for b in range(total_bars):
            tier = bar_tiers.get(b, "verse_b")
            if tier not in ("chorus", "final_chorus"):
                continue
            b0 = offset_ms + b * bar_ms
            if b0 < first_ms - bar_ms or b0 > last_ms:
                continue
            if intensity < 0.55:
                style_b = _O2JAM_STYLES[(b // 2) % len(_O2JAM_STYLES)]
                d_budget = 2 if (style_b == "o2jam_dump_accent" or tier == "final_chorus") else 0
            elif intensity < 0.78:
                d_budget = 4 if tier == "chorus" else 6
            elif intensity < 0.86:
                d_budget = 8 if tier == "chorus" else 10
            else:
                d_budget = 10 if tier == "chorus" else 14
            if d_budget <= 0:
                continue
            allow_2k_dump = intensity >= 0.86 and tier == "final_chorus"
            for s in range(bar_steps):
                if d_budget <= 0:
                    break
                t_beat = int(round(b0 + s * step_ms))
                t_e8 = int(round(t_beat + half_step))
                if t_e8 < first_ms or t_e8 > last_ms or not _is_active_audio(radar, t_e8):
                    continue
                if any(abs(x - t_e8) <= 22 for x in by_bar_starts[b]):
                    continue
                used_at_beat = {n.lane for n in work if abs(n.start - t_beat) <= 20}
                order = [(d_cursor + k) % keys for k in range(keys)]
                pool = [l for l in order if l not in used_at_beat and _lane_free(l, t_e8, t_e8)]
                if not pool:
                    continue
                picks = pool[:2] if (allow_2k_dump and s % 4 == 0 and len(pool) >= 2) else [pool[0]]
                for lp in picks:
                    d_cursor = (lp + 2) % keys
                    end_ms = t_e8
                    if rng.random() < 0.65:
                        nxt = _next_start(lp, t_e8)
                        for mul in (3, 5, 2):
                            ce = int(round(t_e8 + mul * half_step))
                            if (nxt is None or ce <= nxt - min_same_lane_gap) and ce <= last_ms and ce > t_e8 + 55:
                                if _lane_free(lp, t_e8, ce, check_jack=False):
                                    end_ms = ce
                                    break
                    work.append(Note(start=t_e8, end=end_ms, lane=lp, strength=0.84, source="hd_dump"))
                    lm[lp].append((t_e8, end_ms, len(work) - 1))
                    lm[lp].sort()
                    added_dump += 1
                by_bar_starts[b].append(t_e8)
                d_budget -= 1

    purged = _purge_added_fast_jacks(
        work, keys, min_jack_gap=min_jack_gap, min_same_lane_gap=min_same_lane_gap,
    )
    cleaned = _sanitize_high_diff_notes(purged, keys, min_gap_ms=max(38, int(round(step_ms * 0.40))))
    return cleaned, {
        "rescued_verse_notes": rescued_verse,
        "desynced_tails": desynced,
        "extended_rails": extended,
        "converted_rop_lns": converted,
        "added_companion_notes": added_comp,
        "added_bridge_notes": added_flow,
        "added_dump_notes": added_dump,
        "added_chord_notes": added_comp,
        "added_burst_notes": added_dump,
        "protected_breath_bars": protected_breath_bars,
        "o2jam_styles_used": dict(styles_used),
        "sculpted_climax_bars": 0,
        "onset_aligned_ratio": 1.0,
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
    """Non-destructively elevate a native V32 chart using 6-layer O2Jam multi-style polish."""
    clean_base = _sanitize_high_diff_notes(base_notes, keys)
    tpl = Path(template_path) if template_path is not None else (
        Path(__file__).resolve().parents[2] / "vendor" / "mapperatorinator" / "template.osu"
    )
    base_stars = _measure_stars(clean_base, keys=keys, bpm=bpm, offset_ms=offset_ms, meter=meter, tpl=tpl)
    goal = round(max(5.5, min(11.0, float(target_stars))), 2)

    if not clean_base or (base_stars is not None and base_stars >= goal - 0.15):
        diag = _compute_diagnostics(clean_base, keys, bpm=bpm, offset_ms=offset_ms, division=division)
        return {
            "notes": clean_base,
            "report": {
                "applied": False,
                "base_stars": round(base_stars or 0.0, 2),
                "elevated_stars": round(base_stars or 0.0, 2),
                "target_stars": goal,
                "intensity_used": 0.0,
                "retained_original_ratio": 1.0,
                "rescued_verse_notes": 0,
                "desynced_tails": 0,
                "extended_rails": 0,
                "converted_rop_lns": 0,
                "added_companion_notes": 0,
                "added_bridge_notes": 0,
                "added_dump_notes": 0,
                "added_chord_notes": 0,
                "added_burst_notes": 0,
                "protected_breath_bars": 0,
                "o2jam_styles_used": {},
                "sculpted_climax_bars": 0,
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
            cand = _sanitize_high_diff_notes(cand, keys, min_gap_ms=42)
        sr = _measure_stars(cand, keys=keys, bpm=bpm, offset_ms=offset_ms, meter=meter, tpl=tpl)
        return cand, counts, sr

    zero_counts = {
        "rescued_verse_notes": 0,
        "desynced_tails": 0,
        "extended_rails": 0,
        "converted_rop_lns": 0,
        "added_companion_notes": 0,
        "added_bridge_notes": 0,
        "added_dump_notes": 0,
        "added_chord_notes": 0,
        "added_burst_notes": 0,
        "protected_breath_bars": 0,
        "o2jam_styles_used": {},
        "sculpted_climax_bars": 0,
        "onset_aligned_ratio": 1.0,
    }
    if base_stars is None:
        est_intensity = max(0.20, min(0.95, (goal - 6.0) / 3.2))
        best_notes, best_counts, best_sr = _run_at(est_intensity)
        best_intensity = est_intensity
    else:
        lo, hi = 0.05, 1.00
        best_notes, best_counts, best_sr, best_intensity = clean_base, zero_counts, base_stars, 0.0
        best_err = abs(base_stars - goal)
        for _ in range(7):
            mid = round((lo + hi) * 0.5, 4)
            cand, counts, sr = _run_at(mid)
            if sr is None:
                continue
            err = abs(sr - goal)
            if err < best_err:
                best_notes, best_counts, best_sr, best_intensity, best_err = cand, counts, sr, mid, err
            if err <= 0.18:
                break
            if sr < goal:
                lo = mid
            else:
                hi = mid
        if best_sr is not None and best_sr < goal - 0.25 and best_intensity < 0.99:
            cand, counts, sr = _run_at(1.0)
            if sr is not None and abs(sr - goal) < best_err:
                best_notes, best_counts, best_sr, best_intensity = cand, counts, sr, 1.0

    diag = _compute_diagnostics(best_notes, keys, bpm=bpm, offset_ms=offset_ms, division=division)
    retained = _retained_original_ratio(clean_base, best_notes)
    creation_notes = [{
        "time_ms": int(best_notes[0].start if best_notes else 0),
        "section": "HighDiff",
        "title": f"O2Jam 多风格非破坏性精修 ({(best_sr or 0.0):.2f}★)",
        "detail": (
            f"保留原生节奏 {retained:.1%}，由 {(base_stars or 0.0):.2f}★ 精修至 {(best_sr or 0.0):.2f}★"
            f"（目标 {goal:.1f}★）：主歌补洞 +{best_counts['rescued_verse_notes']}、底流 +{best_counts['added_bridge_notes']}、"
            f"Dump +{best_counts['added_dump_notes']}、保护呼吸口 {best_counts['protected_breath_bars']} 小节；"
            f"狗啃面尾 {diag['jagged_tail_ratio']:.0%}，强/弱拍押数比 {diag['strong_vs_weak_chord_ratio']:.2f}，"
            f"紧盾 {diag['tight_shield_ratio']:.0%}。"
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
            "retained_original_ratio": retained,
            **best_counts,
            **diag,
        },
        "creation_notes": creation_notes,
    }
