"""Music-driven High-Difficulty Release/Hybrid (7–10★) elevator with rosu-pp closed loop.

Operates on top of an unlocked flagship V32 skeleton to bridge the gap between
V32's native Ranked ceiling (~5.6★ on C-Pop) and authentic 7–10★ Release/Hybrid
craftsmanship:
- Section-weighted dynamics: verses stay breathable, choruses expand;
- Asymmetric 3–4 note chord thickening (anti-Christmas-tree penalty);
- Crisp Release-on-Press (RoP) short-LN weaving aligned to downstream rows;
- Selective 1/4 interlocking bridges & climax 1/8 alternating micro-bursts;
- Minimal tight inverse shields when ``minimize_inverse_shields=True``;
- Binary-search calibration via real ``rosu-pp`` star ratings.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
from pathlib import Path
import random
from typing import Any

import numpy as np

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


def _mix_rms_env(stems: dict[str, Any] | None, sample_rate: int, hop_ms: float = 25.0) -> tuple[np.ndarray | None, float, float]:
    if not stems or not isinstance(stems, dict) or sample_rate <= 0:
        return None, 0.0, 0.0
    hop = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    sq = None
    min_len = None
    for name in ("vocals", "drums", "piano", "guitar", "other", "bass"):
        arr = stems.get(name)
        if arr is None:
            continue
        data = np.asarray(arr)
        if data.size == 0:
            continue
        if data.ndim > 1:
            data = data.mean(axis=1)
        data = data.astype(np.float32, copy=False)
        n_frames = len(data) // hop
        if n_frames <= 0:
            continue
        e = np.mean(data[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1)
        min_len = len(e) if min_len is None else min(min_len, len(e))
        sq = e[:min_len] if sq is None else (sq[:min_len] + e[:min_len])
    if sq is None or not min_len:
        return None, 0.0, 0.0
    mix = np.sqrt(sq + 1e-12).astype(np.float32, copy=False)
    peak = float(np.percentile(mix, 99))
    thr = max(0.0025, peak * 0.015)
    p70 = float(np.percentile(mix[mix > thr], 70)) if np.any(mix > thr) else peak * 0.7
    return mix, thr, p70


def _bar_weight(
    bar_idx: int,
    *,
    bar_ms: float,
    offset_ms: float,
    role_by_bar: dict[int, str],
    mix_env: np.ndarray | None,
    p70: float,
    hop_ms: float = 25.0,
) -> float:
    role = role_by_bar.get(bar_idx, "verse")
    w = _ROLE_WEIGHTS.get(role, 0.50)
    if mix_env is not None and p70 > 0:
        t0 = offset_ms + bar_idx * bar_ms
        t1 = t0 + bar_ms
        i0 = max(0, int(t0 // hop_ms))
        i1 = min(len(mix_env), int(t1 // hop_ms) + 1)
        if i1 > i0:
            bar_rms = float(np.mean(mix_env[i0:i1]))
            if bar_rms >= p70:
                w = max(w, 0.92 if role not in ("intro", "outro") else 0.35)
    return w


def _is_active_audio(t_ms: float, mix_env: np.ndarray | None, silence_thr: float, hop_ms: float = 25.0) -> bool:
    if mix_env is None or silence_thr <= 0:
        return True
    i0 = max(0, int((t_ms - 80.0) // hop_ms))
    i1 = min(len(mix_env), int((t_ms + 80.0) // hop_ms) + 1)
    if i1 <= i0:
        return False
    return float(np.max(mix_env[i0:i1])) >= silence_thr * 1.4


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


def _compute_diagnostics(notes: list[Note], keys: int, bpm: float, offset_ms: float) -> dict[str, Any]:
    del bpm, offset_ms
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
    row_times = sorted(by_t)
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
        win_starts = range(notes[0].start, notes[-1].start, 2000)
        best = 0.0
        for ws in win_starts:
            cnt = sum(1 for n in notes if ws <= n.start < ws + 4000)
            best = max(best, cnt / 4.0)
        peak_nps = best

    return {
        "total_notes": len(notes),
        "ln_ratio": round(ln_ratio, 4),
        "rop_ratio": round(rop_ratio, 4),
        "tight_shield_ratio": round(tight_shield, 4),
        "palindromic_ratio": round(pal_ratio, 4),
        "avg_chord": round(avg_chord, 3),
        "peak_nps": round(peak_nps, 2),
        "left_ratio": round(left_ratio, 3),
    }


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
    mix_env: np.ndarray | None,
    silence_thr: float,
    p70: float,
    seed: int,
    minimize_inverse_shields: bool,
) -> tuple[list[Note], dict[str, int]]:
    rng = random.Random(seed)
    beat_ms = 60000.0 / max(10.0, float(bpm))
    step_ms = beat_ms / max(1, int(division))
    bar_ms = beat_ms * max(1, int(meter))

    first_ms = base_notes[0].start
    last_ms = max(n.end for n in base_notes)
    min_same_lane_gap = max(115, int(round(beat_ms * 0.30))) if minimize_inverse_shields else max(65, int(round(beat_ms * 0.18)))
    min_jack_gap = max(145, int(round(beat_ms * 0.42))) if minimize_inverse_shields else max(110, int(round(beat_ms * 0.30)))

    left_set, right_set, _center = hand_partition(keys)
    hand_cap = 3 if keys <= 7 else 4
    total_cap = (4 if intensity < 0.55 else 5) if keys <= 8 else 6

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

    def _pick_lanes(t_ms: int, count: int, prev_centroid: float, *, t_end: int | None = None, avoid_mirror: bool = True) -> list[int]:
        end_t = t_ms if t_end is None else t_end
        lc, rc, tot, active_lanes = _active_counts(t_ms)
        if tot >= total_cap:
            return []
        allow_n = min(count, total_cap - tot)
        picks: list[int] = []
        used = set(active_lanes)
        cur_lc, cur_rc = lc, rc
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
                # Score: hand balance + non-palindromic asymmetry + smooth centroid flow.
                score = rng.random() * 0.25
                if l in left_set:
                    score -= (cur_lc - cur_rc) * 1.4
                elif l in right_set:
                    score -= (cur_rc - cur_lc) * 1.4
                if avoid_mirror and (keys - 1 - l) in used:
                    score -= 1.8
                dist = abs(l - prev_centroid)
                if 0.8 <= dist <= 2.6:
                    score += 0.65
                elif dist > 3.5:
                    score -= 0.4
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

    def _register(n: Note) -> None:
        working.append(n)
        by_lane_intervals[n.lane].append((n.start, n.end))
        by_lane_starts[n.lane].append(n.start)

    # Group base rows chronologically.
    rows_map: dict[int, list[Note]] = defaultdict(list)
    for n in working:
        rows_map[int(round(n.start / 15.0) * 15)].append(n)
    row_times = sorted(rows_map)
    prev_centroid = (keys - 1) / 2.0

    added_chord = 0
    added_bridge = 0
    added_burst = 0
    converted_rop = 0

    # Layer A: 1/4-beat interlocking running bridges in active pre_chorus/chorus/bridge gaps.
    bridge_candidates: list[tuple[int, int, float]] = []
    for t_a, t_b in zip(row_times, row_times[1:]):
        gap = t_b - t_a
        if 1.5 * step_ms <= gap <= 3.6 * step_ms:
            mid = int(round((t_a + t_b) * 0.5))
            if not (first_ms <= mid <= last_ms):
                continue
            bar_idx = max(0, int((mid - offset_ms) // bar_ms))
            w = _bar_weight(bar_idx, bar_ms=bar_ms, offset_ms=offset_ms, role_by_bar=role_by_bar, mix_env=mix_env, p70=p70)
            if w >= 0.55 and _is_active_audio(mid, mix_env, silence_thr):
                # Snap bridge onset onto exact 1/4 grid.
                snapped = int(round(offset_ms + round((mid - offset_ms) / step_ms) * step_ms))
                if t_a + step_ms * 0.6 <= snapped <= t_b - step_ms * 0.6:
                    bridge_candidates.append((snapped, t_b, w))

    for snapped, next_row_t, w in bridge_candidates:
        if rng.random() > min(0.95, intensity * w * 1.15):
            continue
        is_ln = rng.random() < 0.58
        ln_end = int(next_row_t) if (is_ln and next_row_t - snapped >= max(75.0, step_ms * 0.85)) else snapped
        n_pick = 2 if (intensity >= 0.62 and w >= 0.88 and rng.random() < (intensity - 0.35) * 0.85) else 1
        lanes = _pick_lanes(snapped, n_pick, prev_centroid, t_end=ln_end)
        for lane in lanes:
            _register(Note(start=snapped, end=ln_end, lane=lane, strength=0.92, source="high_diff_bridge"))
            added_bridge += 1
        if lanes:
            prev_centroid = sum(lanes) / len(lanes)

    # Layer B: Asymmetric 3–4押 chord thickening on existing rows.
    for rt in row_times:
        row_notes = rows_map[rt]
        t_ms = row_notes[0].start
        if not (first_ms <= t_ms <= last_ms):
            continue
        bar_idx = max(0, int((t_ms - offset_ms) // bar_ms))
        w = _bar_weight(bar_idx, bar_ms=bar_ms, offset_ms=offset_ms, role_by_bar=role_by_bar, mix_env=mix_env, p70=p70)
        if w < 0.35 or not _is_active_audio(t_ms, mix_env, silence_thr):
            continue
        cur_sz = len({n.lane for n in row_notes})
        target_extra = 0
        prob = min(0.95, intensity * w * 1.25)
        if cur_sz == 1:
            if rng.random() < prob:
                target_extra = 2 if (intensity >= 0.58 and w >= 0.80 and rng.random() < 0.55) else 1
        elif cur_sz == 2:
            if rng.random() < prob * 0.92:
                target_extra = 2 if (intensity >= 0.72 and w >= 0.90 and rng.random() < 0.45) else 1
        elif cur_sz == 3 and intensity >= 0.65 and w >= 0.88 and rng.random() < (intensity - 0.45) * 0.70:
            target_extra = 1
        if target_extra <= 0:
            prev_centroid = sum(n.lane for n in row_notes) / max(1, len(row_notes))
            continue
        lanes = _pick_lanes(t_ms, target_extra, prev_centroid)
        for lane in lanes:
            # Make ~55% of added chord notes short RoP LNs ending on the next row!
            ln_end = t_ms
            if rng.random() < 0.55:
                nxt_row = next((x for x in row_times if x >= t_ms + step_ms * 0.9), None)
                if nxt_row is not None and nxt_row - t_ms <= beat_ms * 1.25:
                    if _lane_free(lane, t_ms, int(nxt_row), check_jack=False):
                        ln_end = int(nxt_row)
            _register(Note(start=t_ms, end=ln_end, lane=lane, strength=0.95, source="high_diff_chord"))
            added_chord += 1
        all_lanes = [n.lane for n in row_notes] + lanes
        prev_centroid = sum(all_lanes) / max(1, len(all_lanes))

    # Layer C: Release-on-Press (RoP) short-LN weaving on existing taps (cap LN ratio <= 0.72).
    total_now = len(working)
    holds_now = sum(1 for n in working if n.end > n.start)
    ln_cap = 0.72
    row_time_set = sorted({int(round(n.start / 15.0) * 15) for n in working})
    for idx, n in enumerate(working):
        if holds_now / float(max(1, total_now)) >= ln_cap:
            break
        if n.end > n.start or n.source == "high_diff_burst":
            continue
        bar_idx = max(0, int((n.start - offset_ms) // bar_ms))
        w = _bar_weight(bar_idx, bar_ms=bar_ms, offset_ms=offset_ms, role_by_bar=role_by_bar, mix_env=mix_env, p70=p70)
        if w < 0.35 or rng.random() > min(0.80, 0.25 + intensity * w * 0.65):
            continue
        nxt_rows = [rt for rt in row_time_set if n.start + step_ms * 0.85 <= rt <= n.start + beat_ms * 1.1]
        if not nxt_rows:
            continue
        cand_end = int(nxt_rows[0])
        # Verify no same-lane note collides within min_same_lane_gap after cand_end.
        blocked = any(
            (a != n.start or b != n.end) and a <= cand_end + min_same_lane_gap and b >= n.start - 15
            for a, b in by_lane_intervals[n.lane]
        )
        if not blocked:
            working[idx] = Note(start=n.start, end=cand_end, lane=n.lane, strength=n.strength, source=n.source or "high_diff_rop", id=n.id, raw="", voice=n.voice)
            by_lane_intervals[n.lane].append((n.start, cand_end))
            holds_now += 1
            converted_rop += 1

    # Layer D: Selective chorus climax 1/8-beat alternating micro-bursts (only when beat_ms >= 320ms).
    if intensity >= 0.35 and beat_ms >= 320.0:
        half_step = step_ms * 0.5
        bursts_per_bar: dict[int, int] = defaultdict(int)
        max_bursts_bar = 1 if intensity < 0.72 else 2
        for rt in row_times:
            bar_idx = max(0, int((rt - offset_ms) // bar_ms))
            if bursts_per_bar[bar_idx] >= max_bursts_bar:
                continue
            w = _bar_weight(bar_idx, bar_ms=bar_ms, offset_ms=offset_ms, role_by_bar=role_by_bar, mix_env=mix_env, p70=p70)
            if w < 0.85 or not _is_active_audio(rt, mix_env, silence_thr):
                continue
            if rng.random() > min(0.75, (intensity - 0.25) * 0.85):
                continue
            t_b = int(round(rt + half_step))
            if not (first_ms <= t_b <= last_ms):
                continue
            b_count = 2 if (intensity >= 0.75 and rng.random() < 0.45) else 1
            lanes = _pick_lanes(t_b, b_count, prev_centroid)
            if not lanes:
                continue
            for lane in lanes:
                _register(Note(start=t_b, end=t_b, lane=lane, strength=0.88, source="high_diff_burst"))
                added_burst += 1
            bursts_per_bar[bar_idx] += 1

    cleaned = _sanitize_high_diff_notes(working, keys, min_gap_ms=max(35, int(round(beat_ms * 0.08))))
    return cleaned, {
        "added_bridge_notes": added_bridge,
        "added_chord_notes": added_chord,
        "added_burst_notes": added_burst,
        "converted_rop_lns": converted_rop,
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
    """Elevate a native V32 chart into an authentic 7–10★ Release/Hybrid chart via rosu-pp closed loop."""
    clean_base = _sanitize_high_diff_notes(base_notes, keys)
    tpl = Path(template_path) if template_path is not None else (
        Path(__file__).resolve().parents[2] / "vendor" / "mapperatorinator" / "template.osu"
    )
    base_stars = _measure_stars(clean_base, keys=keys, bpm=bpm, offset_ms=offset_ms, meter=meter, tpl=tpl)
    goal = round(max(5.5, min(11.0, float(target_stars))), 2)

    if not clean_base or (base_stars is not None and base_stars >= goal - 0.15):
        diag = _compute_diagnostics(clean_base, keys, bpm, offset_ms)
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
    mix_env, silence_thr, p70 = _mix_rms_env(stems, int(sample_rate or 22050))

    def _run_at(intensity_val: float) -> tuple[list[Note], dict[str, int], float | None]:
        cand, counts = _apply_elevation_pass(
            clean_base,
            intensity=intensity_val,
            keys=keys,
            bpm=bpm,
            offset_ms=offset_ms,
            meter=meter,
            division=division,
            role_by_bar=role_by_bar,
            mix_env=mix_env,
            silence_thr=silence_thr,
            p70=p70,
            seed=seed,
            minimize_inverse_shields=minimize_inverse_shields,
        )
        if not validate(cand, keys)["valid"]:
            cand = _sanitize_high_diff_notes(cand, keys, min_gap_ms=45)
        sr = _measure_stars(cand, keys=keys, bpm=bpm, offset_ms=offset_ms, meter=meter, tpl=tpl)
        return cand, counts, sr

    if base_stars is None:
        # Fallback when rosu-pp is unavailable: single heuristic pass.
        est_intensity = max(0.25, min(0.90, (goal - 5.5) / 4.0))
        best_notes, best_counts, best_sr = _run_at(est_intensity)
        best_intensity = est_intensity
    else:
        lo, hi = 0.10, 1.00
        best_notes, best_counts, best_sr, best_intensity = clean_base, {
            "added_bridge_notes": 0, "added_chord_notes": 0, "added_burst_notes": 0, "converted_rop_lns": 0,
        }, base_stars, 0.0
        best_err = abs(base_stars - goal)
        for _ in range(6):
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
        # If even our search didn't reach goal, test intensity=1.0 explicitly.
        if best_sr is not None and best_sr < goal - 0.30 and best_intensity < 0.99:
            cand, counts, sr = _run_at(1.0)
            if sr is not None and abs(sr - goal) < best_err:
                best_notes, best_counts, best_sr, best_intensity = cand, counts, sr, 1.0

    diag = _compute_diagnostics(best_notes, keys, bpm, offset_ms)
    creation_notes = [{
        "time_ms": int(best_notes[0].start if best_notes else 0),
        "section": "HighDiff",
        "title": f"高难压放混条升维 ({(best_sr or 0.0):.2f}★)",
        "detail": (
            f"在 V32 原生骨架（{(base_stars or 0.0):.2f}★）上完成分段落升维至 {(best_sr or 0.0):.2f}★（目标 {goal:.1f}★）："
            f"补入 1/4 桥接 {best_counts['added_bridge_notes']} 音、非对称多押 {best_counts['added_chord_notes']} 音、"
            f"高潮 1/8 爆发 {best_counts['added_burst_notes']} 音、编织压放短条 {best_counts['converted_rop_lns']} 根"
            f"（RoP {diag['rop_ratio']:.0%}，紧盾 {diag['tight_shield_ratio']:.0%}）。"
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
