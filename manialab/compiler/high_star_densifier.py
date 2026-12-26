"""Target-star-calibrated dense LN / chordstream densifier for 7–10★ C-Pop charts.

Strictly invoked ONLY when ``cpop_conditioning["star_tier"] == "high_dense_ln"``.
Never touches ``auto_natural``, ``low_release``, or ``mid_narrative`` outputs.
Builds on top of flagship V32's native notes in active bars only (silent bars stay
empty), preserves section role energy dynamics (intro calmer, chorus peak), snaps
all endpoints onto ``{1/4, 1/8, 1/3, 1/6, 1/12}``, and uses closed-loop
``rosu-pp`` calibration to reach the requested target star band cleanly.
"""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path

from ..domain import Note, export_osu, validate
from ..mania_schema import hand_partition
from ..timing import MUSICAL_BEAT_FRACTIONS, snap_musical_ms
from ..v32_difficulty import measure_osu_chart


_ROLE_SCALES = {
    "intro": 0.45,
    "outro": 0.45,
    "interlude": 0.65,
    "verse": 0.72,
    "pre_chorus": 0.88,
    "chorus": 1.00,
    "final_chorus": 1.00,
    "bridge": 0.80,
}

_INTENSITY_LEVELS = (
    {"level": 0, "chord_cap": 3, "chorus_bonus": 1, "sub_div": 4, "fill_prob": 0.40, "fill_chord": 1, "min_gap": 60, "ln_target": 0.62},
    {"level": 1, "chord_cap": 4, "chorus_bonus": 0, "sub_div": 4, "fill_prob": 0.75, "fill_chord": 1, "min_gap": 55, "ln_target": 0.70},
    {"level": 2, "chord_cap": 4, "chorus_bonus": 1, "sub_div": 8, "fill_prob": 0.60, "fill_chord": 1, "min_gap": 52, "ln_target": 0.76},
    {"level": 3, "chord_cap": 5, "chorus_bonus": 1, "sub_div": 8, "fill_prob": 0.80, "fill_chord": 1, "min_gap": 48, "ln_target": 0.82},
    {"level": 4, "chord_cap": 6, "chorus_bonus": 0, "sub_div": 8, "fill_prob": 0.92, "fill_chord": 2, "min_gap": 45, "ln_target": 0.86},
    {"level": 5, "chord_cap": 6, "chorus_bonus": 1, "sub_div": 8, "fill_prob": 1.00, "fill_chord": 3, "min_gap": 45, "ln_target": 0.90},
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


def _build_level_chart(
    base_notes: list[Note],
    role_map: dict[int, tuple[str, float]],
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    meter: int,
    level_cfg: dict,
    wants_rice: bool,
    wants_inverse: bool,
    target_stars: float,
) -> list[Note]:
    beat_ms = 60000.0 / max(10.0, float(bpm))
    bar_ms = beat_ms * max(1, int(meter))
    min_gap = int(level_cfg["min_gap"])
    sub_div = 4 if bpm >= 135.0 and level_cfg["sub_div"] == 8 else int(level_cfg["sub_div"])
    ln_gap = 45 if (wants_inverse or target_stars >= 8.2) else max(50, min_gap)
    min_ln_ms = max(85, int(round(beat_ms * 0.16)))
    left_lanes, right_lanes, center_lane = hand_partition(keys)

    # Normalize & snap base notes onto musical grid cleanly (strictly preserving order).
    # If input is already FLN-saturated (>80% holds), temporarily release holds to taps
    # during Pass A/B so chords & sub-beat fills can fit; Pass C re-shapes ALL notes into dense LN.
    fln_saturated = (
        len(base_notes) > 0
        and sum(1 for n in base_notes if n.end > n.start) / float(len(base_notes)) > 0.80
    )
    base_clean: list[Note] = []
    occupied_by_lane: dict[int, list[tuple[int, int]]] = defaultdict(list)
    active_bars: set[int] = set()
    by_start: dict[int, list[Note]] = defaultdict(list)

    for n in sorted(base_notes, key=lambda x: (x.start, x.lane, x.end)):
        lane = max(0, min(keys - 1, int(n.lane)))
        s = snap_musical_ms(n.start, bpm, offset_ms)
        e = s if fln_saturated else (snap_musical_ms(n.end, bpm, offset_ms) if n.end > n.start else s)
        if e <= s:
            e = s
        if any(os_ == s for os_, _ in occupied_by_lane[lane]):
            continue
        if any(os_ < s <= oe_ + min_gap for os_, oe_ in occupied_by_lane[lane]):
            continue
        note = Note(start=s, end=e, lane=lane, strength=n.strength, source=n.source, id=n.id, raw="", voice=n.voice)
        base_clean.append(note)
        occupied_by_lane[lane].append((s, e))
        by_start[s].append(note)
        active_bars.add(max(0, int((s - offset_ms) // bar_ms)))

    def _lane_free(lane: int, s: int, e: int, gap: int) -> bool:
        for os_, oe_ in occupied_by_lane[lane]:
            if os_ <= e + gap and s <= oe_ + gap:
                return False
        return True

    def _add_note(s: int, e: int, lane: int, source: str) -> None:
        n = Note(start=s, end=e, lane=lane, strength=0.9, source=source)
        base_clean.append(n)
        occupied_by_lane[lane].append((s, e))
        by_start[s].append(n)

    def _pick_balanced_lane(t: int, chord_lanes: set[int], seed: int, gap: int) -> int | None:
        left_used = sum(1 for l in chord_lanes if l in left_lanes)
        right_used = sum(1 for l in chord_lanes if l in right_lanes)
        if left_used <= right_used:
            pref_order = list(sorted(left_lanes)) + ([center_lane] if center_lane is not None else []) + list(sorted(right_lanes, reverse=True))
        else:
            pref_order = list(sorted(right_lanes, reverse=True)) + ([center_lane] if center_lane is not None else []) + list(sorted(left_lanes))
        rot = seed % max(1, len(pref_order))
        ordered = pref_order[rot:] + pref_order[:rot]
        for lane in ordered:
            if lane not in chord_lanes and _lane_free(lane, t, t, gap):
                return lane
        return None

    # Pass A — Musical chord thickening strictly on existing V32 timestamps.
    existing_starts = sorted(by_start.keys())
    for idx, t in enumerate(existing_starts):
        b_idx = max(0, int((t - offset_ms) // bar_ms))
        role, scale = role_map.get(b_idx, ("verse", 0.72))
        cap = int(level_cfg["chord_cap"]) + (int(level_cfg["chorus_bonus"]) if role in ("chorus", "final_chorus") else 0)
        if keys >= 10:
            cap += 1
        target_chord = max(1, min(keys - 1, int(round(cap * (0.55 + 0.45 * scale)))))
        if role in ("intro", "outro"):
            target_chord = min(target_chord, 3)
        chord_lanes = {n.lane for n in by_start[t]}
        attempts = 0
        while len(chord_lanes) < target_chord and attempts < keys:
            attempts += 1
            chosen = _pick_balanced_lane(t, chord_lanes, idx + attempts * 2, min_gap)
            if chosen is None:
                break
            _add_note(t, t, chosen, "high_star_chord")
            chord_lanes.add(chosen)

    # Pass B — Sub-beat rhythmic accompaniment fill strictly inside active bars.
    step_ms = beat_ms / sub_div
    steps_per_bar = meter * sub_div
    for b_idx in sorted(active_bars):
        role, scale = role_map.get(b_idx, ("verse", 0.72))
        bar_sub = sub_div if role in ("chorus", "final_chorus", "pre_chorus", "bridge") else min(4, sub_div)
        bar_step_stride = max(1, sub_div // bar_sub)
        eff_prob = min(1.0, float(level_cfg["fill_prob"]) * (0.55 + 0.55 * scale))
        for step in range(0, steps_per_bar, bar_step_stride):
            # Deterministic pseudo-pattern selection preserving musical contrast.
            slot_hash = ((b_idx * 17 + step * 7) % 100) / 100.0
            if slot_hash > eff_prob:
                continue
            t = snap_musical_ms(offset_ms + b_idx * bar_ms + step * step_ms, bpm, offset_ms)
            if t < 0:
                continue
            if t in by_start:
                continue
            # Keep minimum separation from existing notes in each lane; add fill_chord notes.
            desired_n = int(level_cfg["fill_chord"])
            if role in ("intro", "outro"):
                desired_n = 1
            elif role in ("verse", "interlude") and desired_n > 2:
                desired_n = 2
            elif role in ("chorus", "final_chorus") and level_cfg["level"] >= 4:
                desired_n = min(keys - 2, desired_n + (1 if step % 2 == 0 else 0))
            chord_lanes: set[int] = set()
            for k_idx in range(desired_n):
                chosen = _pick_balanced_lane(t, chord_lanes, b_idx * 5 + step + k_idx * 3, min_gap)
                if chosen is None:
                    break
                _add_note(t, t, chosen, "high_star_fill")
                chord_lanes.add(chosen)

    # Pass C — Staggered polyphonic LN / inverse-LN shaping on active bars (unless wants_rice).
    per_lane: dict[int, list[Note]] = defaultdict(list)
    for n in base_clean:
        per_lane[n.lane].append(n)
    shaped: list[Note] = []
    ln_target = float(level_cfg["ln_target"])
    for lane, items in per_lane.items():
        items.sort(key=lambda x: (x.start, x.end))
        for idx, curr in enumerate(items):
            end = curr.end
            nxt_start = items[idx + 1].start if idx + 1 < len(items) else None
            # Always prevent same-lane collisions strictly.
            if nxt_start is not None and end > nxt_start - ln_gap:
                capped = _musical_floor_ms(nxt_start - ln_gap, bpm, offset_ms)
                end = capped if capped - curr.start >= min_ln_ms else curr.start
            elif not wants_rice and end == curr.start:
                b_idx = max(0, int((curr.start - offset_ms) // bar_ms))
                role, scale = role_map.get(b_idx, ("verse", 0.72))
                prob = min(0.98, ln_target * (0.75 + 0.30 * scale)) if (wants_inverse or level_cfg["level"] >= 4) else ln_target * scale
                if role in ("intro", "outro"):
                    prob = min(prob, 0.70)
                if ((curr.start // 10 + lane * 13) % 100) / 100.0 <= prob:
                    desired = curr.start + (beat_ms * (1.0 if wants_inverse else 0.75))
                    if nxt_start is not None:
                        desired = min(desired, nxt_start - ln_gap)
                    snapped_end = _musical_floor_ms(desired, bpm, offset_ms)
                    if snapped_end - curr.start >= min_ln_ms:
                        end = snapped_end
            shaped.append(Note(
                start=curr.start, end=max(curr.start, end), lane=lane,
                strength=curr.strength, source=curr.source, id=curr.id, raw="", voice=curr.voice,
            ))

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
    template_path: str | Path | None = None,
) -> tuple[list[Note], dict]:
    """Escalate a V32 base chart toward ``target_stars`` (7–10★) via closed-loop rosu-pp."""
    tpl = Path(template_path) if template_path is not None else (
        Path(__file__).resolve().parents[2] / "vendor" / "mapperatorinator" / "template.osu"
    )
    role_map = _bar_role_map(music_score)
    base_sr = _measure_stars(base_notes, keys, bpm, offset_ms, meter, tpl)
    if base_sr >= target_stars - 0.35:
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
    best_level = -1
    attempts = []

    for cfg in _INTENSITY_LEVELS:
        cand = _build_level_chart(
            base_notes,
            role_map,
            keys=keys,
            bpm=bpm,
            offset_ms=offset_ms,
            meter=meter,
            level_cfg=cfg,
            wants_rice=wants_rice,
            wants_inverse=wants_inverse,
            target_stars=float(target_stars),
        )
        if not validate(cand, keys)["valid"]:
            continue
        sr = _measure_stars(cand, keys, bpm, offset_ms, meter, tpl)
        attempts.append({"level": cfg["level"], "notes": len(cand), "stars": round(sr, 3)})
        # Track the candidate closest to target (never wildly overshoot if a prior level is closer).
        if best_level == -1 or abs(sr - target_stars) < abs(best_sr - target_stars):
            best_notes = cand
            best_sr = sr
            best_level = int(cfg["level"])
        elif sr > best_sr and best_sr < target_stars - 0.35 and sr <= target_stars + 1.0:
            best_notes = cand
            best_sr = sr
            best_level = int(cfg["level"])
        if sr >= target_stars - 0.35:
            break

    return best_notes, {
        "applied": best_level >= 0,
        "base_stars": round(base_sr, 3),
        "final_stars": round(best_sr, 3),
        "target_stars": round(float(target_stars), 2),
        "level": best_level,
        "attempts": attempts,
    }
