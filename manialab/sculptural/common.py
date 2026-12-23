"""Shared constants, clock helpers, and chorus hand-shape primitives for sculptural composition."""
from __future__ import annotations

import math
from typing import Any

from ..mania_schema import HAND_LANES, hand_partition, parse_redlines

_HAND_LANES = HAND_LANES
_STYLES = frozenset(("auto", "legato_release", "ranked_peak", "tourney_release"))

_STEM_VOICES = frozenset(("vocals", "drums", "bass", "guitar", "piano"))


def _is_mix_only(candidates: list[dict] | tuple[dict, ...]) -> bool:
    """Return True when analysis comes from single-mix Basic Pitch without separated stems."""
    has_mix = False
    for c in candidates:
        if not isinstance(c, dict):
            continue
        voice = str(c.get("voice") or "")
        if voice in _STEM_VOICES:
            return False
        if voice == "mix":
            has_mix = True
    return has_mix


def _is_mix_transient(c: dict) -> bool:
    return str(c.get("voice") or "") == "mix" and str(c.get("source") or "") == "transient"


def _hand_partition(keys: int) -> tuple[set[int], set[int], int | None]:
    return hand_partition(keys, error_message="构型作曲仅支持 6–10K 键数")


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        out = float(val)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _snap_ms_to_export_tick(
    time_ms: float, *, offset_ms: float, export_tick_ms: float, min_tick: int = 0,
) -> int:
    idx = max(min_tick, round((time_ms - offset_ms) / export_tick_ms))
    return round(offset_ms + idx * export_tick_ms)


def _extract_redlines(timing_points, *, fallback_bpm: float, fallback_offset_ms: float) -> list[tuple[float, float]]:
    normalized = []
    for raw in timing_points or ():
        if not isinstance(raw, str):
            continue
        fields = raw.split(",")
        if len(fields) < 2:
            continue
        uninherited = fields[6].strip() if len(fields) >= 7 else "1"
        if uninherited != "1":
            continue
        try:
            off = float(fields[0])
            beat_ms = float(fields[1])
        except ValueError:
            continue
        if math.isfinite(off) and math.isfinite(beat_ms) and beat_ms > 0:
            normalized.append(f"{fields[0]},{fields[1]},4,2,0,70,1,0")
    if not normalized:
        bpm = float(fallback_bpm)
        if not math.isfinite(bpm) or bpm <= 0:
            raise ValueError("BPM 必须为正数")
        return [(float(fallback_offset_ms), 60000.0 / bpm)]
    parsed = parse_redlines(
        normalized,
        bpm=120.0,
        offset_ms=fallback_offset_ms,
        strict_lines=False,
        validate_fallback=False,
    )
    return [(row.offset_ms, row.beat_ms) for row in parsed]


def _work_beat_for_raw(raw_beat_ms: float) -> tuple[float, float]:
    raw_bpm = 60000.0 / max(1.0, float(raw_beat_ms))
    mult = 0.5 if raw_bpm >= 200.0 else (2.0 if raw_bpm < 95.0 else 1.0)
    return float(raw_beat_ms) / mult, mult


_MAPPER_CHOREO_PROFILES: dict[str, dict[str, float]] = {
    "auto": {"gate_bias": 0.0, "stair_bias": 0.0, "sweep_bias": 0.0, "pinky_bias": 0.0, "sym_bonus": 0.0, "chord_lift": 0.0},
    "mochineko": {"gate_bias": 0.3, "stair_bias": 0.5, "sweep_bias": -0.2, "pinky_bias": -0.2, "sym_bonus": 0.2, "chord_lift": -1.0},
    "syrion": {"gate_bias": 0.6, "stair_bias": 0.2, "sweep_bias": 0.6, "pinky_bias": 0.6, "sym_bonus": 0.1, "chord_lift": 0.5},
    "irone_osu": {"gate_bias": 0.4, "stair_bias": 0.3, "sweep_bias": 0.4, "pinky_bias": 0.5, "sym_bonus": 0.5, "chord_lift": 0.5},
    "carpihat": {"gate_bias": 0.9, "stair_bias": -0.2, "sweep_bias": 0.2, "pinky_bias": 0.3, "sym_bonus": 0.8, "chord_lift": 0.8},
}

_FALLBACK_RINGS: dict[int, tuple[int, ...]] = {
    6: (0, 5, 2, 3, 1, 4),
    7: (0, 6, 2, 4, 3, 1, 5),
    8: (0, 7, 2, 5, 1, 6, 3, 4),
    9: (0, 8, 2, 6, 4, 1, 7, 3, 5),
    10: (0, 9, 4, 5, 2, 7, 1, 8, 3, 6),
}


def _mapper_choreo_profile(mapper_style: str | None) -> dict[str, float]:
    key = str(mapper_style or "auto").strip().lower()
    return _MAPPER_CHOREO_PROFILES.get(key, _MAPPER_CHOREO_PROFILES["auto"])


def _pick_bold_chorus_shape(
    cues: list[dict],
    *,
    keys: int,
    pair_idx: int,
    role: str,
    prev_shape: str | None,
    prev2_shape: str | None,
    used_counts: Counter[str],
    mapper_profile: dict[str, float],
) -> str:
    """Pick a visually unmistakable chorus shape for 6-10K from cue / V32 energy."""
    voc_sus = sum(1 for c in cues if _safe_float(c.get("vocal_dur_wb"), 0.0) >= 1.0 or "vocals" in (c.get("voices") or ()))
    drum_cnt = sum(1 for c in cues if "drums" in (c.get("voices") or ()))
    guitar_cnt = sum(1 for c in cues if "guitar" in (c.get("voices") or ()) or _safe_float(c.get("guitar_dur_wb"), 0.0) > 0.0)
    piano_cnt = sum(1 for c in cues if "piano" in (c.get("voices") or ()) or _safe_float(c.get("piano_dur_wb"), 0.0) > 0.0)
    is_climax = role == "final_chorus"

    scores: dict[str, float] = {
        "full_stair_up": 1.35 + (0.55 if pair_idx % 4 == 0 else 0.0) + mapper_profile["stair_bias"],
        "full_stair_down": 1.35 + (0.55 if pair_idx % 4 == 2 else 0.0) + mapper_profile["stair_bias"],
        "wing_frame_block": 1.65 + min(1.5, drum_cnt * 0.14) + (0.45 if pair_idx % 2 == 1 else 0.0) + mapper_profile["sym_bonus"] * 0.5,
        "release_gate_anchors": 1.60 + min(1.8, voc_sus * 0.25) + min(0.7, piano_cnt * 0.2) + mapper_profile["gate_bias"],
        "hand_shift_sweep": 1.45 + min(1.4, guitar_cnt * 0.12) + (0.65 if is_climax else 0.0) + mapper_profile["sweep_bias"],
    }
    if keys >= 8:
        pinky_boost = 0.75 if keys == 10 else (0.55 if keys == 9 else 0.30)
        scores["pinky_rail_indep"] = 1.50 + pinky_boost + (0.40 if pair_idx % 2 == 1 else 0.0) + mapper_profile["pinky_bias"]
    for name in list(scores):
        scores[name] -= 1.15 * used_counts[name]
    if prev_shape in scores:
        scores[prev_shape] -= 5.0
    if prev2_shape in scores:
        scores[prev2_shape] -= 2.2
    return max(scores.items(), key=lambda kv: (kv[1], kv[0]))[0]


def _bold_shape_lanes(
    shape: str,
    *,
    keys: int,
    ev_in_phrase: int,
    slot: int,
    bar_flip: bool,
    is_climax: bool,
    is_harmonic_db: bool,
) -> list[int]:
    """Generate crisp, wide, full-finger 6-10K shapes (staircases step by onset index)."""
    def mir(lane: int) -> int:
        return (keys - 1 - lane) if bar_flip else lane

    sub = slot % 8
    prefs: list[int]
    if shape in ("full_stair_up", "full_stair_down"):
        # Step strictly by onset index so stairs sweep every lane cleanly with zero skipped steps.
        step = ev_in_phrase % keys
        lead = step if shape == "full_stair_up" else (keys - 1 - step)
        span = max(2, (keys + 1) // 2)
        harm = (lead + span) % keys if lead < span else (lead - span)
        far_wing = (keys - 1) if lead < keys // 2 else 0
        mid_mate = (lead + max(2, span - 1)) % keys
        prefs = [mir(lead), mir(harm), mir(far_wing), mir(mid_mate)]
        if keys >= 9 and is_harmonic_db:
            prefs.extend([mir(0 if lead != 0 else 1), mir(keys - 1 if lead != keys - 1 else keys - 2)])
    elif shape == "wing_frame_block":
        frames_by_k: dict[int, list[list[int]]] = {
            6: [[0, 5, 2, 3], [1, 4], [0, 5], [2, 3], [0, 3, 5], [1, 4], [0, 4], [1, 5]],
            7: [[0, 6, 3], [2, 4], [1, 5, 3], [0, 4], [2, 6], [1, 5], [0, 6, 2], [1, 4]],
            8: [[0, 7, 3, 4], [1, 6, 2, 5], [0, 7, 2, 5], [1, 6], [0, 3, 4, 7], [1, 2, 5, 6], [0, 7], [2, 5]],
            9: [[0, 8, 4, 2, 6], [1, 7, 3, 5], [0, 8, 3, 5], [1, 7, 4], [0, 2, 6, 8], [1, 3, 5, 7], [0, 8, 4], [2, 6]],
            10: [[0, 9, 4, 5, 2, 7], [1, 8, 3, 6], [0, 9, 2, 7], [1, 8, 4, 5], [0, 2, 7, 9], [1, 3, 6, 8], [0, 9, 3, 6], [2, 4, 5, 7]],
        }
        prefs = [mir(l) for l in frames_by_k[keys][sub]]
    elif shape == "release_gate_anchors":
        gates_by_k: dict[int, list[list[int]]] = {
            6: [[0, 2, 3, 5], [1, 4], [0, 5], [2, 3], [0, 1, 4, 5], [0, 3], [2, 5], [1, 4]],
            7: [[0, 2, 4, 6], [1, 5], [0, 6], [2, 4], [1, 5, 3], [0, 4], [2, 6], [1, 5]],
            8: [[0, 2, 5, 7], [1, 6], [0, 7], [3, 4], [0, 3, 4, 7], [1, 5], [2, 6], [1, 6]],
            9: [[0, 2, 4, 6, 8], [1, 7], [0, 8], [3, 5], [1, 3, 5, 7], [0, 6], [2, 8], [1, 4, 7]],
            10: [[0, 2, 4, 5, 7, 9], [1, 8], [0, 9], [3, 6], [1, 3, 6, 8], [0, 4, 9], [2, 5, 7], [1, 8]],
        }
        if is_climax and is_harmonic_db:
            climax_gate = {
                6: [0, 1, 4, 5],
                7: [0, 1, 3, 5, 6],
                8: [0, 1, 3, 4, 6, 7],
                9: [0, 1, 3, 4, 5, 7, 8],
                10: [0, 1, 3, 4, 5, 6, 8, 9],
            }[keys]
            prefs = [mir(l) for l in climax_gate]
        else:
            prefs = [mir(l) for l in gates_by_k[keys][sub]]
    elif shape == "hand_shift_sweep":
        sweeps_by_k: dict[int, list[list[int]]] = {
            6: [[5, 3, 1], [4, 2, 0], [3, 1], [4, 0], [0, 2, 4], [1, 3, 5], [2, 4], [1, 5]],
            7: [[6, 4, 2], [5, 3, 1], [4, 2, 0], [5, 1], [0, 2, 4], [1, 3, 5], [2, 4, 6], [1, 5]],
            8: [[7, 5, 3, 1], [6, 4, 2, 0], [5, 3, 1], [6, 2], [0, 2, 4, 6], [1, 3, 5, 7], [2, 4, 6], [1, 5]],
            9: [[8, 6, 4, 2], [7, 5, 3, 1], [6, 4, 2, 0], [7, 1], [0, 2, 4, 6], [1, 3, 5, 7], [2, 4, 6, 8], [1, 7]],
            10: [[9, 7, 5, 3], [8, 6, 4, 2], [7, 5, 3, 1], [6, 4, 2, 0], [0, 2, 4, 6], [1, 3, 5, 7], [2, 4, 6, 8], [3, 5, 7, 9]],
        }
        prefs = [mir(l) for l in sweeps_by_k[keys][sub]]
    else:  # pinky_rail_indep (8K/9K/10K): independent outer pinky rail & solo accents (NOT glued to ring!)
        pinky_first = (sub < 4) ^ bar_flip
        anchor_pinky = 0 if pinky_first else (keys - 1)
        opp_pinky = (keys - 1) - anchor_pinky
        if pinky_first:
            # Skip ring lane (1) on immediate inner weave so pinky acts truly independently!
            inner_weave = [2, 3, 4] if keys >= 9 else [2, 3]
            opp_pool = list(range(keys - 1, (keys // 2) - 1, -1))
        else:
            inner_weave = [keys - 3, keys - 4, keys - 5] if keys >= 9 else [keys - 3, keys - 4]
            opp_pool = list(range(0, keys // 2))
        inner_pick = inner_weave[ev_in_phrase % len(inner_weave)]
        opp_pick = opp_pool[ev_in_phrase % len(opp_pool)]
        if is_harmonic_db or sub in (0, 4):
            prefs = [anchor_pinky, opp_pick, inner_pick, opp_pinky]
        elif sub % 2 == 1:
            # Crisp solo/opposite pinky punch independent of ring finger!
            prefs = [opp_pick, inner_pick, anchor_pinky, opp_pinky]
        else:
            prefs = [inner_pick, opp_pick, opp_pinky, anchor_pinky]

    ring = _FALLBACK_RINGS[keys]
    ordered_ring = tuple(reversed(ring)) if bar_flip else ring
    out: list[int] = []
    for lane in (*prefs, *ordered_ring):
        li = max(0, min(keys - 1, int(lane)))
        if li not in out:
            out.append(li)
    return out


def _target_chorus_chord_size(
    raw_len: int,
    *,
    keys: int,
    role: str,
    shape: str,
    slot: int,
    is_harmonic_db: bool,
    mapper_profile: dict[str, float],
    work_beat_ms: float,
    next_gap_ms: int,
) -> int:
    """Compute readable full-finger chord thickness for 6-10K without mid-bar glitches."""
    is_ch = role in ("chorus", "final_chorus", "coda_chorus")
    is_climax = role == "final_chorus"
    if not is_ch:
        # Cap accidental mid-verse outliers cleanly while staying light & musical.
        cap = 2 if role in ("quiet_intro", "outro") else (3 if keys <= 8 else 4)
        return max(1, min(raw_len, cap))

    if keys == 7:
        # Cap awkward mid-bar 5/6-key glitches down to 4; allow wide 5-key ONLY on climax downbeats!
        cap = 5 if (is_climax and is_harmonic_db and raw_len >= 4) else 4
        return max(1, min(raw_len, cap))
    if keys == 6:
        return max(1, min(raw_len, 4))

    # 8K / 9K / 10K: engage full finger span on musical chorus downbeats & release gates!
    base_len = max(1, min(raw_len, keys))
    lift = mapper_profile["chord_lift"]
    if raw_len <= 1 and not (is_harmonic_db and is_climax and lift >= 0.0):
        return 1
    # Guard fast subdivisions so wide 6-8 key chords stay playable & rhythmic.
    if next_gap_ms < round(0.45 * work_beat_ms):
        return max(1, min(base_len, 3 if keys <= 9 else 4))

    is_gate_slot = (slot % 4 == 0) and shape in ("release_gate_anchors", "wing_frame_block")
    if keys == 10:
        if is_climax and is_harmonic_db and raw_len >= 3:
            target = 8 if lift >= -0.2 else 6
        elif is_climax and is_gate_slot and raw_len >= 2:
            target = 6 if lift >= -0.3 else 5
        elif is_harmonic_db and raw_len >= 2:
            target = 6 if lift >= 0.4 else 5
        elif is_gate_slot and raw_len >= 2:
            target = 5 if lift >= 0.0 else 4
        else:
            target = min(base_len, 5 if is_climax else 4)
        return max(base_len, min(8, target))
    if keys == 9:
        if is_climax and is_harmonic_db and raw_len >= 3:
            target = 7 if lift >= -0.2 else 5
        elif is_harmonic_db and raw_len >= 2:
            target = 5 if lift >= -0.3 else 4
        elif is_gate_slot and raw_len >= 2:
            target = 5 if lift >= 0.2 else 4
        else:
            target = min(base_len, 5 if is_climax else 4)
        return max(base_len, min(7, target))
    # 8K
    if is_climax and is_harmonic_db and raw_len >= 3:
        target = 6 if lift >= 0.0 else 5
    elif (is_harmonic_db or is_gate_slot) and raw_len >= 2:
        target = 4
    else:
        target = min(base_len, 4)
    return max(base_len, min(6, target))

