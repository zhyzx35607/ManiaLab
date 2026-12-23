"""Full-song 6-10K sculptural composition from audio analysis candidates."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Any

from ..domain import Note, validate
from .analysis import (
    _choose_bar_idiom,
    _choose_section_style,
    _classify_full_song_sections,
    _detect_legato_archetype,
    _extract_full_song_cues,
    _non_chorus_lane_prefs,
    _resolve_clock_and_phase,
)
from .common import _STYLES, _hand_partition, _safe_float, _snap_ms_to_export_tick
from .metrics import _compute_composition_metrics

def _compose_legato_release_full(
    *,
    cues: dict[int, dict],
    sections: list[dict],
    pickup_ticks: set[int],
    keys: int,
    offset_ms: float,
    work_beat_ms: float,
    export_tick_ms: float,
    phase_b: int,
    target_difficulty: float | None,
    phrase_break_ticks: set[int] | frozenset[int] = frozenset(),
) -> tuple[list[Note], dict]:
    """Song-adaptive & keycount-native Legato-Sync composer across 6-10K."""
    left_set, right_set, center_lane = _hand_partition(keys)
    left_list = sorted(left_set)
    right_list = sorted(right_set)
    center = center_lane if center_lane is not None else keys // 2

    # Keycount-native ergonomic grammar (NOT a 7K clone!)
    max_per_hand = {6: 3, 7: 3, 8: 4, 9: 4, 10: 4}[keys]
    max_total_active = {6: 5, 7: 6, 8: 7, 9: 8, 10: 8}[keys]
    # Lush LN Release hold capacity (keeps authentic 60-72%+ LN texture across 6-10K!)
    max_holds_chorus = {6: 4, 7: 5, 8: 6, 9: 6, 10: 7}[keys]
    seam_l = (keys // 2) - 1
    seam_r = keys // 2

    target_sr = target_difficulty if target_difficulty is not None else {6: 3.3, 7: 3.6, 8: 4.1, 9: 4.4, 10: 4.8}[keys]
    diff_scale = max(0.65, min(1.50, target_sr / 3.8))
    archetype = _detect_legato_archetype(cues)

    # Phrase-continuous legato: ONLY break LNs at section boundaries, phrase breaths, and true post-rest pickups!
    section_bounds_q: set[int] = set()
    for sec in sections:
        section_bounds_q.add(round(sec["start_wb"] * 4))
        section_bounds_q.add(round(sec["end_wb"] * 4))
    pickup_bar_starts = {tk for tk in pickup_ticks if tk >= phase_b * 4}
    release_ceilings = sorted(section_bounds_q | set(phrase_break_ticks) | pickup_bar_starts)

    def section_for_q(sq: int) -> dict:
        wb = sq / 4.0
        for sec in sections:
            if sec["start_wb"] <= wb < sec["end_wb"]:
                return sec
        return sections[-1]

    # Odd 1/4 ticks: keep prominent chorus vocal syncopations (>= 0.50) without faint rice-tap clutter
    def _keep_odd(tk: int, info: dict) -> bool:
        r = section_for_q(tk)["role"]
        is_ch_r = r in ("chorus", "final_chorus", "pre_chorus", "coda_chorus")
        return (
            info["vocal_strength"] >= (0.50 if is_ch_r else 0.66)
            or info["drum_strength"] >= 0.78
        )

    active_ticks = sorted(
        tk for tk, info in cues.items()
        if tk % 2 == 0 or _keep_odd(tk, info)
    )
    if not active_ticks:
        active_ticks = sorted(cues)
    even_ticks = [tk for tk in active_ticks if tk % 2 == 0]
    odd_ticks_set = {tk for tk in active_ticks if tk % 2 == 1}

    # Pre-group cues by harmonic bar for 2-bar phrase idiom selection & per-section style
    cues_by_bar: dict[int, list[dict]] = defaultdict(list)
    for tk in active_ticks:
        bi = math.floor((tk - phase_b * 4) / 16.0)
        cues_by_bar[bi].append(cues[tk])
    for sec in sections:
        if sec.get("section_style"):
            continue
        sec_tks = [tk for tk in active_ticks if sec["start_wb"] <= tk / 4.0 < sec["end_wb"]]
        dur_s = max(1.0, (sec["end_ms"] - sec["start_ms"]) / 1000.0)
        sus_hits = sum(
            1 for tk in sec_tks
            if max(
                cues[tk].get("vocal_dur_wb", 0.0),
                cues[tk].get("piano_dur_wb", 0.0),
                cues[tk].get("guitar_dur_wb", 0.0),
                cues[tk].get("bass_dur_wb", 0.0),
            ) >= 0.75
        )
        sec_prof = {
            "has_stems": True,
            "vocal_rate": sec.get("vocal_rate", 0.0),
            "drum_rate": sec.get("drum_rate", 0.0),
            "piano_rate": sec.get("piano_rate", 0.0),
            "guitar_rate": sec.get("guitar_rate", 0.0),
            "sustain_ratio": sus_hits / max(1, len(sec_tks)),
            "density": len(sec_tks) / dur_s,
        }
        sec["section_style"] = _choose_section_style(sec["role"], sec_prof, keys=keys)

    def snap_hold_end_q(sq: int, desired_dur_b: float) -> int:
        if desired_dur_b < 0.95 or sq % 2 == 1:
            return sq
        target_q = sq + round(desired_dur_b * 4.0)
        cap_q = even_ticks[-1] if even_ticks else sq
        for bq in release_ceilings:
            if bq > sq:
                cap_q = min(cap_q, bq)
                break
        target_q = min(target_q, cap_q)
        valid = [q for q in even_ticks if sq + 4 <= q <= cap_q]
        if not valid:
            return sq
        return min(valid, key=lambda q: (abs(q - target_q), -q))

    def mirror(lane: int, do_flip: bool) -> int:
        return (keys - 1 - lane) if do_flip else lane

    last_end_q: dict[int, int] = {l: -100 for l in range(keys)}
    last_start_q: dict[int, int] = {l: -100 for l in range(keys)}
    lane_hits: dict[int, int] = {l: 0 for l in range(keys)}
    active_holds: list[tuple[int, int, int]] = []
    notes_raw: list[tuple[int, int, int]] = []

    min_ioi_tap_q = 3  # Zero 0.5b tap minijacks!
    min_gap_q = 2      # Strict >= 0.5b release gap!
    outer_l, outer_r = 0, keys - 1
    inner_l = max(0, center - 1)
    inner_r = min(keys - 1, center + 1)

    last_mel_lane = center
    last_piano_lane = inner_r
    verse_mel_idx = 0
    verse_mel_dir = 1
    last_pitch = 64.0
    last_piano_pitch = 72.0
    bar_flip_cache: dict[int, bool] = {}
    bar_idiom_cache: dict[int, str] = {}
    idiom_counts: Counter[str] = Counter()
    motif_memory: dict[tuple[str, int], str] = {}
    prev_idiom: str | None = None
    prev2_idiom: str | None = None

    for step_idx, sq in enumerate(active_ticks):
        info = cues[sq]
        sec = section_for_q(sq)
        role = sec["role"]
        sec_style = str(sec.get("section_style") or "sculptural_release")
        eff_intensity = sec["intensity"] * diff_scale
        is_odd = sq % 2 == 1
        # Keep verse poetic & readable: pickups ONLY lead into pre-chorus / chorus / coda_chorus!
        is_pickup = sq in pickup_ticks and role not in ("quiet_intro", "outro", "verse")
        is_harmonic_db = ((sq - phase_b * 4) % 16 == 0)
        is_quarter_pos = (sq % 4 == 0)

        releasing_lanes = {l for (l, s, e) in active_holds if e == sq}
        active_holds = [(l, s, e) for (l, s, e) in active_holds if e > sq]

        max_h_now = (
            2 if role in ("quiet_intro", "outro") else
            (2 if keys <= 7 else 3) if (role in ("verse", "interlude") and sec_style != "gentle_duo_hold") else
            (3 if keys <= 7 else 4) if role in ("verse", "interlude") else
            min(max_total_active, max_holds_chorus + 1) if role == "final_chorus" else
            max(2, max_holds_chorus - 1) if sec_style == "hybrid_release" else
            max_holds_chorus
        )
        max_req_odd: int | None = None
        if sq + 1 in odd_ticks_set:
            max_h_now = min(max_h_now, max(2, keys - 2))
            # Reserve >= 1 fresh lane that is NOT hit at sq or sq-1 so sq+1 vocal syncopation NEVER drops!
            act_h_set = {h[0] for h in active_holds}
            fresh_for_odd = [
                l for l in range(keys)
                if l not in act_h_set and last_end_q[l] <= (sq + 1) - min_gap_q and last_start_q[l] <= (sq + 1) - min_ioi_tap_q
            ]
            max_req_odd = max(1, len(fresh_for_odd) - 1) if fresh_for_odd else 1
            # Also drop any hold if active_holds already leaves <= 1 unblocked lane for sq+1
            if len(fresh_for_odd) <= 1:
                max_h_now = len(active_holds)
        bar_idx = math.floor((sq - phase_b * 4) / 16.0)
        sec_start_bar = math.floor((sec["start_wb"] - phase_b) / 4.0)
        local_b = max(0, bar_idx - sec_start_bar)
        phrase_pair_idx = local_b // 2
        if bar_idx not in bar_flip_cache:
            # Strict 2-bar call-and-response mirroring: Bar 1 statement, Bar 2 exact L<->R mirror answer!
            if role == "verse":
                bar_flip_cache[bar_idx] = (local_b % 2 == 1)
            else:
                pair_base_flip = (phrase_pair_idx % 2 == 1)
                bar_flip_cache[bar_idx] = pair_base_flip if (local_b % 2 == 0) else (not pair_base_flip)
        flip_side = bar_flip_cache[bar_idx]

        if bar_idx not in bar_idiom_cache:
            # Hold each recognizable pattern shape for a FULL 2-bar phrase (8 beats = ~3.4s)!
            pair_start_bar = sec_start_bar + phrase_pair_idx * 2
            mkey = (str(sec.get("motif_group_id") or ""), phrase_pair_idx % 4)
            pooled_cues = list(cues_by_bar.get(pair_start_bar, ())) + list(cues_by_bar.get(pair_start_bar + 1, ()))
            idiom = _choose_bar_idiom(
                pooled_cues or cues_by_bar.get(bar_idx, ()),
                keys=keys,
                archetype=archetype,
                role=role,
                sec_style=sec_style,
                prev_idiom=prev_idiom,
                prev2_idiom=prev2_idiom,
                motif_key=mkey,
                motif_memory=motif_memory,
                bar_idx=pair_start_bar,
            )
            bar_idiom_cache[pair_start_bar] = idiom
            bar_idiom_cache[pair_start_bar + 1] = idiom
            idiom_counts[idiom] += 2
            prev2_idiom, prev_idiom = prev_idiom, idiom
        idiom = bar_idiom_cache[bar_idx]
        local_slot = ((sq - (phase_b * 4 + bar_idx * 16)) % 16) // 2  # 0..7 half-beats in bar

        # Pitch-tracked vocal, piano & smooth verse-hand cursors
        pitches = info.get("pitches") or []
        dp_val = 0.0
        if pitches:
            cur_p = pitches[0]
            dp_val = cur_p - last_pitch
            step_mag = 1 if dp_val >= 1.5 else (-1 if dp_val <= -1.5 else 0)
            if step_mag:
                last_mel_lane = max(0, min(keys - 1, last_mel_lane + step_mag))
            elif local_slot % 2 == 1:
                last_mel_lane = (last_mel_lane + (1 if not flip_side else -1)) % keys
            last_pitch = cur_p

        p_notes = info.get("piano_notes") or []
        if p_notes:
            pp = max(p[0] for p in p_notes)
            pdp = pp - last_piano_pitch
            # Smooth 1-step monotonic piano arpeggio cursor (no random teleports!)
            p_step = 1 if pdp >= 1.5 else (-1 if pdp <= -1.5 else (1 if local_slot % 2 == 0 else -1))
            last_piano_lane = max(0, min(keys - 1, last_piano_lane + p_step))
            last_piano_pitch = pp

        mel_lane = mirror(last_mel_lane, flip_side)
        arp_lane = mirror(last_piano_lane, flip_side)
        bass_hand = left_list if not flip_side else right_list
        mel_hand = right_list if not flip_side else left_list

        if is_odd:
            if role == "verse":
                orn_lane = mel_hand[(verse_mel_idx + 1) % len(mel_hand)]
                requests = [(orn_lane, 0.0)]
            else:
                act_now = {l for l, _, _ in active_holds}
                pref = mel_lane if mel_lane not in act_now else (center if center not in act_now else next((l for l in range(keys) if l not in act_now), center))
                requests = [(pref, 0.0)]
        elif is_pickup:
            if keys == 10:
                # 10K signature: wide 5-finger / cross-seam curtain sweep (zero LNs!)
                half_seq = left_list[::2] if (local_slot % 2 == 0) ^ flip_side else right_list[::2]
                requests = [(l, 0.0) for l in half_seq[:3]]
            elif keys in (8, 9):
                wing = left_list if not flip_side else right_list
                requests = [(wing[local_slot % len(wing)], 0.0), (mirror(seam_r if keys == 8 else center, flip_side), 0.0)]
            else:
                k_pick = 2 if (eff_intensity < 0.95 or role == "verse") else 3
                asc = (sq // 2) % max(2, keys - 1)
                picks = [mirror(asc, flip_side), mirror(min(keys - 1, asc + max(2, keys // 2)), flip_side), mirror(max(0, keys - 1 - asc), flip_side)][:k_pick]
                requests = [(l, 0.0) for l in picks]
        elif role in ("quiet_intro", "outro"):
            has_sus = max(
                info["vocal_dur_wb"], info.get("piano_dur_wb", 0.0),
                info.get("guitar_dur_wb", 0.0), info.get("bass_dur_wb", 0.0),
            ) >= 0.75
            if is_harmonic_db and has_sus:
                requests = [(mirror(outer_l if keys <= 7 else inner_l, flip_side), 2.5)]
                if keys == 10 and archetype == "piano_arpeggio":
                    requests.append((mirror(3, flip_side), 1.5))
            elif is_harmonic_db:
                requests = [(mirror(inner_l if not flip_side else inner_r, flip_side), 1.5 if info["bass_dur_wb"] >= 0.5 else 0.0)]
            elif is_quarter_pos or info["vocal_strength"] >= 0.45 or info["piano_strength"] >= 0.40 or info.get("guitar_strength", 0.0) >= 0.45 or info.get("recovered"):
                lead_l = arp_lane if (archetype == "piano_arpeggio" and p_notes) else max(1 if keys >= 7 else 0, min(keys - 2 if keys >= 7 else keys - 1, mel_lane))
                dur_b = 1.5 if has_sus else 0.0
                requests = [(lead_l, dur_b)]
            else:
                continue
        elif role == "verse":
            # Section-adaptive verse choreography: NOT one-pattern-fits-all LN walls!
            v_span = len(mel_hand)
            if dp_val >= 1.5:
                verse_mel_dir = 1
            elif dp_val <= -1.5:
                verse_mel_dir = -1
            has_sus = max(
                info["vocal_dur_wb"], info.get("piano_dur_wb", 0.0),
                info.get("guitar_dur_wb", 0.0), info.get("bass_dur_wb", 0.0),
            ) >= 0.75
            if sec_style == "gentle_duo_hold":
                if is_harmonic_db:
                    verse_mel_idx = 0 if (not flip_side) else (v_span - 1)
                    bass_l = bass_hand[0] if (not flip_side) else bass_hand[-1]
                    requests = [(bass_l, 3.0 if keys >= 8 else 2.5), (mel_hand[verse_mel_idx], 1.5 if has_sus else 1.0)]
                    if keys == 10:
                        requests.append((bass_hand[2], 1.5))
                elif info["vocal_strength"] > 0.0 or is_quarter_pos or info["piano_strength"] >= 0.50 or info.get("recovered"):
                    next_idx = verse_mel_idx + verse_mel_dir
                    if next_idx < 0 or next_idx >= v_span:
                        verse_mel_dir = -verse_mel_dir
                        next_idx = max(0, min(v_span - 1, verse_mel_idx + verse_mel_dir))
                    verse_mel_idx = next_idx
                    lead_l = mel_hand[verse_mel_idx]
                    dur_b = 1.5 if has_sus else (1.0 if is_quarter_pos else 0.0)
                    requests = [(lead_l, dur_b)]
                    if local_slot == 4:
                        supp_l = bass_hand[-1] if (not flip_side) else bass_hand[0]
                        requests.append((supp_l, 1.5 if has_sus else 1.0))
                else:
                    continue
            elif sec_style == "guitar_fingerpick_flow":
                if not (is_harmonic_db or info["vocal_strength"] > 0.0 or info.get("guitar_strength", 0.0) >= 0.42 or info["piano_strength"] >= 0.45 or is_quarter_pos or info.get("recovered")):
                    continue
                prefs = _non_chorus_lane_prefs(
                    sec_style, keys=keys, left_list=left_list, right_list=right_list,
                    center=center, flip=flip_side, local_slot=local_slot, ev_idx=step_idx,
                    mel_cursor=mel_lane, is_harmonic_db=is_harmonic_db,
                )
                if is_harmonic_db:
                    requests = [(prefs[1], 2.0 if info["bass_dur_wb"] >= 0.65 or has_sus else 1.0), (prefs[0], 0.0)]
                elif local_slot == 4:
                    requests = [(prefs[0], 1.0 if has_sus else 0.0), (prefs[1], 0.0)]
                else:
                    requests = [(prefs[0], 1.0 if info["vocal_dur_wb"] >= 0.95 else 0.0)]
            elif sec_style == "light_split_pulse":
                if not (is_harmonic_db or info["vocal_strength"] > 0.0 or info["drum_strength"] >= 0.42 or is_quarter_pos or info.get("recovered")):
                    continue
                prefs = _non_chorus_lane_prefs(
                    sec_style, keys=keys, left_list=left_list, right_list=right_list,
                    center=center, flip=flip_side, local_slot=local_slot, ev_idx=step_idx,
                    mel_cursor=mel_lane, is_harmonic_db=is_harmonic_db,
                )
                if is_harmonic_db:
                    requests = [(prefs[0], 1.5 if has_sus else 0.0), (prefs[1], 0.0)]
                elif local_slot == 4:
                    requests = [(prefs[0], 0.0), (prefs[1], 0.0)]
                else:
                    requests = [(prefs[0], 1.0 if info["vocal_dur_wb"] >= 1.1 else 0.0)]
            else:  # sparse_ballad_rice
                if not (is_harmonic_db or info["vocal_strength"] > 0.0 or info["piano_strength"] >= 0.48 or is_quarter_pos or info.get("recovered")):
                    continue
                prefs = _non_chorus_lane_prefs(
                    "sparse_ballad_rice", keys=keys, left_list=left_list, right_list=right_list,
                    center=center, flip=flip_side, local_slot=local_slot, ev_idx=step_idx,
                    mel_cursor=mel_lane, is_harmonic_db=is_harmonic_db,
                )
                if is_harmonic_db:
                    requests = [(prefs[0], 2.0 if has_sus else 1.0), (prefs[1], 0.0)]
                elif local_slot == 4 and (has_sus or info["vocal_strength"] >= 0.55):
                    requests = [(prefs[0], 1.0 if info["vocal_dur_wb"] >= 0.85 else 0.0), (prefs[1], 0.0)]
                else:
                    requests = [(prefs[0], 1.0 if info["vocal_dur_wb"] >= 0.90 else 0.0)]
        elif role == "interlude":
            # Breathing instrumental break tailored to the lead instrument (strictly lighter than chorus).
            has_sus = max(
                info["vocal_dur_wb"], info.get("piano_dur_wb", 0.0),
                info.get("guitar_dur_wb", 0.0), info.get("bass_dur_wb", 0.0),
            ) >= 0.75
            prefs = _non_chorus_lane_prefs(
                sec_style, keys=keys, left_list=left_list, right_list=right_list,
                center=center, flip=flip_side, local_slot=local_slot, ev_idx=step_idx,
                mel_cursor=mel_lane, is_harmonic_db=is_harmonic_db,
            )
            if is_harmonic_db:
                requests = [(prefs[1], 2.0 if has_sus else 1.0), (prefs[0], 1.0 if sec_style == "piano_arp" else 0.0)]
            elif is_quarter_pos or info.get("piano_strength", 0.0) >= 0.42 or info.get("guitar_strength", 0.0) >= 0.42 or info.get("recovered"):
                hold_d = 1.5 if (has_sus and sec_style == "piano_arp") else (1.0 if has_sus and local_slot % 2 == 0 else 0.0)
                requests = [(prefs[0], hold_d)]
                if local_slot == 4 and sec_style in ("piano_arp", "guitar_fingerpick_flow"):
                    requests.append((prefs[1], 0.0))
            else:
                continue
        elif role == "pre_chorus":
            # Tension build-up: starts inward and widens outward into chorus drop; avoids heavy LN clutter!
            sec_prog = max(0.0, min(1.0, (sq / 4.0 - sec["start_wb"]) / max(1.0, sec["end_wb"] - sec["start_wb"])))
            has_sus = max(info["vocal_dur_wb"], info.get("piano_dur_wb", 0.0), info.get("bass_dur_wb", 0.0)) >= 0.85
            prefs = _non_chorus_lane_prefs(
                "build_up", keys=keys, left_list=left_list, right_list=right_list,
                center=center, flip=flip_side, local_slot=local_slot, ev_idx=step_idx,
                mel_cursor=mel_lane, is_harmonic_db=is_harmonic_db, sec_progress=sec_prog,
            )
            if is_harmonic_db:
                requests = [(prefs[0], 2.0 if has_sus else 1.0), (prefs[1], 1.0 if sec_prog >= 0.5 else 0.0)]
            elif is_quarter_pos or sec_prog >= 0.55:
                requests = [(prefs[0], 1.0 if (has_sus and not is_pickup) else 0.0), (prefs[1], 0.0)]
            else:
                requests = [(prefs[0], 1.0 if (info["vocal_dur_wb"] >= 1.1 and not is_pickup) else 0.0)]
        else:
            # pre_chorus / chorus / final_chorus / coda_chorus / solo_break: tier-escalated & keycount-native!
            is_ch = role in ("chorus", "final_chorus", "solo_break", "coda_chorus")
            chorus_tier = int(sec.get("chorus_tier", 3 if role == "final_chorus" else (1 if is_ch else 0)))
            is_climax = (role == "final_chorus" and chorus_tier >= 3)
            sec_dur = 2.5 if chorus_tier == 2 else (3.0 if is_climax else 2.0)
            main_dur = 4.0 if is_ch else 3.0
            requests = []
            if is_harmonic_db:
                if idiom == "seesaw_handover":
                    if keys == 10:
                        requests = [
                            (mirror(0, flip_side), 4.0 if is_climax else 3.5),
                            (mirror(4, flip_side), 3.0),
                            (mirror(6, flip_side), 3.5 if is_climax else 3.0),
                            (mirror(9, flip_side), 2.5 if is_climax else 2.0),
                        ]
                        if is_climax:
                            requests.append((mirror(2, flip_side), 2.0))
                    elif keys in (8, 9):
                        requests = [
                            (mirror(0, flip_side), 4.0 if is_climax else 3.5),
                            (mirror(3, flip_side), 3.0),
                            (mirror(keys - 2, flip_side), 3.5 if is_climax else 3.0),
                        ]
                        if is_climax:
                            requests.append((mirror(keys - 1, flip_side), 2.5))
                    elif keys == 7:
                        requests = [
                            (mirror(outer_l, flip_side), 4.0 if is_climax else 3.5),
                            (center, 3.0),
                            (mirror(5, flip_side), 4.0 if is_climax else 3.5),
                        ]
                        if is_climax:
                            requests.append((mirror(outer_r, flip_side), 2.5))
                    else:  # 6K
                        requests = [
                            (mirror(0, flip_side), 3.5 if is_climax else 3.0),
                            (mirror(seam_l, flip_side), 3.0),
                            (mirror(seam_r, flip_side), 3.5 if is_climax else 3.0),
                        ]
                elif keys == 10:
                    if is_climax:
                        if idiom == "pinky_indep" and (bar_idx % 2 == 1):
                            requests = [
                                (mirror(4, flip_side), 4.0),
                                (mirror(5, flip_side), 3.0),
                                (mirror(0, flip_side), 2.0),
                                (mirror(2, flip_side), 1.5),
                                (mirror(9, flip_side), 1.0),
                            ]
                        else:
                            requests = [
                                (mirror(0, flip_side), 4.0),
                                (mirror(2, flip_side), 3.0),
                                (mirror(5, flip_side), 2.0),
                                (mirror(7, flip_side), 1.5),
                                (mirror(9, flip_side), 1.0),
                            ]
                    elif idiom == "pinky_indep" and (bar_idx % 2 == 1):
                        requests = [
                            (mirror(4, flip_side), main_dur),
                            (mirror(5, flip_side), sec_dur),
                            (mirror(0, flip_side), 1.5),
                            (mirror(9, flip_side), 1.0),
                        ]
                    else:
                        requests = [
                            (mirror(0, flip_side), main_dur),
                            (mirror(2, flip_side), sec_dur),
                            (mirror(5, flip_side), 1.5),
                            (mirror(8, flip_side), 1.0),
                        ]
                elif keys == 9:
                    requests = [
                        (mirror(0, flip_side), main_dur),
                        (4, 3.0 if is_climax else (2.5 if is_ch else 2.0)),
                        (mirror(6, flip_side), 2.0 if is_climax else 1.5),
                        (mirror(8, flip_side), 1.5 if is_climax else 1.0),
                    ]
                    if is_climax:
                        requests.append((mirror(2, flip_side), 1.0))
                elif keys == 8:
                    requests = [
                        (mirror(0, flip_side), main_dur),
                        (mirror(3, flip_side), sec_dur),
                        (mirror(4, flip_side), 2.0 if is_climax else 1.5),
                        (mirror(7, flip_side), 1.5 if is_climax else 1.0),
                    ]
                    if is_climax:
                        requests.append((mirror(1, flip_side), 1.0))
                elif keys == 7:
                    if is_climax:
                        requests = [
                            (mirror(outer_l, flip_side), 4.0),
                            (center, 3.0),
                            (mirror(inner_r, flip_side), 2.0),
                            (mirror(outer_r, flip_side), 1.0),
                        ]
                    else:
                        requests = [
                            (mirror(outer_l, flip_side), main_dur),
                            (center, sec_dur),
                            (mirror(inner_r, flip_side), 1.0),
                        ]
                        if eff_intensity >= 1.12 or role == "final_chorus":
                            requests.append((mirror(outer_r - 1, flip_side), 0.0))
                else:  # 6K
                    requests = [
                        (mirror(0, flip_side), 4.0 if is_climax else (3.0 if is_ch else 2.0)),
                        (mirror(seam_l, flip_side), sec_dur),
                        (mirror(seam_r, flip_side), 1.5 if is_climax else 1.0),
                    ]
                    if is_climax:
                        requests.append((mirror(keys - 1, flip_side), 1.0))
            else:
                if is_climax:
                    if keys == 10:
                        base_n = 4 if is_quarter_pos else 3
                    elif keys in (8, 9):
                        base_n = 4 if is_quarter_pos else (3 if local_slot % 2 == 0 else 2)
                    else:  # 6K / 7K
                        base_n = 3 if is_quarter_pos else 2
                elif chorus_tier == 2:
                    if keys == 10:
                        base_n = 4 if local_slot == 4 else (3 if is_quarter_pos else 2)
                    elif keys in (8, 9):
                        base_n = 3 if is_quarter_pos else 2
                    elif keys == 7:
                        base_n = 3 if local_slot == 4 else 2
                    else:
                        base_n = 2
                elif is_ch:
                    if keys == 10:
                        base_n = 3 if is_quarter_pos else 2
                    elif keys in (8, 9):
                        base_n = 3 if (is_quarter_pos and local_slot == 4) else 2
                    elif keys == 7:
                        base_n = 2
                    else:
                        base_n = 2 if (is_quarter_pos or info["vocal_strength"] >= 0.45 or info["drum_strength"] >= 0.45) else 1
                else:  # pre_chorus
                    base_n = 2 if (keys >= 8 or is_quarter_pos) else 1

                # Live Finger-Action Coordination Load budgeting (1.0*press + 1.0*release + 0.5*hold)
                k_scale = {6: 0.88, 7: 1.00, 8: 1.15, 9: 1.28, 10: 1.42}[keys]
                committed_hold_load = sum(
                    0.5 + (0.15 if (e - s) >= 8 else 0.0) + (0.10 if (e - s) >= 14 else 0.0)
                    for (_, s, e) in active_holds
                )
                committed_load = committed_hold_load + 1.0 * len(releasing_lanes)
                base_l = (
                    (5.4 if keys >= 9 else 5.1) if is_climax else
                    4.3 if chorus_tier == 2 else
                    3.8 if is_ch else
                    2.6 if role == "interlude" else
                    3.2
                )
                beat_mod = 0.8 if is_harmonic_db else (0.3 if is_quarter_pos else -0.25)
                l_target = (base_l + beat_mod) * k_scale * max(0.82, min(1.25, diff_scale))
                l_budget = l_target - committed_load
                boost_first_dur = 0.0
                if l_budget <= 1.25:
                    base_n = max(2 if is_ch else 1, min(base_n, 2 if keys <= 8 else 3))
                elif l_budget >= 2.6:
                    base_n = min(4 if keys >= 8 else 3, base_n + 1)
                    boost_first_dur = 0.5

                if idiom == "seesaw_handover":
                    # Same-hand release-to-press seesaw handovers over sustained spine rails!
                    ss_reqs: list[tuple[int, float]] = []
                    spine_dur = 3.0 if is_climax else 2.5
                    rel_l = sorted(l for l in releasing_lanes if l in left_set)
                    rel_r = sorted(l for l in releasing_lanes if l in right_set)
                    max_handovers = 2 if is_climax else 1
                    used_h: set[int] = set()
                    for rl in rel_l[:max_handovers]:
                        partner = left_list[-1] if rl == left_list[0] else (left_list[0] if rl == left_list[-1] else left_list[0])
                        if partner not in used_h:
                            ss_reqs.append((partner, spine_dur if (len(active_holds) < max_h_now) else 1.5))
                            used_h.add(partner)
                    for rr in rel_r[:max_handovers]:
                        partner = right_list[0] if rr == right_list[-1] else (right_list[-1] if rr == right_list[0] else right_list[-1])
                        if partner not in used_h:
                            ss_reqs.append((partner, spine_dur if (len(active_holds) < max_h_now) else 1.5))
                            used_h.add(partner)
                    # Alternate crisp off-beat accent tap / fresh opposite spine hold
                    accent_pool = [
                        mirror(outer_r, flip_side) if local_slot % 2 == 0 else mirror(outer_l, flip_side),
                        center if keys % 2 == 1 else (seam_r if local_slot % 2 == 0 else seam_l),
                        mirror(inner_l, flip_side) if local_slot % 2 == 0 else mirror(inner_r, flip_side),
                        mirror(1, flip_side) if local_slot % 2 == 0 else mirror(keys - 2, flip_side),
                    ]
                    if len(active_holds) < max_h_now - 1:
                        for ap in accent_pool:
                            if ap not in used_h:
                                ss_reqs.append((ap, spine_dur if len(ss_reqs) == 0 else 1.5))
                                used_h.add(ap)
                                if len(ss_reqs) >= base_n:
                                    break
                    for ap in accent_pool:
                        if len(ss_reqs) >= base_n:
                            break
                        if ap not in used_h:
                            ss_reqs.append((ap, 1.5 if is_quarter_pos else 1.0))
                            used_h.add(ap)
                    requests = ss_reqs[:base_n]
                elif idiom == "pinky_indep" and keys >= 8:
                    # Unmistakable high-key pinky-rail independence: outer pinky holds 4b while inner fingers walk a clean monotonic roll!
                    a_hand = left_list if not flip_side else right_list
                    b_hand = right_list if not flip_side else left_list
                    inner_seq = (a_hand[1:] if not flip_side else list(reversed(a_hand[:-1])))
                    opp_seq = (list(reversed(b_hand)) if not flip_side else b_hand)
                    k_in = local_slot % len(inner_seq)
                    k_op = local_slot % len(opp_seq)
                    requests = [
                        (inner_seq[k_in], 1.5 if is_quarter_pos else 1.0),
                        (opp_seq[k_op], 1.5 if is_ch else 1.0),
                        (inner_seq[(k_in + 1) % len(inner_seq)], 1.0),
                        (opp_seq[(k_op + 2) % len(opp_seq)], 1.0),
                    ][:base_n]
                    if local_slot == 4:
                        requests.insert(0, (a_hand[0 if not flip_side else -1], 2.0))
                elif idiom == "piano_arp":
                    # Smooth monotonic 1-step piano arpeggio cascade + opposite-hand harmonic bed
                    wing_opp = left_list if arp_lane in right_set else right_list
                    bed_l = wing_opp[0 if arp_lane in right_set else -1] if is_quarter_pos else wing_opp[len(wing_opp) // 2]
                    step_nb = max(0, min(keys - 1, arp_lane + (1 if not flip_side else -1)))
                    requests = [
                        (arp_lane, 1.5 if (info.get("piano_dur_wb", 0.0) >= 0.7 or is_quarter_pos) else 1.0),
                        (bed_l, 1.5 if is_ch else 1.0),
                        (step_nb, 1.0),
                        (wing_opp[(local_slot + 1) % len(wing_opp)], 1.0),
                    ][:base_n]
                elif idiom == "vocal_ribbon":
                    # Sweeping legato staircase: unmistakable diagonal ribbon across the whole keyboard!
                    step_pos = mirror(local_slot % keys, flip_side)
                    opp = keys - 1 - step_pos if (keys - 1 - step_pos) != step_pos else mirror(outer_r, flip_side)
                    adj = max(0, min(keys - 1, step_pos + (1 if not flip_side else -1)))
                    requests = [
                        (step_pos, 1.5),
                        (opp, 1.5 if (is_quarter_pos or is_ch) else 1.0),
                        (adj, 1.0),
                        (mirror(outer_l if step_pos >= center else outer_r, flip_side), 1.0),
                    ][:base_n]
                elif idiom == "cross_seam":
                    # Even-key Butterfly Bloom: expands symmetrically outward from the inner seam & folds back!
                    half_n = max(1, keys // 2)
                    cycle = list(range(half_n)) + list(range(half_n - 2, 0, -1))
                    dist = cycle[local_slot % len(cycle)]
                    lw, rw = max(0, seam_l - dist), min(keys - 1, seam_r + dist)
                    requests = [
                        (lw, 1.5 if is_quarter_pos else 1.0),
                        (rw, 1.5 if is_quarter_pos else 1.0),
                        (max(0, lw - 1) if lw > 0 else seam_l, 1.0),
                        (min(keys - 1, rw + 1) if rw < keys - 1 else seam_r, 1.0),
                    ][:base_n]
                elif idiom == "center_ripple":
                    # Odd-key Butterfly Bloom: crisp diamond expanding out from center keystone & folding back!
                    max_d = max(1, keys // 2)
                    cycle = list(range(0, max_d + 1)) + list(range(max_d - 1, 0, -1))
                    dist = cycle[local_slot % len(cycle)]
                    if dist == 0:
                        requests = [(center, 1.5), (mirror(outer_l, flip_side), 1.0), (mirror(outer_r, flip_side), 1.0), (inner_l, 1.0)][:base_n]
                    else:
                        lw, rw = max(0, center - dist), min(keys - 1, center + dist)
                        requests = [
                            (lw, 1.5),
                            (rw, 1.5),
                            (center, 1.0),
                            (mirror(outer_l if local_slot % 2 == 0 else outer_r, flip_side), 1.0),
                        ][:base_n]
                elif idiom == "hybrid_pulse":
                    # Punchy rice accents orbiting 1-2 sustained anchor rails on drum-forward choruses.
                    anc_l = mirror(outer_l, flip_side) if local_slot < 4 else mirror(outer_r, flip_side)
                    tap_pool = left_list[1:] if local_slot < 4 else right_list[:-1]
                    if not tap_pool:
                        tap_pool = left_list if local_slot < 4 else right_list
                    opp_pool = right_list if local_slot < 4 else left_list
                    requests = [
                        (anc_l, 2.0 if local_slot in (0, 4) else 0.0),
                        (opp_pool[local_slot % len(opp_pool)], 0.0),
                        (tap_pool[local_slot % len(tap_pool)], 0.0),
                        (center if keys % 2 == 1 else seam_r, 0.0),
                    ][:base_n]
                else:
                    # scissor_relay: Half-bar A LH anchor + RH descending roll -> Half-bar B clean swap!
                    if local_slot < 4:
                        anc_h = bass_hand
                        roll_h = list(reversed(mel_hand))
                        idx_r = local_slot % len(roll_h)
                        anc_l = anc_h[0 if not flip_side else -1]
                        requests = [
                            (roll_h[idx_r], 1.5 if idx_r == 0 else 1.0),
                            (anc_l, 2.0 if local_slot == 0 else 1.0),
                            (roll_h[(idx_r + 1) % len(roll_h)], 1.0),
                            (anc_h[len(anc_h) // 2], 1.0),
                        ][:base_n]
                    else:
                        anc_h = mel_hand
                        roll_h = bass_hand
                        idx_r = (local_slot - 4) % len(roll_h)
                        anc_l = anc_h[-1 if not flip_side else 0]
                        requests = [
                            (roll_h[idx_r], 1.5 if idx_r == 0 else 1.0),
                            (anc_l, 2.0 if local_slot == 4 else 1.0),
                            (roll_h[(idx_r + 1) % len(roll_h)], 1.0),
                            (anc_h[len(anc_h) // 2], 1.0),
                        ][:base_n]
                if boost_first_dur > 0.0 and requests:
                    l0, d0 = requests[0]
                    if d0 >= 0.95:
                        requests[0] = (l0, min(4.0, d0 + boost_first_dur))

        cur_step_lanes: set[int] = set()

        def cur_act() -> set[int]:
            return {l for l, _, _ in active_holds} | cur_step_lanes

        def is_legal(l: int, min_ioi: int = 2) -> bool:
            if l in cur_act():
                return False
            if last_end_q[l] > sq - min_gap_q:
                return False
            if last_start_q[l] > sq - min_ioi:
                return False
            na = cur_act() | {l}
            if len(na) > max_total_active:
                return False
            if len(na & left_set) > max_per_hand or len(na & right_set) > max_per_hand:
                return False
            return True

        if max_req_odd is not None and len(requests) > max_req_odd:
            requests = requests[:max_req_odd]

        lh_tot = sum(lane_hits[x] for x in left_set)
        rh_tot = sum(lane_hits[x] for x in right_set)
        heavy_left = lh_tot > rh_tot + 3
        heavy_right = rh_tot > lh_tot + 3
        # Gentle tie-break ONLY so geometric staircases / butterflies / rolls stay 100% intact!
        bal_pen = (
            1.6 if abs(lh_tot - rh_tot) >= 12 else
            0.4 if abs(lh_tot - rh_tot) >= 6 else
            0.1
        )
        allow_sym = idiom in ("center_ripple", "cross_seam")

        for pref_lane, dur_b in requests:
            def score_cand(x: int) -> tuple[int, float, int, int]:
                dist = abs(x - pref_lane)
                jack_pen = 10 if (sq - last_start_q[x] <= 2) else 0
                sym_pen = 0.0 if (is_harmonic_db or allow_sym) else (0.55 if (keys - 1 - x) in cur_step_lanes else 0.0)
                tie = bal_pen if ((heavy_left and x in left_set) or (heavy_right and x in right_set)) else 0.0
                return (jack_pen, dist + sym_pen + tie, lane_hits[x], x)

            cand_order = sorted(range(keys), key=score_cand)
            chosen = next((c for c in cand_order if is_legal(c, min_ioi=min_ioi_tap_q if dur_b < 0.95 else 2)), None)
            if chosen is None and dur_b >= 0.95:
                chosen = next((c for c in cand_order if is_legal(c, min_ioi=2)), None)
            if chosen is None:
                continue

            want_hold = (dur_b >= 0.95) and (len(active_holds) < max_h_now) and (not is_odd) and (not is_pickup)
            eq = snap_hold_end_q(sq, dur_b) if want_hold else sq
            if eq == sq and (sq - last_start_q[chosen] <= 2):
                alt = next((c for c in cand_order if is_legal(c, min_ioi=min_ioi_tap_q)), None)
                if alt is None:
                    continue
                chosen = alt

            notes_raw.append((chosen, sq, eq))
            cur_step_lanes.add(chosen)
            last_start_q[chosen] = sq
            last_end_q[chosen] = max(last_end_q[chosen], eq)
            lane_hits[chosen] += 1
            if eq > sq:
                active_holds.append((chosen, sq, eq))

    out: list[Note] = []
    for lane, sq, eq in notes_raw:
        s_ms = _snap_ms_to_export_tick(offset_ms + sq * 0.25 * work_beat_ms, offset_ms=offset_ms, export_tick_ms=export_tick_ms)
        if eq > sq:
            e_ms = _snap_ms_to_export_tick(offset_ms + eq * 0.25 * work_beat_ms, offset_ms=offset_ms, export_tick_ms=export_tick_ms)
            if e_ms <= s_ms:
                e_ms = s_ms
        else:
            e_ms = s_ms
        out.append(Note(start=s_ms, end=e_ms, lane=lane))
    out = sorted(out, key=lambda n: (n.start, n.lane))
    return out, {
        "notes_count": len(out),
        "legato_archetype": archetype,
        "idiom_counts": dict(sorted(idiom_counts.items())),
    }


def _compose_ranked_peak_full(
    *,
    cues: dict[int, dict],
    sections: list[dict],
    pickup_ticks: set[int],
    keys: int,
    offset_ms: float,
    work_beat_ms: float,
    export_tick_ms: float,
    phase_b: int,
    target_difficulty: float | None,
    phrase_break_ticks: set[int] | frozenset[int] = frozenset(),
) -> tuple[list[Note], dict]:
    """Generalized Ranked-Peak composer (Yun Ge Xing v5 + mined 9-11* idioms) across 6-10K."""
    del pickup_ticks
    left_set, right_set, center_lane = _hand_partition(keys)
    hand_width = len(left_set)
    center = center_lane if center_lane is not None else keys // 2

    target_sr = target_difficulty if target_difficulty is not None else (8.4 if keys <= 7 else 9.0)
    high_peak = target_sr >= 7.0
    med_peak = target_sr >= 5.5

    left_list = sorted(left_set)
    right_list = sorted(right_set)

    # Crisp structural LNs (0.25b when >=92ms, else 0.50b so short_holds_lt_90ms == 0!)
    min_hold_t24 = 6 if (0.25 * work_beat_ms >= 92.0) else 12
    min_ioi_t24 = 12  # STRICT zero <1/2b minijacks!
    min_gap_t24 = max(6, math.ceil(75.0 * 24.0 / work_beat_ms))  # STRICT >= 0.25b & 75ms gap

    # Harmonic 4-beat bar bounds
    bar_bounds_t24: set[int] = set()
    for sec in sections:
        bar_bounds_t24.add(round(sec["start_wb"] * 24))
        bar_bounds_t24.add(round(sec["end_wb"] * 24))
    first_wb = sections[0]["start_wb"] if sections else 0
    last_wb = sections[-1]["end_wb"] if sections else 64
    first_bar = math.floor((first_wb - phase_b) / 4.0)
    last_bar = math.ceil((last_wb - phase_b) / 4.0)
    for bi in range(first_bar, last_bar + 2):
        bar_bounds_t24.add((phase_b + bi * 4) * 24)
    sorted_bounds = sorted(bar_bounds_t24)

    def section_for_t24(t24: int) -> dict:
        wb = t24 / 24.0
        for sec in sections:
            if sec["start_wb"] <= wb < sec["end_wb"]:
                return sec
        return sections[-1]

    # Pre-group raw cues per harmonic bar
    raw_by_bar: dict[int, list[int]] = defaultdict(list)
    for tk in sorted(cues):
        bi = math.floor((tk / 24.0 - phase_b) / 4.0)
        raw_by_bar[bi].append(tk)

    # Difference-set interlocking cycle tuples per key count
    cyc_offsets: tuple[int, ...] = {
        6: (0, 2, 4),
        7: (0, 3, 5),
        8: (0, 3, 6),
        9: (0, 3, 6),
        10: (0, 3, 6),
    }[keys]

    # Build scheduled events: dict[t24, list[(pref_lane, desired_dur_t24, is_block)]]
    schedule: dict[int, list[tuple[int, int]]] = defaultdict(list)
    bar_flip_map: dict[int, bool] = {}

    last_piano_pitch = 72.0
    last_piano_lane = center
    buzz_pos = 0
    buzz_dir = 1
    par_idx = 0

    for bi in range(first_bar, last_bar):
        b0 = (phase_b + bi * 4) * 24
        b1 = b0 + 96
        if b1 <= 0:
            continue
        sec = section_for_t24(max(0, b0 + 48))
        role = sec["role"]
        flip = (bi % 2) == 1
        bar_flip_map[bi] = flip

        def mir(l: int) -> int:
            return (keys - 1 - l) if flip else l

        sec_start_bar = math.floor((sec["start_wb"] - phase_b) / 4.0)
        local_b = max(0, bi - sec_start_bar)
        motif_seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(str(sec.get("motif_group_id") or "")))

        if role in ("chorus", "final_chorus", "solo_break") and med_peak:
            blk_kind = (motif_seed + local_b) % 5
        else:
            blk_kind = 4  # Intro / Verse / Pre-Chorus / Interlude / Outro -> Real ONNX Cue Contour!

        if blk_kind == 0:
            # Critical_Star Split-Hand 4-3 LN/Rice Wall (beats 1-3 crisp 0.25b LNs, beat 4 crisp Rice)
            l_pool = left_list + ([center] if center_lane is not None and not flip else [])
            r_pool = ([center] if center_lane is not None and flip else []) + right_list
            if not high_peak:
                l_pool = l_pool[: max(2, len(l_pool) - 1)]
                r_pool = r_pool[-max(2, len(r_pool) - 1) :]
            elif len(l_pool) > 4:
                off = (bi // 2) % len(l_pool)
                l_pool = [l_pool[(off + j) % len(l_pool)] for j in range(4)]
            if high_peak and len(r_pool) > 4:
                off = (bi // 2) % len(r_pool)
                r_pool = [r_pool[(off + j) % len(r_pool)] for j in range(4)]

            for q in range(b0, b1, 6):
                if q < 0:
                    continue
                q_step = ((q - b0) // 6) % 2
                blk = l_pool if (q_step == 0) ^ flip else r_pool
                dur_w = min_hold_t24 if ((q - b0) < 72) else 0
                for l in blk:
                    schedule[q].append((l, dur_w))
        elif blk_kind == 1:
            # Critical_Star Interleaved Chordstream
            if keys == 7:
                ch_a, ch_b = ([0, 1, 3, 5], [2, 4, 6]) if (local_b % 2 == 0) else ([0, 2, 4, 6], [1, 3, 5])
            else:
                ch_a = [l for l in range(keys) if l % 2 == 0]
                ch_b = [l for l in range(keys) if l % 2 == 1]
            if not high_peak:
                ch_a, ch_b = ch_a[:2], ch_b[:2]
            elif keys >= 9:
                ch_a, ch_b = ch_a[:4], ch_b[:4]
            for q in range(b0, b1, 6):
                if q < 0:
                    continue
                q_step = ((q - b0) // 6) % 2
                blk = [mir(x) for x in (ch_a if q_step == 0 else ch_b)]
                is_db = ((q - b0) % 24 == 0)
                for idx_l, l in enumerate(blk):
                    dur_w = min_hold_t24 if ((is_db or q_step == 0) and (idx_l < 2 or is_db) and (q - b0) < 84) else 0
                    schedule[q].append((l, dur_w))
        elif blk_kind == 2:
            # Blocko - BUZZ CUTZ Full-Width 1/8 Diagonal LN Wave
            twin_active = (role == "final_chorus") and high_peak
            step_wave = 3 if high_peak else 6
            for q in range(b0, b1, step_wave):
                if q < 0:
                    continue
                dur_w = min_hold_t24 if ((q - b0) < 84) else 0
                schedule[q].append((buzz_pos, dur_w))
                if twin_active:
                    schedule[q].append(((buzz_pos + max(3, keys // 2)) % keys, dur_w))
                if ((q - b0) % 12 == 0) and role in ("chorus", "final_chorus", "solo_break"):
                    schedule[q].append((keys - 1 - buzz_pos if keys - 1 - buzz_pos != buzz_pos else center, 0))
                    if ((q - b0) % 24 == 0) and high_peak:
                        schedule[q].append((0 if buzz_pos >= center else keys - 1, min_hold_t24 if (q - b0) < 72 else 0))
                buzz_pos += buzz_dir
                if buzz_pos > keys - 1:
                    buzz_dir = -1
                    buzz_pos = max(0, keys - 2)
                elif buzz_pos < 0:
                    buzz_dir = 1
                    buzz_pos = min(keys - 1, 1)
        elif blk_kind == 3:
            # tyrcs Cyclic Difference-Set Interlocking LN Weave
            for step_i, q in enumerate(range(b0, b1, 6)):
                if q < 0:
                    continue
                trip = [mir((step_i + d) % keys) for d in cyc_offsets]
                if not high_peak:
                    trip = trip[:2]
                for idx_t, l in enumerate(trip):
                    raw_d = 12 if (idx_t == 0 and (q - b0) < 84) else min_hold_t24
                    if (q - b0) >= 90:
                        raw_d = 0
                    schedule[q].append((l, raw_d))
                if ((q - b0) % 12 == 0) and high_peak:
                    extra_l = mir((trip[-1] + 2) % keys)
                    schedule[q].append((extra_l, 0))
        else:
            # Block 4: Real ONNX Piano/Vocal Hero Contour + Drum Anchors (per-beat exclusive subdivision lock!)
            bar_tks = [tk for tk in raw_by_bar.get(bi, ()) if tk >= 0]
            by_beat: dict[int, list[int]] = defaultdict(list)
            for tk in bar_tks:
                by_beat[tk // 24].append(tk)

            snapped: dict[int, dict] = {}
            mel_voices = {"piano", "guitar", "other", "vocals", "mix"}
            for b_num in sorted(by_beat):
                tk_list = by_beat[b_num]
                beat_cues = [cues[tk] for tk in tk_list]
                grid: tuple[int, ...] = (0, 6, 12, 18)
                mel_18 = sum(
                    1 for info in beat_cues
                    if (info["voices"] & mel_voices) and info["max_strength"] >= 0.72
                    and min(abs((info["tick"] % 24) - r) for r in (3, 9, 15, 21)) <= 1
                )
                piano_18 = sum(
                    1 for info in beat_cues
                    if info["piano_strength"] >= 0.58
                    and min(abs((info["tick"] % 24) - r) for r in (3, 9, 15, 21)) <= 1
                )
                if role in ("chorus", "final_chorus", "solo_break") and (
                    ((b_num % 8) in (6, 7) and mel_18 >= 2) or ((b_num % 4) == 3 and piano_18 >= 2)
                ):
                    grid = (0, 3, 6, 9, 12, 15, 18, 21)
                elif role in ("pre_chorus", "chorus", "final_chorus", "solo_break") and (b_num % 8) == 3:
                    mel_6 = sum(
                        1 for info in beat_cues
                        if (info["voices"] & mel_voices) and info["max_strength"] >= 0.72
                        and min(abs((info["tick"] % 24) - r) for r in (4, 8, 16, 20)) <= 1
                    )
                    if mel_6 >= 2:
                        grid = (0, 4, 8, 12, 16, 20)

                for tk in tk_list:
                    stk = b_num * 24 + min(grid, key=lambda r: abs(r - (tk % 24)))
                    src = cues[tk]
                    if stk not in snapped:
                        snapped[stk] = {
                            **src, "tick": stk, "voices": set(src["voices"]),
                            "piano_notes": list(src.get("piano_notes") or ()),
                            "vocal_notes": list(src.get("vocal_notes") or ()),
                        }
                    else:
                        dst = snapped[stk]
                        dst["voices"].update(src["voices"])
                        dst["max_strength"] = max(dst["max_strength"], src["max_strength"])
                        dst["vocal_strength"] = max(dst["vocal_strength"], src["vocal_strength"])
                        dst["drum_strength"] = max(dst["drum_strength"], src["drum_strength"])
                        dst["piano_strength"] = max(dst["piano_strength"], src["piano_strength"])
                        dst["piano_notes"].extend(src.get("piano_notes") or ())
                        dst["vocal_notes"].extend(src.get("vocal_notes") or ())
                        dst["recovered"] = bool(dst.get("recovered") or src.get("recovered"))

            for t24 in sorted(snapped):
                info = snapped[t24]
                rem = t24 % 24
                is_fast = rem not in (0, 6, 12, 18)
                is_beat = (rem == 0)
                is_half = rem in (0, 12)
                if is_fast and role in ("quiet_intro", "outro", "interlude", "verse"):
                    continue

                p_notes = info["piano_notes"]
                v_notes = info["vocal_notes"]
                lead = p_notes or v_notes
                if lead:
                    top_p = max(p for p, _, _ in lead)
                    max_d_b = max(d for _, d, _ in lead)
                    dp = top_p - last_piano_pitch
                    if dp >= 2.5:
                        last_piano_lane = min(keys - 1, last_piano_lane + (2 if dp >= 7 else 1))
                    elif dp <= -2.5:
                        last_piano_lane = max(0, last_piano_lane - (2 if dp <= -7 else 1))
                    else:
                        last_piano_lane = (last_piano_lane + (1 if not flip else -1)) % keys
                    last_piano_pitch = top_p
                else:
                    max_d_b = 0.0
                    last_piano_lane = (last_piano_lane + (1 if not flip else -1)) % keys

                raw_d = (
                    24 if (max_d_b >= 1.10 and is_beat and not is_fast) else
                    18 if (max_d_b >= 0.90 and not is_fast) else
                    12 if (max_d_b >= 0.55 and not is_fast) else
                    min_hold_t24 if (max_d_b >= 0.34 and not is_fast) else 0
                )

                if role in ("quiet_intro", "outro"):
                    if not (is_half or info["vocal_strength"] >= 0.42 or info["piano_strength"] >= 0.42 or info.get("recovered")):
                        continue
                    schedule[t24].append((last_piano_lane, 18 if (is_beat and max_d_b >= 0.7) else 0))
                elif role == "verse":
                    schedule[t24].append((last_piano_lane, raw_d if is_beat else 0))
                    if is_beat and info["drum_strength"] >= 0.55:
                        schedule[t24].append((mir(outer_l := 0) if last_piano_lane >= center else mir(keys - 1), 0))
                elif role == "pre_chorus":
                    schedule[t24].append((last_piano_lane, raw_d))
                    if is_half or info["drum_strength"] >= 0.52:
                        opp = (keys - 1 - last_piano_lane) if (keys - 1 - last_piano_lane) != last_piano_lane else (last_piano_lane + 2) % keys
                        schedule[t24].append((opp, 0))
                        if is_beat and high_peak:
                            schedule[t24].append((center, 0))
                else:
                    # Chorus/Solo Piano Hero bar (mirrors v5 Bar 2-4 / 16 contour + drum anchors)
                    schedule[t24].append((last_piano_lane, raw_d))
                    if not is_fast:
                        par_idx += 1
                        opp = (last_piano_lane + max(2, keys // 2)) % keys
                        schedule[t24].append((opp, min_hold_t24 if is_beat else 0))
                        if (is_beat or info["drum_strength"] >= 0.55) and high_peak:
                            schedule[t24].append((0 if (par_idx % 2 == 0) else keys - 1, 0))
                        if (t24 - b0 == 0) and high_peak:
                            schedule[t24].append((center, 12))

    # Materialize scheduled events through one shared legality & hold-cap gate
    last_end_t24: dict[int, int] = {l: -1000 for l in range(keys)}
    last_start_t24: dict[int, int] = {l: -1000 for l in range(keys)}
    lane_hits: dict[int, int] = {l: 0 for l in range(keys)}
    active_holds: list[tuple[int, int, int]] = []
    notes_raw: list[tuple[int, int, int]] = []

    def cap_hold_end(sq: int, desired_t24: int) -> int:
        if desired_t24 < min_hold_t24:
            return sq
        end_t = sq + desired_t24
        for b in sorted_bounds:
            if b > sq and end_t >= b - min_gap_t24:
                end_t = min(end_t, b - min_gap_t24)
                break
        if end_t - sq < min_hold_t24:
            return sq
        return end_t

    for t24 in sorted(schedule):
        sec = section_for_t24(t24)
        role = sec["role"]
        reqs = schedule[t24]
        active_holds = [(l, s, e) for (l, s, e) in active_holds if e > t24]
        cur_step_lanes: set[int] = set()
        max_h_cap = 2 if role in ("quiet_intro", "outro") else (3 if role == "verse" else min(keys - 1, hand_width + 2))

        def cur_act() -> set[int]:
            return {l for l, _, _ in active_holds} | cur_step_lanes

        def is_legal(l: int) -> bool:
            if l in cur_act():
                return False
            if last_start_t24[l] > t24 - min_ioi_t24:
                return False
            if last_end_t24[l] > t24 - min_gap_t24:
                return False
            na = cur_act() | {l}
            if len(na) > max(4, keys - 1):
                return False
            if len(na & left_set) > hand_width or len(na & right_set) > hand_width:
                return False
            return True

        lh_tot = sum(lane_hits[x] for x in left_set)
        rh_tot = sum(lane_hits[x] for x in right_set)
        heavy_l = lh_tot > rh_tot + 8
        heavy_r = rh_tot > lh_tot + 8

        for pref_lane, dur_t24 in reqs:
            def score_cand(x: int) -> tuple[float, int, int]:
                dist = abs(x - pref_lane)
                # Tiny tie-break only so geometric blocks NEVER scramble!
                tie = 0.15 if ((heavy_l and x in left_set) or (heavy_r and x in right_set)) else 0.0
                return (dist + tie, lane_hits[x], x)

            chosen = next((c for c in sorted(range(keys), key=score_cand) if is_legal(c)), None)
            if chosen is None:
                continue

            want_h = (dur_t24 >= min_hold_t24) and (len(active_holds) < max_h_cap)
            eq = cap_hold_end(t24, dur_t24) if want_h else t24
            notes_raw.append((chosen, t24, eq))
            cur_step_lanes.add(chosen)
            last_start_t24[chosen] = t24
            last_end_t24[chosen] = max(last_end_t24[chosen], eq)
            lane_hits[chosen] += 1
            if eq > t24:
                active_holds.append((chosen, t24, eq))

    out: list[Note] = []
    for lane, sq, eq in notes_raw:
        s_ms = _snap_ms_to_export_tick(offset_ms + sq * (work_beat_ms / 24.0), offset_ms=offset_ms, export_tick_ms=export_tick_ms)
        if eq > sq:
            e_ms = _snap_ms_to_export_tick(offset_ms + eq * (work_beat_ms / 24.0), offset_ms=offset_ms, export_tick_ms=export_tick_ms)
            if e_ms - s_ms < 90:
                e_ms = s_ms
        else:
            e_ms = s_ms
        out.append(Note(start=s_ms, end=e_ms, lane=lane))
    out = sorted(out, key=lambda n: (n.start, n.lane))
    return out, {"notes_count": len(out)}


def compose_full_song_from_analysis(
    analysis: dict,
    *,
    keys: int = 7,
    bpm: float,
    offset_ms: float,
    division: int = 12,
    target_difficulty: float | None = None,
    style: str = "auto",
    seed: int = 42,
    audio_shift_ms: float = 0.0,
) -> tuple[list[Note], dict]:
    """Generate a complete, structurally coherent 6-10K chart directly from audio analysis."""
    del seed  # deterministic choreography
    if style not in _STYLES:
        raise ValueError("构型风格必须为 auto、legato_release 或 ranked_peak")
    if not isinstance(analysis, dict) or not (analysis.get("candidates") or analysis.get("timing_attacks")):
        raise ValueError("音频分析缺少可用候选事件")
    _hand_partition(keys)

    work_bpm, work_beat_ms, work_mult, export_tick_ms, phase_b = _resolve_clock_and_phase(
        analysis, bpm=float(bpm), offset_ms=float(offset_ms), division=int(division), audio_shift_ms=float(audio_shift_ms),
    )
    sections, first_wb, last_wb = _classify_full_song_sections(
        analysis, offset_ms=float(offset_ms), work_beat_ms=work_beat_ms, phase_b=phase_b, audio_shift_ms=float(audio_shift_ms),
    )

    if style == "auto":
        total_dur_s = max(1.0, _safe_float(analysis.get("duration"), (last_wb - first_wb) * work_beat_ms / 1000.0))
        mel_drum_cnt = sum(
            1 for c in analysis.get("candidates", ())
            if (
                (str(c.get("voice") or "") in ("piano", "guitar", "drums") and _safe_float(c.get("strength"), 0.0) >= 0.45)
                or (str(c.get("voice") or "") == "mix" and _safe_float(c.get("strength"), 0.0) >= 0.52)
            )
        )
        if target_difficulty is not None:
            style_used = "ranked_peak" if target_difficulty >= 5.6 else "legato_release"
        elif work_bpm >= 145.0 and (mel_drum_cnt / total_dur_s) >= 8.0:
            style_used = "ranked_peak"
        else:
            style_used = "legato_release"
    else:
        style_used = style

    grid_div = 24 if style_used == "ranked_peak" else 4
    cues, recovered_bars, raw_pickup_ticks, phrase_break_ticks = _extract_full_song_cues(
        analysis,
        sections,
        offset_ms=float(offset_ms),
        work_beat_ms=work_beat_ms,
        phase_b=phase_b,
        audio_shift_ms=float(audio_shift_ms),
        grid_div=grid_div,
    )

    if style_used == "ranked_peak":
        notes, comp_meta = _compose_ranked_peak_full(
            cues=cues,
            sections=sections,
            pickup_ticks=raw_pickup_ticks,
            keys=keys,
            offset_ms=float(offset_ms),
            work_beat_ms=work_beat_ms,
            export_tick_ms=export_tick_ms,
            phase_b=phase_b,
            target_difficulty=target_difficulty,
        )
    else:
        notes, comp_meta = _compose_legato_release_full(
            cues=cues,
            sections=sections,
            pickup_ticks=raw_pickup_ticks,
            phrase_break_ticks=phrase_break_ticks,
            keys=keys,
            offset_ms=float(offset_ms),
            work_beat_ms=work_beat_ms,
            export_tick_ms=export_tick_ms,
            phase_b=phase_b,
            target_difficulty=target_difficulty,
        )

    if not validate(notes, keys)["valid"]:
        raise RuntimeError("构型作曲未能通过基础结构校验")

    metrics = _compute_composition_metrics(
        notes, keys=keys, work_beat_ms=work_beat_ms, sections=sections,
    )
    sfx_cutoff_ms = float(sections[0].get("sfx_cutoff_ms") or 0.0) if sections else 0.0
    raw_strong_bars: dict[int, int] = defaultdict(int)
    for c in (analysis.get("candidates") or []):
        start_ms = _safe_float(c.get("start"), 0.0) - float(audio_shift_ms)
        if sfx_cutoff_ms > 0.0 and start_ms < sfx_cutoff_ms:
            continue
        if _safe_float(c.get("strength"), 0.0) >= 0.35:
            wb = (start_ms - float(offset_ms)) / work_beat_ms
            b_idx = math.floor((wb - phase_b) / 4.0)
            raw_strong_bars[b_idx] += 1
    placed_bars: set[int] = set()
    for n in notes:
        wb = (n.start - float(offset_ms)) / work_beat_ms
        placed_bars.add(math.floor((wb - phase_b) / 4.0))
    first_wb = sections[0]["start_wb"]
    last_wb = sections[-1]["end_wb"]
    b_lo = max(0, math.floor((first_wb - phase_b) / 4.0))
    b_hi = math.ceil((last_wb - phase_b) / 4.0)
    actual_dropouts = sum(1 for b in range(b_lo, b_hi) if raw_strong_bars.get(b, 0) >= 2 and b not in placed_bars)

    kiai_ranges = [
        {"start_ms": s["start_ms"], "end_ms": s["end_ms"], "role": s["role"]}
        for s in sections
        if s["role"] in ("chorus", "final_chorus", "solo_break", "coda_chorus")
    ]
    linked_groups = sorted({s["motif_group_id"] for s in sections if s["role"] in ("chorus", "final_chorus", "coda_chorus")})

    report = {
        "algorithm": "sculptural_composer_v1",
        "style_used": style_used,
        "keys": keys,
        "bpm": float(bpm),
        "offset_ms": float(offset_ms),
        "division": int(division),
        "work_bpm": work_bpm,
        "work_multiplier": work_mult,
        "harmonic_phase_beat": phase_b,
        "watchdog_recovered_bars": recovered_bars,
        "audible_bar_dropout_count": actual_dropouts,
        "pickup_bar_count": len({tk // (grid_div * 4) for tk in raw_pickup_ticks}),
        "chorus_motif_links": len(linked_groups),
        "legato_archetype": comp_meta.get("legato_archetype"),
        "idiom_counts": comp_meta.get("idiom_counts"),
        "section_styles": dict(sorted(Counter(
            str(s.get("section_style") or "default") for s in sections
        ).items())),
        "kiai_ranges": kiai_ranges,
        **metrics,
    }
    return notes, report

