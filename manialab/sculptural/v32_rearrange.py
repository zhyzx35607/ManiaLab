"""Pure-V32 neural-timing-preserving 6-10K sculptural lane/hold rearrangement."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import math

from ..domain import Note, validate
from .analysis import (
    _build_stem_evidence_index,
    _build_v32_sections,
    _choose_bar_idiom,
    _compute_sustain_score,
    _non_chorus_lane_prefs,
)
from .common import (
    _FALLBACK_RINGS,
    _bold_shape_lanes,
    _extract_redlines,
    _hand_partition,
    _mapper_choreo_profile,
    _pick_bold_chorus_shape,
    _safe_float,
    _target_chorus_chord_size,
    _work_beat_for_raw,
)
from .metrics import _compute_composition_metrics
from .tourney_release import _rearrange_tourney_release

def rearrange_v32_notes_sculptural(
    notes: list[Note],
    *,
    keys: int,
    model_keys: int | None = None,
    bpm: float,
    offset_ms: float,
    division: int = 12,
    style: str = "legato_release",
    timing_points=(),
    structure_report: dict | None = None,
    preserve_fln: bool = False,
    target_ln_ratio: float | None = None,
    analysis: dict | None = None,
    audio_shift_ms: float = 0.0,
    mapper_style: str = "auto",
) -> tuple[list[Note], dict]:
    """Keep V32's neural hit timings and chord thickness; re-choreograph 6-10K lanes musically.

    When ``analysis`` includes real stem candidates, section choreography and
    LN sustain selection follow actual vocal/piano/guitar/bass/drum evidence.
    ``target_ln_ratio`` acts as a soft sustain-threshold bias (never a rigid
    exact-percentage quota), while ``0.0`` produces clean rice when
    ``preserve_fln`` is False.
    """
    grid_div = max(1, int(division)) if isinstance(division, int) and division > 0 else 12
    import bisect

    if style not in ("legato_release", "ranked_peak", "tourney_release"):
        raise ValueError("V32 构型重排风格必须为 legato_release、ranked_peak 或 tourney_release")
    if style == "tourney_release":
        return _rearrange_tourney_release(
            notes,
            keys=keys,
            model_keys=model_keys,
            bpm=bpm,
            offset_ms=offset_ms,
            division=division,
            timing_points=timing_points,
            structure_report=structure_report,
            preserve_fln=preserve_fln,
            target_ln_ratio=target_ln_ratio,
            analysis=analysis,
            audio_shift_ms=audio_shift_ms,
            mapper_style=mapper_style,
        )
    clamped_ln_target: float | None = None
    if target_ln_ratio is not None:
        val_r = float(target_ln_ratio)
        if not math.isfinite(val_r):
            raise ValueError("target_ln_ratio 必须是有限数字")
        clamped_ln_target = max(0.0, min(0.85, val_r))
    left_set, right_set, center_lane = _hand_partition(keys)
    left_list = sorted(left_set)
    right_list = sorted(right_set)
    center = center_lane if center_lane is not None else keys // 2
    hand_width = len(left_set)
    src_keys = int(model_keys) if model_keys is not None and int(model_keys) >= 2 else max(
        keys, max((n.lane for n in notes), default=0) + 1,
    )
    if not notes:
        return [], {
            "algorithm": "v32_sculptural_rearrange_v1",
            "style_used": style,
            "keys": keys,
            "objects": 0,
            "objects_before": 0,
            "v32_timestamps": 0,
            "output_timestamps": 0,
            "v32_timestamp_preserved_pct": 100.0,
        }

    redlines = _extract_redlines(timing_points, fallback_bpm=bpm, fallback_offset_ms=offset_ms)
    primary_off, primary_raw_beat = redlines[0]
    primary_work_beat, work_mult = _work_beat_for_raw(primary_raw_beat)

    def local_clock(t_ms: int) -> tuple[float, float]:
        chosen_off, chosen_beat = redlines[0]
        for off, bms in redlines:
            if off <= t_ms + 1e-6:
                chosen_off, chosen_beat = off, bms
            else:
                break
        wbeat, _ = _work_beat_for_raw(chosen_beat)
        return chosen_off, wbeat

    # Preserve V32's crisp elastic short LNs & breathable gaps when the mother chart
    # already sits near the requested LN ratio; fall back to Pass-2 sculpting only when
    # converting a tap-heavy chart or when the user pushes the slider far from mother LN%.
    mother_ln_ratio = sum(1 for n in notes if n.hold) / max(1, len(notes))
    mapper_profile = _mapper_choreo_profile(mapper_style)
    preserve_mother_elasticity = (
        (not preserve_fln)
        and style == "legato_release"
        and mother_ln_ratio >= 0.25
        and (clamped_ln_target is None or abs(mother_ln_ratio - clamped_ln_target) <= 0.18)
    )

    events_at: dict[int, list[Note]] = defaultdict(list)
    for note in sorted(notes, key=lambda n: (n.start, n.lane, n.end)):
        if note.start >= 0:
            events_at[int(note.start)].append(note)
    event_times = sorted(events_at)
    if not event_times:
        return [], {
            "algorithm": "v32_sculptural_rearrange_v1",
            "choreography_version": "v2_bold_multikey",
            "style_used": style,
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
    ev_cues, phrase_breaks_ms, pickup_times_ms, archetype = _build_stem_evidence_index(
        analysis, event_times, local_clock=local_clock, audio_shift_ms=audio_shift_ms,
    )
    has_real_stems = bool(ev_cues)
    sec_bounds = sorted({s["start_ms"] for s in sections} | {s["end_ms"] for s in sections} | set(phrase_breaks_ms))

    def section_index_at(t_ms: int) -> int:
        for idx_s, sec in enumerate(sections):
            if sec["start_ms"] <= t_ms < sec["end_ms"]:
                return idx_s
        return len(sections) - 1

    def section_at(t_ms: int) -> dict:
        return sections[section_index_at(t_ms)]

    # Pure-V32 FinalC3 climax lift: restore thickness & hold presence if the final
    # chorus weakened relative to the preceding chorus (zero deep6 dependency!).
    final_chorus_lifted_notes = 0
    chorus_secs = [s for s in sections if s["role"] in ("chorus", "final_chorus", "coda_chorus")]
    final_secs = [s for s in sections if s["role"] == "final_chorus"]
    if len(chorus_secs) >= 2 and final_secs:
        ref_sec = next((s for s in reversed(chorus_secs) if s["start_ms"] < final_secs[0]["start_ms"]), None)
        fc_sec = final_secs[0]
        if ref_sec is not None:
            ref_slot_info: dict[int, tuple[int, int]] = {}
            ref_s0, ref_s1 = ref_sec["start_ms"], ref_sec["end_ms"]
            for t_r in event_times:
                if ref_s0 <= t_r < ref_s1:
                    _, wb_r = local_clock(t_r)
                    rel_step = round((t_r - ref_s0) / (wb_r * 0.25))
                    grp_r = events_at[t_r]
                    max_d_r = max((n.end - n.start for n in grp_r if n.hold), default=0)
                    prev_len, prev_dur = ref_slot_info.get(rel_step, (0, 0))
                    ref_slot_info[rel_step] = (max(prev_len, min(4, len(grp_r))), max(prev_dur, max_d_r))
            fc_s0, fc_s1 = fc_sec["start_ms"], fc_sec["end_ms"]
            for t_f in event_times:
                if not (fc_s0 <= t_f < fc_s1):
                    continue
                _, wb_f = local_clock(t_f)
                rel_step = round((t_f - fc_s0) / (wb_f * 0.25))
                ref_len, ref_dur = ref_slot_info.get(
                    rel_step,
                    ref_slot_info.get(rel_step - 1, ref_slot_info.get(rel_step + 1, (0, 0))),
                )
                grp_f = events_at[t_f]
                if ref_len > len(grp_f):
                    inherit_dur = max((n.end - n.start for n in grp_f if n.hold), default=ref_dur)
                    while len(grp_f) < min(4, ref_len):
                        d_add = inherit_dur if (inherit_dur >= round(0.48 * wb_f) and len(grp_f) == 1) else 0
                        grp_f.append(Note(start=t_f, end=t_f + d_add, lane=len(grp_f) % keys, raw=""))
                        final_chorus_lifted_notes += 1

    # Pre-group section-agnostic bar idiom memory for 2-bar mirror call-and-response.
    bar_flip_cache: dict[int, bool] = {}
    bar_idiom_cache: dict[int, str] = {}
    phrase_ev_counter: dict[int, int] = defaultdict(int)
    idiom_counts: Counter[str] = Counter()
    bold_shape_counts: Counter[str] = Counter()
    motif_memory: dict[tuple[str, int], str] = {}
    prev_idiom: str | None = None
    prev2_idiom: str | None = None
    prev_bold: str | None = None
    prev2_bold: str | None = None
    chorus_pair_shapes: dict[int, str] = {}
    multikey_chord_expansions = 0

    max_per_hand = {6: 3, 7: 3, 8: 4, 9: 4, 10: 5}[keys]
    max_total_active = {6: 5, 7: 6, 8: 7, 9: 8, 10: 10}[keys]
    max_holds_chorus = {6: 4, 7: 4, 8: 5, 9: 6, 10: 7}[keys]
    seam_l = (keys // 2) - 1
    seam_r = keys // 2
    outer_l, outer_r = 0, keys - 1
    inner_l, inner_r = max(0, center - 1), min(keys - 1, center + 1)
    cyc_offsets = {
        6: (0, 2, 4),
        7: (0, 3, 5),
        8: (0, 3, 6),
        9: (0, 3, 6),
        10: (0, 3, 6),
    }[keys]

    def mirror(lane: int, flip: bool) -> int:
        return (keys - 1 - lane) if flip else lane

    def sec_cap_for(start_ms: int) -> int:
        sec_cap = event_times[-1]
        for b_ms in sec_bounds:
            if b_ms > start_ms + 15:
                sec_cap = min(sec_cap, b_ms)
                break
        return sec_cap

    def _grid_error(t_ms: int) -> float:
        chosen_off, chosen_raw = redlines[0]
        for off, bms in redlines:
            if off <= t_ms + 1e-6:
                chosen_off, chosen_raw = off, bms
            else:
                break
        tick = chosen_raw / float(grid_div)
        return abs((t_ms - chosen_off + tick / 2.0) % tick - tick / 2.0)

    def _snap_to_local_grid(t_ms: int, *, min_ms: int, max_ms: int, fallback: int) -> int:
        if max_ms < min_ms:
            return fallback
        chosen_off, chosen_raw = redlines[0]
        for off, bms in redlines:
            if off <= t_ms + 1e-6:
                chosen_off, chosen_raw = off, bms
            else:
                break
        tick = chosen_raw / float(grid_div)
        base_k = round((t_ms - chosen_off) / tick)
        for delta in (0, -1, 1, -2, 2, -3, 3):
            cand = round(chosen_off + (base_k + delta) * tick)
            if min_ms <= cand <= max_ms and _grid_error(cand) <= 0.501:
                return cand
        return fallback

    def breathe_elastic_end(
        start_ms: int,
        raw_dur_ms: int,
        work_beat_ms: float,
        *,
        role: str,
        shape: str,
        is_first_in_chord: bool,
        slot_mod_4: int,
    ) -> int:
        """Preserve V32's crisp 0.25b-0.5b elastic snaps & airy 1b-2.5b anchors strictly on-grid."""
        if raw_dur_ms < 90:
            return start_ms
        sec_cap = sec_cap_for(start_ms)
        raw_dur_b = raw_dur_ms / work_beat_ms
        if raw_dur_b < 0.48:
            raw_end = start_ms + raw_dur_ms
            if raw_end <= sec_cap and _grid_error(raw_end) <= 0.501:
                return raw_end
            snapped = round(raw_dur_b * 4.0) * (work_beat_ms * 0.25)
            return _snap_to_local_grid(
                round(start_ms + snapped),
                min_ms=start_ms + 90,
                max_ms=sec_cap,
                fallback=start_ms,
            )
        if role in ("quiet_intro", "outro", "verse", "pre_chorus"):
            cap_b = 2.0
        elif role == "interlude":
            cap_b = 2.5
        elif shape == "release_gate_anchors":
            cap_b = 2.0 if (is_first_in_chord and raw_dur_b >= 1.5) else 1.0
        elif shape in ("full_stair_up", "full_stair_down"):
            cap_b = 1.0 if raw_dur_b < 1.8 else 2.0
        elif role == "final_chorus" and is_first_in_chord:
            cap_b = 3.0 if raw_dur_b >= 2.0 else 2.0
        else:
            cap_b = 2.5 if (raw_dur_b >= 2.0 and is_first_in_chord) else 2.0
        desired_b = min(raw_dur_b, cap_b)
        if shape == "release_gate_anchors" and slot_mod_4 == 0 and raw_dur_b >= 0.75:
            desired_b = 1.0 if raw_dur_b < 1.6 else 2.0
        lo = start_ms + max(92, round(max(0.25, desired_b - 0.35) * work_beat_ms))
        hi = min(sec_cap, start_ms + round((cap_b + 0.25) * work_beat_ms))
        desired_end = min(sec_cap, start_ms + round(desired_b * work_beat_ms))
        if lo <= hi:
            i0 = bisect.bisect_left(event_times, lo)
            i1 = bisect.bisect_right(event_times, hi)
            if i0 < i1:
                candidates = [t for t in event_times[i0:i1] if _grid_error(t) <= 0.501]
                if candidates:
                    return min(candidates, key=lambda t: (abs(t - desired_end), -t))
        return _snap_to_local_grid(
            desired_end,
            min_ms=start_ms + 90,
            max_ms=sec_cap,
            fallback=start_ms,
        )

    def snap_release_on_hit(start_ms: int, raw_end_ms: int, work_beat_ms: float, *, max_beats: float, allow_extend: bool) -> int:
        min_hold_ms = max(92, round((0.25 if style == "ranked_peak" else 0.45) * work_beat_ms))
        if raw_end_ms <= start_ms:
            return start_ms
        if preserve_fln:
            return raw_end_ms if (raw_end_ms - start_ms) >= 90 else start_ms
        sec_cap = sec_cap_for(start_ms)
        cap_ms = min(sec_cap, start_ms + round(max_beats * work_beat_ms))
        desired_ms = min(max(raw_end_ms, start_ms + min_hold_ms) if allow_extend else raw_end_ms, cap_ms)
        if desired_ms - start_ms < min_hold_ms:
            return start_ms
        lo = start_ms + min_hold_ms
        hi = cap_ms
        i0 = bisect.bisect_left(event_times, lo)
        i1 = bisect.bisect_right(event_times, hi)
        if i0 < i1:
            candidates = event_times[i0:i1]
            return min(candidates, key=lambda t: (abs(t - desired_ms), -t))
        if style == "ranked_peak" and (raw_end_ms - start_ms) >= 92 and raw_end_ms <= sec_cap:
            return raw_end_ms
        return start_ms

    active_holds: list[tuple[int, int, int]] = []
    last_start_ms: dict[int, int] = {l: -100_000 for l in range(keys)}
    last_end_ms: dict[int, int] = {l: -100_000 for l in range(keys)}
    lane_hits: dict[int, int] = {l: 0 for l in range(keys)}
    out: list[Note] = []

    buzz_pos = 0
    buzz_dir = 1
    mel_cursor = center
    prev_norm_pos = 0.5
    bar_cues_cache: dict[int, list[dict]] = defaultdict(list)
    for t_ms in event_times:
        off_l, wb_l = local_clock(t_ms)
        b_idx = math.floor((t_ms - off_l) / (wb_l * 4.0))
        if t_ms in ev_cues:
            bar_cues_cache[b_idx].append(ev_cues[t_ms])
        else:
            grp = events_at[t_ms]
            bar_cues_cache[b_idx].append({
                "voices": {"vocals"} if any(n.hold for n in grp) else {"drums"},
                "bass_dur_wb": max(((n.end - n.start) / wb_l for n in grp if n.hold), default=0.0),
                "guitar_dur_wb": 0.0,
                "piano_dur_wb": max(((n.end - n.start) / wb_l for n in grp if n.hold), default=0.0),
                "piano_notes": [],
            })

    for ev_idx, t_ms in enumerate(event_times):
        grp = events_at[t_ms]
        off_l, wb_l = local_clock(t_ms)
        sec_i = section_index_at(t_ms)
        sec = sections[sec_i]
        role = sec["role"]
        sec_style = str(sec.get("section_style") or "sculptural_release")
        next_is_chorus = (
            sec_i + 1 < len(sections)
            and sections[sec_i + 1]["role"] in ("chorus", "final_chorus", "coda_chorus")
        )
        is_ch = role in ("chorus", "final_chorus", "coda_chorus")
        is_climax = role == "final_chorus"
        bar_idx = math.floor((t_ms - off_l) / (wb_l * 4.0))
        sec_start_bar = math.floor((sec["start_ms"] - off_l) / (wb_l * 4.0))
        local_b = max(0, bar_idx - sec_start_bar)
        phrase_pair_idx = local_b // 2
        pair_bar = sec_start_bar + phrase_pair_idx * 2
        ev_in_phrase = phrase_ev_counter[pair_bar]
        phrase_ev_counter[pair_bar] += 1
        if bar_idx not in bar_flip_cache:
            if role == "verse":
                bar_flip_cache[bar_idx] = (local_b % 2 == 1)
            else:
                pair_flip = (phrase_pair_idx % 2 == 1)
                bar_flip_cache[bar_idx] = pair_flip if (local_b % 2 == 0) else (not pair_flip)
        flip = bar_flip_cache[bar_idx]

        if bar_idx not in bar_idiom_cache:
            if is_ch:
                mkey = (str(sec.get("motif_group_id") or ""), phrase_pair_idx % 4)
                pooled = bar_cues_cache.get(pair_bar, []) + bar_cues_cache.get(pair_bar + 1, [])
                if preserve_mother_elasticity or style == "legato_release":
                    if phrase_pair_idx in chorus_pair_shapes and sec.get("chorus_tier", 1) >= 2:
                        idiom = chorus_pair_shapes[phrase_pair_idx]
                    else:
                        idiom = _pick_bold_chorus_shape(
                            pooled or bar_cues_cache.get(bar_idx, []),
                            keys=keys,
                            pair_idx=phrase_pair_idx,
                            role=role,
                            prev_shape=prev_bold,
                            prev2_shape=prev2_bold,
                            used_counts=bold_shape_counts,
                            mapper_profile=mapper_profile,
                        )
                        if sec.get("chorus_tier", 1) == 1:
                            chorus_pair_shapes.setdefault(phrase_pair_idx, idiom)
                    bold_shape_counts[idiom] += 2
                    prev2_bold, prev_bold = prev_bold, idiom
                else:
                    idiom = _choose_bar_idiom(
                        pooled or bar_cues_cache.get(bar_idx, []),
                        keys=keys,
                        archetype=archetype,
                        role=role,
                        sec_style=sec_style,
                        prev_idiom=prev_idiom,
                        prev2_idiom=prev2_idiom,
                        motif_key=mkey,
                        motif_memory=motif_memory,
                        bar_idx=pair_bar,
                    )
                bar_idiom_cache[pair_bar] = idiom
                bar_idiom_cache[pair_bar + 1] = idiom
                idiom_counts[idiom] += 2
                prev2_idiom, prev_idiom = prev_idiom, idiom
            else:
                bar_idiom_cache[pair_bar] = sec_style
                bar_idiom_cache[pair_bar + 1] = sec_style
                idiom_counts[sec_style] += 2
        idiom = bar_idiom_cache[bar_idx]

        beat_pos = (t_ms - off_l) / wb_l
        local_slot = int(math.floor((beat_pos % 4.0) * 2.0)) % 8
        is_harmonic_db = abs((beat_pos % 4.0)) < 0.14 or abs((beat_pos % 4.0) - 4.0) < 0.14

        releasing_lanes = {l for (l, _s, e) in active_holds if e <= t_ms}
        active_holds = [(l, s, e) for (l, s, e) in active_holds if e > t_ms]

        min_ioi_ms = round(0.47 * wb_l)
        if preserve_mother_elasticity:
            min_gap_ms = max(75, round((0.44 if is_ch else 0.52) * wb_l))
        else:
            min_gap_ms = max(75, round(0.24 * wb_l)) if style == "ranked_peak" else max(75, round(0.32 * wb_l))

        # Preserve V32's exact chord thickness & hold intent while honoring hand ergonomics.
        v32_holds_raw = sorted((n.end - n.start for n in grp if n.hold), reverse=True)
        norm_pos = sum(n.lane / max(1, src_keys - 1) for n in grp) / len(grp)
        dp = norm_pos - prev_norm_pos
        if dp >= 0.12:
            mel_cursor = min(keys - 1, mel_cursor + 1)
        elif dp <= -0.12:
            mel_cursor = max(0, mel_cursor - 1)
        elif ev_idx % 2 == 1:
            mel_cursor = (mel_cursor + (1 if not flip else -1)) % keys
        prev_norm_pos = norm_pos

        if style == "ranked_peak":
            max_h_now = max_total_active
        elif preserve_mother_elasticity:
            max_h_now = (
                2 if role in ("quiet_intro", "outro", "verse", "pre_chorus", "interlude") else
                min(max_total_active, max_holds_chorus + (1 if is_climax else 0)) if keys >= 9 else
                (4 if (is_climax and len(grp) >= 3) else 3)
            )
        else:
            max_h_now = (
                2 if role in ("quiet_intro", "outro") else
                (2 if keys <= 7 else 3) if (role in ("verse", "interlude") and sec_style != "gentle_duo_hold") else
                (3 if keys <= 7 else 4) if role in ("verse", "interlude") else
                min(max_total_active, max_holds_chorus + 1) if is_climax else
                max(2, max_holds_chorus - 1) if sec_style == "hybrid_release" else
                max_holds_chorus
            )
        next_gap_ms = (event_times[ev_idx + 1] - t_ms) if (ev_idx + 1 < len(event_times)) else round(wb_l * 2.0)

        # Compute bold target chord thickness: caps 7K mid-bar glitches & unlocks true 8-10K full-finger gates!
        max_chord_now = _target_chorus_chord_size(
            len(grp),
            keys=keys,
            role=role,
            shape=idiom,
            slot=local_slot,
            is_harmonic_db=is_harmonic_db,
            mapper_profile=mapper_profile,
            work_beat_ms=wb_l,
            next_gap_ms=next_gap_ms,
        )
        if max_chord_now > len(grp):
            multikey_chord_expansions += max_chord_now - len(grp)

        # Build preferred lane sequence from sculptural idiom geometry.
        if style == "ranked_peak":
            block_kind = local_b % 4 if is_ch else 3
            if block_kind == 0:
                l_pool = left_list + ([center] if center_lane is not None and not flip else [])
                r_pool = ([center] if center_lane is not None and flip else []) + right_list
                pool = l_pool if (ev_idx % 2 == 0) ^ flip else r_pool
                pref_lanes = pool[:max_chord_now]
            elif block_kind == 1:
                pref_lanes = [mirror(l, flip) for l in range(keys) if l % 2 == (ev_idx % 2)][:max_chord_now]
            elif block_kind == 2:
                pref_lanes = [buzz_pos]
                if max_chord_now >= 2:
                    pref_lanes.append((buzz_pos + max(2, keys // 2)) % keys)
                if max_chord_now >= 3:
                    pref_lanes.append(keys - 1 - buzz_pos if keys - 1 - buzz_pos != buzz_pos else center)
                buzz_pos += buzz_dir
                if buzz_pos >= keys - 1:
                    buzz_dir = -1
                    buzz_pos = keys - 1
                elif buzz_pos <= 0:
                    buzz_dir = 1
                    buzz_pos = 0
            else:
                trip = [mirror((ev_idx + d) % keys, flip) for d in cyc_offsets]
                pref_lanes = trip[:max_chord_now]
        else:
            if not is_ch:
                sec_prog = max(
                    0.0,
                    min(1.0, (t_ms - sec["start_ms"]) / max(1.0, sec["end_ms"] - sec["start_ms"])),
                )
                if role == "outro":
                    # Smooth fading wave converging cleanly inward without snapping repeatedly to L3.
                    max_span = max(1, keys // 2)
                    span = max(1, round((1.0 - sec_prog * 0.65) * max_span))
                    side = -1 if (ev_idx % 2 == 0) ^ flip else 1
                    lead = max(0, min(keys - 1, center + side * span))
                    opp = max(0, min(keys - 1, keys - 1 - lead))
                    pref_lanes = [lead, opp]
                elif role == "pre_chorus" or (next_is_chorus and sec_prog >= 0.45):
                    # Earlier PreC2 widening outward toward the upcoming chorus drop.
                    eff_prog = sec_prog if role == "pre_chorus" else max(0.0, (sec_prog - 0.45) / 0.55)
                    max_spread = max(1, keys // 2)
                    spread = max(1, min(max_spread, 1 + int(round(eff_prog * max_spread))))
                    lw, rw = max(0, center - spread), min(keys - 1, center + spread)
                    pref_lanes = [lw, rw] if (ev_idx % 2 == 0) ^ flip else [rw, lw]
                else:
                    pref_lanes = _non_chorus_lane_prefs(
                        sec_style,
                        keys=keys,
                        left_list=left_list,
                        right_list=right_list,
                        center=center,
                        flip=flip,
                        local_slot=local_slot,
                        ev_idx=ev_idx,
                        mel_cursor=mel_cursor,
                        is_harmonic_db=is_harmonic_db,
                        sec_progress=sec_prog,
                    )
            elif idiom in (
                "full_stair_up",
                "full_stair_down",
                "wing_frame_block",
                "release_gate_anchors",
                "hand_shift_sweep",
                "pinky_rail_indep",
            ):
                pref_lanes = _bold_shape_lanes(
                    idiom,
                    keys=keys,
                    ev_in_phrase=ev_in_phrase,
                    slot=local_slot,
                    bar_flip=flip,
                    is_climax=is_climax,
                    is_harmonic_db=is_harmonic_db,
                )
            elif idiom == "hybrid_pulse":
                anc_l = mirror(outer_l, flip) if local_slot < 4 else mirror(outer_r, flip)
                tap_pool = left_list[1:] if local_slot < 4 else right_list[:-1]
                if not tap_pool:
                    tap_pool = left_list if local_slot < 4 else right_list
                opp_pool = right_list if local_slot < 4 else left_list
                pref_lanes = [
                    anc_l,
                    opp_pool[local_slot % len(opp_pool)],
                    tap_pool[local_slot % len(tap_pool)],
                    center if keys % 2 == 1 else seam_r,
                ]
            elif idiom == "seesaw_handover" and releasing_lanes:
                pref_lanes = []
                for rl in sorted(releasing_lanes):
                    if rl in left_set:
                        pref_lanes.append(left_list[-1] if rl == left_list[0] else left_list[0])
                    elif rl in right_set:
                        pref_lanes.append(right_list[0] if rl == right_list[-1] else right_list[-1])
                pref_lanes.extend([
                    mirror(outer_r if local_slot % 2 == 0 else outer_l, flip),
                    center,
                    mirror(inner_l if local_slot % 2 == 0 else inner_r, flip),
                ])
            elif idiom == "pinky_indep" and keys >= 8:
                a_hand = left_list if not flip else right_list
                b_hand = right_list if not flip else left_list
                inner_seq = a_hand[1:] if not flip else list(reversed(a_hand[:-1]))
                opp_seq = list(reversed(b_hand)) if not flip else b_hand
                pref_lanes = [
                    inner_seq[ev_in_phrase % len(inner_seq)],
                    opp_seq[ev_in_phrase % len(opp_seq)],
                    inner_seq[(ev_in_phrase + 1) % len(inner_seq)],
                    a_hand[0 if not flip else -1],
                ]
            elif idiom == "cross_seam" and keys % 2 == 0:
                half_n = max(1, keys // 2)
                cycle = list(range(half_n)) + list(range(half_n - 2, 0, -1))
                dist = cycle[local_slot % len(cycle)]
                lw, rw = max(0, seam_l - dist), min(keys - 1, seam_r + dist)
                pref_lanes = [lw, rw, max(0, lw - 1), min(keys - 1, rw + 1)]
            elif idiom == "center_ripple" and keys % 2 == 1:
                max_d = max(1, keys // 2)
                cycle = list(range(0, max_d + 1)) + list(range(max_d - 1, 0, -1))
                dist = cycle[local_slot % len(cycle)]
                pref_lanes = (
                    [center, mirror(outer_l, flip), mirror(outer_r, flip), inner_l]
                    if dist == 0
                    else [max(0, center - dist), min(keys - 1, center + dist), center, mirror(outer_l if local_slot % 2 == 0 else outer_r, flip)]
                )
            elif idiom == "scissor_relay":
                bass_h = left_list if not flip else right_list
                mel_h = right_list if not flip else left_list
                anc_h, roll_h = (bass_h, list(reversed(mel_h))) if local_slot < 4 else (mel_h, bass_h)
                pref_lanes = [
                    roll_h[local_slot % len(roll_h)],
                    anc_h[0 if not flip else -1],
                    roll_h[(local_slot + 1) % len(roll_h)],
                    anc_h[len(anc_h) // 2],
                ]
            else:
                step_pos = mirror(ev_in_phrase % keys, flip)
                lead = round(mel_cursor * 0.5 + step_pos * 0.5)
                opp = keys - 1 - lead if (keys - 1 - lead) != lead else mirror(outer_r, flip)
                adj = max(0, min(keys - 1, lead + (1 if not flip else -1)))
                pref_lanes = [lead, opp, adj, mirror(outer_l if lead >= center else outer_r, flip)]

        # Deduplicate while preserving order & extend with balanced wide fallback ring.
        dedup_prefs: list[int] = []
        for l in pref_lanes:
            li = max(0, min(keys - 1, int(l)))
            if li not in dedup_prefs:
                dedup_prefs.append(li)
        ring = _FALLBACK_RINGS[keys]
        for fallback_l in (reversed(ring) if flip else ring):
            if len(dedup_prefs) >= max_chord_now:
                break
            if fallback_l not in dedup_prefs:
                dedup_prefs.append(fallback_l)
        dedup_prefs = dedup_prefs[:max_chord_now]

        # Build hold durations for this chord directly from V32's holds.
        desired_durs: list[int] = []
        cue_here = ev_cues.get(t_ms)
        sync_gate_hold = (
            is_ch
            and (preserve_mother_elasticity or clamped_ln_target is None or clamped_ln_target >= 0.35)
            and idiom in ("release_gate_anchors", "wing_frame_block")
            and (local_slot % 4 == 0)
            and bool(v32_holds_raw)
            and v32_holds_raw[0] >= round(0.70 * wb_l)
        )
        for idx_n in range(len(dedup_prefs)):
            if idx_n < len(v32_holds_raw):
                d_val = v32_holds_raw[idx_n]
                if sync_gate_hold and d_val < round(0.70 * wb_l):
                    d_val = v32_holds_raw[0]
                desired_durs.append(d_val)
            elif sync_gate_hold and idx_n < max(2, len(dedup_prefs)):
                # Newly expanded wide gate mates share the crisp horizontal release line!
                desired_durs.append(v32_holds_raw[0])
            elif (
                (not preserve_mother_elasticity)
                and style == "legato_release"
                and is_harmonic_db
                and idx_n == 0
                and next_gap_ms >= round(0.90 * wb_l)
                and not (cue_here and cue_here.get("is_drum_only"))
                and (is_ch or (cue_here and cue_here.get("has_sustained_stem")))
            ):
                desired_durs.append(round(wb_l * (2.5 if is_ch else 1.5)))
            else:
                desired_durs.append(0)

        cur_step_lanes: set[int] = set()

        def cur_act() -> set[int]:
            return {l for l, _, _ in active_holds} | cur_step_lanes

        def is_legal(l: int, *, strict_ioi: bool = True, strict_gap: bool = True) -> bool:
            if l in cur_act():
                return False
            g_need = min_gap_ms if strict_gap else max(75, round(0.28 * wb_l))
            if last_end_ms[l] > t_ms - g_need:
                return False
            if strict_ioi and last_start_ms[l] > t_ms - min_ioi_ms:
                return False
            na = cur_act() | {l}
            if len(na) > max_total_active:
                return False
            if len(na & left_set) > hand_width or len(na & right_set) > hand_width:
                return False
            return True

        lh_tot = sum(lane_hits[x] for x in left_set)
        rh_tot = sum(lane_hits[x] for x in right_set)
        heavy_left = lh_tot > rh_tot + 3
        heavy_right = rh_tot > lh_tot + 3
        bal_pen = 1.6 if abs(lh_tot - rh_tot) >= 12 else (0.45 if abs(lh_tot - rh_tot) >= 6 else 0.1)
        avg_hit = sum(lane_hits.values()) / max(1.0, float(keys))
        allow_sym = idiom in ("center_ripple", "cross_seam", "wing_frame_block", "release_gate_anchors") or mapper_profile["sym_bonus"] >= 0.4

        for ci, (pref_lane, raw_dur_ms) in enumerate(zip(dedup_prefs, desired_durs)):
            def score_cand(x: int) -> tuple[int, float, int, int]:
                dist = abs(x - pref_lane)
                jack_pen = 10 if (t_ms - last_start_ms[x] < min_ioi_ms) else 0
                sym_pen = 0.0 if (is_harmonic_db or allow_sym) else (0.55 if (keys - 1 - x) in cur_step_lanes else 0.0)
                under_pen = max(-1.2, min(1.8, (lane_hits[x] - avg_hit) * 0.14))
                tie = bal_pen if ((heavy_left and x in left_set) or (heavy_right and x in right_set)) else 0.0
                return (jack_pen, dist + sym_pen + tie + under_pen, lane_hits[x], x)

            cand_order = sorted(range(keys), key=score_cand)
            chosen = next((c for c in cand_order if is_legal(c, strict_ioi=True, strict_gap=True)), None)
            if chosen is None and preserve_mother_elasticity:
                chosen = next((c for c in cand_order if is_legal(c, strict_ioi=True, strict_gap=False)), None)
            if chosen is None and not cur_step_lanes:
                # Never drop a V32 timestamp solely due to IOI when a non-overlapping lane exists.
                chosen = next((c for c in cand_order if is_legal(c, strict_ioi=False, strict_gap=False)), None)
            if chosen is None:
                continue

            want_hold = (raw_dur_ms > 0) and (len(active_holds) < max_h_now)
            if want_hold:
                if preserve_mother_elasticity:
                    end_ms = breathe_elastic_end(
                        t_ms,
                        raw_dur_ms,
                        wb_l,
                        role=role,
                        shape=idiom,
                        is_first_in_chord=(ci == 0),
                        slot_mod_4=(local_slot % 4),
                    )
                else:
                    # Keep Pass-1 holds concise when Pass-2 sculpting is enabled so lanes stay
                    # open for all V32 attacks/chords; Pass-2 stretches across free runways.
                    pass1_max_beats = (
                        4.0 if preserve_fln else
                        (1.5 if style == "legato_release" else 1.25)
                    )
                    end_ms = snap_release_on_hit(
                        t_ms,
                        t_ms + raw_dur_ms,
                        wb_l,
                        max_beats=pass1_max_beats,
                        allow_extend=(style == "legato_release" and not preserve_fln),
                    )
            else:
                end_ms = t_ms

            out.append(Note(start=t_ms, end=end_ms, lane=chosen, raw=""))
            cur_step_lanes.add(chosen)
            last_start_ms[chosen] = t_ms
            last_end_ms[chosen] = max(last_end_ms[chosen], end_ms)
            lane_hits[chosen] += 1
            if end_ms > t_ms:
                active_holds.append((chosen, t_ms, end_ms))

    out.sort(key=lambda n: (n.start, n.lane, n.end))

    # Pass 2: Sculpt LN lengths across exact free same-lane runways & match target_ln_ratio.
    # Skipped in elasticity-preserving mode so V32's crisp 0.25-0.5b snaps & airy gaps survive intact!
    holds_extended = 0
    taps_promoted_to_ln = 0
    holds_trimmed_to_tap = 0
    if not preserve_fln and not preserve_mother_elasticity and out:
        def gap_ms_for(t_ms: int) -> int:
            _, wb_g = local_clock(t_ms)
            return max(75, round((0.24 if style == "ranked_peak" else 0.32) * wb_g))

        def hold_targets_for(t_ms: int) -> tuple[int, float, float]:
            _, wb_g = local_clock(t_ms)
            role_g = section_at(t_ms)["role"]
            min_h = max(92, round((0.25 if style == "ranked_peak" else 0.65) * wb_g))
            if style == "legato_release":
                tgt_b = 4.0 if role_g == "final_chorus" else (3.0 if role_g in ("chorus", "coda_chorus") else 2.0)
                max_b = 6.0
            else:
                tgt_b = 1.5 if role_g in ("chorus", "final_chorus", "coda_chorus") else 1.25
                max_b = 2.5
            return min_h, tgt_b, max_b

        by_lane: dict[int, list[int]] = defaultdict(list)
        for idx_o, n_o in enumerate(out):
            by_lane[n_o.lane].append(idx_o)
        next_same_start: list[int | None] = [None] * len(out)
        for lane_indices in by_lane.values():
            for pos in range(len(lane_indices) - 1):
                next_same_start[lane_indices[pos]] = out[lane_indices[pos + 1]].start

        active_at: dict[int, set[int]] = {t: set() for t in event_times}
        hold_lanes_at: dict[int, set[int]] = {t: set() for t in event_times}
        for n_o in out:
            active_at[n_o.start].add(n_o.lane)
            if n_o.hold:
                u0 = bisect.bisect_right(event_times, n_o.start)
                u1 = bisect.bisect_left(event_times, n_o.end)
                for u in event_times[u0:u1]:
                    active_at[u].add(n_o.lane)
                    hold_lanes_at[u].add(n_o.lane)

        def can_occupy_span(lane: int, from_ms: int, to_ms: int) -> bool:
            u0 = bisect.bisect_left(event_times, from_ms)
            u1 = bisect.bisect_left(event_times, to_ms)
            for u in event_times[u0:u1]:
                if lane in active_at[u]:
                    return False
                na = active_at[u] | {lane}
                if len(na) > max_total_active:
                    return False
                if len(na & left_set) > hand_width or len(na & right_set) > hand_width:
                    return False
            return True

        def mark_span(lane: int, from_ms: int, to_ms: int, *, add: bool) -> None:
            u0 = bisect.bisect_left(event_times, from_ms)
            u1 = bisect.bisect_left(event_times, to_ms)
            for u in event_times[u0:u1]:
                if add:
                    active_at[u].add(lane)
                    hold_lanes_at[u].add(lane)
                else:
                    active_at[u].discard(lane)
                    hold_lanes_at[u].discard(lane)

        def runway_onsets(idx_o: int, *, after_ms: int) -> tuple[list[int], int, float, float]:
            n_o = out[idx_o]
            _, wb_g = local_clock(n_o.start)
            min_h, tgt_b, max_b = hold_targets_for(n_o.start)
            cap = min(sec_cap_for(n_o.start), n_o.start + round(max_b * wb_g))
            nxt_s = next_same_start[idx_o]
            if nxt_s is not None:
                cap = min(cap, nxt_s - gap_ms_for(nxt_s))
            lo = max(after_ms, n_o.start + min_h)
            if lo > cap:
                return [], round(tgt_b * wb_g), wb_g, tgt_b
            i0 = bisect.bisect_left(event_times, lo)
            i1 = bisect.bisect_right(event_times, cap)
            return event_times[i0:i1], round(tgt_b * wb_g), wb_g, tgt_b

        # Pass 2: Musical sustain-evidence scoring + soft slider threshold (NO rigid quota!).
        slider = (
            clamped_ln_target
            if clamped_ln_target is not None
            else (0.58 if style == "legato_release" else 0.25)
        )
        pure_rice = slider <= 0.0
        # Smooth threshold curve: higher slider gently invites more musical sustains,
        # while drum-only hits, pickups, and sparse verses stay naturally lighter than choruses.
        sustain_threshold = (
            999.0 if pure_rice else
            (4.30 - 6.00 * slider + (0.75 if style == "ranked_peak" else 0.0))
        )

        raw_hold_ms_at: dict[int, list[int]] = {
            t_k: sorted((n_k.end - n_k.start for n_k in grp_k if n_k.hold), reverse=True)
            for t_k, grp_k in events_at.items()
        }
        ev_pos_map = {t_k: pos_k for pos_k, t_k in enumerate(event_times)}
        chord_rank_of: list[int] = [0] * len(out)
        seen_at_t: Counter[int] = Counter()
        for idx_o, n_o in enumerate(out):
            chord_rank_of[idx_o] = seen_at_t[n_o.start]
            seen_at_t[n_o.start] += 1

        note_sustain_score: list[float] = [0.0] * len(out)
        note_ranked_cands: list[list[int]] = [[] for _ in out]
        for idx_o, n_o in enumerate(out):
            ev_i = ev_pos_map[n_o.start]
            off_g, wb_g = local_clock(n_o.start)
            sec_g = section_at(n_o.start)
            role_g = sec_g["role"]
            style_g = str(sec_g.get("section_style") or "sculptural_release")
            after_ms = (n_o.end + 1) if n_o.hold else (n_o.start + 1)
            cands, tgt_ms, _, _ = runway_onsets(idx_o, after_ms=after_ms)
            if cands:
                ranked = sorted(cands, key=lambda t: (abs((t - n_o.start) - tgt_ms), -t))
                note_ranked_cands[idx_o] = ranked
                best_dur_wb = (ranked[0] - n_o.start) / wb_g
            elif n_o.hold:
                best_dur_wb = (n_o.end - n_o.start) / wb_g
            else:
                best_dur_wb = 0.0
            bp = (n_o.start - off_g) / wb_g
            is_db = abs(bp % 4.0) < 0.14 or abs((bp % 4.0) - 4.0) < 0.14
            is_bt = abs(bp % 1.0) < 0.14 or abs((bp % 1.0) - 1.0) < 0.14
            prev_gap_wb = ((n_o.start - event_times[ev_i - 1]) / wb_g) if ev_i > 0 else 4.0
            next_gap_wb = ((event_times[ev_i + 1] - n_o.start) / wb_g) if (ev_i + 1 < len(event_times)) else 4.0
            raw_list = raw_hold_ms_at.get(n_o.start) or []
            raw_h_ms = raw_list[chord_rank_of[idx_o]] if chord_rank_of[idx_o] < len(raw_list) else (n_o.end - n_o.start if n_o.hold else 0)
            note_sustain_score[idx_o] = _compute_sustain_score(
                n_o,
                cue=ev_cues.get(n_o.start),
                has_real_stems=has_real_stems,
                role=role_g,
                sec_style=style_g,
                best_dur_wb=best_dur_wb,
                wb_g=wb_g,
                is_db=is_db,
                is_bt=is_bt,
                chord_rank=chord_rank_of[idx_o],
                prev_gap_wb=prev_gap_wb,
                next_gap_wb=next_gap_wb,
                is_pickup=(n_o.start in pickup_times_ms),
                raw_hold_ms=raw_h_ms,
            )

        def section_hold_cap(t_ms: int) -> int:
            if style == "ranked_peak":
                return max_total_active
            sec_g = section_at(t_ms)
            role_g = sec_g["role"]
            style_g = str(sec_g.get("section_style") or "sculptural_release")
            if role_g in ("quiet_intro", "outro"):
                return 2
            if role_g in ("verse", "interlude"):
                if style_g == "gentle_duo_hold":
                    return 3 if keys <= 7 else 4
                return 2 if keys <= 7 else 3
            if role_g == "final_chorus":
                return min(max_total_active, max_holds_chorus + 1)
            if style_g == "hybrid_release":
                return max(2, max_holds_chorus - 1)
            return max_holds_chorus

        def can_occupy_span_capped(lane: int, from_ms: int, to_ms: int) -> bool:
            if not can_occupy_span(lane, from_ms, to_ms):
                return False
            u0 = bisect.bisect_left(event_times, from_ms)
            u1 = bisect.bisect_left(event_times, to_ms)
            for u in event_times[u0:u1]:
                if len(active_at[u]) + 1 > max_total_active:
                    return False
                # Respect gentle hold density ceiling inside non-chorus sections.
                sec_u = section_at(u)
                if sec_u["role"] in ("quiet_intro", "outro", "verse", "interlude"):
                    if len(hold_lanes_at[u]) >= section_hold_cap(u):
                        return False
            return True

        # 2a) Trim holds whose musical sustain evidence falls below the soft slider threshold.
        for idx_o, n_o in enumerate(out):
            if not n_o.hold:
                continue
            if pure_rice or note_sustain_score[idx_o] < sustain_threshold:
                u0 = bisect.bisect_right(event_times, n_o.start)
                mark_span(n_o.lane, event_times[u0] if u0 < len(event_times) else n_o.end, n_o.end, add=False)
                out[idx_o] = Note(start=n_o.start, end=n_o.start, lane=n_o.lane, raw="")
                holds_trimmed_to_tap += 1

        # 2b) Stretch surviving holds forward onto future V32 onsets within phrase & lane runway.
        if not pure_rice:
            for idx_o, n_o in enumerate(out):
                if not n_o.hold:
                    continue
                _, wb_g = local_clock(n_o.start)
                _, tgt_b, _ = hold_targets_for(n_o.start)
                if (n_o.end - n_o.start) >= round(tgt_b * wb_g):
                    continue
                ranked_cands = note_ranked_cands[idx_o]
                if not ranked_cands:
                    continue
                for cand_end in ranked_cands:
                    if can_occupy_span_capped(n_o.lane, n_o.end, cand_end):
                        mark_span(n_o.lane, n_o.end, cand_end, add=True)
                        out[idx_o] = Note(start=n_o.start, end=cand_end, lane=n_o.lane, raw="")
                        holds_extended += 1
                        break

        # 2c) Promote musically sustained taps above the soft threshold (never blindly hit a quota!).
        if not pure_rice:
            promotable = [
                (note_sustain_score[idx_o], idx_o)
                for idx_o, n_o in enumerate(out)
                if not n_o.hold and note_ranked_cands[idx_o] and note_sustain_score[idx_o] >= sustain_threshold
            ]
            promotable.sort(key=lambda item: (-item[0], out[item[1]].start, out[item[1]].lane))
            for _score, idx_o in promotable:
                n_o = out[idx_o]
                cue_o = ev_cues.get(n_o.start)
                if slider < 0.80 and cue_o and cue_o.get("is_drum_only"):
                    continue
                u0 = bisect.bisect_right(event_times, n_o.start)
                ranked_cands = note_ranked_cands[idx_o]
                span_from = event_times[u0] if u0 < len(event_times) else ranked_cands[0]
                for cand_end in ranked_cands:
                    if can_occupy_span_capped(n_o.lane, span_from, cand_end):
                        mark_span(n_o.lane, span_from, cand_end, add=True)
                        out[idx_o] = Note(start=n_o.start, end=cand_end, lane=n_o.lane, raw="")
                        taps_promoted_to_ln += 1
                        break

    val = validate(out, keys)
    if not val["valid"]:
        raise RuntimeError("V32 构型重排未能通过基础结构校验：" + val["issues"][0])

    metrics = _compute_composition_metrics(
        out, keys=keys, work_beat_ms=primary_work_beat, sections=sections,
    )
    out_times = {n.start for n in out}
    preserved_pct = round(100.0 * len(out_times & set(event_times)) / max(1, len(event_times)), 1)
    hold_lens_wb = [
        (n.end - n.start) / local_clock(n.start)[1]
        for n in out if n.hold
    ]
    avg_ln_beats = round(sum(hold_lens_wb) / len(hold_lens_wb), 2) if hold_lens_wb else 0.0
    by_t_out: dict[int, int] = Counter(n.start for n in out)
    max_chord = max(by_t_out.values(), default=0)
    chords_5plus_pct = round(
        100.0 * sum(1 for c in by_t_out.values() if c >= 5) / max(1, len(by_t_out)), 1,
    )
    chords_7plus_count = sum(1 for c in by_t_out.values() if c >= 7)
    elastic_short_ln_count = sum(
        1 for n in out if n.hold and ((n.end - n.start) / local_clock(n.start)[1]) < 0.5
    )
    pinky_solo_or_indep_count = 0
    if keys >= 8:
        rows_out: dict[int, set[int]] = defaultdict(set)
        for n in out:
            rows_out[n.start].add(n.lane)
        for lanes_t in rows_out.values():
            if 0 in lanes_t and 1 not in lanes_t:
                pinky_solo_or_indep_count += 1
            if (keys - 1) in lanes_t and (keys - 2) not in lanes_t:
                pinky_solo_or_indep_count += 1

    report = {
        "algorithm": "v32_sculptural_rearrange_v1",
        "choreography_version": "v2_bold_multikey",
        "mode": f"sculptural_{'legato' if style == 'legato_release' else 'peak'}",
        "style_used": style,
        "mapper_style": str(mapper_style or "auto"),
        "preserve_mother_elasticity": preserve_mother_elasticity,
        "status": "applied",
        "keys": keys,
        "model_keys": src_keys,
        "objects_before": len(notes),
        "objects_after": len(out),
        "work_bpm": round(60000.0 / primary_work_beat, 3),
        "work_multiplier": work_mult,
        "v32_timestamps": len(event_times),
        "output_timestamps": len(out_times),
        "v32_timestamp_preserved_pct": preserved_pct,
        "target_ln_ratio": clamped_ln_target,
        "mother_ln_ratio": round(mother_ln_ratio, 3),
        "ln_decision_source": (
            "v32_mother_elastic" if preserve_mother_elasticity else
            ("stem_sustain_evidence" if has_real_stems else "chart_sustain_prior")
        ),
        "legato_archetype": archetype,
        "section_styles": dict(sorted(Counter(
            str(s.get("section_style") or "sculptural_release") for s in sections
        ).items())),
        "holds_extended": holds_extended,
        "taps_promoted_to_ln": taps_promoted_to_ln,
        "holds_trimmed_to_tap": holds_trimmed_to_tap,
        "avg_ln_beats": avg_ln_beats,
        "elastic_short_ln_count": elastic_short_ln_count,
        "max_chord": max_chord,
        "chords_5plus_pct": chords_5plus_pct,
        "chords_7plus_count": chords_7plus_count,
        "pinky_solo_or_indep_count": pinky_solo_or_indep_count,
        "final_chorus_lifted_notes": final_chorus_lifted_notes,
        "multikey_chord_expansions": multikey_chord_expansions,
        "bold_shape_counts": dict(sorted(bold_shape_counts.items())),
        "idiom_counts": dict(sorted(idiom_counts.items())),
        "attacks_preserved": preserved_pct >= 99.0,
        "lanes_reassigned": len(out),
        "minijack_repairs": 0,
        "legato_extensions": holds_extended + taps_promoted_to_ln,
        "release_handover": {
            "lane_handover_repairs": 0,
            "shortened_lns": holds_trimmed_to_tap,
            "release_alignments": holds_extended + taps_promoted_to_ln,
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

