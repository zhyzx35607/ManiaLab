"""Section classification, clock/phase resolution, and stem evidence indexing."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Any

from ..domain import Note
from .common import _is_mix_only, _is_mix_transient, _safe_float

def _resolve_clock_and_phase(
    analysis: dict,
    *,
    bpm: float,
    offset_ms: float,
    division: int,
    audio_shift_ms: float,
) -> tuple[float, float, int, float, int]:
    """Resolve musical working beat grid & harmonic 4-beat downbeat phase via bass + root changes."""
    if bpm <= 0 or not math.isfinite(bpm):
        raise ValueError("BPM 必须为正数")
    if division <= 0:
        raise ValueError("拍内细分必须为正整数")
    work_mult = 0.5 if bpm >= 200.0 else (2 if bpm < 95.0 else 1)
    work_bpm = float(bpm) * work_mult
    work_beat_ms = 60000.0 / work_bpm
    export_tick_ms = 60000.0 / float(bpm) / float(division)

    bass_wt = [0.0, 0.0, 0.0, 0.0]
    long_wt = [0.0, 0.0, 0.0, 0.0]
    drum_wt = [0.0, 0.0, 0.0, 0.0]
    bass_pitches_by_b: dict[int, list[int]] = defaultdict(list)

    candidates = analysis.get("candidates", ())
    mix_mode = _is_mix_only(candidates)
    for c in candidates:
        if not isinstance(c, dict):
            continue
        voice = str(c.get("voice") or "")
        st = _safe_float(c.get("strength"), 0.0)
        raw_start = _safe_float(c.get("start"), 0.0)
        start_ms = raw_start - audio_shift_ms
        end_ms = _safe_float(c.get("end"), raw_start) - audio_shift_ms
        dur_wb = max(0.0, end_ms - start_ms) / work_beat_ms
        wb = (start_ms - offset_ms) / work_beat_ms
        b_int = round(wb)
        if abs(wb - b_int) > 0.22 or b_int < 0:
            continue
        m = b_int % 4
        if mix_mode and voice == "mix":
            if _is_mix_transient(c):
                if st >= 0.50:
                    drum_wt[m] += st
            else:
                pit = c.get("pitch")
                if pit is not None and _safe_float(pit, 60.0) <= 55.0 and st >= 0.45:
                    bass_wt[m] += st * (1.0 + min(3.0, dur_wb))
                    bass_pitches_by_b[b_int].append(int(round(_safe_float(pit, 48.0))) % 12)
                if st >= 0.50 and dur_wb >= 1.25:
                    long_wt[m] += st * min(4.0, dur_wb)
            continue
        if voice == "bass" and st >= 0.45:
            bass_wt[m] += st * (1.0 + min(3.0, dur_wb))
            if c.get("pitch") is not None:
                bass_pitches_by_b[b_int].append(int(round(_safe_float(c.get("pitch"), 48.0))) % 12)
        if voice in ("bass", "guitar", "piano") and st >= 0.50 and dur_wb >= 1.5:
            long_wt[m] += st * min(4.0, dur_wb)
        if voice == "drums" and st >= 0.55:
            drum_wt[m] += st

    root_chg = [0.0, 0.0, 0.0, 0.0]
    prev_pc: int | None = None
    for b_int in sorted(bass_pitches_by_b):
        pcs = bass_pitches_by_b[b_int]
        pc = max(set(pcs), key=pcs.count)
        if prev_pc is not None and pc != prev_pc:
            root_chg[b_int % 4] += 1.0
        prev_pc = pc

    if sum(bass_wt) >= 12.0:
        phase_b = max(range(4), key=lambda m: (bass_wt[m] + 5.0 * root_chg[m], -m))
    elif sum(long_wt) + sum(drum_wt) > 0.0:
        phase_b = max(range(4), key=lambda m: (long_wt[m] + 0.5 * drum_wt[m] + bass_wt[m], -m))
    else:
        phase_b = 0
    return work_bpm, work_beat_ms, work_mult, export_tick_ms, phase_b


def _section_chroma(candidates: list[dict]) -> list[float]:
    bins = [0.0] * 12
    for c in candidates:
        voice = str(c.get("voice") or "")
        if voice not in ("vocals", "piano", "guitar", "bass") and (
            voice != "mix" or _is_mix_transient(c)
        ):
            continue
        pit = c.get("pitch")
        if pit is None:
            continue
        st = max(0.05, _safe_float(c.get("strength"), 0.4))
        bins[int(round(_safe_float(pit, 60.0))) % 12] += st
    norm = math.sqrt(sum(v * v for v in bins))
    if norm <= 1e-9:
        return [0.0] * 12
    return [v / norm for v in bins]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _classify_full_song_sections(
    analysis: dict,
    *,
    offset_ms: float,
    work_beat_ms: float,
    phase_b: int,
    audio_shift_ms: float,
) -> tuple[list[dict], int, int]:
    """Partition song on 4-beat harmonic bars, assign strict non-inverted intensity arc, and link choruses."""
    candidates = [
        c for c in analysis.get("candidates", ())
        if isinstance(c, dict) and _safe_float(c.get("strength"), 0.0) >= 0.25
    ]
    mix_mode = _is_mix_only(candidates)

    # 1) Universal non-harmonic SFX intro filter (skips clockwork/countdown clicks followed by silence)
    def _is_musical_entry(c: dict) -> bool:
        v = str(c.get("voice") or "")
        st = _safe_float(c.get("strength"), 0.0)
        if v in ("vocals", "bass", "piano", "guitar") and st >= 0.38:
            return True
        # Allow strong pitched "other" lead-in notes right at real intro entry (e.g. melody bell/harp)
        if v == "other" and st >= 0.65 and c.get("pitch") is not None:
            return True
        return False

    sfx_cutoff_ms = 0.0
    if not mix_mode:
        harmonic_starts = sorted(
            _safe_float(c.get("start"), 0.0) - audio_shift_ms
            for c in candidates
            if str(c.get("voice") or "") in ("vocals", "bass", "piano", "guitar")
            and _safe_float(c.get("strength"), 0.0) >= 0.38
        )
        first_harmonic_ms: float | None = None
        for i, t in enumerate(harmonic_starts):
            if i + 1 < len(harmonic_starts) and (harmonic_starts[i + 1] - t) <= 2500.0:
                first_harmonic_ms = t
                break
        if first_harmonic_ms is None and harmonic_starts:
            first_harmonic_ms = harmonic_starts[0]

        # Walk backwards from first_harmonic_ms to include an immediate pitched lead-in melody (<= 1.2s gap)
        first_musical_ms = first_harmonic_ms
        if first_harmonic_ms is not None:
            lead_in_starts = sorted(
                _safe_float(c.get("start"), 0.0) - audio_shift_ms
                for c in candidates
                if _is_musical_entry(c) and (_safe_float(c.get("start"), 0.0) - audio_shift_ms) < first_harmonic_ms
            )
            cur_anchor = first_harmonic_ms
            for t in reversed(lead_in_starts):
                if (cur_anchor - t) <= 1200.0:
                    first_musical_ms = t
                    cur_anchor = t
                else:
                    break

        if first_musical_ms is not None and first_musical_ms >= 3000.0:
            early_events = [
                _safe_float(c.get("start"), 0.0) - audio_shift_ms
                for c in candidates
                if _safe_float(c.get("strength"), 0.0) >= 0.40
                and (_safe_float(c.get("start"), 0.0) - audio_shift_ms) < first_musical_ms - 100.0
            ]
            # Require ONLY non-harmonic SFX before the quiet gap (>= 1.5s silence with strength >= 0.40)
            early_harm = [
                c for c in candidates
                if str(c.get("voice") or "") in ("vocals", "bass", "piano", "guitar")
                and _safe_float(c.get("strength"), 0.0) >= 0.40
                and (_safe_float(c.get("start"), 0.0) - audio_shift_ms) < first_musical_ms - 100.0
            ]
            if early_events and not early_harm and max(early_events) <= first_musical_ms - 1500.0:
                sfx_cutoff_ms = first_musical_ms - 80.0
                candidates = [
                    c for c in candidates
                    if (_safe_float(c.get("start"), 0.0) - audio_shift_ms) >= sfx_cutoff_ms
                ]

    starts = [_safe_float(c.get("start"), 0.0) - audio_shift_ms for c in candidates]
    if not starts:
        starts = [
            _safe_float(t.get("start") if isinstance(t, dict) else t, 0.0) - audio_shift_ms
            for t in analysis.get("timing_attacks", ())
        ]
    duration_ms = max(
        _safe_float(analysis.get("duration"), 0.0) * 1000.0,
        max(starts, default=0.0) + work_beat_ms * 2.0,
        work_beat_ms * 16.0,
    )
    total_dur_s = max(1.0, (duration_ms - max(offset_ms, sfx_cutoff_ms)) / 1000.0)
    total_vocals = sum(1 for c in candidates if str(c.get("voice") or "") == "vocals")
    is_instrumental = (not mix_mode) and ((total_vocals / total_dur_s) < 0.15)

    first_wb = max(0, math.floor((min(starts, default=offset_ms) - offset_ms) / work_beat_ms))
    last_wb = max(first_wb + 8, math.ceil((duration_ms - offset_ms) / work_beat_ms))

    def snap_bar_wb(ms_val: float) -> int:
        wb = (ms_val - offset_ms) / work_beat_ms
        m = round((wb - phase_b) / 4.0)
        return max(0, int(phase_b + 4 * m))

    raw_segs = analysis.get("segments") or (analysis.get("structure") or {}).get("segments") or []
    boundaries_wb: list[int] = [first_wb]
    if len(raw_segs) >= 2:
        for seg in raw_segs:
            s_wb = snap_bar_wb(_safe_float(seg.get("start_ms"), 0.0) - audio_shift_ms)
            if s_wb - boundaries_wb[-1] >= 8 and last_wb - s_wb >= 8:
                boundaries_wb.append(s_wb)
    else:
        cursor = snap_bar_wb(first_wb * work_beat_ms + offset_ms)
        while cursor + 16 <= last_wb - 8:
            cursor += 16
            if cursor > boundaries_wb[-1] + 4:
                boundaries_wb.append(cursor)
    if last_wb - boundaries_wb[-1] < 4 and len(boundaries_wb) >= 2:
        boundaries_wb[-1] = last_wb
    else:
        boundaries_wb.append(last_wb)

    # Split overly long segments (>40 work beats) so density follows sub-phrase flow
    refined_bounds = [boundaries_wb[0]]
    for b_end in boundaries_wb[1:]:
        while b_end - refined_bounds[-1] > 40:
            refined_bounds.append(refined_bounds[-1] + 16)
        refined_bounds.append(b_end)
    boundaries_wb = refined_bounds

    # Group candidates by section with multi-stem layering profile
    section_rows: list[dict] = []
    for idx, (s_wb, e_wb) in enumerate(zip(boundaries_wb, boundaries_wb[1:])):
        s_ms = offset_ms + s_wb * work_beat_ms
        e_ms = offset_ms + e_wb * work_beat_ms
        sec_dur_s = max(1.0, (e_ms - s_ms) / 1000.0)
        sec_cands = [
            c for c in candidates
            if s_ms - 15.0 <= (_safe_float(c.get("start"), 0.0) - audio_shift_ms) < e_ms - 15.0
        ]
        vc = Counter(str(c.get("voice") or "other") for c in sec_cands)
        vocal_rate = vc["vocals"] / sec_dur_s
        drum_rate = vc["drums"] / sec_dur_s
        piano_rate = vc["piano"] / sec_dur_s
        guitar_rate = vc["guitar"] / sec_dur_s
        bass_rate = vc["bass"] / sec_dur_s
        mel_rate = (vc["piano"] + vc["guitar"] + vc["other"]) / sec_dur_s
        if mix_mode:
            strong_pitch = sum(
                _safe_float(c.get("strength"), 0.0) >= 0.48 and not _is_mix_transient(c)
                for c in sec_cands
            )
            strong_trans = sum(
                _safe_float(c.get("strength"), 0.0) >= 0.50 and _is_mix_transient(c)
                for c in sec_cands
            )
            mean_st = (
                sum(_safe_float(c.get("strength"), 0.0) for c in sec_cands) / len(sec_cands)
                if sec_cands else 0.0
            )
            mix_pitch_rate = strong_pitch / sec_dur_s
            mix_trans_rate = strong_trans / sec_dur_s
            mel_rate = mix_pitch_rate
            drum_rate = mix_trans_rate
            active_layers = sum((mix_pitch_rate >= 1.2, mix_pitch_rate >= 3.0, mix_trans_rate >= 0.25))
            energy = 0.70 * mix_pitch_rate + 0.90 * mix_trans_rate + 2.0 * mean_st
        else:
            active_layers = sum((
                vocal_rate >= 0.35,
                piano_rate >= 0.35,
                guitar_rate >= 0.35,
                bass_rate >= 0.25,
                drum_rate >= 0.25,
            ))
            strong_count = sum(_safe_float(c.get("strength"), 0.0) >= 0.55 for c in sec_cands)
            energy = (
                (strong_count / sec_dur_s)
                + 0.45 * drum_rate
                + 0.40 * vocal_rate
                + 0.35 * piano_rate
                + 0.25 * guitar_rate
                + 0.55 * active_layers
            )
        sim_grp = None
        for rs in raw_segs:
            rs_mid = (_safe_float(rs.get("start_ms"), 0.0) + _safe_float(rs.get("end_ms"), 0.0)) * 0.5 - audio_shift_ms
            if s_ms <= rs_mid <= e_ms and rs.get("similarity_group"):
                sim_grp = str(rs["similarity_group"])
                break
        section_rows.append({
            "index": idx,
            "start_wb": s_wb,
            "end_wb": e_wb,
            "start_ms": round(s_ms),
            "end_ms": round(e_ms),
            "vocal_rate": vocal_rate,
            "drum_rate": drum_rate,
            "piano_rate": piano_rate,
            "guitar_rate": guitar_rate,
            "bass_rate": bass_rate,
            "mel_rate": mel_rate,
            "active_layers": active_layers,
            "is_instrumental": is_instrumental,
            "sfx_cutoff_ms": round(sfx_cutoff_ms, 1),
            "chorus_tier": 0,
            "energy": energy,
            "chroma": _section_chroma(sec_cands),
            "similarity_group": sim_grp,
            "cand_count": len(sec_cands),
        })

    if not section_rows:
        return [], first_wb, last_wb

    energies = sorted(r["energy"] for r in section_rows)
    med_e = energies[len(energies) // 2]
    max_e = max(energies) or 1.0
    min_e = min(energies)
    max_layers = max((r["active_layers"] for r in section_rows), default=1)
    flat_energy = (max_e - min_e) < max(0.35, 0.22 * max_e)

    n_sec = len(section_rows)
    for idx, row in enumerate(section_rows):
        rel_pos = (idx + 0.5) / max(1, n_sec)
        e_norm = row["energy"] / max_e
        if flat_energy:
            if idx == 0:
                role, intensity = "quiet_intro", 0.55
            elif idx == n_sec - 1:
                role = "outro" if row["energy"] < med_e * 0.85 else "final_chorus"
                intensity = 0.56 if role == "outro" else 1.12
            elif rel_pos >= 0.72:
                role, intensity = "final_chorus", 1.12
            elif rel_pos >= 0.45:
                role, intensity = "chorus", 1.02
            elif rel_pos >= 0.30:
                role, intensity = "pre_chorus", 0.88
            else:
                role, intensity = "verse", 0.74
        elif mix_mode:
            if idx == 0 and e_norm < 0.72:
                role, intensity = "quiet_intro", 0.55
            elif idx == n_sec - 1 and e_norm < 0.68 and n_sec >= 3:
                role, intensity = "outro", 0.54
            elif e_norm >= 0.80 or row["energy"] >= med_e * 1.15:
                role, intensity = "chorus", 1.02
            elif (
                idx + 1 < n_sec
                and row["energy"] >= med_e * 0.95
                and section_rows[idx + 1]["energy"] >= row["energy"]
            ):
                role, intensity = "pre_chorus", 0.88
            else:
                role, intensity = "verse", 0.74
        elif not is_instrumental:
            if row["vocal_rate"] < 0.25:
                if idx == 0 and e_norm < 0.55 and row["mel_rate"] < 1.2:
                    role, intensity = "quiet_intro", 0.55
                elif idx == n_sec - 1 and e_norm < 0.58 and n_sec >= 3:
                    role, intensity = "outro", 0.54
                elif e_norm >= 0.78 and row["mel_rate"] >= 1.8:
                    role, intensity = "solo_break", 1.02
                else:
                    role, intensity = "interlude", 0.72
            else:
                if e_norm >= 0.74 or (
                    row["energy"] >= med_e * 1.14
                    and (row["drum_rate"] >= 0.28 or row["active_layers"] >= max_layers)
                ):
                    role, intensity = "chorus", 1.02
                elif idx == 0 and e_norm < 0.58:
                    role, intensity = "quiet_intro", 0.55
                elif idx == n_sec - 1 and e_norm < 0.52 and n_sec >= 3:
                    role, intensity = "outro", 0.54
                else:
                    role, intensity = "verse", 0.74
        else:
            # Pure instrumental: rely on layer count, melody/energy density & shape
            if idx == 0 and e_norm < 0.62:
                role, intensity = "quiet_intro", 0.54
            elif idx == n_sec - 1 and e_norm < 0.56 and n_sec >= 3:
                role, intensity = "outro", 0.54
            elif e_norm >= 0.74 or (
                row["energy"] >= med_e * 1.14
                and row["active_layers"] >= max(2, max_layers - 1)
            ):
                role, intensity = "chorus", 1.02
            elif 0 < idx < n_sec - 1 and e_norm < 0.54:
                role, intensity = "interlude", 0.70
            elif idx + 1 < n_sec and row["energy"] >= med_e * 0.95:
                role, intensity = "pre_chorus", 0.88
            else:
                role, intensity = "verse", 0.74
        row["role"] = role
        row["intensity"] = round(intensity, 3)

    # Accompaniment-bloom & chroma chorus promotion (handles ballads/pop where strings/piano bloom on chorus)
    if not flat_energy and not is_instrumental and not mix_mode:
        verse_piano_min = min((r["piano_rate"] for r in section_rows if r["role"] == "verse"), default=0.0)
        chorus_chromas = [r["chroma"] for r in section_rows if r["role"] in ("chorus", "final_chorus")]
        for idx, row in enumerate(section_rows):
            if row["role"] != "verse":
                continue
            ch_sim = max((_cosine(row["chroma"], ch) for ch in chorus_chromas), default=0.0)
            jump = (row["energy"] / max(0.05, section_rows[idx - 1]["energy"])) if idx > 0 else 1.0
            if (
                (verse_piano_min < 0.20 and row["piano_rate"] >= 0.75 and row["vocal_rate"] >= 0.40)
                or (ch_sim >= 0.84 and row["energy"] >= med_e * 0.85 and row["vocal_rate"] >= 0.45)
                or (idx > 0 and jump >= 1.28 and (row["energy"] / max_e) >= 0.62 and row["vocal_rate"] >= 0.45)
            ):
                row["role"] = "chorus"
                row["intensity"] = 1.02
        for idx in range(1, n_sec - 1):
            row = section_rows[idx]
            if (
                row["role"] == "verse"
                and section_rows[idx - 1]["role"] == "verse"
                and row["energy"] >= med_e * 0.92
                and row["energy"] >= section_rows[idx - 1]["energy"] * 1.06
                and section_rows[idx + 1]["role"] in ("chorus", "final_chorus")
            ):
                row["role"] = "pre_chorus"
                row["intensity"] = 0.88

    # Universal chorus entrance lead-in pull-forward (pulls boundary 1 bar earlier when a new phrase leads straight in)
    lead_voices = ("mix",) if mix_mode else (("vocals",) if not is_instrumental else ("piano", "guitar"))
    lead_times_wb = sorted(
        (_safe_float(c.get("start"), 0.0) - audio_shift_ms - offset_ms) / work_beat_ms
        for c in candidates
        if str(c.get("voice") or "") in lead_voices and _safe_float(c.get("strength"), 0.0) >= (0.48 if mix_mode else 0.35)
    )
    for idx in range(1, n_sec):
        cur = section_rows[idx]
        prev = section_rows[idx - 1]
        if cur["role"] not in ("chorus", "final_chorus") or prev["role"] not in ("verse", "pre_chorus", "interlude"):
            continue
        s_wb = cur["start_wb"]
        if (s_wb - prev["start_wb"]) < 12 or s_wb < 4:
            continue
        bar_ev = [w for w in lead_times_wb if (s_wb - 4.0) <= w < s_wb]
        if len(bar_ev) < 2:
            continue
        prev_ev = next((w for w in reversed(lead_times_wb) if w < bar_ev[0]), None)
        next_ev = next((w for w in lead_times_wb if s_wb <= w <= s_wb + 2.0), None)
        if (prev_ev is None or (bar_ev[0] - prev_ev) >= 0.95) and (next_ev is not None and (next_ev - bar_ev[-1]) <= 1.50):
            new_s_wb = s_wb - 4
            prev["end_wb"] = new_s_wb
            prev["end_ms"] = round(offset_ms + new_s_wb * work_beat_ms)
            cur["start_wb"] = new_s_wb
            cur["start_ms"] = round(offset_ms + new_s_wb * work_beat_ms)

    # Arbitrary-count chorus occurrence grouping, climax escalation (tier 1/2/3) & post-climax coda
    chorus_indices = [i for i, r in enumerate(section_rows) if r["role"] in ("chorus", "final_chorus")]
    occ_groups: list[list[int]] = []
    for ci in chorus_indices:
        row = section_rows[ci]
        start_new = False
        if not occ_groups:
            start_new = True
        else:
            prev_i = occ_groups[-1][-1]
            prev_r = section_rows[prev_i]
            occ_mean_e = sum(section_rows[j]["energy"] for j in occ_groups[-1]) / len(occ_groups[-1])
            occ_span_wb = prev_r["end_wb"] - section_rows[occ_groups[-1][0]]["start_wb"]
            if ci != prev_i + 1:
                start_new = True
            elif row["energy"] >= max(prev_r["energy"], occ_mean_e) * 1.11:
                start_new = True
            elif row["energy"] <= occ_mean_e * 0.78:
                start_new = True
            elif (
                len(occ_groups[-1]) >= 2
                and (row["piano_rate"] + row["vocal_rate"]) >= (prev_r["piano_rate"] + prev_r["vocal_rate"]) + 1.50
                and row["energy"] >= occ_mean_e * 1.06
            ):
                start_new = True
            elif occ_span_wb >= 48 and row["energy"] >= occ_mean_e * 1.02:
                start_new = True
        if start_new:
            occ_groups.append([ci])
        else:
            occ_groups[-1].append(ci)

    if not occ_groups and n_sec >= 2:
        peak_i = max(range(1, n_sec), key=lambda i: (section_rows[i]["energy"], i))
        section_rows[peak_i]["role"] = "final_chorus"
        section_rows[peak_i]["chorus_tier"] = 2 if flat_energy else 3
        section_rows[peak_i]["intensity"] = 1.18
    elif len(occ_groups) == 1:
        tier_single = 3 if (not flat_energy and n_sec >= 4) else 2
        for ci in occ_groups[0]:
            section_rows[ci]["role"] = "final_chorus"
            section_rows[ci]["chorus_tier"] = tier_single
            section_rows[ci]["intensity"] = 1.18
    elif len(occ_groups) >= 2:
        occ_e = [
            sum(section_rows[i]["energy"] for i in occ) / max(1, len(occ))
            for occ in occ_groups
        ]
        max_occ_e = max(occ_e) or 1.0
        late_occs = [o for o, occ in enumerate(occ_groups) if section_rows[occ[-1]]["index"] >= max(1, n_sec // 2)]
        pool = late_occs if late_occs else list(range(len(occ_groups)))
        peak_occ = max(pool, key=lambda o: (occ_e[o], o))
        for o, occ in enumerate(occ_groups):
            if o == peak_occ and occ_e[o] >= 0.90 * max_occ_e:
                for ci in occ:
                    section_rows[ci]["role"] = "final_chorus"
                    section_rows[ci]["chorus_tier"] = 3
                    section_rows[ci]["intensity"] = 1.22
            elif o > peak_occ:
                for ci in occ:
                    section_rows[ci]["role"] = "coda_chorus"
                    section_rows[ci]["chorus_tier"] = 1
                    section_rows[ci]["intensity"] = 0.98
            else:
                t_val = 1 if o == 0 else 2
                i_val = 1.00 if t_val == 1 else 1.08
                for ci in occ:
                    section_rows[ci]["role"] = "chorus"
                    section_rows[ci]["chorus_tier"] = t_val
                    section_rows[ci]["intensity"] = i_val
        peak_last_idx = occ_groups[peak_occ][-1]
        for i in range(peak_last_idx + 1, n_sec):
            row = section_rows[i]
            if row["role"] in ("final_chorus", "coda_chorus"):
                continue
            if (mix_mode and row["cand_count"] >= 4 and row["energy"] >= 0.62 * max_e) or (
                not mix_mode and not is_instrumental and row["vocal_rate"] >= 0.45 and row["energy"] >= 0.55 * max_e
            ) or (
                is_instrumental and row["mel_rate"] >= 1.5 and row["energy"] >= 0.58 * max_e
            ):
                row["role"] = "coda_chorus"
                row["chorus_tier"] = 1
                row["intensity"] = 0.98

    verse_vals = [r["intensity"] for r in section_rows if r["role"] in ("quiet_intro", "verse", "interlude")]
    chorus_vals = [r["intensity"] for r in section_rows if r["role"] in ("chorus", "final_chorus", "solo_break", "coda_chorus")]
    if verse_vals and chorus_vals and (sum(verse_vals) / len(verse_vals)) >= (sum(chorus_vals) / len(chorus_vals)):
        for r in section_rows:
            if r["role"] in ("chorus", "final_chorus"):
                r["intensity"] = max(r["intensity"], 1.06)
            elif r["role"] == "verse":
                r["intensity"] = min(r["intensity"], 0.74)

    # Link repeated choruses via similarity_group or pitch-chroma cosine >= 0.82
    motif_id = 1
    chorus_anchors: list[tuple[int, str | None, list[float]]] = []
    for row in section_rows:
        if row["role"] in ("chorus", "final_chorus", "coda_chorus"):
            matched = None
            for mid, sgrp, ch in chorus_anchors:
                if (row["similarity_group"] and row["similarity_group"] == sgrp) or _cosine(row["chroma"], ch) >= 0.82:
                    matched = mid
                    break
            if matched is None:
                row["motif_group_id"] = f"C{motif_id}"
                chorus_anchors.append((motif_id, row["similarity_group"], row["chroma"]))
                motif_id += 1
            else:
                row["motif_group_id"] = f"C{matched}"
        else:
            row["motif_group_id"] = f"S{row['index'] + 1}"
    return section_rows, first_wb, last_wb


def _extract_full_song_cues(
    analysis: dict,
    sections: list[dict],
    *,
    offset_ms: float,
    work_beat_ms: float,
    phase_b: int,
    audio_shift_ms: float,
    grid_div: int,
) -> tuple[dict[int, dict], int, set[int], set[int]]:
    """Extract real audible musical cues on sub-beat ticks with phrase-break & strict pickup detection."""
    candidates = [c for c in analysis.get("candidates", ()) if isinstance(c, dict)]
    if not sections:
        return {}, 0, set(), set()

    sfx_cutoff_ms = float(sections[0].get("sfx_cutoff_ms") or 0.0)
    first_wb = sections[0]["start_wb"]
    is_instrumental = bool(sections[0].get("is_instrumental", False))

    def section_at_wb(wb: float) -> dict:
        for sec in sections:
            if sec["start_wb"] <= wb < sec["end_wb"]:
                return sec
        return sections[-1]

    cues: dict[int, dict] = {}
    vocal_events: list[tuple[int, float, float]] = []  # (q, dur_wb, strength)
    inst_lead_events: list[tuple[int, float, float]] = []

    for c in candidates:
        voice = str(c.get("voice") or "other")
        is_mix_trans = _is_mix_transient(c)
        is_mix_pitch = voice == "mix" and not is_mix_trans
        st = _safe_float(c.get("strength"), 0.0)
        raw_start = _safe_float(c.get("start"), 0.0)
        start_ms = raw_start - audio_shift_ms
        if sfx_cutoff_ms > 0.0 and start_ms < sfx_cutoff_ms:
            continue
        end_ms = _safe_float(c.get("end"), raw_start) - audio_shift_ms
        wb = (start_ms - offset_ms) / work_beat_ms
        if wb < max(-0.1, first_wb - 0.15):
            continue
        sec = section_at_wb(wb)
        quiet_relax = 0.12 if sec["role"] in ("quiet_intro", "outro", "interlude") else 0.0

        min_st = {
            "vocals": max(0.30, 0.36 - quiet_relax),
            "drums": max(0.34, 0.48 - quiet_relax),
            "bass": max(0.42, 0.55 - quiet_relax),
            "guitar": max(0.46, 0.65 - quiet_relax),
            "piano": max(0.46, 0.65 - quiet_relax),
        } if grid_div == 4 else {
            "piano": max(0.32, 0.42 - quiet_relax),
            "drums": max(0.36, 0.50 - quiet_relax),
            "vocals": max(0.34, 0.45 - quiet_relax),
            "bass": max(0.38, 0.50 - quiet_relax),
            "guitar": max(0.40, 0.55 - quiet_relax),
            "other": max(0.58, 0.76 - quiet_relax),
        }
        if grid_div == 4 and voice == "other":
            continue
        if is_mix_trans:
            threshold = max(0.38, 0.50 - quiet_relax) if grid_div == 4 else max(0.36, 0.48 - quiet_relax)
        elif is_mix_pitch:
            threshold = max(0.36, 0.48 - quiet_relax) if grid_div == 4 else max(0.34, 0.44 - quiet_relax)
        else:
            threshold = min_st.get(voice, 0.90)
        if st < threshold:
            continue

        dur_wb = max(0.0, (end_ms - start_ms) / work_beat_ms)
        tick = round(wb * grid_div)
        if tick < 0:
            continue
        if grid_div == 4:
            # Keep true 1/4-beat syncopated vocal/mix melody syllables on their exact odd tick!
            t2 = round(wb * 2.0) * 2
            if voice in ("guitar", "piano", "bass"):
                tick = max(0, t2)
            elif voice == "vocals" or is_mix_pitch:
                if abs(wb - t2 * 0.25) <= 0.10:
                    tick = max(0, t2)
                else:
                    is_ch_role = sec["role"] in ("chorus", "final_chorus", "pre_chorus", "coda_chorus")
                    sync_floor = (0.55 if is_ch_role else 0.66) if is_mix_pitch else (0.50 if is_ch_role else 0.64)
                    if st < sync_floor:
                        continue
            elif abs(wb - t2 * 0.25) <= 0.16:
                tick = max(0, t2)
            elif (voice != "drums" and not is_mix_trans) or st < 0.52:
                continue

        slot = cues.setdefault(tick, {
            "tick": tick,
            "wb": tick / float(grid_div),
            "voices": set(),
            "max_strength": 0.0,
            "vocal_strength": 0.0,
            "drum_strength": 0.0,
            "piano_strength": 0.0,
            "guitar_strength": 0.0,
            "bass_dur_wb": 0.0,
            "vocal_dur_wb": 0.0,
            "piano_dur_wb": 0.0,
            "guitar_dur_wb": 0.0,
            "pitched_count": 0,
            "pitches": [],
            "piano_notes": [],
            "vocal_notes": [],
            "recovered": False,
        })
        slot["voices"].add(voice)
        slot["max_strength"] = max(slot["max_strength"], st)
        pit_val = _safe_float(c.get("pitch"), 68.0) if c.get("pitch") is not None else None
        if voice == "vocals":
            slot["vocal_strength"] = max(slot["vocal_strength"], st)
            slot["vocal_dur_wb"] = max(slot["vocal_dur_wb"], dur_wb)
            slot["vocal_notes"].append((pit_val if pit_val is not None else 64.0, dur_wb, st))
            vocal_events.append((tick, dur_wb, st))
        elif voice == "drums" or is_mix_trans:
            slot["drum_strength"] = max(slot["drum_strength"], st)
        elif is_mix_pitch:
            slot["pitched_count"] += 1
            if pit_val is not None and pit_val < 55.0:
                slot["bass_dur_wb"] = max(slot["bass_dur_wb"], dur_wb)
            if (pit_val is not None and pit_val >= 55.0 and dur_wb >= 0.35) or st >= 0.52:
                slot["vocal_strength"] = max(slot["vocal_strength"], st)
                slot["vocal_dur_wb"] = max(slot["vocal_dur_wb"], dur_wb)
                slot["vocal_notes"].append((pit_val if pit_val is not None else 64.0, dur_wb, st))
                vocal_events.append((tick, dur_wb, st))
            if pit_val is not None and pit_val >= 60.0 and st >= 0.48:
                slot["piano_strength"] = max(slot["piano_strength"], st)
                slot["piano_dur_wb"] = max(slot["piano_dur_wb"], dur_wb)
                slot["piano_notes"].append((pit_val, dur_wb, st))
                inst_lead_events.append((tick, dur_wb, st))
        elif voice == "piano":
            slot["piano_strength"] = max(slot["piano_strength"], st)
            slot["piano_dur_wb"] = max(slot["piano_dur_wb"], dur_wb)
            slot["piano_notes"].append((pit_val if pit_val is not None else 72.0, dur_wb, st))
            slot["pitched_count"] += 1
            inst_lead_events.append((tick, dur_wb, st))
        elif voice == "bass":
            slot["bass_dur_wb"] = max(slot["bass_dur_wb"], dur_wb)
            slot["pitched_count"] += 1
        elif voice == "guitar":
            slot["guitar_strength"] = max(slot["guitar_strength"], st)
            slot["guitar_dur_wb"] = max(slot["guitar_dur_wb"], dur_wb)
            slot["pitched_count"] += 1
            inst_lead_events.append((tick, dur_wb, st))
        elif voice == "other":
            slot["pitched_count"] += 1
        if pit_val is not None:
            slot["pitches"].append(pit_val)

    # Zero-Dropout Watchdog: guarantee every audible 4-beat bar has >= 2 cues
    first_wb = sections[0]["start_wb"]
    last_wb = sections[-1]["end_wb"]
    bar_start = phase_b + 4 * max(0, math.floor((first_wb - phase_b) / 4.0))
    recovered_bars = 0
    raw_by_bar: dict[int, list[dict]] = defaultdict(list)
    for c in candidates:
        st = _safe_float(c.get("strength"), 0.0)
        if st < 0.25:
            continue
        start_ms = _safe_float(c.get("start"), 0.0) - audio_shift_ms
        if sfx_cutoff_ms > 0.0 and start_ms < sfx_cutoff_ms:
            continue
        wb = (start_ms - offset_ms) / work_beat_ms
        if wb < max(-0.1, first_wb - 0.15):
            continue
        b_idx = math.floor((wb - phase_b) / 4.0)
        raw_by_bar[b_idx].append(c)

    first_bar = math.floor((bar_start - phase_b) / 4.0)
    last_bar = math.ceil((last_wb - phase_b) / 4.0)
    for b_idx in range(first_bar, last_bar):
        b0_wb = phase_b + b_idx * 4
        b1_wb = b0_wb + 4
        t0 = max(0, round(b0_wb * grid_div))
        t1 = max(t0 + 1, round(b1_wb * grid_div))
        existing = [t for t in cues if t0 <= t < t1]
        raw_bar = sorted(raw_by_bar.get(b_idx, ()), key=lambda x: -_safe_float(x.get("strength"), 0.0))
        if len(raw_bar) >= 2 and len(existing) < 2:
            recovered_bars += 1
            for rc in raw_bar:
                wb = (_safe_float(rc.get("start"), 0.0) - audio_shift_ms - offset_ms) / work_beat_ms
                tk = max(0, round(wb * (grid_div // 2 if grid_div >= 4 else grid_div)) * (2 if grid_div >= 4 else 1))
                if tk in cues:
                    continue
                voice = str(rc.get("voice") or "other")
                st = _safe_float(rc.get("strength"), 0.4)
                cues[tk] = {
                    "tick": tk,
                    "wb": tk / float(grid_div),
                    "voices": {voice},
                    "max_strength": st,
                    "vocal_strength": st if voice == "vocals" else 0.0,
                    "drum_strength": st if voice == "drums" else 0.0,
                    "piano_strength": st if voice == "piano" else 0.0,
                    "guitar_strength": st if voice == "guitar" else 0.0,
                    "bass_dur_wb": 0.0,
                    "vocal_dur_wb": 0.0,
                    "piano_dur_wb": 0.0,
                    "guitar_dur_wb": 0.0,
                    "pitched_count": 1,
                    "pitches": [_safe_float(rc.get("pitch"), 60.0)] if rc.get("pitch") is not None else [],
                    "piano_notes": [],
                    "vocal_notes": [],
                    "recovered": True,
                }
                if sum(1 for t in cues if t0 <= t < t1) >= 2:
                    break

    # 2) Musical phrase clustering ("句中不断、句间断") & strict post-silence pickups
    lead_events = (
        sorted(vocal_events, key=lambda item: item[0])
        if (not is_instrumental and vocal_events)
        else sorted(inst_lead_events, key=lambda item: item[0])
    )
    phrase_break_ticks: set[int] = set()
    pickup_ticks: set[int] = set()
    if lead_events:
        phrases: list[list[tuple[int, float, float]]] = [[lead_events[0]]]
        prev_wb0 = lead_events[0][0] / float(grid_div)
        phrase_start_wb = prev_wb0
        phrase_end_wb = prev_wb0 + lead_events[0][1]
        phrase_sec_idx = section_at_wb(prev_wb0)["index"]
        for ev in lead_events[1:]:
            ev_wb = ev[0] / float(grid_div)
            ev_sec_idx = section_at_wb(ev_wb)["index"]
            gap = ev_wb - phrase_end_wb
            if (
                ev_sec_idx != phrase_sec_idx
                or gap >= 1.25
                or (ev_wb - phrase_start_wb) >= 16.0
            ):
                phrases.append([ev])
                phrase_start_wb = ev_wb
                phrase_end_wb = ev_wb + ev[1]
                phrase_sec_idx = ev_sec_idx
            else:
                phrases[-1].append(ev)
                phrase_end_wb = max(phrase_end_wb, ev_wb + ev[1])

        def _q_even(q_val: int) -> int:
            return max(0, 2 * round(q_val / 2.0)) if grid_div == 4 else max(0, q_val)

        for prev_p, next_p in zip(phrases, phrases[1:]):
            prev_last_tk = prev_p[-1][0]
            prev_end_tk = max(prev_last_tk, round((prev_p[-1][0] / float(grid_div) + prev_p[-1][1]) * grid_div))
            next_start_tk = next_p[0][0]
            if next_start_tk > prev_last_tk:
                break_tk = _q_even(max(prev_last_tk, next_start_tk - 2))
                if break_tk > prev_last_tk and break_tk < next_start_tk:
                    phrase_break_ticks.add(break_tk)
                else:
                    phrase_break_ticks.add(_q_even(next_start_tk))
                if next_start_tk - prev_end_tk >= grid_div:
                    phrase_break_ticks.add(_q_even(max(prev_last_tk + 2, prev_end_tk)))

        # Pickups ONLY after a genuine long rest (>= 1.5b) immediately before a section downbeat or >= 2.0b rest
        prev_end_wb = -10.0
        for tk, dur_wb, _st in lead_events:
            wb = tk / float(grid_div)
            gap = wb - prev_end_wb
            if gap >= 1.50:
                next_db = phase_b + 4 * math.ceil((wb - phase_b + 0.05) / 4.0)
                sec_next = section_at_wb(next_db)
                is_sec_lead = abs(next_db - sec_next["start_wb"]) <= 0.5
                if 0.75 <= (next_db - wb) <= 2.0 and (is_sec_lead or gap >= 2.0):
                    cluster = [
                        vtk for vtk, _vd, _vs in lead_events
                        if wb - 0.01 <= (vtk / float(grid_div)) < next_db - 0.20
                    ]
                    for vtk in cluster[-3:]:
                        pickup_ticks.add(vtk)
            prev_end_wb = max(prev_end_wb, wb + dur_wb)

    return cues, recovered_bars, pickup_ticks, phrase_break_ticks


def _detect_legato_archetype(cues: dict[int, dict]) -> str:
    """Classify song-level acoustic personality so each song gets a distinct legato vocabulary."""
    vals = list(cues.values())
    piano_cnt = sum(1 for c in vals if "piano" in c["voices"])
    piano_sus = sum(1 for c in vals if "piano" in c["voices"] and c.get("piano_dur_wb", 0.0) >= 0.85)
    guitar_cnt = sum(1 for c in vals if "guitar" in c["voices"])
    guitar_sus = sum(1 for c in vals if "guitar" in c["voices"] and c.get("guitar_dur_wb", 0.0) >= 0.85)
    drum_cnt = sum(1 for c in vals if "drums" in c["voices"])
    vocal_cnt = sum(1 for c in vals if "vocals" in c["voices"])
    piano_sus_ratio = piano_sus / max(1, piano_cnt)
    guitar_sus_ratio = guitar_sus / max(1, guitar_cnt)
    if piano_cnt >= 6 and piano_cnt >= 1.8 * max(1, drum_cnt) and piano_sus_ratio >= 0.28:
        return "piano_arpeggio"
    if guitar_cnt >= 6 and guitar_sus_ratio >= 0.35 and drum_cnt >= max(1, vocal_cnt // 10):
        return "guitar_folk"
    return "dramatic_ballad"


def _has_musical_candidates(analysis: dict | None) -> bool:
    if not isinstance(analysis, dict):
        return False
    return any(isinstance(c, dict) for c in (analysis.get("candidates") or ()))


def _extract_section_acoustic_profile(
    sec_cands: list[dict],
    dur_s: float,
    *,
    work_beat_ms: float,
    audio_shift_ms: float = 0.0,
) -> dict:
    """Summarize stem balance and real sustain proportion for one section."""
    safe_dur = max(1.0, float(dur_s))
    safe_wb = max(1.0, float(work_beat_ms))
    mix_mode = _is_mix_only(sec_cands) if sec_cands else False
    vc: Counter[str] = Counter()
    pitched_total = 0
    sustained_total = 0
    for c in sec_cands:
        voice = str(c.get("voice") or "other")
        vc[voice] += 1
        st = _safe_float(c.get("strength"), 0.0)
        start_ms = _safe_float(c.get("start"), 0.0) - audio_shift_ms
        end_ms = _safe_float(c.get("end"), start_ms + audio_shift_ms) - audio_shift_ms
        dur_wb = max(0.0, (end_ms - start_ms) / safe_wb)
        is_pitched_stem = (
            (mix_mode and not _is_mix_transient(c) and st >= 0.42)
            or (voice in ("vocals", "piano", "guitar", "bass") and st >= 0.36)
        )
        if is_pitched_stem:
            pitched_total += 1
            if dur_wb >= 0.75:
                sustained_total += 1
    vocal_rate = vc["vocals"] / safe_dur
    drum_rate = (
        sum(1 for c in sec_cands if _is_mix_transient(c)) / safe_dur
        if mix_mode
        else vc["drums"] / safe_dur
    )
    piano_rate = vc["piano"] / safe_dur
    guitar_rate = vc["guitar"] / safe_dur
    bass_rate = vc["bass"] / safe_dur
    mel_rate = (
        sum(1 for c in sec_cands if not _is_mix_transient(c)) / safe_dur
        if mix_mode
        else (vc["piano"] + vc["guitar"] + vc["other"]) / safe_dur
    )
    return {
        "mix_mode": mix_mode,
        "vocal_rate": round(vocal_rate, 3),
        "drum_rate": round(drum_rate, 3),
        "piano_rate": round(piano_rate, 3),
        "guitar_rate": round(guitar_rate, 3),
        "bass_rate": round(bass_rate, 3),
        "mel_rate": round(mel_rate, 3),
        "total_rate": round(len(sec_cands) / safe_dur, 3),
        "sustain_ratio": round(sustained_total / max(1, pitched_total), 3) if pitched_total else 0.0,
    }


def _choose_section_style(role: str, profile: dict | None, *, keys: int) -> str:
    """Choose a distinct, music-driven section choreography vocabulary."""
    del keys  # All styles adapt ergonomically to 6-10K in lane generation.
    prof = profile or {}
    vocal_rate = _safe_float(prof.get("vocal_rate"), 0.0)
    drum_rate = _safe_float(prof.get("drum_rate"), 0.0)
    piano_rate = _safe_float(prof.get("piano_rate"), 0.0)
    guitar_rate = _safe_float(prof.get("guitar_rate"), 0.0)
    sustain_ratio = _safe_float(prof.get("sustain_ratio"), 0.0)
    hold_ratio = _safe_float(prof.get("hold_ratio"), sustain_ratio)
    has_stems = bool(prof.get("has_stems", False))

    if role in ("quiet_intro", "outro"):
        return "sparse_melody"
    if role == "pre_chorus":
        return "build_up"
    if role == "interlude":
        if has_stems:
            if piano_rate >= 0.45 and piano_rate >= guitar_rate * 1.15:
                return "piano_arp"
            if guitar_rate >= 0.45 and guitar_rate >= piano_rate * 0.9:
                return "guitar_fingerpick_flow"
            if drum_rate >= 0.55 and sustain_ratio < 0.40:
                return "light_split_pulse"
            return "sparse_melody"
        return "gentle_duo_hold" if hold_ratio >= 0.42 else "sparse_melody"
    if role == "verse":
        if has_stems:
            if sustain_ratio >= 0.48 and (vocal_rate >= 0.55 or piano_rate >= 0.55) and drum_rate < 0.65:
                return "gentle_duo_hold"
            if guitar_rate >= 0.45 and guitar_rate >= drum_rate * 0.75:
                return "guitar_fingerpick_flow"
            if drum_rate >= 0.55 and drum_rate >= guitar_rate * 1.1:
                return "light_split_pulse"
            return "sparse_ballad_rice"
        # Chart-only fallback (fast_timing_only / no Demucs candidates)
        if hold_ratio >= 0.50:
            return "gentle_duo_hold"
        if _safe_float(prof.get("density"), 0.0) >= 4.2:
            return "light_split_pulse"
        return "sparse_ballad_rice"
    if has_stems and drum_rate >= 1.1 and sustain_ratio < 0.35 and drum_rate >= max(0.3, vocal_rate * 0.85):
        return "hybrid_release"
    return "sculptural_release"


def _non_chorus_lane_prefs(
    sec_style: str,
    *,
    keys: int,
    left_list: list[int],
    right_list: list[int],
    center: int,
    flip: bool,
    local_slot: int,
    ev_idx: int,
    mel_cursor: int,
    is_harmonic_db: bool,
    sec_progress: float = 0.0,
) -> list[int]:
    """Generate light, musical, non-chorus lane choreography for 6-10K."""
    bass_h = left_list if not flip else right_list
    mel_h = right_list if not flip else left_list
    inner_lo = 1 if keys >= 7 else 0
    inner_hi = keys - 2 if keys >= 7 else keys - 1
    inner_span = max(1, inner_hi - inner_lo + 1)

    if sec_style == "sparse_melody":
        # Airy pitch-guided single melody near center/inner lanes — no outer pinky walls!
        lead = max(inner_lo, min(inner_hi, mel_cursor))
        if ev_idx % 2 == 1 and lead == mel_cursor:
            lead = inner_lo + ((lead - inner_lo + (1 if not flip else -1)) % inner_span)
        alt_h = left_list if lead > center else right_list
        alt = alt_h[len(alt_h) // 2]
        return [lead, alt, center]
    if sec_style == "guitar_fingerpick_flow":
        # Smooth adjacent rolling fingerpick contour (0-1-2-1) + warm opposite-hand root anchor.
        pick_hand = mel_h if (local_slot < 4 or keys <= 6) else bass_h
        walk = pick_hand[-3:] if len(pick_hand) >= 3 else pick_hand
        if flip:
            walk = list(reversed(walk))
        cycle = walk + (list(reversed(walk[1:-1])) if len(walk) >= 3 else [])
        lead = cycle[local_slot % max(1, len(cycle))]
        opp_hand = bass_h if pick_hand is mel_h else mel_h
        root = opp_hand[0 if not flip else -1] if is_harmonic_db or local_slot in (0, 4) else opp_hand[len(opp_hand) // 2]
        adj = walk[(local_slot + 1) % max(1, len(walk))]
        return [lead, root, adj]
    if sec_style == "light_split_pulse":
        # Crisp alternating left/right groove with balanced inner-to-mid motion.
        l_mid = left_list[min(len(left_list) - 1, max(0, len(left_list) - 1 - (local_slot % len(left_list))))]
        r_mid = right_list[local_slot % len(right_list)]
        first, second = (l_mid, r_mid) if ((ev_idx + local_slot) % 2 == 0) ^ flip else (r_mid, l_mid)
        return [first, second, center]
    if sec_style == "gentle_duo_hold":
        # Calm poetic bass-anchor + smooth opposite-hand singing melody (strictly lighter than chorus).
        bass_l = bass_h[0 if not flip else -1] if is_harmonic_db else bass_h[-1 if not flip else 0]
        walk_len = max(1, len(mel_h))
        osc = list(range(walk_len)) + list(range(walk_len - 2, 0, -1))
        mel_l = mel_h[osc[local_slot % len(osc)]]
        return [mel_l, bass_l, mel_h[(osc[local_slot % len(osc)] + 1) % walk_len]]
    if sec_style == "build_up":
        # Pre-chorus tension ramp: start inward near center, expand gradually outward toward chorus drop.
        max_spread = max(1, keys // 2)
        spread = max(1, min(max_spread, 1 + int(round(sec_progress * (max_spread - 1)))))
        lw = max(0, center - spread)
        rw = min(keys - 1, center + spread)
        first, second = (lw, rw) if (ev_idx % 2 == 0) ^ flip else (rw, lw)
        return [first, second, center, max(0, min(keys - 1, (center - 1) if first > center else (center + 1)))]
    if sec_style == "piano_arp":
        walk = [i for i in range(inner_lo, inner_hi + 1)]
        cycle = walk + list(reversed(walk[1:-1])) if len(walk) >= 3 else walk
        if flip:
            cycle = list(reversed(cycle))
        lead = cycle[local_slot % max(1, len(cycle))]
        opp = left_list[0] if lead > center else right_list[-1]
        return [lead, opp, cycle[(local_slot + 1) % max(1, len(cycle))]]
    # sparse_ballad_rice (default gentle verse): clean light inner-mid alternation!
    l_pool = [l for l in left_list if inner_lo <= l <= inner_hi] or left_list
    r_pool = [l for l in right_list if inner_lo <= l <= inner_hi] or right_list
    la = l_pool[local_slot % len(l_pool)]
    ra = r_pool[(local_slot + (1 if flip else 0)) % len(r_pool)]
    first, second = (la, ra) if (ev_idx % 2 == 0) ^ flip else (ra, la)
    return [first, second, center]


def _choose_bar_idiom(
    bar_cues: list[dict],
    *,
    keys: int,
    archetype: str,
    role: str,
    sec_style: str = "sculptural_release",
    prev_idiom: str | None,
    prev2_idiom: str | None,
    motif_key: tuple[str, int],
    motif_memory: dict[tuple[str, int], str],
    bar_idx: int,
) -> str:
    """Select an expressive bar idiom directly from this bar's real stems and keycount ergonomics."""
    is_ch = role in ("chorus", "final_chorus", "coda_chorus")
    if is_ch and motif_key in motif_memory:
        return motif_memory[motif_key]

    piano_cnt = sum(1 for c in bar_cues if "piano" in c["voices"])
    piano_pitches = {
        round(p[0]) for c in bar_cues for p in (c.get("piano_notes") or ())
    }
    vocal_cnt = sum(1 for c in bar_cues if "vocals" in c["voices"])
    drum_cnt = sum(1 for c in bar_cues if "drums" in c["voices"])
    sus_cnt = sum(
        1 for c in bar_cues
        if c.get("bass_dur_wb", 0.0) >= 1.2 or c.get("guitar_dur_wb", 0.0) >= 1.2 or c.get("piano_dur_wb", 0.0) >= 1.2
    )

    scores: dict[str, float] = {}
    if piano_cnt >= 2:
        scores["piano_arp"] = (
            1.8 * piano_cnt + 1.2 * len(piano_pitches)
            + (3.2 if archetype == "piano_arpeggio" else 0.0)
        )
    if vocal_cnt >= 3:
        scores["vocal_ribbon"] = (
            1.05 * vocal_cnt
            + (1.8 if archetype == "guitar_folk" else 0.6)
        )
    scores["scissor_relay"] = (
        1.45 * drum_cnt + 0.55 * min(vocal_cnt, 6)
        + (2.2 if archetype == "guitar_folk" else 0.9)
    )
    if sec_style == "hybrid_release" or (is_ch and drum_cnt >= max(2, vocal_cnt)):
        scores["hybrid_pulse"] = (
            1.75 * drum_cnt + 0.5 * vocal_cnt
            + (3.4 if sec_style == "hybrid_release" else 1.2)
        )
    if keys >= 8:
        # Authentic outer pinky/ring independence shines on 8K/9K/10K (strongest on 10K!)
        scores["pinky_indep"] = (
            2.1 * min(sus_cnt, 3)
            + (5.2 if keys == 10 else (2.6 if keys == 8 else 2.2))
            + (2.0 if role in ("chorus", "final_chorus", "pre_chorus", "coda_chorus") else 0.6)
            + (2.2 if role == "final_chorus" else 0.0)
            + (1.0 if bar_idx % 2 == 0 else 0.3)
        )
    if keys % 2 == 0:
        # Even keycounts: signature inner-thumb seam bridge (2-3 / 3-4 / 4-5)
        scores["cross_seam"] = (
            (3.4 if keys == 6 else (2.4 if keys == 8 else 2.1))
            + 1.15 * drum_cnt + 0.65 * vocal_cnt
        )
    else:
        # Odd keycounts: signature center keystone spine (L3 on 7K, L4 on 9K)
        scores["center_ripple"] = (
            (3.0 if keys == 7 else 2.9)
            + 1.0 * sus_cnt + 0.7 * vocal_cnt
        )
    if role in ("chorus", "final_chorus", "coda_chorus", "pre_chorus"):
        # Release-to-press seesaw handover over sustained spine rails
        scores["seesaw_handover"] = (
            2.2 * min(sus_cnt, 4)
            + 0.75 * vocal_cnt
            + (3.8 if role == "final_chorus" else 2.6)
            + (1.5 if archetype in ("guitar_folk", "dramatic_ballad") else 0.8)
        )

    for k in list(scores):
        if k == prev_idiom:
            scores[k] -= 4.2
        elif k == prev2_idiom:
            scores[k] -= 1.8

    chosen = max(scores.items(), key=lambda item: (item[1], item[0]))[0]
    if is_ch:
        motif_memory[motif_key] = chosen
    return chosen


def _build_stem_evidence_index(
    analysis: dict | None,
    event_times: list[int],
    *,
    local_clock,
    audio_shift_ms: float,
) -> tuple[dict[int, dict], list[int], set[int], str]:
    """Index real audio candidates onto event timestamps, phrase breaks, and pickups."""
    import bisect

    if not _has_musical_candidates(analysis):
        return {}, [], set(), "dramatic_ballad"

    raw_cands = [
        c for c in (analysis.get("candidates") or ())
        if isinstance(c, dict) and _safe_float(c.get("strength"), 0.0) >= 0.28
    ]
    if not raw_cands:
        return {}, [], set(), "dramatic_ballad"

    mix_mode = _is_mix_only(raw_cands)
    timed_cands: list[tuple[float, float, str, float, float | None, bool]] = []
    for c in raw_cands:
        s_ms = _safe_float(c.get("start"), 0.0) - float(audio_shift_ms)
        e_ms = max(s_ms, _safe_float(c.get("end"), s_ms + float(audio_shift_ms)) - float(audio_shift_ms))
        voice = str(c.get("voice") or "other")
        st = _safe_float(c.get("strength"), 0.0)
        pit = _safe_float(c.get("pitch"), 64.0) if c.get("pitch") is not None else None
        is_mt = _is_mix_transient(c) if mix_mode else False
        timed_cands.append((s_ms, e_ms, voice, st, pit, is_mt))
    timed_cands.sort(key=lambda item: item[0])
    starts = [item[0] for item in timed_cands]

    ev_cues: dict[int, dict] = {}
    for t_ms in event_times:
        _off_l, wb_l = local_clock(t_ms)
        tol_ms = max(45.0, min(95.0, 0.22 * wb_l))
        lo = bisect.bisect_left(starts, t_ms - tol_ms)
        hi = bisect.bisect_right(starts, t_ms + tol_ms)
        if lo >= hi:
            continue
        voices: set[str] = set()
        vocal_dur = drum_st = piano_dur = guitar_dur = bass_dur = mix_pitch_dur = 0.0
        vocal_st = piano_st = guitar_st = max_st = 0.0
        pitches: list[float] = []
        piano_notes: list[tuple[float, float, float]] = []
        for s_ms, e_ms, voice, st, pit, is_mt in timed_cands[lo:hi]:
            dur_wb = max(0.0, (e_ms - s_ms) / max(1.0, wb_l))
            voices.add(voice)
            max_st = max(max_st, st)
            if voice == "vocals":
                vocal_st = max(vocal_st, st)
                vocal_dur = max(vocal_dur, dur_wb)
            elif voice == "drums" or is_mt:
                drum_st = max(drum_st, st)
            elif voice == "piano":
                piano_st = max(piano_st, st)
                piano_dur = max(piano_dur, dur_wb)
                piano_notes.append((pit if pit is not None else 72.0, dur_wb, st))
            elif voice == "guitar":
                guitar_st = max(guitar_st, st)
                guitar_dur = max(guitar_dur, dur_wb)
            elif voice == "bass":
                bass_dur = max(bass_dur, dur_wb)
            elif mix_mode and not is_mt:
                mix_pitch_dur = max(mix_pitch_dur, dur_wb)
                if pit is not None and pit >= 55.0 and dur_wb >= 0.35:
                    vocal_st = max(vocal_st, st)
                    vocal_dur = max(vocal_dur, dur_wb)
                if pit is not None and pit >= 60.0 and st >= 0.45:
                    piano_st = max(piano_st, st)
                    piano_dur = max(piano_dur, dur_wb)
                    piano_notes.append((pit, dur_wb, st))
            if pit is not None:
                pitches.append(pit)
        sustained_dur = max(vocal_dur, piano_dur, guitar_dur, bass_dur, mix_pitch_dur)
        has_harmonic = bool(
            (voices & {"vocals", "piano", "guitar", "bass"})
            or (mix_mode and mix_pitch_dur > 0.0)
        )
        is_drum_only = (drum_st >= 0.38) and not has_harmonic
        ev_cues[t_ms] = {
            "voices": voices,
            "max_strength": max_st,
            "vocal_strength": vocal_st,
            "drum_strength": drum_st,
            "piano_strength": piano_st,
            "guitar_strength": guitar_st,
            "vocal_dur_wb": vocal_dur,
            "piano_dur_wb": piano_dur,
            "guitar_dur_wb": guitar_dur,
            "bass_dur_wb": bass_dur,
            "mix_pitch_dur_wb": mix_pitch_dur,
            "sustained_dur_wb": sustained_dur,
            "has_sustained_stem": sustained_dur >= 0.75,
            "has_harmonic": has_harmonic,
            "is_drum_only": is_drum_only,
            "pitches": pitches,
            "piano_notes": piano_notes,
        }

    # Phrase breaks & early lead-in pickups from vocal/lead stream
    lead_events = [
        (s_ms, e_ms)
        for s_ms, e_ms, voice, st, _pit, is_mt in timed_cands
        if (voice == "vocals" and st >= 0.36)
        or (mix_mode and not is_mt and st >= 0.48)
    ]
    if not lead_events:
        lead_events = [
            (s_ms, e_ms)
            for s_ms, e_ms, voice, st, _pit, _is_mt in timed_cands
            if voice in ("piano", "guitar") and st >= 0.42
        ]
    phrase_breaks_ms: list[int] = []
    pickup_times_ms: set[int] = set()
    if lead_events:
        prev_end = lead_events[0][1]
        for s_ms, e_ms in lead_events[1:]:
            _off_l, wb_l = local_clock(round(s_ms))
            gap = s_ms - prev_end
            if gap >= 1.25 * wb_l:
                brk = round(max(prev_end + 40.0, s_ms - 0.25 * wb_l))
                if brk > prev_end and brk < s_ms:
                    phrase_breaks_ms.append(brk)
                else:
                    phrase_breaks_ms.append(round(s_ms))
                if gap >= 1.65 * wb_l:
                    for ev_t in event_times:
                        if s_ms - 60.0 <= ev_t <= s_ms + 1.25 * wb_l:
                            pickup_times_ms.add(ev_t)
            prev_end = max(prev_end, e_ms)

    archetype = _detect_legato_archetype(ev_cues) if ev_cues else "dramatic_ballad"
    return ev_cues, sorted(set(phrase_breaks_ms)), pickup_times_ms, archetype


def _compute_sustain_score(
    n_o: Note,
    *,
    cue: dict | None,
    has_real_stems: bool,
    role: str,
    sec_style: str,
    best_dur_wb: float,
    wb_g: float,
    is_db: bool,
    is_bt: bool,
    chord_rank: int,
    prev_gap_wb: float,
    next_gap_wb: float,
    is_pickup: bool,
    raw_hold_ms: int,
) -> float:
    """Score how musically natural it is for this note to sustain as an LN."""
    score = 0.0
    if has_real_stems and cue is not None:
        sus_dur = _safe_float(cue.get("sustained_dur_wb"), 0.0)
        if cue.get("is_drum_only"):
            score -= 1.65
        elif sus_dur >= 1.25:
            score += 1.65 + min(0.75, (sus_dur - 1.25) * 0.35)
        elif sus_dur >= 0.75:
            score += 0.90 + (sus_dur - 0.75) * 1.1
        elif cue.get("vocal_strength", 0.0) >= 0.36 and cue.get("vocal_dur_wb", 0.0) < 0.45:
            score -= 0.55
        elif not cue.get("has_harmonic"):
            score -= 0.65
    elif has_real_stems:
        # Real stems exist for this song, yet no harmonic sustain matched this hit.
        score -= 0.35

    raw_hold_wb = raw_hold_ms / max(1.0, wb_g)
    if raw_hold_wb >= 0.60:
        score += 0.60 + min(0.55, (raw_hold_wb - 0.60) * 0.25)

    if best_dur_wb >= 1.50:
        score += 0.60
    elif best_dur_wb >= 0.85:
        score += 0.25
    elif best_dur_wb < 0.65:
        score -= 0.50

    if is_db:
        score += 0.80
    elif is_bt:
        score += 0.30

    is_sustained_voice = bool(cue and cue.get("has_sustained_stem"))
    is_chorus_role = role in ("chorus", "final_chorus", "coda_chorus")
    if (not is_chorus_role) and prev_gap_wb < 0.55 and next_gap_wb < 0.55 and not is_sustained_voice:
        score -= 0.70
    if next_gap_wb >= 1.25 and (raw_hold_wb >= 0.55 or (cue and cue.get("sustained_dur_wb", 0.0) >= 0.60)):
        score += 0.70
    if is_pickup and role in ("pre_chorus", "chorus", "verse"):
        score -= 1.35

    if role in ("quiet_intro", "outro"):
        score -= 0.65
    elif role == "verse":
        if sec_style == "gentle_duo_hold":
            score -= 0.25
        elif sec_style == "guitar_fingerpick_flow":
            score -= 0.75
        else:
            score -= 0.90
    elif role == "pre_chorus":
        score -= 0.45
    elif role == "interlude":
        score -= 0.25 if sec_style in ("piano_arp", "gentle_duo_hold") else 0.65
    elif role in ("chorus", "coda_chorus"):
        score += 0.60 if sec_style == "hybrid_release" else 0.85
    elif role == "final_chorus":
        score += 0.80 if sec_style == "hybrid_release" else 1.10

    if role in ("quiet_intro", "outro", "verse", "interlude") and chord_rank >= 2:
        score -= 0.45
    elif role in ("chorus", "final_chorus", "coda_chorus") and chord_rank >= 3:
        score -= 0.20
    return score


def _build_v32_sections(
    event_times: list[int],
    events_at: dict[int, list[Note]],
    *,
    keys: int = 7,
    primary_offset_ms: float,
    primary_work_beat_ms: float,
    structure_report: dict | None = None,
    analysis: dict | None = None,
    audio_shift_ms: float = 0.0,
) -> list[dict]:
    if not event_times:
        return []
    first_ms = event_times[0]
    last_ms = max((n.end for grp in events_at.values() for n in grp), default=event_times[-1])
    end_bound_ms = max(last_ms + round(primary_work_beat_ms), first_ms + round(primary_work_beat_ms * 8))

    has_stems = _has_musical_candidates(analysis)
    raw_cands = [
        c for c in ((analysis or {}).get("candidates") or ())
        if isinstance(c, dict) and _safe_float(c.get("strength"), 0.0) >= 0.28
    ] if has_stems else []

    bounds: list[tuple[int, int, str | None]] = []
    raw_segs = structure_report.get("segments", []) if isinstance(structure_report, dict) else []
    if len(raw_segs) < 2 and isinstance(analysis, dict):
        raw_segs = analysis.get("segments") or (analysis.get("structure") or {}).get("segments") or []
    if len(raw_segs) >= 2:
        pts: list[tuple[int, str | None]] = []
        for seg in raw_segs:
            if not isinstance(seg, dict):
                continue
            s_ms = round(_safe_float(seg.get("start_ms"), first_ms) - float(audio_shift_ms))
            if s_ms < first_ms:
                s_ms = first_ms
            if s_ms >= end_bound_ms:
                continue
            if not pts or s_ms - pts[-1][0] >= round(primary_work_beat_ms * 6):
                pts.append((s_ms, str(seg.get("similarity_group") or "") or None))
        if not pts or pts[0][0] > first_ms:
            pts.insert(0, (first_ms, None))
        for idx, (s_ms, sgrp) in enumerate(pts):
            e_ms = pts[idx + 1][0] if idx + 1 < len(pts) else end_bound_ms
            if e_ms > s_ms:
                bounds.append((s_ms, e_ms, sgrp))
    if not bounds:
        bar_ms = primary_work_beat_ms * 4.0
        chunk_ms = max(4000.0, bar_ms * 8.0)
        cursor = float(first_ms)
        while cursor < end_bound_ms:
            nxt = min(float(end_bound_ms), cursor + chunk_ms)
            if bounds and (end_bound_ms - nxt) < bar_ms * 2.0:
                nxt = float(end_bound_ms)
            bounds.append((round(cursor), round(nxt), None))
            if nxt >= end_bound_ms:
                break
            cursor = nxt

    is_inst_song = False
    if has_stems and raw_cands and not _is_mix_only(raw_cands):
        song_dur_s = max(1.0, (end_bound_ms - first_ms) / 1000.0)
        tot_voc = sum(1 for c in raw_cands if str(c.get("voice") or "") == "vocals")
        is_inst_song = (tot_voc / song_dur_s) < 0.15

    rows: list[dict] = []
    for idx, (s_ms, e_ms, sgrp) in enumerate(bounds):
        dur_s = max(1.0, (e_ms - s_ms) / 1000.0)
        sec_times = [t for t in event_times if s_ms <= t < e_ms]
        obj_cnt = sum(len(events_at[t]) for t in sec_times)
        hold_cnt = sum(sum(1 for n in events_at[t] if n.hold) for t in sec_times)
        density = obj_cnt / dur_s
        sec_cands = [
            c for c in raw_cands
            if s_ms - 15.0 <= (_safe_float(c.get("start"), 0.0) - float(audio_shift_ms)) < e_ms - 15.0
        ] if has_stems else []
        prof = (
            _extract_section_acoustic_profile(
                sec_cands, dur_s, work_beat_ms=primary_work_beat_ms, audio_shift_ms=audio_shift_ms,
            )
            if sec_cands
            else {}
        )
        prof["has_stems"] = bool(sec_cands)
        prof["density"] = density
        prof["hold_ratio"] = hold_cnt / max(1, obj_cnt)
        rows.append({
            "index": idx,
            "start_ms": s_ms,
            "end_ms": e_ms,
            "start_wb": (s_ms - primary_offset_ms) / primary_work_beat_ms,
            "end_wb": (e_ms - primary_offset_ms) / primary_work_beat_ms,
            "density": density,
            "hold_ratio": prof["hold_ratio"],
            "similarity_group": sgrp,
            "motif_group_id": sgrp or f"S{idx + 1}",
            "chorus_tier": 0,
            "is_instrumental": is_inst_song,
            "acoustic_profile": prof,
        })

    densities = sorted(r["density"] for r in rows)
    med_d = densities[len(densities) // 2]
    max_d = max(densities) or 1.0
    n_sec = len(rows)
    for idx, row in enumerate(rows):
        d_norm = row["density"] / max_d
        prof = row["acoustic_profile"]
        low_vocal = bool(prof.get("has_stems") and not prof.get("mix_mode") and not is_inst_song and prof.get("vocal_rate", 0.0) < 0.25)
        if idx == 0 and d_norm < 0.72:
            role, intensity = "quiet_intro", 0.56
        elif idx == n_sec - 1 and d_norm < 0.68 and n_sec >= 3:
            role, intensity = "outro", 0.55
        elif low_vocal and 0 < idx < n_sec - 1 and d_norm < 0.78:
            role, intensity = "interlude", 0.72
        elif (
            idx + 1 < n_sec
            and rows[idx + 1]["density"] >= row["density"] * 1.25
            and row["density"] >= med_d * 0.75
            and d_norm < 0.88
        ):
            # Keep build-up sections (e.g. PreC2 before a denser Chorus2) airy instead of inflating them as choruses.
            role, intensity = "pre_chorus", 0.88
        elif d_norm >= 0.80 or row["density"] >= med_d * 1.14:
            role, intensity = "chorus", 1.04
        elif idx + 1 < n_sec and row["density"] >= med_d * 0.94 and rows[idx + 1]["density"] >= row["density"]:
            role, intensity = "pre_chorus", 0.88
        else:
            role, intensity = "verse", 0.74
        row["role"] = role
        row["intensity"] = intensity

    chorus_idxs = [i for i, r in enumerate(rows) if r["role"] == "chorus"]
    if chorus_idxs:
        peak_idx = max(chorus_idxs, key=lambda i: (rows[i]["density"], i))
        # If the section immediately following the peak chorus (not outro) is still energetic,
        # treat it as the final chorus climax so V32's weakened ending hook gets lifted properly.
        trailing_idx = peak_idx + 1
        if (
            trailing_idx < n_sec
            and rows[trailing_idx]["role"] not in ("outro", "interlude")
            and rows[trailing_idx]["density"] >= med_d * 0.90
            and rows[trailing_idx]["density"] >= max_d * 0.55
        ):
            if trailing_idx not in chorus_idxs:
                chorus_idxs.append(trailing_idx)
                rows[trailing_idx]["role"] = "chorus"
            peak_idx = trailing_idx
        for i in chorus_idxs:
            if i == peak_idx:
                rows[i]["role"] = "final_chorus"
                rows[i]["chorus_tier"] = 3
                rows[i]["intensity"] = 1.20
            elif i > peak_idx:
                rows[i]["role"] = "coda_chorus"
                rows[i]["chorus_tier"] = 1
                rows[i]["intensity"] = 0.98
            else:
                rows[i]["chorus_tier"] = 1 if i == chorus_idxs[0] else 2
                rows[i]["intensity"] = 1.00 if rows[i]["chorus_tier"] == 1 else 1.08

    for row in rows:
        row["section_style"] = _choose_section_style(row["role"], row["acoustic_profile"], keys=keys)
    return rows
