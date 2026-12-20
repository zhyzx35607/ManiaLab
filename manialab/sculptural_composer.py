"""Full-song 6-10K sculptural composition engine for ManiaLab 2.0.

Implements two data-driven compositional dialects mined from real osu!mania 7K/10K
Ranked and Chinese Pop benchmarks:
  - ``legato_release``: Harmonic-bar synced ribbons, 1.0-4.0b organ rails, clean
    anacrusis zero-LN pickups, on-hit releases, and zero choppy 0.5b stubs.
  - ``ranked_peak``: 4-3 split-hand LN walls, 1/8-1/6 diagonal waves, cyclic LN
    weaves, and parallel dump slams with zero <1/2-beat minijacks.
Also exposes ``sculpt_v32_chart`` to refine generated V32/Torosu charts when
``pattern_composer_mode == "sculptural_composer"``.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import math
from typing import Any

from .domain import Note, validate

_HAND_LANES: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {
    6: (tuple(range(0, 3)), tuple(range(3, 6))),
    7: (tuple(range(0, 3)), tuple(range(4, 7))),
    8: (tuple(range(0, 4)), tuple(range(4, 8))),
    9: (tuple(range(0, 4)), tuple(range(5, 9))),
    10: (tuple(range(0, 5)), tuple(range(5, 10))),
}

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
    if type(keys) is not int or keys not in _HAND_LANES:
        raise ValueError("构型作曲仅支持 6–10K 键数")
    left, right = _HAND_LANES[keys]
    center = keys // 2 if keys % 2 == 1 else None
    return set(left), set(right), center


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        out = float(val)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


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


def _snap_ms_to_export_tick(
    time_ms: float, *, offset_ms: float, export_tick_ms: float, min_tick: int = 0,
) -> int:
    idx = max(min_tick, round((time_ms - offset_ms) / export_tick_ms))
    return round(offset_ms + idx * export_tick_ms)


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


def sculpt_v32_chart(
    notes: list[Note],
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    division: int = 12,
    structure_report: dict | None = None,
    stems=None,
    audio=None,
    sample_rate: int = 22050,
    timing_points=(),
    preserve_fln: bool = False,
) -> tuple[list[Note], dict]:
    """Post-process an existing V32/Torosu chart: eliminate rapid minijacks & optionally extend choppy 0.5b holds."""
    del structure_report, stems, audio, sample_rate
    left_set, right_set, _ = _hand_partition(keys)
    hand_width = len(left_set)
    result = sorted(list(notes), key=lambda n: (n.start, n.lane))
    if not result:
        return result, {
            "algorithm": "v32_sculptural_composer_v1",
            "mode": "sculptural_composer",
            "status": "empty_passthrough",
            "objects_before": 0,
            "objects_after": 0,
            "minijack_repairs": 0,
            "legato_extensions": 0,
        }

    beat_ms = 60000.0 / float(bpm)
    for line in timing_points or ():
        if isinstance(line, str):
            f = line.split(",")
            if len(f) >= 7 and f[6].strip() == "1":
                try:
                    bm = float(f[1])
                    if bm > 0 and math.isfinite(bm):
                        beat_ms = bm
                        break
                except ValueError:
                    pass
    work_beat_ms = beat_ms * 0.5 if beat_ms > 630.0 else beat_ms  # double-time ballad check
    min_ioi_ms = round(0.47 * work_beat_ms)
    min_gap_ms = max(75, round(0.24 * work_beat_ms))

    # 1) Eliminate rapid same-lane minijacks (< 0.48 * work_beat_ms) by shifting the second attack
    minijack_repairs = 0
    for idx in range(len(result)):
        cur = result[idx]
        same_lane_prev = max(
            (n.start for j, n in enumerate(result) if j != idx and n.lane == cur.lane and n.start <= cur.start),
            default=-100_000,
        )
        same_lane_prev_end = max(
            (n.end for j, n in enumerate(result) if j != idx and n.lane == cur.lane and n.start < cur.start),
            default=-100_000,
        )
        if cur.start - same_lane_prev >= min_ioi_ms and cur.start - same_lane_prev_end >= min_gap_ms:
            continue

        lh_tot = sum(n.lane in left_set for n in result)
        rh_tot = sum(n.lane in right_set for n in result)
        cands = sorted(
            (l for l in range(keys) if l != cur.lane),
            key=lambda l: (
                abs(l - cur.lane) + (0.6 if ((l in right_set and rh_tot > lh_tot) or (l in left_set and lh_tot > rh_tot)) else 0.0),
                l,
            ),
        )
        for target_lane in cands:
            conflict = False
            for j, other in enumerate(result):
                if j == idx or other.lane != target_lane:
                    continue
                if not (cur.end <= other.start or cur.start >= other.end):
                    conflict = True
                    break
                if abs(other.start - cur.start) < min_ioi_ms:
                    conflict = True
                    break
                if other.end <= cur.start and (cur.start - other.end) < min_gap_ms:
                    conflict = True
                    break
                if cur.end <= other.start and (other.start - cur.end) < min_gap_ms:
                    conflict = True
                    break
            if conflict:
                continue
            # Check hand capacity at cur.start
            act = {other.lane for j, other in enumerate(result) if j != idx and (other.start == cur.start or (other.hold and other.start <= cur.start < other.end))} | {target_lane}
            if len(act & left_set) > hand_width or len(act & right_set) > hand_width:
                continue
            result[idx] = replace(cur, lane=target_lane, raw="")
            minijack_repairs += 1
            break

    # 2) On moderate-density/ballad charts, extend choppy <0.85b holds onto next clean onset (~1.0-1.5b)
    dur_s = max(1.0, (result[-1].end - result[0].start) / 1000.0)
    avg_nps = len(result) / dur_s
    legato_extensions = 0
    if not preserve_fln and work_beat_ms <= 550.0 and avg_nps < 14.0:
        onset_times = sorted({n.start for n in result})
        by_lane: dict[int, list[int]] = defaultdict(list)
        for i, n in enumerate(result):
            by_lane[n.lane].append(i)
        ballad_gap = max(min_gap_ms, round(0.47 * work_beat_ms))
        for i, n in enumerate(tuple(result)):
            if not n.hold:
                continue
            dur_b = (n.end - n.start) / work_beat_ms
            if dur_b >= 0.85:
                continue
            next_same_start = min(
                (result[j].start for j in by_lane[n.lane] if j != i and result[j].start > n.start),
                default=10**9,
            )
            max_end = min(next_same_start - ballad_gap, n.start + round(1.55 * work_beat_ms))
            targets = [t for t in onset_times if n.start + round(0.95 * work_beat_ms) <= t <= max_end]
            if not targets:
                continue
            new_end = targets[0]
            if new_end > n.end:
                result[i] = replace(n, end=new_end, raw="")
                legato_extensions += 1

    result = sorted(result, key=lambda n: (n.start, n.lane))
    val = validate(result, keys)
    report = {
        "algorithm": "v32_sculptural_composer_v1",
        "mode": "sculptural_composer",
        "status": "applied" if (minijack_repairs or legato_extensions) else "surgical_passthrough",
        "objects_before": len(notes),
        "objects_after": len(result),
        "attacks_preserved": True,
        "lanes_reassigned": minijack_repairs,
        "minijack_repairs": minijack_repairs,
        "legato_extensions": legato_extensions,
        "release_handover": {
            "lane_handover_repairs": minijack_repairs,
            "shortened_lns": 0,
            "release_alignments": legato_extensions,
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
    }
    return result, report


def _extract_redlines(timing_points, *, fallback_bpm: float, fallback_offset_ms: float) -> list[tuple[float, float]]:
    lines: list[tuple[float, float]] = []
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
            lines.append((off, beat_ms))
    if not lines:
        bpm = float(fallback_bpm)
        if not math.isfinite(bpm) or bpm <= 0:
            raise ValueError("BPM 必须为正数")
        return [(float(fallback_offset_ms), 60000.0 / bpm)]
    lines.sort(key=lambda item: item[0])
    return lines


def _work_beat_for_raw(raw_beat_ms: float) -> tuple[float, float]:
    raw_bpm = 60000.0 / max(1.0, float(raw_beat_ms))
    mult = 0.5 if raw_bpm >= 200.0 else (2.0 if raw_bpm < 95.0 else 1.0)
    return float(raw_beat_ms) / mult, mult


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


def _tourney_phrase_lanes(
    pattern: str,
    *,
    keys: int,
    ev_in_phrase: int,
    local_slot: int,
    bar_flip: bool,
    is_climax: bool,
    is_harmonic_db: bool,
    releasing_lanes: set[int] | frozenset[int] = frozenset(),
    held_lanes: set[int] | frozenset[int] = frozenset(),
) -> list[int]:
    """Generate clean, breathable, two-hand balanced 6-10K LN-choreography geometries."""
    def mir(l: int) -> int:
        return (keys - 1 - l) if bar_flip else l

    left_l = list(range(0, keys // 2))
    right_l = list(range((keys + 1) // 2, keys))
    left_set = set(left_l)
    right_set = set(right_l)
    center = keys // 2 if keys % 2 == 1 else None
    sub = local_slot % 8

    def same_hand_neighbors(lane: int) -> list[int]:
        out_n: list[int] = []
        for delta in (-1, 1):
            nb = lane + delta
            if 0 <= nb < keys and ((lane in left_set and nb in left_set) or (lane in right_set and nb in right_set)):
                out_n.append(nb)
        return out_n

    def interleave_lr(l_cands: list[int], r_cands: list[int], *, r_first: bool = False) -> list[int]:
        ld: list[int] = []
        rd: list[int] = []
        for x in l_cands:
            if x in left_set and x not in held_lanes and x not in ld:
                ld.append(x)
        for x in r_cands:
            if x in right_set and x not in held_lanes and x not in rd:
                rd.append(x)
        res: list[int] = []
        a_list, b_list = (rd, ld) if r_first else (ld, rd)
        for i in range(max(len(a_list), len(b_list))):
            if i < len(a_list):
                res.append(a_list[i])
            if i < len(b_list):
                res.append(b_list[i])
        return res

    r_first = bool((ev_in_phrase % 2 == 1) ^ bar_flip)
    prefs: list[int] = []
    if pattern == "airy_wave":
        # Clean ExNeko-style spacious alternating melody/chord wave with wide negative space
        l_idx = ev_in_phrase % len(left_l)
        r_idx = (len(right_l) - 1 - (ev_in_phrase % len(right_l))) if not bar_flip else (ev_in_phrase % len(right_l))
        l_alt = left_l[(l_idx + 2) % len(left_l)] if len(left_l) >= 3 else left_l[(l_idx + 1) % len(left_l)]
        r_alt = right_l[(r_idx + 2) % len(right_l)] if len(right_l) >= 3 else right_l[(r_idx + 1) % len(right_l)]
        prefs = interleave_lr([left_l[l_idx], l_alt], [right_l[r_idx], r_alt], r_first=r_first)
        if center is not None and (is_harmonic_db or ev_in_phrase % 3 == 0):
            prefs.insert(min(2, len(prefs)), center)
    elif pattern == "scissor_swap":
        # Crisp release-to-adjacent-press swaps on both hands alternately (clean, never clogged!)
        l_nbs: list[int] = []
        r_nbs: list[int] = []
        for ln in sorted(releasing_lanes):
            for nb in same_hand_neighbors(ln):
                if nb in left_set:
                    l_nbs.append(nb)
                elif nb in right_set:
                    r_nbs.append(nb)
        l_nbs.extend([left_l[(ev_in_phrase + 1) % len(left_l)], left_l[ev_in_phrase % len(left_l)]])
        r_nbs.extend([right_l[(ev_in_phrase + 1) % len(right_l)], right_l[ev_in_phrase % len(right_l)]])
        prefs = interleave_lr(l_nbs, r_nbs, r_first=r_first)
        if center is not None and sub % 2 == 1:
            prefs.insert(min(2, len(prefs)), center)
    elif pattern == "hand_offset_lock":
        # One hand carries long spine anchors while the other plays crisp staggered releases (zero fake notes!)
        l_anc = left_l[0 if not bar_flip else -1]
        r_anc = right_l[-1 if not bar_flip else 0]
        l_pop = [x for x in left_l if x != l_anc] or left_l
        r_pop = [x for x in right_l if x != r_anc] or right_l
        if not bar_flip:
            prefs = interleave_lr(
                [l_anc, l_pop[ev_in_phrase % len(l_pop)]],
                [r_pop[ev_in_phrase % len(r_pop)], r_pop[(ev_in_phrase + 1) % len(r_pop)]],
                r_first=(ev_in_phrase % 2 == 1),
            )
        else:
            prefs = interleave_lr(
                [l_pop[ev_in_phrase % len(l_pop)], l_pop[(ev_in_phrase + 1) % len(l_pop)]],
                [r_anc, r_pop[ev_in_phrase % len(r_pop)]],
                r_first=(ev_in_phrase % 2 == 0),
            )
        if center is not None:
            prefs.insert(min(2, len(prefs)), center)
    elif pattern == "stagger_ladder":
        # Visual staircase across both hands pairing alternating long & short LN tails
        if ev_in_phrase % 2 == 0:
            l_pos = (ev_in_phrase // 2) % len(left_l)
            r_pos = (len(right_l) - 1) - ((ev_in_phrase // 2) % len(right_l))
        else:
            l_pos = (len(left_l) - 1) - ((ev_in_phrase // 2) % len(left_l))
            r_pos = (ev_in_phrase // 2) % len(right_l)
        if bar_flip:
            l_pos = len(left_l) - 1 - l_pos
            r_pos = len(right_l) - 1 - r_pos
        prefs = interleave_lr(
            [left_l[l_pos], left_l[(l_pos + 1) % len(left_l)]],
            [right_l[r_pos], right_l[(r_pos + 1) % len(right_l)]],
            r_first=r_first,
        )
        if center is not None:
            prefs.insert(min(2, len(prefs)), center)
    elif pattern == "gate_plus_pierce":
        # Balanced chord silhouettes designed for flat release gates pierced by 1 long anchor hold
        if keys == 10:
            frames = [[0, 9, 2, 7], [1, 8, 4, 5], [0, 8, 3, 6], [1, 9, 2, 7], [0, 9, 1, 8, 4, 5], [2, 7, 3, 6]]
            if is_climax and is_harmonic_db:
                frames[0] = [0, 9, 1, 8, 2, 7, 4, 5]
        elif keys == 9:
            frames = [[0, 8, 2, 6], [1, 7, 4], [0, 7, 3, 8], [1, 8, 2, 6, 4], [0, 8, 1, 7, 4], [2, 6, 3, 5]]
            if is_climax and is_harmonic_db:
                frames[0] = [0, 8, 1, 7, 3, 5, 4]
        elif keys == 8:
            frames = [[0, 7, 2, 5], [1, 6, 3, 4], [0, 6, 2, 7], [1, 7, 3, 5], [0, 7, 1, 6], [2, 5, 3, 4]]
        elif keys == 6:
            frames = [[0, 5, 2, 3], [1, 4], [0, 4, 2, 5], [1, 3], [0, 5, 1, 4], [2, 3]]
        else:
            frames = [[0, 6, 2, 4], [1, 5, 3], [0, 5, 2, 6], [1, 4, 3], [0, 6, 1, 5], [2, 4, 3]]
        prefs = [mir(l) for l in frames[sub % len(frames)]]
    elif pattern == "pinky_anchor_gate" and keys >= 8:
        # 8K-10K signature: independent pinky paired cleanly with opposite hand (never glued to ring!)
        pinky_left = (sub < 4) ^ bar_flip
        p_anc = 0 if pinky_left else (keys - 1)
        p_opp = (keys - 1) - p_anc
        r_opp = (keys - 2) if pinky_left else 1
        in_a = ([2, 3, 4] if keys >= 9 else [2, 3]) if pinky_left else ([keys - 3, keys - 4, keys - 5] if keys >= 9 else [keys - 3, keys - 4])
        in_b = ([keys - 3, keys - 4, keys - 5] if keys >= 9 else [keys - 3, keys - 4]) if pinky_left else ([2, 3, 4] if keys >= 9 else [2, 3])
        if sub % 4 == 0:
            prefs = [p_anc, in_b[ev_in_phrase % len(in_b)], in_a[ev_in_phrase % len(in_a)], p_opp]
        elif sub % 4 == 1:
            prefs = [p_opp, in_a[ev_in_phrase % len(in_a)], in_b[(ev_in_phrase + 1) % len(in_b)], p_anc]
        elif sub % 4 == 2:
            prefs = [p_anc, r_opp, in_a[(ev_in_phrase + 1) % len(in_a)], p_opp]
        else:
            prefs = [in_b[ev_in_phrase % len(in_b)], p_anc, p_opp, in_a[ev_in_phrase % len(in_a)]]
    else:
        l_pick = left_l[ev_in_phrase % len(left_l)]
        r_pick = right_l[(ev_in_phrase + 1) % len(right_l)]
        prefs = interleave_lr([l_pick, left_l[(ev_in_phrase + 2) % len(left_l)]], [r_pick, right_l[ev_in_phrase % len(right_l)]], r_first=r_first)
        if center is not None:
            prefs.insert(min(2, len(prefs)), center)

    ring = _FALLBACK_RINGS[keys]
    ordered_ring = tuple(reversed(ring)) if bar_flip else ring
    out: list[int] = []
    for lane in (*prefs, *ordered_ring):
        li = max(0, min(keys - 1, int(lane)))
        if li not in out:
            out.append(li)
    return out


def _rearrange_tourney_release(
    notes: list[Note],
    *,
    keys: int,
    model_keys: int | None,
    bpm: float,
    offset_ms: float,
    division: int,
    timing_points,
    structure_report: dict | None,
    preserve_fln: bool,
    target_ln_ratio: float | None,
    analysis: dict | None,
    audio_shift_ms: float,
    mapper_style: str,
) -> tuple[list[Note], dict]:
    """Faithful zero-fake-note tournament Release/Coordination composer.

    Respects V32/source attack timings, chord counts, and section hierarchy (calm airy
    intro/interlude vs braided locked chorus!). Builds coordination & visual patterns
    PURELY through sculptural LN tail-length combinations (short/mid/anchor/inverse-bite)
    and balanced two-hand lane choreography — NEVER stuffing ghost taps into empty space.
    """
    import bisect

    left_set, right_set, center_lane = _hand_partition(keys)
    grid_div = max(1, int(division)) if isinstance(division, int) and division > 0 else 12
    src_keys = int(model_keys) if model_keys is not None and int(model_keys) >= 2 else max(
        keys, max((n.lane for n in notes), default=0) + 1,
    )
    redlines = _extract_redlines(timing_points, fallback_bpm=bpm, fallback_offset_ms=offset_ms)
    primary_off, primary_raw_beat = redlines[0]
    primary_work_beat, work_mult = _work_beat_for_raw(primary_raw_beat)
    mapper_profile = _mapper_choreo_profile(mapper_style)

    def local_clock(t_ms: int) -> tuple[float, float, float]:
        chosen_off, chosen_raw = redlines[0]
        for off, bms in redlines:
            if off <= t_ms + 1e-6:
                chosen_off, chosen_raw = off, bms
            else:
                break
        wbeat, _ = _work_beat_for_raw(chosen_raw)
        return chosen_off, wbeat, chosen_raw

    def grid_error(t_ms: int) -> float:
        chosen_off, _wbeat, chosen_raw = local_clock(t_ms)
        tick = chosen_raw / float(grid_div)
        return abs((t_ms - chosen_off + tick / 2.0) % tick - tick / 2.0)

    def snap_to_grid(t_ms: int, *, min_ms: int, max_ms: int, fallback: int) -> int:
        if max_ms < min_ms:
            return fallback
        chosen_off, _wbeat, chosen_raw = local_clock(t_ms)
        tick = chosen_raw / float(grid_div)
        base_k = round((t_ms - chosen_off) / tick)
        for delta in (0, -1, 1, -2, 2, -3, 3):
            cand = round(chosen_off + (base_k + delta) * tick)
            if min_ms <= cand <= max_ms and grid_error(cand) <= 0.501:
                return cand
        return fallback

    def is_same_hand_adj(a: int, b: int) -> bool:
        if abs(a - b) != 1:
            return False
        if (a in left_set and b in left_set) or (a in right_set and b in right_set):
            return True
        return center_lane is not None and (a == center_lane or b == center_lane)

    events_at: dict[int, list[Note]] = defaultdict(list)
    for note in sorted(notes, key=lambda n: (n.start, n.lane, n.end)):
        if note.start >= 0:
            events_at[int(note.start)].append(note)
    event_times = sorted(events_at)
    if not event_times:
        return [], {
            "algorithm": "v32_sculptural_rearrange_v1",
            "choreography_version": "tourney_release_v7",
            "mode": "tourney_release",
            "style_used": "tourney_release",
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
    sec_bounds = sorted({s["start_ms"] for s in sections} | {s["end_ms"] for s in sections})

    # Detect phrase breaks ("句中不断、句间断"): stem vocal rests (if available) + chart onset rests!
    stem_breaks_ms: list[int] = []
    if _has_musical_candidates(analysis):
        _ev_cues, stem_breaks_ms, _pickups, _arch = _build_stem_evidence_index(
            analysis, event_times, local_clock=lambda t: local_clock(t)[:2], audio_shift_ms=audio_shift_ms,
        )
    phrase_break_ms: set[int] = {int(b) for b in stem_breaks_ms}
    for i_ev in range(len(event_times) - 1):
        t_cur = event_times[i_ev]
        t_nxt = event_times[i_ev + 1]
        _off_e, wb_e, _raw_e = local_clock(t_cur)
        gap_e = t_nxt - t_cur
        if gap_e >= round(1.35 * wb_e):
            # Close active holds cleanly before the next phrase begins (never bleed across rests!)
            cut_ms = snap_to_grid(
                t_nxt - round(0.50 * wb_e),
                min_ms=t_cur + max(90, round(0.25 * wb_e)),
                max_ms=t_nxt - 75,
                fallback=t_cur,
            )
            phrase_break_ms.add(max(t_cur, cut_ms))
    all_ceilings = sorted(set(sec_bounds) | phrase_break_ms)

    # Detect genuine sparse interludes directly from onset density so they stay calm & readable!
    sec_is_sparse: dict[int, bool] = {}
    for s_idx, sec in enumerate(sections):
        dur_s = max(1.0, (sec["end_ms"] - sec["start_ms"]) / 1000.0)
        obj_cnt = sum(len(events_at[t]) for t in event_times if sec["start_ms"] <= t < sec["end_ms"])
        sec_nps = obj_cnt / dur_s
        sec_is_sparse[s_idx] = (sec["role"] in ("quiet_intro", "outro", "interlude")) or (sec["role"] == "verse" and sec_nps < 2.35)

    def section_info_at(t_ms: int) -> tuple[int, dict, bool]:
        for s_idx, sec in enumerate(sections):
            if sec["start_ms"] <= t_ms < sec["end_ms"]:
                return s_idx, sec, sec_is_sparse[s_idx]
        return len(sections) - 1, sections[-1], sec_is_sparse[len(sections) - 1]

    def sec_cap_for(start_ms: int) -> int:
        cap = event_times[-1]
        pos = bisect.bisect_right(all_ceilings, start_ms + 15)
        if pos < len(all_ceilings):
            cap = min(cap, all_ceilings[pos])
        return cap

    eff_slider = 0.80 if target_ln_ratio is None else max(0.0, min(0.95, float(target_ln_ratio)))
    pure_rice = (eff_slider <= 0.0) and (not preserve_fln)
    added_ln_mates = 0
    added_tap_mates = 0

    chorus_pool = (
        ("hand_offset_lock", "stagger_ladder", "scissor_swap", "pinky_anchor_gate", "gate_plus_pierce")
        if keys >= 8
        else ("hand_offset_lock", "stagger_ladder", "scissor_swap", "gate_plus_pierce")
    )
    verse_pool = ("airy_wave", "stagger_ladder", "hand_offset_lock", "scissor_swap")
    bar_pattern_cache: dict[int, str] = {}
    chorus_pattern_mem: dict[int, str] = {}
    phrase_ev_counter: dict[int, int] = defaultdict(int)
    pattern_counts: Counter[str] = Counter()
    pool_cursor = 0
    verse_cursor = 0
    prev_pat: str | None = None

    active_holds: list[tuple[int, int, int]] = []
    scheduled_rel: Counter[int] = Counter()
    last_start_ms: dict[int, int] = {l: -100_000 for l in range(keys)}
    last_end_ms: dict[int, int] = {l: -100_000 for l in range(keys)}
    lane_hits: dict[int, int] = {l: 0 for l in range(keys)}
    recent_lr_rows: list[tuple[int, int]] = []
    last_dom_side: str | None = None
    dom_streak = 0
    out: list[Note] = []

    def grid_cands_in_range(lo: int, hi: int) -> list[int]:
        i0 = bisect.bisect_left(event_times, lo)
        i1 = bisect.bisect_right(event_times, hi)
        cands: list[int] = []
        seen_c: set[int] = set()
        for t_ev in event_times[i0:i1]:
            err = grid_error(t_ev)
            if err <= 0.501:
                cand_t = t_ev
            elif err <= 1.05:
                cand_t = snap_to_grid(t_ev, min_ms=max(lo, t_ev - 2), max_ms=min(hi, t_ev + 2), fallback=-1)
                if cand_t < 0:
                    continue
            else:
                continue
            if cand_t not in seen_c:
                seen_c.add(cand_t)
                cands.append(cand_t)
        return cands

    def choose_release_end(
        start_ms: int,
        wb_l: float,
        *,
        sec_cap: int,
        desired_b: float,
        max_b: float,
        role_dur: str,  # "short" | "mid" | "anchor" | "rail" | "bite"
        active_snapshot: list[tuple[int, int, int]],
        row_target_end: int | None,
        forbidden_ends: set[int] = frozenset(),
    ) -> int:
        min_hold = max(90, round(0.42 * wb_l))
        lo = start_ms + min_hold
        hi = min(sec_cap, start_ms + round(max_b * wb_l))
        if hi < lo:
            lo = start_ms + max(90, round(0.25 * wb_l))
            if hi < lo:
                return start_ms
        desired_ms = start_ms + round(desired_b * wb_l)

        # Long-tail spine priority: spine_long rails NEVER snap early onto a short-pop gate!
        if (
            role_dur in ("short", "mid")
            and row_target_end is not None
            and lo <= row_target_end <= hi
            and row_target_end not in forbidden_ends
            and grid_error(row_target_end) <= 0.501
        ):
            return row_target_end

        cands = grid_cands_in_range(lo, hi)
        if cands:
            max_sim = 4 if keys <= 7 else (5 if keys <= 9 else 6)

            def score_end(t_end: int) -> tuple[float, int]:
                dur_b = (t_end - start_ms) / wb_l
                dist_pen = abs(t_end - desired_ms) / wb_l
                rel_cnt = scheduled_rel[t_end]
                survivors = sum(1 for h in active_snapshot if h[2] > t_end + 10)
                if role_dur in ("anchor", "rail", "bite"):
                    # Keep spine rails genuinely LONG (3.0-7.5b) so pops tuck cleanly underneath!
                    forb_p = 2.8 if t_end in forbidden_ends else 0.0
                    sync_p = -0.55 if (rel_cnt == 1 and survivors >= 1) else (0.9 if rel_cnt >= 2 else 0.0)
                    short_p = 2.4 if dur_b < max(1.5, desired_b * 0.72) else 0.0
                    return (dist_pen + forb_p + sync_p + short_p, -t_end)
                # Short/mid pops: crisp simultaneous release gates (vv||v|vv) under pinned rails!
                sync_bonus = (
                    -2.3 if (rel_cnt == 1 and survivors >= 1) else
                    -1.7 if (rel_cnt == 2 and survivors >= 1) else
                    -1.1 if (rel_cnt == 3 and survivors >= 1) else
                    (-0.8 if rel_cnt == 1 else (-0.3 if rel_cnt < max_sim else 1.8))
                )
                forb_p = 1.6 if t_end in forbidden_ends else 0.0
                return (dist_pen + sync_bonus + forb_p, -t_end)

            return min(cands, key=score_end)

        return snap_to_grid(desired_ms, min_ms=lo, max_ms=hi, fallback=start_ms)

    # Modeled directly on Mei Gui Hua De Zang Li (ExNeko):
    # ~24% crisp 0.50b pops | ~18% 1.00b | ~37% 1.50-2.00b | ~16% 2.50-3.50b | ~4% 4.00-7.50b spine rails!
    duration_motifs: dict[str, tuple[tuple[str, float, float], ...]] = {
        "stagger_ladder": (
            ("rail", 4.00, 5.50),
            ("short", 0.50, 0.90),
            ("anchor", 2.50, 3.75),
            ("mid", 1.50, 2.25),
        ),
        "hand_offset_lock": (
            ("rail", 4.25, 5.75),
            ("short", 0.50, 0.90),
            ("anchor", 3.00, 4.50),
            ("short", 0.50, 1.00),
        ),
        "scissor_swap": (
            ("anchor", 2.75, 4.00),
            ("mid", 1.50, 2.25),
            ("rail", 3.50, 5.00),
            ("short", 0.50, 1.00),
        ),
        "gate_plus_pierce": (
            ("rail", 4.50, 6.00),
            ("short", 0.50, 1.00),
            ("mid", 1.50, 2.00),
            ("anchor", 3.00, 4.25),
        ),
        "airy_wave": (
            ("rail", 3.50, 5.00),
            ("mid", 1.75, 2.50),
            ("anchor", 2.75, 4.00),
            ("short", 0.75, 1.25),
        ),
        "pinky_anchor_gate": (
            ("rail", 4.25, 6.00),
            ("short", 0.50, 1.00),
            ("anchor", 3.00, 4.25),
            ("mid", 1.50, 2.25),
        ),
    }

    for ev_idx, t_ms in enumerate(event_times):
        grp = events_at[t_ms]
        off_l, wb_l, _raw_b = local_clock(t_ms)
        _s_idx, sec, is_sparse = section_info_at(t_ms)
        role = sec["role"]
        is_ch = role in ("chorus", "final_chorus", "coda_chorus")
        is_climax = role == "final_chorus"
        bar_idx = math.floor((t_ms - off_l) / (wb_l * 4.0))
        sec_start_bar = math.floor((sec["start_ms"] - off_l) / (wb_l * 4.0))
        local_b = max(0, bar_idx - sec_start_bar)
        pair_idx = local_b // 2
        pair_bar = sec_start_bar + pair_idx * 2
        ev_in_phrase = phrase_ev_counter[pair_bar]
        phrase_ev_counter[pair_bar] += 1
        flip = (local_b % 2 == 1)

        if bar_idx not in bar_pattern_cache:
            if is_sparse:
                pat = "airy_wave"
            elif is_ch and pair_idx in chorus_pattern_mem and sec.get("chorus_tier", 1) >= 2:
                pat = chorus_pattern_mem[pair_idx]
            elif is_ch:
                if is_climax and keys >= 8 and (pair_idx % 2 == 1) and prev_pat != "pinky_anchor_gate":
                    pat = "pinky_anchor_gate"
                else:
                    pat = chorus_pool[pool_cursor % len(chorus_pool)]
                    pool_cursor += 1
                    if pat == prev_pat:
                        pat = chorus_pool[pool_cursor % len(chorus_pool)]
                        pool_cursor += 1
                if sec.get("chorus_tier", 1) == 1:
                    chorus_pattern_mem.setdefault(pair_idx, pat)
            else:
                pat = verse_pool[verse_cursor % len(verse_pool)]
                verse_cursor += 1
                if pat == prev_pat:
                    pat = verse_pool[verse_cursor % len(verse_pool)]
                    verse_cursor += 1
            bar_pattern_cache[pair_bar] = pat
            bar_pattern_cache[pair_bar + 1] = pat
            pattern_counts[pat] += 2
            prev_pat = pat
        pat = bar_pattern_cache[bar_idx]

        beat_pos = (t_ms - off_l) / wb_l
        local_slot = int(math.floor((beat_pos % 4.0) * 2.0)) % 8
        is_harmonic_db = abs(beat_pos % 4.0) < 0.14 or abs((beat_pos % 4.0) - 4.0) < 0.14

        releasing_now = [h for h in active_holds if h[2] <= t_ms]
        continuing_holds = [h for h in active_holds if h[2] > t_ms]
        releasing_lanes = {h[0] for h in releasing_now}
        held_lanes = {h[0] for h in continuing_holds}
        active_holds = continuing_holds
        held_lh = sum(1 for h in continuing_holds if h[0] in left_set)
        held_rh = sum(1 for h in continuing_holds if h[0] in right_set)

        # Mei Gui Hua-modeled lock capacity: deep 2-4 pinned rails across the WHOLE song (even verse/interlude!),
        # keeping max_held_per_hand=2 on 7K so >=3 balanced lanes stay open (zero [||o|||o||] traps!).
        if is_sparse:
            max_held_per_hand = 2 if keys <= 8 else 3
            bg_cap = 3 if keys <= 7 else 4
        elif not is_ch:
            max_held_per_hand = 2 if keys <= 7 else 3
            bg_cap = 4 if keys <= 7 else 5
        else:
            max_held_per_hand = 2 if keys <= 7 else 3
            bg_cap = 4 if keys <= 7 else (5 if keys <= 9 else 6)
        free_hold_slots = max(0, bg_cap - len(continuing_holds))
        hand_free_holds = max(0, max_held_per_hand - held_lh) + max(0, max_held_per_hand - held_rh)

        # MODEST, LN-ONLY chord harmony: add at most +1 LN mate on strong beats when room is open!
        # NEVER adds fake taps (any added slot that fails to sustain as an LN is dropped below!).
        raw_len = len(grp)
        mother_holds_cnt = sum(1 for n in grp if n.hold)
        is_beat = abs(beat_pos % 1.0) < 0.14 or abs((beat_pos % 1.0) - 1.0) < 0.14
        next_gap_ms = (event_times[ev_idx + 1] - t_ms) if (ev_idx + 1 < len(event_times)) else round(wb_l * 2.0)
        can_add_ln_pair = (not pure_rice) and free_hold_slots >= 2 and hand_free_holds >= 2

        if keys >= 8 and is_ch and raw_len >= 2:
            want_sz = _target_chorus_chord_size(
                raw_len,
                keys=keys,
                role=role,
                shape="release_gate_anchors" if pat == "gate_plus_pierce" else pat,
                slot=local_slot,
                is_harmonic_db=is_harmonic_db,
                mapper_profile=mapper_profile,
                work_beat_ms=wb_l,
                next_gap_ms=next_gap_ms,
            )
            target_presses = max(1, min(keys - len(continuing_holds), want_sz))
        else:
            target_presses = raw_len
            if is_sparse:
                # Sparse intro/interlude/outro: gentle +1 long-rail harmony on beats (NOT barren!)
                if raw_len == 1 and (is_harmonic_db or (is_beat and ev_idx % 2 == 0)) and next_gap_ms >= round(0.75 * wb_l) and can_add_ln_pair:
                    target_presses = 2
            elif not is_ch:
                # Verse/pre-chorus: turn sparse singles into coordinated 1L+1R long+short LN pairs!
                if raw_len == 1 and (is_harmonic_db or is_beat or ev_idx % 2 == 0) and next_gap_ms >= round(0.45 * wb_l) and can_add_ln_pair:
                    target_presses = 2
            else:
                # Chorus/final chorus: moderate +1 LN harmony (1->2 on beats, 2->3 on downbeats)
                if raw_len == 1 and (is_beat or ev_idx % 2 == 0) and next_gap_ms >= round(0.42 * wb_l) and can_add_ln_pair:
                    target_presses = 2
                elif raw_len == 2 and (is_harmonic_db or local_slot % 4 == 0) and next_gap_ms >= round(0.45 * wb_l) and free_hold_slots >= 3 and hand_free_holds >= 3:
                    target_presses = 3
            target_presses = max(1, min(keys - len(continuing_holds), target_presses))

        pref_lanes = _tourney_phrase_lanes(
            pat,
            keys=keys,
            ev_in_phrase=ev_in_phrase,
            local_slot=local_slot,
            bar_flip=flip,
            is_climax=is_climax,
            is_harmonic_db=is_harmonic_db,
            releasing_lanes=releasing_lanes,
            held_lanes=held_lanes,
        )

        # Tighter Mei Gui Hua-style release gaps (~36% within 0.50b!) while keeping ZERO minijacks!
        min_ioi_ms = round(0.47 * wb_l)
        min_gap_ms = max(75, round((0.24 if is_ch else 0.29) * wb_l))
        cur_step_lanes: set[int] = set()
        lh_tot = sum(lane_hits[x] for x in left_set)
        rh_tot = sum(lane_hits[x] for x in right_set)
        win_lh = sum(x[0] for x in recent_lr_rows[-6:])
        win_rh = sum(x[1] for x in recent_lr_rows[-6:])
        avg_hit = sum(lane_hits.values()) / max(1.0, float(keys))
        bal_pen = 1.6 if abs(lh_tot - rh_tot) >= 10 else (0.65 if abs(lh_tot - rh_tot) >= 5 else 0.12)

        def is_legal(l: int, *, strict_ioi: bool = True, strict_gap: bool = True) -> bool:
            if l in cur_step_lanes or l in held_lanes:
                return False
            g_need = min_gap_ms if strict_gap else max(75, round(0.22 * wb_l))
            if last_end_ms[l] > t_ms - g_need:
                return False
            if strict_ioi and last_start_ms[l] > t_ms - min_ioi_ms:
                return False
            na = cur_step_lanes | held_lanes | {l}
            if len(na & left_set) > len(left_set) or len(na & right_set) > len(right_set):
                return False
            return True

        chosen_lanes: list[int] = []
        for slot_i in range(max(1, target_presses)):
            pref = pref_lanes[slot_i % len(pref_lanes)]
            step_lh = sum(1 for cl in cur_step_lanes if cl in left_set)
            step_rh = sum(1 for cl in cur_step_lanes if cl in right_set)

            def score_lane(x: int) -> tuple[int, float, int, int]:
                dist = abs(x - pref) * 0.35 + (pref_lanes.index(x) * 0.28 if x in pref_lanes else 3.6)
                jack_p = 10 if (t_ms - last_start_ms[x] < min_ioi_ms) else 0
                # Light scissor release cue ONLY in chorus / pre-chorus — keep intro/interlude airy!
                coord_p = 0.0
                if not is_sparse and pat == "scissor_swap":
                    if any(is_same_hand_adj(x, rl) for rl in releasing_lanes):
                        coord_p -= 0.75
                if is_sparse:
                    # Prefer clean visual separation & avoid repeating the same lane in calm interludes!
                    if any(is_same_hand_adj(x, hl) for hl in held_lanes):
                        coord_p += 0.65
                    if last_start_ms[x] == (event_times[ev_idx - 1] if ev_idx > 0 else -1):
                        coord_p += 2.2
                    elif t_ms - last_start_ms[x] < round(2.5 * wb_l):
                        coord_p += 0.9

                # Two-hand balance: 2-key -> 1L+1R, 3-key -> 2+1 / 1+C+1, rolling alternating singles!
                row_hand_p = 0.0
                if x in left_set:
                    if step_lh > step_rh:
                        row_hand_p += 3.5 + 1.4 * (step_lh - step_rh)
                    if held_lh > held_rh:
                        row_hand_p += 0.75 * (held_lh - held_rh)
                    if win_lh > win_rh:
                        row_hand_p += 0.60 * min(5, win_lh - win_rh)
                    if last_dom_side == "L" and step_lh == step_rh:
                        row_hand_p += 1.05 + (1.20 if dom_streak >= 2 else 0.0)
                elif x in right_set:
                    if step_rh > step_lh:
                        row_hand_p += 3.5 + 1.4 * (step_rh - step_lh)
                    if held_rh > held_lh:
                        row_hand_p += 0.75 * (held_rh - held_lh)
                    if win_rh > win_lh:
                        row_hand_p += 0.60 * min(5, win_rh - win_lh)
                    if last_dom_side == "R" and step_rh == step_lh:
                        row_hand_p += 1.05 + (1.20 if dom_streak >= 2 else 0.0)
                else:
                    row_hand_p += 0.25 if (len(cur_step_lanes) == 0 and dom_streak == 0) else 0.0

                bal_p = bal_pen if ((lh_tot > rh_tot + 3 and x in left_set) or (rh_tot > lh_tot + 3 and x in right_set)) else 0.0
                under_p = max(-1.0, min(1.5, (lane_hits[x] - avg_hit) * 0.14))
                return (jack_p, dist + coord_p + row_hand_p + bal_p + under_p, lane_hits[x], x)

            cand_order = sorted(range(keys), key=score_lane)
            picked = next((c for c in cand_order if is_legal(c, strict_ioi=True, strict_gap=True)), None)
            if picked is None:
                picked = next((c for c in cand_order if is_legal(c, strict_ioi=True, strict_gap=False)), None)
            if picked is None and not cur_step_lanes:
                picked = next((c for c in cand_order if is_legal(c, strict_ioi=False, strict_gap=False)), None)
            if picked is None:
                continue
            chosen_lanes.append(picked)
            cur_step_lanes.add(picked)

        row_lp = sum(1 for l in chosen_lanes if l in left_set)
        row_rp = sum(1 for l in chosen_lanes if l in right_set)
        recent_lr_rows.append((row_lp, row_rp))
        if row_lp > row_rp:
            dom_streak = (dom_streak + 1) if last_dom_side == "L" else 1
            last_dom_side = "L"
        elif row_rp > row_lp:
            dom_streak = (dom_streak + 1) if last_dom_side == "R" else 1
            last_dom_side = "R"
        else:
            dom_streak = 0
            last_dom_side = "B" if (row_lp + row_rp) > 0 else last_dom_side

        # PURE LN DECISION: Keep mother holds + make added mates LNs + tuck crisp 0.50b pops under rails!
        extra_mates = max(0, len(chosen_lanes) - raw_len)
        if pure_rice:
            want_holds_in_row = 0
        else:
            base_holds = mother_holds_cnt + extra_mates
            if eff_slider >= 0.72 and base_holds < len(chosen_lanes):
                if is_ch:
                    base_holds = len(chosen_lanes) if (ev_idx % 5 != 4 or len(continuing_holds) <= 1) else max(base_holds, len(chosen_lanes) - 1)
                elif is_sparse:
                    # Keep lush overlapping pads/holds in intro & interlude too (never water down!)
                    base_holds = len(chosen_lanes) if (ev_idx % 3 != 2 or mother_holds_cnt > 0 or extra_mates > 0) else base_holds
                elif is_harmonic_db or ev_idx % 3 != 2:
                    base_holds = max(base_holds, len(chosen_lanes) - (0 if len(chosen_lanes) == 1 else 1))
            want_holds_in_row = min(free_hold_slots, len(chosen_lanes), base_holds)
            if mother_holds_cnt > 0 and want_holds_in_row == 0 and free_hold_slots > 0:
                want_holds_in_row = 1

        # Pick which lanes hold (balanced L/R & respecting max_held_per_hand!)
        new_h_l = 0
        new_h_r = 0
        ranked_h = sorted(
            range(len(chosen_lanes)),
            key=lambda i: (
                (held_lh - held_rh) if chosen_lanes[i] in left_set else ((held_rh - held_lh) if chosen_lanes[i] in right_set else 0),
                i,
            ),
        )
        hold_indices: list[int] = []
        for idx_h in ranked_h:
            if len(hold_indices) >= want_holds_in_row:
                break
            ln_h = chosen_lanes[idx_h]
            if ln_h in left_set and (held_lh + new_h_l) >= max_held_per_hand:
                continue
            if ln_h in right_set and (held_rh + new_h_r) >= max_held_per_hand:
                continue
            hold_indices.append(idx_h)
            if ln_h in left_set:
                new_h_l += 1
            elif ln_h in right_set:
                new_h_r += 1
        hold_set = set(hold_indices)
        ordered_hold_indices = [i for i in hold_indices if i < len(chosen_lanes)]
        sec_cap = sec_cap_for(t_ms)
        motif = duration_motifs.get(pat, duration_motifs["stagger_ladder"])

        # Pre-compute the crisp short release line for flat-gate mates inside real chords
        row_gate_end: int | None = None
        if len(ordered_hold_indices) >= 2:
            gate_end = choose_release_end(
                t_ms,
                wb_l,
                sec_cap=sec_cap,
                desired_b=0.75 if is_ch else 1.00,
                max_b=1.25 if is_ch else 1.50,
                role_dur="short",
                active_snapshot=active_holds,
                row_target_end=None,
            )
            if gate_end > t_ms:
                row_gate_end = gate_end

        # Assign distinct, LONG Mei Gui Hua LN-length combinations (never chop long mother holds!)
        for ci, lane in enumerate(chosen_lanes):
            make_hold = (ci in hold_set) and (not pure_rice)
            if make_hold:
                raw_d = max(0, grp[ci].end - grp[ci].start) if (ci < len(grp) and grp[ci].hold) else 0
                raw_d_b = raw_d / max(1.0, wb_l)
                if preserve_fln and raw_d >= 90 and grid_error(t_ms + raw_d) <= 0.501:
                    end_ms = t_ms + raw_d
                else:
                    if pat == "hand_offset_lock":
                        # Explicit L/R tail-length contrast! One hand pins 3.5-5.75b rail, other snaps 0.50-1.00b!
                        anchor_left = not flip
                        is_anc_hand = (lane in left_set) if anchor_left else (lane in right_set)
                        if is_anc_hand and (is_ch or ev_idx % 2 == 0 or len(continuing_holds) <= 1):
                            role_d, des_b, max_b = ("rail", 4.25, 5.75) if is_ch else ("anchor", 3.25, 4.75)
                        else:
                            role_d, des_b, max_b = "short", 0.50, 1.00
                    elif pat == "gate_plus_pierce" and len(ordered_hold_indices) >= 2:
                        # Mei Gui Hua move: 1-2 rails pierce 4.5-6.0b while mates drop flat at 0.50-1.00b!
                        is_pierce = (ci == ordered_hold_indices[0])
                        if is_pierce:
                            role_d, des_b, max_b = ("rail", 4.50, 6.00) if is_ch else ("anchor", 3.25, 4.75)
                        else:
                            role_d, des_b, max_b = "short", 0.50, 1.00
                    else:
                        role_d, des_b, max_b = motif[(ev_in_phrase + ci) % len(motif)]
                        if is_sparse and role_d == "rail":
                            role_d, des_b, max_b = "anchor", 3.50, 5.00
                        elif is_climax and role_d == "rail":
                            des_b, max_b = 4.75, 6.50
                        elif (not is_ch) and role_d == "rail":
                            des_b, max_b = 3.50, 5.00
                        elif (not is_ch) and role_d == "anchor":
                            des_b, max_b = 2.75, 4.00
                    # NEVER shorten an existing long mother hold (e.g. 4.00b interlude pad -> keep >=4.00b!)
                    if raw_d_b >= 1.75 and raw_d_b > des_b:
                        role_d = "rail" if raw_d_b >= 3.0 else "anchor"
                        des_b = min(7.50, raw_d_b)
                        max_b = max(max_b, min(8.50, raw_d_b + 0.50))

                    forb = (
                        {row_gate_end}
                        if (role_d in ("anchor", "rail") and row_gate_end is not None and len(ordered_hold_indices) >= 2)
                        else frozenset()
                    )
                    end_ms = choose_release_end(
                        t_ms,
                        wb_l,
                        sec_cap=sec_cap,
                        desired_b=des_b,
                        max_b=max_b,
                        role_dur=role_d,
                        active_snapshot=active_holds,
                        row_target_end=(row_gate_end if role_d in ("short", "mid") else None),
                        forbidden_ends=forb,
                    )
                if end_ms - t_ms < 90 or grid_error(end_ms) > 0.501:
                    end_ms = t_ms
            else:
                end_ms = t_ms
            # IRON LAW: NEVER emit an added fake tap! Added harmony mates MUST sustain as real LNs.
            if ci >= raw_len and end_ms <= t_ms:
                continue
            if ci >= raw_len:
                if end_ms > t_ms:
                    added_ln_mates += 1
                else:
                    added_tap_mates += 1
            out.append(Note(start=t_ms, end=end_ms, lane=lane, raw=""))
            last_start_ms[lane] = t_ms
            last_end_ms[lane] = max(last_end_ms[lane], end_ms)
            lane_hits[lane] += 1
            if end_ms > t_ms:
                active_holds.append((lane, t_ms, end_ms))
                scheduled_rel[end_ms] += 1

    out.sort(key=lambda n: (n.start, n.lane, n.end))
    val = validate(out, keys)
    if not val["valid"]:
        raise RuntimeError("赛图放手模式未能通过基础结构校验：" + val["issues"][0])

    metrics = _compute_composition_metrics(
        out, keys=keys, work_beat_ms=primary_work_beat, sections=sections,
    )
    out_times = {n.start for n in out}
    preserved_pct = round(100.0 * len(out_times & set(event_times)) / max(1, len(event_times)), 1)
    holds = [n for n in out if n.hold]
    ends_map: dict[int, set[int]] = defaultdict(set)
    rows_out: dict[int, list[Note]] = defaultdict(list)
    for n in out:
        rows_out[n.start].append(n)
        if n.hold:
            ends_map[n.end].add(n.lane)
    sim_rel_pct = round(
        100.0 * sum(len(v) for v in ends_map.values() if len(v) >= 2) / max(1, len(holds)), 1,
    )
    all_ln_rows = sum(1 for grp_r in rows_out.values() if all(x.hold for x in grp_r))
    mix_rows = sum(1 for grp_r in rows_out.values() if any(x.hold for x in grp_r) and not all(x.hold for x in grp_r))
    tap_rows = len(rows_out) - all_ln_rows - mix_rows
    n_rows = max(1, len(rows_out))
    cp = compute_coordination_load_profile(out, keys=keys, work_beat_ms=primary_work_beat)
    raws = [p["raw_load"] for p in cp]
    effs = [p["eff_load"] for p in cp]
    mean_e = sum(effs) / max(1, len(effs))
    eff_std = round(math.sqrt(sum((e - mean_e) ** 2 for e in effs) / max(1, len(effs))), 2)
    by_t_cnt = {t: len(grp_r) for t, grp_r in rows_out.items()}
    adj_rows = 0
    adj_vs_hold_rows = 0
    scissor_rows = 0
    same_hand_lock_rows = 0
    bg_zero_rows = 0
    asymm_rows = 0
    pinky_indep = 0
    for t_r, grp_r in rows_out.items():
        ls = {x.lane for x in grp_r}
        act_h = {h.lane for h in holds if h.start < t_r - 10 and h.end > t_r + 10}
        rel_h = {h.lane for h in holds if abs(h.end - t_r) <= 10}
        if not act_h:
            bg_zero_rows += 1
        if any(is_same_hand_adj(a, b) for a in ls for b in ls if a < b):
            adj_rows += 1
        if any(is_same_hand_adj(p, h) for p in ls for h in act_h):
            adj_vs_hold_rows += 1
        if any(is_same_hand_adj(p, r) for p in ls for r in rel_h):
            scissor_rows += 1
        if act_h and any((p in left_set and any(h in left_set for h in act_h)) or (p in right_set and any(h in right_set for h in act_h)) for p in ls):
            same_hand_lock_rows += 1
        lh_a = sum(1 for x in (act_h | ls) if x in left_set)
        rh_a = sum(1 for x in (act_h | ls) if x in right_set)
        if max(lh_a, rh_a) >= 2 and abs(lh_a - rh_a) >= 2:
            asymm_rows += 1
        if keys >= 8:
            if 0 in ls and 1 not in ls:
                pinky_indep += 1
            if (keys - 1) in ls and (keys - 2) not in ls:
                pinky_indep += 1
    ch_hold_rows = [grp_r for grp_r in rows_out.values() if sum(x.hold for x in grp_r) >= 2]
    mixed_len_pct = round(
        100.0 * sum(1 for grp_r in ch_hold_rows if len({x.end for x in grp_r if x.hold}) >= 2) / max(1, len(ch_hold_rows)),
        1,
    )
    avg_ln_beats = round(
        sum((n.end - n.start) / local_clock(n.start)[1] for n in holds) / max(1, len(holds)), 2,
    ) if holds else 0.0
    elastic_short = sum(1 for n in holds if ((n.end - n.start) / local_clock(n.start)[1]) < 0.5)
    report = {
        "algorithm": "v32_sculptural_rearrange_v1",
        "choreography_version": "tourney_release_v7",
        "mode": "tourney_release",
        "style_used": "tourney_release",
        "mapper_style": str(mapper_style or "auto"),
        "status": "applied",
        "keys": keys,
        "model_keys": src_keys,
        "objects_before": len(notes),
        "objects_after": len(out),
        "added_ln_mates": added_ln_mates,
        "added_tap_mates": added_tap_mates,
        "phrase_break_count": len(phrase_break_ms),
        "work_bpm": round(60000.0 / primary_work_beat, 3),
        "work_multiplier": work_mult,
        "v32_timestamps": len(event_times),
        "output_timestamps": len(out_times),
        "v32_timestamp_preserved_pct": preserved_pct,
        "target_ln_ratio": target_ln_ratio,
        "ln_decision_source": "tourney_release_mei_gui_hua_v7",
        "avg_ln_beats": avg_ln_beats,
        "elastic_short_ln_count": elastic_short,
        "sim_rel_pct": sim_rel_pct,
        "mixed_len_hold_chord_pct": mixed_len_pct,
        "bg_zero_pct": round(100.0 * bg_zero_rows / n_rows, 1),
        "adj_vs_hold_pct": round(100.0 * adj_vs_hold_rows / n_rows, 1),
        "scissor_pct": round(100.0 * scissor_rows / n_rows, 1),
        "same_hand_lock_pct": round(100.0 * same_hand_lock_rows / n_rows, 1),
        "asymm_row_pct": round(100.0 * asymm_rows / n_rows, 1),
        "all_ln_row_pct": round(100.0 * all_ln_rows / n_rows, 1),
        "mix_row_pct": round(100.0 * mix_rows / n_rows, 1),
        "all_tap_row_pct": round(100.0 * tap_rows / n_rows, 1),
        "same_hand_adj_pct": round(100.0 * adj_rows / n_rows, 1),
        "max_raw_load": round(max(raws, default=0.0), 1),
        "eff_load_std": eff_std,
        "max_chord": max(by_t_cnt.values(), default=0),
        "chords_5plus_pct": round(100.0 * sum(1 for c in by_t_cnt.values() if c >= 5) / n_rows, 1),
        "chords_7plus_count": sum(1 for c in by_t_cnt.values() if c >= 7),
        "pinky_solo_or_indep_count": pinky_indep,
        "final_chorus_lifted_notes": 0,
        "tourney_pattern_counts": dict(sorted(pattern_counts.items())),
        "attacks_preserved": preserved_pct >= 99.0,
        "lanes_reassigned": len(out),
        "minijack_repairs": 0,
        "legato_extensions": 0,
        "release_handover": {
            "lane_handover_repairs": 0,
            "shortened_lns": 0,
            "release_alignments": sum(1 for v in ends_map.values() if len(v) >= 2),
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
