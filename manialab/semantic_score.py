"""Full bar/beat-resolution 5-stem semantic music score extractor.

Produces ``music_score.json`` for both the target-key choreography compiler
(Ticket #09) and the token-rich 3-stage LLM Director Agent (Ticket #10).

Primary musical actors: ``vocals``, ``drums`` (Kick / Snare / Cymbal),
``piano``, ``guitar``, ``other``. ``bass`` is analyzed strictly as an
auxiliary low-end cue and is NEVER allowed to become ``dominant_actor``.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from .mania_schema import parse_redlines
from .media_cache import MediaCache, music_score_key
from .stem_engine import PRIMARY_ACTORS, TARGET_SR


SCHEMA_VERSION = 1


def _mono_f32(samples: Any) -> np.ndarray:
    if samples is None:
        return np.empty(0, dtype=np.float32)
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1 if arr.shape[1] <= 8 else 0)
    if arr.ndim != 1:
        raise ValueError("分轨音频必须为 1D 或 2D 数组")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _bandpass(audio: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    if audio.size < 32:
        return np.zeros_like(audio)
    nyq = sr * 0.5
    lo = max(1e-4, min(0.95, low_hz / nyq))
    hi = max(lo + 1e-4, min(0.99, high_hz / nyq))
    sos = butter(3, [lo, hi], btype="bandpass", output="sos")
    return sosfiltfilt(sos, audio.astype(np.float64, copy=False)).astype(np.float32)


def _rms_envelope(audio: np.ndarray, sr: int, hop_ms: float = 20.0) -> tuple[np.ndarray, float]:
    hop = max(1, round(sr * hop_ms / 1000.0))
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32), hop_ms
    padded = ((audio.size + hop - 1) // hop) * hop
    buf = np.pad(audio, (0, padded - audio.size))
    frames = buf.reshape(-1, hop)
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1)).astype(np.float32)
    return rms, float(hop * 1000.0 / sr)


def _detect_band_onsets(
    audio: np.ndarray,
    sr: int,
    *,
    min_gap_ms: float = 110.0,
    hop_ms: float = 10.0,
    prominence_ratio: float = 0.32,
    local_ratio: float = 1.6,
    min_abs_rms: float = 0.014,
) -> list[dict]:
    env, actual_hop_ms = _rms_envelope(audio, sr, hop_ms=hop_ms)
    if env.size < 8:
        return []
    onset = np.maximum(0.0, np.diff(env, prepend=env[0]))
    peak_val = float(np.percentile(onset, 98)) if onset.size else 0.0
    env_peak = float(np.max(env)) if env.size else 0.0
    if env_peak < min_abs_rms or peak_val < min_abs_rms * 0.35:
        return []

    # Local adaptive baseline suppresses steady background buzz & spectral bleed.
    win = max(9, round(600.0 / actual_hop_ms))
    if win % 2 == 0:
        win += 1
    kernel = np.ones(win, dtype=np.float64) / float(win)
    local_mean = np.convolve(onset.astype(np.float64), kernel, mode="same")
    global_thresh = max(min_abs_rms * 0.45, peak_val * prominence_ratio)
    distance = max(1, round(min_gap_ms / actual_hop_ms))
    peaks, props = find_peaks(onset, height=global_thresh, distance=distance, prominence=global_thresh * 0.65)
    if peaks.size == 0:
        return []
    kept_indices = []
    kept_heights = []
    for idx, height in zip(peaks, props.get("peak_heights", [])):
        if float(height) >= max(global_thresh, float(local_mean[idx]) * local_ratio):
            kept_indices.append(int(idx))
            kept_heights.append(float(height))
    if not kept_indices:
        return []
    norm_max = max(max(kept_heights), 1e-6)
    return [
        {
            "time_ms": round(float(idx * actual_hop_ms), 1),
            "strength": round(min(1.0, height / norm_max), 3),
        }
        for idx, height in zip(kept_indices, kept_heights)
    ]


def _estimate_pitch_hz(chunk: np.ndarray, sr: int) -> float | None:
    if chunk.size < 256:
        return None
    sig = chunk.astype(np.float64) - float(np.mean(chunk))
    energy = float(np.sum(sig * sig))
    if energy < 1e-6:
        return None
    # Autocorrelation pitch estimation in typical vocal range (80–850 Hz).
    min_lag = max(2, int(sr / 850.0))
    max_lag = min(chunk.size // 2, int(sr / 80.0))
    if max_lag <= min_lag:
        return None
    fft_n = 1 << int(np.ceil(np.log2(chunk.size * 2)))
    spec = np.fft.rfft(sig, n=fft_n)
    acf = np.fft.irfft(spec * np.conj(spec), n=fft_n)[: max_lag + 1]
    acf0 = acf[0] if acf[0] > 1e-9 else 1.0
    window = acf[min_lag : max_lag + 1] / acf0
    best = int(np.argmax(window))
    if window[best] < 0.30:
        return None
    return round(float(sr / (min_lag + best)), 1)


def _locate_bar_beat(time_ms: float, bpm: float, offset_ms: float, meter: int) -> tuple[int, float]:
    beat_ms = 60000.0 / max(1e-3, bpm)
    beats_from_start = (time_ms - offset_ms) / beat_ms
    if beats_from_start < 0:
        return 0, round(beats_from_start, 3)
    bar = int(beats_from_start // meter)
    beat_in_bar = beats_from_start - bar * meter
    return bar, round(beat_in_bar, 3)


def _extract_vocal_events_and_phrases(
    vocals: np.ndarray,
    sr: int,
    *,
    bpm: float,
    offset_ms: float,
    meter: int,
) -> tuple[list[dict], list[dict]]:
    env, hop_ms = _rms_envelope(vocals, sr, hop_ms=20.0)
    if env.size == 0:
        return [], []
    peak = float(np.percentile(env, 95))
    if peak < 0.008:
        return [], []
    active_thresh = max(0.006, peak * 0.16)
    active = env >= active_thresh

    # Bridge tiny <60ms dips inside the same syllable.
    min_gap_frames = max(1, round(60.0 / hop_ms))
    indices = np.flatnonzero(active)
    if indices.size == 0:
        return [], []
    runs: list[list[int]] = [[int(indices[0]), int(indices[0])]]
    for idx in indices[1:]:
        i = int(idx)
        if i - runs[-1][1] <= min_gap_frames:
            runs[-1][1] = i
        else:
            runs.append([i, i])

    beat_ms = 60000.0 / max(1e-3, bpm)
    hop_samples = max(1, round(sr * hop_ms / 1000.0))
    events = []
    for s_idx, e_idx in runs:
        start_ms = s_idx * hop_ms
        end_ms = (e_idx + 1) * hop_ms
        if end_ms - start_ms < 50.0:
            continue
        seg = vocals[s_idx * hop_samples : (e_idx + 1) * hop_samples]
        mid = seg.size // 2
        p_start = _estimate_pitch_hz(seg[: max(256, mid)], sr) if mid >= 256 else None
        p_end = _estimate_pitch_hz(seg[max(0, mid - 128) :], sr) if seg.size - mid >= 256 else None
        p_mid = _estimate_pitch_hz(seg, sr)
        contour = "flat"
        if p_start and p_end and p_start > 0:
            ratio = p_end / p_start
            if ratio >= 1.06:
                contour = "up"
            elif ratio <= 0.94:
                contour = "down"
        bar, beat = _locate_bar_beat(start_ms, bpm, offset_ms, meter)
        events.append({
            "start_ms": round(start_ms, 1),
            "end_ms": round(end_ms, 1),
            "bar": bar,
            "beat": beat,
            "duration_beats": round((end_ms - start_ms) / beat_ms, 3),
            "energy": round(min(1.0, float(np.mean(env[s_idx : e_idx + 1])) / max(peak, 1e-6)), 3),
            "pitch_hz": p_mid,
            "pitch_contour": contour,
        })

    if not events:
        return [], []

    # Group events separated by <= 450 ms into phrases; record objective acoustic gaps.
    phrases = []
    current = [events[0]]
    for ev in events[1:]:
        gap = ev["start_ms"] - current[-1]["end_ms"]
        if gap > 450.0:
            phrases.append(current)
            current = [ev]
        else:
            current.append(ev)
    phrases.append(current)

    phrase_records = []
    for pid, grp in enumerate(phrases):
        next_start = phrases[pid + 1][0]["start_ms"] if pid + 1 < len(phrases) else None
        gap_after = round(max(0.0, next_start - grp[-1]["end_ms"]), 1) if next_start is not None else None
        start_bar, start_beat = _locate_bar_beat(grp[0]["start_ms"], bpm, offset_ms, meter)
        end_bar, _ = _locate_bar_beat(grp[-1]["end_ms"], bpm, offset_ms, meter)
        pickup = round(meter - start_beat, 3) if start_beat >= meter * 0.5 else 0.0
        phrase_records.append({
            "phrase_id": f"P{pid + 1}",
            "start_ms": grp[0]["start_ms"],
            "end_ms": grp[-1]["end_ms"],
            "start_bar": start_bar,
            "end_bar": end_bar,
            "syllable_count": len(grp),
            "breath_gap_after_ms": gap_after,
            "pickup_beats_before_bar": pickup,
        })
    return events, phrase_records


def _segment_and_pair_bars(bars: list[dict]) -> tuple[list[dict], list[dict]]:
    """Segment bars into functional sections and identify high-similarity repeat pairs."""
    n = len(bars)
    if n == 0:
        return [], []

    vecs = np.asarray([
        [
            b["actor_energy"].get("vocals", 0.0),
            b["actor_energy"].get("drums", 0.0),
            b["actor_energy"].get("piano", 0.0),
            b["actor_energy"].get("guitar", 0.0),
            b["actor_energy"].get("other", 0.0),
            b["energy_norm"],
        ]
        for b in bars
    ], dtype=np.float64)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    normed = np.divide(vecs, np.maximum(norms, 1e-8))
    ssm = normed @ normed.T

    # Novelty boundaries every >= 4 bars, then enforce hard max 16 bars/section
    # so long songs never overload Stage 2 LLM choreography chunks.
    MAX_SECTION_BARS = 16
    boundaries = [0]
    novelty = np.zeros(n, dtype=np.float64)
    if n >= 8:
        for i in range(2, n - 2):
            left = vecs[max(0, i - 2) : i].mean(axis=0)
            right = vecs[i : min(n, i + 2)].mean(axis=0)
            novelty[i] = float(np.linalg.norm(right - left))
        peak_nov = float(np.max(novelty))
        thresh = max(0.16, peak_nov * 0.42)
        for i in range(4, n - 3):
            if novelty[i] >= thresh and i - boundaries[-1] >= 4:
                if novelty[i] >= novelty[i - 1] and novelty[i] >= novelty[i + 1]:
                    boundaries.append(i)
    if boundaries[-1] != n:
        boundaries.append(n)

    split_boundaries = [boundaries[0]]
    for b_start, b_end in zip(boundaries, boundaries[1:]):
        cur = b_start
        while b_end - cur > MAX_SECTION_BARS:
            win_lo = cur + 6
            win_hi = min(b_end - 4, cur + MAX_SECTION_BARS)
            if win_hi >= win_lo and novelty.size:
                best_split = int(win_lo + np.argmax(novelty[win_lo : win_hi + 1]))
                if novelty[best_split] < 0.05:
                    # Even phrasing split (prefer 8 / 12 / 16 bar musical blocks).
                    remaining = b_end - cur
                    step = 8 if remaining <= 24 else 12 if remaining <= 36 else 16
                    best_split = cur + step
            else:
                best_split = cur + min(MAX_SECTION_BARS, max(8, (b_end - cur) // 2))
            split_boundaries.append(best_split)
            cur = best_split
        split_boundaries.append(b_end)
    boundaries = sorted(set(split_boundaries))

    raw_sections = []
    for s_idx, (b_start, b_end) in enumerate(zip(boundaries, boundaries[1:])):
        seg_bars = bars[b_start:b_end]
        mean_e = float(np.mean([b["energy_norm"] for b in seg_bars]))
        mean_v = float(np.mean([b["actor_energy"]["vocals"] for b in seg_bars]))
        raw_sections.append({
            "section_id": f"S{s_idx + 1}",
            "start_bar": b_start,
            "end_bar": b_end,
            "start_ms": seg_bars[0]["start_ms"],
            "end_ms": seg_bars[-1]["end_ms"],
            "energy_mean": round(mean_e, 3),
            "vocal_mean": round(mean_v, 3),
        })

    # Assign functional roles relative to the song's own energy distribution.
    max_e = max((s["energy_mean"] for s in raw_sections), default=1.0)
    min_e = min((s["energy_mean"] for s in raw_sections), default=0.0)
    span = max(0.05, max_e - min_e)
    for idx, sec in enumerate(raw_sections):
        rel = (sec["energy_mean"] - min_e) / span
        if idx == 0 and len(raw_sections) >= 3 and rel < 0.45:
            role = "intro"
        elif idx == len(raw_sections) - 1 and len(raw_sections) >= 3 and rel < 0.40:
            role = "outro"
        elif rel >= 0.72:
            role = "chorus"
        elif rel >= 0.48:
            role = "pre_chorus" if (idx + 1 < len(raw_sections) and raw_sections[idx + 1]["energy_mean"] > sec["energy_mean"]) else "verse"
        elif sec["vocal_mean"] < 0.15:
            role = "interlude"
        else:
            role = "verse"
        sec["role"] = role
        for bar in bars[sec["start_bar"] : sec["end_bar"]]:
            bar["section_id"] = sec["section_id"]
            bar["section_role"] = role

    # Detect high-similarity repeat section pairs via averaged bar vectors.
    repeat_groups = []
    if len(raw_sections) >= 2:
        sec_vecs = [
            np.mean(vecs[s["start_bar"] : s["end_bar"]], axis=0)
            for s in raw_sections
        ]
        used = set()
        gid = 1
        for i in range(len(raw_sections)):
            if i in used:
                continue
            members = [i]
            sims = []
            vi = sec_vecs[i]
            ni = float(np.linalg.norm(vi))
            if ni < 1e-6:
                continue
            for j in range(i + 1, len(raw_sections)):
                if j in used:
                    continue
                vj = sec_vecs[j]
                nj = float(np.linalg.norm(vj))
                if nj < 1e-6:
                    continue
                sim = float(np.dot(vi, vj) / (ni * nj))
                # Also require bar-level SSM diagonal consistency when lengths are close.
                len_i = raw_sections[i]["end_bar"] - raw_sections[i]["start_bar"]
                len_j = raw_sections[j]["end_bar"] - raw_sections[j]["start_bar"]
                if sim >= 0.90 and min(len_i, len_j) / max(len_i, len_j) >= 0.75:
                    sub = ssm[raw_sections[i]["start_bar"] : raw_sections[i]["start_bar"] + min(len_i, len_j),
                              raw_sections[j]["start_bar"] : raw_sections[j]["start_bar"] + min(len_i, len_j)]
                    diag_sim = float(np.mean(np.diag(sub)))
                    if diag_sim >= 0.85:
                        members.append(j)
                        sims.append((sim + diag_sim) * 0.5)
                        used.add(j)
            if len(members) >= 2:
                used.add(i)
                repeat_groups.append({
                    "group_id": f"G{gid}",
                    "role": raw_sections[i]["role"],
                    "instances": [raw_sections[m]["section_id"] for m in members],
                    "similarity": round(float(np.mean(sims)), 3),
                })
                gid += 1
    return raw_sections, repeat_groups


def _tempo_feel(bpm: float) -> str:
    if bpm < 92:
        return "slow_ballad"
    if bpm < 126:
        return "mid_groove"
    if bpm < 162:
        return "upbeat_pop"
    return "high_bpm_fast"


def extract_music_score(
    stems: dict[str, np.ndarray],
    *,
    sample_rate: int = TARGET_SR,
    bpm: float,
    offset_ms: float = 0.0,
    meter: int = 4,
    duration_ms: float | None = None,
    timing_points=(),
    stem_source: str = "bs_roformer_sw",
    neural_stems: bool = True,
) -> dict:
    """Build full bar/beat-level 5-stem semantic music score JSON."""
    if not isinstance(stems, dict):
        raise ValueError("stems 必须为字典")
    if bpm <= 0 or not math.isfinite(bpm):
        raise ValueError("BPM 必须为正有限数")
    meter = max(1, int(meter))
    clean = {name: _mono_f32(stems.get(name)) for name in (*PRIMARY_ACTORS, "bass")}
    max_len = max((arr.size for arr in clean.values()), default=0)
    if duration_ms is None:
        duration_ms = round(max_len * 1000.0 / max(1, sample_rate), 1)
    duration_ms = max(0.0, float(duration_ms))

    # Align stem arrays cleanly to common length without dropping signal.
    for name in list(clean):
        arr = clean[name]
        if arr.size < max_len:
            clean[name] = np.pad(arr, (0, max_len - arr.size))
        elif arr.size > max_len:
            clean[name] = arr[:max_len]

    redlines = parse_redlines(timing_points, bpm=bpm, offset_ms=offset_ms, meter=meter, strict_lines=False)
    active_bpm = (60000.0 / redlines[0].beat_ms) if (redlines and redlines[0].beat_ms > 0) else float(bpm)
    active_offset = redlines[0].offset_ms if redlines else float(offset_ms)
    beat_ms = 60000.0 / active_bpm
    bar_ms = beat_ms * meter

    # 1. Drum sub-band transient event streams (Kick / Snare / Cymbal).
    tempo_gap = max(95.0, min(220.0, beat_ms * 0.30))
    drums = clean["drums"]
    kick_events = _detect_band_onsets(_bandpass(drums, sample_rate, 30.0, 130.0), sample_rate, min_gap_ms=tempo_gap)
    snare_events = _detect_band_onsets(_bandpass(drums, sample_rate, 160.0, 2200.0), sample_rate, min_gap_ms=tempo_gap)
    cymbal_events = _detect_band_onsets(_bandpass(drums, sample_rate, 4500.0, min(10500.0, sample_rate * 0.48)), sample_rate, min_gap_ms=max(120.0, tempo_gap))
    for kind, evs in (("kick", kick_events), ("snare", snare_events), ("cymbal", cymbal_events)):
        for ev in evs:
            b, bt = _locate_bar_beat(ev["time_ms"], active_bpm, active_offset, meter)
            ev["actor"] = f"drums_{kind}"
            ev["bar"] = b
            ev["beat"] = bt

    # 2. Vocal phrase, pitch contour & breath gaps.
    vocal_events, vocal_phrases = _extract_vocal_events_and_phrases(
        clean["vocals"], sample_rate, bpm=active_bpm, offset_ms=active_offset, meter=meter,
    )

    # 3. Piano / Guitar / Other onset cues.
    melodic_events: dict[str, list[dict]] = {}
    for actor in ("piano", "guitar", "other"):
        evs = _detect_band_onsets(
            clean[actor], sample_rate,
            min_gap_ms=max(130.0, tempo_gap * 1.15),
            prominence_ratio=0.34,
            local_ratio=1.65,
        )
        for ev in evs:
            b, bt = _locate_bar_beat(ev["time_ms"], active_bpm, active_offset, meter)
            ev["actor"] = actor
            ev["bar"] = b
            ev["beat"] = bt
        melodic_events[actor] = evs

    # 4. Build bar-by-bar ledger (never lets bass become dominant_actor).
    # Cap per-actor transient density inside each bar to prevent spectral noise floods.
    MAX_EVENTS_PER_ACTOR_PER_BAR = 8
    bar_count = max(1, int(math.ceil(max(0.0, duration_ms - active_offset) / bar_ms))) if duration_ms > 0 else 0
    actor_peaks = {
        name: max(1e-5, float(np.sqrt(np.mean(np.square(clean[name], dtype=np.float64)))) * 2.5)
        for name in (*PRIMARY_ACTORS, "bass")
    }
    bars: list[dict] = []
    bar_actor_events: dict[tuple[int, str], list[dict]] = {}
    for ev in (*kick_events, *snare_events, *cymbal_events, *melodic_events["piano"], *melodic_events["guitar"], *melodic_events["other"]):
        bar_actor_events.setdefault((ev["bar"], ev["actor"]), []).append(ev)
    bar_events_map: dict[int, list[dict]] = {}
    for (bar_idx_key, _actor), ev_list in bar_actor_events.items():
        if len(ev_list) > MAX_EVENTS_PER_ACTOR_PER_BAR:
            ev_list = sorted(ev_list, key=lambda x: -float(x.get("strength", 0.0)))[:MAX_EVENTS_PER_ACTOR_PER_BAR]
        bar_events_map.setdefault(bar_idx_key, []).extend(ev_list)
    for ev in vocal_events:
        bar_events_map.setdefault(ev["bar"], []).append({
            "time_ms": ev["start_ms"],
            "end_ms": ev["end_ms"],
            "actor": "vocals",
            "bar": ev["bar"],
            "beat": ev["beat"],
            "strength": ev["energy"],
            "duration_beats": ev["duration_beats"],
            "pitch_hz": ev["pitch_hz"],
            "pitch_contour": ev["pitch_contour"],
        })

    raw_energies = []
    bass_rms_list = []
    for bar_idx in range(bar_count):
        s_ms = max(0.0, active_offset + bar_idx * bar_ms)
        e_ms = min(duration_ms, active_offset + (bar_idx + 1) * bar_ms)
        s_samp = max(0, min(max_len, int(round(s_ms * sample_rate / 1000.0))))
        e_samp = max(s_samp, min(max_len, int(round(e_ms * sample_rate / 1000.0))))
        actor_energy = {}
        for actor in PRIMARY_ACTORS:
            seg = clean[actor][s_samp:e_samp]
            rms = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64)))) if seg.size else 0.0
            actor_energy[actor] = round(min(1.0, rms / actor_peaks[actor]), 3)
        bass_seg = clean["bass"][s_samp:e_samp]
        b_rms = float(np.sqrt(np.mean(np.square(bass_seg, dtype=np.float64)))) if bass_seg.size else 0.0
        b_norm = round(min(1.0, b_rms / actor_peaks["bass"]), 3)
        bass_rms_list.append(b_norm)
        total_e = float(np.mean([actor_energy[a] for a in PRIMARY_ACTORS]))
        raw_energies.append(total_e)
        dominant = max(PRIMARY_ACTORS, key=lambda a: actor_energy[a])
        active_actors = [a for a in PRIMARY_ACTORS if actor_energy[a] >= 0.22]
        events_here = sorted(bar_events_map.get(bar_idx, []), key=lambda x: x["time_ms"])
        bars.append({
            "bar_index": bar_idx,
            "start_ms": round(s_ms, 1),
            "end_ms": round(e_ms, 1),
            "bpm": round(active_bpm, 4),
            "meter": meter,
            "section_id": "S1",
            "section_role": "verse",
            "energy_norm": 0.0,
            "dominant_actor": dominant,
            "active_actors": active_actors,
            "actor_energy": actor_energy,
            "bass_rms": b_norm,
            "bass_drop_cue": False,
            "beat_events": events_here,
        })

    max_raw = max(raw_energies, default=1.0) or 1.0
    for idx, bar in enumerate(bars):
        bar["energy_norm"] = round(min(1.0, raw_energies[idx] / max_raw), 3)
        if idx > 0 and bass_rms_list[idx] >= 0.55 and (bass_rms_list[idx] - bass_rms_list[idx - 1]) >= 0.28:
            bar["bass_drop_cue"] = True

    sections, repeat_groups = _segment_and_pair_bars(bars)
    vocal_bars = sum(1 for b in bars if b["actor_energy"]["vocals"] >= 0.25)
    all_drum_events = len(kick_events) + len(snare_events) + len(cymbal_events)
    e_vals = [b["energy_norm"] for b in bars] or [0.0]

    return {
        "schema_version": SCHEMA_VERSION,
        "stem_source": str(stem_source),
        "neural_stems": bool(neural_stems),
        "primary_actors": list(PRIMARY_ACTORS),
        "aux_bass_only": True,
        "song_profile": {
            "bpm": round(active_bpm, 4),
            "offset_ms": round(active_offset, 2),
            "meter": meter,
            "tempo_feel": _tempo_feel(active_bpm),
            "duration_s": round(duration_ms / 1000.0, 2),
            "bar_count": len(bars),
            "vocal_coverage": round(vocal_bars / max(1, len(bars)), 3),
            "piano_prominence": round(float(np.mean([b["actor_energy"]["piano"] for b in bars])) if bars else 0.0, 3),
            "guitar_prominence": round(float(np.mean([b["actor_energy"]["guitar"] for b in bars])) if bars else 0.0, 3),
            "drum_density_per_bar": round(all_drum_events / max(1, len(bars)), 2),
            "dynamic_range": round(float(max(e_vals) - min(e_vals)), 3),
        },
        "sections": sections,
        "repeat_groups": repeat_groups,
        "vocal_phrases": vocal_phrases,
        "drum_summary": {
            "kick_count": len(kick_events),
            "snare_count": len(snare_events),
            "cymbal_count": len(cymbal_events),
        },
        "bars": bars,
    }


def analyze_or_load_music_score(
    audio_sha256: str,
    *,
    media_cache: MediaCache,
    stems: dict[str, np.ndarray],
    sample_rate: int,
    bpm: float,
    offset_ms: float = 0.0,
    meter: int = 4,
    duration_ms: float | None = None,
    timing_points=(),
    engine_id: str,
    neural_stems: bool = True,
    title: str | None = None,
) -> tuple[dict, bool, str]:
    key = music_score_key(engine_id, bpm, offset_ms, meter)
    cached = media_cache.get_music_score(audio_sha256, key)
    if cached is not None:
        return cached, True, key
    score = extract_music_score(
        stems,
        sample_rate=sample_rate,
        bpm=bpm,
        offset_ms=offset_ms,
        meter=meter,
        duration_ms=duration_ms,
        timing_points=timing_points,
        stem_source=engine_id,
        neural_stems=neural_stems,
    )
    media_cache.put_music_score(audio_sha256, key, score, title=title)
    return score, False, key
