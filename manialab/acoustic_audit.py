"""Non-destructive 5-stem acoustic boundary audit and hard-defect repair.

Core anti-rigidity invariant:
- NEVER flags or deletes notes inside active musical phrases merely for lacking
  a sharp attack transient (respects expressive Dumps, subdivisions, rolls,
  swells, and soft accompaniment).
- Deterministically fixes only 100% objective hard defects:
  1. Dead-air outro/intro notes & silent trailing LN tails beyond all-stem silence;
  2. V32 chunk-seam dropouts where vocals/drums are active but the chart goes empty.
- Reports mid-song ``true_silence_notes`` and post-gap ``phrase_entry_leaks`` with
  acoustic evidence so the LLM can make context-aware musical judgments.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .domain import Note
from .timing import snap_musical_ms


_STEM_ORDER = ("vocals", "drums", "piano", "guitar", "other", "bass")


def _to_mono_f32(arr: Any) -> np.ndarray | None:
    if arr is None:
        return None
    data = np.asarray(arr)
    if data.size == 0:
        return None
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data.astype(np.float32, copy=False)


def _rms_envelope(mono: np.ndarray, sample_rate: int, hop_ms: float) -> np.ndarray:
    hop = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    n_frames = len(mono) // hop
    if n_frames <= 0:
        val = float(np.sqrt(np.mean(mono * mono) + 1e-12))
        return np.array([val], dtype=np.float32)
    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    return np.sqrt(np.mean(frames * frames, axis=1) + 1e-12).astype(np.float32, copy=False)


def _snap_nearest(value_ms: float, *, bpm: float, offset_ms: float, division: int, musical_grid: bool) -> int:
    beat_ms = 60000.0 / max(10.0, float(bpm))
    grid_ms = beat_ms / max(1, int(division))
    if musical_grid:
        return max(0, int(round(snap_musical_ms(value_ms, bpm, offset_ms))))
    return max(0, int(round(offset_ms + round((value_ms - offset_ms) / grid_ms) * grid_ms)))


def _snap_floor(value_ms: float, *, bpm: float, offset_ms: float, division: int) -> int:
    beat_ms = 60000.0 / max(10.0, float(bpm))
    grid_ms = beat_ms / max(1, int(division))
    return max(0, int(round(offset_ms + math.floor((value_ms - offset_ms) / grid_ms) * grid_ms)))


def _bar_beat(time_ms: float, *, bpm: float, offset_ms: float, meter: int) -> tuple[int, float]:
    beat_ms = 60000.0 / max(10.0, float(bpm))
    beats = max(0.0, (time_ms - offset_ms) / beat_ms)
    m = max(1, int(meter))
    bar = int(beats // m)
    beat = round(beats - bar * m, 3)
    return bar, beat


def _free_lanes_at(notes: list[Note], time_ms: int, keys: int, *, pad_ms: int = 70) -> list[int]:
    return [
        lane for lane in range(keys)
        if not any(n.lane == lane and n.start <= time_ms + pad_ms and n.end >= time_ms - pad_ms for n in notes)
    ]


def _empty_audit() -> dict[str, Any]:
    return {
        "available": False,
        "duration_ms": 0,
        "first_audible_ms": 0,
        "last_audible_ms": 0,
        "silence_threshold": 0.0,
        "dead_air_notes": [],
        "dead_air_tails": [],
        "true_silence_notes": [],
        "seam_dropouts": [],
        "phrase_entry_leaks": [],
        "summary": {
            "outro_dead_air_count": 0,
            "intro_dead_air_count": 0,
            "dead_air_tail_count": 0,
            "true_silence_count": 0,
            "seam_dropout_count": 0,
            "phrase_entry_leak_count": 0,
        },
    }


def audit_chart_acoustics(
    notes: list[Note],
    *,
    stems: dict[str, Any] | None,
    sample_rate: int,
    bpm: float,
    offset_ms: float = 0.0,
    meter: int = 4,
    division: int = 4,
    keys: int = 7,
    music_score: dict | None = None,
    section_boundaries_ms: list[int | float] | tuple[int | float, ...] = (),
    musical_grid: bool = False,
) -> dict[str, Any]:
    """Audit notes against cached 5-stem RMS envelopes without penalizing Dumps."""
    if not stems or not isinstance(stems, dict) or sample_rate <= 0:
        return _empty_audit()

    hop_ms = 25.0
    envs: dict[str, np.ndarray] = {}
    min_len = None
    for name in _STEM_ORDER:
        mono = _to_mono_f32(stems.get(name))
        if mono is None:
            continue
        env = _rms_envelope(mono, int(sample_rate), hop_ms)
        envs[name] = env
        min_len = len(env) if min_len is None else min(min_len, len(env))
    if not envs or not min_len or min_len <= 0:
        return _empty_audit()

    mix_sq = np.zeros(min_len, dtype=np.float32)
    for name, env in envs.items():
        trimmed = env[:min_len]
        envs[name] = trimmed
        mix_sq += trimmed * trimmed
    mix_rms = np.sqrt(mix_sq + 1e-12)
    duration_ms = int(round(min_len * hop_ms))
    peak_mix = float(np.percentile(mix_rms, 99))
    if peak_mix < 1e-4:
        return _empty_audit()

    silence_thr = max(0.0025, peak_mix * 0.015)
    above = mix_rms > silence_thr
    audible_idx = np.where(above)[0]
    if len(audible_idx) == 0:
        return _empty_audit()

    first_idx = int(audible_idx[0])
    for idx in audible_idx:
        i = int(idx)
        if int(np.sum(above[i : min(min_len, i + 4)])) >= 2:
            first_idx = i
            break
    last_idx = int(audible_idx[-1])
    for idx in audible_idx[::-1]:
        i = int(idx)
        if int(np.sum(above[max(0, i - 3) : i + 1])) >= 2:
            last_idx = i
            break

    first_audible_ms = int(round(first_idx * hop_ms))
    last_audible_ms = int(round(last_idx * hop_ms))
    beat_ms = 60000.0 / max(10.0, float(bpm))
    bar_ms = beat_ms * max(1, int(meter))

    dead_air_notes: list[dict] = []
    dead_air_tails: list[dict] = []
    true_silence_notes: list[dict] = []

    for n in notes:
        if n.start > last_audible_ms + 250:
            bar, beat = _bar_beat(n.start, bpm=bpm, offset_ms=offset_ms, meter=meter)
            dead_air_notes.append({
                "kind": "outro_dead_air",
                "start_ms": int(n.start),
                "end_ms": int(n.end),
                "lane": int(n.lane),
                "bar": bar,
                "beat": beat,
            })
        elif n.start < first_audible_ms - 250:
            bar, beat = _bar_beat(n.start, bpm=bpm, offset_ms=offset_ms, meter=meter)
            dead_air_notes.append({
                "kind": "intro_dead_air",
                "start_ms": int(n.start),
                "end_ms": int(n.end),
                "lane": int(n.lane),
                "bar": bar,
                "beat": beat,
            })
        else:
            if n.end > n.start and n.end > last_audible_ms + 400:
                trim_cap = last_audible_ms + 120
                snapped_trim = _snap_floor(trim_cap, bpm=bpm, offset_ms=offset_ms, division=division)
                if snapped_trim < n.start + 60:
                    snapped_trim = int(n.start)
                if snapped_trim < n.end:
                    bar, beat = _bar_beat(n.start, bpm=bpm, offset_ms=offset_ms, meter=meter)
                    dead_air_tails.append({
                        "kind": "dead_air_tail",
                        "start_ms": int(n.start),
                        "end_ms": int(n.end),
                        "lane": int(n.lane),
                        "suggested_trim_ms": int(snapped_trim),
                        "bar": bar,
                        "beat": beat,
                    })
            # Mid-song absolute dead silence across ALL stems (±300ms).
            i0 = max(0, int((n.start - 300) // hop_ms))
            i1 = min(min_len, int((n.start + 300) // hop_ms) + 1)
            if i1 > i0 and float(np.max(mix_rms[i0:i1])) < silence_thr * 0.75:
                bar, beat = _bar_beat(n.start, bpm=bpm, offset_ms=offset_ms, meter=meter)
                true_silence_notes.append({
                    "kind": "true_silence_note",
                    "time_ms": int(n.start),
                    "lane": int(n.lane),
                    "bar": bar,
                    "beat": beat,
                    "mix_ratio": round(float(np.max(mix_rms[i0:i1])) / max(peak_mix, 1e-6), 4),
                })

    # Normalize vocals and drums for seam-dropout detection.
    voc_env = envs.get("vocals")
    drum_env = envs.get("drums")
    peak_voc = float(np.percentile(voc_env, 99)) if voc_env is not None else 0.0
    peak_drum = float(np.percentile(drum_env, 99)) if drum_env is not None else 0.0

    cand_boundaries: list[float] = [float(b) for b in (section_boundaries_ms or ())]
    if isinstance(music_score, dict):
        for sec in (music_score.get("sections") or []):
            if not isinstance(sec, dict):
                continue
            if sec.get("start_ms") is not None:
                cand_boundaries.append(float(sec["start_ms"]))
            elif sec.get("start_bar") is not None:
                cand_boundaries.append(offset_ms + int(sec["start_bar"]) * bar_ms)

    seam_dropouts: list[dict] = []
    seen_seam_ms: list[int] = []
    for raw_b in sorted(cand_boundaries):
        if not (first_audible_ms + 500 <= raw_b <= last_audible_ms - 500):
            continue
        t_grid = _snap_nearest(raw_b, bpm=bpm, offset_ms=offset_ms, division=division, musical_grid=musical_grid)
        if any(abs(prev - t_grid) <= 120 for prev in seen_seam_ms):
            continue
        i0 = max(0, int((t_grid - 30) // hop_ms))
        i1 = min(min_len, int((t_grid + 140) // hop_ms) + 1)
        if i1 <= i0:
            continue
        voc_rel = float(np.max(voc_env[i0:i1])) / max(peak_voc, 1e-6) if (voc_env is not None and peak_voc >= 0.004) else 0.0
        drum_rel = float(np.max(drum_env[i0:i1])) / max(peak_drum, 1e-6) if (drum_env is not None and peak_drum >= 0.004) else 0.0
        if voc_rel < 0.22 and drum_rel < 0.25:
            continue
        if any(abs(n.start - t_grid) <= 80 for n in notes):
            continue
        free_lanes = _free_lanes_at(notes, t_grid, keys, pad_ms=70)
        if not free_lanes:
            continue
        seen_seam_ms.append(t_grid)
        bar, beat = _bar_beat(t_grid, bpm=bpm, offset_ms=offset_ms, meter=meter)
        chord_size = 2 if (voc_rel >= 0.25 and drum_rel >= 0.25 and len(free_lanes) >= 2) else 1
        seam_dropouts.append({
            "kind": "seam_dropout",
            "time_ms": int(t_grid),
            "bar": bar,
            "beat": beat,
            "voc_energy": round(voc_rel, 3),
            "drum_energy": round(drum_rel, 3),
            "suggested_chord_size": chord_size,
            "suggested_duration_beats": 0.5 if voc_rel >= 0.30 else 0.0,
            "free_lanes": free_lanes,
        })

    # Post-gap vocal phrase entries (20ms resolution for crisp syllable onset).
    phrase_entry_leaks: list[dict] = []
    raw_voc = _to_mono_f32(stems.get("vocals"))
    if raw_voc is not None and len(raw_voc) > int(sample_rate * 0.5):
        v_hop_ms = 20.0
        v20 = _rms_envelope(raw_voc, int(sample_rate), v_hop_ms)
        pk_v20 = float(np.percentile(v20, 99))
        if pk_v20 >= 0.005:
            v_thr = max(0.005, pk_v20 * 0.10)
            v_on = v20 > v_thr
            silent_run = 0
            i = 0
            seen_entries: list[int] = []
            while i < len(v_on):
                if not v_on[i]:
                    silent_run += 1
                    i += 1
                    continue
                if silent_run >= 50:  # >= 1.0s vocal silence
                    win = v_on[i : min(len(v_on), i + 14)]
                    if int(np.sum(win)) >= 7:  # >= 140ms sustained out of 280ms
                        t_entry = i * v_hop_ms
                        win_rms = v20[i : min(len(v20), i + 14)]
                        v_rel = float(np.max(win_rms)) / max(pk_v20, 1e-6)
                        if v_rel >= 0.16 and first_audible_ms <= t_entry <= last_audible_ms:
                            has_note = any(-85 <= (n.start - t_entry) <= 95 for n in notes)
                            if not has_note:
                                t_grid = _snap_nearest(
                                    t_entry, bpm=bpm, offset_ms=offset_ms, division=division, musical_grid=musical_grid,
                                )
                                covered_seam = any(abs(s["time_ms"] - t_grid) <= 90 for s in seam_dropouts)
                                dup_entry = any(abs(prev - t_grid) <= 120 for prev in seen_entries)
                                free_lanes = _free_lanes_at(notes, t_grid, keys, pad_ms=70)
                                if not covered_seam and not dup_entry and free_lanes:
                                    seen_entries.append(t_grid)
                                    bar, beat = _bar_beat(t_grid, bpm=bpm, offset_ms=offset_ms, meter=meter)
                                    # Estimate hold length up to ~1.5 beats while vocals stay active.
                                    k_end = i
                                    while k_end < min(len(v_on), i + 45) and v_on[k_end]:
                                        k_end += 1
                                    sustain_beats = ((k_end - i) * v_hop_ms) / beat_ms
                                    phrase_entry_leaks.append({
                                        "kind": "phrase_entry_leak",
                                        "time_ms": int(t_grid),
                                        "raw_entry_ms": int(round(t_entry)),
                                        "bar": bar,
                                        "beat": beat,
                                        "gap_before_s": round(silent_run * v_hop_ms / 1000.0, 2),
                                        "voc_energy": round(v_rel, 3),
                                        "suggested_duration_beats": round(min(1.5, sustain_beats), 2) if sustain_beats >= 0.45 else 0.0,
                                        "free_lanes": free_lanes,
                                    })
                silent_run = 0
                while i < len(v_on) and v_on[i]:
                    i += 1

    outro_count = sum(1 for d in dead_air_notes if d["kind"] == "outro_dead_air")
    intro_count = sum(1 for d in dead_air_notes if d["kind"] == "intro_dead_air")
    return {
        "available": True,
        "duration_ms": duration_ms,
        "first_audible_ms": first_audible_ms,
        "last_audible_ms": last_audible_ms,
        "silence_threshold": round(silence_thr, 5),
        "dead_air_notes": dead_air_notes,
        "dead_air_tails": dead_air_tails,
        "true_silence_notes": true_silence_notes,
        "seam_dropouts": seam_dropouts,
        "phrase_entry_leaks": phrase_entry_leaks,
        "summary": {
            "outro_dead_air_count": outro_count,
            "intro_dead_air_count": intro_count,
            "dead_air_tail_count": len(dead_air_tails),
            "true_silence_count": len(true_silence_notes),
            "seam_dropout_count": len(seam_dropouts),
            "phrase_entry_leak_count": len(phrase_entry_leaks),
        },
    }


def compute_tick_energy_profile(
    stems: dict[str, Any] | None,
    sample_rate: int,
    *,
    bpm: float,
    offset_ms: float = 0.0,
    meter: int = 4,
    division: int = 4,
    start_bar: int = 0,
    end_bar: int = 4,
) -> dict[tuple[int, int], dict[str, int]]:
    """Compute 0..9 single-digit per-stem energy sidebar map for ASCII rendering."""
    if not stems or not isinstance(stems, dict) or sample_rate <= 0:
        return {}
    key_map = (("v", "vocals"), ("d", "drums"), ("p", "piano"), ("g", "guitar"), ("o", "other"))
    monos: dict[str, np.ndarray] = {}
    peaks: dict[str, float] = {}
    for short, stem_name in key_map:
        mono = _to_mono_f32(stems.get(stem_name))
        if mono is None:
            continue
        env = _rms_envelope(mono, int(sample_rate), 25.0)
        pk = float(np.percentile(env, 99))
        if pk < 1e-4:
            peaks[short] = 1.0
        else:
            peaks[short] = pk
        monos[short] = env
    if not monos:
        return {}

    beat_ms = 60000.0 / max(10.0, float(bpm))
    step_ms = beat_ms / max(1, int(division))
    bar_steps = max(1, int(meter) * int(division))
    out: dict[tuple[int, int], dict[str, int]] = {}
    for bar in range(start_bar, end_bar):
        b_start = offset_ms + bar * meter * beat_ms
        for s in range(bar_steps):
            t_ms = b_start + s * step_ms
            i0 = max(0, int((t_ms - 15) // 25.0))
            i1 = max(i0 + 1, int((t_ms + max(60.0, step_ms * 0.7)) // 25.0))
            row: dict[str, int] = {}
            for short, env in monos.items():
                if i0 >= len(env):
                    row[short] = 0
                    continue
                seg = env[i0 : min(len(env), i1)]
                val = float(np.mean(seg)) / peaks[short] if seg.size else 0.0
                row[short] = max(0, min(9, int(round(min(1.0, val) * 9))))
            out[(bar, s)] = row
    return out


def _estimate_f0_hz(frame: np.ndarray, sample_rate: int, fmin: float = 80.0, fmax: float = 1100.0) -> float | None:
    """Estimate dominant fundamental frequency via FFT autocorrelation."""
    n = len(frame)
    if n < 64:
        return None
    rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
    if rms < 0.008:
        return None
    x = frame - float(np.mean(frame))
    windowed = x * np.hanning(n)
    nfft = 1 << (n * 2 - 1).bit_length()
    spec = np.fft.rfft(windowed, n=nfft)
    ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[:n]
    if ac[0] <= 1e-9:
        return None
    lag_min = max(1, int(sample_rate / fmax))
    lag_max = min(n - 1, int(sample_rate / fmin))
    if lag_max <= lag_min:
        return None
    seg = ac[lag_min:lag_max]
    peak_i = int(np.argmax(seg))
    peak_val = float(seg[peak_i]) / float(ac[0])
    if peak_val < 0.28:
        return None
    lag = lag_min + peak_i
    return float(sample_rate) / float(lag)


def compute_tick_pitch_contour(
    stems: dict[str, Any] | None,
    sample_rate: int,
    *,
    bpm: float,
    offset_ms: float = 0.0,
    meter: int = 4,
    division: int = 4,
    start_bar: int = 0,
    end_bar: int = 4,
) -> dict[tuple[int, int], str]:
    """Compute relative pitch contour tokens (e.g. 'P5 ↑', 'P5 =', 'P3 ↓') per grid tick.

    Uses vocals primarily and falls back to piano+guitar+other when vocals are quiet.
    """
    if not stems or not isinstance(stems, dict) or sample_rate <= 0:
        return {}
    voc = _to_mono_f32(stems.get("vocals"))
    acc_parts = [
        _to_mono_f32(stems.get(k))
        for k in ("piano", "guitar", "other")
    ]
    acc_parts = [p for p in acc_parts if p is not None and p.size > 0]
    acc: np.ndarray | None = None
    if acc_parts:
        min_n = min(len(p) for p in acc_parts)
        acc = np.zeros(min_n, dtype=np.float32)
        for p in acc_parts:
            acc += p[:min_n]
    if voc is None and acc is None:
        return {}

    sr = int(sample_rate)
    beat_ms = 60000.0 / max(10.0, float(bpm))
    step_ms = beat_ms / max(1, int(division))
    bar_steps = max(1, int(meter) * int(division))
    win_samples = max(256, int(round(sr * max(0.06, min(0.14, step_ms / 1000.0 * 0.9)))))

    raw_midi: dict[tuple[int, int], float] = {}
    for bar in range(start_bar, end_bar):
        b_start = offset_ms + bar * meter * beat_ms
        for s in range(bar_steps):
            t_ms = b_start + s * step_ms
            i0 = max(0, int(round(t_ms * sr / 1000.0)))
            f0 = None
            if voc is not None and i0 + win_samples <= len(voc):
                f0 = _estimate_f0_hz(voc[i0 : i0 + win_samples], sr)
            if f0 is None and acc is not None and i0 + win_samples <= len(acc):
                f0 = _estimate_f0_hz(acc[i0 : i0 + win_samples], sr)
            if f0 is not None and f0 > 0:
                midi = 69.0 + 12.0 * math.log2(f0 / 440.0)
                raw_midi[(bar, s)] = midi

    if not raw_midi:
        return {}
    vals = sorted(raw_midi.values())
    lo = vals[max(0, int(len(vals) * 0.05))]
    hi = vals[min(len(vals) - 1, int(len(vals) * 0.95))]
    span = max(6.0, hi - lo)

    out: dict[tuple[int, int], str] = {}
    prev_m: float | None = None
    for bar in range(start_bar, end_bar):
        for s in range(bar_steps):
            key = (bar, s)
            if key not in raw_midi:
                continue
            m = raw_midi[key]
            bucket = max(0, min(9, int(round(((m - lo) / span) * 9.0))))
            if prev_m is None:
                arrow = "="
            elif m - prev_m >= 1.2:
                arrow = "↑"
            elif prev_m - m >= 1.2:
                arrow = "↓"
            else:
                arrow = "="
            out[key] = f"P{bucket}{arrow}"
            prev_m = m
    return out


def detect_phrase_repeats(
    stems: dict[str, Any] | None,
    sample_rate: int,
    *,
    bpm: float,
    offset_ms: float = 0.0,
    meter: int = 4,
    bar_count: int = 0,
) -> list[dict[str, Any]]:
    """Detect repeating 4-bar and adjacent 2-bar musical twins via chroma+energy cosine similarity."""
    if not stems or not isinstance(stems, dict) or sample_rate <= 0:
        return []
    parts = [
        _to_mono_f32(stems.get(k))
        for k in ("vocals", "piano", "guitar", "other")
    ]
    parts = [p for p in parts if p is not None and p.size > 0]
    if not parts:
        return []
    min_n = min(len(p) for p in parts)
    mix = np.zeros(min_n, dtype=np.float32)
    for p in parts:
        mix += p[:min_n]
    sr = int(sample_rate)
    beat_ms = 60000.0 / max(10.0, float(bpm))
    bar_ms = beat_ms * max(1, int(meter))
    total_bars = int(bar_count) if bar_count > 0 else int((min_n * 1000.0 / sr - offset_ms) / max(1.0, bar_ms))
    if total_bars < 4:
        return []

    half_beat_ms = beat_ms * 0.5
    win_len = max(256, int(round(sr * half_beat_ms / 1000.0)))
    # Precompute 14-dim feature (12 chroma + log-rms + spectral centroid proxy) per half-beat.
    feats: list[np.ndarray] = []
    steps_per_bar = max(1, int(meter) * 2)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / sr)
    valid_mask = (freqs >= 80.0) & (freqs <= 2000.0)
    valid_freqs = freqs[valid_mask]
    chroma_bins = np.mod(np.round(69.0 + 12.0 * np.log2(np.maximum(valid_freqs, 1.0) / 440.0)).astype(np.int32), 12)
    window_fn = np.hanning(win_len).astype(np.float32)

    for b in range(total_bars):
        b_start = offset_ms + b * bar_ms
        bar_vec: list[np.ndarray] = []
        for s in range(steps_per_bar):
            t_ms = b_start + s * half_beat_ms
            i0 = max(0, int(round(t_ms * sr / 1000.0)))
            if i0 + win_len > min_n:
                bar_vec.append(np.zeros(14, dtype=np.float32))
                continue
            seg = mix[i0 : i0 + win_len]
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            mag = np.abs(np.fft.rfft(seg * window_fn))
            mag_v = mag[valid_mask]
            chroma = np.zeros(12, dtype=np.float32)
            np.add.at(chroma, chroma_bins, mag_v)
            c_norm = float(np.linalg.norm(chroma))
            if c_norm > 1e-6:
                chroma /= c_norm
            log_e = float(math.log1p(rms * 10.0))
            centroid = float(np.sum(valid_freqs * mag_v) / max(1e-6, float(np.sum(mag_v)))) / 2000.0
            vec = np.concatenate([chroma, np.array([log_e, centroid], dtype=np.float32)])
            bar_vec.append(vec)
        feats.append(np.concatenate(bar_vec))

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-5 or nb < 1e-5:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    repeats: list[dict[str, Any]] = []
    used_targets: set[int] = set()
    # Scan 4-bar repeating twins first.
    for i in range(0, max(0, total_bars - 7)):
        va = np.concatenate(feats[i : i + 4])
        if float(np.linalg.norm(va)) < 0.5:
            continue
        best_j = -1
        best_sim = 0.0
        for j in range(i + 4, total_bars - 3):
            if j in used_targets:
                continue
            vb = np.concatenate(feats[j : j + 4])
            sim = _cos(va, vb)
            if sim > best_sim:
                best_sim = sim
                best_j = j
        if best_j >= 0 and best_sim >= 0.86:
            repeats.append({
                "source_start_bar": i,
                "source_end_bar": i + 4,
                "target_start_bar": best_j,
                "target_end_bar": best_j + 4,
                "length_bars": 4,
                "similarity": round(best_sim, 3),
            })
            for k in range(best_j, best_j + 4):
                used_targets.add(k)
            if len(repeats) >= 12:
                break

    # Scan adjacent 2-bar immediate echoes.
    for i in range(0, max(0, total_bars - 3)):
        j = i + 2
        if j in used_targets:
            continue
        va = np.concatenate(feats[i : i + 2])
        vb = np.concatenate(feats[j : j + 2])
        if float(np.linalg.norm(va)) < 0.4:
            continue
        sim = _cos(va, vb)
        if sim >= 0.88:
            repeats.append({
                "source_start_bar": i,
                "source_end_bar": i + 2,
                "target_start_bar": j,
                "target_end_bar": j + 2,
                "length_bars": 2,
                "similarity": round(sim, 3),
            })
            used_targets.add(j)
            used_targets.add(j + 1)
            if len(repeats) >= 20:
                break

    repeats.sort(key=lambda r: (r["source_start_bar"], -r["length_bars"]))
    return repeats


def _pick_balanced_lanes(notes: list[Note], free_lanes: list[int], time_ms: int, count: int, keys: int) -> list[int]:
    """Select balanced lane(s) avoiding rapid ±140ms same-lane jacks."""
    if not free_lanes or count <= 0:
        return []
    no_jack = [
        l for l in free_lanes
        if not any(n.lane == l and (abs(n.start - time_ms) <= 140 or abs(n.end - time_ms) <= 140) for n in notes)
    ]
    pool = no_jack if len(no_jack) >= count else free_lanes
    center = (keys - 1) / 2.0
    if count == 1:
        return [min(pool, key=lambda l: (abs(l - center), l))]
    # Pick a symmetric-feeling pair across left/right halves when possible.
    left = [l for l in pool if l < center]
    right = [l for l in pool if l > center]
    if left and right:
        l_pick = max(left)
        r_pick = min(right)
        picks = [l_pick, r_pick]
        for l in sorted(pool, key=lambda x: (abs(x - center), x)):
            if len(picks) >= count:
                break
            if l not in picks:
                picks.append(l)
        return sorted(picks[:count])
    return sorted(sorted(pool, key=lambda l: (abs(l - center), l))[:count])


def apply_acoustic_boundary_fixes(
    notes: list[Note],
    audit: dict[str, Any] | None,
    *,
    keys: int,
    bpm: float,
    offset_ms: float = 0.0,
    division: int = 4,
    musical_grid: bool = False,
    auto_fill_high_conf_entries: bool = False,
) -> tuple[list[Note], dict[str, Any]]:
    """Deterministically fix objective dead-air and seam defects only.

    NEVER deletes mid-song ``true_silence_notes`` (left for LLM review).
    """
    report = {
        "removed_dead_air": 0,
        "trimmed_dead_air_tails": 0,
        "repaired_seams": 0,
        "filled_entries": 0,
        "timestamps_ms": [],
        "creation_notes": [],
    }
    if not audit or not audit.get("available"):
        return list(notes), report

    remove_keys = {
        (int(d["start_ms"]), int(d["lane"]), int(d["end_ms"]))
        for d in (audit.get("dead_air_notes") or [])
    }
    trim_map = {
        (int(d["start_ms"]), int(d["lane"]), int(d["end_ms"])): int(d["suggested_trim_ms"])
        for d in (audit.get("dead_air_tails") or [])
    }

    out: list[Note] = []
    timestamps: list[int] = []
    creation_notes: list[dict] = []

    for n in notes:
        sig = (int(n.start), int(n.lane), int(n.end))
        if sig in remove_keys:
            report["removed_dead_air"] += 1
            timestamps.append(int(n.start))
            continue
        if sig in trim_map:
            new_end = max(int(n.start), int(trim_map[sig]))
            if new_end < n.end:
                report["trimmed_dead_air_tails"] += 1
                timestamps.append(new_end)
                out.append(Note(
                    start=int(n.start),
                    end=new_end,
                    lane=int(n.lane),
                    strength=n.strength,
                    source="acoustic_tail_trim",
                    id=n.id,
                    raw="",
                    voice=n.voice,
                ))
                continue
        out.append(n)

    if report["removed_dead_air"] or report["trimmed_dead_air_tails"]:
        ts0 = int(audit.get("last_audible_ms") or 0)
        creation_notes.append({
            "time_ms": max(0, ts0),
            "section": "AudioEnd",
            "title": "清理静音区硬写与拖尾",
            "detail": (
                f"依据 5 轨静音边界（末段有声止于 {ts0 / 1000.0:.2f}s），"
                f"清除死寂区硬写 {report['removed_dead_air']} 音，"
                f"收紧拖出静音区的长条尾 {report['trimmed_dead_air_tails']} 根（乐句内部音符零误删）。"
            ),
        })

    beat_ms = 60000.0 / max(10.0, float(bpm))
    min_gap = max(35, int(round(beat_ms * 0.10)))
    min_ln = max(80.0, beat_ms * 0.22)

    def _insert_repair(item: dict, *, source: str, title: str, detail: str, chord_size: int) -> bool:
        t_start = _snap_nearest(
            float(item["time_ms"]),
            bpm=bpm, offset_ms=offset_ms, division=division, musical_grid=musical_grid,
        )
        if any(abs(n.start - t_start) <= 55 for n in out):
            return False
        free = _free_lanes_at(out, t_start, keys, pad_ms=65)
        lanes = _pick_balanced_lanes(out, free, t_start, chord_size, keys)
        if not lanes:
            return False
        dur_beats = float(item.get("suggested_duration_beats") or 0.0)
        for lane in lanes:
            t_end = t_start
            if dur_beats >= 0.25:
                raw_end = _snap_nearest(
                    t_start + dur_beats * beat_ms,
                    bpm=bpm, offset_ms=offset_ms, division=division, musical_grid=musical_grid,
                )
                nxt = min((n.start for n in out if n.lane == lane and n.start > t_start), default=None)
                if nxt is not None and raw_end > nxt - min_gap:
                    raw_end = _snap_floor(nxt - min_gap, bpm=bpm, offset_ms=offset_ms, division=division)
                if raw_end - t_start >= min_ln:
                    t_end = int(raw_end)
            out.append(Note(start=t_start, end=t_end, lane=lane, strength=0.95, source=source))
        timestamps.append(t_start)
        creation_notes.append({
            "time_ms": t_start,
            "section": "Acoustic",
            "title": title,
            "detail": detail,
        })
        return True

    for seam in (audit.get("seam_dropouts") or []):
        ok = _insert_repair(
            seam,
            source="acoustic_seam_repair",
            title="修复 V32 切片缝吞拍",
            detail=(
                f"第 {seam['bar']} 小节切片边界人声 {seam['voc_energy']:.2f} / 鼓 {seam['drum_energy']:.2f} "
                f"高能但谱面整排全空，已补 {seam['suggested_chord_size']} 键衔接。"
            ),
            chord_size=int(seam.get("suggested_chord_size") or 1),
        )
        if ok:
            report["repaired_seams"] += 1

    if auto_fill_high_conf_entries:
        for entry in (audit.get("phrase_entry_leaks") or []):
            if float(entry.get("gap_before_s") or 0.0) < 1.2 or float(entry.get("voc_energy") or 0.0) < 0.22:
                continue
            ok = _insert_repair(
                entry,
                source="acoustic_entry_fill",
                title="补齐间奏后开嗓首字",
                detail=(
                    f"静默 {entry['gap_before_s']:.1f}s 后人声开嗓（相对能量 {entry['voc_energy']:.2f}），"
                    f"原谱漏拍，已于第 {entry['bar']} 小节补齐起拍。"
                ),
                chord_size=1,
            )
            if ok:
                report["filled_entries"] += 1

    out.sort(key=lambda n: (n.start, n.lane, n.end))
    report["timestamps_ms"] = sorted(set(timestamps))
    report["creation_notes"] = creation_notes
    return out, report
