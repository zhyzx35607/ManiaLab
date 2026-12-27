"""Robust beat-period and phase fitting primitives for audio timing."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d


def normalize_bpm(bpm):
    """Keep common musical fractions within 0.01 BPM; otherwise round half up.

    This is an inference policy, never applied to a manually supplied tempo.
    Diagnostics must be recomputed after changing the period.
    """
    whole = math.floor(bpm)
    fractions = (.25, .333, .5, .667, .75)
    nearest = min((whole + f for f in fractions), key=lambda x: abs(x - bpm))
    return round(nearest, 3) if abs(nearest - bpm) <= .01 else float(math.floor(bpm + .5))


def _phase(times, weights, period):
    bins = 192
    phases = np.mod(times, period)
    hist = np.bincount((phases / period * bins).astype(int) % bins, weights=weights, minlength=bins)
    smooth = gaussian_filter1d(hist, max(.8, 12 / period * bins), mode="wrap")
    return float(np.argmax(smooth) / bins * period)


def _fit(times, weights, bpm, division):
    period = 60000 / bpm
    offset = _phase(times, weights, period)
    # Fit integer tick numbers, rejecting attacks unrelated to this grid.
    for _ in range(5):
        tick = period / division
        index = np.round((times - offset) / tick)
        residual = times - (offset + index * tick)
        good = np.abs(residual) < min(35, tick * .24)
        if good.sum() < 6 or np.ptp(index[good]) < 12:
            break
        x, y, w = index[good], times[good], weights[good]
        w = w * np.maximum(.05, 1 - (residual[good] / min(35, tick * .24)) ** 2)
        xm, ym = np.average(x, weights=w), np.average(y, weights=w)
        fitted = float(np.sum(w * (x - xm) * (y - ym)) / max(1e-9, np.sum(w * (x - xm) ** 2)))
        if abs(fitted / tick - 1) > .025:
            break
        period, offset = fitted * division, float(ym - fitted * xm)
    return _score(times, weights, 60000 / period, offset % period, division)


def _score(times, weights, bpm, offset, division, choose_phase=True):
    period = 60000 / bpm
    # Reconsider the beat phase, since regression operates on subdivisions.
    offsets = [(offset + k * period / division) % period for k in range(division)] if choose_phase else [offset]
    best = None
    for phase in offsets:
        pos = (times - phase) / period
        beat_dist = np.abs(pos - np.round(pos)) * period
        half_dist = np.abs(pos * 2 - np.round(pos * 2)) * period / 2
        fine_dist = np.abs(pos * division - np.round(pos * division)) * period / division
        proximity = np.maximum(np.exp(-.5 * (beat_dist / 14) ** 2),
                               .5 * np.exp(-.5 * (fine_dist / 14) ** 2))
        # A /3 grid cannot represent a half-beat. Rewarding those attacks
        # here made a triplet grid win even when its exported ticks missed
        # the straight rhythm. /6 and other even grids do include halves.
        if division % 2 == 0:
            proximity = np.maximum(proximity, .72 * np.exp(-.5 * (half_dist / 14) ** 2))
        # Reward regularly populated beats, without rewarding a grid with twice
        # as many empty beats. Half/double-time remains a user-visible choice.
        hit = beat_dist < 25
        slots = max(1, (times[-1] - times[0]) / period)
        occupied = len(np.unique(np.round(pos[hit]))) / slots
        score = float(np.average(proximity, weights=weights)) * (.65 + .35 * min(1, occupied))
        if best is None or score > best[0]:
            best = (score, phase, fine_dist)
    score, offset, dist = best
    tolerance = min(25, period / division * .2)
    return dict(bpm=round(60000 / period, 5), offset=round(offset, 3), division=division,
                score=round(float(score), 4), coverage=round(float(np.average(dist < tolerance, weights=weights)), 4),
                median_error_ms=round(float(np.median(dist)), 2))


def refit_offset(attacks, bpm, division=4):
    """Fit phase with the BPM fixed, so rounding tempo cannot retain stale phase."""
    if not attacks:
        raise ValueError("没有可用于校准偏移的起音，请先分析音频")
    times = np.asarray([n.start for n in attacks], float)
    weights = np.asarray([max(.05, n.strength) for n in attacks])
    period, tick = 60000 / bpm, 60000 / bpm / division
    offset = _phase(times, weights, tick)
    # A modal phase followed by a weighted median is less sensitive to late
    # soft attacks than a least-squares mean over unrelated voices.
    for _ in range(3):
        residual = (times - offset + tick / 2) % tick - tick / 2
        good = np.abs(residual) < min(30, tick * .24)
        if not np.any(good):
            break
        order = np.argsort(residual[good])
        r, w = residual[good][order], weights[good][order]
        offset += float(r[np.searchsorted(np.cumsum(w), w.sum() / 2)])
    scored = _score(times, weights, bpm, offset % period, division)
    # Evaluate the *integer* offset that will be displayed and exported.
    return _score(times, weights, bpm, round(scored["offset"]), division, choose_phase=False) | {"offset": round(scored["offset"])}


def _precision_candidate(attacks, raw, rounded, duration):
    """Expose a real fractional tempo instead of hiding it as another harmonic.

    Normal rounding remains the default UI policy. Only a substantial loss of
    whole-song fit warrants a separate, explicit precision suggestion. Tiny
    estimator decimals such as 210.00073 never create one.
    """
    span = max(0, attacks[-1].start - attacks[0].start)
    drift = span * abs(1 - raw["bpm"] / rounded["bpm"])
    if (span < 30000 or drift < 25 or raw["coverage"] < .7 or
            raw["score"] < rounded["score"] + .06):
        return None
    # Prefer the shortest decimal that changes the fitted grid by at most 8ms
    # over the observed span, then recompute offset and all quality measures.
    bpm = raw["bpm"]
    for digits in (1, 2, 3):
        simple = round(bpm, digits)
        if span * abs(1 - bpm / simple) <= 8:
            bpm = simple
            break
    candidate = refit_offset(attacks, bpm, raw["division"])
    if candidate["coverage"] < .7 or candidate["score"] < rounded["score"] + .05:
        return None
    candidate.update(raw_bpm=raw["bpm"], rounded_bpm=rounded["bpm"],
        rounding_drift_ms=round(duration * 1000 * abs(1 - bpm / rounded["bpm"])),
        score_gain=round(candidate["score"] - rounded["score"], 4), precision_suggestion=True)
    return candidate


def beat_meter_support(beats_ms, bpm):
    """Support for the *beat unit*, never use model timestamps as an offset.

    Beat This predicts at 50fps. Consecutive gaps may guide half/double-time
    selection but cannot establish a millisecond-accurate physical attack.
    """
    gaps = np.diff(np.asarray(beats_ms, dtype=float))
    gaps = gaps[np.isfinite(gaps) & (gaps >= 150) & (gaps <= 1800)]
    if len(gaps) < 16:
        return 0.
    period = 60000 / bpm
    return float(np.mean(np.exp(-.5 * ((gaps - period) / max(25, period * .04)) ** 2)))


def _flux_from_audio_or_stems(audio_or_stems, sample_rate: int, hop_ms: float = 5.0) -> tuple[np.ndarray | None, float, float, float]:
    """Compute an exact-hop RMS onset flux envelope (drums preferred when stems are given)."""
    if sample_rate <= 0:
        return None, 0.0, 0.0, hop_ms
    mono = None
    if isinstance(audio_or_stems, dict):
        drums = audio_or_stems.get("drums")
        if drums is not None:
            d = np.asarray(drums)
            if d.size > 0:
                if d.ndim > 1:
                    d = d.mean(axis=1)
                d = d.astype(np.float32, copy=False)
                if float(np.sqrt(np.mean(d * d) + 1e-12)) >= 0.005:
                    mono = d
        if mono is None:
            weights = (("drums", 1.4), ("vocals", 0.8), ("piano", 1.0), ("guitar", 1.0), ("other", 0.9))
            parts = []
            for name, w in weights:
                arr = audio_or_stems.get(name)
                if arr is None:
                    continue
                x = np.asarray(arr)
                if x.size == 0:
                    continue
                if x.ndim > 1:
                    x = x.mean(axis=1)
                parts.append((x.astype(np.float32, copy=False), w))
            if parts:
                min_len = min(len(x) for x, _ in parts)
                mix = np.zeros(min_len, dtype=np.float32)
                for x, w in parts:
                    mix += x[:min_len] * w
                mono = mix
    elif audio_or_stems is not None:
        arr = np.asarray(audio_or_stems)
        if arr.size > 0:
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            mono = arr.astype(np.float32, copy=False)
    if mono is None or mono.size == 0:
        return None, 0.0, 0.0, hop_ms

    hop = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    actual_hop_ms = hop * 1000.0 / float(sample_rate)
    n_f = len(mono) // hop
    if n_f < 100:
        return None, 0.0, 0.0, actual_hop_ms
    rms = np.sqrt(np.mean(mono[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12).astype(np.float32, copy=False)
    flux = np.maximum(0.0, np.diff(rms, prepend=rms[0])).astype(np.float32, copy=False)
    thr = float(np.percentile(flux, 90)) * 0.15
    active = np.where(flux > thr)[0]
    if active.size < 20:
        return None, 0.0, 0.0, actual_hop_ms
    first_ms = float(active[0]) * actual_hop_ms
    last_ms = float(active[-1]) * actual_hop_ms
    return flux, first_ms, last_ms, actual_hop_ms


def _phase_lock_score_and_max_err(
    flux: np.ndarray,
    *,
    bpm: float,
    offset_ms: float,
    first_ms: float,
    last_ms: float,
    hop_ms: float = 5.0,
) -> tuple[float, float]:
    """Measure whole-song mean onset flux & max |phase shift| across active 15s windows."""
    bms = 60000.0 / max(10.0, float(bpm))
    k0 = int(math.ceil((first_ms - offset_ms) / bms))
    k1 = int(math.floor((last_ms - offset_ms) / bms))
    if k1 <= k0 + 8:
        return 0.0, 0.0
    ts = offset_ms + np.arange(k0, k1, dtype=np.float64) * bms
    idx = np.clip((ts / hop_ms).astype(np.int64), 0, len(flux) - 1)
    score = float(np.mean(flux[idx]))

    span = last_ms - first_ms
    n_win = min(8, max(2, int(span // 18000)))
    win_len = 15000.0
    max_err = 0.0
    shifts = np.arange(-200, 201, 5, dtype=np.float64)
    peak_flux_global = float(np.percentile(flux, 99))
    for i in range(n_win):
        t0 = first_ms + (span - win_len) * (i / max(1, n_win - 1)) if span > win_len else first_ms
        t1 = min(last_ms, t0 + win_len)
        i0 = max(0, int(t0 / hop_ms))
        i1 = min(len(flux), int(t1 / hop_ms))
        if i1 <= i0 or float(np.max(flux[i0:i1])) < peak_flux_global * 0.25:
            continue
        wk0 = int(math.ceil((t0 - offset_ms) / bms))
        wk1 = int(math.floor((t1 - offset_ms) / bms))
        if wk1 <= wk0 + 4:
            continue
        wts = offset_ms + np.arange(wk0, wk1, dtype=np.float64) * bms
        best_sh = 0.0
        best_sc = -1.0
        for sh in shifts:
            widx = np.clip(((wts + sh) / hop_ms).astype(np.int64), 0, len(flux) - 1)
            sc = float(np.mean(flux[widx]))
            if sc > best_sc:
                best_sc = sc
                best_sh = float(sh)
        if abs(best_sh) > max_err:
            max_err = abs(best_sh)
    return score, max_err


def _walk_back_to_attack_foot(
    flux: np.ndarray,
    *,
    bpm: float,
    peak_offset_ms: float,
    first_ms: float,
    last_ms: float,
    hop_ms: float,
) -> float:
    """Walk back from folded drum-flux peak to its attack foot (max 28ms)."""
    bms = 60000.0 / max(10.0, float(bpm))
    k0 = int(math.ceil(first_ms / bms))
    k1 = int(math.floor((last_ms - bms) / bms))
    if k1 <= k0 + 8:
        return round(peak_offset_ms % bms, 1)
    base_ts = np.arange(k0, k1, dtype=np.float64) * bms
    step_ms = 2.0
    phases = np.arange(0.0, bms, step_ms, dtype=np.float64)
    full_prof = np.empty(len(phases), dtype=np.float64)
    n_flux = len(flux)
    for i, ph in enumerate(phases):
        idx = np.clip(((base_ts + ph) / hop_ms).astype(np.int64), 0, n_flux - 1)
        full_prof[i] = float(np.mean(flux[idx]))
    baseline = float(np.median(full_prof))
    pk_idx = int(round((peak_offset_ms % bms) / step_ms)) % len(phases)
    peak_val = float(full_prof[pk_idx])
    if peak_val <= max(1e-6, baseline * 2.5):
        return round(peak_offset_ms % bms, 1)
    thr = baseline + 0.16 * (peak_val - baseline)
    foot_idx = pk_idx
    for back in range(1, 15):  # up to 28ms back
        cand_idx = (pk_idx - back) % len(phases)
        foot_idx = cand_idx
        if full_prof[cand_idx] <= thr:
            break
    return round(float(phases[foot_idx]) % bms, 1)


def refine_bpm_phase_lock(
    audio_or_stems,
    sample_rate: int,
    *,
    coarse_bpm: float,
    coarse_offset: float = 0.0,
    min_duration_s: float = 50.0,
) -> dict:
    """Eliminate late-song BPM rounding drift via two-stage 5ms onset-flux phase lock."""
    c_bpm = float(coarse_bpm or 120.0)
    c_off = float(coarse_offset or 0.0)
    hop_ms = 5.0
    flux, first_ms, last_ms, actual_hop_ms = _flux_from_audio_or_stems(audio_or_stems, int(sample_rate or 0), hop_ms)
    if flux is None or (len(flux) * actual_hop_ms / 1000.0) < min_duration_s or (last_ms - first_ms) < 35000.0:
        return {
            "refined": False,
            "bpm": c_bpm,
            "offset": c_off,
            "max_err_before_ms": 0.0,
            "max_err_after_ms": 0.0,
        }

    base_score, max_err_before = _phase_lock_score_and_max_err(
        flux, bpm=c_bpm, offset_ms=c_off, first_ms=first_ms, last_ms=last_ms, hop_ms=actual_hop_ms,
    )
    if max_err_before <= 28.0:
        return {
            "refined": False,
            "bpm": c_bpm,
            "offset": c_off,
            "max_err_before_ms": round(max_err_before, 1),
            "max_err_after_ms": round(max_err_before, 1),
            "score_before": round(base_score, 5),
            "score_after": round(base_score, 5),
        }

    # Stage A: coarse sweep +-1.50 BPM step 0.05 BPM, offset step 10ms.
    best_a = (-1.0, c_bpm, c_off)
    bpm_grid_a = np.arange(max(40.0, c_bpm - 1.50), c_bpm + 1.501, 0.05)
    for bpm_cand in bpm_grid_a:
        bms = 60000.0 / float(bpm_cand)
        k0 = int(math.ceil(first_ms / bms))
        k1 = int(math.floor(last_ms / bms))
        if k1 <= k0 + 8:
            continue
        base_ts = np.arange(k0, k1, dtype=np.float64) * bms
        for off_cand in range(0, int(bms), 10):
            ts = base_ts + off_cand
            idx = np.clip((ts / actual_hop_ms).astype(np.int64), 0, len(flux) - 1)
            sc = float(np.mean(flux[idx]))
            if sc > best_a[0]:
                best_a = (sc, float(bpm_cand), float(off_cand))

    # Stage B: fine sweep +-0.05 BPM step 0.01 BPM, offset step 2ms.
    center_bpm = best_a[1]
    center_off = best_a[2]
    best_b = best_a
    bpm_grid_b = np.arange(max(40.0, center_bpm - 0.05), center_bpm + 0.051, 0.01)
    for bpm_cand in bpm_grid_b:
        bms = 60000.0 / float(bpm_cand)
        k0 = int(math.ceil(first_ms / bms))
        k1 = int(math.floor(last_ms / bms))
        if k1 <= k0 + 8:
            continue
        base_ts = np.arange(k0, k1, dtype=np.float64) * bms
        for d_off in range(-12, 13, 2):
            off_cand = (center_off + d_off) % bms
            ts = base_ts + off_cand
            idx = np.clip((ts / actual_hop_ms).astype(np.int64), 0, len(flux) - 1)
            sc = float(np.mean(flux[idx]))
            if sc > best_b[0]:
                best_b = (sc, float(bpm_cand), float(off_cand))

    ref_bpm = round(best_b[1], 2)
    ref_off = round(best_b[2] % (60000.0 / ref_bpm), 1)
    score_after, max_err_after = _phase_lock_score_and_max_err(
        flux, bpm=ref_bpm, offset_ms=ref_off, first_ms=first_ms, last_ms=last_ms, hop_ms=actual_hop_ms,
    )

    # Clean musical BPM tie-breaker: prefer integer / half-integer BPM if within ±0.08 BPM.
    for clean_bpm in dict.fromkeys((float(round(ref_bpm)), round(ref_bpm * 2.0) / 2.0)):
        if abs(clean_bpm - ref_bpm) > 0.08 or clean_bpm < 40.0:
            continue
        bms = 60000.0 / clean_bpm
        k0 = int(math.ceil(first_ms / bms))
        k1 = int(math.floor(last_ms / bms))
        if k1 <= k0 + 8:
            continue
        base_ts = np.arange(k0, k1, dtype=np.float64) * bms
        best_c_sc, best_c_off = -1.0, ref_off
        for off_cand in range(0, int(bms), 2):
            idx = np.clip(((base_ts + off_cand) / actual_hop_ms).astype(np.int64), 0, len(flux) - 1)
            sc = float(np.mean(flux[idx]))
            if sc > best_c_sc:
                best_c_sc, best_c_off = sc, float(off_cand)
        c_sc, c_err = _phase_lock_score_and_max_err(
            flux, bpm=clean_bpm, offset_ms=best_c_off, first_ms=first_ms, last_ms=last_ms, hop_ms=actual_hop_ms,
        )
        if c_err <= 22.0 and c_sc >= score_after * 0.94:
            ref_bpm = clean_bpm
            ref_off = round(best_c_off, 1)
            score_after = c_sc
            max_err_after = c_err
            break
    adopted = (
        max_err_after <= 30.0
        and (max_err_before - max_err_after) >= 25.0
        and score_after >= base_score * 1.05
    )
    peak_off = ref_off
    foot_off = (
        _walk_back_to_attack_foot(
            flux,
            bpm=ref_bpm,
            peak_offset_ms=ref_off,
            first_ms=first_ms,
            last_ms=last_ms,
            hop_ms=actual_hop_ms,
        )
        if adopted
        else c_off
    )
    return {
        "refined": bool(adopted),
        "bpm": ref_bpm if adopted else c_bpm,
        "offset": foot_off if adopted else c_off,
        "peak_offset": peak_off if adopted else c_off,
        "max_err_before_ms": round(max_err_before, 1),
        "max_err_after_ms": round(max_err_after if adopted else max_err_before, 1),
        "score_before": round(base_score, 5),
        "score_after": round(score_after, 5),
    }
