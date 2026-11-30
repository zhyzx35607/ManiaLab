"""Full-song audio motif detection and collision-safe chart-shape reuse."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import is_dataclass, replace
from math import gcd
import copy
import math
import time
from typing import Any, Iterable

import numpy as np
from scipy.signal import resample_poly


_FEATURE_SAMPLE_RATE = 12_000
_PHRASE_LENGTHS_BEATS = (16, 8)  # Four bars first, then two-bar phrases.
_BAR_BEATS = 4
_ONSET_TICKS_PER_BEAT = 48
_MIN_AUDIO_SIMILARITY = 0.86
_MIN_NOTE_ONSET_TOLERANCE_MS = 28.0
_MINIJACK_WINDOW_MS = 80


def _wave_channels(audio: Any) -> np.ndarray:
    wave = np.asarray(audio)
    if wave.ndim == 1:
        wave = wave[:, None]
    elif wave.ndim == 2:
        # Accept the common [samples, channels] form and tolerate channel-first
        # decoded arrays without misreading ordinary short stereo fixtures.
        if wave.shape[0] <= 8 < wave.shape[1]:
            wave = wave.T
    else:
        raise ValueError("乐段分析音频必须是 mono 或 stereo 数组")
    if wave.shape[0] == 0 or wave.shape[1] == 0 or wave.shape[1] > 8:
        raise ValueError("乐段分析音频为空或声道数无效")
    if np.issubdtype(wave.dtype, np.integer):
        scale = float(max(abs(np.iinfo(wave.dtype).min), np.iinfo(wave.dtype).max))
        wave = wave.astype(np.float32) / scale
    else:
        wave = wave.astype(np.float32, copy=False)
    if not np.isfinite(wave).all():
        raise ValueError("乐段分析音频包含 NaN 或 Inf")
    return wave


def _beat_features(
    audio: Any,
    sample_rate: int,
    bpm: float,
    offset_ms: float,
) -> tuple[np.ndarray, int, float]:
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("乐段分析采样率必须为正整数")
    if not math.isfinite(float(bpm)) or not 20 <= float(bpm) <= 400:
        raise ValueError("乐段分析 BPM 必须在 20 到 400 之间")
    if not math.isfinite(float(offset_ms)):
        raise ValueError("乐段分析 offset 无效")

    wave = _wave_channels(audio)
    if sample_rate > _FEATURE_SAMPLE_RATE:
        divisor = gcd(sample_rate, _FEATURE_SAMPLE_RATE)
        wave = resample_poly(
            wave,
            _FEATURE_SAMPLE_RATE // divisor,
            sample_rate // divisor,
            axis=0,
        ).astype(np.float32, copy=False)
        rate = _FEATURE_SAMPLE_RATE
    else:
        rate = sample_rate

    beat_ms = 60_000.0 / float(bpm)
    period_samples = rate * beat_ms / 1000.0
    offset_samples = rate * float(offset_ms) / 1000.0
    # Use only complete, non-negative beats; their beat indices stay tied to
    # the actual osu! timing origin even when the first beat precedes the file.
    first_beat = max(0, math.ceil(-offset_samples / period_samples - 1e-10))
    end_sample = len(wave)
    beat_count = max(
        0,
        math.floor((end_sample - offset_samples) / period_samples + 1e-10)
        - first_beat,
    )
    if beat_count < 1:
        return np.empty((0, 20), dtype=np.float32), first_beat, beat_ms

    # Four within-beat slices, each carrying broadband RMS plus four coarse
    # spectral-band energies. This is deliberately light enough for a whole
    # song while retaining recurring rhythmic/timbre contours.
    features = np.zeros((beat_count, 20), dtype=np.float32)
    nyquist = rate / 2.0
    band_edges = ((35.0, 180.0), (180.0, 650.0), (650.0, 2_200.0), (2_200.0, nyquist + 1))
    eps = 1e-8
    for local_beat in range(beat_count):
        global_beat = first_beat + local_beat
        beat_start = int(round(offset_samples + global_beat * period_samples))
        beat_end = int(round(offset_samples + (global_beat + 1) * period_samples))
        for slice_index in range(4):
            left = beat_start + round((beat_end - beat_start) * slice_index / 4)
            right = beat_start + round((beat_end - beat_start) * (slice_index + 1) / 4)
            block = wave[max(0, left):min(end_sample, right)]
            if not len(block):
                continue
            column = slice_index * 5
            mono_power = np.mean(np.square(block, dtype=np.float32), axis=1)
            rms = math.sqrt(float(np.mean(mono_power)))
            features[local_beat, column] = math.log(eps + rms)
            fft_size = min(2048, 1 << (len(block).bit_length() - 1))
            fft_size = max(16, fft_size)
            frame = block[-fft_size:]
            if len(frame) < fft_size:
                frame = np.pad(frame, ((fft_size - len(frame), 0), (0, 0)))
            window = np.hanning(fft_size).astype(np.float32)[:, None]
            spectrum = np.fft.rfft(frame * window, axis=0)
            power = np.mean(np.square(np.abs(spectrum), dtype=np.float64), axis=1)
            frequencies = np.fft.rfftfreq(fft_size, d=1.0 / rate)
            for band_index, (low, high) in enumerate(band_edges, start=1):
                mask = (frequencies >= low) & (frequencies < high)
                energy = float(power[mask].mean()) if np.any(mask) else 0.0
                features[local_beat, column + band_index] = math.log(eps + math.sqrt(energy))
    return features, first_beat, beat_ms


def detect_repeated_motifs(
    audio: Any,
    *,
    sample_rate: int,
    bpm: float,
    offset_ms: float = 0.0,
    similarity_threshold: float = _MIN_AUDIO_SIMILARITY,
) -> list[dict[str, Any]]:
    """Find earlier 2/4-bar phrases that recur later on the same bar grid.

    The detector returns audio-aligned candidates only. ``apply_motifs`` adds
    chart-onset equivalence and lane-safety gates before changing any note.
    """
    if not math.isfinite(float(similarity_threshold)) or not -1 <= similarity_threshold <= 1:
        raise ValueError("乐段相似度阈值无效")
    features, first_beat, beat_ms = _beat_features(audio, sample_rate, bpm, offset_ms)
    if len(features) < 16:
        return []
    if float(np.mean(np.exp(np.clip(features[:, 0::5], -30, 20)))) <= 1e-6:
        return []

    center = np.median(features, axis=0, keepdims=True)
    spread = np.std(features, axis=0, keepdims=True)
    normalized = np.clip((features - center) / np.maximum(spread, 1e-3), -5.0, 5.0)
    candidates: list[dict[str, Any]] = []
    occupied_targets: list[tuple[int, int]] = []

    for phrase_beats in _PHRASE_LENGTHS_BEATS:
        local_starts = [
            local
            for local in range(0, len(features) - phrase_beats + 1)
            if (first_beat + local) % _BAR_BEATS == 0
        ]
        if len(local_starts) < 2:
            continue
        vectors = np.stack(
            [normalized[start:start + phrase_beats].reshape(-1) for start in local_starts]
        )
        norms = np.linalg.norm(vectors, axis=1)
        usable = norms > 1e-6
        vectors[usable] /= norms[usable, None]
        vectors[~usable] = 0
        similarities = vectors @ vectors.T
        for target_index, target_local in enumerate(local_starts):
            target_beat = first_beat + target_local
            if any(left < target_beat + phrase_beats and target_beat < right for left, right in occupied_targets):
                continue
            best_source: int | None = None
            best_score = float(similarity_threshold)
            for source_index in range(target_index):
                source_beat = first_beat + local_starts[source_index]
                if source_beat + phrase_beats > target_beat:
                    continue
                score = float(similarities[source_index, target_index])
                if score > best_score:
                    best_source, best_score = source_index, score
            if best_source is None:
                continue
            source_beat = first_beat + local_starts[best_source]
            candidates.append({
                "source_start_beat": source_beat,
                "target_start_beat": target_beat,
                "phrase_beats": phrase_beats,
                "similarity": round(best_score, 5),
                "source_start_ms": round(float(offset_ms) + source_beat * beat_ms, 3),
                "target_start_ms": round(float(offset_ms) + target_beat * beat_ms, 3),
            })
            occupied_targets.append((target_beat, target_beat + phrase_beats))
    return sorted(candidates, key=lambda item: item["target_start_beat"])


def _value(note: Any, name: str) -> Any:
    return note.get(name) if isinstance(note, dict) else getattr(note, name)


def _copy_lane(note: Any, lane: int) -> Any:
    if isinstance(note, dict):
        changed = dict(note)
        changed["lane"] = int(lane)
        return changed
    if is_dataclass(note):
        return replace(note, lane=int(lane))
    changed = copy.copy(note)
    setattr(changed, "lane", int(lane))
    return changed


def _section_notes(
    notes: list[Any],
    *,
    start_ms: float,
    end_ms: float,
) -> tuple[list[tuple[int, Any]], bool]:
    selected: list[tuple[int, Any]] = []
    for index, note in enumerate(notes):
        start, end = int(_value(note, "start")), int(_value(note, "end"))
        if start_ms <= start < end_ms:
            if end > end_ms:
                return [], False
            selected.append((index, note))
        elif start < start_ms < end or start < end_ms < end:
            return [], False
    return selected, True


def _onset_groups(
    selected: list[tuple[int, Any]],
    *,
    section_start_ms: float,
    beat_ms: float,
) -> dict[int, list[tuple[int, Any]]]:
    groups: dict[int, list[tuple[int, Any]]] = defaultdict(list)
    for index, note in selected:
        relative_beats = (int(_value(note, "start")) - section_start_ms) / beat_ms
        tick = int(round(relative_beats * _ONSET_TICKS_PER_BEAT))
        snapped_ms = section_start_ms + tick * beat_ms / _ONSET_TICKS_PER_BEAT
        if abs(int(_value(note, "start")) - snapped_ms) > max(
            _MIN_NOTE_ONSET_TOLERANCE_MS,
            beat_ms / _ONSET_TICKS_PER_BEAT * 1.25,
        ):
            # Off-grid notes cannot safely be associated by ordinal position.
            return {}
        groups[tick].append((index, note))
    for group in groups.values():
        group.sort(key=lambda item: int(_value(item[1], "lane")))
    return groups


def _new_minijack_pairs(notes: list[Any]) -> set[tuple[int, int]]:
    by_lane: dict[int, list[tuple[int, int, Any]]] = defaultdict(list)
    for index, note in enumerate(notes):
        by_lane[int(_value(note, "lane"))].append(
            (int(_value(note, "start")), index, note)
        )
    pairs: set[tuple[int, int]] = set()
    for entries in by_lane.values():
        entries.sort(key=lambda item: (item[0], item[1]))
        for (left_start, left_index, _), (right_start, right_index, _) in zip(entries, entries[1:]):
            if 0 < right_start - left_start < _MINIJACK_WINDOW_MS:
                pairs.add((left_index, right_index))
    return pairs


def _mapping_is_safe(
    notes: list[Any],
    replacements: dict[int, Any],
    *,
    baseline_minijacks: set[tuple[int, int]],
) -> bool:
    proposed = [replacements.get(index, note) for index, note in enumerate(notes)]
    by_lane: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    for index, note in enumerate(proposed):
        by_lane[int(_value(note, "lane"))].append((
            int(_value(note, "start")),
            int(_value(note, "end")),
            index,
            index,
        ))
    for entries in by_lane.values():
        entries.sort(key=lambda item: (item[0], item[1], item[2]))
        furthest_end = -1
        previous_start: int | None = None
        for start, end, _, _ in entries:
            if start == previous_start or start < furthest_end:
                return False
            furthest_end = max(furthest_end, end)
            previous_start = start
    if _new_minijack_pairs(proposed) - baseline_minijacks:
        return False
    return True


def apply_motifs(
    notes: Iterable[Any],
    *,
    audio: Any,
    sample_rate: int,
    bpm: float,
    offset_ms: float,
    keycount: int,
    mode: str = "mirror",
) -> tuple[list[Any], dict[str, Any]]:
    """Reuse lane shapes across audio-repeated phrases when chart timing agrees.

    Notes may be ``manialab.domain.Note`` instances or dictionaries with
    ``start``, ``end`` and ``lane`` fields. Returned notes are never mutated in
    place. Timing, LN ends, object count, and every non-lane field are retained.
    """
    if mode not in {"off", "mirror", "repeat"}:
        raise ValueError("motif mode must be off, mirror, or repeat")
    if type(keycount) is not int or keycount < 1:
        raise ValueError("motif keycount must be a positive integer")
    original = list(notes)
    report: dict[str, Any] = {
        "mode": mode,
        "detected_repeats": 0,
        "reused_sections": 0,
        "reused_notes": 0,
        "mirrored_sections": 0,
        "repeat_sections": 0,
        "skipped_onset_mismatch": 0,
        "skipped_boundary_holds": 0,
        "skipped_conflicts": 0,
        "analysis_ms": 0.0,
        "motifs": [],
    }
    if mode == "off" or not original:
        return list(original), report

    started = time.perf_counter()
    motifs = detect_repeated_motifs(
        audio,
        sample_rate=sample_rate,
        bpm=bpm,
        offset_ms=offset_ms,
    )
    report["analysis_ms"] = round((time.perf_counter() - started) * 1000, 2)
    report["detected_repeats"] = len(motifs)
    report["motifs"] = motifs
    if not motifs:
        return list(original), report

    beat_ms = 60_000.0 / float(bpm)
    replacements: dict[int, Any] = {}
    baseline_minijacks = _new_minijack_pairs(original)
    for motif in motifs:
        source_start = float(motif["source_start_ms"])
        target_start = float(motif["target_start_ms"])
        duration_ms = float(motif["phrase_beats"]) * beat_ms
        source_notes, source_complete = _section_notes(
            original,
            start_ms=source_start,
            end_ms=source_start + duration_ms,
        )
        target_notes, target_complete = _section_notes(
            original,
            start_ms=target_start,
            end_ms=target_start + duration_ms,
        )
        if not source_complete or not target_complete:
            report["skipped_boundary_holds"] += 1
            continue
        source_groups = _onset_groups(source_notes, section_start_ms=source_start, beat_ms=beat_ms)
        target_groups = _onset_groups(target_notes, section_start_ms=target_start, beat_ms=beat_ms)
        if not source_groups or not target_groups or {
            tick: len(group) for tick, group in source_groups.items()
        } != {
            tick: len(group) for tick, group in target_groups.items()
        }:
            report["skipped_onset_mismatch"] += 1
            continue

        candidate_replacements: dict[int, Any] = {}
        for tick, source_group in source_groups.items():
            target_group = target_groups[tick]
            source_lanes = [int(_value(note, "lane")) for _, note in source_group]
            if mode == "mirror":
                source_lanes = [keycount - 1 - lane for lane in source_lanes]
            for (target_index, target_note), lane in zip(target_group, source_lanes):
                if not 0 <= lane < keycount:
                    candidate_replacements.clear()
                    break
                candidate_replacements[target_index] = _copy_lane(target_note, lane)
            if not candidate_replacements and target_group:
                break
        if not candidate_replacements or not _mapping_is_safe(
            original,
            {**replacements, **candidate_replacements},
            baseline_minijacks=baseline_minijacks,
        ):
            report["skipped_conflicts"] += 1
            continue
        replacements.update(candidate_replacements)
        report["reused_sections"] += 1
        report["reused_notes"] += len(candidate_replacements)
        if mode == "mirror":
            report["mirrored_sections"] += 1
        else:
            report["repeat_sections"] += 1

    result = [replacements.get(index, note) for index, note in enumerate(original)]
    return result, report
