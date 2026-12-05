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
_PHRASE_LENGTHS_BEATS = (32, 16, 8)  # Eight-, four-, then two-bar phrases.
_BAR_BEATS = 4
_MIN_AUDIO_SIMILARITY = 0.86
_MIN_NOTE_ONSET_TOLERANCE_MS = 35.0
_MIN_ONSET_MATCH_RATIO = 0.65
_FAST_JACK_WINDOW_MS = 250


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
            is_adjacent_half = target_beat == source_beat + phrase_beats
            candidates.append({
                "source_start_beat": source_beat,
                "target_start_beat": target_beat,
                "phrase_beats": phrase_beats,
                "similarity": round(best_score, 5),
                "relationship": (
                    "eight_plus_eight" if is_adjacent_half and phrase_beats == 32
                    else
                    "four_plus_four" if is_adjacent_half and phrase_beats == 16
                    else "two_plus_two" if is_adjacent_half and phrase_beats == 8
                    else "repeated_phrase"
                ),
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
) -> tuple[list[tuple[int, Any]], set[int]]:
    """Return in-phrase notes and notes whose LN crosses either boundary.

    Boundary holds remain untouched in the output, but no longer invalidate
    otherwise reusable attacks elsewhere in the phrase.
    """
    selected: list[tuple[int, Any]] = []
    boundary_holds: set[int] = set()
    for index, note in enumerate(notes):
        start, end = int(_value(note, "start")), int(_value(note, "end"))
        if start_ms <= start < end_ms:
            selected.append((index, note))
            if end > start and end > end_ms:
                boundary_holds.add(index)
        elif start < start_ms < end or start < end_ms < end:
            boundary_holds.add(index)
    return selected, boundary_holds


def _onset_groups(
    selected: list[tuple[int, Any]],
    *,
    section_start_ms: float,
    boundary_holds: set[int] | None = None,
) -> dict[int, list[tuple[int, Any]]]:
    """Group eligible attacks by their relative chart time.

    Do not snap to a fixed 1/48 grid here: real generated phrases can carry
    small timing residuals. Source/target groups are aligned within 35ms by
    `_match_onsets` instead.
    """
    groups: dict[int, list[tuple[int, Any]]] = defaultdict(list)
    boundary_holds = boundary_holds or set()
    for index, note in selected:
        if index in boundary_holds:
            continue
        relative_ms = int(round(int(_value(note, "start")) - section_start_ms))
        groups[relative_ms].append((index, note))
    for group in groups.values():
        group.sort(key=lambda item: int(_value(item[1], "lane")))
    return groups


def _match_onsets(
    source_groups: dict[int, list[tuple[int, Any]]],
    target_groups: dict[int, list[tuple[int, Any]]],
    *,
    tolerance_ms: float = _MIN_NOTE_ONSET_TOLERANCE_MS,
) -> list[tuple[int, int]]:
    """Align target attacks with source attacks by phrase-relative time."""
    if not math.isfinite(float(tolerance_ms)) or tolerance_ms <= 0:
        raise ValueError("乐段起音匹配容差必须为正")
    source_times = sorted(source_groups)
    unused = set(source_times)
    matches = []
    for target_time in sorted(target_groups):
        source_time = min(
            unused,
            key=lambda candidate: (abs(candidate - target_time), candidate),
            default=None,
        )
        if source_time is None or abs(source_time - target_time) > tolerance_ms:
            continue
        unused.remove(source_time)
        matches.append((source_time, target_time))
    return matches


def _fast_jack_count(notes: list[Any]) -> int:
    """Count adjacent same-lane attacks using the A/B 250ms metric."""
    starts_by_lane: dict[int, set[int]] = defaultdict(set)
    for note in notes:
        starts_by_lane[int(_value(note, "lane"))].add(int(_value(note, "start")))
    return sum(
        right - left <= _FAST_JACK_WINDOW_MS
        for starts in starts_by_lane.values()
        for left, right in zip(sorted(starts), sorted(starts)[1:])
    )


def _section_quality(
    notes: list[tuple[int, Any]],
    *,
    keycount: int,
    phrase_beats: int,
) -> dict[str, Any]:
    """Score a chart phrase by balance, rapid-jack avoidance, and onset cover."""
    attacks = [note for _, note in notes]
    lanes = [int(_value(note, "lane")) for note in attacks]
    center = (keycount - 1) / 2
    left = sum(lane < center for lane in lanes)
    right = sum(lane > center for lane in lanes)
    hand_total = left + right
    imbalance = abs(left - right) / hand_total if hand_total else 0.0

    by_lane: dict[int, list[int]] = defaultdict(list)
    for note in attacks:
        by_lane[int(_value(note, "lane"))].append(int(_value(note, "start")))
    triple_runs = 0
    for starts in by_lane.values():
        starts.sort()
        run_length = 1
        for previous, current in zip(starts, starts[1:]):
            run_length = run_length + 1 if 0 < current - previous <= 250 else 1
            if run_length == 3:
                triple_runs += 1

    onset_count = len({int(_value(note, "start")) for note in attacks})
    # Treat about one distinct attack per half-beat as full phrase coverage;
    # the cap prevents raw density from overwhelming balance and jack quality.
    onset_coverage = min(1.0, onset_count / max(1.0, phrase_beats * 0.5))
    balance_score = 1.0 - imbalance
    jack_score = max(0.0, 1.0 - triple_runs / max(1, onset_count))
    score = 0.4 * balance_score + 0.3 * jack_score + 0.3 * onset_coverage
    return {
        "score": round(score, 5),
        "left_notes": left,
        "right_notes": right,
        "hand_imbalance": round(imbalance, 5),
        "triple_plus_jacks": triple_runs,
        "onset_count": onset_count,
        "onset_coverage": round(onset_coverage, 5),
    }


def _mapping_is_safe(
    notes: list[Any],
    replacements: dict[int, Any],
    *,
    baseline_fast_jacks: int,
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
    if _fast_jack_count(proposed) > baseline_fast_jacks:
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
    onset_tolerance_ms: float = _MIN_NOTE_ONSET_TOLERANCE_MS,
    minimum_match_ratio: float = _MIN_ONSET_MATCH_RATIO,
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
    if (not math.isfinite(float(onset_tolerance_ms))
            or onset_tolerance_ms <= 0 or onset_tolerance_ms > 100):
        raise ValueError("乐段起音匹配容差必须在 0–100ms 之间")
    if (not math.isfinite(float(minimum_match_ratio))
            or not 0 < minimum_match_ratio <= 1):
        raise ValueError("乐段最小起音命中率必须在 0–1 之间")
    original = list(notes)
    report: dict[str, Any] = {
        "mode": mode,
        "detected_repeats": 0,
        "reused_sections": 0,
        "complete_sections": 0,
        "reused_notes": 0,
        "reused_onsets": 0,
        "mirrored_sections": 0,
        "repeat_sections": 0,
        "skipped_onset_mismatch": 0,
        "skipped_boundary_holds": 0,
        "skipped_conflicts": 0,
        "skipped_reasons": {},
        "partial_sections": 0,
        "minimum_match_ratio": float(minimum_match_ratio),
        "onset_tolerance_ms": float(onset_tolerance_ms),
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
    baseline_fast_jacks = _fast_jack_count(original)
    for motif in motifs:
        source_start = float(motif["source_start_ms"])
        target_start = float(motif["target_start_ms"])
        duration_ms = float(motif["phrase_beats"]) * beat_ms
        source_notes, source_boundary_holds = _section_notes(
            original,
            start_ms=source_start,
            end_ms=source_start + duration_ms,
        )
        target_notes, target_boundary_holds = _section_notes(
            original,
            start_ms=target_start,
            end_ms=target_start + duration_ms,
        )
        report["skipped_boundary_holds"] += len(
            source_boundary_holds | target_boundary_holds
        )
        motif["skip_reasons"] = []
        motif["applied_mode"] = "skipped"
        motif["coverage"] = 0.0
        motif["mapped_notes"] = 0
        motif["mapped_onsets"] = 0

        source_quality = _section_quality(
            [item for item in source_notes if item[0] not in source_boundary_holds],
            keycount=keycount,
            phrase_beats=int(motif["phrase_beats"]),
        )
        target_quality = _section_quality(
            [item for item in target_notes if item[0] not in target_boundary_holds],
            keycount=keycount,
            phrase_beats=int(motif["phrase_beats"]),
        )
        motif["detected_source_start_ms"] = source_start
        motif["detected_target_start_ms"] = target_start
        motif["source_quality"] = source_quality
        motif["target_quality"] = target_quality
        if target_quality["score"] > source_quality["score"]:
            source_start, target_start = target_start, source_start
            source_notes, target_notes = target_notes, source_notes
            source_boundary_holds, target_boundary_holds = (
                target_boundary_holds,
                source_boundary_holds,
            )
            source_quality, target_quality = target_quality, source_quality
            motif["selected_source"] = "detected_target"
        else:
            motif["selected_source"] = "detected_source"
        motif["source_start_ms"] = source_start
        motif["target_start_ms"] = target_start
        motif["selected_source_quality"] = source_quality["score"]
        motif["selected_target_quality"] = target_quality["score"]
        motif["source_notes"] = len(source_notes)
        motif["target_notes"] = len(target_notes)
        motif["protected_boundary_holds"] = len(
            source_boundary_holds | target_boundary_holds
        )
        source_groups = _onset_groups(
            source_notes,
            section_start_ms=source_start,
            boundary_holds=source_boundary_holds,
        )
        target_groups = _onset_groups(
            target_notes,
            section_start_ms=target_start,
            boundary_holds=target_boundary_holds,
        )
        if not source_groups or not target_groups:
            report["skipped_onset_mismatch"] += 1
            motif["skip_reason"] = "missing_chart_onsets"
            motif["skip_reasons"].append("missing_chart_onsets")
            report["skipped_reasons"]["missing_chart_onsets"] = (
                report["skipped_reasons"].get("missing_chart_onsets", 0) + 1
            )
            continue
        onset_matches = _match_onsets(
            source_groups,
            target_groups,
            tolerance_ms=onset_tolerance_ms,
        )
        match_ratio = len(onset_matches) / max(1, len(target_groups))
        motif["matched_onsets"] = len(onset_matches)
        motif["target_onsets"] = len(target_groups)
        motif["onset_match_ratio"] = round(match_ratio, 5)
        if match_ratio < minimum_match_ratio:
            report["skipped_onset_mismatch"] += 1
            motif["skip_reason"] = "onset_match_below_threshold"
            motif["skip_reasons"].append("onset_match_below_threshold")
            report["skipped_reasons"]["onset_match_below_threshold"] = (
                report["skipped_reasons"].get("onset_match_below_threshold", 0) + 1
            )
            continue

        onset_candidates: list[dict[int, Any]] = []
        chord_sizes_match = True
        for source_time, target_time in onset_matches:
            source_group = source_groups[source_time]
            target_group = target_groups[target_time]
            chord_sizes_match &= len(source_group) == len(target_group)
            source_lanes = [int(_value(note, "lane")) for _, note in source_group]
            if mode == "mirror":
                source_lanes = [keycount - 1 - lane for lane in source_lanes]
            onset_replacements: dict[int, Any] = {}
            # Mapping by lane order allows a partially matching chord to reuse
            # its common attacks while leaving unmatched target notes intact.
            for (target_index, target_note), lane in zip(target_group, source_lanes):
                if not 0 <= lane < keycount:
                    continue
                onset_replacements[target_index] = _copy_lane(target_note, lane)
            if not onset_replacements:
                continue
            onset_candidates.append(onset_replacements)

        # A safe phrase can have unsafe intermediate states while two notes
        # exchange lanes; validate the complete transaction before falling back.
        complete_replacements = {
            index: note
            for candidate in onset_candidates
            for index, note in candidate.items()
        }
        motif_replacements: dict[int, Any] = {}
        reused_onsets = 0
        conflict_onsets = 0
        if complete_replacements and _mapping_is_safe(
            original,
            {**replacements, **complete_replacements},
            baseline_fast_jacks=baseline_fast_jacks,
        ):
            motif_replacements = complete_replacements
            reused_onsets = len(onset_candidates)
        else:
            for onset_replacements in onset_candidates:
                if not _mapping_is_safe(
                    original,
                    {**replacements, **motif_replacements, **onset_replacements},
                    baseline_fast_jacks=baseline_fast_jacks,
                ):
                    conflict_onsets += 1
                    continue
                motif_replacements.update(onset_replacements)
                reused_onsets += 1
        if not motif_replacements:
            report["skipped_conflicts"] += 1
            motif["skip_reason"] = "all_mappings_conflicted"
            motif["skip_reasons"].extend(("mapping_conflict", "all_mappings_conflicted"))
            report["skipped_reasons"]["all_mappings_conflicted"] = (
                report["skipped_reasons"].get("all_mappings_conflicted", 0) + 1
            )
            report["skipped_reasons"]["mapping_conflict"] = (
                report["skipped_reasons"].get("mapping_conflict", 0) + conflict_onsets
            )
            continue
        is_complete = (
            not source_boundary_holds
            and not target_boundary_holds
            and chord_sizes_match
            and len(onset_matches) == len(source_groups) == len(target_groups)
            and len(motif_replacements) == len(source_notes) == len(target_notes)
        )
        motif["applied_mode"] = f"{'complete' if is_complete else 'partial'}_{mode}"
        motif["mapped_notes"] = len(motif_replacements)
        motif["mapped_onsets"] = reused_onsets
        motif["coverage"] = round(
            len(motif_replacements) / max(1, len(target_notes)), 5
        )
        if is_complete:
            report["complete_sections"] += 1
            report["mirrored_sections" if mode == "mirror" else "repeat_sections"] += 1
        else:
            report["partial_sections"] += 1
        replacements.update(motif_replacements)
        report["reused_sections"] += 1
        report["reused_notes"] += len(motif_replacements)
        report["reused_onsets"] += reused_onsets
        report["skipped_conflicts"] += conflict_onsets
        if conflict_onsets:
            motif["skip_reasons"].append("mapping_conflict")
            report["skipped_reasons"]["mapping_conflict"] = (
                report["skipped_reasons"].get("mapping_conflict", 0) + conflict_onsets
            )
        if is_complete:
            motif["skip_reason"] = None
        else:
            motif["skip_reason"] = (
                "partial_mapping_conflicts" if conflict_onsets else "partial_phrase_coverage"
            )
            if not conflict_onsets:
                motif["skip_reasons"].append("partial_phrase_coverage")

    result = [replacements.get(index, note) for index, note in enumerate(original)]
    return result, report
