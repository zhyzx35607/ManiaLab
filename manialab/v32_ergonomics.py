"""Conservative, time-preserving V32 lane guidance from vocals and stems."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import math

import numpy as np

from .domain import Note, note_from


_MIN_KEYS = 6
_MAX_KEYS = 10
_HAND_LANES = {
    6: (tuple(range(0, 3)), tuple(range(3, 6))),
    7: (tuple(range(0, 3)), tuple(range(4, 7))),
    8: (tuple(range(0, 4)), tuple(range(4, 8))),
    9: (tuple(range(0, 4)), tuple(range(5, 9))),
    10: (tuple(range(0, 5)), tuple(range(5, 10))),
}
_MAX_SAMPLE_SECONDS = 60 * 60


def _notes(values) -> list[Note]:
    if not isinstance(values, (list, tuple)):
        raise ValueError("notes 必须为音符列表")
    result = []
    for value in values:
        note = value if isinstance(value, Note) else note_from(value)
        if (type(note.start) is not int or type(note.end) is not int
                or type(note.lane) is not int or note.start < 0
                or note.end < note.start or note.end > 24 * 3600 * 1000):
            raise ValueError("notes 含无效时间或轨道")
        if not math.isfinite(float(note.strength)):
            raise ValueError("notes 含非有限力度")
        result.append(note)
    return result


def _mono(samples, *, name: str) -> np.ndarray:
    if samples is None:
        return np.empty(0, dtype=np.float64)
    array = np.asarray(samples)
    if array.ndim == 2:
        rows, columns = array.shape
        if rows <= 8 and columns > rows:
            array = array.astype(np.float64).mean(axis=0)
        elif columns <= 8 and rows > columns:
            array = array.astype(np.float64).mean(axis=1)
        else:
            raise ValueError(f"{name} 必须为 mono 或少量声道数组")
    if array.ndim != 1:
        raise ValueError(f"{name} 必须为一维或二维音频数组")
    if np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        divisor = float(max(abs(info.min), info.max))
        array = array.astype(np.float64) / divisor
    else:
        array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} 含非有限样本")
    return array


def _sample_rate(sample_rate: int) -> int:
    if type(sample_rate) is not int or not 4000 <= sample_rate <= 384000:
        raise ValueError("sample_rate 必须在 4000–384000 Hz")
    return sample_rate


def estimate_vocal_f0(
    samples,
    sample_rate: int,
    onset_ms: int,
    *,
    frame_ms: float = 40.0,
    minimum_rms: float = 0.006,
    f0_min_hz: float = 75.0,
    f0_max_hz: float = 850.0,
) -> dict:
    """Estimate a voiced onset's F0 with normalized autocorrelation.

    The frame begins at the note attack. Returned confidence is periodicity,
    not a probability; callers should gate changes conservatively.
    """
    rate = _sample_rate(sample_rate)
    audio = _mono(samples, name="vocal_samples")
    if type(onset_ms) is not int or onset_ms < 0:
        raise ValueError("onset_ms 必须为非负整数")
    for name, value in (("frame_ms", frame_ms), ("minimum_rms", minimum_rms),
                        ("f0_min_hz", f0_min_hz), ("f0_max_hz", f0_max_hz)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} 必须为有限数值")
    if not 20 <= frame_ms <= 100 or minimum_rms < 0:
        raise ValueError("F0 frame_ms / minimum_rms 超出有效范围")
    if not 30 <= f0_min_hz < f0_max_hz <= rate / 2:
        raise ValueError("F0 频率范围无效")

    frame_size = max(128, round(rate * frame_ms / 1000))
    start = round(onset_ms * rate / 1000)
    frame = audio[start:start + frame_size]
    if len(frame) < max(128, round(frame_size * .75)):
        return dict(frequency_hz=None, midi=None, confidence=0.0, rms=0.0, voiced=False)
    frame = frame - float(np.mean(frame))
    rms = float(np.sqrt(np.mean(np.square(frame))))
    if rms < minimum_rms:
        return dict(frequency_hz=None, midi=None, confidence=0.0, rms=rms, voiced=False)

    frame = frame * np.hanning(len(frame))
    fft_size = 1 << (2 * len(frame) - 1).bit_length()
    spectrum = np.fft.rfft(frame, n=fft_size)
    autocorrelation = np.fft.irfft(spectrum * np.conjugate(spectrum), n=fft_size)[:len(frame)]
    zero_lag = float(autocorrelation[0])
    if zero_lag <= 1e-12:
        return dict(frequency_hz=None, midi=None, confidence=0.0, rms=rms, voiced=False)

    min_lag = max(2, int(math.floor(rate / f0_max_hz)))
    max_lag = min(len(frame) - 3, int(math.ceil(rate / f0_min_hz)))
    if max_lag <= min_lag:
        return dict(frequency_hz=None, midi=None, confidence=0.0, rms=rms, voiced=False)
    lags = np.arange(min_lag, max_lag + 1)
    # Normalize for the number of overlapping samples to avoid a short-lag bias.
    scores = autocorrelation[lags] / np.maximum(1, len(frame) - lags)
    scores /= max(zero_lag / len(frame), 1e-12)
    peak_index = int(np.argmax(scores))
    lag = float(lags[peak_index])
    if 0 < peak_index < len(scores) - 1:
        left, middle, right = map(float, scores[peak_index - 1:peak_index + 2])
        denominator = left - 2 * middle + right
        if abs(denominator) > 1e-12:
            lag += max(-.5, min(.5, .5 * (left - right) / denominator))
    confidence = float(np.clip(scores[peak_index], 0.0, 1.0))
    frequency = rate / lag if lag > 0 else 0.0
    if not f0_min_hz <= frequency <= f0_max_hz:
        return dict(frequency_hz=None, midi=None, confidence=confidence, rms=rms, voiced=False)
    midi = 69 + 12 * math.log2(frequency / 440)
    return dict(frequency_hz=frequency, midi=midi, confidence=confidence,
                rms=rms, voiced=confidence >= .55)


def _hand(lane: int, keys: int) -> int | None:
    if keys == 7 and lane == 3:
        return None  # shared thumb / center lane
    for index, lanes in enumerate(_HAND_LANES[keys]):
        if lane in lanes:
            return index
    return None


def _pill_pairs(notes: list[Note], keys: int) -> int:
    # Match Torosu's same-hand adjacent-key pill definition.
    rows: dict[int, set[int]] = defaultdict(set)
    for note in notes:
        rows[note.start].add(note.lane)
    return sum(
        lane + 1 in lanes
        for lanes in rows.values()
        for hand_lanes in _HAND_LANES[keys]
        for lane in hand_lanes[:-1]
        if lane in lanes
    )


def _lane_issues(notes: list[Note], keys: int) -> int:
    per_lane: list[list[tuple[int, int]]] = [[] for _ in range(keys)]
    for note in notes:
        if not 0 <= note.lane < keys or note.end < note.start:
            return 1
        per_lane[note.lane].append((note.start, note.end))
    issues = 0
    for lane_notes in per_lane:
        lane_notes.sort()
        previous_start = None
        busy_until = -1
        for start, end in lane_notes:
            if start == previous_start or busy_until > start:
                issues += 1
            previous_start = start
            busy_until = max(busy_until, end)
    return issues


def _fast_jacks(notes: list[Note], keys: int, minimum_gap_ms: int) -> int:
    by_lane: list[list[Note]] = [[] for _ in range(keys)]
    for note in notes:
        by_lane[note.lane].append(note)
    count = 0
    for lane_notes in by_lane:
        lane_notes.sort(key=lambda note: (note.start, note.end))
        for previous, following in zip(lane_notes, lane_notes[1:]):
            # Count only a new retrigger before the previous note's release
            # spacing is satisfied. Normal detached same-lane patterns remain.
            if following.start - previous.end < minimum_gap_ms:
                count += 1
    return count


def _safety_snapshot(notes: list[Note], keys: int, minimum_gap_ms: int) -> dict:
    return dict(overlaps=_lane_issues(notes, keys),
                capsule_pairs=_pill_pairs(notes, keys),
                fast_same_lane_retriggers=_fast_jacks(notes, keys, minimum_gap_ms))


def _safe_reassignment(
    notes: list[Note],
    changes: dict[int, int],
    *,
    keys: int,
    minimum_gap_ms: int,
    before: dict,
) -> list[Note] | None:
    updated = list(notes)
    for index, lane in changes.items():
        if not 0 <= lane < keys:
            return None
        updated[index] = replace(updated[index], lane=lane)
    after = _safety_snapshot(updated, keys, minimum_gap_ms)
    if (after["overlaps"] > before["overlaps"]
            or after["capsule_pairs"] > before["capsule_pairs"]
            or after["fast_same_lane_retriggers"] > before["fast_same_lane_retriggers"]):
        return None
    return updated


def _groups(notes: list[Note]) -> list[list[int]]:
    rows: dict[int, list[int]] = defaultdict(list)
    for index, note in enumerate(notes):
        rows[note.start].append(index)
    return [rows[start] for start in sorted(rows)]


def _energy_at(samples: np.ndarray, rate: int, time_ms: int, window_ms: int = 80) -> float:
    if samples.size == 0:
        return 0.0
    start = max(0, round((time_ms - window_ms / 2) * rate / 1000))
    end = min(len(samples), max(start + 1, round((time_ms + window_ms / 2) * rate / 1000)))
    frame = samples[start:end]
    return float(np.sqrt(np.mean(np.square(frame)))) if len(frame) else 0.0


def polish_ergonomics(
    notes,
    *,
    keys: int,
    bpm: float,
    division: int,
    offset_ms: float = 0.0,
    vocal_samples=None,
    drum_samples=None,
    sample_rate: int = 22050,
    meter: int = 4,
    f0_confidence: float = .72,
) -> tuple[list[Note], dict]:
    """Conservatively reassign lanes for vocal contour and ergonomic safety.

    0-based lanes are ordered left-to-right. For 7K, lane 3 is the shared
    central thumb and left/right hand lanes are 0..2 / 4..6. All candidate
    moves preserve note count, start, end and object identity.
    """
    result = _notes(notes)
    if type(keys) is not int or keys not in _HAND_LANES:
        raise ValueError("keys 必须为 6–10")
    if (isinstance(bpm, bool) or not isinstance(bpm, (int, float))
            or not math.isfinite(bpm) or not 10 <= bpm <= 1000):
        raise ValueError("bpm 无效")
    if type(division) is not int or division not in (3, 4, 6, 8, 12, 16, 48):
        raise ValueError("division 无效")
    if isinstance(offset_ms, bool) or not isinstance(offset_ms, (int, float)) or not math.isfinite(offset_ms):
        raise ValueError("offset_ms 无效")
    if type(meter) is not int or meter not in (3, 4, 5, 6, 7, 8, 9, 12):
        raise ValueError("meter 无效")
    if (isinstance(f0_confidence, bool) or not isinstance(f0_confidence, (int, float))
            or not math.isfinite(f0_confidence) or not .5 <= f0_confidence <= 1):
        raise ValueError("f0_confidence 必须在 0.5–1.0")
    rate = _sample_rate(sample_rate)
    vocals = _mono(vocal_samples, name="vocal_samples")
    drums = _mono(drum_samples, name="drum_samples")
    for note in result:
        if not 0 <= note.lane < keys:
            raise ValueError("notes 含越界轨道")
    original = list(result)

    beat_ms = 60000.0 / float(bpm)
    minimum_gap_ms = max(75, round(beat_ms / 4))
    before = _safety_snapshot(result, keys, minimum_gap_ms)
    report = {
        "algorithm": "v32_ergonomics_v1",
        "keys": keys,
        "hand_layout": {"left": list(_HAND_LANES[keys][0]),
                        "right": list(_HAND_LANES[keys][1]),
                        "shared_thumb_lane": 3 if keys == 7 else (4 if keys == 9 else None)},
        "status": "unchanged",
        "objects_before": len(result),
        "objects_after": len(result),
        "onset_count_preserved": True,
        "hold_endpoints_preserved": True,
        "f0": {"examined_onsets": 0, "voiced_onsets": 0,
               "low_confidence_skips": 0, "notes_reassigned": 0,
               "groups_reassigned": 0, "threshold": float(f0_confidence)},
        "central_anchor": {"candidates": 0, "moved": 0, "skipped_unsafe": 0},
        "outer_lane_ln": {"candidates": 0, "moved": 0, "skipped_unsafe": 0},
        "high_pressure_patterns": {"detected": 0, "repaired": 0, "skipped_unsafe": 0},
        "safety_before": before,
        "safety_after": before.copy(),
    }
    if not result:
        report["status"] = "empty_input"
        return result, report

    # F0 trajectory guidance: shift an onset group by one lane at most; this
    # retains chord shape and does not change any musical time or voice count.
    group_ids = _groups(result)
    f0_rows: dict[int, dict] = {}
    if vocals.size:
        for group_index, indices in enumerate(group_ids):
            onset = result[indices[0]].start
            report["f0"]["examined_onsets"] += 1
            reading = estimate_vocal_f0(vocals, rate, onset)
            f0_rows[group_index] = reading
            if reading["voiced"] and reading["confidence"] >= f0_confidence:
                report["f0"]["voiced_onsets"] += 1
            else:
                report["f0"]["low_confidence_skips"] += 1

    previous_group = None
    for group_index, indices in enumerate(group_ids):
        reading = f0_rows.get(group_index)
        if not reading or not reading["voiced"] or reading["confidence"] < f0_confidence:
            continue
        if previous_group is None:
            previous_group = (group_index, reading)
            continue
        prior_index, prior_reading = previous_group
        onset = result[indices[0]].start
        prior_onset = result[group_ids[prior_index][0]].start
        pitch_delta = reading["midi"] - prior_reading["midi"]
        direction = 1 if pitch_delta >= 1.5 else -1 if pitch_delta <= -1.5 else 0
        same_pitch = abs(pitch_delta) <= .65 and onset - prior_onset <= 1200
        if onset - prior_onset <= 0 or onset - prior_onset > 1200:
            previous_group = (group_index, reading)
            continue
        changes = None
        if direction:
            prior_lanes = [result[index].lane for index in group_ids[prior_index]]
            current_lanes = [result[index].lane for index in indices]
            prior_center = sum(prior_lanes) / len(prior_lanes)
            current_center = sum(current_lanes) / len(current_lanes)
            required = (math.ceil(prior_center + 1 - current_center) if direction > 0
                        else -math.ceil(current_center - (prior_center - 1)))
            # If the existing lanes already follow the pitch contour, leave
            # them alone; otherwise move the chord as a shape by the smallest
            # whole-lane amount that establishes the expected direction.
            lane_offsets = (required,) if required * direction > 0 else ()
            for delta in lane_offsets:
                targets = [result[index].lane + delta for index in indices]
                if any(not 0 <= lane < keys for lane in targets):
                    continue
                changes = {index: lane for index, lane in zip(indices, targets)}
                safe = _safe_reassignment(result, changes, keys=keys,
                                          minimum_gap_ms=minimum_gap_ms, before=before)
                if safe is not None:
                    break
                changes = None
        elif same_pitch and len(indices) == 1:
            prior_indices = group_ids[prior_index]
            if len(prior_indices) == 1:
                prior_hand = _hand(result[prior_indices[0]].lane, keys)
                current = result[indices[0]]
                current_hand = _hand(current.lane, keys)
                if prior_hand is not None and current_hand == prior_hand:
                    candidates = [lane for lanes_index, lanes in enumerate(_HAND_LANES[keys])
                                  if lanes_index != prior_hand for lane in lanes]
                    candidates.sort(key=lambda lane: (abs(lane - current.lane), lane))
                    for lane in candidates:
                        if lane == current.lane:
                            continue
                        candidate = _safe_reassignment(
                            result, {indices[0]: lane}, keys=keys,
                            minimum_gap_ms=minimum_gap_ms, before=before,
                        )
                        if candidate is not None:
                            changes = {indices[0]: lane}
                            safe = candidate
                            break
        if changes:
            result = safe
            report["f0"]["groups_reassigned"] += 1
            report["f0"]["notes_reassigned"] += len(changes)
        previous_group = (group_index, reading)

    # Keep strong first-beat kick/support on the 7K shared-thumb center only
    # when the drum envelope is locally strong and the move is collision-free.
    if keys == 7 and drums.size:
        beat_count = max(1, round(meter))
        levels = np.asarray([
            _energy_at(drums, rate, result[group[0]].start) for group in group_ids
        ], dtype=float)
        nonzero = levels[levels > 1e-6]
        threshold = float(np.percentile(nonzero, 80)) if nonzero.size else math.inf
        for indices, level in zip(group_ids, levels):
            if level < threshold or len(indices) == 0:
                continue
            onset = result[indices[0]].start
            beat_index = round((onset - float(offset_ms)) / beat_ms)
            if beat_index < 0 or beat_index % beat_count != 0:
                continue
            if any(result[index].lane == 3 for index in indices):
                continue
            report["central_anchor"]["candidates"] += 1
            chosen = max(indices, key=lambda index: (result[index].strength, not result[index].hold))
            safe = _safe_reassignment(result, {chosen: 3}, keys=keys,
                                      minimum_gap_ms=minimum_gap_ms, before=before)
            if safe is None:
                report["central_anchor"]["skipped_unsafe"] += 1
            else:
                result = safe
                report["central_anchor"]["moved"] += 1

    # Relieve edge-finger LN duty by moving only strong, beat-long holds inward.
    for index, note in enumerate(list(result)):
        if (not note.hold or note.strength < .75 or note.end - note.start < beat_ms
                or note.lane not in (0, keys - 1)):
            continue
        report["outer_lane_ln"]["candidates"] += 1
        target = 1 if note.lane == 0 else keys - 2
        safe = _safe_reassignment(result, {index: target}, keys=keys,
                                  minimum_gap_ms=minimum_gap_ms, before=before)
        if safe is None:
            report["outer_lane_ln"]["skipped_unsafe"] += 1
        else:
            result = safe
            report["outer_lane_ln"]["moved"] += 1

    # A short same-lane reattack while two same-hand LN are held is moved to a
    # free opposite hand (or 7K thumb) only if all global safety counts improve
    # or remain unchanged.
    for index, note in sorted(enumerate(result),
                              key=lambda row: (row[1].start, row[1].end, row[0]),
                              reverse=True):
        if note.hold:
            continue
        hand = _hand(note.lane, keys)
        if hand is None:
            continue
        active_holds = [item for item in result
                        if item.hold and item.start < note.start < item.end
                        and _hand(item.lane, keys) == hand]
        if len(active_holds) < 2:
            continue
        same_lane = sorted((item for item in result if item.lane == note.lane and item is not note),
                           key=lambda item: (item.start, item.end))
        if not any(abs(note.start - item.start) < 180 for item in same_lane):
            continue
        report["high_pressure_patterns"]["detected"] += 1
        alternatives = [lane for other_hand, lanes in enumerate(_HAND_LANES[keys])
                        if other_hand != hand for lane in lanes]
        if keys == 7:
            alternatives.append(3)
        active_load = {
            lane: sum(item.hold and item.start < note.start < item.end and item.lane == lane
                      for item in result)
            for lane in alternatives
        }
        alternatives.sort(key=lambda lane: (active_load[lane], abs(lane - note.lane), lane))
        moved = False
        for lane in alternatives:
            safe = _safe_reassignment(result, {index: lane}, keys=keys,
                                      minimum_gap_ms=minimum_gap_ms, before=before)
            if safe is not None:
                result = safe
                report["high_pressure_patterns"]["repaired"] += 1
                moved = True
                break
        if not moved:
            report["high_pressure_patterns"]["skipped_unsafe"] += 1

    if len(original) != len(result) or any(
            (a.start, a.end, a.id) != (b.start, b.end, b.id)
            for a, b in zip(original, result)):
        raise RuntimeError("人体工学重排改变了起音、尾音或音符身份")
    report["safety_after"] = _safety_snapshot(result, keys, minimum_gap_ms)
    moved = sum(a.lane != b.lane for a, b in zip(original, result))
    report["notes_reassigned"] = moved
    report["status"] = "applied" if moved else "unchanged_no_safe_guidance"
    return sorted(result, key=lambda note: (note.start, note.lane, note.end)), report


def apply_ranked_ergonomics(notes, **options) -> tuple[list[Note], dict]:
    """Named integration entry point for the Ranked V32 postprocessor."""
    return polish_ergonomics(notes, **options)
