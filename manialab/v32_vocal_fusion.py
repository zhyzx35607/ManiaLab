"""Pure note/audio helpers for safe V32 vocal gap filling and dropout recovery."""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from .domain import Note, note_from
from .timing import DIVISIONS


_MAX_KEYS = 10
_MIN_KEYS = 6
_MIN_RELEASE_GAP_MS = 75
_FAST_JACK_WINDOW_MS = 250
_MIN_HOLD_MS = 90
_RMS_FRAME_MS = 100
_RMS_HOP_MS = 50
_VOCAL_RMS_FLOOR = 0.003
_DROPOUT_RMS_FLOOR = 0.005
_DROPOUT_CONTEXT_MS = 1000


def _notes(values, name: str) -> list[Note]:
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} 必须为音符列表")
    result = []
    for value in values:
        note = value if isinstance(value, Note) else note_from(value)
        if (type(note.start) is not int or type(note.end) is not int
                or type(note.lane) is not int or note.start < 0
                or note.end < note.start or note.end > 24 * 3600 * 1000):
            raise ValueError(f"{name} 含无效时间或轨道")
        result.append(note)
    return result


def _mono_samples(samples) -> np.ndarray:
    if hasattr(samples, "detach"):
        samples = samples.detach().cpu().numpy()
    array = np.asarray(samples, dtype=np.float32)
    if array.ndim == 2:
        rows, columns = array.shape
        if rows <= 8 and columns > rows:
            array = array.mean(axis=0)
        elif columns <= 8 and rows > columns:
            array = array.mean(axis=1)
        else:
            raise ValueError("音频采样必须是一维 mono 或小通道数立体声")
    if array.ndim != 1:
        raise ValueError("音频采样必须是一维 mono 或二维声道数组")
    if not np.isfinite(array).all():
        array = np.nan_to_num(array, copy=True)
    return array


def _sample_rate(sample_rate: int) -> int:
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("sample_rate 必须为正整数")
    return sample_rate


def _frame_rms(samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    frame_samples = max(1, round(sample_rate * _RMS_FRAME_MS / 1000))
    hop_samples = max(1, round(sample_rate * _RMS_HOP_MS / 1000))
    if not samples.size:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    starts = list(range(0, max(1, len(samples) - frame_samples + 1), hop_samples))
    if not starts:
        starts = [0]
    centers, rms = [], []
    for start in starts:
        end = min(len(samples), start + frame_samples)
        chunk = samples[start:end]
        if not chunk.size:
            continue
        centers.append((start + end) // 2)
        rms.append(float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64)))))
    return np.asarray(centers, dtype=np.int64), np.asarray(rms, dtype=np.float64)


def _window_rms(samples: np.ndarray, sample_rate: int, time_ms: int) -> float:
    start = max(0, round((time_ms - 25) * sample_rate / 1000))
    end = min(len(samples), max(start + 1, round((time_ms + 75) * sample_rate / 1000)))
    chunk = samples[start:end]
    if not chunk.size:
        return 0.0
    return float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))


def _vocal_gate(samples: np.ndarray, sample_rate: int) -> tuple[float, float]:
    _, levels = _frame_rms(samples, sample_rate)
    if not levels.size:
        return _VOCAL_RMS_FLOOR, 0.0
    peak = float(np.max(levels))
    non_silent = levels[levels > max(1e-8, peak * 0.002)]
    baseline = float(np.percentile(non_silent, 20)) if non_silent.size else 0.0
    return max(_VOCAL_RMS_FLOOR, baseline * 0.25), peak


def _snap_ms(time_ms: int, *, bpm: float, offset_ms: float, division: int) -> int:
    tick_ms = 60000.0 / bpm / division
    return int(round(offset_ms + round((time_ms - offset_ms) / tick_ms) * tick_ms))


def _check_clock(*, bpm: float, offset_ms: float, division: int) -> None:
    if (isinstance(bpm, bool) or not isinstance(bpm, (int, float))
            or not math.isfinite(bpm) or not 10 <= bpm <= 1000):
        raise ValueError("bpm 超出有效范围")
    if (isinstance(offset_ms, bool) or not isinstance(offset_ms, (int, float))
            or not math.isfinite(offset_ms)):
        raise ValueError("offset_ms 必须为有限数值")
    if type(division) is not int or division not in DIVISIONS:
        raise ValueError("division 必须为 3、4、6、8、12、16 或 48")


def _same_lane_safe(
    notes: list[Note],
    candidate: Note,
    *,
    minimum_gap_ms: int,
) -> bool:
    for existing in notes:
        if existing.lane != candidate.lane:
            continue
        if existing.start == candidate.start:
            return False
        if existing.start <= candidate.start:
            if existing.end + minimum_gap_ms > candidate.start:
                return False
        elif candidate.end + minimum_gap_ms > existing.start:
            return False
    return True


def _fast_jack_count(notes: list[Note]) -> int:
    by_lane: dict[int, set[int]] = {}
    for note in notes:
        by_lane.setdefault(note.lane, set()).add(note.start)
    count = 0
    for starts in by_lane.values():
        ordered = sorted(starts)
        count += sum(
            right - left <= _FAST_JACK_WINDOW_MS
            for left, right in zip(ordered, ordered[1:])
        )
    return count


def _repair_same_lane_overlaps(
    notes: list[Note],
    *,
    keys: int,
) -> tuple[list[Note], int]:
    """Reassign only notes on conflicting lanes without changing their attacks.

    Existing lane preference wins whenever it is safe. If upstream output has a
    repeated lane onset or an LN that covers a later attack, the conflicting
    event is moved to the least-loaded safe lane. Impossible chords are rejected
    explicitly instead of returning a chart that can fail later in export.
    """
    accepted: list[Note] = []
    moved = 0
    for note in sorted(notes, key=lambda item: (item.start, item.lane, item.end)):
        if note.lane < 0 or note.lane >= keys:
            raise ValueError("音符轨道超出模型键数，无法执行安全冲突清理")
        if _same_lane_safe(accepted, note, minimum_gap_ms=0):
            accepted.append(note)
            continue
        safe_lanes = [
            lane for lane in range(keys)
            if _same_lane_safe(accepted, replace(note, lane=lane), minimum_gap_ms=0)
        ]
        if not safe_lanes:
            raise ValueError(
                f"{note.start}ms 同刻物件超过 {keys} 轨，无法安全消除同轨重叠"
            )
        lane = min(
            safe_lanes,
            key=lambda candidate: (
                sum(item.lane == candidate for item in accepted),
                abs(candidate - note.lane),
                candidate,
            ),
        )
        accepted.append(replace(note, lane=lane))
        moved += lane != note.lane
    return sorted(accepted, key=lambda item: (item.start, item.lane, item.end)), moved


def _lane_cost(
    lane: int,
    candidate: Note,
    notes: list[Note],
    *,
    beat_ms: float,
) -> tuple[int, int, int, int]:
    capsule_window = max(75, round(beat_ms / 4))
    capsule_penalty = sum(
        1 for note in notes
        if abs(note.start - candidate.start) <= capsule_window
        and abs(note.lane - lane) == 1
    )
    jack_penalty = sum(
        1 for note in notes
        if note.lane == lane
        and min(
            abs(candidate.start - note.end),
            abs(note.start - candidate.end),
        ) < capsule_window
    )
    lane_load = sum(note.lane == lane for note in notes)
    return capsule_penalty, jack_penalty, lane_load, lane


def merge_vocal_gap_fill(
    main_notes,
    vocal_notes,
    vocal_samples,
    sample_rate,
    *,
    keys,
    bpm,
    offset_ms,
    division,
    preserve_active_vocal_holds: bool = False,
) -> tuple[list[Note], dict]:
    """Add at most one safe, audible vocal event per snapped onset group.

    Vocal candidates are only considered where the main chart has no nearby
    onset and the vocal track contains measurable local energy. Failed safety
    checks are reported and skipped; this helper never moves existing notes.
    """
    main = _notes(main_notes, "main_notes")
    vocals = _notes(vocal_notes, "vocal_notes")
    if type(keys) is not int or keys not in range(_MIN_KEYS, _MAX_KEYS + 1):
        raise ValueError("keys 必须为 6–10")
    _check_clock(bpm=bpm, offset_ms=offset_ms, division=division)
    rate = _sample_rate(sample_rate)
    samples = _mono_samples(vocal_samples)
    beat_ms = 60000.0 / float(bpm)
    tick_ms = beat_ms / division
    tolerance_ms = max(round(beat_ms / 12), 40)
    minimum_gap_ms = max(round(beat_ms / 4), _MIN_RELEASE_GAP_MS)
    gate, peak_rms = _vocal_gate(samples, rate)

    main, main_conflicts_reassigned = _repair_same_lane_overlaps(main, keys=keys)
    fast_jacks_before_insertions = _fast_jack_count(main)

    grouped: dict[int, list[Note]] = {}
    invalid = 0
    for note in vocals:
        if note.lane < 0 or note.lane >= keys:
            invalid += 1
            continue
        start = _snap_ms(note.start, bpm=bpm, offset_ms=offset_ms, division=division)
        end = start if not note.hold else _snap_ms(
            note.end, bpm=bpm, offset_ms=offset_ms, division=division,
        )
        if start < 0 or (note.hold and end <= start):
            invalid += 1
            continue
        grouped.setdefault(start, []).append(replace(note, start=start, end=end, raw=""))

    skips = {
        "invalid_note": invalid,
        "main_nearby": 0,
        "active_vocal_hold_guard": 0,
        "below_vocal_rms": 0,
        "no_safe_lane": 0,
        "fast_jack_guard": 0,
    }
    additions: list[Note] = []
    for group_index, (start, group) in enumerate(sorted(grouped.items())):
        if any(abs(note.start - start) <= tolerance_ms for note in main):
            skips["main_nearby"] += 1
            continue
        representative = max(
            group,
            key=lambda note: (
                int(note.hold),
                note.end - note.start,
                float(note.strength),
                -note.lane,
            ),
        )
        if (preserve_active_vocal_holds and not representative.hold and any(
            note.hold and note.start < start < note.end
            and (start - note.start) <= beat_ms
            for note in main
        )):
            skips["active_vocal_hold_guard"] += 1
            continue
        rms = _window_rms(samples, rate, representative.start)
        if rms < gate:
            skips["below_vocal_rms"] += 1
            continue

        proposed = replace(
            representative,
            lane=-1,
            source="vocal_gap_fill",
            voice="vocals",
            id=f"vocal-gap-fill-{group_index}-{representative.id or start}",
            raw="",
        )
        occupied = main + additions
        safe_lanes = [
            lane for lane in range(keys)
            if _same_lane_safe(occupied, replace(proposed, lane=lane),
                               minimum_gap_ms=minimum_gap_ms)
        ]
        if not safe_lanes:
            skips["no_safe_lane"] += 1
            continue
        occupied_fast_jacks = _fast_jack_count(occupied)
        jack_safe_lanes = [
            lane for lane in safe_lanes
            if _fast_jack_count(occupied + [replace(proposed, lane=lane)])
            <= occupied_fast_jacks
        ]
        if not jack_safe_lanes:
            skips["fast_jack_guard"] += 1
            continue
        lane = min(
            jack_safe_lanes,
            key=lambda item: _lane_cost(
                item, replace(proposed, lane=item), occupied, beat_ms=beat_ms,
            ),
        )
        additions.append(replace(proposed, lane=lane))

    merged = sorted(main + additions, key=lambda note: (note.start, note.lane, note.end))
    merged, merged_conflicts_reassigned = _repair_same_lane_overlaps(merged, keys=keys)
    fast_jacks_after_insertions = _fast_jack_count(merged)
    return merged, {
        "algorithm": "vocal_gap_fill_v1",
        "main_objects": len(main),
        "vocal_candidates": len(vocals),
        "onset_groups": len(grouped),
        "inserted_objects": len(additions),
        "preexisting_overlaps_reassigned": main_conflicts_reassigned,
        "overlap_conflicts_reassigned": merged_conflicts_reassigned,
        "vocal_rms_gate": gate,
        "vocal_rms_peak": peak_rms,
        "nearby_tolerance_ms": tolerance_ms,
        "minimum_same_lane_gap_ms": minimum_gap_ms,
        "fast_jack_window_ms": _FAST_JACK_WINDOW_MS,
        "fast_jacks_before_insertions": fast_jacks_before_insertions,
        "fast_jacks_after_insertions": fast_jacks_after_insertions,
        "skipped": skips,
    }


def _dropout_energy_threshold(levels: np.ndarray) -> float:
    if not levels.size:
        return _DROPOUT_RMS_FLOOR
    peak = float(np.max(levels))
    floor = max(1e-8, peak * 0.002)
    active = levels[levels > floor]
    if not active.size:
        return _DROPOUT_RMS_FLOOR
    return max(_DROPOUT_RMS_FLOOR, float(np.percentile(active, 50)) * 0.65)


def detect_abnormal_dropouts(
    notes,
    samples,
    sample_rate,
    *,
    duration_ms,
    min_gap_ms=3000,
    max_segments=3,
) -> list[dict]:
    """Find interior note-free spans with sustained mid/high source energy."""
    objects = _notes(notes, "notes")
    rate = _sample_rate(sample_rate)
    audio = _mono_samples(samples)
    if (type(duration_ms) is not int or duration_ms < 0
            or type(min_gap_ms) is not int or min_gap_ms < 1
            or type(max_segments) is not int or max_segments < 0):
        raise ValueError("duration_ms、min_gap_ms、max_segments 无效")
    duration_ms = min(duration_ms, round(len(audio) * 1000 / rate))
    if duration_ms <= 0 or len(objects) < 2 or max_segments == 0:
        return []

    centers, levels = _frame_rms(audio, rate)
    threshold = _dropout_energy_threshold(levels)
    ordered = sorted(objects, key=lambda note: (note.start, note.end, note.lane))
    gaps = []
    cursor_end = ordered[0].end
    previous = ordered[0]
    for following in ordered[1:]:
        core_start = min(duration_ms, max(0, previous.end))
        core_end = min(duration_ms, max(0, following.start))
        gap_ms = core_end - core_start
        if gap_ms >= min_gap_ms:
            left = max(0, round(core_start * rate / 1000))
            right = min(len(audio), round(core_end * rate / 1000))
            segment = audio[left:right]
            audio_rms = (
                float(np.sqrt(np.mean(np.square(segment, dtype=np.float64))))
                if segment.size else 0.0
            )
            mask = (centers >= left) & (centers < right)
            gap_levels = levels[mask]
            energetic_fraction = (
                float(np.mean(gap_levels >= threshold)) if gap_levels.size else 0.0
            )
            if gap_levels.size and audio_rms >= threshold and energetic_fraction >= 0.5:
                gaps.append({
                    "start_ms": core_start,
                    "end_ms": core_end,
                    "core_start_ms": core_start,
                    "core_end_ms": core_end,
                    "audio_rms": audio_rms,
                    "energetic_frame_fraction": energetic_fraction,
                    "energy_threshold_rms": threshold,
                    "gap_ms": gap_ms,
                    "suggested_context_buffer_ms": _DROPOUT_CONTEXT_MS,
                })
        if following.end > cursor_end:
            cursor_end = following.end
            previous = following
        else:
            # Overlapping/contained objects do not create separate gaps.
            previous = max((previous, following), key=lambda note: note.end)
            cursor_end = max(cursor_end, following.end)

    # Also detect long onset-free spans (>= max(min_gap_ms, 3500ms)) where a
    # single phantom long note stretches across high-energy audio with zero new
    # attacks, fooling note-end gap detection.
    onset_gap_floor = max(min_gap_ms, 3500)
    unique_starts = sorted({note.start for note in ordered})
    for left_start, right_start in zip(unique_starts, unique_starts[1:]):
        if right_start - left_start < onset_gap_floor:
            continue
        core_start = min(duration_ms, left_start + 400)
        core_end = min(duration_ms, right_start)
        gap_ms = core_end - core_start
        if gap_ms < min_gap_ms:
            continue
        if any(
            not (existing["core_end_ms"] <= core_start or existing["core_start_ms"] >= core_end)
            for existing in gaps
        ):
            continue
        covering_holds = [
            note for note in ordered
            if note.hold and note.start <= left_start and note.end > core_start
        ]
        # Only flag if at most 1 lonely hold spans across the onset-free region
        # (multi-lane sustained chord holds are intentional, not model collapse).
        if len(covering_holds) != 1:
            continue
        left = max(0, round(core_start * rate / 1000))
        right = min(len(audio), round(core_end * rate / 1000))
        segment = audio[left:right]
        audio_rms = (
            float(np.sqrt(np.mean(np.square(segment, dtype=np.float64))))
            if segment.size else 0.0
        )
        mask = (centers >= left) & (centers < right)
        gap_levels = levels[mask]
        energetic_fraction = (
            float(np.mean(gap_levels >= threshold)) if gap_levels.size else 0.0
        )
        if gap_levels.size and audio_rms >= threshold and energetic_fraction >= 0.6:
            gaps.append({
                "start_ms": core_start,
                "end_ms": core_end,
                "core_start_ms": core_start,
                "core_end_ms": core_end,
                "audio_rms": audio_rms,
                "energetic_frame_fraction": energetic_fraction,
                "energy_threshold_rms": threshold,
                "gap_ms": gap_ms,
                "phantom_hold_span": True,
                "suggested_context_buffer_ms": _DROPOUT_CONTEXT_MS,
            })

    gaps.sort(key=lambda item: item["core_start_ms"])
    return gaps[:max_segments]


def splice_inpainted_segment(
    main_notes,
    patch_notes,
    *,
    keys,
    core_start_ms,
    core_end_ms,
) -> tuple[list[Note], dict]:
    """Splice only patch attacks within a dropout core, rejecting lane conflicts."""
    main = _notes(main_notes, "main_notes")
    patches = _notes(patch_notes, "patch_notes")
    if (type(core_start_ms) is not int or type(core_end_ms) is not int
            or core_start_ms < 0 or core_end_ms <= core_start_ms):
        raise ValueError("补洞核心区间无效")
    if type(keys) is not int or keys not in range(_MIN_KEYS, _MAX_KEYS + 1):
        raise ValueError("keys 必须为 6–10")

    report = {
        "patch_candidates": len(patches),
        "inserted_objects": 0,
        "outside_core": 0,
        "invalid_lane": 0,
        "boundary_conflict": 0,
        "boundary_ln_clipped": 0,
        "same_lane_conflict": 0,
        "phantom_holds_clipped": 0,
    }
    valid_core_patches = [
        patch for patch in patches
        if core_start_ms <= patch.start < core_end_ms and 0 <= patch.lane < keys
    ]
    if valid_core_patches:
        clipped_main: list[Note] = []
        for note in main:
            if (note.hold and note.start < core_start_ms
                    and note.end >= core_end_ms
                    and note.end - note.start >= 3000):
                clipped_end = max(note.start + _MIN_HOLD_MS, core_start_ms - _MIN_RELEASE_GAP_MS)
                if clipped_end < note.end and clipped_end > note.start:
                    clipped_main.append(replace(note, end=clipped_end, raw=""))
                    report["phantom_holds_clipped"] += 1
                    continue
            clipped_main.append(note)
        main = clipped_main
    additions: list[Note] = []
    for index, patch in enumerate(sorted(patches, key=lambda note: (note.start, note.lane, note.end))):
        if not core_start_ms <= patch.start < core_end_ms:
            report["outside_core"] += 1
            continue
        if patch.lane < 0 or patch.lane >= keys:
            report["invalid_lane"] += 1
            continue
        end = patch.end
        if end > core_end_ms:
            end = core_end_ms
            report["boundary_ln_clipped"] += 1
        if end < patch.start or (patch.hold and end - patch.start < _MIN_HOLD_MS):
            report["boundary_conflict"] += 1
            continue

        candidate = replace(
            patch,
            end=end,
            source="vocal_dropout_inpaint",
            raw="",
            id=f"vocal-dropout-{index}-{patch.id or patch.start}",
        )
        conflicts = not _same_lane_safe(
            main + additions,
            candidate,
            minimum_gap_ms=_MIN_RELEASE_GAP_MS,
        )
        if conflicts:
            report["same_lane_conflict"] += 1
            continue
        additions.append(candidate)

    merged, overlap_reassignments = _repair_same_lane_overlaps(
        main + additions, keys=keys,
    )
    report["inserted_objects"] = len(additions)
    report["overlap_conflicts_reassigned"] = overlap_reassignments
    return merged, report
