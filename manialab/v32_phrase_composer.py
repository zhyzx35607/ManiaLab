"""Conservative V32 chart handling and surgical LN release handovers."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import math

import numpy as np

from .domain import Note, validate


_HAND_LANES = {
    6: (tuple(range(0, 3)), tuple(range(3, 6))),
    7: (tuple(range(0, 3)), tuple(range(4, 7))),
    8: (tuple(range(0, 4)), tuple(range(4, 8)),),
    9: (tuple(range(0, 4)), tuple(range(5, 9))),
    10: (tuple(range(0, 5)), tuple(range(5, 10))),
}


def _redlines(timing_points, *, bpm: float, offset_ms: float):
    if (isinstance(bpm, bool) or not isinstance(bpm, (int, float))
            or not math.isfinite(bpm) or bpm <= 0):
        raise ValueError("BPM 必须为有限正数")
    if (isinstance(offset_ms, bool)
            or not isinstance(offset_ms, (int, float))
            or not math.isfinite(offset_ms)):
        raise ValueError("offset_ms 必须为有限数值")
    result = []
    for line in timing_points or ():
        fields = line.split(",") if isinstance(line, str) else []
        if len(fields) < 7 or fields[6].strip() != "1":
            continue
        try:
            offset, beat, meter = float(fields[0]), float(fields[1]), int(fields[2])
        except (ValueError, IndexError):
            continue
        if math.isfinite(offset) and math.isfinite(beat) and beat > 0 and meter > 0:
            result.append((offset, beat, meter))
    if not result:
        result.append((float(offset_ms), 60_000.0 / float(bpm), 4))
    return sorted(result)


def _clock_at(time_ms: int, redlines):
    selected = redlines[0]
    for row in redlines:
        if row[0] > time_ms:
            break
        selected = row
    return selected


def _minimum_gap(time_ms: int, redlines) -> int:
    return max(round(_clock_at(time_ms, redlines)[1] / 4), 75)


def _lane_rows(notes, lane: int):
    return sorted((note for note in notes if note.lane == lane),
                  key=lambda note: (note.start, note.end))


def _lane_release_gap_safe(notes, lane: int, *, redlines) -> bool:
    rows = _lane_rows(notes, lane)
    for previous, following in zip(rows, rows[1:]):
        if previous.end > following.start:
            return False
        if previous.hold and previous.end + _minimum_gap(following.start, redlines) > following.start:
            return False
    return True


def _hand_counts(notes, keys: int) -> tuple[int, int]:
    left, right = _HAND_LANES[keys]
    return (
        sum(note.lane in left for note in notes),
        sum(note.lane in right for note in notes),
    )


def _hand_move_safe(before, after, keys: int) -> bool:
    old_left, old_right = _hand_counts(before, keys)
    new_left, new_right = _hand_counts(after, keys)
    old_diff = abs(old_left - old_right)
    new_diff = abs(new_left - new_right)
    new_ratio = new_diff / max(1, new_left + new_right)
    return new_diff <= old_diff or new_ratio <= 0.08


def _lane_jack_counts(notes, lane: int) -> tuple[int, int]:
    ordered = sorted({note.start for note in notes if note.lane == lane})
    fast_jacks = sum(right - left <= 250
                     for left, right in zip(ordered, ordered[1:]))
    triple_plus_jacks = sum(
        ordered[index + 2] - ordered[index] <= 500
        for index in range(max(0, len(ordered) - 2))
        if ordered[index + 1] - ordered[index] <= 250
        and ordered[index + 2] - ordered[index + 1] <= 250
    )
    return fast_jacks, triple_plus_jacks


def _jack_counts(notes) -> tuple[int, int]:
    fast_jacks = 0
    triple_plus_jacks = 0
    for lane in {note.lane for note in notes}:
        lane_fast, lane_triple = _lane_jack_counts(notes, lane)
        fast_jacks += lane_fast
        triple_plus_jacks += lane_triple
    return fast_jacks, triple_plus_jacks


def _surgical_health(before, after, keys: int) -> dict:
    before_jacks = _jack_counts(before)
    after_jacks = _jack_counts(after)
    before_hands = _hand_counts(before, keys)
    after_hands = _hand_counts(after, keys)
    return {
        "fast_jacks_250ms_before": before_jacks[0],
        "fast_jacks_250ms_after": after_jacks[0],
        "triple_plus_jacks_before": before_jacks[1],
        "triple_plus_jacks_after": after_jacks[1],
        "left_notes_before": before_hands[0],
        "right_notes_before": before_hands[1],
        "left_notes_after": after_hands[0],
        "right_notes_after": after_hands[1],
        "hand_imbalance_pct_before": round(
            abs(before_hands[0] - before_hands[1])
            / max(1, sum(before_hands)) * 100, 1,
        ),
        "hand_imbalance_pct_after": round(
            abs(after_hands[0] - after_hands[1])
            / max(1, sum(after_hands)) * 100, 1,
        ),
    }


def _jack_guard_safe(notes, index: int, *, redlines) -> bool:
    note = notes[index]
    rows = _lane_rows(notes, note.lane)
    position = next((i for i, row in enumerate(rows) if row is note), None)
    if position is None:
        return False
    minimum = max(251.0, _clock_at(note.start, redlines)[1] * 0.6)
    previous = rows[position - 1] if position else None
    following = rows[position + 1] if position + 1 < len(rows) else None
    if previous is not None and note.start - previous.start < minimum:
        return False
    if following is not None and following.start - note.start < minimum:
        return False
    return True


def _requires_handover(notes, note: Note, *, redlines) -> bool:
    gap = _minimum_gap(note.start, redlines)
    return any(
        hold is not note and hold.lane == note.lane and hold.hold
        and hold.start < note.start
        and hold.end + gap > note.start
        for hold in notes
    )


def count_unresolved_release_collisions(
    notes, *, bpm: float, offset_ms: float, timing_points=(),
) -> int:
    """Count LN release-gap violations without changing chart lanes or timing."""
    redlines = _redlines(timing_points, bpm=bpm, offset_ms=offset_ms)
    items = list(notes)
    return sum(
        _requires_handover(items, note, redlines=redlines)
        for note in items
    )


def _ln_bucket(length_beats: float) -> int:
    return 0 if length_beats < 1.0 else 1 if length_beats <= 2.0 else 2


def _audio_sources(audio, stems, *, sample_rate: int, audio_offset_ms: float):
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("sample_rate 必须为正整数")
    if (isinstance(audio_offset_ms, bool)
            or not isinstance(audio_offset_ms, (int, float))
            or not math.isfinite(audio_offset_ms)):
        raise ValueError("audio_offset_ms 必须为有限数值")

    arrays = []
    if audio is not None:
        arrays.append(audio)
    if stems is not None:
        if not isinstance(stems, dict):
            raise ValueError("stems 必须为声部名称到采样数组的映射")
        arrays.extend(samples for samples in stems.values() if samples is not None)

    sources = []
    for samples in arrays:
        if hasattr(samples, "detach"):
            samples = samples.detach().cpu().numpy()
        try:
            values = np.asarray(samples)
        except (TypeError, ValueError) as exc:
            raise ValueError("音频采样格式无效") from exc
        if not values.size:
            continue
        if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
            raise ValueError("音频采样必须为实数")
        if not np.isfinite(values).all():
            raise ValueError("音频采样包含 NaN 或 Inf")
        if np.issubdtype(values.dtype, np.integer):
            info = np.iinfo(values.dtype)
            values = values.astype(np.float64) / max(abs(info.min), info.max)
        else:
            values = values.astype(np.float64, copy=False)
        if values.ndim == 2:
            rows, columns = values.shape
            if rows <= 8 < columns:
                values = np.sqrt(np.mean(np.square(values), axis=0))
            elif columns <= 8 < rows:
                values = np.sqrt(np.mean(np.square(values), axis=1))
            else:
                raise ValueError("音频采样必须为 mono 或小通道数立体声")
        elif values.ndim != 1:
            raise ValueError("音频采样必须为一维 mono 或二维声道数组")
        peak = float(np.max(np.abs(values)))
        if peak > 0:
            sources.append((values, peak))
    return sources, float(audio_offset_ms)


def _audio_active_at(sources, time_ms: int, *, sample_rate: int,
                     audio_offset_ms: float) -> bool:
    if not sources:
        return False
    sample_time_ms = time_ms - audio_offset_ms
    if sample_time_ms < 0:
        return False
    start = max(0, round((sample_time_ms - 50) * sample_rate / 1000))
    end = round((sample_time_ms + 50) * sample_rate / 1000)
    for samples, peak in sources:
        end_index = min(len(samples), end)
        if start >= len(samples) or end_index <= start:
            continue
        window = samples[start:end_index]
        rms = float(np.sqrt(np.mean(np.square(window, dtype=np.float64))))
        if rms >= max(1e-5, peak * 0.01):
            return True
    return False


def _align_release_tails(
    notes, *, keys: int, redlines, audio=None, stems=None,
    sample_rate: int = 22050, audio_offset_ms: float = 0.0,
) -> tuple[list[Note], int]:
    """Nudge releases only toward audible cross-lane attacks within 1/8 beat."""
    sources, audio_offset_ms = _audio_sources(
        audio, stems, sample_rate=sample_rate, audio_offset_ms=audio_offset_ms,
    )
    if not sources:
        return list(notes), 0

    result = list(notes)
    aligned = 0
    for index, note in enumerate(tuple(result)):
        if not note.hold:
            continue
        beat_ms = _clock_at(note.start, redlines)[1]
        tolerance = beat_ms / 8
        old_length = note.end - note.start
        old_bucket = _ln_bucket(old_length / beat_ms)
        candidates = sorted(
            {other.start for other in result
             if other.lane != note.lane
             and abs(other.start - note.end) <= tolerance},
            key=lambda time: (abs(time - note.end), time),
        )
        for target in candidates:
            if target <= note.start or abs(target - note.end) < 1:
                continue
            if not _audio_active_at(
                sources, target, sample_rate=sample_rate,
                audio_offset_ms=audio_offset_ms,
            ):
                continue
            new_length = target - note.start
            minimum_hold_ms = max(90, round(beat_ms / 4))
            if new_length < minimum_hold_ms:
                continue
            if _ln_bucket(new_length / beat_ms) != old_bucket:
                continue
            candidate = replace(note, end=int(target), raw="")
            trial = list(result)
            trial[index] = candidate
            if not validate(trial, keys)["valid"]:
                continue
            if not _lane_release_gap_safe(trial, note.lane, redlines=redlines):
                continue
            result = trial
            aligned += 1
            break
    return result, aligned


def _repair_release_handovers(
    notes, *, keys: int, redlines, division: int = 12,
    preserve_fln: bool = False, allow_shortening: bool = False,
    anti_capsule_mode: str = "off",
    align_releases: bool = False,
    audio=None, stems=None, sample_rate: int = 22050,
    audio_offset_ms: float = 0.0,
):
    """Move only an attack that directly collides with an LN release.

    ``preserve_fln`` and ``allow_shortening`` remain accepted for callers using
    the historical API. Collision repairs never change an attack or LN tail.
    Optional release alignment is handled separately after collision repairs.
    """
    del allow_shortening, division
    if anti_capsule_mode not in ("off", "moderate", "strong"):
        raise ValueError("减胶囊模式必须为 off、moderate 或 strong")
    result = list(notes)
    validation = validate(result, keys)

    from .anti_capsule import _pill_pairs

    repairs = 0
    for index in sorted(range(len(result)), key=lambda i: (result[i].start, i)):
        note = result[index]
        if not _requires_handover(result, note, redlines=redlines):
            continue

        old_pills = _pill_pairs(result, keys)
        candidates = sorted(
            (lane for lane in range(keys) if lane != note.lane),
            key=lambda lane: (abs(lane - note.lane), lane),
        )
        for target_lane in candidates:
            candidate = list(result)
            candidate[index] = replace(note, lane=target_lane, raw="")
            target_notes = [row for row in candidate if row.lane == target_lane]
            if any(row is not candidate[index] and row.start == note.start
                   for row in target_notes):
                continue
            candidate_validation = validate(candidate, keys)
            if validation["valid"]:
                if not candidate_validation["valid"]:
                    continue
            elif candidate_validation["issue_count"] >= validation["issue_count"]:
                continue
            if not _lane_release_gap_safe(candidate, target_lane, redlines=redlines):
                continue
            if not _jack_guard_safe(candidate, index, redlines=redlines):
                continue
            old_lane_jacks = _lane_jack_counts(result, note.lane)
            old_target_jacks = _lane_jack_counts(result, target_lane)
            new_lane_jacks = _lane_jack_counts(candidate, note.lane)
            new_target_jacks = _lane_jack_counts(candidate, target_lane)
            if any(after > before for before, after in zip(
                (old_lane_jacks[0] + old_target_jacks[0],
                 old_lane_jacks[1] + old_target_jacks[1]),
                (new_lane_jacks[0] + new_target_jacks[0],
                 new_lane_jacks[1] + new_target_jacks[1]),
            )):
                continue
            if not _hand_move_safe(result, candidate, keys):
                continue
            if (anti_capsule_mode != "off"
                    and _pill_pairs(candidate, keys) > old_pills):
                continue
            result = candidate
            validation = candidate_validation
            repairs += 1
            break
    aligned = 0
    if align_releases and not preserve_fln:
        result, aligned = _align_release_tails(
            result, keys=keys, redlines=redlines, audio=audio, stems=stems,
            sample_rate=sample_rate, audio_offset_ms=audio_offset_ms,
        )
    return result, repairs, 0, aligned, []


def repair_release_handovers(
    notes, *, keys: int, bpm: float, offset_ms: float, timing_points=(),
    division: int = 12, preserve_fln: bool = False,
    anti_capsule_mode: str = "off",
    align_releases: bool = False,
    audio=None, stems=None, sample_rate: int = 22050,
    audio_offset_ms: float = 0.0,
):
    """Surgically move colliding attacks while preserving every LN endpoint."""
    redlines = _redlines(timing_points, bpm=bpm, offset_ms=offset_ms)
    original = list(notes)
    repaired, moves, shortened, aligned, timing_repairs = _repair_release_handovers(
        original, keys=keys, redlines=redlines, division=division,
        preserve_fln=preserve_fln, allow_shortening=False,
        anti_capsule_mode=anti_capsule_mode,
        align_releases=align_releases,
        audio=audio, stems=stems, sample_rate=sample_rate,
        audio_offset_ms=audio_offset_ms,
    )
    unresolved = sum(
        _requires_handover(repaired, note, redlines=redlines)
        for note in repaired
    )
    return repaired, {
        "lane_handover_repairs": moves,
        "shortened_lns": shortened,
        "release_alignments": aligned,
        "timing_handover_repairs": len(timing_repairs),
        "timing_handover_details": timing_repairs,
        "unresolved_ln_collisions": unresolved,
        "surgical_health": _surgical_health(original, repaired, keys),
    }


def _base_report(notes, *, keys: int, mode: str, status: str,
                 handover_report: dict | None = None):
    validation = validate(notes, keys)
    handover_report = handover_report or {
        "lane_handover_repairs": 0,
        "shortened_lns": 0,
        "release_alignments": 0,
        "timing_handover_repairs": 0,
        "timing_handover_details": [],
        "unresolved_ln_collisions": 0,
    }
    moves = handover_report["lane_handover_repairs"]
    timing_moves = handover_report.get("timing_handover_repairs", 0)
    return {
        "algorithm": "v32_surgical_handover_v1",
        "mode": mode,
        "status": status,
        "objects_before": len(notes),
        "objects_after": len(notes),
        "attacks_preserved": True,
        "lanes_reassigned": moves,
        "added_drum_accent_notes": 0,
        "shortened_for_capacity": 0,
        "handover_lane_clears": 0,
        "capacity_downgrades": 0,
        "micro_lns_to_taps": 0,
        "release_handover_repairs": moves + timing_moves,
        "release_handover": dict(handover_report),
        "timing_handover_repairs": timing_moves,
        "timing_handover_details": handover_report.get("timing_handover_details", []),
        "phrase_count": 0,
        "instrument_event_counts": {},
        "playbook_phrases": {},
        "final_validation": {
            "valid": validation["valid"],
            "same_lane_overlaps": validation["issue_count"],
            "objects": validation["notes"],
            "ln": validation["ln"],
        },
    }


def compose_ranked_phrases(
    notes,
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    division: int,
    mode: str,
    stems=None,
    sample_rate: int = 22050,
    audio=None,
    audio_offset_ms: float = 0.0,
    timing_points=(),
    structure_report=None,
    preserve_fln: bool = False,
    anti_capsule_mode: str = "off",
    target_ln_ratio: float | None = None,
    analysis: dict | None = None,
) -> tuple[list[Note], dict]:
    """Preserve V32/Torosu layout; perform surgical LN collision handovers or sculptural refinement."""
    if mode not in (
        "ranked_composer",
        "release_composer",
        "sculptural_composer",
        "sculptural_legato",
        "sculptural_peak",
        "tourney_release",
        "v32_raw",
    ):
        raise ValueError("pattern_composer_mode 无效")
    original = list(notes)
    if keys not in range(6, 11) or not original:
        raise ValueError("乐句编排需要 6–10K 的非空谱面")
    if mode == "v32_raw":
        report = _base_report(
            original, keys=keys, mode=mode, status="raw_passthrough",
        )
        report["surgical_health"] = _surgical_health(original, original, keys)
        return original, report

    if mode in ("sculptural_legato", "sculptural_peak", "tourney_release"):
        from .sculptural_composer import rearrange_v32_notes_sculptural

        style = (
            "tourney_release" if mode == "tourney_release"
            else ("legato_release" if mode == "sculptural_legato" else "ranked_peak")
        )
        composed, sculpt_report = rearrange_v32_notes_sculptural(
            original,
            keys=keys,
            bpm=bpm,
            offset_ms=offset_ms,
            division=division,
            style=style,
            timing_points=timing_points,
            structure_report=structure_report,
            preserve_fln=preserve_fln,
            target_ln_ratio=target_ln_ratio,
            analysis=analysis,
            audio_shift_ms=audio_offset_ms,
        )
        report = _base_report(
            composed, keys=keys, mode=mode,
            status="applied",
            handover_report=sculpt_report["release_handover"],
        )
        report["sculptural"] = sculpt_report
        report["objects_before"] = len(original)
        report["surgical_health"] = _surgical_health(original, composed, keys)
        return composed, report

    redlines = _redlines(timing_points, bpm=bpm, offset_ms=offset_ms)
    composed, moves, shortened, aligned, timing_repairs = _repair_release_handovers(
        original, keys=keys, redlines=redlines, division=division,
        preserve_fln=preserve_fln, anti_capsule_mode=anti_capsule_mode,
        align_releases=mode in ("release_composer", "sculptural_composer"),
        audio=audio, stems=stems, sample_rate=sample_rate,
        audio_offset_ms=audio_offset_ms,
    )
    sculpt_report = None
    if mode == "sculptural_composer":
        from .sculptural_composer import sculpt_v32_chart

        composed, sculpt_report = sculpt_v32_chart(
            composed,
            keys=keys,
            bpm=bpm,
            offset_ms=offset_ms,
            division=division,
            structure_report=structure_report,
            stems=stems,
            audio=audio,
            sample_rate=sample_rate,
            timing_points=timing_points,
            preserve_fln=preserve_fln,
        )
        moves += sculpt_report.get("minijack_repairs", 0)
        aligned += sculpt_report.get("legato_extensions", 0)

    handover_report = {
        "lane_handover_repairs": moves,
        "shortened_lns": shortened,
        "release_alignments": aligned,
        "timing_handover_repairs": len(timing_repairs),
        "timing_handover_details": timing_repairs,
        "unresolved_ln_collisions": sum(
            _requires_handover(composed, note, redlines=redlines)
            for note in composed
        ),
    }
    report = _base_report(
        composed, keys=keys, mode=mode,
        status="applied" if (moves or aligned) else "surgical_passthrough",
        handover_report=handover_report,
    )
    if sculpt_report is not None:
        report["sculptural"] = sculpt_report
    report["objects_before"] = len(original)
    report["surgical_health"] = _surgical_health(original, composed, keys)
    return composed, report


def measure_release_metrics(
    notes, *, bpm: float, timing_points=(), offset_ms: float = 0.0,
    keys: int | None = None,
):
    """Audit hand balance, rapid jacks, and actual V32 LN duration buckets."""
    redlines = _redlines(timing_points, bpm=bpm, offset_ms=offset_ms)
    notes = list(notes)
    holds = [note for note in notes if note.hold]
    taps_at = defaultdict(set)
    holds_at = Counter()
    chords = Counter()
    notes_at = defaultdict(set)
    for note in notes:
        notes_at[note.start].add(note.lane)
        if note.hold:
            holds_at[note.end] += 1
        else:
            taps_at[note.start].add(note.lane)
    for lanes in notes_at.values():
        chords[len(lanes)] += 1

    tap_on_release = sum(
        1 for note in holds
        if any(lane != note.lane for lane in taps_at.get(note.end, ()))
    )
    sync_release = sum(1 for note in holds if holds_at[note.end] >= 2)
    lengths = [(note.end - note.start) / max(_clock_at(note.start, redlines)[1], 1)
               for note in holds]
    buckets = {
        "lt_1_beat": sum(length < 1.0 for length in lengths),
        "1_to_2_beats": sum(1.0 <= length <= 2.0 for length in lengths),
        "gt_2_beats": sum(length > 2.0 for length in lengths),
    }
    hold_count = len(holds)
    if keys is None:
        keys = max(6, min(10, max([note.lane for note in notes], default=5) + 1))
    if type(keys) is not int or keys not in range(6, 11):
        raise ValueError("手均衡审计需要 6–10K 键数")
    left_lanes, right_lanes = _HAND_LANES[keys]
    left_notes = sum(note.lane in left_lanes for note in notes)
    right_notes = sum(note.lane in right_lanes for note in notes)
    hand_total = left_notes + right_notes
    hand_imbalance = abs(left_notes - right_notes) / max(1, hand_total) * 100

    fast_jacks, triple_plus_jacks = _jack_counts(notes)

    count = max(1, hold_count)
    return {
        "hold_count": hold_count,
        "tap_on_rel_pct": round(100 * tap_on_release / count, 1),
        "tap_on_rel_count": tap_on_release,
        "sync_rel_pct": round(100 * sync_release / count, 1),
        "sync_rel_count": sync_release,
        "ln_ge_1beat_pct": round(100 * sum(length >= 1.0 for length in lengths) / count, 1),
        "ln_0_25beat_pct": round(100 * sum(0.2 <= length <= 0.3 for length in lengths) / count, 1),
        "ln_duration_distribution": {
            key: {"count": value, "pct": round(100 * value / count, 1)}
            for key, value in buckets.items()
        },
        "fast_jacks_250ms": fast_jacks,
        "triple_plus_jacks": triple_plus_jacks,
        "left_notes": left_notes,
        "right_notes": right_notes,
        "hand_imbalance_pct": round(hand_imbalance, 1),
        "lane_counts": [sum(note.lane == lane for note in notes)
                        for lane in range(keys)],
        "chord_distribution": {
            "single": sum(amount for size, amount in chords.items() if size == 1),
            "double": sum(amount for size, amount in chords.items() if size == 2),
            "triple_plus": sum(amount for size, amount in chords.items() if size >= 3),
        },
    }
