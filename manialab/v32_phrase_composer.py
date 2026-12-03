"""Phrase-level lane and long-note arranger for V32-generated mania charts."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import math

import numpy as np

from .domain import Note, validate


_STEM_NAMES = ("vocals", "drums", "bass", "other")


def _mono(samples, *, name: str) -> np.ndarray:
    if samples is None:
        return np.empty(0, dtype=np.float32)
    if hasattr(samples, "detach"):
        samples = samples.detach().cpu().numpy()
    audio = np.asarray(samples)
    if audio.ndim == 2:
        if audio.shape[0] <= 8 < audio.shape[1]:
            audio = audio.mean(axis=0)
        elif audio.shape[1] <= 8:
            audio = audio.mean(axis=1)
        else:
            raise ValueError(f"{name} 声部声道数无效")
    if audio.ndim != 1:
        raise ValueError(f"{name} 声部必须为 mono 或 stereo")
    if not audio.size:
        return np.empty(0, dtype=np.float32)
    audio = audio.astype(np.float32, copy=False)
    if not np.isfinite(audio).all():
        raise ValueError(f"{name} 声部包含 NaN 或 Inf")
    return np.ascontiguousarray(audio)


def _prepare_stems(stems, *, sample_rate: int) -> tuple[dict[str, np.ndarray], str]:
    if not isinstance(stems, dict):
        return {}, "chart_pattern_fallback"
    prepared = {}
    for name in _STEM_NAMES:
        if name in stems:
            prepared[name] = _mono(stems[name], name=name)
    if "piano" in stems:
        prepared["piano"] = _mono(stems["piano"], name="piano")
    lengths = {len(audio) for audio in prepared.values() if len(audio)}
    if len(lengths) > 1:
        return {}, "chart_pattern_fallback_invalid_stems"
    if not lengths:
        return {}, "chart_pattern_fallback_silent_stems"
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("声部采样率必须为正整数")
    source = "demucs_four_stem" if all(name in prepared for name in _STEM_NAMES) else "partial_stems"
    return prepared, source


def _window(audio: np.ndarray, sample_rate: int, time_ms: int, width_ms: int = 120):
    if not audio.size:
        return np.empty(0, dtype=np.float32)
    left = max(0, min(len(audio), int(time_ms * sample_rate / 1000)))
    right = max(left, min(len(audio), int((time_ms + width_ms) * sample_rate / 1000)))
    return audio[left:right]


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) if samples.size else 0.0


def _fundamental_frequency(samples: np.ndarray, sample_rate: int) -> float:
    if len(samples) < 128:
        return 0.0
    values = samples.astype(np.float64, copy=False)
    values = values - np.mean(values)
    if float(np.max(np.abs(values))) <= 1e-8:
        return 0.0
    size = 1 << int(math.ceil(math.log2(2 * len(values))))
    spectrum = np.fft.rfft(values, n=size)
    correlation = np.fft.irfft(spectrum * np.conjugate(spectrum), n=size)[:len(values)]
    min_lag = max(1, int(sample_rate / 1000))
    max_lag = min(len(values) - 1, int(sample_rate / 80))
    if max_lag <= min_lag:
        return 0.0
    lag = min(range(min_lag, max_lag + 1), key=lambda index: -correlation[index])
    return float(sample_rate / lag) if correlation[lag] > 0 else 0.0


def _band_rms(samples: np.ndarray, sample_rate: int, low: float, high: float) -> float:
    if len(samples) < 16:
        return 0.0
    values = samples.astype(np.float64, copy=False)
    spectrum = np.abs(np.fft.rfft(values * np.hanning(len(values))))
    frequencies = np.fft.rfftfreq(len(values), 1.0 / sample_rate)
    mask = (frequencies >= low) & (frequencies <= min(high, sample_rate / 2))
    if not mask.any():
        return 0.0
    return float(np.sqrt(np.sum(np.square(spectrum[mask])) / max(1, len(values) ** 2)))


def _spectral_centroid(samples: np.ndarray, sample_rate: int, low: float, high: float) -> float:
    if len(samples) < 32:
        return 0.0
    spectrum = np.abs(np.fft.rfft(samples.astype(np.float64, copy=False)))
    frequencies = np.fft.rfftfreq(len(samples), 1.0 / sample_rate)
    mask = (frequencies >= low) & (frequencies <= min(high, sample_rate / 2))
    weights = spectrum[mask]
    total = float(np.sum(weights))
    return float(np.dot(frequencies[mask], weights) / total) if total > 1e-12 else 0.0


def _onset_texture(stems: dict[str, np.ndarray], sample_rate: int, time_ms: int) -> dict:
    chunks = {name: _window(audio, sample_rate, time_ms) for name, audio in stems.items()}
    vocal = _rms(chunks.get("vocals", np.empty(0, dtype=np.float32)))
    piano_name = "piano" if "piano" in chunks else "other"
    piano_chunk = chunks.get(piano_name, np.empty(0, dtype=np.float32))
    piano = (_rms(piano_chunk) if "piano" in chunks
             else _band_rms(piano_chunk, sample_rate, 250, 5000))
    drums_chunk = chunks.get("drums", np.empty(0, dtype=np.float32))
    drum = _rms(drums_chunk)
    drum_low = _band_rms(drums_chunk, sample_rate, 35, 150)
    drum_mid = _band_rms(drums_chunk, sample_rate, 200, 4500)
    melody_frequency = _spectral_centroid(piano_chunk, sample_rate, 250, 5000)
    vocal_frequency = _fundamental_frequency(
        chunks.get("vocals", np.empty(0, dtype=np.float32)), sample_rate,
    )
    roles = []
    max_texture = max(vocal, piano, drum)
    if vocal > max_texture * 0.18 and vocal > 1e-7:
        roles.append("vocals")
    if piano > max_texture * 0.18 and piano > 1e-7:
        roles.append("piano_melody")
    if drum > max_texture * 0.18 and drum > 1e-7:
        if drum_low >= drum_mid * 0.8:
            roles.append("kick")
        if drum_mid >= drum_low * 0.8:
            roles.append("snare")
    if vocal <= 1e-7 and piano <= 1e-7 and drum <= 1e-7:
        identity = "piano_melody"
    elif drum > max(vocal, piano) * 1.12:
        identity = "kick" if drum_low >= drum_mid * 0.8 else "snare"
    elif vocal >= piano * 0.82 and vocal > 1e-7:
        identity = "vocals"
    else:
        identity = "piano_melody"
    if not roles:
        roles.append(identity)
    return {
        "identity": identity,
        "roles": tuple(roles),
        "vocals_rms": vocal,
        "piano_melody_rms": piano,
        "drums_rms": drum,
        "vocal_f0_hz": vocal_frequency,
        "piano_melody_hz": melody_frequency,
        "kick_energy": drum_low,
        "snare_energy": drum_mid,
    }


def _redlines(timing_points, *, bpm: float, offset_ms: float):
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


def _snap(time_ms: float, line: tuple[float, float, int], division: int) -> int:
    offset, beat_ms, _meter = line
    tick = beat_ms / division
    return int(round(offset + round((time_ms - offset) / tick) * tick))


def _sections(structure_report: dict, duration_ms: int):
    segments = structure_report.get("segments", []) if isinstance(structure_report, dict) else []
    result = []
    for segment in segments:
        try:
            start, end = float(segment["start_ms"]), float(segment["end_ms"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(start) and math.isfinite(end) and end > start:
            result.append((start, end))
    return result or [(0.0, float(duration_ms))]


def _section_end(time_ms: int, sections) -> float:
    for _start, end in sections:
        if _start <= time_ms < end:
            return end
    return sections[-1][1]


def _phrase_index(time_ms: int, redlines, sections=None) -> tuple[int, float, float]:
    _offset, beat_ms, _meter = _clock_at(time_ms, redlines)
    section_index = 0
    section_start = 0.0
    if sections:
        for index, (start, end) in enumerate(sections):
            if start <= time_ms < end:
                section_index, section_start = index, start
                break
    beat = max(0.0, (time_ms - section_start) / beat_ms)
    return section_index * 1_000_000 + int(beat // 8), beat % 8, beat_ms


def _release_targets(
    notes, *, mode: str, redlines, division: int, sections, preserve_holds: bool,
):
    attacks = defaultdict(list)
    for note in notes:
        attacks[note.start].append(note)
    tap_times = sorted(time for time, group in attacks.items() if any(not note.hold for note in group))
    attack_times = sorted(attacks)
    holds = [note for note in notes if note.hold]
    candidates_by_note = {}
    potential = Counter()
    nominal = {}
    for index, note in enumerate(holds):
        line = _clock_at(note.start, redlines)
        beat_ms = line[1]
        section_end = _section_end(note.start, sections)
        length_beats = 1.0
        proposed = _snap(note.start + length_beats * beat_ms, line, division)
        nominal[index] = proposed
        lower = note.start + max(beat_ms, beat_ms / division)
        upper = min(note.start + 2 * beat_ms, section_end)
        candidates = [time for time in attack_times if lower - 1 <= time <= upper + 1]
        candidates_by_note[index] = candidates
        for time in candidates:
            potential[time] += 1

    targets = {}
    for index, note in enumerate(holds):
        if preserve_holds:
            targets[id(note)] = note.end
            continue
        candidates = candidates_by_note[index]
        if not candidates:
            line = _clock_at(note.start, redlines)
            beat_ms = line[1]
            target = _snap(note.start + beat_ms * (1.5 if mode == "release_composer" else 2.0),
                           line, division)
        else:
            line = _clock_at(note.start, redlines)
            beat_ms = line[1]
            center = nominal[index]
            target = min(candidates, key=lambda time: (
                abs(time - center) - (0.04 * beat_ms if time in tap_times else 0.0),
                time,
            ))
        targets[id(note)] = max(note.start + 1, int(target))

    # Deliberately pair hold releases on a shared existing attack within each
    # eight-beat phrase. This creates coordinated release rows rather than
    # hoping independent per-note rounding happens to collide.
    phrase_holds = defaultdict(list)
    for index, note in enumerate(holds):
        phrase_index, _local, _beat_ms = _phrase_index(note.start, redlines, sections)
        phrase_holds[phrase_index].append(index)
    if preserve_holds:
        return targets, tap_times
    for indexes in phrase_holds.values():
        remaining = set(indexes)
        paired_at = Counter()
        while len(remaining) >= 2:
            eligible_by_time = defaultdict(list)
            for index in remaining:
                for time in candidates_by_note[index]:
                    eligible_by_time[time].append(index)
            choices = []
            max_pair_size = 3
            for time, eligible in eligible_by_time.items():
                if len(eligible) < 2 or paired_at[time] >= max_pair_size:
                    continue
                selected = sorted(eligible, key=lambda index: (
                    abs(time - nominal[index]), holds[index].start,
                ))[:max_pair_size]
                distance = sum(abs(time - nominal[index]) for index in selected)
                choices.append((
                    time in tap_times,
                    len(eligible),
                    -distance,
                    -time,
                    time,
                    selected,
                ))
            if not choices:
                break
            _is_tap, _coverage, _distance, _reverse_time, time, selected = max(choices)
            for index in selected:
                targets[id(holds[index])] = int(time)
                remaining.remove(index)
            paired_at[time] += len(selected)
        # The last unpaired LN keeps its independently chosen handover target.
    return targets, tap_times


def _hand_lanes(keys: int):
    mid = keys // 2
    return list(range(max(1, mid))), list(range(mid + (keys % 2), keys))


def _preferred_lane(note, texture, *, keys: int, phrase_index: int, local_beat: float,
                    rank: int, mode: str, frequency_range: tuple[float, float] | None) -> int:
    left, right = _hand_lanes(keys)
    mirror = phrase_index % 2 == 1
    if mirror:
        left, right = list(reversed(right)), list(reversed(left))
    identity = texture["identity"]
    if identity == "vocals":
        lanes = left
    elif identity == "piano_melody":
        lanes = right or left
    elif identity == "kick":
        lanes = [0, keys - 1, *left, *right]
    else:
        lanes = [keys // 2, *left, *right]
    # A 4+4 phrase uses a mirrored lane walk, while instruments retain their
    # alternating hand role across consecutive phrases.
    slot = int(round((local_beat % 8) * 2))
    walk = [0, 2, 4, 6, 5, 3, 1, 3]
    walk_index = slot % len(walk)
    if slot >= 8:
        walk_index = len(walk) - 1 - walk_index
    offset = walk[walk_index] % max(1, len(lanes))
    frequency = (
        texture.get("vocal_f0_hz", 0.0) if identity == "vocals"
        else texture.get("piano_melody_hz", 0.0)
    )
    if frequency_range and frequency > 0 and identity in ("vocals", "piano_melody"):
        low, high = frequency_range
        contour = (frequency - low) / max(high - low, 1.0)
        contour = min(1.0, max(0.0, contour))
        if mirror:
            contour = 1.0 - contour
        offset = int(round(contour * max(0, len(lanes) - 1)))
    return lanes[offset] if lanes else (slot + rank) % keys


def _lane_release_gap_safe(notes: list[Note], lane: int, *, redlines) -> bool:
    rows = sorted((note for note in notes if note.lane == lane),
                  key=lambda note: (note.start, note.end))
    for previous, following in zip(rows, rows[1:]):
        if previous.end > following.start:
            return False
        if not previous.hold:
            continue
        line = _clock_at(following.start, redlines)
        gap = max(round(line[1] / 4), 75)
        if previous.end + gap > following.start:
            return False
    return True


def _repair_release_handovers(notes, *, keys: int, redlines, division: int,
                              preserve_fln: bool, allow_shortening: bool = True):
    if preserve_fln:
        return notes, 0, 0
    released_by_lane = defaultdict(list)
    for index, note in enumerate(notes):
        if note.hold:
            released_by_lane[note.lane].append((note.end, index))
    repairs = 0
    shortened = 0
    from .anti_capsule import _pill_pairs

    for note_index in range(len(notes)):
        note = notes[note_index]
        current_pill_pairs = _pill_pairs(notes, keys)
        source_line = _clock_at(note.start, redlines)
        source_gap = max(round(source_line[1] / 4), 75)
        if any(end + source_gap > note.start
               for end, _hold_index in released_by_lane.get(note.lane, ())):
            for target_lane in sorted(range(keys), key=lambda lane: (
                2 * abs(lane - note.lane) + (lane == note.lane), lane,
            )):
                if target_lane == note.lane:
                    continue
                trial = list(notes)
                lane_rows = [(index, row) for index, row in enumerate(trial)
                             if row.lane == target_lane and index != note_index]
                if any(row.start == note.start for _index, row in lane_rows):
                    continue
                lane_clock = _clock_at(note.start, redlines)
                min_gap = max(round(lane_clock[1] / 4), 75)
                min_hold = max(round(lane_clock[1] / 4), 90)
                tick = lane_clock[1] / division
                grid_index = math.floor((note.start - lane_clock[0] - min_gap) / tick + 1e-9)
                safe_end = round(lane_clock[0] + grid_index * tick)
                while safe_end + min_gap > note.start:
                    grid_index -= 1
                    safe_end = round(lane_clock[0] + grid_index * tick)
                shortened_indexes = []
                unsafe = False
                for index, row in lane_rows:
                    if row.start < note.start and row.end + min_gap > note.start:
                        if not allow_shortening:
                            unsafe = True
                            break
                        if safe_end - row.start < min_hold:
                            unsafe = True
                            break
                        trial[index] = replace(row, end=safe_end, raw="")
                        shortened_indexes.append(index)
                    elif row.start == note.start:
                        unsafe = True
                        break
                if unsafe:
                    continue
                trial[note_index] = replace(note, lane=target_lane, raw="")
                if not validate(trial, keys)["valid"]:
                    continue
                if _pill_pairs(trial, keys) > current_pill_pairs:
                    continue
                notes = trial
                repairs += 1
                shortened += len(shortened_indexes)
                break
    return notes, repairs, shortened


def repair_release_handovers(
    notes, *, keys: int, bpm: float, offset_ms: float, timing_points=(),
    division: int = 12, preserve_fln: bool = False,
):
    """Restore alternate-lane release handovers after other layout passes."""
    redlines = _redlines(timing_points, bpm=bpm, offset_ms=offset_ms)
    repaired, moves, shortened = _repair_release_handovers(
        list(notes), keys=keys, redlines=redlines, division=division,
        preserve_fln=preserve_fln, allow_shortening=False,
    )
    release_alignments = 0
    if not preserve_fln:
        attacks = defaultdict(list)
        for note in repaired:
            attacks[note.start].append(note)
        holds = sorted((note for note in repaired if note.hold),
                       key=lambda note: (note.start, note.lane))
        for hold in holds:
            if any(other is not hold and other.start == hold.end for other in repaired):
                continue
            line = _clock_at(hold.start, redlines)
            min_hold = max(round(line[1] / 4), 90)
            current_gap = max(round(_clock_at(hold.end, redlines)[1] / 4), 75)
            low = hold.start + max(line[1], min_hold)
            high = hold.start + 2 * line[1]
            candidates = sorted(
                time for time, group in attacks.items()
                if low <= time <= high
                and any(other is not hold and other.lane != hold.lane for other in group)
            )
            for target in candidates:
                target_gap = max(round(_clock_at(target, redlines)[1] / 4), 75)
                lane_rows = [other for other in repaired
                             if other is not hold and other.lane == hold.lane]
                if any(other.start <= target < other.end for other in lane_rows):
                    continue
                next_starts = [other.start for other in lane_rows if other.start > hold.start]
                if next_starts and target + target_gap > min(next_starts):
                    continue
                if target_gap < current_gap and hold.end == target:
                    continue
                hold.end = target
                release_alignments += 1
                break
    return repaired, {
        "lane_handover_repairs": moves,
        "shortened_lns": shortened,
        "release_alignments": release_alignments,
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
    timing_points=(),
    structure_report=None,
    preserve_fln: bool = False,
) -> tuple[list[Note], dict]:
    """Rewrite lane roles and LN releases across musical phrases without moving attacks."""
    if mode not in ("ranked_composer", "release_composer", "v32_raw"):
        raise ValueError("pattern_composer_mode 无效")
    original = list(notes)
    if keys not in range(6, 11) or not original:
        raise ValueError("乐句编排需要 6–10K 的非空谱面")
    if mode == "v32_raw":
        return original, {
            "algorithm": "v32_phrase_composer_v1", "mode": mode,
            "status": "raw_passthrough", "objects_before": len(original),
            "objects_after": len(original), "lanes_reassigned": 0,
            "attacks_preserved": True, "playbook_phrases": {},
        }

    prepared_stems, audio_source = _prepare_stems(stems, sample_rate=sample_rate)
    redlines = _redlines(timing_points, bpm=bpm, offset_ms=offset_ms)
    duration_ms = max(note.end for note in original)
    section_map = _sections(structure_report or {}, duration_ms)
    release_targets, tap_times = _release_targets(
        original, mode=mode, redlines=redlines, division=division, sections=section_map,
        preserve_holds=preserve_fln,
    )
    features = {
        note.start: _onset_texture(prepared_stems, sample_rate, note.start)
        for note in original
    }
    phrase_frequencies = defaultdict(list)
    for time, feature in features.items():
        phrase_index, _local, _beat = _phrase_index(time, redlines, section_map)
        frequency = (
            feature["vocal_f0_hz"] if feature["identity"] == "vocals"
            else feature["piano_melody_hz"]
        )
        if frequency > 0 and feature["identity"] in ("vocals", "piano_melody"):
            phrase_frequencies[phrase_index].append(frequency)
    phrase_frequency_ranges = {
        phrase: (min(values), max(values)) for phrase, values in phrase_frequencies.items()
    }
    event_groups = defaultdict(list)
    for note in original:
        event_groups[note.start].append(note)
    busy_until = [-1] * keys
    lane_notes: list[Note] = []
    note_targets = {id(note): release_targets.get(id(note), note.end) for note in original}
    phrase_first_half_lanes = defaultdict(dict)
    moved = 0
    shortened_for_capacity = 0
    drum_accent_added = 0
    handover_lane_clears = 0
    capacity_downgrades = 0
    note_labels = Counter()
    active_lanes: list[list[int]] = [[] for _ in range(keys)]
    ordered_times = sorted(event_groups)

    for start in ordered_times:
        group = list(event_groups[start])
        for lane in range(keys):
            if busy_until[lane] <= start:
                active_lanes[lane].clear()
        texture = features[start]
        phrase_index, local_beat, _beat_ms = _phrase_index(start, redlines, section_map)
        phrase_slot = int(round(local_beat * 2)) % 16
        line = _clock_at(start, redlines)
        bar_beat = (start - line[0]) / line[1]
        beat_index = int(round(bar_beat))
        on_strong_beat = (
            abs(bar_beat - beat_index) <= 0.20
            and beat_index % line[2] in (0, 2)
        )
        if (on_strong_beat and any(role in texture["roles"] for role in ("kick", "snare"))
                and len(group) == 1 and not group[0].hold
                and keys in (7, 10)):
            base = group[0]
            group.append(replace(
                base,
                id=f"{base.id}:drum-accent:{start}",
                lane=(base.lane + (keys // 2)) % keys,
                end=base.start,
                strength=min(1.0, base.strength * 0.82),
                source="ranked_drum_accent",
                raw="",
            ))
            drum_accent_added += 1
        role = texture["identity"]
        for instrument_role in texture["roles"]:
            note_labels[instrument_role] += len(group)
        release_lanes = {
            note.lane for note in lane_notes if note.hold and note.end == start
        }
        indexed = list(enumerate(group))
        indexed.sort(key=lambda pair: (not pair[1].hold, -pair[1].strength, pair[0]))
        mirrored_targets = None
        if phrase_slot >= 8:
            first_half = phrase_first_half_lanes[phrase_index].get(phrase_slot - 8)
            if first_half and len(first_half) == len(indexed):
                mirrored_targets = [keys - 1 - lane for lane in first_half]
        occupied_now = set()
        assigned_lanes = []
        capacity_release_added = False
        for rank, (group_index, note) in enumerate(indexed):
            end = note_targets[id(note)] if note.hold else note.start
            if note.hold and end <= start:
                end = start
            note_texture = texture
            roles = set(texture["roles"])
            note_role = texture["identity"]
            if "vocals" in roles and "piano_melody" in roles:
                note_role = "vocals" if note.hold else "piano_melody"
            elif "piano_melody" in roles and note.hold:
                note_role = "piano_melody"
            if note_role != texture["identity"]:
                note_texture = {**texture, "identity": note_role}
            preferred = _preferred_lane(
                note, note_texture, keys=keys, phrase_index=phrase_index,
                local_beat=local_beat, rank=rank, mode=mode,
                frequency_range=phrase_frequency_ranges.get(phrase_index),
            )
            if mirrored_targets is not None:
                preferred = mirrored_targets[rank]
            available = [lane for lane in range(keys)
                         if busy_until[lane] <= start and lane not in occupied_now]
            while (not preserve_fln and available
                   and all(lane in release_lanes for lane in available)
                   and len(available) < keys):
                clearable = []
                line = _clock_at(start, redlines)
                min_gap = max(round(line[1] / 4), 75)
                min_hold = max(round(line[1] / 4), 90)
                tick = line[1] / division
                grid_index = math.floor((start - line[0] - min_gap) / tick + 1e-9)
                safe_end = round(line[0] + grid_index * tick)
                while safe_end + min_gap > start:
                    grid_index -= 1
                    safe_end = round(line[0] + grid_index * tick)
                for active_lane in range(keys):
                    if (active_lane in release_lanes or active_lane in occupied_now
                            or busy_until[active_lane] <= start):
                        continue
                    for active_index in active_lanes[active_lane]:
                        previous = lane_notes[active_index]
                        if (previous.hold and previous.end > start
                                and safe_end - previous.start >= min_hold):
                            clearable.append((previous.strength,
                                              previous.end - start,
                                              active_lane, active_index))
                if not clearable:
                    break
                _strength, _remaining, clear_lane, active_index = min(clearable)
                lane_notes[active_index].end = safe_end
                busy_until[clear_lane] = safe_end
                active_lanes[clear_lane].clear()
                shortened_for_capacity += 1
                handover_lane_clears += 1
                available = [lane for lane in range(keys)
                             if busy_until[lane] <= start and lane not in occupied_now]
            while (not available or (
                    available and all(lane in release_lanes for lane in available)
                    and len(available) < keys)):
                active = [(busy_until[lane], lane) for lane in range(keys)
                          if busy_until[lane] > start and lane not in occupied_now]
                if not active or preserve_fln:
                    break
                _old_end, released_lane = min(active)
                if not capacity_release_added:
                    # Under full lane pressure, make one active hold release
                    # on the current attack row, then move the new head to a
                    # different lane that has the required minimum gap.
                    release_index = next((index for index in active_lanes[released_lane]
                                          if lane_notes[index].hold
                                          and lane_notes[index].end > start), None)
                    if release_index is not None:
                        lane_notes[release_index].end = start
                        release_lanes.add(released_lane)
                        shortened_for_capacity += 1
                        capacity_release_added = True
                        busy_until[released_lane] = start
                        active_lanes[released_lane].clear()
                        available = [lane for lane in range(keys)
                                     if busy_until[lane] <= start and lane not in occupied_now]
                        continue
                line = _clock_at(start, redlines)
                min_gap = max(round(line[1] / 4), 75)
                min_hold = max(round(line[1] / 4), 90)
                tick = line[1] / division
                grid_index = math.floor((start - line[0] - min_gap) / tick + 1e-9)
                safe_end = round(line[0] + grid_index * tick)
                while safe_end + min_gap > start:
                    grid_index -= 1
                    safe_end = round(line[0] + grid_index * tick)
                for active_index in active_lanes[released_lane]:
                    previous = lane_notes[active_index]
                    if not previous.hold or previous.end <= start:
                        continue
                    if safe_end - previous.start >= min_hold:
                        previous.end = safe_end
                    else:
                        previous.end = previous.start
                        capacity_downgrades += 1
                    shortened_for_capacity += 1
                busy_until[released_lane] = safe_end
                active_lanes[released_lane].clear()
                available = [lane for lane in range(keys)
                             if busy_until[lane] <= start and lane not in occupied_now]
            if not available:
                available = [lane for lane in range(keys) if lane not in occupied_now]
            if not available and preserve_fln:
                assigned = replace(note, raw="")
                lane_notes.append(assigned)
                assigned_lanes.append(note.lane)
                continue
            if (mirrored_targets is not None and preferred in available
                    and preferred not in release_lanes):
                lane = preferred
            else:
                lane = min(available, key=lambda candidate: (
                    2.0 * abs(candidate - preferred)
                    + 0.12 * abs(candidate - max(0, min(keys - 1, note.lane)))
                    + (0.08 if candidate == note.lane else 0.0)
                    # A same-tick LN release is a protected lane: hand the next
                    # attack to another free key instead of trimming/retriggering.
                    + (100.0 if candidate in release_lanes else 0.0),
                    candidate,
                ))
            occupied_now.add(lane)
            assigned_lanes.append(lane)
            assigned = replace(
                note,
                lane=lane,
                end=end,
                raw="",
                instrument_id=note_role,
            )
            if lane != note.lane:
                moved += 1
            lane_notes.append(assigned)
            if assigned.hold:
                busy_until[lane] = assigned.end
                active_lanes[lane].append(len(lane_notes) - 1)
            else:
                busy_until[lane] = max(busy_until[lane], start)
        if phrase_slot < 8:
            phrase_first_half_lanes[phrase_index][phrase_slot] = assigned_lanes

    lane_notes.sort(key=lambda note: (note.start, note.lane, note.end))
    lane_notes, handover_repairs, handover_shortened = _repair_release_handovers(
        lane_notes, keys=keys, redlines=redlines, division=division,
        preserve_fln=preserve_fln,
    )
    shortened_for_capacity += handover_shortened
    micro_lns_to_taps = 0
    if not preserve_fln:
        for index, note in enumerate(lane_notes):
            if note.hold:
                beat_ms = _clock_at(note.start, redlines)[1]
                if note.end - note.start < 0.5 * beat_ms:
                    lane_notes[index] = replace(note, end=note.start, raw="")
                    micro_lns_to_taps += 1
    validation = validate(lane_notes, keys)
    if not validation["valid"]:
        # Preserve the upstream layout as a final local fallback; it is safer
        # than publishing a phrase rewrite that introduced a same-lane clash.
        lane_notes = [replace(note, raw="") for note in original]
        fallback_validation = validate(lane_notes, keys)
        if not fallback_validation["valid"]:
            raise ValueError("Ranked 乐句编排输入/输出存在轨道冲突")
        moved = 0
        status = "safe_layout_fallback"
    else:
        status = "applied"

    phrase_count = len({
        _phrase_index(time, redlines, section_map)[0] for time in ordered_times
    })
    phrase_roles = defaultdict(set)
    phrase_pattern = defaultdict(lambda: defaultdict(list))
    phrase_notes = defaultdict(list)
    for time in ordered_times:
        phrase, _local, _beat = _phrase_index(time, redlines, section_map)
        phrase_roles[phrase].update(features[time]["roles"])
    for note in lane_notes:
        phrase, local_beat, _beat = _phrase_index(note.start, redlines, section_map)
        slot = int(round(local_beat * 2)) % 16
        phrase_pattern[phrase][slot].append(note.lane)
        phrase_notes[phrase].append(note)
    mirrored_slots = 0
    compared_slots = 0
    skipped_rhythm_mismatch = 0
    phrase_mirror_counts = {}
    for phrase, slots in phrase_pattern.items():
        matches = 0
        comparisons = 0
        for slot in range(8):
            if slot not in slots or slot + 8 not in slots:
                continue
            if len(slots[slot]) != len(slots[slot + 8]):
                skipped_rhythm_mismatch += 1
                continue
            comparisons += 1
            mirror_lanes = sorted(keys - 1 - lane for lane in slots[slot])
            if mirror_lanes == sorted(slots[slot + 8]):
                matches += 1
        mirrored_slots += matches
        compared_slots += comparisons
        if comparisons:
            phrase_mirror_counts[phrase] = matches / comparisons
    anchor_phrases = 0
    staggered_phrases = 0
    for group in phrase_notes.values():
        holds_by_start = defaultdict(list)
        for note in group:
            if note.hold:
                holds_by_start[note.start].append(note)
        has_anchor = False
        has_staggered_pair = False
        for start, simultaneous_holds in holds_by_start.items():
            if len(simultaneous_holds) >= 2:
                lengths = [note.end - note.start for note in simultaneous_holds]
                if max(lengths) - min(lengths) >= 0.5 * _clock_at(start, redlines)[1]:
                    has_staggered_pair = True
            if len(simultaneous_holds) >= 1:
                start_notes = [note for note in group if note.start == start]
                lanes = {note.lane for note in start_notes}
                symmetric_anchor = any(
                    keys - 1 - lane in lanes for lane in lanes
                ) if keys % 2 == 0 else any(
                    abs((keys - 1) / 2 - lane) <= 1 for lane in lanes
                )
                if symmetric_anchor and any(
                    note.start != start and not note.hold for note in group
                ):
                    has_anchor = True
        anchor_phrases += bool(has_anchor)
        staggered_phrases += bool(has_staggered_pair)
    attacks_by_time = defaultdict(set)
    for note in lane_notes:
        attacks_by_time[note.start].add(note.lane)
    handover_phrases = sum(
        1 for group in phrase_notes.values()
        if any(
            note.hold and any(lane != note.lane for lane in attacks_by_time.get(note.end, ()))
            for note in group
        )
    )
    phrase_pitch_lanes = defaultdict(dict)
    for note in lane_notes:
        feature = features.get(note.start, {})
        if "vocals" in feature.get("roles", ()):
            frequency = feature.get("vocal_f0_hz", 0.0)
        elif "piano_melody" in feature.get("roles", ()):
            frequency = feature.get("piano_melody_hz", 0.0)
        else:
            continue
        if frequency > 0:
            phrase, _local, _beat = _phrase_index(note.start, redlines, section_map)
            phrase_pitch_lanes[phrase][note.start] = (frequency, note.lane)
    pitch_stair_phrases = 0
    for rows in phrase_pitch_lanes.values():
        ordered = [rows[key] for key in sorted(rows)]
        if len(ordered) < 4:
            continue
        lane_steps = [right[1] - left[1] for left, right in zip(ordered, ordered[1:])]
        pitch_steps = [right[0] - left[0] for left, right in zip(ordered, ordered[1:])]
        valid = [abs(lane) <= 2 and abs(pitch) > 1 for lane, pitch in zip(lane_steps, pitch_steps)]
        if sum(valid) >= 3 and len(set(lane for _frequency, lane in ordered)) >= 3:
            pitch_stair_phrases += 1
    dual_role_phrases = sum(
        1 for roles in phrase_roles.values()
        if "vocals" in roles and "piano_melody" in roles
    )
    report = {
        "algorithm": "v32_phrase_composer_v1",
        "mode": mode,
        "status": status,
        "audio_source": audio_source,
        "preserved_fln": preserve_fln,
        "objects_before": len(original),
        "objects_after": len(lane_notes),
        "attacks_preserved": not (Counter(note.start for note in original)
                                   - Counter(note.start for note in lane_notes)),
        "lanes_reassigned": moved,
        "added_drum_accent_notes": drum_accent_added,
        "shortened_for_capacity": shortened_for_capacity,
        "handover_lane_clears": handover_lane_clears,
        "capacity_downgrades": capacity_downgrades,
        "micro_lns_to_taps": micro_lns_to_taps,
        "release_handover_repairs": handover_repairs,
        "phrase_count": phrase_count,
        "dual_role_phrases": dual_role_phrases,
        "instrument_event_counts": dict(note_labels),
        "tap_release_target_count": len(set(tap_times)),
        "playbook_phrases": {
            "hand_role_split_and_swap": dual_role_phrases,
            "anchor_ln_and_groove": anchor_phrases,
            "staggered_release_handover": staggered_phrases + handover_phrases,
            "pitch_guided_stairs": pitch_stair_phrases,
            "drum_accent_and_mirror": sum(
                1 for phrase, group in phrase_notes.items()
                if any(note.source == "ranked_drum_accent" for note in group)
                and phrase in phrase_mirror_counts
                and phrase_mirror_counts[phrase] > 0
            ),
        },
        "mrep4": {
            "mirrored_slots": mirrored_slots,
            "compared_slots": compared_slots,
            "skipped_rhythm_mismatch": skipped_rhythm_mismatch,
            "reuse_pct": round(100 * mirrored_slots / max(1, compared_slots), 1),
            "phrases_compared": len(phrase_mirror_counts),
        },
        "final_validation": {
            "valid": validation["valid"],
            "same_lane_overlaps": validation["issue_count"],
            "objects": validation["notes"],
            "ln": validation["ln"],
        },
    }
    return lane_notes, report


def measure_release_metrics(notes, *, bpm: float, timing_points=(), offset_ms: float = 0.0):
    redlines = _redlines(timing_points, bpm=bpm, offset_ms=offset_ms)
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
    for time, lanes in notes_at.items():
        chords[len(lanes)] += 1
    tap_on_release = sum(
        1 for note in holds
        if any(lane != note.lane for lane in taps_at.get(note.end, ()))
    )
    sync_release = sum(1 for note in holds if holds_at[note.end] >= 2)
    lengths = [(note.end - note.start) / max(_clock_at(note.start, redlines)[1], 1)
               for note in holds]
    count = max(1, len(holds))
    return {
        "hold_count": len(holds),
        "tap_on_rel_pct": round(100 * tap_on_release / count, 1),
        "tap_on_rel_count": tap_on_release,
        "sync_rel_pct": round(100 * sync_release / count, 1),
        "sync_rel_count": sync_release,
        "ln_ge_1beat_pct": round(100 * sum(length >= 1.0 for length in lengths) / count, 1),
        "ln_0_25beat_pct": round(100 * sum(0.2 <= length <= 0.3 for length in lengths) / count, 1),
        "chord_distribution": {
            "single": sum(amount for size, amount in chords.items() if size == 1),
            "double": sum(amount for size, amount in chords.items() if size == 2),
            "triple_plus": sum(amount for size, amount in chords.items() if size >= 3),
        },
    }
