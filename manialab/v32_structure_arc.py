"""Beat-aligned Ranked section maps and idempotent osu! Kiai timing points."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


_STEM_NAMES = ("vocals", "drums", "bass", "other")
_TEXTURE_NAMES = ("vocals", "piano_melody", "kick", "snare")
_ROLE_NAMES = ("intro", "verse", "pre_chorus", "chorus", "interlude", "outro")
_KIAI_ON = ("-100", "4", "2", "0", "100", "0", "1")
_KIAI_OFF = ("-100", "4", "2", "0", "100", "0", "0")


@dataclass(frozen=True)
class _RedLine:
    offset_ms: float
    beat_ms: float
    meter: int


def _audio_mono(samples: Any, *, name: str) -> np.ndarray:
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
            raise ValueError(f"{name} 声道数无效")
    if audio.ndim != 1:
        raise ValueError(f"{name} 必须为 mono 或 stereo 音频数组")
    if not audio.size:
        return np.empty(0, dtype=np.float32)
    if np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        scale = float(max(abs(info.min), info.max))
        audio = audio.astype(np.float32) / scale
    else:
        audio = audio.astype(np.float32, copy=False)
    if not np.isfinite(audio).all():
        raise ValueError(f"{name} 包含 NaN 或 Inf")
    return np.ascontiguousarray(audio)


def _clock_points(timing_points, *, bpm, offset_ms, meter) -> list[_RedLine]:
    points: dict[float, _RedLine] = {}
    for line in timing_points or ():
        if not isinstance(line, str):
            continue
        fields = line.split(",")
        if len(fields) < 7 or fields[6].strip() != "1":
            continue
        try:
            offset = float(fields[0])
            beat_ms = float(fields[1])
            beats_per_bar = int(fields[2])
        except (IndexError, ValueError):
            continue
        if (math.isfinite(offset) and math.isfinite(beat_ms) and beat_ms > 0
                and beats_per_bar > 0):
            points[offset] = _RedLine(offset, beat_ms, beats_per_bar)
    if points:
        return [points[offset] for offset in sorted(points)]

    try:
        bpm_value = float(bpm)
        offset_value = float(offset_ms)
        meter_value = int(meter)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("缺少有效紅線且 BPM / Offset / Meter 備援值無效") from error
    if (not math.isfinite(bpm_value) or not 10 <= bpm_value <= 1000
            or not math.isfinite(offset_value) or meter_value <= 0):
        raise ValueError("BPM / Offset / Meter 超出有效範圍")
    return [_RedLine(offset_value, 60_000.0 / bpm_value, meter_value)]


def _valid_stems(stems, *, sample_rate: int) -> tuple[dict[str, np.ndarray], str] | None:
    if not isinstance(stems, dict) or any(name not in stems for name in _STEM_NAMES):
        return None
    try:
        decoded = {name: _audio_mono(stems[name], name=f"Demucs {name}") for name in _STEM_NAMES}
        if "piano" in stems:
            decoded["piano"] = _audio_mono(stems["piano"], name="Demucs piano")
    except (TypeError, ValueError):
        return None
    lengths = {len(audio) for audio in decoded.values()}
    if not lengths or len(lengths) != 1 or next(iter(lengths), 0) == 0:
        return None
    return decoded, "demucs_four_stem"


def _make_windows(
    redlines: list[_RedLine],
    *,
    duration_ms: float,
    bars_per_window: int,
) -> list[dict]:
    windows: list[dict] = []
    global_bar = 0
    for index, line in enumerate(redlines):
        span_end = min(duration_ms, redlines[index + 1].offset_ms
                        if index + 1 < len(redlines) else duration_ms)
        span_start = max(0.0, line.offset_ms)
        if span_end <= span_start:
            continue
        bar_ms = line.beat_ms * line.meter
        first_bar_index = max(0, math.ceil(
            (span_start - line.offset_ms) / bar_ms - 1e-10,
        ))
        first_boundary = line.offset_ms + first_bar_index * bar_ms
        if first_boundary < span_start - 0.01:
            first_bar_index += 1
            first_boundary += bar_ms
        cursor = first_boundary
        bar_index = first_bar_index
        while cursor < span_end - 0.01:
            remaining_bars = max(0.0, (span_end - cursor) / bar_ms)
            bars = min(float(bars_per_window), remaining_bars)
            if bars <= 1e-8:
                break
            end_ms = min(span_end, cursor + bars * bar_ms)
            windows.append({
                "start_ms": cursor,
                "end_ms": end_ms,
                "duration_ms": end_ms - cursor,
                "bars": bars,
                "bar_ms": bar_ms,
                "beat_ms": line.beat_ms,
                "meter": line.meter,
                "redline_index": index,
                "start_bar": global_bar + bar_index - first_bar_index,
                "end_bar": global_bar + bar_index - first_bar_index + bars,
                "partial_clock_span": bars < bars_per_window,
            })
            cursor = end_ms
            bar_index += int(bars) if float(bars).is_integer() else math.ceil(bars)
        global_bar += max(0, math.ceil((span_end - first_boundary) / bar_ms - 1e-10))
    return windows


def _window_rms(audio: np.ndarray, sample_rate: int, start_ms: float, end_ms: float) -> float:
    left = max(0, min(len(audio), int(math.floor(start_ms * sample_rate / 1000))))
    right = max(left, min(len(audio), int(math.ceil(end_ms * sample_rate / 1000))))
    chunk = audio[left:right]
    if not chunk.size:
        return 0.0
    return float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))


def _window_band_rms(
    audio: np.ndarray,
    sample_rate: int,
    start_ms: float,
    end_ms: float,
    low_hz: float,
    high_hz: float,
) -> float:
    left = max(0, min(len(audio), int(math.floor(start_ms * sample_rate / 1000))))
    right = max(left, min(len(audio), int(math.ceil(end_ms * sample_rate / 1000))))
    chunk = audio[left:right]
    if not chunk.size:
        return 0.0
    spectrum = np.fft.rfft(chunk.astype(np.float64, copy=False))
    frequencies = np.fft.rfftfreq(len(chunk), 1.0 / sample_rate)
    mask = (frequencies >= low_hz) & (frequencies <= min(high_hz, sample_rate / 2))
    if not mask.any():
        return 0.0
    return float(np.sqrt(np.sum(np.square(np.abs(spectrum[mask]))) / (len(chunk) ** 2)))


def _texture_vector(window: dict) -> np.ndarray:
    feature = window["features"]
    return np.asarray([feature.get(f"{name}_rms", 0.0) for name in _TEXTURE_NAMES],
                      dtype=np.float64)


def _texture_novelty(windows: list[dict]) -> np.ndarray:
    if len(windows) < 2:
        return np.empty(0, dtype=np.float64)
    matrix = np.stack([_texture_vector(window) for window in windows])
    scales = np.percentile(matrix, 80, axis=0)
    scales = np.maximum(scales, np.maximum(matrix.max(axis=0) * 0.03, 1e-8))
    levels = np.log1p(matrix / scales)
    totals = matrix.sum(axis=1, keepdims=True)
    shares = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 1e-10)
    level_change = np.mean(np.abs(np.diff(levels, axis=0)), axis=1)
    share_change = np.mean(np.abs(np.diff(shares, axis=0)), axis=1)
    return 0.72 * level_change + 0.28 * share_change


def _macro_boundaries(windows: list[dict]) -> list[int]:
    """Return window indexes for texture-driven, bar-aligned large sections."""
    if len(windows) < 2:
        return []
    novelty = _texture_novelty(windows)
    if not novelty.size or float(novelty.max(initial=0.0)) <= 1e-7:
        return []
    total_bars = max(0.0, windows[-1]["end_bar"] - windows[0]["start_bar"])
    min_bars = 8.0 if total_bars >= 24 else max(2.0, min(8.0, total_bars / 3.0))
    max_boundaries = min(10, max(0, int(total_bars // min_bars) - 1))
    if max_boundaries <= 0:
        return []
    positive = novelty[novelty > 1e-7]
    median = float(np.median(positive)) if positive.size else 0.0
    cutoff = max(0.005, median * 0.1, float(novelty.max()) * 0.03)
    candidates = []
    for edge, value in enumerate(novelty, start=1):
        left = novelty[edge - 2] if edge > 1 else -math.inf
        right = novelty[edge] if edge < len(novelty) else -math.inf
        local_peak = value >= left and value >= right
        strong_change = value >= float(novelty.max()) * 0.75
        if value < cutoff or not (local_peak or strong_change):
            continue
        boundary_bar = windows[edge]["start_bar"]
        if (boundary_bar - windows[0]["start_bar"] >= min_bars
                and windows[-1]["end_bar"] - boundary_bar >= min_bars):
            candidates.append((float(value), edge, boundary_bar))
    candidates.sort(reverse=True)
    chosen: list[tuple[float, int, float]] = []
    for candidate in candidates:
        if any(abs(candidate[2] - row[2]) + 1e-8 < min_bars for row in chosen):
            continue
        chosen.append(candidate)
        if len(chosen) >= max_boundaries:
            break
    return sorted(row[1] for row in chosen)


def _merge_macro_windows(windows: list[dict], boundary_indexes: list[int]) -> list[dict]:
    edges = [0, *boundary_indexes, len(windows)]
    macros = []
    for left, right in zip(edges, edges[1:]):
        group = windows[left:right]
        if not group:
            continue
        feature_names = set().union(*(row["features"] for row in group))
        features = {
            name: round(float(np.mean([row["features"].get(name, 0.0) for row in group])), 7)
            for name in feature_names
        }
        vector = np.mean(np.stack([row["feature_vector"] for row in group]), axis=0)
        macros.append({
            "start_ms": group[0]["start_ms"],
            "end_ms": group[-1]["end_ms"],
            "duration_ms": group[-1]["end_ms"] - group[0]["start_ms"],
            "bars": round(group[-1]["end_bar"] - group[0]["start_bar"], 4),
            "start_bar": group[0]["start_bar"],
            "end_bar": group[-1]["end_bar"],
            "window_count": len(group),
            "start_redline_index": group[0]["redline_index"],
            "end_redline_index": group[-1]["redline_index"],
            "meter": group[0]["meter"],
            "features": features,
            "feature_vector": vector,
        })
    _classify_windows(macros)
    return macros


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = left.astype(np.float64, copy=False)
    b = right.astype(np.float64, copy=False)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 and nb <= 1e-12:
        return 1.0
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _classify_windows(windows: list[dict]) -> None:
    if not windows:
        return
    energies = np.asarray([row["features"]["total_rms"] for row in windows], dtype=np.float64)
    active = energies[energies > max(1e-8, float(energies.max(initial=0.0)) * 0.002)]
    if active.size:
        q30, q50, q60, q80 = np.percentile(active, [30, 50, 60, 80])
    else:
        q30 = q50 = q60 = q80 = 0.0
    high_floor = max(1e-5, q50 * 1.05)
    low_ceiling = max(1e-5, q60 * 0.62)
    high_candidates = [
        index for index, energy in enumerate(energies)
        if energy >= max(q80, high_floor) and energy > low_ceiling
    ]
    high_set = set(high_candidates)
    chorus_set: set[int] = set()
    for index in high_candidates:
        feature = windows[index]["features"]
        stems_total = sum(feature.get(f"{name}_rms", 0.0) for name in _STEM_NAMES)
        vocal_share = feature.get("vocals_rms", 0.0) / max(stems_total, 1e-8)
        drum_share = feature.get("drums_rms", 0.0) / max(stems_total, 1e-8)
        if (vocal_share >= 0.16 or drum_share >= 0.22 or energy_ge(energies[index], q80)):
            chorus_set.add(index)
    if not chorus_set and high_candidates:
        chorus_set.add(max(high_candidates, key=lambda index: (energies[index], -index)))

    roles = []
    for index, row in enumerate(windows):
        feature = row["features"]
        energy = feature["total_rms"]
        prev_energy = energies[index - 1] if index else energy
        next_energy = energies[index + 1] if index + 1 < len(energies) else energy
        stems_total = sum(feature.get(f"{name}_rms", 0.0) for name in _STEM_NAMES)
        vocal_share = feature.get("vocals_rms", 0.0) / max(stems_total, 1e-8)
        if len(windows) == 1:
            role = "verse" if energy > 1e-5 else "interlude"
            confidence = 0.35
            evidence = ["single_window_low_confidence"]
        elif index == 0 and energy <= low_ceiling:
            role, confidence, evidence = "intro", 0.72, ["first_section", "low_relative_energy"]
        elif index == len(windows) - 1 and energy <= low_ceiling:
            role, confidence, evidence = "outro", 0.78, ["last_section", "low_relative_energy"]
        elif index in chorus_set:
            role = "chorus"
            confidence = min(0.96, 0.58 + 0.30 * (
                max(0.0, energy - q50) / max(q80 - q50, 1e-8)
            ))
            evidence = ["high_relative_energy"]
            if vocal_share >= 0.16:
                evidence.append("vocal_presence")
            if feature.get("drums_rms", 0.0) >= 0.22 * max(stems_total, 1e-8):
                evidence.append("drum_presence")
        elif (next_energy > energy * 1.12 and energy >= q50
              and index + 1 in chorus_set):
            role, confidence, evidence = "pre_chorus", 0.68, ["energy_rise", "followed_by_chorus"]
        elif energy <= low_ceiling and vocal_share < 0.18:
            role, confidence, evidence = "interlude", 0.63, ["low_energy", "low_vocal_share"]
        else:
            role, confidence, evidence = "verse", 0.58, ["baseline_energy"]
            if prev_energy < energy * 0.8:
                evidence.append("energy_recovery")
        row["role"] = role
        row["confidence"] = round(max(0.0, min(1.0, confidence)), 3)
        row["evidence"] = evidence
        roles.append(role)


def energy_ge(value: float, threshold: float) -> bool:
    return value >= max(1e-5, threshold)


def _motif_links(windows: list[dict], *, threshold: float = 0.965) -> list[dict]:
    links = []
    used_targets: set[int] = set()
    for target_index, target in enumerate(windows):
        if target["role"] not in {"chorus", "verse"}:
            continue
        best = None
        for source_index in range(target_index):
            source = windows[source_index]
            if source["role"] != target["role"]:
                continue
            if abs(source["bars"] - target["bars"]) > 1e-8:
                continue
            similarity = _cosine(source["feature_vector"], target["feature_vector"])
            if similarity >= threshold and (best is None or similarity > best[0]):
                best = (similarity, source_index)
        if best is None or target_index in used_targets:
            continue
        similarity, source_index = best
        used_targets.add(target_index)
        links.append({
            "source_segment": source_index,
            "target_segment": target_index,
            "source_start_ms": round(windows[source_index]["start_ms"], 3),
            "target_start_ms": round(target["start_ms"], 3),
            "duration_ms": round(min(
                windows[source_index]["duration_ms"], target["duration_ms"],
            ), 3),
            "role": target["role"],
            "similarity": round(similarity, 5),
            "safe_for_chart_shape_review": True,
        })
    return links


def analyze_structure_arc(
    stems=None,
    *,
    mixed_audio=None,
    sample_rate: int,
    timing_points=(),
    bpm: float | None = None,
    offset_ms: float = 0.0,
    meter: int = 4,
    duration_ms: int | None = None,
    bars_per_window: int = 4,
    motif_similarity_threshold: float = 0.965,
) -> dict:
    """Describe large texture-change sections using stems or mix RMS.

    The function never edits TimingPoints. Meter/period changes restart the bar
    phase at each authored red line so all boundaries remain on the source map's
    original clock. Four-bar windows sample texture novelty; only separated
    high-novelty changes become reported macro-section boundaries.
    """
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("sample_rate 必须为正整数")
    if type(bars_per_window) is not int or bars_per_window not in range(4, 9):
        raise ValueError("bars_per_window 必须为 4–8 小节")
    if (not math.isfinite(float(motif_similarity_threshold))
            or not 0.0 <= motif_similarity_threshold <= 1.0):
        raise ValueError("motif_similarity_threshold 必须在 0–1 之间")

    mix = _audio_mono(mixed_audio, name="混音")
    prepared_stems = _valid_stems(stems, sample_rate=sample_rate)
    if prepared_stems is not None:
        stem_map, source = prepared_stems
        sample_count = len(next(iter(stem_map.values())))
    elif mix.size:
        stem_map = None
        source = "mixed_audio_rms_fallback"
        sample_count = len(mix)
    else:
        raise ValueError("至少需要完整四声部或混音音频")
    if mix.size and sample_count != len(mix) and stem_map is not None:
        # A mismatched mix cannot safely be combined with the stem clock. The
        # four stems remain authoritative and their common span is used.
        mix = np.empty(0, dtype=np.float32)
    measured_duration = sample_count * 1000.0 / sample_rate
    if duration_ms is None:
        duration = measured_duration
    else:
        if type(duration_ms) is not int or duration_ms <= 0:
            raise ValueError("duration_ms 必须为正整数")
        duration = min(float(duration_ms), measured_duration)
    if duration <= 0:
        raise ValueError("音频时长无效")
    redlines = _clock_points(
        timing_points,
        bpm=120.0 if bpm is None else bpm,
        offset_ms=offset_ms,
        meter=meter,
    )
    windows = _make_windows(
        redlines, duration_ms=duration, bars_per_window=bars_per_window,
    )
    for window in windows:
        if stem_map is not None:
            values = {
                name: _window_rms(stem_map[name], sample_rate,
                                  window["start_ms"], window["end_ms"])
                for name in _STEM_NAMES
            }
            total = math.sqrt(sum(value * value for value in values.values()))
            if "piano" in stem_map:
                piano_melody = _window_rms(
                    stem_map["piano"], sample_rate,
                    window["start_ms"], window["end_ms"],
                )
            else:
                piano_melody = _window_band_rms(
                    stem_map["other"], sample_rate,
                    window["start_ms"], window["end_ms"], 250.0, 5000.0,
                )
                if piano_melody <= 1e-8:
                    piano_melody = values["other"]
            kick = _window_band_rms(
                stem_map["drums"], sample_rate,
                window["start_ms"], window["end_ms"], 30.0, 150.0,
            )
            snare = _window_band_rms(
                stem_map["drums"], sample_rate,
                window["start_ms"], window["end_ms"], 200.0, 4500.0,
            )
            if kick <= 1e-8:
                kick = values["drums"] * 0.5
            if snare <= 1e-8:
                snare = values["drums"] * 0.5
            texture = {
                "vocals": values["vocals"],
                "piano_melody": piano_melody,
                "kick": kick,
                "snare": snare,
            }
            vector = np.asarray([texture[name] for name in _TEXTURE_NAMES], dtype=np.float64)
        else:
            mix_rms = _window_rms(mix, sample_rate,
                                   window["start_ms"], window["end_ms"])
            total = mix_rms
            values = {"mix_rms": mix_rms, "vocals_rms": 0.0, "drums_rms": 0.0}
            texture = {"vocals": 0.0, "piano_melody": mix_rms, "kick": 0.0, "snare": 0.0}
            vector = np.asarray([texture[name] for name in _TEXTURE_NAMES], dtype=np.float64)
        window["features"] = {**{
            (name if name.endswith("_rms") else f"{name}_rms"): round(value, 7)
            for name, value in values.items()
        }, **{
            f"{name}_rms": round(value, 7) for name, value in texture.items()
        },
                              "total_rms": round(total, 7)}
        window["feature_vector"] = vector

    _classify_windows(windows)
    kiai_windows = [
        {key: window[key] for key in ("start_ms", "end_ms", "role")}
        for window in windows
    ]
    boundary_indexes = _macro_boundaries(windows)
    macro_windows = _merge_macro_windows(windows, boundary_indexes)
    report_windows = []
    for window in macro_windows:
        row = {key: value for key, value in window.items()
               if key not in {"feature_vector"}}
        report_windows.append(row)
    # Repeated-section candidates are only advisory. The route may send the
    # high-confidence pair to v32_motifs, which still applies its onset/column
    # collision safety gates before making any chart change.
    links = _motif_links(macro_windows, threshold=motif_similarity_threshold)
    return {
        "algorithm": "ranked_structure_arc_v2_texture_change_points",
        "audio_source": source,
        "sample_rate": sample_rate,
        "duration_ms": round(duration, 3),
        "bars_per_window": bars_per_window,
        "redline_count": len(redlines),
        "redlines": [
            {"offset_ms": point.offset_ms, "beat_ms": point.beat_ms,
             "meter": point.meter}
            for point in redlines
        ],
        "segments": report_windows,
        "kiai_segments": kiai_windows,
        "texture_change_boundaries": [round(macro_windows[index]["start_ms"], 3)
                                       for index in range(1, len(macro_windows))],
        "motif_links": links,
        "classification_roles": list(_ROLE_NAMES),
        "timing_modified": False,
    }


def _is_generated_kiai_marker(line: str) -> bool:
    fields = line.split(",")
    if len(fields) < 8:
        return False
    try:
        beat_length = float(fields[1])
        uninherited = int(fields[6].strip())
        effect = int(fields[7].strip())
    except (ValueError, IndexError):
        return False
    if (not math.isclose(beat_length, -100.0, abs_tol=1e-9)
            or uninherited != 0 or fields[2:6] != list(_KIAI_ON[1:5])):
        return False
    return effect in (0, 1)


def _kiai_bar_lines(redlines, time_ms: float, *, start: bool) -> int:
    active = None
    for row in redlines:
        try:
            offset = float(row["offset_ms"])
            beat_ms = float(row["beat_ms"])
            meter = int(row["meter"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if (math.isfinite(offset) and math.isfinite(beat_ms) and beat_ms > 0
                and meter > 0):
            if active is None or offset <= time_ms:
                active = (offset, beat_ms * meter)
            if offset > time_ms:
                break
    if active is None:
        raise ValueError("Kiai 小节对齐缺少有效红线")
    offset, bar_ms = active
    bar_index = ((time_ms - offset) / bar_ms)
    index = math.ceil(bar_index - 1e-9) if start else math.floor(bar_index + 1e-9)
    return round(offset + index * bar_ms)


def _bars_between(redlines, start_ms: float, end_ms: float) -> float | None:
    if end_ms <= start_ms:
        return 0.0
    clocks = []
    for row in redlines:
        try:
            offset = float(row["offset_ms"])
            bar_ms = float(row["beat_ms"]) * int(row["meter"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(offset) and math.isfinite(bar_ms) and bar_ms > 0:
            clocks.append((offset, bar_ms))
    clocks.sort()
    if not clocks:
        return None
    bars = 0.0
    cursor = start_ms
    while cursor < end_ms - 1e-8:
        active = None
        next_offset = end_ms
        for offset, bar_ms in clocks:
            if offset <= cursor:
                active = (offset, bar_ms)
            elif offset < next_offset:
                next_offset = offset
        if active is None:
            active = clocks[0]
        stop = min(end_ms, next_offset)
        if stop <= cursor:
            stop = end_ms
        bars += (stop - cursor) / active[1]
        cursor = stop
    return bars


def add_kiai_timing_points(timing_points, structure_report, *, enabled: bool = True) -> tuple[list[str], dict]:
    """Add standard Kiai inherited points at chorus boundaries, idempotently.

    Existing red line records are copied verbatim and returned in their
    original relative order. Previously generated canonical Kiai markers are
    replaced; unrelated inherited points are retained. The result is sorted by
    timestamp for osu! export, with authored red lines before generated points
    at an identical timestamp.
    """
    original = list(timing_points or ())
    if any(not isinstance(line, str) for line in original):
        raise ValueError("TimingPoints 必须由字符串组成")
    if type(enabled) is not bool:
        raise ValueError("auto_kiai 必须为布尔值")
    if not isinstance(structure_report, dict):
        raise ValueError("段落结构报告无效")
    if not enabled:
        return list(original), {
            "enabled": False, "kiai_segments": 0, "inserted_points": 0,
            "preserved_redlines": sum(
                len(line.split(",")) >= 7 and line.split(",")[6].strip() == "1"
                for line in original
            ),
        }

    clean = [line for line in original if not _is_generated_kiai_marker(line)]
    intervals = []
    redlines = structure_report.get("redlines", [])
    if not isinstance(redlines, list):
        raise ValueError("段落结构报告的 redlines 必须为列表")
    skipped_unaligned = 0
    segments = structure_report.get("kiai_segments", structure_report.get("segments"))
    if not isinstance(segments, list):
        raise ValueError("段落结构报告缺少 segments 列表")
    for segment in segments:
        if not isinstance(segment, dict) or segment.get("role") != "chorus":
            continue
        try:
            start = float(segment["start_ms"])
            end = float(segment["end_ms"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("副歌区间无效") from error
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            continue
        if redlines:
            try:
                start = float(_kiai_bar_lines(redlines, start, start=True))
                end = float(_kiai_bar_lines(redlines, end, start=False))
            except ValueError:
                skipped_unaligned += 1
                continue
            if end <= start:
                skipped_unaligned += 1
                continue
        intervals.append((start, end))
    intervals.sort()
    merged: list[list[float]] = []
    bridged_gaps = []
    for start, end in intervals:
        gap_bars = _bars_between(redlines, merged[-1][1], start) if merged else None
        if merged and (start <= merged[-1][1] + 0.01
                       or (gap_bars is not None and gap_bars <= 4.0 + 1e-8)):
            if gap_bars is not None and start > merged[-1][1] + 0.01:
                bridged_gaps.append(round(gap_bars, 4))
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    inserted = []
    for start, end in merged:
        inserted.append(f"{round(start)},{','.join(_KIAI_ON)}")
        inserted.append(f"{round(end)},{','.join(_KIAI_OFF)}")

    def sort_key(item):
        index, line = item
        try:
            offset = float(line.split(",", 1)[0])
        except (ValueError, IndexError):
            return (math.inf, 2, index)
        fields = line.split(",")
        is_red = len(fields) >= 7 and fields[6].strip() == "1"
        return (offset, 0 if is_red else 1, index)

    combined = clean + inserted
    combined = [line for _index, line in sorted(enumerate(combined), key=sort_key)]
    redline_count = sum(
        len(line.split(",")) >= 7 and line.split(",")[6].strip() == "1"
        for line in combined
    )
    return combined, {
        "enabled": True,
        "kiai_segments": len(merged),
        "inserted_points": len(inserted),
        "preserved_redlines": redline_count,
        "skipped_unaligned_segments": skipped_unaligned,
        "bridged_short_gaps": len(bridged_gaps),
        "bridged_gap_bars": bridged_gaps,
        "intervals": [
            {"start_ms": round(start, 3), "end_ms": round(end, 3)}
            for start, end in merged
        ],
    }
