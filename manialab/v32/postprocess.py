"""Post-inference audio energy, collision repair, motif links, and handover helpers."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import math
from pathlib import Path

import numpy as np

from ..arrange import assign_lanes
from ..domain import Note, export_osu, parse_osu, validate
from ..mania_schema import PATTERN_COMPOSER_MODES, sculptural_rearrange_style
from ..stems import PROFILES
from ..torosu_bridge import TorosuBridgeError


def _routes_module():
    from .. import v32_routes
    return v32_routes


def detect_leak_radar_bookmarks(
    samples: np.ndarray,
    sample_rate: int,
    notes,
    *,
    minimum_gap_ms: int = 350,
) -> dict:
    """Find sustained elevated audio energy inside long chart gaps."""
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.ndim != 1 or sample_rate <= 0 or not np.isfinite(audio).all():
        raise ValueError("漏音雷达音频输入无效")
    if type(minimum_gap_ms) is not int or minimum_gap_ms < 350:
        raise ValueError("漏音雷达空白区间不得短于 350ms")
    window = max(1, round(sample_rate * 0.05))
    hop = max(1, round(sample_rate * 0.025))
    if not len(audio):
        return {"bookmarks": [], "threshold_rms": 0.0, "examined_gaps": 0}
    starts = np.arange(0, len(audio), hop, dtype=np.int64)
    ends = np.minimum(len(audio), starts + window)
    prefix = np.concatenate(([0.0], np.cumsum(np.square(audio, dtype=np.float64))))
    envelope = np.sqrt(
        np.maximum(0.0, (prefix[ends] - prefix[starts]) / np.maximum(1, ends - starts))
    )
    peak = float(np.percentile(envelope, 95)) if len(envelope) else 0.0
    threshold = max(1e-5, peak * 0.28)
    end_ms = round(len(audio) * 1000 / sample_rate)
    boundaries = sorted(
        (max(0, int(note.start)), min(end_ms, int(note.end)))
        for note in notes
        if 0 <= int(note.start) < end_ms
    )
    merged = []
    for start, end in boundaries:
        if merged and start <= merged[-1][1] + 30:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    gaps = []
    cursor = 0
    for start, end in merged:
        if start - cursor >= minimum_gap_ms:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if end_ms - cursor >= minimum_gap_ms:
        gaps.append((cursor, end_ms))

    bookmarks = []
    for gap_start, gap_end in gaps:
        first = max(0, int(np.searchsorted(starts, round(gap_start * sample_rate / 1000), side="left")))
        last = min(len(starts), int(np.searchsorted(starts, round(gap_end * sample_rate / 1000), side="left")))
        active = envelope[first:last] >= threshold
        if not active.any():
            continue
        indices = np.flatnonzero(active)
        run_start = indices[0]
        prior = indices[0]
        runs = []
        for index in indices[1:]:
            if index != prior + 1:
                runs.append((run_start, prior))
                run_start = index
            prior = index
        runs.append((run_start, prior))
        for left, right in runs:
            first_sample = first + int(left)
            last_sample = first + int(right)
            active_start = max(gap_start, round(starts[first_sample] * 1000 / sample_rate))
            active_end = min(gap_end, round(ends[last_sample] * 1000 / sample_rate))
            if active_end - active_start >= minimum_gap_ms:
                point = (active_start + active_end) // 2
                if not bookmarks or point - bookmarks[-1] >= 500:
                    bookmarks.append(point)
    return {
        "bookmarks": bookmarks,
        "threshold_rms": threshold,
        "examined_gaps": len(gaps),
    }


def _separation_energy(separator, audio_path, work_path, source_sha256, progress, cancelled):
    if not separator.status().get("available"):
        raise ValueError("V32 的分轨 LN 校验需要可用的六声部分离组件")
    Path(work_path).mkdir(parents=True, exist_ok=True)
    stem_directory, report = separator.separate(
        audio_path,
        work_path,
        progress=progress,
        cancelled=cancelled,
        include_beats=False,
    )
    if report.get("audio_sha256") != source_sha256:
        raise ValueError("六声部分离结果与当前输入音频身份不一致")
    voices = PROFILES["six"]["voices"]
    arrays = []
    for voice in voices:
        path = Path(stem_directory) / f"{voice}.npy"
        if not path.is_file():
            raise ValueError(f"六声部分离结果缺少 {voice} 声部")
        samples = np.load(path, allow_pickle=False)
        if samples.ndim != 1 or not np.isfinite(samples).all():
            raise ValueError(f"{voice} 声部能量数据无效")
        arrays.append(samples.astype(np.float32, copy=False))
    length = min(map(len, arrays), default=0)
    if length <= 0:
        raise ValueError("六声部分离没有有效采样")
    energy = np.zeros(length, dtype=np.float32)
    for samples in arrays:
        energy += np.square(samples[:length], dtype=np.float32)
    np.sqrt(energy, out=energy)
    return energy, report


def _mixed_audio_rms(samples: np.ndarray, *, sample_rate: int = 22050) -> np.ndarray:
    """Build a bounded acoustic envelope for lightweight portable profiles."""
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError("混音 RMS 输入无效")
    window = max(1, round(sample_rate * 0.04))
    padded_length = ((audio.size + window - 1) // window) * window
    padded = np.pad(audio, (0, padded_length - audio.size))
    frames = padded.reshape(-1, window)
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float32), axis=1))
    return np.repeat(rms, window)[:audio.size].astype(np.float32, copy=False)


def _repair_native_collisions(
    osu_text: str,
    keys: int,
    *,
    key_layout: str | None = None,
    force_reassign: bool = False,
    cancelled=lambda: False,
) -> tuple[str, dict]:
    if cancelled():
        raise InterruptedError("已取消，原有候选已保留")
    parsed = parse_osu(osu_text)
    before = validate(parsed["notes"], keys)
    if before["valid"] and not force_reassign:
        return osu_text, {
            "reassigned": False,
            "objects_before": len(parsed["notes"]),
            "objects_after": len(parsed["notes"]),
            "issues_before": [],
        }
    source_objects = Counter(
        tuple(field.strip() for field in note.raw.split(",")[1:])
        for note in parsed["notes"]
    )
    notes = assign_lanes(
        parsed["notes"],
        {
            "keys": keys,
            "key_layout": key_layout or DEFAULT_KEY_LAYOUTS[keys],
            "layout_engine": "beam",
        },
        timing_points=parsed["timing"],
        cancelled=cancelled,
    )
    if cancelled():
        raise InterruptedError("已取消，原有候选已保留")
    output = export_osu(
        notes,
        keys,
        None,
        original=osu_text,
        version=parsed["metadata"].get("Version", "V32 native"),
    )
    result = parse_osu(output)
    after = validate(result["notes"], keys)
    output_objects = Counter(
        tuple(field.strip() for field in note.raw.split(",")[1:])
        for note in result["notes"]
    )
    if not after["valid"] or output_objects != source_objects:
        raise ValueError(
            "native 冲突重排未保留全部物件字段："
            + (after["issues"][0] if after["issues"] else "物件数量/字段发生变化")
        )
    return output, {
        "reassigned": True,
        "objects_before": len(parsed["notes"]),
        "objects_after": len(result["notes"]),
        "issues_before": before["issues"],
        "issues_after": after["issues"],
    }


def _postprocess_generated_notes(
    notes,
    *,
    options: dict,
    audio: np.ndarray,
    sample_rate: int,
    bpm: float,
    offset_ms: float,
    keycount: int,
    cancelled,
) -> tuple[list, dict]:
    if cancelled():
        raise InterruptedError("已取消，原有候选已保留")
    from ..v32_motifs import apply_motifs

    if options["pattern_composer_mode"] == "v32_raw":
        motif_notes = list(notes)
        motif_report = {"mode": "off", "reason": "raw_composer_mode"}
    else:
        motif_notes, motif_report = apply_motifs(
            notes,
            audio=audio,
            sample_rate=sample_rate,
            bpm=bpm,
            offset_ms=offset_ms,
            keycount=keycount,
            mode=options["motif_mode"],
        )
    if cancelled():
        raise InterruptedError("已取消，原有候选已保留")
    from ..anti_capsule import reduce_capsules

    final_notes, capsule_report = reduce_capsules(
        motif_notes,
        keycount,
        mode=options["anti_capsule_mode"],
    )
    if len(final_notes) != len(notes):
        raise ValueError("V32 后处理改变了物件数量，候选未保存")
    for original, changed in zip(notes, final_notes):
        if (original.start, original.end) != (changed.start, changed.end):
            raise ValueError("V32 后处理改变了起音或长条长度，候选未保存")
    if not validate(final_notes, keycount)["valid"]:
        raise ValueError("V32 后处理产生轨道冲突，候选未保存")
    return final_notes, {
        "motif": motif_report,
        "anti_capsule": capsule_report,
    }


def _apply_structure_motif_links(
    notes,
    *,
    structure_arc: dict,
    audio: np.ndarray,
    sample_rate: int,
    bpm: float,
    offset_ms: float,
    keycount: int,
    options: dict,
) -> tuple[list, dict]:
    links = structure_arc.get("motif_links", [])
    report = {
        "enabled": bool(options.get("auto_kiai")),
        "structure_links": len(links),
        "reused_notes": 0,
        "reason": None,
    }
    if options.get("pattern_composer_mode") == "v32_raw":
        report["reason"] = "raw_composer_mode"
        return list(notes), report
    if not links:
        report["reason"] = "no_high_confidence_repeat_sections"
        return list(notes), report
    if options.get("motif_mode") != "off":
        report["reason"] = "explicit_motif_mode_already_applied"
        return list(notes), report
    if not options.get("auto_kiai") and not any(
        isinstance(link, dict) and link.get("detection_method") == "chroma_ssm"
        for link in links
    ):
        report["reason"] = "automatic_structure_disabled"
        return list(notes), report

    from ..v32_motifs import apply_motifs

    before = list(notes)
    result, motif_report = apply_motifs(
        before,
        audio=audio,
        sample_rate=sample_rate,
        bpm=bpm,
        offset_ms=offset_ms,
        keycount=keycount,
        mode="mirror",
    )
    if (len(result) != len(before)
            or any((old.start, old.end) != (new.start, new.end)
                   for old, new in zip(before, result))
            or not validate(result, keycount)["valid"]):
        raise ValueError("Ranked 副歌形状复用违反保时、保数或轨道冲突护栏")
    report.update({
        "reason": "applied" if motif_report.get("reused_notes") else "no_safe_shape_match",
        "motif_mode": "mirror",
        "motif_report": motif_report,
        "reused_notes": motif_report.get("reused_notes", 0),
    })
    return result, report


def _surgical_release_handover(notes, *, options, tempo, timing_points, keycount, repair_fn=None):
    if options["pattern_composer_mode"] == "v32_raw":
        return list(notes), {
            "enabled": False,
            "reason": "raw_composer_mode",
            "lane_handover_repairs": 0,
            "release_alignments": 0,
        }
    handler = repair_fn if repair_fn is not None else _routes_module().repair_release_handovers
    return handler(
        notes, keys=keycount, bpm=tempo["bpm"], offset_ms=tempo["offset"],
        timing_points=timing_points, division=tempo["division"],
        preserve_fln=options["torosu_ln_mode"] == "fln",
        anti_capsule_mode=options["anti_capsule_mode"],
    )


def _run_sculptural_rearrange_with_fallback(
    notes,
    *,
    target_keys: int,
    model_keys: int,
    options: dict,
    tempo: dict,
    timing_points: list[str],
    structure_report: dict,
    analysis: dict | None,
    repair_fn=None,
) -> tuple[list, dict, dict]:
    """Run pure-V32 sculptural rearrangement plus mandatory surgical release handover fallback."""
    from ..sculptural_composer import rearrange_v32_notes_sculptural

    rearrange_style = sculptural_rearrange_style(options["pattern_composer_mode"])
    rearranged, sculpt_report = rearrange_v32_notes_sculptural(
        notes,
        keys=target_keys,
        model_keys=model_keys,
        bpm=tempo["bpm"],
        offset_ms=tempo["offset"],
        division=tempo["division"],
        style=rearrange_style,
        timing_points=timing_points,
        structure_report=structure_report,
        preserve_fln=options["torosu_ln_mode"] == "fln",
        target_ln_ratio=options["hold_note_ratio"],
        analysis=analysis,
        audio_shift_ms=tempo["audio_shift_ms"],
        mapper_style=options["mapper_style"],
    )
    rearranged, handover_fallback = _surgical_release_handover(
        rearranged,
        keycount=target_keys,
        options=options,
        tempo=tempo,
        timing_points=timing_points,
        repair_fn=repair_fn,
    )
    rearranged, overlap_fallback = _resolve_lane_overlaps_on_grid(
        rearranged,
        keycount=target_keys,
        tempo=tempo,
        timing_points=timing_points,
    )
    merged_handover = dict(sculpt_report.get("release_handover", {}))
    merged_handover["lane_handover_repairs"] = (
        merged_handover.get("lane_handover_repairs", 0)
        + handover_fallback.get("lane_handover_repairs", 0)
    )
    merged_handover["timing_handover_repairs"] = (
        merged_handover.get("timing_handover_repairs", 0)
        + handover_fallback.get("timing_handover_repairs", 0)
    )
    merged_handover["unresolved_ln_collisions"] = handover_fallback.get(
        "unresolved_ln_collisions", 0,
    )
    merged_handover["surgical_fallback_applied"] = True
    if overlap_fallback.get("applied"):
        merged_handover["fallback_overlap_cleanup"] = overlap_fallback
    sculpt_report["release_handover"] = merged_handover
    sculpt_validation = validate(rearranged, target_keys)
    if not sculpt_validation["valid"]:
        raise ValueError(
            "V32 构型重排后的放手兜底未能消除轨道冲突："
            + sculpt_validation["issues"][0]
        )
    repair = {
        "reassigned": True,
        "objects_before": len(notes),
        "objects_after": len(rearranged),
        "sculptural_rearrange": True,
    }
    return rearranged, sculpt_report, repair


def _compose_ranked_phrase_chart(
    notes,
    *,
    options: dict,
    tempo: dict,
    timing_points: list[str],
    keycount: int,
    stems: dict,
    sample_rate: int,
    structure_report: dict,
    compose_fn=None,
    repair_fn=None,
) -> tuple[list, dict]:
    composer = compose_fn if compose_fn is not None else _routes_module().compose_ranked_phrases
    composed, report = composer(
        notes,
        keys=keycount,
        bpm=tempo["bpm"],
        offset_ms=tempo["offset"],
        division=tempo["division"],
        mode=options["pattern_composer_mode"],
        stems=stems,
        sample_rate=sample_rate,
        timing_points=timing_points,
        structure_report=structure_report,
        preserve_fln=(options["torosu_ln_mode"] == "fln"
                      or options["pattern_composer_mode"] == "v32_raw"),
        anti_capsule_mode=options["anti_capsule_mode"],
    )
    from ..anti_capsule import reduce_capsules

    composed, capsule_report = reduce_capsules(
        composed, keycount, mode=options["anti_capsule_mode"],
    )
    composed, handover_report = _surgical_release_handover(
        composed, options=options, tempo=tempo, repair_fn=repair_fn,
        timing_points=timing_points, keycount=keycount,
    )
    _unchanged, final_capsule_audit = reduce_capsules(composed, keycount, mode="off")
    validation = validate(composed, keycount)
    if not validation["valid"]:
        raise ValueError("Ranked 乐句编排产生轨道冲突：" + validation["issues"][0])
    report["anti_capsule"] = capsule_report
    report["post_capsule_handover"] = handover_report
    report["final_anti_capsule"] = capsule_report
    report["final_capsule_audit"] = final_capsule_audit
    initial_handover = report.get("release_handover", {})
    report["final_handover"] = {
        "lane_handover_repairs": (
            initial_handover.get("lane_handover_repairs", 0)
            + handover_report.get("lane_handover_repairs", 0)
        ),
        "timing_handover_repairs": (
            initial_handover.get("timing_handover_repairs", 0)
            + handover_report.get("timing_handover_repairs", 0)
        ),
        "timing_handover_details": (
            initial_handover.get("timing_handover_details", [])
            + handover_report.get("timing_handover_details", [])
        ),
        "shortened_lns": (
            initial_handover.get("shortened_lns", 0)
            + handover_report.get("shortened_lns", 0)
        ),
        "release_alignments": (
            initial_handover.get("release_alignments", 0)
            + handover_report.get("release_alignments", 0)
        ),
        "unresolved_ln_collisions": handover_report.get(
            "unresolved_ln_collisions",
            initial_handover.get("unresolved_ln_collisions", 0),
        ),
        "surgical_health": handover_report.get(
            "surgical_health", initial_handover.get("surgical_health", {}),
        ),
    }
    report["final_validation"] = {
        "valid": validation["valid"],
        "same_lane_overlaps": validation["issue_count"],
        "objects": validation["notes"],
        "ln": validation["ln"],
    }
    return composed, report


def _dynamic_v32_sections(
    structure_arc: dict,
    *,
    duration_ms: int,
    difficulty: float,
    hold_note_ratio: float,
    pattern_composer_mode: str,
    descriptors,
    lora_active: bool,
    force_lora_descriptors: bool,
    year: int | None = None,
) -> list[dict]:
    """Turn detected texture arcs into conservative, neural section conditions."""
    if pattern_composer_mode not in PATTERN_COMPOSER_MODES - {"v32_raw"}:
        return []
    rows = structure_arc.get("segments", []) if isinstance(structure_arc, dict) else []
    normalized = []
    for row in rows:
        try:
            start = max(0, min(duration_ms, round(float(row["start_ms"]))))
            end = max(0, min(duration_ms, round(float(row["end_ms"]))))
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start:
            continue
        role = row.get("role")
        if role not in ("intro", "interlude", "outro", "verse", "pre_chorus", "chorus"):
            role = "verse"
        raw_delta = row.get("target_difficulty_delta")
        has_delta = (
            isinstance(raw_delta, (int, float))
            and not isinstance(raw_delta, bool)
            and math.isfinite(float(raw_delta))
        )
        is_final_flag = bool(row.get("is_final_chorus"))
        if (normalized and normalized[-1]["role"] == role
                and normalized[-1]["end_ms"] == start
                and not is_final_flag and not normalized[-1].get("is_final_chorus")):
            prev = normalized[-1]
            if has_delta and prev.get("target_difficulty_delta") is not None:
                prev_dur = max(1, prev["end_ms"] - prev["start_ms"])
                cur_dur = max(1, end - start)
                prev["target_difficulty_delta"] = round(
                    (prev["target_difficulty_delta"] * prev_dur + float(raw_delta) * cur_dur)
                    / (prev_dur + cur_dur),
                    3,
                )
            prev["end_ms"] = end
        else:
            features = row.get("features") if isinstance(row.get("features"), dict) else {}
            normalized.append({
                "start_ms": start,
                "end_ms": end,
                "role": role,
                "features": features,
                "target_difficulty_delta": float(raw_delta) if has_delta else None,
                "is_final_chorus": is_final_flag,
            })
    if len(normalized) < 2:
        return []
    # Anchor leading/trailing edge gaps so section-worker covers the full audio span
    if 0 < normalized[0]["start_ms"] <= 15_000:
        normalized[0]["start_ms"] = 0
    if 0 < duration_ms - normalized[-1]["end_ms"] <= 15_000:
        normalized[-1]["end_ms"] = duration_ms

    chorus_indexes = [index for index, row in enumerate(normalized)
                      if row["role"] == "chorus"]
    final_chorus = chorus_indexes[-1] if len(chorus_indexes) >= 2 else None
    allow_style_descriptors = not lora_active or force_lora_descriptors
    style_descriptors = list(descriptors or ())
    if allow_style_descriptors and pattern_composer_mode == "release_composer":
        style_descriptors.append("style/LN release")
    style_descriptors = list(dict.fromkeys(style_descriptors))

    role_difficulty = {
        "intro": -0.6,
        "interlude": -0.6,
        "outro": -0.6,
        "verse": 0.0,
        "pre_chorus": 0.25,
        "chorus": 0.55,
    }
    role_ln_arc = {
        "intro": 0.08,
        "interlude": 0.08,
        "outro": 0.08,
        "verse": 0.0,
        "pre_chorus": 0.0,
        "chorus": 0.0,
    }
    result = []
    for index, row in enumerate(normalized):
        role = (
            "final_chorus"
            if (index == final_chorus or row.get("is_final_chorus"))
            else row["role"]
        )
        if row.get("target_difficulty_delta") is not None:
            delta = float(row["target_difficulty_delta"])
        else:
            delta = 0.80 if role == "final_chorus" else role_difficulty[row["role"]]
        ln_delta = role_ln_arc[row["role"]]
        features = row.get("features") if isinstance(row.get("features"), dict) else {}
        vocal_share = float(features.get("vocals_rms", 0.0)) / max(
            float(features.get("total_rms", 0.0)), 1e-8,
        )
        if (pattern_composer_mode == "release_composer"
                and (row["role"] == "chorus" or vocal_share >= 0.25)):
            ln_delta = max(ln_delta, 0.10)
        section = {
            "start_ms": row["start_ms"],
            "end_ms": row["end_ms"],
            "role": role,
            "difficulty": round(max(
                1.0 if row["role"] in ("intro", "interlude", "outro") else 0.0,
                min(15.0, difficulty + delta),
            ), 3),
            "hold_note_ratio": round(max(
                0.0,
                min(
                    0.80 if pattern_composer_mode == "release_composer" else 0.85,
                    hold_note_ratio + ln_delta,
                ),
            ), 4),
            "mania_column_temperature": (
                0.72 if row["role"] in ("intro", "interlude", "outro")
                else 0.80 if row["role"] == "verse"
                else 0.82 if row["role"] == "pre_chorus"
                else 0.86 if row["role"] == "chorus"
                else 0.82
            ),
        }
        if style_descriptors and allow_style_descriptors:
            section_descriptors = list(style_descriptors)
            if (pattern_composer_mode == "release_composer"
                    and row["role"] == "chorus"):
                section_descriptors.append("style/LN coordination")
            section["descriptors"] = list(dict.fromkeys(section_descriptors))
            if year is not None:
                section["year"] = year
        result.append(section)
    return result


def _has_production_section_worker(engine, engine_type) -> bool:
    """Avoid entering the subprocess path when tests replace engine methods."""
    if not isinstance(engine, engine_type):
        return False
    for name in ("generate", "generate_sections"):
        method = getattr(engine, name, None)
        if (getattr(method, "__self__", None) is not engine
                or getattr(method, "__func__", None) is not getattr(engine_type, name)):
            return False
    return True


def _structure_arc_stems(stems: dict) -> dict:
    """Reduce bass dominance in texture segmentation without changing mix feeds."""
    weighted = dict(stems or {})
    bass = weighted.get("bass")
    if isinstance(bass, np.ndarray):
        weighted["bass"] = bass * 0.35
    return weighted


def _ln_gap_repairs_preserve_short_long_buckets(report: dict, *, bpm: float) -> bool:
    """Allow only a sub-eighth-beat safe-gap move that preserves its LN bucket."""
    repairs = report.get("repairs", []) if isinstance(report, dict) else []
    beat_ms = 60_000 / float(bpm)
    invalid_micro = beat_ms / 2

    def bucket(length):
        return 0 if length < beat_ms else 1 if length <= 2 * beat_ms else 2

    return bool(repairs) and all(
        (
            row.get("downgraded_to_tap") is True
            and int(row.get("old_end_ms", 0)) - int(row.get("start_ms", 0)) < invalid_micro
        )
        or (
            row.get("downgraded_to_tap") is False
            and bucket(int(row.get("old_end_ms", 0)) - int(row.get("start_ms", 0)))
            == bucket(int(row.get("new_end_ms", 0)) - int(row.get("start_ms", 0)))
        )
        for row in repairs
    )


def _resolve_lane_overlaps_on_grid(
    notes: list[Note],
    *,
    keycount: int,
    tempo: dict,
    timing_points: list[str] | None = None,
) -> tuple[list[Note], dict]:
    """Fallback repair for physical same-lane overlaps onto the active beat grid."""
    if validate(notes, keycount)["valid"]:
        return list(notes), {
            "applied": False,
            "trimmed_holds": 0,
            "downgraded_to_taps": 0,
            "duplicates_dropped": 0,
        }

    redlines: dict[float, float] = {}
    for line in timing_points or ():
        if not isinstance(line, str):
            continue
        fields = line.split(",")
        if len(fields) >= 7 and fields[6].strip() != "1":
            continue
        try:
            offset = float(fields[0])
            beat_len = float(fields[1])
        except (IndexError, ValueError):
            continue
        if math.isfinite(offset) and math.isfinite(beat_len) and beat_len > 0:
            redlines[offset] = beat_len
    if not redlines:
        redlines[float(tempo["offset"])] = 60_000.0 / float(tempo["bpm"])
    ordered_redlines = sorted(redlines.items())
    division = int(tempo.get("division", 12))

    def prev_grid_tick(limit_ms: int) -> int:
        selected = ordered_redlines[0]
        for point in ordered_redlines:
            if point[0] > limit_ms:
                break
            selected = point
        line_offset, beat_len = selected
        tick = beat_len / division
        grid_index = math.floor((limit_ms - line_offset) / tick + 1e-9)
        snapped = round(grid_index * tick + line_offset)
        while snapped > limit_ms:
            grid_index -= 1
            snapped = round(grid_index * tick + line_offset)
        return snapped

    def rewrite_raw(raw: str, *, new_end: int, is_tap: bool) -> str:
        if not raw:
            return ""
        fields = raw.split(",")
        if len(fields) < 6:
            return ""
        try:
            kind = int(fields[3])
        except ValueError:
            return ""
        tail = fields[5].split(":")
        if is_tap:
            fields[3] = str((kind & ~128) | 1)
            fields[5] = ":".join(tail[1:]) if len(tail) > 1 else "0:0:0:0:"
        else:
            tail[0] = str(new_end)
            fields[5] = ":".join(tail)
        return ",".join(fields)

    by_start_lane: dict[tuple[int, int], list[tuple[int, Note]]] = defaultdict(list)
    for idx, note in enumerate(notes):
        if 0 <= note.lane < keycount and note.start >= 0 and note.end >= note.start:
            by_start_lane[(note.start, note.lane)].append((idx, note))

    deduped: list[Note] = []
    duplicates_dropped = 0
    for rows in by_start_lane.values():
        rows.sort(key=lambda item: (0 if item[1].hold else 1, -(item[1].end - item[1].start), item[0]))
        deduped.append(rows[0][1])
        duplicates_dropped += len(rows) - 1

    by_lane: dict[int, list[Note]] = defaultdict(list)
    for note in deduped:
        by_lane[note.lane].append(note)

    repaired: list[Note] = []
    trimmed_holds = 0
    downgraded_to_taps = 0
    for lane_notes in by_lane.values():
        lane_notes.sort(key=lambda item: (item.start, item.end))
        for idx, note in enumerate(lane_notes):
            if note.hold and idx + 1 < len(lane_notes):
                next_start = lane_notes[idx + 1].start
                if note.end >= next_start:
                    safe_end = prev_grid_tick(next_start - 1)
                    if safe_end <= note.start:
                        note = replace(
                            note,
                            end=note.start,
                            raw=rewrite_raw(note.raw, new_end=note.start, is_tap=True),
                        )
                        downgraded_to_taps += 1
                    else:
                        note = replace(
                            note,
                            end=safe_end,
                            raw=rewrite_raw(note.raw, new_end=safe_end, is_tap=False),
                        )
                        trimmed_holds += 1
            repaired.append(note)

    repaired.sort(key=lambda item: (item.start, item.lane, item.end))
    return repaired, {
        "applied": True,
        "trimmed_holds": trimmed_holds,
        "downgraded_to_taps": downgraded_to_taps,
        "duplicates_dropped": duplicates_dropped,
    }


def _apply_paragraph_guard(
    notes,
    *,
    chart_text: str,
    audio: np.ndarray,
    timing_attacks,
    sample_rate: int,
    bpm: float,
    offset_ms: float,
    division: int,
    keycount: int,
    enabled: bool,
    cancelled,
) -> tuple[list, dict]:
    from ..domain import export_osu
    from ..v32_difficulty import measure_osu_chart
    from ..v32_paragraph_guard import apply_paragraph_guard

    def measure_section(before, after):
        return {
            "before_stars": measure_osu_chart(
                export_osu(before, keycount, None, original=chart_text),
            )["stars"],
            "after_stars": measure_osu_chart(
                export_osu(after, keycount, None, original=chart_text),
            )["stars"],
        }

    try:
        changed, report = apply_paragraph_guard(
            notes,
            audio=audio,
            sample_rate=sample_rate,
            bpm=bpm,
            offset_ms=offset_ms,
            division=division,
            keycount=keycount,
            timing_attacks=timing_attacks,
            enabled=enabled,
            measure_section=measure_section,
            cancelled=cancelled,
        )
    except InterruptedError:
        raise
    except Exception as error:
        return list(notes), {
            "enabled": enabled,
            "status": "best_effort_error",
            "reason": "best_effort_error",
            "error": f"{type(error).__name__}: {str(error).splitlines()[0][:240]}",
            "added_objects": 0,
            "proposed_objects": 0,
            "rest": 0,
            "section_repairs": [],
        }
    if len(changed) < len(notes) or any(
        (old.start, old.end, old.lane) != (new.start, new.end, new.lane)
        for old, new in zip(notes, changed)
    ):
        return list(notes), {
            **report,
            "status": "rejected_mutation",
            "reason": "rejected_mutation",
            "added_objects": 0,
            "rest": int(report.get("proposed_objects", 0)),
        }
    if not validate(changed, keycount)["valid"]:
        return list(notes), {
            **report,
            "status": "rejected_validation",
            "reason": "rejected_validation",
            "added_objects": 0,
            "rest": int(report.get("proposed_objects", 0)),
        }
    return changed, report


def _analyze_torosu_metrics(
    osu_text: str,
    *,
    keys: int,
    playstyle: str,
    optional: bool,
    analyze_fn,
    parse_fn,
) -> dict:
    """Call Torosu pattern analysis, falling back cleanly for sculptural bypass modes."""
    try:
        return analyze_fn(osu_text, keys=keys, playstyle=playstyle)
    except TorosuBridgeError:
        if not optional:
            raise
        from ..anti_capsule import _pill_rows

        return {
            "torosu_cli_available": False,
            "pill_count": _pill_rows(parse_fn(osu_text)["notes"], keys),
        }
