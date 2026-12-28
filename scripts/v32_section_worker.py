"""Run multiple local-timing V32 sections after loading the model once."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time


def _validated_sections(raw_sections):
    if not isinstance(raw_sections, list) or not raw_sections:
        raise ValueError("V32 section worker requires at least one section")
    sections = []
    previous_end = None
    for index, raw in enumerate(raw_sections):
        if not isinstance(raw, dict):
            raise ValueError(f"Section {index + 1} must be an object")
        start_ms, end_ms = raw.get("start_ms"), raw.get("end_ms")
        if (type(start_ms) is not int or type(end_ms) is not int
                or start_ms < 0 or end_ms <= start_ms):
            raise ValueError(f"Section {index + 1} has invalid time bounds")
        if previous_end is not None and start_ms < previous_end:
            raise ValueError("V32 sections must be ordered and must not overlap")
        previous_end = end_ms
        section = dict(raw)
        for name, low, high in (
            ("difficulty", 0.0, 15.0),
            ("hold_note_ratio", 0.0, 0.85),
            ("mania_column_temperature", 0.1, 2.0),
            ("timeshift_bias", -0.5, 1.5),
            ("lookback", 0.0, 0.8),
        ):
            if name in section:
                value = section[name]
                if name in ("difficulty", "hold_note_ratio") and value is None:
                    section[name] = None
                    continue
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not low <= value <= high):
                    raise ValueError(f"Section {index + 1} has invalid {name}")
                section[name] = float(value)
        for name in ("descriptors", "negative_descriptors"):
            if name in section and section[name] is not None:
                values = section[name]
                if not isinstance(values, list) or any(not isinstance(item, str) for item in values):
                    raise ValueError(f"Section {index + 1} has invalid {name}")
        if "year" in section and section["year"] not in (None, 2024):
            raise ValueError(f"Section {index + 1} has unsupported year")
        if "mapper_id" in section and section["mapper_id"] is not None:
            mid = section["mapper_id"]
            if isinstance(mid, bool) or type(mid) is not int or not 1 <= mid <= 2_000_000_000:
                raise ValueError(f"Section {index + 1} has invalid mapper_id")
        sections.append(section)
    return sections


def _apply_section_conditions(args, section):
    for name in (
        "difficulty", "hold_note_ratio", "mania_column_temperature",
        "descriptors", "negative_descriptors", "year", "mapper_id", "cfg_scale",
        "timeshift_bias", "lookback",
    ):
        if name in section:
            setattr(args, name, section[name])
    if "mania_column_temperature" not in section:
        return "global_default"
    return "global_default"


def _validated_section_cleanup(raw_cleanup):
    if raw_cleanup is None:
        return None
    required = {"bpm", "offset_ms", "division", "keycount"}
    if (not isinstance(raw_cleanup, dict) or required - raw_cleanup.keys()
            or isinstance(raw_cleanup.get("bpm"), bool)
            or not isinstance(raw_cleanup.get("bpm"), (int, float))
            or raw_cleanup["bpm"] <= 0
            or isinstance(raw_cleanup.get("offset_ms"), bool)
            or not isinstance(raw_cleanup.get("offset_ms"), (int, float))
            or type(raw_cleanup.get("division")) is not int
            or raw_cleanup["division"] not in (3, 4, 6, 8, 12, 16, 48)
            or type(raw_cleanup.get("keycount")) is not int
            or raw_cleanup["keycount"] not in range(6, 11)):
        raise ValueError("V32 section cleanup configuration is invalid")
    import math
    if not math.isfinite(raw_cleanup["bpm"]) or not math.isfinite(raw_cleanup["offset_ms"]):
        raise ValueError("V32 section cleanup timing is invalid")
    return {
        "bpm": float(raw_cleanup["bpm"]),
        "offset_ms": float(raw_cleanup["offset_ms"]),
        "division": raw_cleanup["division"],
        "keycount": raw_cleanup["keycount"],
        "musical_grid": bool(raw_cleanup.get("musical_grid", False)),
    }


def _discard_invalid_generated_hitobjects(chart_text: str) -> tuple[str, int]:
    output = []
    section = ""
    discarded = 0
    for line in chart_text.splitlines():
        if line.startswith("[") and line.endswith("]"):
            section = line
            output.append(line)
            continue
        if section != "[HitObjects]" or not line.strip() or line.startswith("//"):
            output.append(line)
            continue
        fields = line.split(",")
        try:
            x = int(fields[0])
            start = int(fields[2])
        except (IndexError, ValueError):
            discarded += 1
            continue
        if not 0 <= x < 512 or start < 0:
            discarded += 1
            continue
        output.append(line)
    return "\n".join(output) + "\n", discarded


def _prepare_generated_map(path, *, cleanup, label):
    if cleanup is None:
        return Path(path).resolve(), {"enabled": False}
    from manialab.v32_charts import (
        clean_snapped_model_collisions,
        sanitize_zero_length_model_holds,
        snap_chart_to_grid,
    )
    from manialab.domain import parse_osu, validate

    path = Path(path).resolve()
    raw_chart = path.read_text(encoding="utf-8-sig")
    original, invalid_object_lines = _discard_invalid_generated_hitobjects(raw_chart)
    chart, hold_repair = sanitize_zero_length_model_holds(
        original, error_context=f"section worker {label}",
    )
    report = {
        "enabled": True,
        "invalid_object_lines_dropped": invalid_object_lines,
        "zero_length_holds_repaired": hold_repair["downgraded"],
    }
    chart, snap_report = snap_chart_to_grid(
        chart,
        bpm=cleanup["bpm"],
        offset_ms=cleanup["offset_ms"],
        division=cleanup["division"],
        musical_grid=bool(cleanup.get("musical_grid", False)),
    )
    chart, collision_report = clean_snapped_model_collisions(
        chart,
        model_keys=cleanup["keycount"],
        grid_step_ms=60_000 / cleanup["bpm"] / cleanup["division"],
        preserve_ln_endpoints=True,
    )
    endpoint_fallback = None
    if not validate(parse_osu(chart)["notes"], cleanup["keycount"])["valid"]:
        chart, endpoint_fallback = clean_snapped_model_collisions(
            chart,
            model_keys=cleanup["keycount"],
            grid_step_ms=60_000 / cleanup["bpm"] / cleanup["division"],
            preserve_ln_endpoints=False,
        )
    report["grid_snap"] = snap_report
    report["collision_cleanup"] = collision_report
    if endpoint_fallback is not None:
        report["collision_cleanup_endpoint_fallback"] = endpoint_fallback
    if chart == raw_chart:
        return path, report
    output = path.parent / f"{path.stem}-{label}-cleaned.osu"
    output.write_text(chart, encoding="utf-8-sig")
    return output, report


def generate_section_sequence(
    inference,
    args,
    model,
    tokenizer,
    sections,
    *,
    audio_path,
    reference_chart,
    output_dir,
    section_cleanup=None,
    column_temperature_adapter=None,
):
    """Generate ordered sections while reusing one already-loaded model pair."""
    sections = _validated_sections(sections)
    section_cleanup = _validated_section_cleanup(section_cleanup)
    audio_path = Path(audio_path).resolve()
    current_chart = Path(reference_chart).resolve()
    output_dir = Path(output_dir).resolve()
    if not audio_path.is_file() or not current_chart.is_file():
        raise FileNotFoundError("Section worker audio or reference chart is missing")
    if not output_dir.is_dir():
        raise FileNotFoundError("Section worker output directory is missing")

    logger = inference.get_default_logger()
    results = []
    started = time.perf_counter()
    for index, section in enumerate(sections, start=1):
        section_args = copy.deepcopy(args)
        section_args.audio_path = str(audio_path)
        section_args.beatmap_path = str(current_chart)
        section_args.output_path = str(output_dir)
        section_args.start_time = section["start_ms"]
        section_args.end_time = section["end_ms"]
        section_args.add_to_beatmap = True
        section_args.overwrite_reference_beatmap = False
        section_args.export_osz = False
        temperature_scope = _apply_section_conditions(section_args, section)
        if column_temperature_adapter is None and "mania_column_temperature" in section:
            temperature_scope = "noop_adapter_unavailable"
        runtime_before = (
            column_temperature_adapter.snapshot()
            if column_temperature_adapter is not None else None
        )

        generation_config, beatmap_config = inference.get_config(section_args)
        section_started = time.perf_counter()
        _result, result_path = inference.generate(
            section_args,
            audio_path=str(audio_path),
            beatmap_path=str(current_chart),
            output_path=str(output_dir),
            generation_config=generation_config,
            beatmap_config=beatmap_config,
            model=model,
            tokenizer=tokenizer,
            timing_model=model,
            timing_tokenizer=tokenizer,
            verbose=False,
            logger=logger,
        )
        result_path = Path(result_path).resolve()
        if not result_path.is_file():
            raise FileNotFoundError(f"V32 section {index} did not write its beatmap")
        result_path, cleanup_report = _prepare_generated_map(
            result_path,
            cleanup=section_cleanup,
            label=f"section-{index}",
        )
        temperature_runtime = (
            column_temperature_adapter.difference(runtime_before)
            if column_temperature_adapter is not None else None
        )
        current_chart = result_path
        results.append({
            "index": index,
            "role": section.get("role", "section"),
            "start_ms": section["start_ms"],
            "end_ms": section["end_ms"],
            "difficulty": section.get("difficulty", section_args.difficulty),
            "hold_note_ratio": section.get("hold_note_ratio", section_args.hold_note_ratio),
            "mania_column_temperature": section.get(
                "mania_column_temperature", section_args.mania_column_temperature,
            ),
            "effective_sampling_temperature": getattr(
                section_args, "temperature", None,
            ),
            "temperature_scope": temperature_scope,
            "column_temperature_runtime": temperature_runtime,
            "descriptors": section.get("descriptors", section_args.descriptors),
            "timeshift_bias": section_args.timeshift_bias,
            "lookback": section_args.lookback,
            "boundary_cleanup": cleanup_report,
            "elapsed_seconds": time.perf_counter() - section_started,
            "map": str(result_path),
        })
        print(json.dumps({
            "event": "section_complete",
            "index": index,
            "count": len(sections),
            "map": str(result_path),
        }, ensure_ascii=True), flush=True)

    return {
        "map": str(current_chart),
        "sections": results,
        "generation_elapsed_seconds": time.perf_counter() - started,
    }


def _estimate_section_strain(notes, start_ms: int, end_ms: int) -> tuple[float, float, int]:
    """Zero-dependency osu!mania local strain proxy (NPS + hold + jack + 85th-pct peak)."""
    sub = [n for n in notes if start_ms <= n.start < end_ms]
    count = len(sub)
    dur_s = max(1.0, (end_ms - start_ms) / 1000.0)
    nps = count / dur_s
    if count < 4:
        return 0.0, round(nps, 3), count

    bin_ms = 2000
    n_bins = max(1, int((end_ms - start_ms + bin_ms - 1) // bin_ms))
    bins = []
    # Pre-index per-lane sorted starts for fast-jack bonus
    lane_starts: dict[int, list[int]] = {}
    for n in sub:
        lane_starts.setdefault(n.lane, []).append(n.start)
    jack_times: set[tuple[int, int]] = set()
    for lane, starts in lane_starts.items():
        starts.sort()
        for a, b in zip(starts, starts[1:]):
            if 0 < b - a <= 250:
                jack_times.add((lane, b))

    for b_idx in range(n_bins):
        lo = start_ms + b_idx * bin_ms
        hi = min(end_ms, lo + bin_ms)
        span_s = max(0.5, (hi - lo) / 1000.0)
        b_notes = [n for n in sub if lo <= n.start < hi]
        active_holds = sum(1 for n in sub if n.hold and n.start < hi and n.end > lo)
        jacks = sum(1 for n in b_notes if (n.lane, n.start) in jack_times)
        density = (len(b_notes) + 0.30 * active_holds + 0.25 * jacks) / span_s
        bins.append(density)

    bins.sort()
    p85 = bins[min(len(bins) - 1, int(0.85 * len(bins)))]
    mean_d = sum(bins) / len(bins)
    strain = 0.55 * mean_d + 0.45 * p85
    return float(strain), round(nps, 3), count


def _measure_section_rosu_sr(base_chart_text: str, notes, start_ms: int, end_ms: int, keys: int) -> float | None:
    """Measure local rosu-pp SR if rosu_pp_py is installed in the worker environment."""
    sub = [n for n in notes if start_ms <= n.start < end_ms]
    if len(sub) < 6:
        return None
    try:
        from manialab.domain import export_osu
        from manialab.v32_difficulty import measure_osu_chart

        sliced = export_osu(sub, keys, None, original=base_chart_text, version="section-probe")
        return float(measure_osu_chart(sliced)["stars"])
    except Exception:
        return None


def _strip_section_notes(chart_text: str, start_ms: int, end_ms: int, keys: int) -> str:
    """Remove notes inside [start_ms, end_ms) and safely clip holds crossing start_ms."""
    from dataclasses import replace
    from manialab.domain import export_osu, parse_osu

    parsed = parse_osu(chart_text)
    kept = []
    for note in parsed["notes"]:
        if start_ms <= note.start < end_ms:
            continue
        if note.start < start_ms and note.hold and note.end >= start_ms:
            clipped_end = max(note.start, start_ms - 50)
            kept.append(replace(note, end=clipped_end, raw=""))
        else:
            kept.append(note)
    return export_osu(kept, keys, None, original=chart_text, version="anti-inversion-ctx")


def _run_anti_inversion_rerolls(
    inference,
    args,
    model,
    tokenizer,
    sections: list[dict],
    section_results: list[dict],
    *,
    current_chart: Path,
    audio_path: Path,
    output_dir: Path,
    anti_inversion: dict,
    section_cleanup=None,
    column_temperature_adapter=None,
) -> tuple[Path, dict]:
    """Closed-loop per-section difficulty audit & surgical re-roll inside one GPU load."""
    from manialab.domain import parse_osu
    from manialab.v32_charts import sanitize_zero_length_model_holds

    report = {
        "enabled": True,
        "metric_source": "none",
        "measured_sections": 0,
        "inversions_detected": 0,
        "rerolls_attempted": 0,
        "rerolls_accepted": 0,
        "sections": [],
        "rerolls": [],
    }
    min_chorus_stars = anti_inversion.get("min_chorus_stars")
    min_chorus_strain = anti_inversion.get("min_chorus_strain")
    has_floor = min_chorus_stars is not None or min_chorus_strain is not None
    if len(sections) < 2 and not has_floor:
        report["reason"] = "fewer_than_two_sections"
        return current_chart, report

    keys = int(anti_inversion.get("keycount") or getattr(args, "keycount", 7))
    max_rerolls = max(0, min(5, int(anti_inversion.get("max_rerolls", 2))))
    chart_text = current_chart.read_text(encoding="utf-8-sig")
    chart_text, _ = sanitize_zero_length_model_holds(chart_text, error_context="anti-inversion audit")
    parsed = parse_osu(chart_text)
    all_notes = parsed["notes"]

    # Measure every section (rosu_pp if available, else calibrated pure-Python strain proxy)
    measured = []
    rosu_available = True
    for idx, sec in enumerate(sections):
        s_ms, e_ms = int(sec["start_ms"]), int(sec["end_ms"])
        dur_s = (e_ms - s_ms) / 1000.0
        raw_target_diff = sec.get("difficulty")
        if raw_target_diff is None:
            raw_target_diff = getattr(args, "difficulty", None)
        target_diff = float(raw_target_diff) if raw_target_diff is not None else 4.0
        role = str(sec.get("role", "verse"))
        strain, nps, count = _estimate_section_strain(all_notes, s_ms, e_ms)
        rosu_sr = (
            _measure_section_rosu_sr(chart_text, all_notes, s_ms, e_ms, keys)
            if (rosu_available and dur_s >= 6.0 and count >= 6)
            else None
        )
        if dur_s >= 6.0 and count >= 6 and rosu_sr is None:
            rosu_available = False
        measured.append({
            "index": idx,
            "role": role,
            "start_ms": s_ms,
            "end_ms": e_ms,
            "dur_s": round(dur_s, 2),
            "target_difficulty": round(target_diff, 3),
            "note_count": count,
            "nps": nps,
            "strain": round(strain, 4),
            "rosu_sr": round(rosu_sr, 3) if rosu_sr is not None else None,
            "valid": dur_s >= 6.0 and count >= 6 and strain > 0.0,
        })

    valid_rows = [row for row in measured if row["valid"]]
    report["measured_sections"] = len(valid_rows)
    if len(valid_rows) < 2 and not has_floor:
        report["reason"] = "insufficient_measurable_sections"
        report["sections"] = measured
        return current_chart, report

    use_rosu = rosu_available and all(row["rosu_sr"] is not None for row in valid_rows)
    report["metric_source"] = "rosu_pp" if use_rosu else "strain_proxy"
    mean_target = sum(row["target_difficulty"] for row in valid_rows) / len(valid_rows)
    mean_strain = max(sum(row["strain"] for row in valid_rows) / len(valid_rows), 1e-6)

    def calibrate_sr(strain_val: float, rosu_val: float | None) -> float:
        if use_rosu and rosu_val is not None:
            return float(rosu_val)
        return float(max(0.5, min(15.0, mean_target * ((max(strain_val, 1e-6) / mean_strain) ** 0.72))))

    for row in measured:
        row["measured_sr"] = (
            round(calibrate_sr(row["strain"], row["rosu_sr"]), 3)
            if row["valid"] else None
        )

    # Align targets to the chart's actual average SR so slow ballads / fast songs
    # evaluate inversions on their own true difficulty scale!
    mean_measured = sum(row["measured_sr"] for row in valid_rows) / len(valid_rows)
    scale_shift = mean_measured - mean_target
    for row in measured:
        row["relative_target"] = round(
            max(0.5, min(15.0, row["target_difficulty"] + scale_shift)), 3,
        )

    total_end_ms = max(int(sec["end_ms"]) for sec in sections)
    chorus_srs = [
        row["measured_sr"] for row in valid_rows
        if row["role"] in ("chorus", "final_chorus") and row["measured_sr"] is not None
    ]
    early_non_chorus_srs = [
        row["measured_sr"] for row in valid_rows
        if row["role"] in ("intro", "verse", "interlude")
        and (0.5 * (row["start_ms"] + row["end_ms"]) / max(total_end_ms, 1)) < 0.55
        and row["measured_sr"] is not None
    ]
    min_chorus_sr = min(chorus_srs) if chorus_srs else None
    max_chorus_sr = max(chorus_srs) if chorus_srs else None
    max_early_sr = max(early_non_chorus_srs) if early_non_chorus_srs else None

    chorus_rows_ordered = [
        r for r in valid_rows if r["role"] in ("chorus", "final_chorus")
    ]
    valid_pos_by_index = {r["index"]: p for p, r in enumerate(valid_rows)}

    flagged = []
    for row in valid_rows:
        sr = row["measured_sr"]
        rel_target = row["relative_target"]
        role = row["role"]
        reason = None
        desired_delta = 0.0
        priority = 0.0

        if role in ("intro", "verse", "interlude"):
            if (max_chorus_sr is not None and sr > max_chorus_sr - 0.05) or (
                min_chorus_sr is not None and sr > min_chorus_sr + 0.20
            ):
                reason = "early_section_harder_than_chorus"
                desired_delta = max(-1.6, min(-0.50, rel_target - sr))
                priority = 2.0 + abs(desired_delta)
            elif sr > rel_target + 0.70:
                reason = "early_section_overshot_target"
                desired_delta = max(-1.6, min(-0.50, rel_target - sr))
                priority = 1.0 + abs(desired_delta)
        elif role == "pre_chorus":
            vp = valid_pos_by_index.get(row["index"], -1)
            if vp >= 0 and vp + 1 < len(valid_rows):
                nxt_row = valid_rows[vp + 1]
                if nxt_row["role"] in ("chorus", "final_chorus") and sr > nxt_row["measured_sr"] + 0.15:
                    reason = "pre_chorus_harder_than_chorus"
                    desired_delta = max(-1.5, min(-0.55, nxt_row["measured_sr"] - 0.25 - sr))
                    priority = 2.1 + (sr - nxt_row["measured_sr"])
        elif role in ("chorus", "final_chorus"):
            floor_hit = False
            if use_rosu and min_chorus_stars is not None and row["rosu_sr"] is not None:
                deficit = float(min_chorus_stars) - float(row["rosu_sr"])
                if deficit > 0.0:
                    reason = "chorus_below_high_diff_floor"
                    desired_delta = min(0.8, max(0.25, deficit * 0.35))
                    priority = 3.5 + deficit
                    floor_hit = True
            elif (not use_rosu) and min_chorus_strain is not None:
                deficit = float(min_chorus_strain) - float(row["strain"])
                if deficit > 0.0:
                    reason = "chorus_below_high_diff_floor"
                    desired_delta = min(0.8, max(0.25, deficit * 0.08))
                    priority = 3.5 + deficit * 0.1
                    floor_hit = True
            if not floor_hit:
                # Progressive crescendo checks: final chorus must peak, later choruses >= earlier choruses.
                prior_valid = [r["measured_sr"] for r in valid_rows if r["index"] < row["index"]]
                earlier_choruses = [r["measured_sr"] for r in chorus_rows_ordered if r["index"] < row["index"]]
                later_choruses = [r["measured_sr"] for r in chorus_rows_ordered if r["index"] > row["index"]]
                if role == "final_chorus" and prior_valid:
                    max_prior_sr = max(prior_valid)
                    if sr < max_prior_sr + 0.05:
                        reason = "final_chorus_not_peak"
                        desired_delta = min(2.0, max(0.75, max_prior_sr + 0.40 - sr))
                        priority = 3.2 + (max_prior_sr - sr)
                elif role == "chorus" and earlier_choruses:
                    earlier_max = max(earlier_choruses)
                    if sr < earlier_max - 0.05:
                        reason = "later_chorus_easier_than_earlier"
                        desired_delta = min(1.8, max(0.65, earlier_max + 0.35 - sr))
                        priority = 2.8 + (earlier_max - sr)
                elif role == "chorus" and not earlier_choruses and later_choruses:
                    later_max = max(later_choruses)
                    if sr > later_max + 0.35:
                        reason = "early_chorus_overshot_later_chorus"
                        desired_delta = max(-1.4, min(-0.55, later_max - 0.20 - sr))
                        priority = 2.2 + (sr - later_max)
            if reason is None:
                if max_early_sr is not None and sr < max_early_sr + 0.05:
                    reason = "chorus_easier_than_early_section"
                    desired_delta = min(1.6, max(0.50, rel_target - sr))
                    priority = (2.5 if role == "final_chorus" else 2.0) + abs(desired_delta)
                elif sr < rel_target - 0.65:
                    reason = "chorus_undershot_target"
                    desired_delta = min(1.6, max(0.50, rel_target - sr))
                    priority = (1.5 if role == "final_chorus" else 1.0) + abs(desired_delta)
        elif role == "outro":
            if sr > rel_target + 0.65 or (max_chorus_sr is not None and sr > max_chorus_sr * 0.90):
                reason = "outro_spiked"
                desired_delta = max(-1.6, min(-0.50, rel_target - sr))
                priority = 1.2 + abs(desired_delta)

        if reason is not None:
            flagged.append((priority, row, reason, desired_delta))

    report["inversions_detected"] = len(flagged)
    flagged.sort(key=lambda item: item[0], reverse=True)
    logger = inference.get_default_logger()
    base_seed = int(getattr(args, "seed", 20261205) or 20261205)

    for attempt, (_priority, row, reason, desired_delta) in enumerate(flagged[:max_rerolls], start=1):
        idx = row["index"]
        sec = sections[idx]
        s_ms, e_ms = row["start_ms"], row["end_ms"]
        raw_old_diff = sec.get("difficulty")
        if raw_old_diff is None:
            raw_old_diff = getattr(args, "difficulty", None)
        old_diff = float(raw_old_diff) if raw_old_diff is not None else float(row["measured_sr"])
        if reason == "chorus_below_high_diff_floor":
            new_diff = round(max(9.2, min(10.3, old_diff + 0.35)), 3)
        else:
            new_diff = round(max(1.0, min(15.0, old_diff + 0.85 * desired_delta)), 3)
            if abs(new_diff - old_diff) < 0.15:
                continue

        report["rerolls_attempted"] += 1
        cur_text = current_chart.read_text(encoding="utf-8-sig")
        cur_text, _ = sanitize_zero_length_model_holds(cur_text, error_context=f"anti-inv-pre-{attempt}")
        stripped_text = _strip_section_notes(cur_text, s_ms, e_ms, keys)
        stripped_path = Path(output_dir).resolve() / f"anti-inversion-ctx-{attempt}.osu"
        stripped_path.write_text(stripped_text, encoding="utf-8-sig")

        reroll_args = copy.deepcopy(args)
        reroll_args.audio_path = str(Path(audio_path).resolve())
        reroll_args.beatmap_path = str(stripped_path)
        reroll_args.output_path = str(Path(output_dir).resolve())
        reroll_args.start_time = s_ms
        reroll_args.end_time = e_ms
        reroll_args.add_to_beatmap = True
        reroll_args.overwrite_reference_beatmap = False
        reroll_args.export_osz = False
        reroll_sec = {**sec, "difficulty": new_diff}
        _apply_section_conditions(reroll_args, reroll_sec)
        reroll_seed = base_seed + 101 * attempt
        reroll_args.seed = reroll_seed
        if hasattr(inference, "setup_inference_environment"):
            inference.setup_inference_environment(reroll_seed)

        generation_config, beatmap_config = inference.get_config(reroll_args)
        t0 = time.perf_counter()
        _res, cand_path = inference.generate(
            reroll_args,
            audio_path=reroll_args.audio_path,
            beatmap_path=reroll_args.beatmap_path,
            output_path=reroll_args.output_path,
            generation_config=generation_config,
            beatmap_config=beatmap_config,
            model=model,
            tokenizer=tokenizer,
            timing_model=model,
            timing_tokenizer=tokenizer,
            verbose=False,
            logger=logger,
        )
        elapsed = time.perf_counter() - t0
        cand_path = Path(cand_path).resolve()
        if not cand_path.is_file():
            continue
        cand_path, _cleanup = _prepare_generated_map(
            cand_path, cleanup=section_cleanup, label=f"anti-inv-{attempt}",
        )
        cand_text = cand_path.read_text(encoding="utf-8-sig")
        cand_text, _ = sanitize_zero_length_model_holds(cand_text, error_context=f"anti-inv-post-{attempt}")
        cand_notes = parse_osu(cand_text)["notes"]
        cand_strain, cand_nps, cand_count = _estimate_section_strain(cand_notes, s_ms, e_ms)
        cand_rosu = _measure_section_rosu_sr(cand_text, cand_notes, s_ms, e_ms, keys) if use_rosu else None
        after_sr = calibrate_sr(cand_strain, cand_rosu) if cand_count >= 4 else None

        before_sr = row["measured_sr"]
        rel_target = row["relative_target"]
        if reason == "chorus_below_high_diff_floor":
            if use_rosu and cand_rosu is not None and row["rosu_sr"] is not None:
                accepted = cand_count >= 4 and float(cand_rosu) > float(row["rosu_sr"]) + 0.10
            else:
                accepted = cand_count >= 4 and float(cand_strain) > float(row["strain"]) + 0.8
        elif reason in ("final_chorus_not_peak", "later_chorus_easier_than_earlier"):
            accepted = after_sr is not None and cand_count >= 4 and after_sr > before_sr + 0.10
        elif reason in ("early_chorus_overshot_later_chorus", "pre_chorus_harder_than_chorus"):
            accepted = after_sr is not None and cand_count >= 4 and after_sr < before_sr - 0.10
        else:
            accepted = (
                after_sr is not None
                and cand_count >= 4
                and (after_sr - before_sr) * desired_delta > 0
                and abs(after_sr - rel_target) + 0.08 < abs(before_sr - rel_target)
            )
        reroll_entry = {
            "section_index": idx + 1,
            "role": row["role"],
            "start_ms": s_ms,
            "end_ms": e_ms,
            "reason": reason,
            "old_difficulty": old_diff,
            "new_difficulty": new_diff,
            "before_sr": before_sr,
            "after_sr": round(after_sr, 3) if after_sr is not None else None,
            "before_nps": row["nps"],
            "after_nps": cand_nps,
            "accepted": accepted,
            "elapsed_seconds": round(elapsed, 2),
        }
        report["rerolls"].append(reroll_entry)
        if accepted:
            current_chart = cand_path
            report["rerolls_accepted"] += 1
            row["measured_sr"] = round(after_sr, 3)
            row["rosu_sr"] = round(float(cand_rosu), 3) if cand_rosu is not None else row["rosu_sr"]
            row["strain"] = round(float(cand_strain), 4)
            row["nps"] = cand_nps
            if idx < len(section_results):
                section_results[idx]["difficulty"] = new_diff
                section_results[idx]["anti_inversion_rerolled"] = True
                section_results[idx]["map"] = str(cand_path)

    report["sections"] = measured
    return current_chart, report


def generate_section_passes(
    inference,
    args,
    model,
    tokenizer,
    passes,
    *,
    audio_path,
    reference_chart,
    output_dir,
    dropout_rescue=None,
    section_cleanup=None,
    column_temperature_adapter=None,
    anti_inversion=None,
):
    """Run multiple feeds/maps in sequence without releasing the loaded model."""
    if not isinstance(passes, list) or not passes:
        raise ValueError("V32 section worker requires at least one pass")
    current_chart = Path(reference_chart).resolve()
    pass_reports = []
    flat_sections = []
    anti_inversion_report = None
    started = time.perf_counter()
    for index, pass_data in enumerate(passes, start=1):
        if not isinstance(pass_data, dict):
            raise ValueError(f"Pass {index} must be an object")
        name = pass_data.get("name", f"pass-{index}")
        if not isinstance(name, str) or not name:
            raise ValueError(f"Pass {index} has an invalid name")
        feed = Path(pass_data.get("audio_path") or audio_path).resolve()
        reference = pass_data.get("reference_chart")
        if reference in (None, "previous"):
            pass_reference = current_chart
        else:
            pass_reference = Path(reference).resolve()
        sequence = generate_section_sequence(
            inference,
            args,
            model,
            tokenizer,
            pass_data.get("sections"),
            audio_path=feed,
            reference_chart=pass_reference,
            output_dir=output_dir,
            section_cleanup=section_cleanup,
            column_temperature_adapter=column_temperature_adapter,
        )
        current_chart = Path(sequence["map"]).resolve()
        section_reports = [dict(section, pass_name=name) for section in sequence["sections"]]
        if (name == "main" and isinstance(anti_inversion, dict)
                and anti_inversion.get("enabled")):
            current_chart, anti_inversion_report = _run_anti_inversion_rerolls(
                inference,
                args,
                model,
                tokenizer,
                pass_data.get("sections") or [],
                section_reports,
                current_chart=current_chart,
                audio_path=feed,
                output_dir=Path(output_dir).resolve(),
                anti_inversion=anti_inversion,
                section_cleanup=section_cleanup,
                column_temperature_adapter=column_temperature_adapter,
            )
        flat_sections.extend(section_reports)
        pass_reports.append({
            "name": name,
            "audio_path": str(feed),
            "reference_chart": str(pass_reference),
            "map": str(current_chart),
            "sections": section_reports,
            "generation_elapsed_seconds": sequence["generation_elapsed_seconds"],
        })
    dropout_report = None
    vocal_merge_report = None
    if dropout_rescue and dropout_rescue.get("enabled"):
        import numpy as np
        from manialab.domain import export_osu, parse_osu
        from manialab.v32_charts import sanitize_zero_length_model_holds
        from manialab.v32_vocal_fusion import (
            detect_abnormal_dropouts,
            merge_vocal_gap_fill,
            splice_inpainted_segment,
        )

        vocal_merge = dropout_rescue.get("vocal_merge")
        main_pass = next((row for row in pass_reports if row["name"] == "main"), None)
        if main_pass is None:
            raise ValueError("V32 main pass is missing")
        main_chart = Path(main_pass["map"]).read_text(encoding="utf-8-sig")
        main_chart, main_hold_repair = sanitize_zero_length_model_holds(
            main_chart, error_context="single-load main pass",
        )
        sanitized_main_path = Path(output_dir).resolve() / "main-sanitized.osu"
        sanitized_main_path.write_text(main_chart, encoding="utf-8-sig")
        current_chart = sanitized_main_path
        if vocal_merge:
            vocal_pass = next(
                (row for row in pass_reports if row["name"] == vocal_merge["pass_name"]),
                None,
            )
            if vocal_pass is None:
                raise ValueError("V32 vocal merge pass is missing")
            vocal_chart = Path(vocal_pass["map"]).read_text(encoding="utf-8-sig")
            vocal_chart, vocal_hold_repair = sanitize_zero_length_model_holds(
                vocal_chart, error_context="single-load vocal pass",
            )
            main_parsed = parse_osu(main_chart)
            vocal_parsed = parse_osu(vocal_chart)
            vocal_samples = np.load(vocal_merge["samples_path"], allow_pickle=False)
            merged_notes, vocal_merge_report = merge_vocal_gap_fill(
                main_parsed["notes"],
                vocal_parsed["notes"],
                vocal_samples,
                vocal_merge["sample_rate"],
                keys=vocal_merge["keycount"],
                bpm=vocal_merge["bpm"],
                offset_ms=vocal_merge["offset_ms"],
                division=vocal_merge["division"],
                preserve_active_vocal_holds=bool(
                    vocal_merge.get("preserve_active_vocal_holds", False)
                ),
            )
            merged_chart = export_osu(
                merged_notes,
                vocal_merge["keycount"],
                None,
                original=main_chart,
                version="V32 same-load vocal gap-fill",
            )
            merged_path = Path(output_dir).resolve() / "vocal-merged.osu"
            merged_path.write_text(merged_chart, encoding="utf-8-sig")
            current_chart = merged_path
            vocal_merge_report = vocal_merge_report | {
                "main_zero_length_holds_repaired": main_hold_repair["downgraded"],
                "vocal_zero_length_holds_repaired": vocal_hold_repair["downgraded"],
            }

        samples = np.load(dropout_rescue["samples_path"], allow_pickle=False)
        base_chart = Path(current_chart).read_text(encoding="utf-8-sig")
        parsed_base = parse_osu(base_chart)
        dropout_rows = detect_abnormal_dropouts(
            parsed_base["notes"],
            samples,
            dropout_rescue["sample_rate"],
            duration_ms=dropout_rescue["duration_ms"],
            min_gap_ms=3000,
            max_segments=3,
        )
        dropout_report = {
            "detected_segments": len(dropout_rows),
            "repaired_segments": 0,
            "inserted_objects": 0,
            "main_zero_length_holds_repaired": main_hold_repair["downgraded"],
            "segments": [],
            "execution": "same_loaded_model_worker",
        }
        for index, gap in enumerate(dropout_rows, start=1):
            core_start = int(gap["core_start_ms"])
            core_end = int(gap["core_end_ms"])
            region_start = max(0, core_start - 1000)
            region_end = min(dropout_rescue["duration_ms"], core_end + 1000)
            if region_end <= region_start:
                continue
            section_args = copy.deepcopy(args)
            section_args.audio_path = str(Path(audio_path).resolve())
            section_args.beatmap_path = str(Path(current_chart).resolve())
            section_args.output_path = str(Path(output_dir).resolve())
            section_args.start_time = region_start
            section_args.end_time = region_end
            section_args.add_to_beatmap = True
            section_args.overwrite_reference_beatmap = False
            section_args.export_osz = False
            section_args.lookback = 0.0
            section_args.timeshift_bias = min(
                1.5, max(float(dropout_rescue["timeshift_bias"]), 0.8),
            )
            generation_config, beatmap_config = inference.get_config(section_args)
            patch_started = time.perf_counter()
            _result, patch_path = inference.generate(
                section_args,
                audio_path=section_args.audio_path,
                beatmap_path=section_args.beatmap_path,
                output_path=section_args.output_path,
                generation_config=generation_config,
                beatmap_config=beatmap_config,
                model=model,
                tokenizer=tokenizer,
                timing_model=model,
                timing_tokenizer=tokenizer,
                verbose=False,
                logger=inference.get_default_logger(),
            )
            patch_path = Path(patch_path).resolve()
            if not patch_path.is_file():
                raise FileNotFoundError(f"V32 dropout patch {index} did not write its beatmap")
            patch_path, patch_cleanup = _prepare_generated_map(
                patch_path,
                cleanup=section_cleanup,
                label=f"dropout-{index}",
            )
            patch_chart = patch_path.read_text(encoding="utf-8-sig")
            patch_chart, patch_hold_repair = sanitize_zero_length_model_holds(
                patch_chart, error_context=f"single-load dropout patch {index}",
            )
            patch_notes = parse_osu(patch_chart)["notes"]
            base_ids = {(note.start, note.end, note.lane) for note in parsed_base["notes"]}
            patch_candidates = [
                note for note in patch_notes
                if (note.start, note.end, note.lane) not in base_ids
            ]
            merged, splice = splice_inpainted_segment(
                parsed_base["notes"],
                patch_candidates,
                core_start_ms=core_start,
                core_end_ms=core_end,
                keys=dropout_rescue["keycount"],
            )
            merged_chart = export_osu(
                merged,
                dropout_rescue["keycount"],
                None,
                original=patch_chart,
                version="V32 same-load dropout rescue",
            )
            merged_path = Path(output_dir).resolve() / f"dropout-merged-{index}.osu"
            merged_path.write_text(merged_chart, encoding="utf-8-sig")
            current_chart = merged_path
            parsed_base = parse_osu(merged_chart)
            dropout_report["repaired_segments"] += bool(splice["inserted_objects"])
            dropout_report["inserted_objects"] += splice["inserted_objects"]
            dropout_report["segments"].append({
                **gap,
                "context_start_ms": region_start,
                "context_end_ms": region_end,
                "timeshift_bias": section_args.timeshift_bias,
                "lookback": 0.0,
                "difficulty": section_args.difficulty,
                "zero_length_holds_repaired": patch_hold_repair["downgraded"],
                "boundary_cleanup": patch_cleanup,
                "elapsed_seconds": time.perf_counter() - patch_started,
                "splice": splice,
            })
    return {
        "map": str(current_chart),
        "passes": pass_reports,
        "vocal_merge": vocal_merge_report,
        "dropout_inpaint": dropout_report,
        "anti_inversion": anti_inversion_report,
        "sections": flat_sections,
        "generation_elapsed_seconds": time.perf_counter() - started,
    }


def run_request(request_path: str | Path) -> dict:
    request_path = Path(request_path).resolve()
    request = json.loads(request_path.read_text(encoding="utf-8"))
    mapper_repo = Path(request["mapper_repo"]).resolve()
    inference_path = mapper_repo / "inference.py"
    if not inference_path.is_file():
        raise FileNotFoundError(f"Mapperatorinator inference.py is missing: {inference_path}")
    app_root = request.get("app_root")
    candidate_roots = []
    if app_root:
        candidate_roots.append(Path(app_root).resolve())
    bundled_worker_src = Path(__file__).resolve().parents[1] / "worker_src"
    if (bundled_worker_src / "manialab" / "v32_charts.py").is_file():
        candidate_roots.append(bundled_worker_src.resolve())
    for root_dir in reversed(candidate_roots):
        if str(root_dir) not in sys.path:
            sys.path.insert(0, str(root_dir))
    if str(mapper_repo) not in sys.path:
        sys.path.insert(0, str(mapper_repo))
    os.chdir(mapper_repo)

    import inference
    from config import InferenceConfig
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    # Preserve upstream top_p / temperature sampling.
    column_temperature_adapter = None

    config_dir = mapper_repo / "configs" / "inference"
    overrides = [
        item for item in request["overrides"]
        if not item.startswith("hydra.")
    ]
    with initialize_config_dir(version_base="1.1", config_dir=str(config_dir)):
        composed = compose(config_name=request["config_name"], overrides=overrides)
    config = OmegaConf.merge(OmegaConf.structured(InferenceConfig), composed)
    # Hydra owns this runtime node; the application only needs the typed
    # inference fields, but OmegaConf.to_object still requires it resolved.
    OmegaConf.update(config, "hydra", {}, force_add=True)
    args = OmegaConf.to_object(config)
    inference.compile_args(args)
    inference.setup_inference_environment(args.seed)

    load_started = time.perf_counter()
    model, tokenizer = inference.load_model_with_server(
        args.model_path,
        args.train,
        args.device,
        max_batch_size=args.max_batch_size,
        use_server=False,
        precision=args.precision,
        attn_implementation=args.attn_implementation,
        lora_path=args.lora_path,
        gamemode=args.gamemode,
        auto_select_gamemode_model=args.auto_select_gamemode_model,
        fast_decoder_loop=args.fast_decoder_loop,
    )
    model_load_seconds = time.perf_counter() - load_started

    passes = request.get("passes") or [{
        "name": "main",
        "audio_path": request["audio_path"],
        "reference_chart": request["reference_chart"],
        "sections": request["sections"],
    }]
    result = generate_section_passes(
        inference,
        args,
        model,
        tokenizer,
        passes,
        audio_path=request["audio_path"],
        reference_chart=request["reference_chart"],
        output_dir=request["output_dir"],
        dropout_rescue=request.get("dropout_rescue"),
        section_cleanup=request.get("section_cleanup"),
        column_temperature_adapter=column_temperature_adapter,
        anti_inversion=request.get("anti_inversion"),
    )
    result.update({
        "model_load_seconds": model_load_seconds,
        "model_variant": request["model_variant"],
        "device": str(args.device),
        "model_load_count": 1,
        "column_temperature_compatibility": (
            {"installed": True, **column_temperature_adapter.snapshot()}
            if column_temperature_adapter is not None
            else {"installed": False, "reason": "disabled_for_upstream_sampling_fidelity"}
        ),
    })
    report_path = Path(request["output_dir"]).resolve() / "section-report.json"
    report_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    run_request(args.request)


if __name__ == "__main__":
    from worker_lifetime import watch_parent

    watch_parent()
    main()
