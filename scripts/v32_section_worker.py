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
    from manialab.v32_column_temperature import sampling_scope

    return sampling_scope(args)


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
    }


def _prepare_generated_map(path, *, cleanup, label):
    if cleanup is None:
        return Path(path).resolve(), {"enabled": False}
    from manialab.v32_charts import (
        clean_snapped_model_collisions,
        sanitize_zero_length_model_holds,
        snap_chart_to_grid,
    )

    path = Path(path).resolve()
    original = path.read_text(encoding="utf-8-sig")
    chart, hold_repair = sanitize_zero_length_model_holds(
        original, error_context=f"section worker {label}",
    )
    report = {"enabled": True, "zero_length_holds_repaired": hold_repair["downgraded"]}
    chart, snap_report = snap_chart_to_grid(
        chart,
        bpm=cleanup["bpm"],
        offset_ms=cleanup["offset_ms"],
        division=cleanup["division"],
    )
    chart, collision_report = clean_snapped_model_collisions(
        chart,
        model_keys=cleanup["keycount"],
        grid_step_ms=60_000 / cleanup["bpm"] / cleanup["division"],
        preserve_ln_endpoints=True,
    )
    report["grid_snap"] = snap_report
    report["collision_cleanup"] = collision_report
    if chart == original:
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
):
    """Run multiple feeds/maps in sequence without releasing the loaded model."""
    if not isinstance(passes, list) or not passes:
        raise ValueError("V32 section worker requires at least one pass")
    current_chart = Path(reference_chart).resolve()
    pass_reports = []
    flat_sections = []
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

    # Preserve upstream top_p / temperature sampling by default; only install
    # the experimental column-temperature logits patch when explicitly requested.
    column_temperature_adapter = None
    if request.get("enable_column_temperature_patch"):
        from manialab.v32_column_temperature import install_column_temperature

        column_temperature_adapter = install_column_temperature(inference)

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
