"""Modular V32 generation pipeline (replaces the monolithic build_v32_operation)."""
from __future__ import annotations

import copy
from pathlib import Path
import shutil
import tempfile
import time
import uuid

import numpy as np

from ..arrange import layout_metrics, parameters
from ..arrange_config import DEFAULT_KEY_LAYOUTS, TOROSU_PLAYSTYLES
from ..audio_cache import sha256_file
from ..candidate_identity import new_candidate_id
from ..domain import Note, export_osu, upstream_events, validate
from ..ln_patterns import analyze_ln_patterns
from ..mania_schema import SCULPTURAL_REARRANGE_MODES
from ..media_cache import v32_skeleton_key
from ..task_errors import UserVisibleTaskError
from ..timing import grid_report
from ..v32_charts import (
    _format_sections,
    _set_field,
    align_ln_tails_to_musical_grid,
    clean_snapped_model_collisions,
    enforce_minimum_ln_gap,
    sanitize_zero_length_model_holds,
    sections,
    snap_chart_to_grid,
    trim_air_ln_tails,
)
from ..v32_phrase_composer import count_unresolved_release_collisions, measure_release_metrics
from ..v32_structure_arc import add_kiai_timing_points
from ..v32_timing import clock_from_timing_points
from ..v32_vocal_boost import write_vocal_gap_feed
from ..v32_vocal_fusion import (
    merge_vocal_gap_fill,
    splice_inpainted_segment,
)
from .postprocess import (
    _analyze_torosu_metrics,
    _compose_ranked_phrase_chart,
    _dynamic_v32_sections,
    _has_production_section_worker,
    _ln_gap_repairs_preserve_short_long_buckets,
    _mixed_audio_rms,
    _repair_native_collisions,
    _resolve_lane_overlaps_on_grid,
    _run_sculptural_rearrange_with_fallback,
    _separation_energy,
    _structure_arc_stems,
    _surgical_release_handover,
    detect_leak_radar_bookmarks,
)


def _build_creation_notes(structure_arc: dict, notes, target_keys: int, options: dict, tempo: dict) -> list[dict]:
    """Produce timestamped structured notes for playback jump-to-section UI."""
    items = []
    for segment in (structure_arc or {}).get("segments", [])[:12]:
        start_ms = int(round(float(segment.get("start_ms", 0) or 0)))
        end_ms = int(round(float(segment.get("end_ms", start_ms) or start_ms)))
        label = str(segment.get("label") or segment.get("role") or "段落")
        seg_notes = [n for n in notes if start_ms <= int(n.start) < max(start_ms + 1, end_ms)]
        holds = sum(1 for n in seg_notes if getattr(n, "hold", False) or int(n.end) > int(n.start))
        ln_pct = round(100 * holds / max(1, len(seg_notes))) if seg_notes else 0
        items.append({
            "time_ms": max(0, start_ms),
            "section": label,
            "title": f"{label} · {target_keys}K 编排",
            "detail": (
                f"共 {len(seg_notes)} 个物件，LN 占比 {ln_pct}% · BPM {tempo['bpm']:.1f}"
                + (f" · 方向：{options['style_preset']}" if options.get("style_preset") else "")
            ),
        })
    if not items:
        holds = sum(1 for n in notes if getattr(n, "hold", False) or int(n.end) > int(n.start))
        ln_pct = round(100 * holds / max(1, len(notes))) if notes else 0
        items.append({
            "time_ms": max(0, int(round(float(tempo.get("offset", 0) or 0)))),
            "section": "整曲",
            "title": f"整曲 · {target_keys}K 概览",
            "detail": f"共 {len(notes)} 个物件，LN 占比 {ln_pct}% · BPM {tempo['bpm']:.1f}",
        })
    return items


def _routes_module():
    from .. import v32_routes
    return v32_routes


def _validate_metadata(payload: dict) -> dict[str, str]:
    raw_metadata = payload.get("metadata", {})
    if not isinstance(raw_metadata, dict) or set(raw_metadata) - {"creator", "version_suffix"}:
        raise ValueError("V32 谱面元数据必须只包含 creator 与 version_suffix")
    creator = raw_metadata.get("creator", "ManiaLab")
    version_suffix = raw_metadata.get("version_suffix", "")
    if (not isinstance(creator, str) or not creator.strip()
            or len(creator.strip()) > 64 or any(ord(char) < 32 for char in creator)):
        raise ValueError("统一谱师名必须为 1–64 个可见字符")
    if (not isinstance(version_suffix, str) or len(version_suffix) > 48
            or any(ord(char) < 32 for char in version_suffix)):
        raise ValueError("预设版本后缀不能超过 48 个可见字符")
    return {
        "creator": creator.strip(),
        "version_suffix": version_suffix.strip(),
    }


def _resolve_energy_envelope(
    *,
    separator,
    audio_path: Path,
    work: Path,
    source_sha256: str,
    vocal_boost,
    decoded_samples: np.ndarray,
    progress,
    cancelled,
) -> tuple[np.ndarray, dict, str, int]:
    energy_sample_rate = 22050
    if separator.status().get("available"):
        progress(3, "准备六声部 RMS 能量校验")
        energy, separation_report = _separation_energy(
            separator,
            audio_path,
            work / ("v32-separation-" + source_sha256[:16]),
            source_sha256,
            progress,
            cancelled,
        )
        return energy, separation_report, "six_stem_rms", energy_sample_rate
    if (isinstance(vocal_boost.stems, dict)
            and isinstance(vocal_boost.stems.get("vocals"), np.ndarray)
            and vocal_boost.stems["vocals"].size > 0):
        progress(3, "复用 Demucs 分轨声部包络保护人声长条")
        stem_arrays = [
            arr.astype(np.float32, copy=False)
            for key, arr in vocal_boost.stems.items()
            if key in ("vocals", "other", "drums", "bass", "piano")
            and isinstance(arr, np.ndarray) and arr.ndim == 1 and arr.size > 0
        ]
        length = min(len(arr) for arr in stem_arrays)
        stem_energy = np.zeros(length, dtype=np.float32)
        for arr in stem_arrays:
            stem_energy += np.square(arr[:length], dtype=np.float32)
        np.sqrt(stem_energy, out=stem_energy)
        return (
            stem_energy,
            {
                "audio_sha256": source_sha256,
                "model": vocal_boost.report.get("demucs_model"),
                "model_sha256": vocal_boost.report.get("demucs_model_sha256"),
                "profile": "demucs_four_stem_rms",
            },
            "demucs_four_stem_rms",
            int(vocal_boost.sample_rate),
        )
    progress(3, "便携轻量模式：从原混音计算 RMS 能量包络")
    return (
        _mixed_audio_rms(decoded_samples),
        {
            "audio_sha256": source_sha256,
            "model": None,
            "model_sha256": None,
            "profile": "mixed_rms_fallback",
        },
        "mixed_audio_rms",
        energy_sample_rate,
    )


def _run_v32_inference(
    *,
    engine,
    deps,
    options: dict,
    payload: dict,
    model_keys: int,
    target_keys: int,
    strategy: str,
    auto_timing_fallback: bool,
    local_timing: bool,
    tempo: dict,
    duration_ms: int,
    decoded_samples: np.ndarray,
    vocal_boost,
    reference_path: Path,
    reference_parts: dict,
    work: Path,
    run_path: Path,
    run: dict,
    progress,
    cancelled,
) -> tuple[dict, str, dict, dict, dict | None]:
    inference_audio_path = vocal_boost.inference_path

    def infer_audio(
        feed_path,
        *,
        difficulty_value,
        bias_value,
        start_ms=0,
        end_ms=None,
        lookback=None,
        message_prefix="",
    ):
        inference_path = work / ("v32-inference-" + uuid.uuid4().hex[:12])
        run["inference_paths"].append(inference_path)

        def inference_progress(percent, message):
            progress(percent, f"{message_prefix}{message}" if message_prefix else message)

        return engine.generate(
            model_variant=options["model_variant"],
            audio_path=feed_path,
            reference_chart=reference_path,
            output_dir=inference_path,
            keycount=model_keys,
            target_keycount=target_keys,
            generation_strategy=strategy,
            torosu_density=options["torosu_density"],
            torosu_keep_jacks=options["torosu_keep_jacks"],
            torosu_ln_mode=options["torosu_ln_mode"],
            preset=options["preset"],
            difficulty=difficulty_value,
            cfg_scale=options["cfg_scale"],
            hold_note_ratio=options["hold_note_ratio"],
            mania_column_temperature=1.0,
            descriptors=options["descriptors"],
            negative_descriptors=options["negative_descriptors"],
            year=options["year"],
            key_style="auto",
            mapper_style="auto",
            mapper_id=None,
            symmetrical=False,
            force_lora_descriptors=False,
            timing_source=options["engine_timing_source"],
            auto_timing_fallback=auto_timing_fallback,
            timeshift_bias=bias_value,
            lookback=lookback,
            start_ms=start_ms,
            end_ms=end_ms,
            lora_path=None,
            device="auto",
            progress=inference_progress,
            cancelled=cancelled,
        )

    preliminary_redlines = [
        line for line in reference_parts.get("TimingPoints", []) if line.strip()
    ]
    worker_structure_arc = None
    dynamic_sections = []
    if local_timing:
        worker_structure_arc = deps.analyze_structure_arc(
            _structure_arc_stems(vocal_boost.stems),
            mixed_audio=decoded_samples,
            sample_rate=22050,
            timing_points=preliminary_redlines,
            bpm=tempo["bpm"],
            offset_ms=tempo["offset"],
            meter=tempo.get("meter", 4),
            duration_ms=duration_ms,
        )
        dynamic_sections = _dynamic_v32_sections(
            worker_structure_arc,
            duration_ms=duration_ms,
            difficulty=options["difficulty"],
            hold_note_ratio=options["hold_note_ratio"],
            pattern_composer_mode=options["pattern_composer_mode"],
            descriptors=options["descriptors"],
            lora_active=False,
            force_lora_descriptors=False,
            year=options["year"],
        )
        arc_overrides = options.get("section_arc_overrides")
        if arc_overrides and dynamic_sections:
            for sec in dynamic_sections:
                s_mid = 0.5 * (float(sec.get("start_ms", 0)) + float(sec.get("end_ms", 0)))
                match = next(
                    (ov for ov in arc_overrides if ov["start_ms"] <= s_mid <= ov["end_ms"]),
                    None,
                )
                if match is None:
                    continue
                base_d = sec.get("difficulty", options["difficulty"])
                if base_d is not None:
                    sec["difficulty"] = round(max(1.0, min(15.0, float(base_d) + float(match["difficulty_delta"]))), 3)
                match_ln = match.get("hold_note_ratio")
                if match_ln is not None:
                    base_ln = sec.get("hold_note_ratio", options["hold_note_ratio"])
                    if base_ln is None:
                        sec["hold_note_ratio"] = round(max(0.12, min(0.85, float(match_ln))), 3)
                    else:
                        sec["hold_note_ratio"] = round(max(0.12, min(0.85, 0.5 * float(base_ln) + 0.5 * float(match_ln))), 3)

    from ..v32_engine import V32Engine

    runtime_status = engine.status() if isinstance(engine, V32Engine) else {}
    runtime_python = runtime_status.get("runtime_python")
    worker_used = (
        _has_production_section_worker(engine, V32Engine)
        and isinstance(runtime_python, str)
        and Path(runtime_python).is_file()
        and runtime_status.get("source_available") is True
        and runtime_status.get("available") is True
        and local_timing
        and len(dynamic_sections) >= 2
    )
    if worker_used:
        inference_path = work / ("v32-section-inference-" + uuid.uuid4().hex[:12])
        run["inference_paths"].append(inference_path)
        additional_passes = []
        vocal_merge = None
        vocal_samples = vocal_boost.stems.get("vocals")
        if (options["vocal_gap_fill"] and isinstance(vocal_samples, np.ndarray)
                and vocal_samples.size):
            gap_feed = run_path / "vocal-gap-feed.wav"
            write_vocal_gap_feed(vocal_boost.stems, output_path=gap_feed)
            worker_vocal_samples_path = run_path / "vocal-gap-samples.npy"
            np.save(worker_vocal_samples_path, vocal_samples, allow_pickle=False)
            additional_passes.append({
                "name": "vocal_gap_fill",
                "audio_path": str(gap_feed),
                "reference_chart": str(reference_path),
                "sections": [{
                    "start_ms": 0,
                    "end_ms": duration_ms,
                    "role": "vocal_gap_fill",
                    "difficulty": min(options["difficulty"], 4.5) if options["difficulty"] is not None else 4.0,
                    "timeshift_bias": min(1.0, max(options["timeshift_bias"] + .3, .6)),
                    "lookback": 0.5,
                }],
            })
            vocal_merge = {
                "pass_name": "vocal_gap_fill",
                "samples_path": str(worker_vocal_samples_path),
                "sample_rate": vocal_boost.sample_rate,
                "keycount": model_keys,
                "bpm": tempo["bpm"],
                "offset_ms": tempo["offset"],
                "division": tempo["division"],
                "preserve_active_vocal_holds": True,
            }
        worker_mixed_samples_path = run_path / "dropout-mix.npy"
        np.save(worker_mixed_samples_path, decoded_samples, allow_pickle=False)
        dropout_rescue = {
            "enabled": True,
            "samples_path": str(worker_mixed_samples_path),
            "sample_rate": 22050,
            "duration_ms": duration_ms,
            "keycount": model_keys,
            "timeshift_bias": min(1.5, max(options["timeshift_bias"] + .4, .8)),
            "vocal_merge": vocal_merge,
        }
        inference = engine.generate_sections(
            model_variant=options["model_variant"],
            audio_path=inference_audio_path,
            reference_chart=reference_path,
            output_dir=inference_path,
            keycount=model_keys,
            sections=dynamic_sections,
            additional_passes=additional_passes,
            dropout_rescue=dropout_rescue,
            section_cleanup={
                "bpm": tempo["bpm"],
                "offset_ms": tempo["offset"],
                "division": tempo["division"],
                "keycount": model_keys,
                "musical_grid": bool(options["musical_grid"]),
            },
            anti_inversion=(
                {
                    "enabled": True,
                    "max_rerolls": 4,
                    "keycount": model_keys,
                    "min_chorus_stars": 6.6,
                    "min_chorus_strain": 22.5,
                }
                if (
                    options.get("preset") == "high_diff_release"
                    or options.get("style_preset") == "high_diff_release"
                    or (options.get("difficulty") is not None and float(options["difficulty"]) >= 9.0)
                )
                else {
                    "enabled": True,
                    "max_rerolls": 3,
                    "keycount": model_keys,
                }
            ),
            difficulty=options["difficulty"],
            hold_note_ratio=options["hold_note_ratio"],
            cfg_scale=options["cfg_scale"],
            mania_column_temperature=1.0,
            lora_path=None,
            descriptors=options["descriptors"],
            negative_descriptors=options["negative_descriptors"],
            year=options["year"],
            key_style="auto",
            mapper_style="auto",
            mapper_id=None,
            preset=options["preset"],
            torosu_ln_mode=options["torosu_ln_mode"],
            symmetrical=False,
            positive_descriptors=None,
            negative_filters_enabled=False,
            force_lora_descriptors=False,
            timeshift_bias=options["timeshift_bias"],
            progress=progress,
            cancelled=cancelled,
        )
    else:
        inference = infer_audio(
            inference_audio_path,
            difficulty_value=options["difficulty"],
            bias_value=options["timeshift_bias"],
        )

    if cancelled():
        raise InterruptedError("已取消，原有候选已保留")
    raw_chart = Path(inference["map"]).read_text(encoding="utf-8-sig")
    log_path = inference.get("log") or run["inference_paths"][-1] / "inference.log"
    labels = options.get("descriptors")
    label_text = "未注入" if labels is None else ", ".join(labels) or "空列表"
    negative_labels = options.get("negative_descriptors")
    negative_label_text = (
        "未注入" if negative_labels is None else ", ".join(negative_labels) or "空列表"
    )
    error_context = (
        f"模型：{options['model_variant']}；"
        f"正向标签：{label_text}；负向标签：{negative_label_text}；"
        f"year：{options.get('year')}；BPM：{tempo['bpm']}"
    )
    raw_hit_objects = sections(raw_chart).get("HitObjects")
    if raw_hit_objects is None or not any(line.strip() for line in raw_hit_objects):
        raise UserVisibleTaskError(
            "V32 本次没有生成任何 HitObjects。"
            f"{error_context}。请检查音频或调整参数后重试。",
            log_path=log_path,
        )
    raw_chart, main_hold_repair = sanitize_zero_length_model_holds(
        raw_chart,
        error_context=error_context,
    )
    vocal_anti_leak = {
        "enabled": options["vocal_gap_fill"],
        "requested_timeshift_bias": options["timeshift_bias"],
        "vocal_boost": dict(vocal_boost.report),
        "vocal_gap_fill": (
            inference.get("vocal_merge")
            if worker_used and inference.get("vocal_merge") is not None
            else {"enabled": options["vocal_gap_fill"], "inserted_objects": 0}
        ),
        "dropout_inpaint": (
            inference.get("dropout_inpaint")
            if worker_used and inference.get("dropout_inpaint") is not None
            else {"detected_segments": 0, "repaired_segments": 0,
                  "inserted_objects": 0, "segments": []}
        ),
    }
    if worker_used:
        vocal_anti_leak["section_worker"] = {
            "enabled": True,
            "model_load_count": inference.get("model_load_count"),
            "sections": inference.get("sections", []),
            "passes": inference.get("passes", []),
            "elapsed_seconds": inference.get("elapsed_seconds"),
            "generation_elapsed_seconds": inference.get("generation_elapsed_seconds"),
            "peak_rss_bytes": inference.get("peak_rss_bytes"),
        }
    if (not worker_used and options["vocal_gap_fill"]
            and isinstance(vocal_boost.stems.get("vocals"), np.ndarray)):
        gap_feed = run_path / "vocal-gap-feed.wav"
        write_vocal_gap_feed(vocal_boost.stems, output_path=gap_feed)
        vocal_inference = infer_audio(
            gap_feed,
            difficulty_value=min(options["difficulty"], 4.5) if options["difficulty"] is not None else 4.0,
            bias_value=min(1.0, max(options["timeshift_bias"] + .3, .6)),
            message_prefix="双路人声补洞 · ",
        )
        vocal_chart = Path(vocal_inference["map"]).read_text(encoding="utf-8-sig")
        vocal_chart, vocal_hold_repair = sanitize_zero_length_model_holds(
            vocal_chart,
            error_context=error_context + "；双路纯人声补洞输出",
        )
        vocal_parsed = deps.parse_osu(vocal_chart)
        if vocal_parsed["keys"] != model_keys:
            raise ValueError(
                f"V32 人声补洞输出应为 {model_keys}K，实际为 {vocal_parsed['keys']}K"
            )
        main_notes = deps.parse_osu(raw_chart)["notes"]
        merged_notes, merge_report = merge_vocal_gap_fill(
            main_notes,
            vocal_parsed["notes"],
            vocal_boost.stems["vocals"],
            vocal_boost.sample_rate,
            keys=model_keys,
            bpm=tempo["bpm"],
            offset_ms=tempo["offset"],
            division=tempo["division"],
            preserve_active_vocal_holds=True,
        )
        raw_chart = export_osu(
            merged_notes, model_keys, None, original=raw_chart,
            version=f"V32 {options['model_variant']} vocal gap-fill",
        )
        vocal_anti_leak["vocal_gap_fill"] = merge_report | {
            "enabled": True,
            "zero_length_holds_repaired": vocal_hold_repair["downgraded"],
            "inference_seconds": vocal_inference.get("elapsed_seconds"),
            "inference_peak_rss_bytes": vocal_inference.get("peak_rss_bytes"),
            "timeshift_bias": min(1.0, max(options["timeshift_bias"] + .3, .6)),
            "difficulty": min(options["difficulty"], 4.5),
        }
        dropout_rows = deps.detect_abnormal_dropouts(
            deps.parse_osu(raw_chart)["notes"],
            decoded_samples,
            22050,
            duration_ms=round(len(decoded_samples) * 1000 / 22050),
            min_gap_ms=3000,
            max_segments=3,
        )
        dropout_report = vocal_anti_leak["dropout_inpaint"]
        dropout_report["detected_segments"] = len(dropout_rows)
        current_notes = deps.parse_osu(raw_chart)["notes"]
        for index, gap in enumerate(dropout_rows):
            if cancelled():
                raise InterruptedError("已取消断片局部自救，原有候选已保留")
            region_start = max(0, int(gap["core_start_ms"]) - 1000)
            region_end = min(
                round(len(decoded_samples) * 1000 / 22050),
                int(gap["core_end_ms"]) + 1000,
            )
            if region_end <= region_start:
                continue
            patch = infer_audio(
                inference_audio_path,
                difficulty_value=options["difficulty"],
                bias_value=min(1.5, max(options["timeshift_bias"] + .4, .8)),
                start_ms=region_start,
                end_ms=region_end,
                lookback=0.0,
                message_prefix=f"断片自救 {index + 1}/{len(dropout_rows)} · ",
            )
            patch_chart = Path(patch["map"]).read_text(encoding="utf-8-sig")
            patch_chart, patch_hold_repair = sanitize_zero_length_model_holds(
                patch_chart,
                error_context=error_context + f"；断片局部重绘 {index + 1}/{len(dropout_rows)}",
            )
            patch_parsed = deps.parse_osu(patch_chart)
            if patch_parsed["keys"] != model_keys:
                raise ValueError(
                    f"断片局部重绘输出应为 {model_keys}K，实际为 {patch_parsed['keys']}K"
                )
            current_notes, splice_report = splice_inpainted_segment(
                current_notes,
                patch_parsed["notes"],
                core_start_ms=int(gap["core_start_ms"]),
                core_end_ms=int(gap["core_end_ms"]),
                keys=model_keys,
            )
            if splice_report.get("inserted_objects"):
                raw_chart = export_osu(
                    current_notes, model_keys, None, original=raw_chart,
                    version=f"V32 {options['model_variant']} dropout inpaint",
                )
            dropout_report["segments"].append({
                **gap,
                "context_start_ms": region_start,
                "context_end_ms": region_end,
                "lookback": 0.0,
                "timeshift_bias": min(1.5, max(options["timeshift_bias"] + .4, .8)),
                "inference_seconds": patch.get("elapsed_seconds"),
                "zero_length_holds_repaired": patch_hold_repair["downgraded"],
                "splice": splice_report,
            })
            dropout_report["repaired_segments"] += bool(splice_report.get("inserted_objects"))
            dropout_report["inserted_objects"] += splice_report.get("inserted_objects", 0)

    return inference, raw_chart, main_hold_repair, vocal_anti_leak, worker_structure_arc


def _materialize_target_keyset(
    *,
    deps,
    target_keys: int,
    key_layout: str,
    model_keys: int,
    pre_conversion_notes: list,
    model_mother_chart: str,
    reference: str,
    all_bookmarks: list[int],
    options: dict,
    strategy: str,
    tempo: dict,
    red_timing_points: list[str],
    local_timing: bool,
    timing_source: str,
    structure_arc: dict,
    analysis: dict,
    torosu_density: str,
    retain_model_7k: bool,
    is_sculptural_rearrange: bool,
    pre_conversion_report: dict,
    pre_conversion_ranked_report: dict,
    pre_conversion_paragraph_guard: dict,
    native_gap_report: dict | None,
    reused_model_inference: bool,
    resolve_bookmarks=None,
    cancelled,
) -> dict:
    """Convert/rearrange, validate, measure, and report one target keycount."""
    torosu_key_layout = (
        key_layout if key_layout in TOROSU_PLAYSTYLES else DEFAULT_KEY_LAYOUTS[target_keys]
    )
    playstyle = TOROSU_PLAYSTYLES[torosu_key_layout]
    sculpt_report = None
    layout_repair_report = None

    if is_sculptural_rearrange:
        converted_notes, sculpt_report, repair_report = _run_sculptural_rearrange_with_fallback(
            pre_conversion_notes,
            target_keys=target_keys,
            model_keys=model_keys,
            options=options,
            tempo=tempo,
            timing_points=red_timing_points,
            structure_report=structure_arc,
            analysis=analysis,
            repair_fn=deps.repair_release_handovers,
        )
        post_torosu_handover = sculpt_report["release_handover"]
        version_label = (
            f"V32 {options['model_variant']} · {options['pattern_composer_mode']} · {target_keys}K"
            if reused_model_inference
            else f"V32 {options['model_variant']} · {options['pattern_composer_mode']}"
        )
        converted = export_osu(
            converted_notes,
            target_keys,
            None,
            original=model_mother_chart,
            version=version_label,
        )
    elif retain_model_7k:
        converted = model_mother_chart
        repair_report = {
            "reassigned": False,
            "objects_before": len(deps.parse_osu(model_mother_chart)["notes"]),
            "objects_after": len(deps.parse_osu(model_mother_chart)["notes"]),
            "preserved_model_7k": True,
        }
        torosu_density = "none"
        converted_notes = deps.parse_osu(converted)["notes"]
        converted_notes, post_torosu_handover = _surgical_release_handover(
            converted_notes,
            keycount=target_keys,
            options=options,
            tempo=tempo,
            timing_points=red_timing_points,
            repair_fn=deps.repair_release_handovers,
        )
        converted_notes, post_torosu_fallback = _resolve_lane_overlaps_on_grid(
            converted_notes,
            keycount=target_keys,
            tempo=tempo,
            timing_points=red_timing_points,
        )
        if post_torosu_fallback["applied"]:
            post_torosu_handover["fallback_overlap_cleanup"] = post_torosu_fallback
        post_torosu_validation = validate(converted_notes, target_keys)
        if not post_torosu_validation["valid"]:
            raise ValueError(
                "Torosu 键型转换后的放手碰撞无法安全接力："
                + post_torosu_validation["issues"][0]
            )
        converted = export_osu(
            converted_notes, target_keys, None, original=converted,
            version=f"V32 {options['model_variant']} · {strategy} surgical handover",
        )
    else:
        repaired_chart, repair_report = _repair_native_collisions(
            model_mother_chart, model_keys, cancelled=cancelled,
        )
        converted = deps.convert_osu_text(
            repaired_chart,
            target_keys,
            playstyle=playstyle,
            density=torosu_density,
            keep_jacks=options["torosu_keep_jacks"],
            strict=True,
            cancelled=cancelled,
        )
        converted_notes = deps.parse_osu(converted)["notes"]
        converted_notes, post_torosu_handover = _surgical_release_handover(
            converted_notes,
            keycount=target_keys,
            options=options,
            tempo=tempo,
            timing_points=red_timing_points,
            repair_fn=deps.repair_release_handovers,
        )
        converted_notes, post_torosu_fallback = _resolve_lane_overlaps_on_grid(
            converted_notes,
            keycount=target_keys,
            tempo=tempo,
            timing_points=red_timing_points,
        )
        if post_torosu_fallback["applied"]:
            post_torosu_handover["fallback_overlap_cleanup"] = post_torosu_fallback
        post_torosu_validation = validate(converted_notes, target_keys)
        if not post_torosu_validation["valid"]:
            prefix = (
                f"Torosu {target_keys}K 放手碰撞无法安全接力："
                if reused_model_inference
                else "Torosu 键型转换后的放手碰撞无法安全接力："
            )
            raise ValueError(prefix + post_torosu_validation["issues"][0])
        handover_version = (
            f"V32 {options['model_variant']} · {target_keys}K surgical handover"
            if reused_model_inference
            else f"V32 {options['model_variant']} · {strategy} surgical handover"
        )
        converted = export_osu(
            converted_notes, target_keys, None, original=converted,
            version=handover_version,
        )

    initial_torosu = _analyze_torosu_metrics(
        converted,
        keys=target_keys,
        playstyle=playstyle,
        optional=is_sculptural_rearrange,
        analyze_fn=deps.analyze_osu_text,
        parse_fn=deps.parse_osu,
    )
    postprocess_report = copy.deepcopy(pre_conversion_report)
    postprocess_report["post_torosu_surgical_handover"] = post_torosu_handover
    if sculpt_report is not None:
        ranked_composer_report = {
            **copy.deepcopy(pre_conversion_ranked_report),
            "mode": options["pattern_composer_mode"],
            "status": "applied",
            "sculptural": sculpt_report,
        }
        postprocess_report["mother_chart_composer"] = ranked_composer_report
    else:
        ranked_composer_report = copy.deepcopy(pre_conversion_ranked_report)
        if not reused_model_inference:
            postprocess_report["mother_chart_composer"] = ranked_composer_report
            postprocess_report["torosu_target_rewrite"] = False
            postprocess_report["ranked_structure_motifs"] = pre_conversion_report.get(
                "ranked_structure_motifs", {},
            )

    if resolve_bookmarks is not None:
        all_bookmarks, reference = resolve_bookmarks(converted_notes)

    version_name = (
        f"V32 {options['model_variant']} · {strategy}"
        + (f" · {options['preset']}" if options["preset"] else "")
    )
    output_text = export_osu(
        converted_notes,
        target_keys,
        None,
        original=reference,
        bookmarks=all_bookmarks,
        version=version_name,
    )
    output_text, minimum_ln_gap_report = enforce_minimum_ln_gap(
        output_text,
        division=tempo["division"],
        allow_fl_n=options["torosu_ln_mode"] == "fln",
        musical_grid=bool(options.get("musical_grid", False)),
    )
    minimum_ln_gap_report["short_long_buckets_preserved"] = (
        True
        if not (
            minimum_ln_gap_report.get("gaps_repaired")
            or minimum_ln_gap_report.get("holds_downgraded_to_taps")
        )
        else _ln_gap_repairs_preserve_short_long_buckets(
            minimum_ln_gap_report, bpm=tempo["bpm"],
        )
    )
    if not reused_model_inference and native_gap_report is not None:
        minimum_ln_gap_report["pre_layout"] = native_gap_report

    notes = deps.parse_osu(output_text)["notes"]
    ranked_polish_report = copy.deepcopy(ranked_composer_report)
    final_handover = ranked_polish_report.setdefault("final_handover", {})
    final_handover["unresolved_ln_collisions"] = count_unresolved_release_collisions(
        notes,
        bpm=tempo["bpm"],
        offset_ms=tempo["offset"],
        timing_points=red_timing_points,
    )
    final_handover["final_minimum_gap_violations"] = minimum_ln_gap_report.get(
        "violations_after",
    )

    from ..v32_difficulty import measure_osu_chart

    star_measurement = measure_osu_chart(output_text)
    report = validate(notes, target_keys)
    if not report["valid"]:
        err_prefix = (
            f"V32/Torosu 输出未通过 {target_keys}K 结构校验："
            if reused_model_inference
            else "V32/Torosu 输出未通过结构校验："
        )
        raise ValueError(err_prefix + report["issues"][0])

    beat_ms = 60000 / tempo["bpm"]
    report["grid"] = grid_report(
        notes,
        tempo,
        timing_points=red_timing_points,
        musical_grid=bool(options["musical_grid"]),
    )
    ranked_polish_report["release_metrics"] = measure_release_metrics(
        notes, bpm=tempo["bpm"], timing_points=red_timing_points,
        offset_ms=tempo["offset"], keys=target_keys,
    )
    ranked_polish_report["off_grid"] = report["grid"]["off_grid"]
    if not local_timing:
        report["grid"].update({
            "native_timing": True,
            "timing_source": timing_source,
            "validation": "native_redline_grid",
        })
    if report["grid"]["off_grid"]:
        label = f"V32/Torosu {target_keys}K 输出存在未落拍物件" if reused_model_inference else "V32/Torosu 输出存在未落拍物件"
        raise ValueError(
            f"{label}，未保存候选："
            f"{report['grid']['off_grid']} 个端点，"
            f"最大偏差 {report['grid']['max_error_ms']}ms"
        )
    report["layout"] = layout_metrics(notes, target_keys, beat_ms, key_layout=key_layout)
    report["ln_patterns"] = analyze_ln_patterns(notes, target_keys, beat_ms, key_layout=key_layout)

    analyzed_torosu = _analyze_torosu_metrics(
        output_text,
        keys=target_keys,
        playstyle=playstyle,
        optional=is_sculptural_rearrange,
        analyze_fn=deps.analyze_osu_text,
        parse_fn=deps.parse_osu,
    )
    torosu_report = {
        **repair_report,
        **({"target_layout": layout_repair_report} if layout_repair_report else {}),
        "density": torosu_density,
        **({"retained_model_7k": True} if retain_model_7k else {}),
        "keep_jacks": options["torosu_keep_jacks"],
        "ln_mode": options["torosu_ln_mode"],
        "target_keys": target_keys,
        "playstyle": playstyle,
        "key_layout": key_layout,
        **analyzed_torosu,
    }
    torosu_report["pill_before_postprocess"] = initial_torosu.get("pill_count", 0)
    torosu_report["pill_after_postprocess"] = torosu_report.get("pill_count", 0)
    torosu_report["playstyle"] = playstyle
    torosu_report["key_layout"] = key_layout

    return {
        "notes": notes,
        "output_text": output_text,
        "report": report,
        "torosu_report": torosu_report,
        "postprocess_report": postprocess_report,
        "ranked_polish_report": ranked_polish_report,
        "minimum_ln_gap_report": minimum_ln_gap_report,
        "star_measurement": star_measurement,
    }


def build_v32_operation(
    pid,
    payload,
    *,
    projects,
    current_audio,
    engine,
    resources,
    separator,
    requested_tempo,
    calibration_enabled=True,
    deps=None,
    media_cache=None,
):
    """Create the single-project V32 operation used by both single and batch routes."""
    deps = deps if deps is not None else _routes_module()
    if not isinstance(payload, dict):
        raise ValueError("V32 请求必须为 JSON 对象")
    options, timing_confirmed = deps._request_options(payload, engine)
    metadata = _validate_metadata(payload)

    def result_reports(result):
        reports = result.get("reports") if isinstance(result, dict) else None
        if isinstance(reports, list) and reports:
            return [report for report in reports if isinstance(report, dict)]
        report = result.get("report") if isinstance(result, dict) else None
        return [report] if isinstance(report, dict) else []

    def result_measurement(result):
        measured = [
            report.get("v32", {}).get("star_measurement")
            for report in result_reports(result)
            if isinstance(report.get("v32"), dict)
            and isinstance(report["v32"].get("star_measurement"), dict)
        ]
        if not measured:
            raise ValueError("V32 候选未提供本地星级测量")
        return {
            "stars": sum(float(item["stars"]) for item in measured) / len(measured),
            "ln_ratio": sum(float(item["ln_ratio"]) for item in measured) / len(measured),
        }

    def complete_calibration(initial_result, state, original_variants, task_progress, cancelled):
        del original_variants, state, cancelled
        task_progress(100, "V32 候选已生成")
        return initial_result

    if not engine.status().get("available"):
        raise ValueError("Mapperatorinator V32 推理环境未就绪")
    resources = Path(resources)
    run = {"inference_paths": []}

    def cleanup(_committed=False):
        run_path = run.get("path")
        inference_paths = run.get("inference_paths", [])
        if not inference_paths and run.get("inference_path") is not None:
            inference_paths = [run["inference_path"]]
        for inference_path in inference_paths:
            if inference_path.exists() and (
                    _committed or not (inference_path / "inference.log").is_file()):
                shutil.rmtree(inference_path)
        if run_path is not None and run_path.exists():
            shutil.rmtree(run_path)

    def operation(state, progress, cancelled):
        task_progress = progress
        original_variants = copy.deepcopy(state.get("variants", []))
        draw_count = options.get("draw_count", 1)
        if calibration_enabled and draw_count > 1:
            all_ids = []
            all_reports = []
            all_keysets = []
            base_seed = options.get("variation_seed")
            if base_seed is None:
                base_seed = int(time.time() * 1000) % 1_000_000
            for take_idx in range(1, draw_count + 1):
                if cancelled():
                    raise InterruptedError("已取消，原有候选已保留")
                take_payload = {
                    **payload,
                    "draw_count": 1,
                    "variation_seed": base_seed + take_idx - 1,
                }
                take_op = build_v32_operation(
                    pid, take_payload, projects=projects, current_audio=current_audio,
                    engine=engine, resources=resources, separator=separator,
                    requested_tempo=requested_tempo, calibration_enabled=False, deps=deps,
                )
                completed = False
                try:
                    take_res = take_op(
                        state,
                        lambda percent, message, idx=take_idx: task_progress(
                            round(((idx - 1) * 100 + percent) / draw_count),
                            f"第 {idx}/{draw_count} 版 · {message}",
                        ),
                        cancelled,
                    )
                    completed = True
                finally:
                    take_op.cleanup(_committed=completed)
                take_ids = list(take_res.get("candidate_ids") or ([take_res["candidate_id"]] if take_res.get("candidate_id") else []))
                id_set = set(take_ids)
                for variant in state.get("variants", []):
                    if variant.get("candidate_id") in id_set:
                        variant["take_index"] = take_idx
                        meta = dict(variant.get("metadata") or {})
                        suffix = str(meta.get("version_suffix") or "").strip()
                        take_label = f"Take {take_idx}"
                        if take_label not in suffix:
                            meta["version_suffix"] = f"{suffix} {take_label}".strip()
                        variant["metadata"] = meta
                all_ids.extend(take_ids)
                all_reports.extend(take_res.get("reports") or [])
                all_keysets.extend(take_res.get("keysets") or [])
            task_progress(100, f"已完成 {draw_count} 版抽卡生成")
            result = {
                "candidate_ids": all_ids,
                "keysets": all_keysets,
                "reports": all_reports,
                "draw_count": draw_count,
            }
            if len(all_ids) == 1:
                result["candidate_id"] = all_ids[0]
                result["report"] = all_reports[0] if all_reports else {}
            return result
        requested_keysets = options.get("keysets") or [options["keys"]]
        if len(requested_keysets) > 1 and options["generation_strategy"] != "7k_to_torosu":
            candidate_ids = []
            reports = []
            for index, keycount in enumerate(requested_keysets):
                if cancelled():
                    raise InterruptedError("已取消，原有候选已保留")
                child_payload = {
                    **payload,
                    "keys": keycount,
                    "key_layout": DEFAULT_KEY_LAYOUTS[keycount],
                }
                child_payload.pop("keysets", None)
                child = build_v32_operation(
                    pid, child_payload, projects=projects, current_audio=current_audio,
                    engine=engine, resources=resources, separator=separator,
                    requested_tempo=requested_tempo,
                    calibration_enabled=False,
                    deps=deps,
                )
                completed = False

                def child_progress(percent, message, *, item_index=index):
                    progress(
                        round((item_index * 100 + percent) / len(requested_keysets)),
                        f"{keycount}K · {message}",
                    )

                try:
                    result = child(state, child_progress, cancelled)
                    completed = True
                finally:
                    child.cleanup(_committed=completed)
                candidate_ids.append(result["candidate_id"])
                reports.append(result.get("report", {}))
            return complete_calibration(
                {"candidate_ids": candidate_ids, "reports": reports},
                state,
                original_variants,
                task_progress,
                cancelled,
            )

        if state.get("mode") != "audio":
            raise ValueError("V32 生成仅支持音频项目")
        analysis = state.get("analysis")
        if not isinstance(analysis, dict):
            raise ValueError("请先完成音频分析")
        if type(analysis.get("revision")) is not int or analysis["revision"] < 3:
            raise ValueError("该项目采音结果过旧，请重新分析后生成 V32 候选")
        audio_path = current_audio(state)
        if not audio_path.is_file():
            raise ValueError("项目音频文件不存在")
        source_sha256 = sha256_file(audio_path, cancelled=cancelled)
        if source_sha256 != deps._analysis_audio_sha256(analysis):
            raise ValueError("当前音频与分析音频不一致，请重新分析")

        tempo = requested_tempo(payload, state)
        fast_timing_only = bool(analysis.get("fast_timing_only"))
        timing_source = options["timing_source"]
        local_timing = timing_source == "local_timing"
        timing_gate_bypassed = (
            local_timing
            and not bool((analysis.get("tempo") or {}).get("stable", False))
            and timing_confirmed
        )
        if (
            local_timing
            and not bool((analysis.get("tempo") or {}).get("stable", False))
            and not timing_confirmed
        ):
            raise ValueError(
                "当前自动 Timing 未通过稳定性检查。请先校准 BPM / Offset，"
                "或勾选“允许按当前 BPM / Offset 继续”后重试"
            )
        timing_fallback = None
        auto_timing_fallback = False
        if cancelled():
            raise InterruptedError("已取消，原有候选已保留")

        target_keys = options["keys"]
        model_keys = options["model_keycount"]
        strategy = options["generation_strategy"]
        key_layout = options["key_layout"]
        prefs = parameters({
            **(state.get("settings") if isinstance(state.get("settings"), dict) else {}),
            "keys": target_keys,
            "key_layout": key_layout,
            "layout_engine": "torosu" if key_layout in TOROSU_PLAYSTYLES else "beam",
            "torosu_keep_jacks": options["torosu_keep_jacks"],
            "torosu_density": options["torosu_density"],
        })
        project_path = projects.path(pid)
        work = project_path
        work.mkdir(parents=True, exist_ok=True)
        run_path = Path(tempfile.mkdtemp(prefix="v32-", dir=work))
        run["path"] = run_path
        preview = run_path / "preview.wav"
        decoded_samples = deps.decode(audio_path, run_path, cancelled=cancelled)
        if cancelled():
            raise InterruptedError("已取消，原有候选已保留")

        bpm_mult = int(options.get("v32_bpm_multiplier", 1) or 1)
        infer_tempo = {**tempo, "bpm": float(tempo["bpm"]) * bpm_mult} if bpm_mult > 1 else tempo

        template = resources / "vendor" / "mapperatorinator" / "template.osu"
        placeholder_time = max(0, round(tempo["offset"]))
        song_duration_ms = max(placeholder_time, round(len(decoded_samples) * 1000 / 22050))
        reference = export_osu(
            [Note(song_duration_ms, song_duration_ms, 0, id="timing-context-placeholder")],
            model_keys,
            template,
            title=state.get("title", "Untitled"),
            artist=state.get("artist", "Unknown"),
            audio=preview.name,
            bpm=tempo["bpm"],
            offset=tempo["offset"],
            meter=tempo.get("meter", 4),
            version=f"V32 timing context {model_keys}K",
        )
        reference_parts = sections(reference)
        reference_parts["Editor"] = _set_field(
            reference_parts.get("Editor", []), "BeatDivisor", str(tempo["division"]),
        )
        reference = _format_sections(reference_parts)
        reference_path = run_path / "timing-context.osu"
        reference_path.write_text(reference, encoding="utf-8")

        if bpm_mult > 1:
            infer_ref = export_osu(
                [Note(song_duration_ms, song_duration_ms, 0, id="timing-context-placeholder")],
                model_keys,
                template,
                title=state.get("title", "Untitled"),
                artist=state.get("artist", "Unknown"),
                audio=preview.name,
                bpm=infer_tempo["bpm"],
                offset=tempo["offset"],
                meter=tempo.get("meter", 4),
                version=f"V32 timing context {model_keys}K x{bpm_mult}",
            )
            infer_ref_parts = sections(infer_ref)
            infer_ref_parts["Editor"] = _set_field(
                infer_ref_parts.get("Editor", []), "BeatDivisor", str(tempo["division"]),
            )
            infer_ref = _format_sections(infer_ref_parts)
            infer_reference_path = run_path / f"timing-context-x{bpm_mult}.osu"
            infer_reference_path.write_text(infer_ref, encoding="utf-8")
        else:
            infer_ref_parts = reference_parts
            infer_reference_path = reference_path

        progress(2, "准备 V32 人声凸显喂耳音频")
        vocal_boost = deps.prepare_vocal_boost(
            audio_path,
            mode=options["vocal_boost_mode"],
            cache_root=work,
            output_dir=run_path / "vocal-feed",
            resources=resources,
            python=getattr(engine, "python", None),
            model_cache_root=projects.root.parent / "models" / "demucs",
            gap_fill=options["vocal_gap_fill"],
            progress=progress,
            cancelled=cancelled,
        )
        energy, separation_report, energy_source, energy_sample_rate = _resolve_energy_envelope(
            separator=separator,
            audio_path=audio_path,
            work=work,
            source_sha256=source_sha256,
            vocal_boost=vocal_boost,
            decoded_samples=decoded_samples,
            progress=progress,
            cancelled=cancelled,
        )
        if cancelled():
            raise InterruptedError("已取消，原有候选已保留")

        duration_ms = round(len(decoded_samples) * 1000 / 22050)
        skeleton_cached = False
        skeleton_key = None
        use_skeleton_cache = media_cache is not None and options.get("variation_seed") is None
        if use_skeleton_cache:
            skeleton_key = v32_skeleton_key(
                model_variant=options["model_variant"],
                model_keys=model_keys,
                bpm=tempo["bpm"],
                offset_ms=tempo["offset"],
                division=tempo["division"],
                timing_source=timing_source,
                difficulty=options["difficulty"],
                hold_note_ratio=options["hold_note_ratio"],
                vocal_boost_mode=options["vocal_boost_mode"],
                key_style=options.get("key_style", "auto"),
                descriptors=options.get("descriptors"),
                negative_descriptors=options.get("negative_descriptors"),
                cfg_scale=options.get("cfg_scale", 1.0),
                timeshift_bias=options.get("timeshift_bias", 0.4),
                v32_bpm_multiplier=bpm_mult,
                musical_grid=bool(options.get("musical_grid", False)),
                torosu_ln_mode=options.get("torosu_ln_mode", "keep"),
            )
            cached_skel = media_cache.get_v32_skeleton(source_sha256, skeleton_key)
            if isinstance(cached_skel, dict) and isinstance(cached_skel.get("raw_chart"), str):
                progress(80, "命中全局 V32 节奏骨架缓存")
                inference = dict(cached_skel.get("inference") or {})
                raw_chart = cached_skel["raw_chart"]
                hold_repair = dict(cached_skel.get("hold_repair") or {})
                vocal_anti_leak = dict(cached_skel.get("vocal_anti_leak") or {})
                worker_structure_arc = cached_skel.get("worker_structure_arc")
                skeleton_cached = True
        if not skeleton_cached:
            inference, raw_chart, hold_repair, vocal_anti_leak, worker_structure_arc = _run_v32_inference(
                engine=engine,
                deps=deps,
                options=options,
                payload=payload,
                model_keys=model_keys,
                target_keys=target_keys,
                strategy=strategy,
                auto_timing_fallback=auto_timing_fallback,
                local_timing=local_timing,
                tempo=infer_tempo,
                duration_ms=duration_ms,
                decoded_samples=decoded_samples,
                vocal_boost=vocal_boost,
                reference_path=infer_reference_path,
                reference_parts=infer_ref_parts,
                work=work,
                run_path=run_path,
                run=run,
                progress=progress,
                cancelled=cancelled,
            )
            if use_skeleton_cache and skeleton_key is not None:
                media_cache.put_v32_skeleton(
                    source_sha256,
                    skeleton_key,
                    {
                        "raw_chart": raw_chart,
                        "inference": {
                            "model_variant": inference.get("model_variant"),
                            "model_revision": inference.get("model_revision"),
                            "device": inference.get("device") or inference.get("device_plan"),
                            "fast_decoder_loop_active": bool(inference.get("fast_decoder_loop_active", False)),
                            "elapsed_seconds": inference.get("elapsed_seconds"),
                            "peak_rss_bytes": inference.get("peak_rss_bytes"),
                            "anti_inversion": inference.get("anti_inversion"),
                        },
                        "hold_repair": hold_repair,
                        "vocal_anti_leak": vocal_anti_leak,
                        "worker_structure_arc": worker_structure_arc,
                    },
                    title=state.get("title"),
                )

        parsed_model = deps.parse_osu(raw_chart)
        if parsed_model["keys"] != model_keys:
            raise ValueError(f"V32 输出应为 {model_keys}K，实际为 {parsed_model['keys']}K")
        red_timing_points = (
            [line for line in parsed_model["timing"] if line.strip()]
            if not local_timing
            else [line for line in reference_parts.get("TimingPoints", []) if line.strip()]
        )
        tempo = clock_from_timing_points(
            red_timing_points,
            tempo,
            source="manual" if local_timing else timing_source,
        )
        structure_arc = worker_structure_arc if worker_structure_arc is not None else deps.analyze_structure_arc(
            _structure_arc_stems(vocal_boost.stems),
            mixed_audio=decoded_samples,
            sample_rate=22050,
            timing_points=red_timing_points,
            bpm=tempo["bpm"],
            offset_ms=tempo["offset"],
            meter=tempo.get("meter", 4),
            duration_ms=duration_ms,
        )
        native_timing_points, kiai_report = add_kiai_timing_points(
            red_timing_points, structure_arc, enabled=options["auto_kiai"],
        )
        reference_parts["TimingPoints"] = list(native_timing_points)
        reference = _format_sections(reference_parts)

        if not local_timing:
            native_chart, native_gap_report = enforce_minimum_ln_gap(
                raw_chart, division=tempo["division"],
                allow_fl_n=options["torosu_ln_mode"] == "fln",
            )
            snapped = native_chart
            grid_snap = {"enabled": False, "reason": "v32_native_resnap_events"}
            collision_grid_step = 1.0
        else:
            snapped, grid_snap = snap_chart_to_grid(
                raw_chart,
                bpm=tempo["bpm"],
                offset_ms=tempo["offset"],
                division=tempo["division"],
                musical_grid=bool(options["musical_grid"]),
            )
            native_gap_report = None
            collision_grid_step = 60000 / tempo["bpm"] / tempo["division"]
        snapped, collision_cleanup = clean_snapped_model_collisions(
            snapped,
            model_keys=model_keys,
            grid_step_ms=collision_grid_step,
            preserve_ln_endpoints=True,
        )
        snapped_notes, pretrim_handover = _surgical_release_handover(
            deps.parse_osu(snapped)["notes"],
            keycount=model_keys,
            options=options,
            tempo=tempo,
            timing_points=red_timing_points,
            repair_fn=deps.repair_release_handovers,
        )
        snapped_notes, pretrim_overlap_fallback = _resolve_lane_overlaps_on_grid(
            snapped_notes, keycount=model_keys, tempo=tempo, timing_points=red_timing_points,
        )
        if pretrim_overlap_fallback["applied"]:
            pretrim_handover["fallback_overlap_cleanup"] = pretrim_overlap_fallback
        snapped = export_osu(
            snapped_notes, model_keys, None, original=snapped,
            version=f"V32 {options['model_variant']} pre-trim handover",
        )
        if native_gap_report is None:
            snapped_parts = sections(snapped)
            snapped_parts["TimingPoints"] = list(red_timing_points)
            snapped = _format_sections(snapped_parts)
            snapped, pretrim_handover["minimum_ln_gap"] = enforce_minimum_ln_gap(
                snapped, division=tempo["division"],
                allow_fl_n=options["torosu_ln_mode"] == "fln",
                musical_grid=bool(options.get("musical_grid", False)),
            )
        else:
            pretrim_handover["minimum_ln_gap"] = native_gap_report
        snapped_notes = deps.parse_osu(snapped)["notes"]
        snapped_notes, pretrim_postgap_fallback = _resolve_lane_overlaps_on_grid(
            snapped_notes, keycount=model_keys, tempo=tempo, timing_points=red_timing_points,
        )
        if pretrim_postgap_fallback["applied"]:
            pretrim_handover["post_gap_overlap_cleanup"] = pretrim_postgap_fallback
        pretrim_validation = validate(snapped_notes, model_keys)
        if not pretrim_validation["valid"]:
            raise ValueError("V32 拍格碰撞无法安全接力：" + pretrim_validation["issues"][0])
        snapped = export_osu(
            snapped_notes, model_keys, None, original=snapped,
            version=f"V32 {options['model_variant']} pre-trim handover",
        )

        progress(93, "按声部 RMS 检查空气 LN 尾部")
        trimmed, trim_report = trim_air_ln_tails(
            snapped,
            energy,
            energy_sample_rate,
            grid_bpm=tempo["bpm"] if local_timing else None,
            grid_offset_ms=tempo["offset"],
            grid_division=tempo["division"],
            native_timing_grid=not local_timing,
        )
        if options["torosu_ln_mode"] != "keep":
            progress(94, f"应用 Torosu {options['torosu_ln_mode']} LN 形状")
            trimmed = deps.ln_shape_osu_text(trimmed, options["torosu_ln_mode"])
            if options["musical_grid"] and local_timing:
                trimmed = align_ln_tails_to_musical_grid(
                    trimmed, bpm=tempo["bpm"], offset_ms=tempo["offset"],
                )
        if cancelled():
            raise InterruptedError("已取消，原有候选已保留")

        model_mother_chart = trimmed
        model_mother_notes = deps.parse_osu(model_mother_chart)["notes"]
        pre_conversion_notes = list(model_mother_notes)
        pre_conversion_report = {}
        model_mother_chart = export_osu(
            pre_conversion_notes, model_keys, None, original=model_mother_chart,
            version=f"V32 {options['model_variant']} · {strategy} mother chart",
        )
        is_sculptural_rearrange = options["pattern_composer_mode"] in SCULPTURAL_REARRANGE_MODES
        if is_sculptural_rearrange:
            pre_conversion_ranked_report = {
                "mode": options["pattern_composer_mode"],
                "status": "delegated_to_sculptural_rearrange",
                "objects_before": len(pre_conversion_notes),
            }
        else:
            pre_conversion_notes, pre_conversion_ranked_report = _compose_ranked_phrase_chart(
                pre_conversion_notes,
                options=options,
                stems=vocal_boost.stems,
                sample_rate=vocal_boost.sample_rate,
                tempo=tempo,
                timing_points=red_timing_points,
                keycount=model_keys,
                structure_report=structure_arc,
                compose_fn=deps.compose_ranked_phrases,
                repair_fn=deps.repair_release_handovers,
            )
            model_mother_chart = export_osu(
                pre_conversion_notes, model_keys, None, original=model_mother_chart,
                version=f"V32 {options['model_variant']} · {strategy} mother chart",
            )

        torosu_density = options["torosu_density"]
        if options["preset"] is None and strategy in ("native_10k", "native"):
            torosu_density = "none"
        retain_model_7k = (
            not is_sculptural_rearrange
            and len(requested_keysets) > 1
            and strategy == "7k_to_torosu"
            and target_keys == model_keys == 7
        )
        primary_torosu_density = "none" if retain_model_7k else torosu_density

        # Leak radar bookmarks are computed once from the primary candidate notes.
        section_bookmarks = [
            int(round(segment["start_ms"]))
            for segment in structure_arc.get("segments", [])[1:]
            if isinstance(segment.get("start_ms"), (int, float))
            and 0 < segment["start_ms"] < structure_arc.get("duration_ms", 0)
        ]
        reference_parts = sections(reference)
        editor_values = []
        for line in reference_parts.get("Editor", []):
            key, delimiter, value = line.partition(":")
            if delimiter and key.strip().casefold() == "bookmarks":
                editor_values.extend(
                    int(item) for item in value.split(",")
                    if item.strip().isdigit()
                    and 0 < int(item.strip()) < structure_arc.get("duration_ms", 0)
                )
        leak_radar_report = {"bookmarks": [], "threshold_rms": 0.0, "examined_gaps": 0}
        all_bookmarks = sorted(set(editor_values + section_bookmarks))

        def _resolve_primary_bookmarks(converted_notes):
            nonlocal leak_radar_report, all_bookmarks, reference
            if options["leak_radar"]:
                leak_radar_report = detect_leak_radar_bookmarks(
                    decoded_samples, 22050, converted_notes,
                )
            else:
                leak_radar_report = {"bookmarks": [], "threshold_rms": 0.0, "examined_gaps": 0}
            all_bookmarks = sorted(set(
                editor_values + section_bookmarks + leak_radar_report["bookmarks"]
            ))
            bookmark_limit = 3 if duration_ms <= 60_000 else 10
            if len(all_bookmarks) > bookmark_limit:
                preferred = sorted(set(section_bookmarks + leak_radar_report["bookmarks"]))
                all_bookmarks = sorted(set(preferred[:bookmark_limit]))
            reference_parts["Editor"] = _set_field(
                reference_parts.get("Editor", []), "Bookmarks", ",".join(map(str, all_bookmarks)),
            )
            reference = _format_sections(reference_parts)
            return all_bookmarks, reference

        primary_materialized = _materialize_target_keyset(
            deps=deps,
            target_keys=target_keys,
            key_layout=key_layout,
            model_keys=model_keys,
            pre_conversion_notes=pre_conversion_notes,
            model_mother_chart=model_mother_chart,
            reference=reference,
            all_bookmarks=all_bookmarks,
            options=options,
            strategy=strategy,
            tempo=tempo,
            red_timing_points=red_timing_points,
            local_timing=local_timing,
            timing_source=timing_source,
            structure_arc=structure_arc,
            analysis=analysis,
            torosu_density=primary_torosu_density,
            retain_model_7k=retain_model_7k,
            is_sculptural_rearrange=is_sculptural_rearrange,
            pre_conversion_report=pre_conversion_report,
            pre_conversion_ranked_report=pre_conversion_ranked_report,
            pre_conversion_paragraph_guard={},
            native_gap_report=native_gap_report,
            reused_model_inference=False,
            resolve_bookmarks=_resolve_primary_bookmarks,
            cancelled=cancelled,
        )

        notes = primary_materialized["notes"]
        report = primary_materialized["report"]
        torosu_report = primary_materialized["torosu_report"]
        creation_notes = _build_creation_notes(structure_arc, notes, target_keys, options, tempo)
        report["v32"] = {
            "model_variant": inference["model_variant"],
            "model_revision": inference["model_revision"],
            "generation_strategy": strategy,
            "preset": options["preset"],
            "style_preset": options["style_preset"],
            "director_prompt": options["director_prompt"],
            "difficulty": options["difficulty"],
            "cfg_scale": options["cfg_scale"],
            "timeshift_bias": options["timeshift_bias"],
            "vocal_boost_mode": options["vocal_boost_mode"],
            "ranked_polish_mode": options["ranked_polish_mode"],
            "pattern_composer_mode": options["pattern_composer_mode"],
            "auto_kiai_enabled": options["auto_kiai"],
            "timing_source": timing_source,
            "timing_fallback": timing_fallback,
            "timing_generator": "super" if timing_source == "v32_super" else "local_timing",
            "timing_points": len(red_timing_points),
            "ranked_structure_arc": structure_arc,
            "structure_bookmarks": section_bookmarks,
            "auto_kiai": kiai_report,
            "descriptors": list(options["descriptors"]) if options["descriptors"] is not None else None,
            "negative_descriptors": (
                list(options["negative_descriptors"])
                if options["negative_descriptors"] is not None else None
            ),
            "year": options["year"],
            "star_measurement": primary_materialized["star_measurement"],
            "fast_timing_only": fast_timing_only,
            "fast_timing_only_ignored_for_clock": not local_timing and fast_timing_only,
            "timing_confidence_gate_bypassed": bool(timing_gate_bypassed),
            "audio_input": "original_source",
            "inference_audio_input": (
                "original_source" if vocal_boost.report.get("effective_mode") == "off"
                else vocal_boost.report.get("effective_mode", "original_source")
            ),
            "model_keycount": model_keys,
            "target_keys": target_keys,
            "device": inference.get("device") or inference.get("device_plan"),
            "fast_decoder_loop_active": bool(inference.get("fast_decoder_loop_active", False)),
            "upstream_audio_preprocessing": "16 kHz mono (Mapperatorinator model input)",
            "elapsed_seconds": inference.get("elapsed_seconds"),
            "peak_rss_bytes": inference.get("peak_rss_bytes"),
            "hold_repair": hold_repair,
            "grid_snap": grid_snap,
            "minimum_ln_gap": primary_materialized["minimum_ln_gap_report"],
            "collision_cleanup": collision_cleanup,
            "pretrim_surgical_handover": pretrim_handover,
            "postprocess": primary_materialized["postprocess_report"],
            "energy_trim": trim_report,
            "energy_source": energy_source,
            "anti_inversion": inference.get("anti_inversion"),
            "vocal_anti_leak": vocal_anti_leak,
            "ranked_polish": primary_materialized["ranked_polish_report"],
            "leak_radar": {
                "enabled": options["leak_radar"],
                "bookmarks_written": len(leak_radar_report["bookmarks"]),
                "bookmarks": leak_radar_report["bookmarks"],
                "threshold_rms": leak_radar_report["threshold_rms"],
                "examined_gaps": leak_radar_report["examined_gaps"],
            },
            "separation": {
                "audio_sha256": separation_report.get("audio_sha256"),
                "model": separation_report.get("model"),
                "model_sha256": separation_report.get("model_sha256"),
                "profile": separation_report.get("profile"),
            },
            "torosu": torosu_report,
            "creation_notes": creation_notes,
            "skeleton_cached": skeleton_cached,
        }
        candidate = {
            "candidate_id": new_candidate_id(),
            "notes": [note.data() for note in notes],
            "settings": prefs,
            "mode": "audio",
            "report": report,
            "selection": {
                "message": (
                    (
                        f"由 Mapperatorinator {options['model_variant']} 听音分析，并经"
                        f"构型重排（{options['pattern_composer_mode']}）生成 {target_keys}K；"
                        "未经过 Torosu 键型转换，分轨 RMS 只用于裁切持续近静音的 LN 尾端。"
                    )
                    if is_sculptural_rearrange
                    else (
                        f"由 Mapperatorinator {options['model_variant']} 生成并经 Torosu "
                        f"{target_keys}K 校验；分轨 RMS 只用于裁切持续近静音的 LN 尾端。"
                    )
                ),
                "layout_origin": "mapperatorinator_v32",
                "generation_strategy": strategy,
                "preset": options["preset"],
                "model_revision": inference["model_revision"],
                "torosu": torosu_report,
                "structure": {
                    "segments": structure_arc["segments"],
                    "boundaries": sorted({
                        round(segment[key])
                        for segment in structure_arc["segments"]
                        for key in ("start_ms", "end_ms")
                    }),
                    "motif_links": structure_arc["motif_links"],
                },
            },
            "preset": options["preset"],
            "timing_source": timing_source,
            "metadata": metadata,
            "bpm": tempo["bpm"],
            "offset": tempo["offset"],
            "division": tempo["division"],
            "meter": tempo.get("meter", 4),
            "audio_shift_ms": tempo["audio_shift_ms"],
            "timing_revision": 3,
            "timing_confirmed": timing_confirmed,
            "musical_grid": bool(options["musical_grid"]),
            "native_timing_points": list(native_timing_points),
            "created": time.time(),
            "elapsed_seconds": inference.get("elapsed_seconds", 0.0),
            "region": None,
            "generation_origin": {"kind": "full_song_generation"},
            "event_count": len(upstream_events(notes)),
            "source_audio_sha256": source_sha256,
            "leak_radar_bookmarks": list(leak_radar_report["bookmarks"]),
            "creation_notes": creation_notes,
            "style_preset": options["style_preset"],
            "director_prompt": options["director_prompt"],
        }
        if sha256_file(audio_path, cancelled=cancelled) != source_sha256:
            raise ValueError("生成期间项目音频发生变化，候选未保存")
        if cancelled():
            raise InterruptedError("已取消，原有候选已保留")

        generated_candidates = []
        if len(requested_keysets) == 1 or 7 in requested_keysets:
            generated_candidates.append(candidate)
        if len(requested_keysets) > 1 and strategy == "7k_to_torosu":
            for extra_keys in requested_keysets:
                if extra_keys == 7:
                    continue
                if cancelled():
                    raise InterruptedError("已取消，原有候选已保留")
                extra_layout = DEFAULT_KEY_LAYOUTS[extra_keys]
                extra_materialized = _materialize_target_keyset(
                    deps=deps,
                    target_keys=extra_keys,
                    key_layout=extra_layout,
                    model_keys=model_keys,
                    pre_conversion_notes=pre_conversion_notes,
                    model_mother_chart=model_mother_chart,
                    reference=reference,
                    all_bookmarks=all_bookmarks,
                    options=options,
                    strategy=strategy,
                    tempo=tempo,
                    red_timing_points=red_timing_points,
                    local_timing=local_timing,
                    timing_source=timing_source,
                    structure_arc=structure_arc,
                    analysis=analysis,
                    torosu_density=torosu_density,
                    retain_model_7k=False,
                    is_sculptural_rearrange=is_sculptural_rearrange,
                    pre_conversion_report=pre_conversion_report,
                    pre_conversion_ranked_report=pre_conversion_ranked_report,
                    pre_conversion_paragraph_guard={},
                    native_gap_report=None,
                    reused_model_inference=True,
                    cancelled=cancelled,
                )
                extra_report = extra_materialized["report"]
                extra_creation_notes = _build_creation_notes(
                    structure_arc, extra_materialized["notes"], extra_keys, options, tempo,
                )
                extra_report["v32"] = copy.deepcopy(report["v32"])
                extra_report["v32"]["target_keys"] = extra_keys
                extra_report["v32"]["star_measurement"] = extra_materialized["star_measurement"]
                extra_report["v32"]["minimum_ln_gap"] = extra_materialized["minimum_ln_gap_report"]
                extra_report["v32"]["ranked_polish"] = extra_materialized["ranked_polish_report"]
                extra_report["v32"]["timing_source"] = timing_source
                extra_report["v32"]["torosu"] = extra_materialized["torosu_report"]
                extra_report["v32"]["postprocess"] = extra_materialized["postprocess_report"]
                extra_report["v32"]["creation_notes"] = extra_creation_notes
                extra_candidate = copy.deepcopy(candidate)
                extra_candidate.update(
                    candidate_id=new_candidate_id(),
                    notes=[note.data() for note in extra_materialized["notes"]],
                    settings=parameters({
                        **prefs,
                        "keys": extra_keys,
                        "key_layout": extra_layout,
                        "layout_engine": "torosu",
                    }),
                    report=extra_report,
                    creation_notes=extra_creation_notes,
                    selection={
                        **candidate["selection"],
                        "message": (
                            (
                                f"复用同一次 Mapperatorinator {model_keys}K 听音推理，并经"
                                f"构型重排（{options['pattern_composer_mode']}）生成 "
                                f"{extra_keys}K；未经过 Torosu 键型转换。"
                            )
                            if is_sculptural_rearrange
                            else (
                                f"复用同一次 Mapperatorinator 7K 推理，经 Torosu "
                                f"转换并校验为 {extra_keys}K。"
                            )
                        ),
                        "torosu": extra_materialized["torosu_report"],
                    },
                    event_count=len(upstream_events(extra_materialized["notes"])),
                )
                generated_candidates.append(extra_candidate)

        if not generated_candidates:
            raise ValueError("V32 未生成任何所选键数候选")
        generated_candidates.sort(key=lambda item: item["settings"]["keys"])
        state["variants"] = (state.get("variants", []) + generated_candidates)[-8:]
        state["active"] = len(state["variants"]) - 1
        state["settings"] = generated_candidates[-1]["settings"].copy()
        state["audio_shift_ms"] = tempo["audio_shift_ms"]
        candidate_ids = [item["candidate_id"] for item in generated_candidates]
        result = {
            "candidate_ids": candidate_ids,
            "keysets": [item["settings"]["keys"] for item in generated_candidates],
            "reports": [item["report"] for item in generated_candidates],
        }
        if len(generated_candidates) == 1:
            result["candidate_id"] = candidate_ids[0]
            result["report"] = generated_candidates[0]["report"]
        return complete_calibration(result, state, original_variants, task_progress, cancelled)

    operation.options = options
    operation.cleanup = cleanup
    return operation
