import copy
import hashlib
import math
from pathlib import Path
import re
import secrets
import time

from flask import jsonify, request

from .arrange import layout_metrics
from .candidate_identity import new_candidate_id
from .domain import upstream_events, validate
from .editing import edit_notes
from .generation import generate_variant
from .ln_patterns import analyze_ln_patterns
from .review import review_chart
from .selection_report import generation_context, resolve_generation_origin
from .timing import grid_report
from .arrange_config import DEFAULT_KEY_LAYOUTS, TOROSU_PLAYSTYLES
from .storage import safe_path
from .task_service import MAX_BATCH_SIZE
from .v32_mappers import resolve_v32_mapper_style


def _normalize_keysets(payload, *, legacy_keys=None):
    from .arrange_config import DEFAULT_KEY_LAYOUTS

    raw = payload.get("keysets")
    if raw is None and isinstance(payload.get("settings"), dict):
        raw = payload["settings"].get("keysets")
    if raw is None:
        raw = [legacy_keys if legacy_keys is not None else payload.get("keys", 10)]
    if (not isinstance(raw, list) or not 1 <= len(raw) <= 5
            or any(type(value) is not int or value not in DEFAULT_KEY_LAYOUTS for value in raw)
            or len(set(raw)) != len(raw)):
        raise ValueError("键数列表必须是 6–10K 内不重复的一个或多个键数")
    keysets = sorted(raw)
    legacy = payload.get("keys", legacy_keys)
    if legacy is not None and legacy != keysets[0]:
        raise ValueError("兼容字段 keys 必须与最小键数 keysets[0] 一致")
    return keysets


def _completed_batch_candidates(song, batch_identity, keysets):
    matches = [
        item for item in song.get("variants", [])
        if isinstance(item, dict) and item.get("batch_identity") == batch_identity
    ]
    by_key = {
        item.get("settings", {}).get("keys"): item
        for item in matches
        if isinstance(item.get("settings"), dict)
    }
    if any(key not in by_key for key in keysets):
        return None
    ids = [by_key[key].get("candidate_id") for key in keysets]
    lora = next((item.get("report", {}).get("v32", {})
                 for item in by_key.values()
                 if isinstance(item.get("report"), dict)), {})
    result = {
        "candidate_ids": ids,
        "recovered": True,
        "lora_loaded": bool(lora.get("lora_loaded")),
        "lora_path": lora.get("lora_path"),
    }
    if len(ids) == 1:
        result["candidate_id"] = ids[0]
    return result


def _analysis_audio_sha256(analysis):
    identity = analysis.get("audio_sha256")
    if not isinstance(identity, str):
        separation = analysis.get("separation")
        identity = separation.get("audio_sha256") if isinstance(separation, dict) else None
    if not isinstance(identity, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", identity):
        return None
    return identity.lower()


def _audio_file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def register_candidate_routes(app, *, submit, parameters, requested_tempo,
                              projects=None, task_service=None, current_audio=None):
    projects = projects or app.extensions.get("projects")
    task_service = task_service or app.extensions.get("task_service")

    @app.get("/api/presets")
    def list_presets():
        from .presets import PRESET_IDS, get_preset

        return jsonify(items=[get_preset(preset_id) for preset_id in PRESET_IDS])

    @app.get("/api/batch/jobs")
    def list_batch_jobs():
        if task_service is None:
            return jsonify(items=[])
        try:
            limit = int(request.args.get("limit", "20"))
        except (TypeError, ValueError) as error:
            raise ValueError("批量历史 limit 必须为整数") from error
        return jsonify(items=task_service.recent_batches(limit=limit))

    @app.get("/api/batch/jobs/<job_id>")
    def get_batch_job(job_id):
        if task_service is None:
            return jsonify(error="当前服务不支持批量任务"), 404
        job = task_service.get(job_id)
        if not job or not job.get("batch"):
            return jsonify(error="批量任务不存在"), 404
        return jsonify(job)

    def completed_lineage(previous, spec):
        rows = {}
        sources = list(spec.get("lineage_items", []))
        sources.extend(previous.get("attempt_items", previous.get("items", [])))
        for item in sources:
            if (not isinstance(item, dict) or item.get("status") != "done"
                    or not isinstance(item.get("project"), str)):
                continue
            row = {
                "project": item["project"],
                "title": item.get("title") or item["project"],
                "status": "done",
                "progress": 100,
                "message": item.get("message", "已完成"),
            }
            candidate_id = item.get("candidate_id")
            if not isinstance(candidate_id, str):
                result = item.get("result")
                candidate_id = result.get("candidate_id") if isinstance(result, dict) else None
            if isinstance(candidate_id, str):
                row["candidate_id"] = candidate_id
                row["result"] = {"candidate_id": candidate_id}
            rows[row["project"]] = row
        return list(rows.values())

    @app.post("/api/batch/jobs/<job_id>/resume")
    def resume_batch_job(job_id):
        if task_service is None:
            raise ValueError("当前服务不支持批量任务")
        previous = task_service.get(job_id)
        spec = task_service.batch_resume_spec(job_id)
        if not previous or not previous.get("batch") or not isinstance(spec, dict):
            raise ValueError("该批次缺少可恢复请求")
        if previous.get("status") in ("queued", "running"):
            raise ValueError("该批次仍在运行，不能重复续跑")
        attempt_items = previous.get("attempt_items", previous.get("items", []))
        candidates = [
            item for item in attempt_items
            if item.get("status") != "done"
        ]
        lineage_items = completed_lineage(previous, spec)
        resume_chain = list(spec.get("resume_chain", []))
        if job_id not in resume_chain:
            resume_chain.append(job_id)
        resume_payload = request.get_json(silent=True)
        selected_projects = resume_payload.get("projects") if isinstance(resume_payload, dict) else None
        if selected_projects is not None and (
                not isinstance(selected_projects, list)
                or any(not isinstance(project_id, str) for project_id in selected_projects)):
            raise ValueError("续跑项目列表无效")
        selected = set(selected_projects) if selected_projects is not None else None
        if selected is not None:
            unknown = selected - {item.get("project") for item in candidates}
            if unknown:
                raise ValueError("续跑项目不属于该批次未完成歌曲")
            candidates = [item for item in candidates if item.get("project") in selected]
        if not candidates:
            raise ValueError("该批次没有待续跑歌曲")
        kind = spec.get("kind")
        if kind == "analysis":
            runner = app.extensions.get("batch_analysis_submit")
            if runner is None:
                raise ValueError("批量分析恢复服务不可用")
            projects_to_run = [item["project"] for item in candidates]
            return jsonify(runner(
                projects_to_run,
                spec["options"],
                spec["max_parallel"],
                persistent_spec={
                    **spec,
                    "projects": projects_to_run,
                    "resumed_from": job_id,
                    "resume_chain": resume_chain,
                    "lineage_items": lineage_items,
                },
                min_items=1,
            ))
        if kind in ("generation", "v32-generation"):
            payload = dict(spec["payload"])
            payload["projects"] = [item["project"] for item in candidates]
            payload["resumed_from"] = job_id
            return jsonify(generate_batch_payload(
                payload,
                lineage_items=lineage_items,
                resume_chain=resume_chain,
            ))
        raise ValueError("批次类型不支持恢复")

    def generate_batch_payload(payload, *, lineage_items=(), resume_chain=()):
        if not isinstance(payload, dict):
            raise ValueError("批量生成请求必须为对象")
        payload = dict(payload)
        project_ids = payload.get("projects")
        if (not isinstance(project_ids, list)
                or not 1 <= len(project_ids) <= MAX_BATCH_SIZE
                or any(not isinstance(project_id, str) or not project_id
                       for project_id in project_ids)):
            raise ValueError(f"批量生成需要选择 1–{MAX_BATCH_SIZE} 首已完成分析的歌曲")
        if len(set(project_ids)) != len(project_ids):
            raise ValueError("批量生成不能重复选择同一首歌曲")
        preset = payload.get("preset")
        if not isinstance(preset, str):
            raise ValueError("批量制谱预设无效")
        from .presets import get_preset, legacy_generation_settings

        preset_definition = get_preset(preset)
        if preset_definition["mode"] != "audio":
            raise ValueError("音频批量只能使用四种音频风格预设；已有谱改造请在单曲工作流中执行")
        keysets = _normalize_keysets(payload)
        keys = keysets[0]
        payload.update(keys=keys, keysets=keysets)
        key_layout = payload.get("key_layout", DEFAULT_KEY_LAYOUTS[keys])
        difficulty = payload.get("difficulty", 5.5)
        key_style = payload.get("key_style", "auto")
        resolved_mapper = resolve_v32_mapper_style(
            payload.get("mapper_style"),
            payload.get("mapper_id"),
        )
        cfg_scale = payload.get("cfg_scale")
        if cfg_scale is None:
            if resolved_mapper["mapper_id"] is not None:
                cfg_scale = resolved_mapper["recommended_cfg"] or 1.3
            else:
                cfg_scale = 1.0 if key_style == "auto" else 1.5
        scribe = payload.get("scribe", "zhyzx35607")
        suffix = payload.get("version_suffix", "")
        timing_confirmed = payload.get("timing_confirmed", False)
        snap = payload.get("snap", True)
        if (not isinstance(scribe, str) or not scribe.strip()
                or len(scribe.strip()) > 64 or any(ord(char) < 32 for char in scribe)):
            raise ValueError("统一谱师名必须为 1–64 个可见字符")
        if (not isinstance(suffix, str) or len(suffix) > 48
                or any(ord(char) < 32 for char in suffix)):
            raise ValueError("预设版本后缀不能超过 48 个可见字符")
        if type(timing_confirmed) is not bool or type(snap) is not bool:
            raise ValueError("Timing 确认和量化选项必须为布尔值")
        if isinstance(difficulty, bool) or not isinstance(difficulty, (int, float)) \
                or not math.isfinite(difficulty) or not 0 <= difficulty <= 15:
            raise ValueError("目标难度必须在 0–15 星之间")
        if type(cfg_scale) not in (int, float) or not 0.5 <= cfg_scale <= 3.0 or not math.isclose(cfg_scale * 10, round(cfg_scale * 10)):
            raise ValueError("CFG 必须在 0.5–3.0 之间，步进 0.1")
        strategy = payload.get("generation_strategy", "7k_to_torosu")
        if strategy not in ("7k_to_torosu", "native"):
            raise ValueError("批量 V32 生成路线无效")
        if payload.get("torosu_density") is not None:
            selected_density = payload["torosu_density"]
            if selected_density not in ("none", "dense", "more-dense", "full"):
                raise ValueError("Torosu 密度无效")
        else:
            selected_density = preset_definition["torosu"]["density"]
        selected_ln_mode = payload.get(
            "torosu_ln_mode", preset_definition["torosu"]["ln_mode"],
        )
        if selected_ln_mode not in ("keep", "fln", "short_ln"):
            raise ValueError("Torosu LN 模式无效")
        anti_capsule_mode = payload.get("anti_capsule_mode", "off")
        if anti_capsule_mode not in ("off", "moderate", "strong"):
            raise ValueError("减胶囊档位必须为 off、moderate 或 strong")
        motif_mode = payload.get("motif_mode", "off")
        if motif_mode not in ("off", "mirror", "repeat"):
            raise ValueError("乐段记忆点模式必须为 off、mirror 或 repeat")
        leak_radar = payload.get("leak_radar", False)
        if type(leak_radar) is not bool:
            raise ValueError("疑似漏音书签雷达选项必须为布尔值")
        star_lock_enabled = payload.get("star_lock_enabled", False)
        paragraph_guard_enabled = payload.get("paragraph_guard_enabled", False)
        symmetrical = payload.get("symmetrical", False)
        negative_filters_enabled = payload.get("negative_filters_enabled", False)
        force_lora_descriptors = payload.get("force_lora_descriptors", False)
        if any(type(value) is not bool for value in (
                star_lock_enabled, paragraph_guard_enabled, symmetrical,
                negative_filters_enabled, force_lora_descriptors)):
            raise ValueError("V32 自动锁星、段落护栏、标签过滤与 LoRA 覆盖选项必须为布尔值")
        positive_descriptors = payload.get("positive_descriptors")
        timing_source = payload.get("timing_source", "local_timing")
        if timing_source in ("manual", "v32_auto"):
            timing_source = "local_timing"
        if timing_source not in ("local_timing", "v32_super"):
            raise ValueError("timing_source 必须为 local_timing 或 v32_super")
        timeshift_bias = payload.get("timeshift_bias", 0.4)
        if (isinstance(timeshift_bias, bool)
                or not isinstance(timeshift_bias, (int, float))
                or not math.isfinite(timeshift_bias)
                or not -0.5 <= timeshift_bias <= 1.5
                or not math.isclose(timeshift_bias * 10, round(timeshift_bias * 10))):
            raise ValueError("timeshift_bias 必须在 -0.5–1.5 范围内，步进 0.1")
        vocal_boost_mode = payload.get("vocal_boost_mode", "demucs")
        if vocal_boost_mode not in ("off", "dsp", "demucs"):
            raise ValueError("vocal_boost_mode 必须为 off、dsp 或 demucs")
        vocal_gap_fill = payload.get("vocal_gap_fill", True)
        if type(vocal_gap_fill) is not bool:
            raise ValueError("vocal_gap_fill 必须为布尔值")
        legacy_composer_modes = {
            "off": "v32_raw",
            "balanced": "ranked_composer",
            "release_focus": "release_composer",
        }
        legacy_polish_modes = {
            "v32_raw": "off",
            "ranked_composer": "balanced",
            "release_composer": "release_focus",
            "sculptural_composer": "release_focus",
            "sculptural_legato": "release_focus",
            "sculptural_peak": "balanced",
            "tourney_release": "release_focus",
        }
        pattern_composer_mode = payload.get("pattern_composer_mode")
        if pattern_composer_mode is None:
            ranked_polish_mode = payload.get("ranked_polish_mode", "balanced")
            if ranked_polish_mode not in legacy_composer_modes:
                raise ValueError(
                    "ranked_polish_mode 必须为 off、balanced 或 release_focus"
                )
            pattern_composer_mode = legacy_composer_modes[ranked_polish_mode]
        elif pattern_composer_mode not in legacy_polish_modes:
            raise ValueError(
                "pattern_composer_mode 必须为 ranked_composer、release_composer、sculptural_composer、sculptural_legato、sculptural_peak、tourney_release 或 v32_raw"
            )
        ranked_polish_mode = legacy_polish_modes[pattern_composer_mode]
        auto_kiai = payload.get("auto_kiai", True)
        if type(auto_kiai) is not bool:
            raise ValueError("auto_kiai 必须为布尔值")
        payload["timing_source"] = timing_source
        payload["negative_filters_enabled"] = negative_filters_enabled
        payload["force_lora_descriptors"] = force_lora_descriptors
        payload["timeshift_bias"] = float(timeshift_bias)
        payload["vocal_boost_mode"] = vocal_boost_mode
        payload["vocal_gap_fill"] = vocal_gap_fill
        payload["pattern_composer_mode"] = pattern_composer_mode
        payload["ranked_polish_mode"] = ranked_polish_mode
        payload["auto_kiai"] = auto_kiai
        payload["mapper_style"] = resolved_mapper["mapper_style"]
        if resolved_mapper["mapper_id"] is not None:
            payload["mapper_id"] = resolved_mapper["mapper_id"]
        if (not isinstance(key_style, str)
                or (positive_descriptors is not None and not isinstance(positive_descriptors, list))):
            raise ValueError("V32 键型标签配置无效")
        settings_by_key = {}
        for keycount in keysets:
            settings = legacy_generation_settings(
                preset,
                keys=keycount,
                density=payload.get("density"),
            )
            settings["key_layout"] = (
                key_layout if keycount == keys else DEFAULT_KEY_LAYOUTS[keycount]
            )
            settings["torosu_density"] = selected_density
            settings["torosu_ln_mode"] = selected_ln_mode
            if (settings["key_layout"] not in TOROSU_PLAYSTYLES
                    and settings.get("layout_engine") == "torosu"):
                settings["layout_engine"] = "beam"
            key_settings = parameters(settings)
            if preset_definition["id"] == "torosu_remap":
                key_settings["layout_engine"] = "torosu"
            settings_by_key[keycount] = key_settings
        shared_settings = settings_by_key[keys]
        mode = payload.get("engine", "traditional")
        if mode not in ("traditional", "sculptural", "v32", "v32-mini"):
            raise ValueError("批量生成引擎无效")
        if preset_definition["id"] == "torosu_remap" and mode != "traditional":
            raise ValueError("已有谱 Torosu 改造必须使用传统 Torosu 引擎")
        generation_payload = {
            "mode": "sculptural" if mode == "sculptural" else "audio",
            "settings": shared_settings,
            "snap": snap,
            "timing_confirmed": timing_confirmed,
            "metadata": {"creator": scribe.strip(), "version_suffix": suffix.strip()},
        }
        if mode == "sculptural":
            sculptural_style = payload.get("sculptural_style", "auto")
            target_difficulty = payload.get("target_difficulty", difficulty)
            if sculptural_style not in ("auto", "legato_release", "ranked_peak"):
                raise ValueError("全曲构型风格无效")
            if (isinstance(target_difficulty, bool)
                    or not isinstance(target_difficulty, (int, float))
                    or not math.isfinite(target_difficulty)
                    or not 1.5 <= target_difficulty <= 12.0):
                raise ValueError("全曲构型目标难度必须在 1.5–12.0 星之间")
            generation_payload.update(
                sculptural_style=sculptural_style,
                target_difficulty=float(target_difficulty),
            )
        timing_payload = {
            field: payload[field]
            for field in ("bpm", "offset", "division", "audio_shift_ms")
            if field in payload
        }
        persistent_spec = {
            "kind": "v32-generation" if mode in ("v32", "v32-mini") else "generation",
            "payload": {
                key: value for key, value in payload.items()
                if key != "resumed_from"
            },
            "batch_key": payload.get("batch_key"),
            "lineage_items": list(lineage_items),
            "resume_chain": list(resume_chain),
            "settings": {
                "keys": keys,
                "keysets": keysets,
                "key_layout": key_layout,
                "engine": mode,
                "generation_mode": generation_payload["mode"],
                "preset": preset_definition["id"],
                "difficulty": difficulty,
                "target_difficulty": generation_payload.get("target_difficulty"),
                "sculptural_style": generation_payload.get("sculptural_style"),
                "cfg_scale": cfg_scale,
                "generation_strategy": strategy,
                "hold_note_ratio": payload.get(
                    "hold_note_ratio", preset_definition["v32"]["hold_note_ratio"],
                ),
                "torosu_density": selected_density,
                "torosu_keep_jacks": preset_definition["torosu"]["keep_jacks"],
                "torosu_ln_mode": selected_ln_mode,
                "anti_capsule_mode": anti_capsule_mode,
                "motif_mode": motif_mode,
                "leak_radar": leak_radar,
                "star_lock_enabled": star_lock_enabled,
                "paragraph_guard_enabled": paragraph_guard_enabled,
                "key_style": key_style,
                "mapper_style": resolved_mapper["mapper_style"],
                "mapper_id": resolved_mapper["mapper_id"],
                "timing_source": timing_source,
                "positive_descriptors": positive_descriptors,
                "negative_filters_enabled": negative_filters_enabled,
                "force_lora_descriptors": force_lora_descriptors,
                "timeshift_bias": float(timeshift_bias),
                "vocal_boost_mode": vocal_boost_mode,
                "vocal_gap_fill": vocal_gap_fill,
                "pattern_composer_mode": pattern_composer_mode,
                "ranked_polish_mode": ranked_polish_mode,
                "auto_kiai": auto_kiai,
                "symmetrical": symmetrical,
                "lora_path": payload.get("lora_path"),
                "timing": timing_payload,
                "shared": shared_settings,
            },
        }
        batch_key = persistent_spec["batch_key"]
        if not isinstance(batch_key, str) or not re.fullmatch(r"[0-9a-f]{24}", batch_key):
            batch_key = secrets.token_hex(12)
            persistent_spec["batch_key"] = batch_key
            persistent_spec["payload"]["batch_key"] = batch_key
        factory = app.extensions.get("v32_operation_factory")
        v32_engine = mode in ("v32", "v32-mini")
        if v32_engine and factory is None:
            raise ValueError("当前服务未注册 V32 批量生成器")
        entries = []
        identities = {}
        for project_id in project_ids:
            state = projects.load(project_id)
            if state.get("id") != project_id or state.get("mode") != "audio":
                raise ValueError("批量制谱只能选择音频项目")
            analysis = state.get("analysis")
            if not isinstance(analysis, dict) or analysis.get("revision", 1) < 3:
                raise ValueError(f"{state.get('title') or project_id} 尚未完成最新音频分析")
            if not v32_engine and analysis.get("fast_timing_only"):
                raise ValueError(
                    f"{state.get('title') or project_id} 只有极速拍线结果；"
                    "传统 CPU 生谱前请先补跑完整采音分析"
                )
            audio_name = state.get("audio")
            if not audio_name:
                raise ValueError(f"{state.get('title') or project_id} 没有可用于导出的音频")
            audio_path = current_audio(state) if current_audio is not None else safe_path(
                projects.path(project_id) / "files", audio_name,
            )
            source_sha = _analysis_audio_sha256(analysis)
            if not audio_path.is_file() or source_sha is None or _audio_file_sha256(audio_path) != source_sha:
                raise ValueError(f"{state.get('title') or project_id} 的当前音频与分析音频不一致")
            audio_stat = audio_path.stat()
            clock = requested_tempo(timing_payload, state)
            item_payload = {
                **generation_payload,
                "bpm": clock["bpm"],
                "offset": clock["offset"],
                "division": clock["division"],
                "audio_shift_ms": clock["audio_shift_ms"],
                "timing_confirmed": timing_confirmed,
            }
            if v32_engine:
                options = {
                    "preset": preset_definition["id"],
                    "keys": keys,
                    "key_layout": key_layout,
                    "model_variant": mode if mode != "traditional" else "v32-mini",
                    "difficulty": difficulty,
                    "cfg_scale": cfg_scale,
                    "generation_strategy": strategy,
                    "hold_note_ratio": payload.get(
                        "hold_note_ratio", preset_definition["v32"]["hold_note_ratio"],
                    ),
                    "torosu_density": selected_density,
                    "torosu_keep_jacks": preset_definition["torosu"]["keep_jacks"],
                    "torosu_ln_mode": selected_ln_mode,
                    "anti_capsule_mode": anti_capsule_mode,
                    "motif_mode": motif_mode,
                    "leak_radar": leak_radar,
                    "star_lock_enabled": star_lock_enabled,
                    "paragraph_guard_enabled": paragraph_guard_enabled,
                    "key_style": key_style,
                    "mapper_style": resolved_mapper["mapper_style"],
                    "mapper_id": resolved_mapper["mapper_id"],
                    "timing_source": timing_source,
                    "positive_descriptors": positive_descriptors,
                    "negative_filters_enabled": negative_filters_enabled,
                    "force_lora_descriptors": force_lora_descriptors,
                    "timeshift_bias": float(timeshift_bias),
                    "vocal_boost_mode": vocal_boost_mode,
                    "vocal_gap_fill": vocal_gap_fill,
                    "pattern_composer_mode": pattern_composer_mode,
                    "ranked_polish_mode": ranked_polish_mode,
                    "auto_kiai": auto_kiai,
                    "symmetrical": symmetrical,
                    "lora_path": payload.get("lora_path"),
                    "timing_confirmed": timing_confirmed,
                    "metadata": item_payload["metadata"],
                    **timing_payload,
                }
                if len(keysets) > 1:
                    options["keysets"] = keysets
                v32_operation = factory(project_id, options)

                def operation(song, progress, cancelled, *, inner=v32_operation,
                              meta=item_payload["metadata"], operation_batch_key=batch_key,
                              requested_keysets=tuple(keysets), preset_id=preset_definition["id"]):
                    existing = [
                        saved for saved in song.get("variants", [])
                        if saved.get("batch_identity") == operation_batch_key
                    ]
                    if existing:
                        recovered_ids = [item["candidate_id"] for item in sorted(
                            existing, key=lambda item: item.get("settings", {}).get("keys", 0),
                        )]
                        return {"candidate_ids": recovered_ids, "recovered": True}
                    old_ids = {
                        item.get("candidate_id") for item in song.get("variants", [])
                        if isinstance(item, dict)
                    }
                    result = inner(song, progress, cancelled)
                    variants = song.get("variants", [])
                    created = [item for item in variants
                               if item.get("candidate_id") not in old_ids
                               and item.get("settings", {}).get("keys") in requested_keysets]
                    by_key = {item["settings"]["keys"]: item for item in created}
                    result_ids = result.get("candidate_ids") if isinstance(result, dict) else None
                    if isinstance(result_ids, list):
                        by_id = {item.get("candidate_id"): item for item in created}
                        ordered = [by_id[value] for value in result_ids if value in by_id]
                    else:
                        ordered = [by_key[key] for key in requested_keysets if key in by_key]
                    for item in ordered:
                        item["metadata"] = meta
                        item["preset"] = preset_id
                        item["batch_identity"] = operation_batch_key
                    candidate_ids = [item["candidate_id"] for item in ordered]
                    response = dict(result) if isinstance(result, dict) else {"report": result}
                    response["candidate_ids"] = candidate_ids
                    reports = response.get("reports")
                    first_v32_report = next((
                        report.get("v32") for report in reports
                        if isinstance(report, dict) and isinstance(report.get("v32"), dict)
                    ), None) if isinstance(reports, list) else None
                    if first_v32_report is not None:
                        response["lora_loaded"] = bool(first_v32_report.get("lora_loaded"))
                        response["lora_path"] = first_v32_report.get("lora_path")
                    else:
                        first_candidate = ordered[0] if ordered else {}
                        v32_report = first_candidate.get("report", {}).get("v32", {})
                        response["lora_loaded"] = bool(v32_report.get("lora_loaded"))
                        response["lora_path"] = v32_report.get("lora_path")
                    if len(candidate_ids) == 1:
                        response["candidate_id"] = candidate_ids[0]
                    return response

                operation_cleanup = getattr(v32_operation, "cleanup", None)
                item_payload["v32"] = options
            else:
                operation_cleanup = None
                item_payload["settings"] = shared_settings

                def operation(
                    song,
                    progress,
                    cancelled,
                    *,
                    expected_revision=analysis.get("revision", 1),
                    expected_audio_name=audio_name,
                    expected_audio_sha=source_sha,
                    expected_audio_stat=(audio_stat.st_size, audio_stat.st_mtime_ns),
                    expected_clock=clock,
                    requested_clock=timing_payload,
                    song_payload=item_payload,
                    song_settings_by_key=settings_by_key,
                    title=state.get("title") or project_id,
                    operation_batch_key=batch_key,
                    requested_keysets=tuple(keysets),
                ):
                    existing = [
                        saved for saved in song.get("variants", [])
                        if saved.get("batch_identity") == operation_batch_key
                    ]
                    if existing:
                        recovered_ids = [item["candidate_id"] for item in sorted(
                            existing, key=lambda item: item.get("settings", {}).get("keys", 0),
                        )]
                        return {"candidate_ids": recovered_ids, "recovered": True}
                    current_analysis = song.get("analysis")
                    current_sha = (_analysis_audio_sha256(current_analysis)
                                   if isinstance(current_analysis, dict) else None)
                    if (song.get("mode") != "audio"
                            or not isinstance(current_analysis, dict)
                            or current_analysis.get("revision", 1) != expected_revision
                            or current_sha != expected_audio_sha
                            or song.get("audio") != expected_audio_name):
                        raise ValueError(f"{title} 的分析或音频已变化，不能续跑")
                    audio_now = current_audio(song) if current_audio else safe_path(
                        projects.path(song["id"]) / "files", song.get("audio", ""),
                    )
                    stat = audio_now.stat()
                    if (stat.st_size, stat.st_mtime_ns) != expected_audio_stat \
                            or _audio_file_sha256(audio_now) != expected_audio_sha:
                        raise ValueError(f"{title} 的音频内容已变化，不能续跑")
                    current_clock = requested_tempo(requested_clock, song)
                    if any(current_clock[key] != expected_clock[key] for key in (
                            "bpm", "offset", "division", "audio_shift_ms", "stable",
                    )):
                        raise ValueError(f"{title} 的拍线已变化，请重新检查")
                    if not current_clock["stable"] and not song_payload["timing_confirmed"]:
                        raise ValueError(
                            f"{title} 的自动 Timing 不可靠；先单独检查并试听，"
                            "或明确确认本批次所有歌曲的当前拍线"
                        )
                    candidate_ids = []
                    reports = []
                    for index, keycount in enumerate(requested_keysets):
                        if cancelled():
                            raise InterruptedError("多键数批量生成已取消")
                        keyed_payload = {
                            **song_payload,
                            "keys": keycount,
                            "settings": song_settings_by_key[keycount],
                        }
                        report = generate_variant(
                            song, keyed_payload, song_settings_by_key[keycount], current_clock,
                            lambda percent, message, offset=index: progress(
                                round((offset * 100 + percent) / len(requested_keysets)), message,
                            ),
                            cancelled,
                        )
                        active = song.get("active", -1)
                        variant = song.get("variants", [])[active]
                        if not variant.get("candidate_id"):
                            raise ValueError("批量生成没有提交有效候选")
                        variant["metadata"] = song_payload["metadata"]
                        variant["preset"] = preset_definition["id"]
                        variant["batch_identity"] = operation_batch_key
                        candidate_ids.append(variant["candidate_id"])
                        reports.append(report)
                    result = {"candidate_ids": candidate_ids, "reports": reports}
                    if len(candidate_ids) == 1:
                        result["candidate_id"] = candidate_ids[0]
                        result["report"] = reports[0]
                    return result
            entries.append({
                "project": project_id,
                "title": state.get("title"),
                "operation": operation,
                "completed_check": lambda song, operation_batch_key=batch_key,
                    requested_keysets=tuple(keysets): _completed_batch_candidates(
                        song, operation_batch_key, requested_keysets,
                    ),
                **({"cleanup": operation_cleanup} if operation_cleanup else {}),
            })
            identities[project_id] = {
                "analysis_revision": analysis.get("revision", 1),
                "audio_sha256": source_sha,
                "audio_name": audio_name,
                "clock": clock,
            }
        identity = {
            "projects": project_ids,
            "preset": preset_definition["id"],
            "engine": mode,
            "keys": keys,
            "keysets": keysets,
            "key_layout": key_layout,
            "settings": persistent_spec["settings"],
            "scribe": scribe.strip(),
            "version_suffix": suffix.strip(),
        }
        if v32_engine:
            engine_status = app.extensions["v32_engine"].status() \
                if app.extensions.get("v32_engine") is not None else None
            if engine_status is None:
                raise ValueError("V32 引擎状态不可用")
            if not engine_status.get("available"):
                raise ValueError("Mapperatorinator V32 推理环境未就绪")
        return task_service.submit_batch(
            entries,
            max_parallel=1,
            identity=identity,
            min_items=1,
            persistent_spec={
                **persistent_spec,
                "item_identity": identities,
                "resumed_from": payload.get("resumed_from"),
            },
        )
    @app.post("/api/projects/<pid>/generate")
    def generate(pid):
        payload = request.json
        raw_settings = payload.get("settings", {})
        if not isinstance(raw_settings, dict):
            raise ValueError("生成设置必须为对象")
        preset_id = payload.get("preset")
        mode = payload.get("mode", "audio")
        keysets = _normalize_keysets(
            payload,
            legacy_keys=raw_settings.get("keys", 10),
        )
        if preset_id:
            from .presets import get_preset, legacy_generation_settings

            preset = get_preset(preset_id)
            mode = payload.get("mode", preset["mode"])
            if preset["mode"] == "remap":
                mode = "remap"
            raw_settings = {**legacy_generation_settings(
                preset_id,
                keys=keysets[0],
                density=raw_settings.get("density"),
            ), **raw_settings}
        prefs_by_key = {}
        for keys in keysets:
            keyed_settings = dict(raw_settings, keys=keys)
            if keys != keysets[0]:
                keyed_settings["key_layout"] = DEFAULT_KEY_LAYOUTS[keys]
            prefs_by_key[keys] = parameters(keyed_settings)
        prefs = prefs_by_key[keysets[0]]
        if mode not in ("audio", "remap", "sculptural"):
            raise ValueError("生成模式无效")
        payload = {**payload, "mode": mode, "keys": keysets[0], "keysets": keysets}

        def operation(state, progress, cancelled):
            analysis = state.get("analysis")
            if mode in ("audio", "sculptural") and isinstance(analysis, dict) \
                    and analysis.get("fast_timing_only"):
                raise ValueError("当前只有极速拍线结果；CPU 生谱前请先补跑完整采音分析")
            candidate_ids = []
            reports = []
            for index, keys in enumerate(keysets):
                if cancelled():
                    raise InterruptedError("多键数生成已取消")
                keyed_payload = {**payload, "keys": keys}
                report = generate_variant(
                    state, keyed_payload, prefs_by_key[keys],
                    requested_tempo(keyed_payload, state),
                    lambda percent, message, offset=index: progress(
                        round((offset * 100 + percent) / len(keysets)), message,
                    ),
                    cancelled,
                )
                active = state.get("active", -1)
                variants = state.get("variants", [])
                if isinstance(active, int) and 0 <= active < len(variants):
                    current = variants[active]
                    current["metadata"] = payload.get("metadata", {})
                    current["preset"] = preset_id
                    current["keyset_group"] = payload.get("keyset_group")
                    candidate_ids.append(current.get("candidate_id"))
                reports.append(report)
            result = {"candidate_ids": candidate_ids, "reports": reports}
            if len(candidate_ids) == 1:
                result["candidate_id"] = candidate_ids[0]
                result["report"] = reports[0]
            return result

        return submit(pid, operation)

    if projects is not None and task_service is not None:
        @app.post("/api/batch/generate")
        def generate_batch():
            return jsonify(generate_batch_payload(request.get_json(silent=True)))

    @app.post("/api/projects/<pid>/edit")
    def edit_candidate(pid):
        payload = request.json

        def operation(state, progress, cancelled):
            if state["active"] < 0:
                raise ValueError("请先生成候选谱面")
            old = state["variants"][state["active"]]
            base_candidate_id = payload.get("base_candidate_id")
            if (not isinstance(base_candidate_id, str)
                    or base_candidate_id != old.get("candidate_id")):
                raise ValueError("候选版本已经改变或页面版本过旧，请刷新后再修改")
            progress(20, "检查修改与相邻 LN 占轨")
            length = state.get("analysis", {}).get("duration")
            notes, edit = edit_notes(old, payload, round(length * 1000) if length else None)
            prefs = old["settings"]
            points = state.get("input_timing", []) if old["mode"] == "remap" else []
            beat = 60000 / old["bpm"]
            report = validate(notes, prefs["keys"])
            if old["mode"] in ("audio", "sculptural"):
                report["clock"] = old["report"].get("clock", {})
                report["grid"] = grid_report(notes, old)
                if report["grid"]["off_grid"]:
                    raise ValueError("修改后的音符未通过落线检查")
            report["layout"] = layout_metrics(notes, prefs["keys"], beat, points,
                                              key_layout=prefs["key_layout"])
            report["review"] = review_chart(notes, prefs["keys"], beat, points,
                                            key_layout=prefs["key_layout"])
            report["ln_patterns"] = analyze_ln_patterns(
                notes, prefs["keys"], beat, points, key_layout=prefs["key_layout"],
            )
            variant = copy.deepcopy(old | {"selection": generation_context(old.get("selection", {}))})
            variant["generation_origin"] = resolve_generation_origin(old, state["variants"])
            variant.update(
                candidate_id=new_candidate_id(),
                notes=[note.data() for note in notes],
                report=report,
                created=time.time(),
                elapsed_seconds=0.0,
                event_count=len(upstream_events(notes)),
                region=None,
            )
            variant["edits"] = [*old.get("edits", []), dict(
                parent_created=old["created"], parent_candidate_id=old["candidate_id"], **edit)]
            variant["selection"]["message"] = "手动修改已保存为新候选。原始采音保留，可从候选列表返回上一版。"
            state["variants"] = (state["variants"] + [variant])[-8:]
            state["active"] = len(state["variants"]) - 1
            state["settings"] = prefs.copy()
            return report

        return submit(pid, operation)
