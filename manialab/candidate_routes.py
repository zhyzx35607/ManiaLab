"""Batch generation, preset listing and resume routes for ManiaLab 3.0."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
import secrets

from flask import jsonify, request

from .arrange_config import DEFAULT_KEY_LAYOUTS
from .mania_schema import resolve_pattern_composer_mode
from .presets import DEFAULT_PRESET, PRESET_IDS, STYLE_PRESET_IDS, canonical_preset_id, get_preset
from .storage import safe_path
from .task_service import MAX_BATCH_SIZE


def _normalize_keysets(payload, *, legacy_keys=None):
    raw = payload.get("keysets")
    if raw is None and isinstance(payload.get("settings"), dict):
        raw = payload["settings"].get("keysets")
    if raw is None:
        raw = [legacy_keys if legacy_keys is not None else payload.get("keys", 7)]
    if (not isinstance(raw, list) or not 1 <= len(raw) <= 5
            or any(type(value) is not int or value not in DEFAULT_KEY_LAYOUTS for value in raw)
            or len(set(raw)) != len(raw)):
        raise ValueError("键数列表必须是 6–10K 内不重复的一个或多个键数")
    keysets = sorted(raw)
    legacy = payload.get("keys", legacy_keys)
    if legacy is not None and legacy != keysets[0]:
        raise ValueError("兼容字段 keys 必须与最小键数 keysets[0] 一致")
    return keysets


def _completed_batch_candidates(song, batch_identity):
    matches = [
        item for item in song.get("variants", [])
        if isinstance(item, dict) and item.get("batch_identity") == batch_identity
    ]
    if not matches:
        return None
    ids = [item.get("candidate_id") for item in matches if item.get("candidate_id")]
    if not ids:
        return None
    result = {"candidate_ids": ids, "recovered": True}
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


def _validate_override(raw: dict) -> dict:
    allowed = {"style_preset", "preset", "director_prompt", "keysets", "keys",
               "difficulty", "draw_count", "bpm", "offset", "variation_seed"}
    if not isinstance(raw, dict):
        raise ValueError("单曲覆盖配置必须为对象")
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError("单曲覆盖含未知字段：" + ", ".join(sorted(unknown)))
    cleaned = {}
    if "style_preset" in raw and raw["style_preset"] is not None:
        val = raw["style_preset"]
        if not isinstance(val, str) or val.strip().casefold() not in STYLE_PRESET_IDS:
            raise ValueError("单曲 style_preset 无效")
        cleaned["style_preset"] = canonical_preset_id(val)
    elif "preset" in raw and raw["preset"] is not None:
        cleaned["style_preset"] = canonical_preset_id(raw["preset"])
    if "director_prompt" in raw and raw["director_prompt"] is not None:
        text = raw["director_prompt"]
        if not isinstance(text, str) or len(text) > 600:
            raise ValueError("单曲提示词必须为不超过 600 字的文本")
        cleaned["director_prompt"] = text.strip()
    if "keysets" in raw and raw["keysets"] is not None:
        ks = _normalize_keysets({"keysets": raw["keysets"]})
        cleaned["keysets"] = ks
        cleaned["keys"] = ks[0]
    elif "keys" in raw and raw["keys"] is not None:
        k = raw["keys"]
        if type(k) is not int or k not in DEFAULT_KEY_LAYOUTS:
            raise ValueError("单曲键数必须为 6–10")
        cleaned["keys"] = k
        cleaned["keysets"] = [k]
    if "difficulty" in raw and raw["difficulty"] is not None:
        d = raw["difficulty"]
        if isinstance(d, bool) or not isinstance(d, (int, float)) or not math.isfinite(d) or not 0 <= d <= 15:
            raise ValueError("单曲目标难度必须在 0–15 星之间")
        cleaned["difficulty"] = float(d)
    if "draw_count" in raw and raw["draw_count"] is not None:
        dc = raw["draw_count"]
        if type(dc) is not int or not 1 <= dc <= 4:
            raise ValueError("单曲抽卡版数必须为 1–4 的整数")
        cleaned["draw_count"] = dc
    if "bpm" in raw and raw["bpm"] is not None:
        b = raw["bpm"]
        if isinstance(b, bool) or not isinstance(b, (int, float)) or not math.isfinite(b) or not 10 <= b <= 1000:
            raise ValueError("单曲 BPM 必须在 10–1000 之间")
        cleaned["bpm"] = float(b)
    if "offset" in raw and raw["offset"] is not None:
        o = raw["offset"]
        if isinstance(o, bool) or not isinstance(o, (int, float)) or not math.isfinite(o) or abs(o) > 600000:
            raise ValueError("单曲 Offset 超出有效范围")
        cleaned["offset"] = float(o)
    if "variation_seed" in raw and raw["variation_seed"] is not None:
        vs = raw["variation_seed"]
        if type(vs) is not int or vs < 0:
            raise ValueError("单曲 variation_seed 必须为非负整数")
        cleaned["variation_seed"] = vs
    return cleaned


def _extract_item_candidate_ids(item: dict) -> list[str]:
    result = item.get("result")
    raw_ids = item.get("candidate_ids")
    if not (isinstance(raw_ids, list) and any(isinstance(v, str) and v for v in raw_ids)):
        raw_ids = result.get("candidate_ids") if isinstance(result, dict) else None
    cids = [v for v in raw_ids if isinstance(v, str) and v] if isinstance(raw_ids, list) else []
    if not cids:
        single_cid = item.get("candidate_id")
        if not isinstance(single_cid, str) or not single_cid:
            single_cid = result.get("candidate_id") if isinstance(result, dict) else None
        if isinstance(single_cid, str) and single_cid:
            cids = [single_cid]
    return list(dict.fromkeys(cids))


def _variant_stars(report: dict) -> float | None:
    candidates = (
        (report.get("metrics") or {}).get("stars"),
        ((report.get("v32") or {}).get("star_measurement") or {}).get("stars"),
        (report.get("v32") or {}).get("difficulty"),
    )
    for raw in candidates:
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
            return round(float(raw), 2)
    return None


def _hydrate_batch_job(job: dict, projects, task_service, media_cache=None) -> dict:
    """Return a shallow-copied batch job enriched with project metadata and KPI summaries."""
    hydrated = dict(job)
    spec = task_service.batch_resume_spec(job["id"]) if task_service is not None else None
    spec_dict = spec if isinstance(spec, dict) else {}
    payload = spec_dict.get("payload") if isinstance(spec_dict.get("payload"), dict) else {}
    settings_src = payload or (spec_dict.get("settings") if isinstance(spec_dict.get("settings"), dict) else {})
    batch_key = spec_dict.get("batch_key") if isinstance(spec_dict.get("batch_key"), str) else None
    per_project_overrides = (
        payload.get("per_project_overrides")
        if isinstance(payload.get("per_project_overrides"), dict) else {}
    )
    safe_keys = ("keysets", "generation_mode", "style_preset", "difficulty", "draw_count", "director_prompt")
    hydrated["batch_settings"] = {k: settings_src[k] for k in safe_keys if k in settings_src}

    counts = {
        "total": 0,
        "done": 0,
        "running": 0,
        "queued": 0,
        "error": 0,
        "cancelled": 0,
        "interrupted": 0,
    }
    hydrated_items = []
    for raw_item in job.get("items") or []:
        if not isinstance(raw_item, dict):
            continue
        item = dict(raw_item)
        counts["total"] += 1
        st = item.get("status")
        if st in counts:
            counts[st] += 1

        pid = item.get("project")
        cids = _extract_item_candidate_ids(item)
        item["override"] = (
            dict(per_project_overrides[pid])
            if isinstance(pid, str) and isinstance(per_project_overrides.get(pid), dict)
            else {}
        )

        state = None
        if projects is not None and isinstance(pid, str) and pid:
            try:
                loaded = projects.load(pid)
                if isinstance(loaded, dict):
                    state = loaded
            except (KeyError, FileNotFoundError, OSError, ValueError):
                item["project_missing"] = True

        if state is not None:
            if not item.get("title"):
                item["title"] = state.get("title") or pid
            item["artist"] = state.get("artist") or ""

            tempo = state.get("manual_timing") or (state.get("analysis") or {}).get("tempo") or state.get("osz_timing")
            if isinstance(tempo, dict):
                if item.get("bpm") is None and isinstance(tempo.get("bpm"), (int, float)) and math.isfinite(tempo["bpm"]):
                    item["bpm"] = float(tempo["bpm"])
                if item.get("offset") is None and isinstance(tempo.get("offset"), (int, float)) and math.isfinite(tempo["offset"]):
                    item["offset"] = float(tempo["offset"])

            sha = _analysis_audio_sha256(state.get("analysis") or {})
            cache_hit = False
            if media_cache is not None and sha:
                try:
                    cache_hit = bool(media_cache.song_cache_status(sha).get("cached"))
                except (OSError, ValueError):
                    cache_hit = False
            item["cached"] = bool(st == "done" or state.get("analysis") or cache_hit)

            variants = [v for v in (state.get("variants") or []) if isinstance(v, dict)]
            if not cids and batch_key:
                cids = [
                    v["candidate_id"]
                    for v in variants
                    if v.get("batch_identity") == batch_key and isinstance(v.get("candidate_id"), str) and v["candidate_id"]
                ]
            by_id = {v.get("candidate_id"): v for v in variants if isinstance(v.get("candidate_id"), str)}
            matched = [by_id[cid] for cid in cids if cid in by_id]
            if matched:
                cids = [v["candidate_id"] for v in matched]
                primary = matched[-1]
                report = primary.get("report") if isinstance(primary.get("report"), dict) else {}
                notes = primary.get("notes") if isinstance(primary.get("notes"), list) else []
                total_notes = len(notes)
                holds = sum(
                    1 for n in notes
                    if isinstance(n, dict) and (n.get("end") or 0) > (n.get("start") or 0)
                )
                surgical = report.get("surgical_report") if isinstance(report.get("surgical_report"), dict) else {}
                item["summary"] = {
                    "keys": int((primary.get("settings") or {}).get("keys") or 7),
                    "stars": _variant_stars(report),
                    "total_notes": total_notes,
                    "ln_ratio": round(holds / total_notes, 3) if total_notes else 0.0,
                    "agent_mode": primary.get("agent_mode") or (report.get("agent") or {}).get("mode") or "",
                    "applied_count": surgical.get("applied_count"),
                    "leaks_filled": surgical.get("leaks_filled_count"),
                    "variant_count": len(matched),
                }
        else:
            item.setdefault("artist", "")
            item["cached"] = bool(st == "done")

        if cids:
            item["candidate_ids"] = cids
            item["candidate_id"] = cids[0]
        else:
            item["candidate_ids"] = []
        hydrated_items.append(item)

    hydrated["items"] = hydrated_items
    hydrated["counts"] = counts
    return hydrated


def register_candidate_routes(app, *, submit, parameters, requested_tempo,
                              projects=None, task_service=None, current_audio=None):
    del submit, parameters
    projects = projects or app.extensions.get("projects")
    task_service = task_service or app.extensions.get("task_service")

    @app.get("/api/presets")
    def list_presets():
        return jsonify(items=[get_preset(preset_id) for preset_id in PRESET_IDS])

    @app.get("/api/batch/jobs")
    def list_batch_jobs():
        if task_service is None:
            return jsonify(items=[])
        try:
            limit = int(request.args.get("limit", "20"))
        except (TypeError, ValueError) as error:
            raise ValueError("批量历史 limit 必须为整数") from error
        media_cache = app.extensions.get("media_cache")
        items = [
            _hydrate_batch_job(job, projects, task_service, media_cache=media_cache)
            for job in task_service.recent_batches(limit=limit)
        ]
        return jsonify(items=items)

    @app.get("/api/batch/jobs/<job_id>")
    def get_batch_job(job_id):
        if task_service is None:
            return jsonify(error="当前服务不支持批量任务"), 404
        job = task_service.get(job_id)
        if not job or not job.get("batch"):
            return jsonify(error="批量任务不存在"), 404
        media_cache = app.extensions.get("media_cache")
        return jsonify(_hydrate_batch_job(job, projects, task_service, media_cache=media_cache))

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
            cids = _extract_item_candidate_ids(item)
            if cids:
                row["candidate_ids"] = cids
                row["candidate_id"] = cids[0]
                row["result"] = {"candidate_id": cids[0], "candidate_ids": cids}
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
        candidates = [item for item in attempt_items if item.get("status") != "done"]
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
        if kind == "agent-generation":
            runner = app.extensions.get("agent_batch_submit")
            if runner is None:
                raise ValueError("Agent 批量恢复服务不可用")
            payload = dict(spec["payload"])
            payload["projects"] = [item["project"] for item in candidates]
            payload["resumed_from"] = job_id
            return jsonify(runner(
                payload,
                lineage_items=lineage_items,
                resume_chain=resume_chain,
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
            raise ValueError(f"批量生成需要选择 1–{MAX_BATCH_SIZE} 首歌曲")
        if len(set(project_ids)) != len(project_ids):
            raise ValueError("批量生成不能重复选择同一首歌曲")

        raw_style = payload.get("style_preset") or payload.get("preset") or DEFAULT_PRESET
        if not isinstance(raw_style, str):
            raise ValueError("批量风格方向无效")
        preset_id = canonical_preset_id(raw_style)
        preset_definition = get_preset(preset_id)

        keysets = _normalize_keysets(payload)
        keys = keysets[0]
        key_layout = payload.get("key_layout", DEFAULT_KEY_LAYOUTS[keys])
        difficulty = payload.get("difficulty", preset_definition["v32"]["difficulty"])
        if isinstance(difficulty, bool) or not isinstance(difficulty, (int, float)) \
                or not math.isfinite(difficulty) or not 0 <= difficulty <= 15:
            raise ValueError("目标难度必须在 0–15 星之间")
        draw_count = payload.get("draw_count", 1)
        if type(draw_count) is not int or not 1 <= draw_count <= 4:
            raise ValueError("全局 draw_count 必须为 1–4 的整数")
        director_prompt = payload.get("director_prompt", "") or ""
        if not isinstance(director_prompt, str) or len(director_prompt) > 600:
            raise ValueError("全局 director_prompt 必须为不超过 600 字的文本")
        director_prompt = director_prompt.strip()
        cfg_scale = payload.get("cfg_scale", 1.0)
        if type(cfg_scale) not in (int, float) or not 0.5 <= cfg_scale <= 3.0 \
                or not math.isclose(cfg_scale * 10, round(cfg_scale * 10)):
            raise ValueError("CFG 必须在 0.5–3.0 之间，步进 0.1")
        scribe = payload.get("scribe", "ManiaLab")
        suffix = payload.get("version_suffix", "")
        timing_confirmed = payload.get("timing_confirmed", False)
        if (not isinstance(scribe, str) or not scribe.strip()
                or len(scribe.strip()) > 64 or any(ord(char) < 32 for char in scribe)):
            raise ValueError("统一谱师名必须为 1–64 个可见字符")
        if (not isinstance(suffix, str) or len(suffix) > 48
                or any(ord(char) < 32 for char in suffix)):
            raise ValueError("版本后缀不能超过 48 个可见字符")
        if type(timing_confirmed) is not bool:
            raise ValueError("Timing 确认选项必须为布尔值")
        strategy = payload.get("generation_strategy", "7k_to_torosu")
        if strategy not in ("7k_to_torosu", "native"):
            raise ValueError("批量 V32 生成路线无效")
        selected_density = payload.get("torosu_density") or preset_definition["torosu"]["density"]
        if selected_density not in ("none", "dense", "more-dense", "full"):
            raise ValueError("Torosu 密度无效")
        selected_ln_mode = payload.get("torosu_ln_mode", preset_definition["torosu"]["ln_mode"])
        if selected_ln_mode not in ("keep", "fln", "short_ln"):
            raise ValueError("Torosu LN 模式无效")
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
        leak_radar = payload.get("leak_radar", False)
        if type(leak_radar) is not bool:
            raise ValueError("leak_radar 必须为布尔值")
        auto_kiai = payload.get("auto_kiai", True)
        if type(auto_kiai) is not bool:
            raise ValueError("auto_kiai 必须为布尔值")
        pattern_composer_mode, ranked_polish_mode = resolve_pattern_composer_mode(payload)
        mode = payload.get("engine", "v32-mini")
        if mode not in ("v32", "v32-mini"):
            raise ValueError("批量生成引擎仅支持 v32 或 v32-mini")

        raw_overrides = payload.get("per_project_overrides") or {}
        if not isinstance(raw_overrides, dict):
            raise ValueError("per_project_overrides 必须为以项目 ID 为键的对象")
        per_project_overrides = {
            pid: _validate_override(cfg)
            for pid, cfg in raw_overrides.items()
            if pid in project_ids and cfg is not None
        }

        timing_payload = {
            field: payload[field]
            for field in ("bpm", "offset", "division", "audio_shift_ms")
            if field in payload and payload[field] is not None
        }
        batch_key = payload.get("batch_key")
        if not isinstance(batch_key, str) or not re.fullmatch(r"[0-9a-f]{24}", batch_key):
            batch_key = secrets.token_hex(12)

        persistent_spec = {
            "kind": "v32-generation",
            "payload": {
                key: value for key, value in payload.items()
                if key != "resumed_from"
            } | {"batch_key": batch_key, "per_project_overrides": per_project_overrides},
            "batch_key": batch_key,
            "lineage_items": list(lineage_items),
            "resume_chain": list(resume_chain),
            "settings": {
                "keys": keys,
                "keysets": keysets,
                "key_layout": key_layout,
                "engine": mode,
                "style_preset": preset_id,
                "preset": preset_id,
                "difficulty": float(difficulty),
                "draw_count": draw_count,
                "director_prompt": director_prompt,
                "cfg_scale": float(cfg_scale),
                "generation_strategy": strategy,
                "torosu_density": selected_density,
                "torosu_ln_mode": selected_ln_mode,
                "timing_source": timing_source,
                "timing": timing_payload,
            },
        }

        factory = app.extensions.get("v32_operation_factory")
        if factory is None:
            raise ValueError("当前服务未注册 V32 批量生成器")
        engine_status = (
            app.extensions["v32_engine"].status()
            if app.extensions.get("v32_engine") is not None else None
        )
        if engine_status is None:
            raise ValueError("V32 引擎状态不可用")
        if not engine_status.get("available"):
            raise ValueError("Mapperatorinator V32 推理环境未就绪")

        entries = []
        identities = {}
        for project_id in project_ids:
            state = projects.load(project_id)
            if state.get("id") != project_id or state.get("mode") != "audio":
                raise ValueError("批量制谱只能选择音频项目")
            analysis = state.get("analysis")
            if not isinstance(analysis, dict):
                raise ValueError(f"{state.get('title') or project_id} 尚未完成音频分析或红线提取")
            audio_name = state.get("audio")
            if not audio_name:
                raise ValueError(f"{state.get('title') or project_id} 没有可用于导出的音频")
            audio_path = current_audio(state) if current_audio is not None else safe_path(
                projects.path(project_id) / "files", audio_name,
            )
            source_sha = _analysis_audio_sha256(analysis)
            if source_sha is not None and (not audio_path.is_file() or _audio_file_sha256(audio_path) != source_sha):
                raise ValueError(f"{state.get('title') or project_id} 的当前音频与分析音频不一致")
            if source_sha is None and audio_path.is_file():
                source_sha = _audio_file_sha256(audio_path)

            ov = per_project_overrides.get(project_id, {})
            item_style = ov.get("style_preset", preset_id)
            item_preset = get_preset(item_style)
            item_keysets = ov.get("keysets", keysets)
            item_keys = item_keysets[0]
            item_layout = key_layout if item_keys == keys and "keysets" not in ov else DEFAULT_KEY_LAYOUTS[item_keys]
            item_difficulty = ov.get("difficulty", float(difficulty))
            item_draw_count = ov.get("draw_count", draw_count)
            item_prompt = ov.get("director_prompt", director_prompt)
            item_timing = dict(timing_payload)
            if "bpm" in ov:
                item_timing["bpm"] = ov["bpm"]
            if "offset" in ov:
                item_timing["offset"] = ov["offset"]
            clock = requested_tempo(item_timing, state)

            options = {
                "preset": item_style,
                "style_preset": item_style,
                "director_prompt": item_prompt,
                "draw_count": item_draw_count,
                "keys": item_keys,
                "keysets": item_keysets,
                "key_layout": item_layout,
                "model_variant": mode,
                "difficulty": item_difficulty,
                "cfg_scale": float(cfg_scale),
                "generation_strategy": strategy,
                "hold_note_ratio": payload.get("hold_note_ratio", item_preset["v32"]["hold_note_ratio"]),
                "torosu_density": selected_density,
                "torosu_keep_jacks": item_preset["torosu"]["keep_jacks"],
                "torosu_ln_mode": selected_ln_mode,
                "leak_radar": leak_radar,
                "timing_source": timing_source,
                "timeshift_bias": float(timeshift_bias),
                "vocal_boost_mode": vocal_boost_mode,
                "vocal_gap_fill": vocal_gap_fill,
                "pattern_composer_mode": pattern_composer_mode,
                "ranked_polish_mode": ranked_polish_mode,
                "auto_kiai": auto_kiai,
                "timing_confirmed": timing_confirmed,
                "metadata": {"creator": scribe.strip(), "version_suffix": suffix.strip()},
                **item_timing,
            }
            if "variation_seed" in ov:
                options["variation_seed"] = ov["variation_seed"]

            v32_operation = factory(project_id, options)
            meta = options["metadata"]

            def operation(
                song,
                progress,
                cancelled,
                *,
                inner=v32_operation,
                item_meta=meta,
                operation_batch_key=batch_key,
                item_style_id=item_style,
                item_prompt_text=item_prompt,
                item_draw=item_draw_count,
            ):
                existing = [
                    saved for saved in song.get("variants", [])
                    if saved.get("batch_identity") == operation_batch_key
                ]
                if existing:
                    recovered_ids = [item["candidate_id"] for item in existing if item.get("candidate_id")]
                    return {"candidate_ids": recovered_ids, "recovered": True}
                old_ids = {
                    item.get("candidate_id") for item in song.get("variants", [])
                    if isinstance(item, dict)
                }
                result = inner(song, progress, cancelled)
                variants = song.get("variants", [])
                created = [item for item in variants if item.get("candidate_id") not in old_ids]
                result_ids = result.get("candidate_ids") if isinstance(result, dict) else None
                if isinstance(result_ids, list):
                    by_id = {item.get("candidate_id"): item for item in created}
                    ordered = [by_id[value] for value in result_ids if value in by_id]
                else:
                    ordered = created
                for item in ordered:
                    item_existing_meta = dict(item.get("metadata") or {})
                    if not item_existing_meta.get("creator"):
                        item_existing_meta["creator"] = item_meta["creator"]
                    if item_meta.get("version_suffix") and item_meta["version_suffix"] not in str(item_existing_meta.get("version_suffix") or ""):
                        item_existing_meta["version_suffix"] = f"{item_meta['version_suffix']} {item_existing_meta.get('version_suffix', '')}".strip()
                    item["metadata"] = item_existing_meta
                    item["preset"] = item_style_id
                    item["style_preset"] = item_style_id
                    item["director_prompt"] = item_prompt_text
                    item["batch_identity"] = operation_batch_key
                candidate_ids = [item["candidate_id"] for item in ordered if item.get("candidate_id")]
                response = dict(result) if isinstance(result, dict) else {"report": result}
                response["candidate_ids"] = candidate_ids
                response["draw_count"] = item_draw
                if len(candidate_ids) == 1:
                    response["candidate_id"] = candidate_ids[0]
                return response

            entries.append({
                "project": project_id,
                "title": state.get("title"),
                "operation": operation,
                "completed_check": lambda song, operation_batch_key=batch_key: _completed_batch_candidates(
                    song, operation_batch_key,
                ),
                **({"cleanup": v32_operation.cleanup} if getattr(v32_operation, "cleanup", None) else {}),
            })
            identities[project_id] = {
                "analysis_revision": analysis.get("revision", 1),
                "audio_sha256": source_sha,
                "audio_name": audio_name,
                "clock": clock,
                "override": ov,
            }

        identity = {
            "projects": project_ids,
            "preset": preset_id,
            "engine": mode,
            "keys": keys,
            "keysets": keysets,
            "draw_count": draw_count,
            "per_project_overrides": per_project_overrides,
            "scribe": scribe.strip(),
            "version_suffix": suffix.strip(),
        }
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

    if projects is not None and task_service is not None:
        @app.post("/api/batch/generate")
        def generate_batch():
            return jsonify(generate_batch_payload(request.get_json(silent=True)))
