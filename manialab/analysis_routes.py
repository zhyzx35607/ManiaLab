"""Fast timing analysis and cached 5-stem semantic score routes."""
from __future__ import annotations

from flask import jsonify, request

from .audio_cache import sha256_file
from .fast_timing import analyze_fast_timing
from .semantic_score import analyze_or_load_music_score
from .settings_routes import preferred_stem_engine
from .stem_engine import NEURAL_ENGINES, TARGET_SR
from .task_service import MAX_BATCH_SIZE


def register_analysis_routes(app, *, projects, task_service, current_audio, submit,
                             requested_shift, services, media_cache=None, stem_engine=None,
                             data_root=None):
    app.extensions["analysis_services"] = services

    def prepare_analysis(pid, payload):
        if not isinstance(payload, dict):
            raise ValueError("采音请求必须是对象")
        prefs = services.parameters(payload.get("settings", {}))
        analysis_engine = payload.get("engine", "fast_timing")
        if analysis_engine != "fast_timing":
            raise ValueError("传统 CPU 采音引擎已下线，请使用极速拍线（fast_timing）与 V32 引擎")

        def operation(state, progress, cancelled):
            if state.get("mode") != "audio":
                raise ValueError("极速拍线只支持音频项目")
            audio_path = current_audio(state)
            audio_sha = state.get("audio_sha256") or sha256_file(audio_path, cancelled=cancelled)
            state["audio_sha256"] = audio_sha
            if media_cache is not None:
                cached = media_cache.get_timing(audio_sha)
                if isinstance(cached, dict):
                    progress(100, "命中全局 Timing 缓存")
                    state["analysis"] = {**cached, "cached": True}
                    state["settings"] = prefs
                    state["analysis_options"] = {"engine": "fast_timing"}
                    state["audio_shift_ms"] = requested_shift(payload, state)
                    state["active"] = -1
                    return {"candidates": len(cached.get("candidates", [])), "fast_timing_only": True, "cached": True}
            work = projects.path(pid)
            analysis = analyze_fast_timing(audio_path, work, progress, cancelled)
            if media_cache is not None:
                media_cache.put_timing(audio_sha, analysis, title=state.get("title"))
            state["analysis"] = analysis
            state["settings"] = prefs
            state["analysis_options"] = {"engine": "fast_timing"}
            state["audio_shift_ms"] = requested_shift(payload, state)
            state.pop("expression", None)
            state.pop("plan", None)
            state["active"] = -1
            return {
                "candidates": len(state["analysis"].get("candidates", [])),
                "fast_timing_only": True,
                "cached": False,
            }

        return operation, {"engine": "fast_timing"}

    def submit_batch_analysis(project_ids, options, max_parallel, *, persistent_spec, min_items=2):
        entries = []
        identities = []
        for project_id in project_ids:
            state = projects.load(project_id)
            if state.get("mode") != "audio":
                raise ValueError("批量分析只能选择音频项目")
            current_audio(state)
            operation, identity = prepare_analysis(project_id, options)
            entries.append(dict(project=project_id, title=state.get("title"), operation=operation))
            identities.append(identity)
        return task_service.submit_batch(
            entries,
            max_parallel=max_parallel,
            min_items=min_items,
            identity={"projects": project_ids, "analysis": identities[0]},
            persistent_spec=persistent_spec,
        )

    app.extensions["batch_analysis_submit"] = submit_batch_analysis

    @app.post("/api/projects/<pid>/analyze")
    def analyze_audio(pid):
        payload = request.json
        operation, identity = prepare_analysis(pid, payload)
        return submit(pid, operation, identity=identity)

    @app.post("/api/projects/<pid>/semantic-analyze")
    def semantic_analyze(pid):
        if media_cache is None or stem_engine is None:
            raise ValueError("语义分析引擎未初始化")
        payload = request.get_json(silent=True) or {}
        if not isinstance(payload, dict):
            raise ValueError("语义分析请求必须为对象")
        requested_engine = payload.get("stem_engine")
        if requested_engine is None:
            requested_engine = preferred_stem_engine(data_root) if data_root is not None else "bs_roformer_sw"
        if requested_engine not in NEURAL_ENGINES:
            raise ValueError("stem_engine 必须为 bs_roformer_sw 或 htdemucs_6s")
        allow_fallback = payload.get("allow_fallback", True)
        if type(allow_fallback) is not bool:
            raise ValueError("allow_fallback 必须为布尔值")

        def operation(state, progress, cancelled):
            audio_path = current_audio(state)
            audio_sha = state.get("audio_sha256") or sha256_file(audio_path, cancelled=cancelled)
            state["audio_sha256"] = audio_sha
            tempo = (
                state.get("manual_timing")
                or (state.get("analysis") or {}).get("tempo")
                or state.get("osz_timing")
                or {"bpm": 120.0, "offset": 0.0, "meter": 4}
            )
            bpm = float(tempo.get("bpm") or 120.0)
            offset_ms = float(tempo.get("offset") or 0.0)
            meter = int(tempo.get("meter") or 4)
            stems, stem_manifest = stem_engine.separate_to_cache(
                audio_path,
                audio_sha256=audio_sha,
                media_cache=media_cache,
                engine_id=requested_engine,
                work_dir=projects.path(pid),
                progress=progress,
                cancelled=cancelled,
                allow_fallback=allow_fallback,
                title=state.get("title"),
            )
            progress(75, "提取逐小节/逐拍 5 轨语义乐谱")
            score, score_cached, score_key = analyze_or_load_music_score(
                audio_sha,
                media_cache=media_cache,
                stems=stems,
                sample_rate=int(stem_manifest.get("sample_rate", TARGET_SR)),
                bpm=bpm,
                offset_ms=offset_ms,
                meter=meter,
                engine_id=stem_manifest["engine_id"],
                neural_stems=bool(stem_manifest.get("neural", True)),
                title=state.get("title"),
            )
            state["semantic_summary"] = {
                "audio_sha256": audio_sha,
                "score_key": score_key,
                "stem_engine": stem_manifest["engine_id"],
                "neural_stems": bool(stem_manifest.get("neural", True)),
                "stems_cached": bool(stem_manifest.get("cached", False)),
                "score_cached": bool(score_cached),
                "song_profile": score["song_profile"],
                "section_count": len(score["sections"]),
                "repeat_group_count": len(score["repeat_groups"]),
                "vocal_phrase_count": len(score["vocal_phrases"]),
                "drum_summary": score["drum_summary"],
            }
            progress(100, "5 轨语义乐谱已就绪")
            return state["semantic_summary"]

        return submit(pid, operation, identity={"kind": "semantic-analyze", "stem_engine": requested_engine})

    @app.get("/api/projects/<pid>/semantic-score")
    def get_semantic_score(pid):
        if media_cache is None:
            return jsonify(error="语义缓存未初始化"), 404
        state = projects.load(pid)
        summary = state.get("semantic_summary") or {}
        audio_sha = summary.get("audio_sha256") or state.get("audio_sha256")
        score_key = summary.get("score_key")
        if not audio_sha or not score_key:
            return jsonify(error="尚未执行 5 轨语义分析"), 404
        score = media_cache.get_music_score(audio_sha, score_key)
        if score is None:
            return jsonify(error="语义乐谱缓存已清理或不存在"), 404
        return jsonify(score)

    @app.post("/api/batch/analyze")
    def analyze_batch():
        payload = request.json
        if not isinstance(payload, dict):
            raise ValueError("批量分析请求必须为对象")
        project_ids = payload.get("projects")
        if not isinstance(project_ids, list) or not 2 <= len(project_ids) <= MAX_BATCH_SIZE:
            raise ValueError(f"批量分析需要选择 2–{MAX_BATCH_SIZE} 首歌曲")
        if any(not isinstance(project_id, str) or not project_id for project_id in project_ids):
            raise ValueError("批量分析项目 ID 无效")
        if len(set(project_ids)) != len(project_ids):
            raise ValueError("批量分析不能重复选择同一首歌曲")
        max_parallel = payload.get("max_parallel", 2)
        if type(max_parallel) is not int or max_parallel not in (1, 2):
            raise ValueError("批量并行数只能为 1 或 2")

        options = {
            key: value for key, value in payload.items()
            if key not in ("projects", "max_parallel")
        }
        return jsonify(submit_batch_analysis(
            project_ids,
            options,
            max_parallel,
            persistent_spec={
                "kind": "analysis",
                "projects": project_ids,
                "options": options,
                "max_parallel": max_parallel,
            },
        ))
