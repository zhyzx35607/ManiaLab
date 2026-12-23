"""Fast local timing analysis routes (single and batch) for the V32 workflow."""
from __future__ import annotations

from flask import jsonify, request

from .chart_workspace import audio_work
from .fast_timing import analyze_fast_timing
from .task_service import MAX_BATCH_SIZE


def register_analysis_routes(app, *, projects, task_service, current_audio, submit,
                             requested_shift, services):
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
            work = audio_work(projects.path(pid), state)
            state["analysis"] = analyze_fast_timing(
                current_audio(state), work, progress, cancelled,
            )
            state["settings"] = prefs
            state["analysis_options"] = {"engine": "fast_timing"}
            state["audio_shift_ms"] = requested_shift(payload, state)
            state.pop("expression", None)
            state.pop("plan", None)
            state["active"] = -1
            return {
                "candidates": len(state["analysis"].get("candidates", [])),
                "fast_timing_only": True,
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
