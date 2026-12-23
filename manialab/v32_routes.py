"""HTTP routes and compatibility facade for the modularized ``manialab.v32`` package."""
from __future__ import annotations

from functools import partial
from pathlib import Path
import sys

from flask import jsonify, request

from .audio_io import decode
from .domain import parse_osu
from .separation import Separator
from .torosu_bridge import analyze_osu_text, convert_osu_text, ln_shape_osu_text
from .v32.options import (
    DIVISIONS,
    TIMING_FIELDS,
    _ALLOWED_PAYLOAD,
    _analysis_audio_sha256,
    _read_lora_base_model,
    _request_options,
    _validate_lora_base_model,
    scan_local_loras,
)
from .v32.pipeline import build_v32_operation
from .v32.postprocess import (
    _analyze_torosu_metrics,
    _apply_paragraph_guard,
    _apply_structure_motif_links,
    _compose_ranked_phrase_chart,
    _dynamic_v32_sections,
    _has_production_section_worker,
    _ln_gap_repairs_preserve_short_long_buckets,
    _mixed_audio_rms,
    _postprocess_generated_notes,
    _repair_native_collisions,
    _resolve_lane_overlaps_on_grid,
    _run_sculptural_rearrange_with_fallback,
    _separation_energy,
    _structure_arc_stems,
    _surgical_release_handover,
    detect_leak_radar_bookmarks,
)
from .v32_charts import _format_sections, sections
from .v32_phrase_composer import compose_ranked_phrases, repair_release_handovers
from .v32_structure_arc import analyze_structure_arc
from .v32_vocal_boost import prepare_vocal_boost
from .v32_vocal_fusion import detect_abnormal_dropouts


def register_v32_routes(
    app,
    *,
    engine,
    projects,
    submit,
    current_audio,
    requested_tempo,
    resources,
    separator=None,
    task_service=None,
):
    resources = Path(resources)
    separator = separator or Separator(resources, profile="six")
    task_service = task_service or app.extensions.get("task_service")
    app.extensions["v32_separator"] = separator
    app.extensions["v32_operation_factory"] = partial(
        build_v32_operation,
        projects=projects,
        current_audio=current_audio,
        engine=engine,
        resources=resources,
        separator=separator,
        requested_tempo=requested_tempo,
    )

    @app.get("/api/loras")
    def local_loras():
        return jsonify(items=scan_local_loras(resources))

    @app.post("/api/v32/lora-check")
    def check_lora_base():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or set(payload) != {"path", "model_variant"}:
            raise ValueError("LoRA 底座核验请求格式无效")
        lora_path = payload["path"]
        model_variant = payload["model_variant"]
        if not isinstance(lora_path, str) or not lora_path.strip():
            raise ValueError("请填写有效的 LoRA 目录路径")
        if model_variant not in ("v32", "v32-mini"):
            raise ValueError("V32 引擎类型无效")
        base_variant = _read_lora_base_model(lora_path.strip())
        return jsonify(
            base_model=base_variant,
            compatible=base_variant == model_variant,
        )

    @app.get("/api/v32/status")
    def v32_status():
        status = engine.status()
        status["separation_available"] = bool(separator.status().get("available"))
        return jsonify(status)

    def submit_v32_install():
        status = engine.status()
        if not status.get("install_available"):
            raise ValueError("当前发行包不含 V32 自动安装组件；请配置固定 Mapperatorinator 源码与运行环境")
        if task_service is None:
            raise ValueError("当前服务不支持全局后台任务")
        payload = request.get_json(silent=True)
        if payload is None:
            payload = {}
        if not isinstance(payload, dict) or set(payload) - {"use_mirrors"}:
            raise ValueError("V32 安装请求必须只包含国内镜像选项")
        use_mirrors = payload.get("use_mirrors", False)
        if type(use_mirrors) is not bool:
            raise ValueError("国内镜像选项必须为布尔值")

        def operation(_state, progress, cancelled):
            result = engine.install_runtime(
                progress=progress,
                cancelled=cancelled,
                use_mirrors=use_mirrors,
            )
            progress(100, "V32 推理环境已就绪")
            return result

        return jsonify(task_service.submit_global(
            operation,
            identity={"kind": "v32-runtime-install"},
        ))

    @app.post("/api/v32/install")
    def install_v32_global():
        return submit_v32_install()

    @app.get("/api/v32/install/<job_id>")
    def get_v32_install(job_id):
        if task_service is None:
            return jsonify(error="当前服务不支持全局后台任务"), 404
        job = task_service.get(job_id)
        if (not job or not job.get("global")
                or job.get("identity") != {"kind": "v32-runtime-install"}):
            return jsonify(error="V32 安装任务不存在"), 404
        return jsonify(job)

    @app.post("/api/projects/<pid>/v32-install")
    def install_v32_for_project(pid):
        return submit_v32_install()

    @app.post("/api/projects/<pid>/v32/generate")
    @app.post("/api/projects/<pid>/v32-generate")
    def generate_v32(pid):
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ValueError("V32 请求必须为 JSON 对象")
        operation = app.extensions["v32_operation_factory"](pid, payload)
        return submit(pid, operation, cleanup=operation.cleanup)
