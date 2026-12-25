"""HTTP routes for ManiaLab 3.0 3-Stage LLM Director Agent generation."""
from __future__ import annotations

import math
from pathlib import Path
import re
import secrets

from flask import jsonify, request

from .agent.pipeline import VALID_GENERATION_MODES, run_agent_generation
from .arrange_config import DEFAULT_KEY_LAYOUTS
from .candidate_routes import _completed_batch_candidates, _normalize_keysets, _validate_override
from .presets import DEFAULT_PRESET, canonical_preset_id
from .settings_routes import STEM_ENGINES
from .task_service import MAX_BATCH_SIZE


def _parse_agent_options(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Agent 制谱请求必须为 JSON 对象")
    keysets = _normalize_keysets(payload)
    raw_style = payload.get("style_preset") or payload.get("preset") or DEFAULT_PRESET
    style_preset = canonical_preset_id(raw_style)

    difficulty = payload.get("difficulty")
    if difficulty is not None:
        if isinstance(difficulty, bool) or not isinstance(difficulty, (int, float)) or not math.isfinite(difficulty) or not 0 <= difficulty <= 15:
            raise ValueError("目标星数必须在 0–15 之间")
        difficulty = float(difficulty)

    draw_count = payload.get("draw_count", 1)
    if type(draw_count) is not int or not 1 <= draw_count <= 4:
        raise ValueError("draw_count 必须为 1–4 的整数")

    director_prompt = payload.get("director_prompt", "") or ""
    if not isinstance(director_prompt, str) or len(director_prompt) > 600:
        raise ValueError("director_prompt 必须为不超过 600 字的文本")
    director_prompt = director_prompt.strip()

    variation_seed = payload.get("variation_seed", 0)
    if type(variation_seed) is not int or variation_seed < 0:
        raise ValueError("variation_seed 必须为非负整数")

    max_critic_rounds = payload.get("max_critic_rounds", 2)
    if type(max_critic_rounds) is not int or not 0 <= max_critic_rounds <= 2:
        raise ValueError("max_critic_rounds 必须为 0–2 的整数")

    explicit_bpm = payload.get("bpm")
    if explicit_bpm is not None:
        if isinstance(explicit_bpm, bool) or not isinstance(explicit_bpm, (int, float)) or not math.isfinite(explicit_bpm) or not 10 <= explicit_bpm <= 1000:
            raise ValueError("BPM 必须在 10–1000 之间")
        explicit_bpm = float(explicit_bpm)

    explicit_offset = payload.get("offset")
    if explicit_offset is not None:
        if isinstance(explicit_offset, bool) or not isinstance(explicit_offset, (int, float)) or not math.isfinite(explicit_offset) or abs(explicit_offset) > 600000:
            raise ValueError("Offset 超出有效范围")
        explicit_offset = float(explicit_offset)

    stem_engine_id = payload.get("stem_engine")
    if stem_engine_id is not None and stem_engine_id not in STEM_ENGINES:
        raise ValueError("stem_engine 必须为 bs_roformer_sw 或 htdemucs_6s")

    generation_mode = payload.get("generation_mode", "v32_agent")
    if generation_mode not in VALID_GENERATION_MODES:
        raise ValueError("generation_mode 必须为 v32_agent、v32_pure 或 ab_compare")

    model_variant = payload.get("model_variant")
    if model_variant is not None and model_variant not in ("v32", "v32-mini"):
        raise ValueError("model_variant 必须为 v32 或 v32-mini")

    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    return {
        "keysets": keysets,
        "keys": keysets[0],
        "style_preset": style_preset,
        "difficulty": difficulty,
        "draw_count": draw_count,
        "director_prompt": director_prompt,
        "variation_seed": variation_seed,
        "max_critic_rounds": max_critic_rounds,
        "bpm": explicit_bpm,
        "offset": explicit_offset,
        "stem_engine": stem_engine_id,
        "generation_mode": generation_mode,
        "model_variant": model_variant,
        "metadata": metadata,
    }


def register_agent_routes(
    app,
    *,
    projects,
    task_service,
    current_audio,
    submit,
    data_root: Path,
    media_cache,
    stem_engine,
    v32_engine=None,
    resources: Path | None = None,
):
    data_root = Path(data_root).resolve()

    def _build_operation(pid: str, opts: dict, *, batch_key: str | None = None):
        def operation(state, progress, cancelled):
            if state.get("mode") != "audio":
                raise ValueError("Agent 制谱只支持音频或 .osz 音源包项目")
            if batch_key is not None:
                existing = _completed_batch_candidates(state, batch_key)
                if existing is not None:
                    return existing
            audio_path = current_audio(state)
            work_dir = projects.path(pid)
            llm_client = app.extensions.get("agent_llm_client")
            old_ids = {
                item.get("candidate_id") for item in state.get("variants", [])
                if isinstance(item, dict)
            }
            result = run_agent_generation(
                state,
                audio_path=audio_path,
                work_dir=work_dir,
                data_root=data_root,
                media_cache=media_cache,
                stem_engine=stem_engine,
                keysets=opts["keysets"],
                style_preset=opts["style_preset"],
                difficulty=opts["difficulty"],
                draw_count=opts["draw_count"],
                director_prompt=opts["director_prompt"],
                variation_seed=opts["variation_seed"],
                max_critic_rounds=opts["max_critic_rounds"],
                explicit_bpm=opts["bpm"],
                explicit_offset=opts["offset"],
                metadata_override=opts["metadata"],
                stem_engine_id=opts["stem_engine"],
                llm_client=llm_client,
                v32_engine=app.extensions.get("v32_engine") or v32_engine,
                v32_operation_factory=app.extensions.get("v32_operation_factory"),
                pid=pid,
                generation_mode=opts["generation_mode"],
                model_variant=opts["model_variant"],
                resources=resources,
                progress=progress,
                cancelled=cancelled,
            )
            if batch_key is not None:
                for item in state.get("variants", []):
                    if isinstance(item, dict) and item.get("candidate_id") not in old_ids:
                        item["batch_identity"] = batch_key
            return result

        return operation

    @app.post("/api/projects/<pid>/agent-generate")
    def agent_generate_single(pid):
        payload = request.get_json(silent=True) or {}
        opts = _parse_agent_options(payload)
        op = _build_operation(pid, opts)
        return submit(pid, op, identity={
            "kind": "agent-generate",
            "keysets": opts["keysets"],
            "style_preset": opts["style_preset"],
            "draw_count": opts["draw_count"],
            "variation_seed": opts["variation_seed"],
        })

    def _submit_batch_agent(payload: dict, *, lineage_items=(), resume_chain=()):
        if not isinstance(payload, dict):
            raise ValueError("批量 Agent 制谱请求必须为 JSON 对象")
        project_ids = payload.get("projects")
        if (not isinstance(project_ids, list)
                or not 1 <= len(project_ids) <= MAX_BATCH_SIZE
                or any(not isinstance(pid, str) or not pid for pid in project_ids)):
            raise ValueError(f"批量制谱需要选择 1–{MAX_BATCH_SIZE} 首歌曲")
        if len(set(project_ids)) != len(project_ids):
            raise ValueError("批量制谱不能重复选择同一首歌曲")

        global_opts = _parse_agent_options(payload)
        scribe = str(payload.get("scribe") or (global_opts["metadata"] or {}).get("creator") or "ManiaLab").strip()[:64] or "ManiaLab"
        suffix = str(payload.get("version_suffix") or "").strip()[:48]

        raw_overrides = payload.get("per_project_overrides") or {}
        if not isinstance(raw_overrides, dict):
            raise ValueError("per_project_overrides 必须为对象")
        overrides = {
            pid: _validate_override(cfg)
            for pid, cfg in raw_overrides.items()
            if pid in project_ids and cfg is not None
        }

        batch_key = payload.get("batch_key")
        if not isinstance(batch_key, str) or not re.fullmatch(r"[0-9a-f]{24}", batch_key):
            batch_key = secrets.token_hex(12)

        entries = []
        for pid in project_ids:
            state = projects.load(pid)
            if state.get("id") != pid or state.get("mode") != "audio":
                raise ValueError("批量制谱只能选择音频项目")
            current_audio(state)
            ov = overrides.get(pid, {})
            item_keysets = ov.get("keysets", global_opts["keysets"])
            item_opts = {
                **global_opts,
                "keysets": item_keysets,
                "keys": item_keysets[0],
                "style_preset": ov.get("style_preset", global_opts["style_preset"]),
                "difficulty": ov.get("difficulty", global_opts["difficulty"]),
                "draw_count": ov.get("draw_count", global_opts["draw_count"]),
                "director_prompt": ov.get("director_prompt", global_opts["director_prompt"]),
                "bpm": ov.get("bpm", global_opts["bpm"]),
                "offset": ov.get("offset", global_opts["offset"]),
                "variation_seed": ov.get("variation_seed", global_opts["variation_seed"]),
                "metadata": {"creator": scribe, "version_suffix": suffix},
            }
            op = _build_operation(pid, item_opts, batch_key=batch_key)
            entries.append({
                "project": pid,
                "title": state.get("title"),
                "operation": op,
                "completed_check": lambda song, bk=batch_key: _completed_batch_candidates(song, bk),
            })

        persistent_spec = {
            "kind": "agent-generation",
            "payload": {
                **{k: v for k, v in payload.items() if k != "resumed_from"},
                "batch_key": batch_key,
                "per_project_overrides": overrides,
            },
            "batch_key": batch_key,
            "lineage_items": list(lineage_items),
            "resume_chain": list(resume_chain),
        }
        return task_service.submit_batch(
            entries,
            max_parallel=1,
            identity={
                "kind": "agent-generation",
                "projects": project_ids,
                "style_preset": global_opts["style_preset"],
                "keysets": global_opts["keysets"],
                "draw_count": global_opts["draw_count"],
                "per_project_overrides": overrides,
            },
            min_items=1,
            persistent_spec=persistent_spec,
        )

    app.extensions["agent_batch_submit"] = _submit_batch_agent

    @app.post("/api/batch/agent-generate")
    def agent_generate_batch():
        payload = request.get_json(silent=True) or {}
        return jsonify(_submit_batch_agent(payload))
