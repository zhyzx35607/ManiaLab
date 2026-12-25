"""End-to-end ManiaLab 3.0 3-Stage LLM Director Agent pipeline."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from ..arrange import parameters
from ..arrange_config import DEFAULT_KEY_LAYOUTS
from ..audio_cache import sha256_file
from ..candidate_identity import new_candidate_id
from ..compiler.ascii_render import render_key_moments_ascii
from ..compiler.compiler import compile_chart
from ..compiler.default_blueprint import build_adaptive_blueprint
from ..fast_timing import analyze_fast_timing
from ..mapper_metadata import effective_metadata
from ..presets import DEFAULT_PRESET, canonical_preset_id
from ..semantic_score import analyze_or_load_music_score
from ..settings_routes import preferred_stem_engine
from ..stem_engine import TARGET_SR
from .analyst import analyze_song_concept
from .choreographer import choreograph_blueprint
from .critic import critique_and_refine
from .llm_client import OpenAICompatibleClient, load_llm_config, scrub_secret


def _resolve_tempo_dict(
    state: dict,
    *,
    audio_path: Path,
    audio_sha: str,
    work_dir: Path,
    media_cache: Any,
    explicit_bpm: float | None,
    explicit_offset: float | None,
    progress: Callable[[int, str], None],
    cancelled: Callable[[], bool],
) -> tuple[dict, bool]:
    """Return (tempo_dict, timing_cached_bool) without redundant work."""
    manual = state.get("manual_timing")
    analysis_tempo = (state.get("analysis") or {}).get("tempo")
    osz_tempo = state.get("osz_timing")
    timing_cached = False

    if isinstance(manual, dict) and manual.get("bpm"):
        base = dict(manual)
        timing_cached = True
    elif isinstance(analysis_tempo, dict) and analysis_tempo.get("bpm"):
        base = dict(analysis_tempo)
        timing_cached = True
    elif isinstance(osz_tempo, dict) and osz_tempo.get("bpm"):
        base = dict(osz_tempo)
        timing_cached = True
    elif media_cache is not None and isinstance(cached := media_cache.get_timing(audio_sha), dict):
        state["analysis"] = {**cached, "cached": True}
        base = dict(cached.get("tempo") or {"bpm": 120.0, "offset": 0.0, "meter": 4})
        timing_cached = True
    else:
        progress(10, "静默测拍（全局缓存未命中）")
        analysis = analyze_fast_timing(audio_path, work_dir, progress, cancelled)
        if media_cache is not None:
            media_cache.put_timing(audio_sha, analysis, title=state.get("title"))
        state["analysis"] = analysis
        base = dict(analysis.get("tempo") or {"bpm": 120.0, "offset": 0.0, "meter": 4})

    bpm = float(explicit_bpm if explicit_bpm is not None else base.get("bpm") or 120.0)
    offset = float(explicit_offset if explicit_offset is not None else base.get("offset") or 0.0)
    meter = int(base.get("meter") or 4)
    return {
        "bpm": bpm,
        "offset": offset,
        "meter": meter,
        "division": int(base.get("division") or 4),
        "source": "override" if (explicit_bpm is not None or explicit_offset is not None) else base.get("source", "auto"),
    }, timing_cached


def run_agent_generation(
    state: dict,
    *,
    audio_path: Path,
    work_dir: Path,
    data_root: Path,
    media_cache: Any,
    stem_engine: Any,
    keysets: list[int],
    style_preset: str = DEFAULT_PRESET,
    difficulty: float | None = None,
    draw_count: int = 1,
    director_prompt: str = "",
    variation_seed: int = 0,
    max_critic_rounds: int = 2,
    explicit_bpm: float | None = None,
    explicit_offset: float | None = None,
    metadata_override: dict | None = None,
    stem_engine_id: str | None = None,
    llm_client: OpenAICompatibleClient | None = None,
    progress: Callable[[int, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    """Execute the full cached 5-stem + 3-stage LLM Agent generation pipeline."""
    t_start = time.perf_counter()
    cb_progress = progress or (lambda _pct, _msg: None)
    cb_cancel = cancelled or (lambda: False)
    style_id = canonical_preset_id(style_preset or DEFAULT_PRESET)
    sorted_keysets = sorted({int(k) for k in keysets})
    draw_count = max(1, min(4, int(draw_count)))
    max_critic_rounds = max(0, min(2, int(max_critic_rounds)))

    if cb_cancel():
        raise InterruptedError("已取消，原有候选已保留")

    audio_sha = state.get("audio_sha256") or sha256_file(audio_path, cancelled=cb_cancel)
    state["audio_sha256"] = audio_sha

    # 1. Timing (Layer 1 cache)
    tempo, timing_cached = _resolve_tempo_dict(
        state,
        audio_path=audio_path,
        audio_sha=audio_sha,
        work_dir=work_dir,
        media_cache=media_cache,
        explicit_bpm=explicit_bpm,
        explicit_offset=explicit_offset,
        progress=cb_progress,
        cancelled=cb_cancel,
    )
    if cb_cancel():
        raise InterruptedError("已取消，原有候选已保留")

    # 2. 5-Stem Separation (Layer 2 cache)
    chosen_engine = stem_engine_id or preferred_stem_engine(data_root)
    cb_progress(22, "命中 5 轨缓存或执行分轨")
    stems, stem_manifest = stem_engine.separate_to_cache(
        audio_path,
        audio_sha256=audio_sha,
        media_cache=media_cache,
        engine_id=chosen_engine,
        work_dir=work_dir,
        progress=lambda pct, msg: cb_progress(22 + int(pct * 0.25), msg),
        cancelled=cb_cancel,
        allow_fallback=True,
        title=state.get("title"),
    )
    if cb_cancel():
        raise InterruptedError("已取消，原有候选已保留")

    # 3. Music Semantic Score (Layer 3 cache)
    cb_progress(50, "加载/生成 5 轨逐拍语义乐谱")
    music_score, score_cached, score_key = analyze_or_load_music_score(
        audio_sha,
        media_cache=media_cache,
        stems=stems,
        sample_rate=int(stem_manifest.get("sample_rate", TARGET_SR)),
        bpm=tempo["bpm"],
        offset_ms=tempo["offset"],
        meter=tempo["meter"],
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
        "song_profile": music_score["song_profile"],
        "section_count": len(music_score["sections"]),
        "repeat_group_count": len(music_score["repeat_groups"]),
        "vocal_phrase_count": len(music_score["vocal_phrases"]),
        "drum_summary": music_score["drum_summary"],
    }

    # Resolve LLM client (either injected for tests/callers or loaded from user settings).
    client = llm_client
    secret_to_scrub = ""
    if client is None:
        cfg = load_llm_config(data_root)
        secret_to_scrub = cfg.api_key
        if cfg.is_configured:
            client = OpenAICompatibleClient(cfg)
    else:
        secret_to_scrub = getattr(getattr(client, "config", None), "api_key", "")

    base_meta = effective_metadata(state)
    ov_meta = metadata_override if isinstance(metadata_override, dict) else {}
    title_str = str(ov_meta.get("TitleUnicode") or base_meta.get("TitleUnicode") or state.get("title") or "Untitled")
    artist_str = str(ov_meta.get("ArtistUnicode") or base_meta.get("ArtistUnicode") or state.get("artist") or "Unknown")
    creator_str = str(ov_meta.get("creator") or ov_meta.get("Creator") or base_meta.get("Creator") or "ManiaLab").strip()[:64] or "ManiaLab"
    base_suffix = str(ov_meta.get("version_suffix") or "").strip()[:48]
    audio_filename = Path(str(state.get("audio") or "audio.ogg")).name

    generated_candidates: list[dict] = []
    prior_concepts: list[dict] = []
    overall_mode = "llm_agent" if client is not None else "adaptive_fallback"
    last_ascii_preview = ""

    for take_idx in range(1, draw_count + 1):
        if cb_cancel():
            raise InterruptedError("已取消，原有候选已保留")
        for k_idx, target_keys in enumerate(sorted_keysets):
            if cb_cancel():
                raise InterruptedError("已取消，原有候选已保留")
            step_pct = 55 + int(40 * ((take_idx - 1) * len(sorted_keysets) + k_idx) / max(1, draw_count * len(sorted_keysets)))
            version_suffix = base_suffix
            if draw_count > 1:
                version_suffix = f"{version_suffix} Take {take_idx}".strip()
            chart_version = f"{target_keys}K {version_suffix}".strip() or f"ManiaLab 3.0 {target_keys}K"
            meta_copy = {
                "creator": creator_str,
                "version_suffix": version_suffix,
            }

            agent_trace: dict[str, Any] = {
                "mode": "llm_agent" if client is not None else "adaptive_fallback",
                "model": client.config.model if client is not None else None,
                "fallback_reason": None,
                "critic_rounds": [],
                "approved": True,
                "token_usage": None,
            }
            compiled: dict
            blueprint: dict
            ascii_preview: str

            if client is not None:
                try:
                    cb_progress(step_pct, f"Stage 1 理解音乐 · {target_keys}K Take {take_idx}")
                    concept = analyze_song_concept(
                        music_score,
                        client=client,
                        keys=target_keys,
                        style_preset=style_id,
                        target_stars=difficulty,
                        director_prompt=director_prompt,
                        take_index=take_idx,
                        prior_concepts=prior_concepts,
                    )
                    prior_concepts.append(concept)
                    agent_trace["concept_title"] = concept.get("title", "")
                    agent_trace["take_angle"] = concept.get("take_angle", "")
                    agent_trace["creative_highlights"] = concept.get("creative_highlights", [])

                    cb_progress(min(94, step_pct + 8), f"Stage 2 分段自由编舞 · {target_keys}K Take {take_idx}")
                    blueprint = choreograph_blueprint(
                        music_score,
                        concept,
                        client=client,
                        keys=target_keys,
                        style_preset=style_id,
                        target_stars=difficulty,
                        director_prompt=director_prompt,
                    )

                    cb_progress(min(96, step_pct + 15), f"Stage 3 视觉化审谱自检 · {target_keys}K Take {take_idx}")
                    reviewed = critique_and_refine(
                        music_score,
                        blueprint,
                        client=client,
                        title=title_str,
                        artist=artist_str,
                        creator=creator_str,
                        version=chart_version,
                        audio=audio_filename,
                        max_rounds=max_critic_rounds,
                        target_stars=difficulty,
                        director_prompt=director_prompt,
                    )
                    compiled = reviewed["compiled"]
                    blueprint = reviewed["blueprint"]
                    ascii_preview = reviewed["ascii_preview"]
                    agent_trace["critic_rounds"] = reviewed["critic_rounds"]
                    agent_trace["approved"] = reviewed["approved"]
                    agent_trace["token_usage"] = dict(client.usage_totals)
                except Exception as err:
                    safe_reason = scrub_secret(err, secret_to_scrub)[:240]
                    agent_trace["mode"] = "adaptive_fallback"
                    agent_trace["fallback_reason"] = safe_reason
                    overall_mode = "adaptive_fallback"
                    cb_progress(min(95, step_pct + 10), f"LLM 调用异常，已切换本地自适应蓝图")
                    blueprint = build_adaptive_blueprint(
                        music_score,
                        keys=target_keys,
                        target_stars=difficulty,
                        style_preset=style_id,
                        director_prompt=director_prompt,
                        variation_seed=variation_seed + (take_idx - 1) * 3,
                    )
                    compiled = compile_chart(
                        music_score,
                        blueprint,
                        title=title_str,
                        artist=artist_str,
                        creator=creator_str,
                        version=chart_version,
                        audio=audio_filename,
                    )
                    ascii_preview = render_key_moments_ascii(
                        compiled["notes"], music_score, keys=target_keys, division=blueprint["division"], max_windows=4, window_bars=2,
                    )
            else:
                cb_progress(step_pct, f"本地自适应编舞 · {target_keys}K Take {take_idx}")
                blueprint = build_adaptive_blueprint(
                    music_score,
                    keys=target_keys,
                    target_stars=difficulty,
                    style_preset=style_id,
                    director_prompt=director_prompt,
                    variation_seed=variation_seed + (take_idx - 1) * 3,
                )
                compiled = compile_chart(
                    music_score,
                    blueprint,
                    title=title_str,
                    artist=artist_str,
                    creator=creator_str,
                    version=chart_version,
                    audio=audio_filename,
                )
                ascii_preview = render_key_moments_ascii(
                    compiled["notes"], music_score, keys=target_keys, division=blueprint["division"], max_windows=4, window_bars=2,
                )

            last_ascii_preview = ascii_preview
            metrics = compiled["metrics"]
            creation_notes = compiled["creation_notes"]
            prefs = parameters({
                "keys": target_keys,
                "key_layout": DEFAULT_KEY_LAYOUTS[target_keys],
            })
            report = {
                "metrics": metrics,
                "guardrails": compiled["guardrail_report"],
                "compile_ms": compiled["compile_ms"],
                "v32": {
                    "target_keys": target_keys,
                    "difficulty": difficulty if difficulty is not None else metrics.get("stars", 0.0),
                    "star_measurement": {"stars": metrics.get("stars", 0.0)},
                    "style_preset": style_id,
                    "director_prompt": director_prompt,
                    "creation_notes": creation_notes,
                    "stem_engine": stem_manifest["engine_id"],
                    "neural_stems": bool(stem_manifest.get("neural", True)),
                    "cache": {
                        "timing_cached": timing_cached,
                        "stems_cached": bool(stem_manifest.get("cached", False)),
                        "score_cached": bool(score_cached),
                    },
                    "agent": agent_trace,
                },
                "agent": agent_trace,
                "ascii_preview": ascii_preview,
                "blueprint_summary": {
                    "division": blueprint["division"],
                    "concept_summary": blueprint["concept_summary"],
                    "section_count": len(blueprint["sections"]),
                    "motif_link_count": len(blueprint["motif_links"]),
                    "beat_override_count": len(blueprint["beat_overrides"]),
                },
            }
            candidate = {
                "candidate_id": new_candidate_id(),
                "mode": "audio",
                "notes": [n.data() for n in compiled["notes"]],
                "settings": prefs,
                "report": report,
                "selection": {
                    "message": (
                        f"ManiaLab 3.0 {'LLM 导演 Agent' if agent_trace['mode'] == 'llm_agent' else '本地自适应蓝图'} "
                        f"原生 {target_keys}K 编译（Take {take_idx}）。"
                    ),
                    "layout_origin": "agent_v3",
                    "preset": style_id,
                },
                "preset": style_id,
                "style_preset": style_id,
                "director_prompt": director_prompt,
                "take_index": take_idx,
                "timing_source": tempo.get("source", "auto"),
                "metadata": meta_copy,
                "bpm": tempo["bpm"],
                "offset": tempo["offset"],
                "division": blueprint["division"],
                "meter": tempo["meter"],
                "audio_shift_ms": float(state.get("audio_shift_ms", 0) or 0),
                "timing_revision": 3,
                "timing_confirmed": True,
                "source_audio_sha256": audio_sha,
                "creation_notes": creation_notes,
                "ascii_preview": ascii_preview,
                "agent_mode": agent_trace["mode"],
                "created": time.time(),
                "elapsed_seconds": round(time.perf_counter() - t_start, 3),
                "event_count": len(compiled["notes"]),
                "leak_radar_bookmarks": [],
            }
            generated_candidates.append(candidate)

    if sha256_file(audio_path, cancelled=cb_cancel) != audio_sha:
        raise ValueError("生成期间项目音频发生变化，候选未保存")
    if cb_cancel():
        raise InterruptedError("已取消，原有候选已保留")

    state["variants"] = (state.get("variants", []) + generated_candidates)[-16:]
    state["active"] = len(state["variants"]) - 1
    state["settings"] = generated_candidates[-1]["settings"].copy()
    cb_progress(100, f"已完成，生成 {len(generated_candidates)} 份谱面")

    candidate_ids = [c["candidate_id"] for c in generated_candidates]
    result = {
        "candidate_ids": candidate_ids,
        "keysets": [c["settings"]["keys"] for c in generated_candidates],
        "draw_count": draw_count,
        "reports": [c["report"] for c in generated_candidates],
        "agent_mode": overall_mode,
        "ascii_preview": last_ascii_preview,
        "cache_hits": {
            "timing_cached": timing_cached,
            "stems_cached": bool(stem_manifest.get("cached", False)),
            "score_cached": bool(score_cached),
        },
    }
    if len(candidate_ids) == 1:
        result["candidate_id"] = candidate_ids[0]
        result["report"] = generated_candidates[0]["report"]
    return result
