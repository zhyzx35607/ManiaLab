"""End-to-end ManiaLab 3.0 generation pipeline.

Architecture (Ticket #13):
- Quality floor >= ManiaLab 2.0: when local ``v32_engine`` is available, the
  pipeline runs the FULL 2.0 flagship Mapperatorinator ``v32`` stack
  (Demucs vocal boost + ``generate_sections`` + vocal gap fill + dropout
  rescue + air LN tail trim + release handover + Torosu/Sculptural 6-10K).
- LLM Director Agent acts in two non-destructive surgical spots:
  1. Pre-V32: strictly bounded ``section_arc_overrides`` (diff delta ±0.5, LN).
  2. Post-V32: localized micro-designs via ``surgical_editor.py`` guarded by
     ``validate_surgical_floor`` (preserving 90%+ of V32's native patterns).
- Modes: ``v32_agent`` (default), ``v32_pure`` (flagship 2.0 direct),
  ``ab_compare`` (both from a SINGLE cached V32 GPU run).
- Offline/no-GPU fallback: falls back cleanly to the ergonomic compiler.
"""
from __future__ import annotations

import copy
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Callable

from ..arrange import parameters
from ..arrange_config import DEFAULT_KEY_LAYOUTS
from ..audio_cache import sha256_file
from ..candidate_identity import new_candidate_id
from ..compiler.ascii_render import render_key_moments_ascii
from ..compiler.compiler import compile_chart
from ..compiler.default_blueprint import build_adaptive_blueprint
from ..compiler.guardrails import evaluate_compiled_chart
from ..compiler.high_diff_elevator import elevate_to_high_diff_release
from ..domain import Note, export_osu, parse_osu
from ..fast_timing import analyze_fast_timing
from ..mapper_metadata import effective_metadata
from ..media_cache import v32_skeleton_key
from ..presets import DEFAULT_PRESET, canonical_preset_id
from ..semantic_score import analyze_or_load_music_score
from ..settings_routes import preferred_stem_engine
from ..stem_engine import TARGET_SR
from ..timing_fitting import refine_bpm_phase_lock
from ..v32_descriptors import KEY_STYLE_DESCRIPTORS
from .analyst import analyze_song_concept
from .choreographer import choreograph_blueprint
from .cpop_profile import resolve_cpop_v32_conditioning
from .critic import critique_and_refine
from .llm_client import OpenAICompatibleClient, load_llm_config, scrub_secret
from .surgical_director import direct_surgical_polish, plan_v32_section_arc


VALID_GENERATION_MODES = ("v32_agent", "v32_pure", "ab_compare")


def _select_v32_variant(status: dict, requested: str | None = None) -> str | None:
    """Default to flagship ``v32``; fall back to ``v32-mini`` only if ``v32`` isn't ready."""
    models = status.get("models") or {}

    def _ready(name: str) -> bool:
        info = models.get(name) or {}
        return bool(info.get("ready") or info.get("available"))

    if requested in ("v32", "v32-mini"):
        if _ready(requested):
            return requested
        alt = "v32-mini" if requested == "v32" else "v32"
        return alt if _ready(alt) else None
    if _ready("v32"):
        return "v32"
    if _ready("v32-mini"):
        return "v32-mini"
    return None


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
        progress(6, "静默测拍（全局缓存未命中）")
        analysis = analyze_fast_timing(audio_path, work_dir, progress, cancelled)
        if media_cache is not None:
            media_cache.put_timing(audio_sha, analysis, title=state.get("title"))
        state["analysis"] = analysis
        base = dict(analysis.get("tempo") or {"bpm": 120.0, "offset": 0.0, "meter": 4})

    bpm = float(explicit_bpm if explicit_bpm is not None else base.get("bpm") or 120.0)
    offset = float(explicit_offset if explicit_offset is not None else base.get("offset") or 0.0)
    meter = int(base.get("meter") or 4)
    raw_cands = base.get("candidates") if isinstance(base.get("candidates"), list) else []
    compact_cands = [
        {
            "bpm": float(c["bpm"]),
            "offset": float(c["offset"]),
            "score": round(float(c.get("score") or 0.0), 3),
        }
        for c in raw_cands[:5]
        if isinstance(c, dict) and c.get("bpm") is not None and c.get("offset") is not None
    ]
    # Ensure v32/pipeline.py sees a valid revision>=3 analysis matching audio_sha256.
    if not isinstance(state.get("analysis"), dict) or int((state.get("analysis") or {}).get("revision") or 0) < 3:
        state["analysis"] = {
            "revision": 9,
            "audio_sha256": audio_sha,
            "fast_timing_only": True,
            "tempo": {
                "bpm": bpm,
                "offset": offset,
                "division": int(base.get("division") or 4),
                "meter": meter,
                "stable": bool(base.get("stable", True)),
                "source": base.get("source", "osz_redline"),
                "candidates": compact_cands,
            },
            "candidates": [],
            "timing_attacks": [],
        }
    return {
        "bpm": bpm,
        "offset": offset,
        "meter": meter,
        "division": int(base.get("division") or 4),
        "source": "override" if (explicit_bpm is not None or explicit_offset is not None) else base.get("source", "auto"),
        "confidence": float(base["confidence"]) if isinstance(base.get("confidence"), (int, float)) else None,
        "stable": bool(base.get("stable", True)),
        "reliability": str(base.get("reliability") or "")[:240],
        "candidates": compact_cands,
    }, timing_cached


def _note_objs_from_dicts(raw_notes: list[dict], keys: int) -> list[Note]:
    out = []
    for item in raw_notes or []:
        if not isinstance(item, dict) or "start" not in item:
            continue
        lane = max(0, min(keys - 1, int(item.get("lane", 0))))
        s = int(item["start"])
        e = int(item.get("end", s))
        out.append(Note(start=s, end=max(s, e), lane=lane, strength=float(item.get("strength", 1.0)), source=str(item.get("source", "v32"))))
    out.sort(key=lambda n: (n.start, n.lane, n.end))
    return out


def _build_section_eval(music_score: dict, bpm: float, offset_ms: float, meter: int) -> list[dict]:
    bar_ms = (60000.0 / max(10.0, bpm)) * meter
    return [
        {
            "section_id": s["section_id"],
            "role": s["role"],
            "start_ms": offset_ms + s["start_bar"] * bar_ms,
            "end_ms": offset_ms + s["end_bar"] * bar_ms,
        }
        for s in (music_score.get("sections") or [])
    ]


def _run_flagship_v32_path(
    *,
    pid: str,
    state: dict,
    data_root: Path,
    audio_path: Path,
    audio_sha: str,
    tempo: dict,
    music_score: dict,
    stems: dict[str, Any] | None,
    stem_manifest: dict,
    timing_cached: bool,
    score_cached: bool,
    v32_engine: Any,
    v32_operation_factory: Any,
    resources: Path | None,
    sorted_keysets: list[int],
    style_id: str,
    difficulty: float | None,
    draw_count: int,
    director_prompt: str,
    variation_seed: int,
    max_critic_rounds: int,
    generation_mode: str,
    model_variant: str,
    metadata_override: dict | None,
    client: OpenAICompatibleClient | None,
    secret_to_scrub: str,
    cb_progress: Callable[[int, str], None],
    cb_cancel: Callable[[], bool],
    t_start: float,
) -> dict:
    """Execute full-strength 2.0 V32 flagship base + optional surgical Agent polish."""
    # Fine-BPM phase-lock refinement using separated drum stem when timing is auto-detected.
    if stems and tempo.get("source") == "auto":
        try:
            lock = refine_bpm_phase_lock(
                stems,
                int(stem_manifest.get("sample_rate") or TARGET_SR),
                coarse_bpm=float(tempo["bpm"]),
                coarse_offset=float(tempo["offset"]),
            )
            if lock.get("refined"):
                tempo["bpm"] = lock["bpm"]
                tempo["offset"] = lock["offset"]
                tempo["phase_lock"] = lock
                if isinstance(state.get("analysis"), dict) and isinstance(state["analysis"].get("tempo"), dict):
                    state["analysis"]["tempo"]["bpm"] = lock["bpm"]
                    state["analysis"]["tempo"]["offset"] = lock["offset"]
                    state["analysis"]["tempo"]["phase_lock"] = lock
        except Exception:
            pass
    target_diff = float(difficulty) if difficulty is not None else None
    cpop_cond = resolve_cpop_v32_conditioning(
        style_preset=style_id,
        target_stars=target_diff,
        bpm=float(tempo["bpm"]),
        keys=sorted_keysets[0],
        director_prompt=director_prompt,
        music_score=music_score,
    )
    base_meta = effective_metadata(state)
    ov_meta = metadata_override if isinstance(metadata_override, dict) else {}
    title_str = str(ov_meta.get("TitleUnicode") or base_meta.get("TitleUnicode") or state.get("title") or "Untitled")
    artist_str = str(ov_meta.get("ArtistUnicode") or base_meta.get("ArtistUnicode") or state.get("artist") or "Unknown")
    creator_str = str(ov_meta.get("creator") or ov_meta.get("Creator") or base_meta.get("Creator") or "ManiaLab").strip()[:64] or "ManiaLab"
    base_suffix = str(ov_meta.get("version_suffix") or "").strip()[:48]
    audio_filename = Path(str(state.get("audio") or "audio.ogg")).name
    sec_eval = _build_section_eval(music_score, tempo["bpm"], tempo["offset"], tempo["meter"])

    # Stage 1: pre-V32 concept & bounded section arc overrides (only when LLM + agent mode active)
    concept: dict[str, Any] = {}
    arc_overrides: list[dict] = []
    llm_error: str | None = None
    if generation_mode != "v32_pure" and client is not None:
        try:
            cb_progress(32, f"Stage 1 理解 5 轨语义 · 规划 {model_variant} 起伏弧线")
            concept = analyze_song_concept(
                music_score,
                client=client,
                keys=sorted_keysets[0],
                style_preset=style_id,
                target_stars=target_diff,
                director_prompt=director_prompt,
                take_index=1,
            )
            arc_overrides = plan_v32_section_arc(
                music_score,
                concept,
                client=client,
                target_stars=target_diff,
                style_preset=style_id,
            )
        except Exception as err:
            llm_error = scrub_secret(err, secret_to_scrub)[:240]
            concept = {}
            arc_overrides = []

    # Run FULL 2.0 V32 flagship pipeline ONCE in an isolated state clone!
    use_mgrid = bool(cpop_cond.get("musical_grid", False))
    v32_payload: dict[str, Any] = {
        "preset": style_id,
        "style_preset": style_id,
        "director_prompt": director_prompt,
        "model_variant": model_variant,
        "keys": sorted_keysets[0],
        "keysets": sorted_keysets,
        "difficulty": cpop_cond["v32_difficulty"],
        "hold_note_ratio": cpop_cond["v32_hold_note_ratio"],
        "cfg_scale": cpop_cond.get("cfg_scale", 1.0),
        "timeshift_bias": cpop_cond.get("timeshift_bias", 0.4),
        "v32_bpm_multiplier": cpop_cond.get("v32_bpm_multiplier", 1),
        "torosu_ln_mode": cpop_cond["torosu_ln_mode"],
        "musical_grid": use_mgrid,
        "bpm": tempo["bpm"],
        "offset": tempo["offset"],
        "division": tempo["division"],
        "vocal_boost_mode": "demucs",
        "vocal_gap_fill": True,
        "pattern_composer_mode": cpop_cond.get("pattern_composer_mode", "ranked_composer"),
        "ranked_polish_mode": cpop_cond.get("ranked_polish_mode", "balanced"),
        "timing_confirmed": True,
        "metadata": {"creator": creator_str, "version_suffix": base_suffix},
    }
    desc_list = list(cpop_cond["descriptors"]) if cpop_cond.get("descriptors") is not None else []
    if desc_list:
        v32_payload["descriptors"] = desc_list
    neg_list = list(cpop_cond["negative_descriptors"]) if cpop_cond.get("negative_descriptors") is not None else []
    if neg_list:
        v32_payload["negative_descriptors"] = neg_list
    if variation_seed > 0:
        v32_payload["variation_seed"] = variation_seed
    # Keep ab_compare strictly isolated from LLM arc overrides so V32-Pure stays 100% pure!
    if arc_overrides and generation_mode == "v32_agent":
        if cpop_cond.get("star_tier") == "high_diff_release":
            arc_overrides = [
                {**ov, "difficulty_delta": round(max(-0.3, min(0.5, float(ov.get("difficulty_delta", 0.0)))), 3)}
                for ov in arc_overrides
            ]
        v32_payload["section_arc_overrides"] = arc_overrides

    tmp_state = copy.deepcopy(state)
    tmp_state["variants"] = []
    cb_progress(38, f"运行 2.0 满血 {model_variant} 旗舰基座（含 Demucs 人声凸显与精修）…")
    v32_op = v32_operation_factory(pid, v32_payload)
    committed = False
    try:
        v32_result = v32_op(
            tmp_state,
            lambda pct, msg: cb_progress(38 + int(pct * 0.42), f"{model_variant} 基座 · {msg}"),
            cb_cancel,
        )
        committed = True
    finally:
        cleanup = getattr(v32_op, "cleanup", None)
        if callable(cleanup):
            cleanup(_committed=committed)

    base_variants = list(tmp_state.get("variants") or [])
    if not base_variants:
        raise ValueError(f"满血 {model_variant} 基座未返回有效候选")

    skel_cached = bool(
        ((base_variants[-1].get("report") or {}).get("v32") or {}).get("skeleton_cached", False)
    )

    generated_candidates: list[dict] = []
    last_ascii_preview = ""
    tpl = (Path(resources) / "vendor" / "mapperatorinator" / "template.osu") if resources else None

    for base_var in base_variants:
        target_keys = int((base_var.get("settings") or {}).get("keys") or sorted_keysets[0])
        base_notes = _note_objs_from_dicts(base_var.get("notes") or [], target_keys)
        base_bpm = float(base_var.get("bpm") or tempo["bpm"])
        base_offset = float(base_var.get("offset") or tempo["offset"])
        base_meter = int(base_var.get("meter") or tempo["meter"])
        base_div = int(base_var.get("division") or tempo["division"])
        if isinstance(base_var.get("native_timing_points"), list):
            from ..export_routes import sync_single_redline_timing_points
            base_var["native_timing_points"] = sync_single_redline_timing_points(
                base_var["native_timing_points"], base_bpm, base_offset, base_meter,
            )

        # High-Difficulty Release/Hybrid elevation (rosu-pp closed loop on top of V32 skeleton)
        high_diff_report: dict | None = None
        if cpop_cond.get("star_tier") == "high_diff_release":
            cb_progress(82, f"高难压放混条升维 · rosu-pp 闭环逼近 {cpop_cond.get('high_diff_target_stars', 7.8):.1f}★")
            elev = elevate_to_high_diff_release(
                base_notes,
                keys=target_keys,
                bpm=base_bpm,
                offset_ms=base_offset,
                meter=base_meter,
                division=base_div,
                target_stars=float(cpop_cond.get("high_diff_target_stars") or target_diff or 7.8),
                music_score=music_score,
                stems=stems,
                sample_rate=int(stem_manifest.get("sample_rate") or TARGET_SR),
                template_path=tpl,
                seed=variation_seed,
            )
            base_notes = elev["notes"]
            base_var["notes"] = [n.data() for n in base_notes]
            high_diff_report = elev["report"]
            base_var["creation_notes"] = list(elev.get("creation_notes") or []) + list(base_var.get("creation_notes") or [])
            base_var.setdefault("report", {})["high_diff_elevation"] = high_diff_report

        # Measure real metrics of flagship V32 base chart (100% untouched!).
        base_osu = export_osu(
            base_notes,
            target_keys,
            tpl if (tpl and tpl.is_file()) else None,
            title=title_str,
            artist=artist_str,
            creator=creator_str,
            version=f"{model_variant} Pure {target_keys}K",
            audio=audio_filename,
            bpm=base_bpm,
            offset=base_offset,
            meter=base_meter,
        )
        base_metrics = evaluate_compiled_chart(
            base_notes, osu_text=base_osu, keys=target_keys, bpm=base_bpm, offset_ms=base_offset, sections=sec_eval,
        )
        base_ascii = render_key_moments_ascii(
            base_notes, music_score, keys=target_keys, division=base_div, max_windows=4, window_bars=2,
        )
        last_ascii_preview = base_ascii

        def _make_provenance(mode_label: str, *, note_count: int) -> dict:
            return {
                "timing_source": tempo.get("source", "auto"),
                "timing_bpm": base_bpm,
                "timing_offset": base_offset,
                "timing_confidence": tempo.get("confidence"),
                "timing_stable": bool(tempo.get("stable", True)),
                "timing_reliability": tempo.get("reliability", ""),
                "timing_candidates": tempo.get("candidates", []),
                "stem_engine": stem_manifest["engine_id"],
                "stem_source": stem_manifest.get("source", stem_manifest["engine_id"]),
                "neural_stems": bool(stem_manifest.get("neural", True)),
                "rhythm_source": f"v32_flagship_base ({model_variant})",
                "v32_model": model_variant,
                "generation_mode": mode_label,
                "skeleton_cached": skel_cached,
                "skeleton_note_count": note_count,
                "skeleton_fallback_reason": None,
                "cpop_conditioning": dict(cpop_cond),
            }

        # Emit pure V32 flagship candidate for ``v32_pure`` and ``ab_compare``.
        if generation_mode in ("v32_pure", "ab_compare"):
            pure_cand = copy.deepcopy(base_var)
            pure_cand["candidate_id"] = new_candidate_id()
            pure_cand["source_audio_sha256"] = audio_sha
            pure_cand["musical_grid"] = bool(base_var.get("musical_grid", use_mgrid))
            pure_cand["agent_mode"] = "v32_pure"
            pure_cand["ascii_preview"] = base_ascii
            pure_meta = dict(pure_cand.get("metadata") or {})
            pure_meta["creator"] = creator_str
            pure_meta["version_suffix"] = f"{base_suffix} V32-Pure".strip() if generation_mode == "ab_compare" else base_suffix
            pure_cand["metadata"] = pure_meta
            pure_rep = dict(pure_cand.get("report") or {})
            pure_rep["metrics"] = base_metrics
            pure_rep["provenance"] = _make_provenance("v32_pure", note_count=len(base_notes))
            pure_rep["ascii_preview"] = base_ascii
            pure_rep["agent"] = {
                "mode": "v32_pure",
                "model": None,
                "fallback_reason": None,
                "critic_rounds": [],
                "approved": True,
                "token_usage": None,
            }
            pure_rep["v32"] = {
                **(pure_rep.get("v32") or {}),
                "target_keys": target_keys,
                "model_variant": model_variant,
                "star_measurement": {"stars": base_metrics.get("stars", 0.0)},
                "rhythm_source": "v32_neural",
                "v32_model": model_variant,
                "stem_engine": stem_manifest["engine_id"],
                "neural_stems": bool(stem_manifest.get("neural", True)),
            }
            pure_cand["report"] = pure_rep
            pure_cand["selection"] = {
                **(pure_cand.get("selection") or {}),
                "message": f"ManiaLab 2.0 满血 {model_variant} 旗舰直出（{target_keys}K，零 LLM 改写）。",
                "layout_origin": "mapperatorinator_v32",
            }
            generated_candidates.append(pure_cand)

        # Emit surgical Agent-polished candidate for ``v32_agent`` and ``ab_compare``.
        if generation_mode in ("v32_agent", "ab_compare"):
            effective_client = client if llm_error is None else None
            cb_progress(86, f"Stage 2/3 非破坏性手术刀精修 · {target_keys}K")
            use_musical_grid = bool(base_var.get("musical_grid", use_mgrid))
            v32_boundaries: list[int] = []
            sw_secs = ((((base_var.get("report") or {}).get("v32") or {}).get("vocal_anti_leak") or {}).get("section_worker") or {}).get("sections") or []
            for sw_s in sw_secs:
                if isinstance(sw_s, dict) and sw_s.get("start_ms") is not None:
                    v32_boundaries.append(int(round(float(sw_s["start_ms"]))))
            for cn in (base_var.get("creation_notes") or []):
                if isinstance(cn, dict) and cn.get("time_ms") is not None:
                    v32_boundaries.append(int(round(float(cn["time_ms"]))))
            v32_bar_ms = (60000.0 / max(10.0, base_bpm)) * max(1, base_meter)
            for sc in (music_score.get("sections") or []):
                if isinstance(sc, dict) and sc.get("start_bar") is not None:
                    v32_boundaries.append(int(round(base_offset + int(sc["start_bar"]) * v32_bar_ms)))
            v32_boundaries = sorted(set(v32_boundaries))
            stem_sr = int(stem_manifest.get("sample_rate", TARGET_SR))
            try:
                polished = direct_surgical_polish(
                    base_notes,
                    music_score,
                    concept,
                    client=effective_client,
                    keys=target_keys,
                    bpm=base_bpm,
                    offset_ms=base_offset,
                    meter=base_meter,
                    division=base_div,
                    title=title_str,
                    artist=artist_str,
                    creator=creator_str,
                    version=f"{model_variant}+Agent {target_keys}K",
                    audio=audio_filename,
                    template_path=tpl,
                    max_rounds=max_critic_rounds,
                    target_stars=target_diff,
                    director_prompt=director_prompt,
                    variation_seed=variation_seed,
                    musical_grid=use_musical_grid,
                    star_tier=cpop_cond["star_tier"],
                    stems=stems,
                    sample_rate=stem_sr,
                    section_boundaries_ms=v32_boundaries,
                    data_root=data_root,
                    progress=cb_progress,
                )
                fallback_reason = llm_error
            except Exception as err:
                fallback_reason = scrub_secret(err, secret_to_scrub)[:240]
                polished = direct_surgical_polish(
                    base_notes,
                    music_score,
                    concept,
                    client=None,
                    keys=target_keys,
                    bpm=base_bpm,
                    offset_ms=base_offset,
                    meter=base_meter,
                    division=base_div,
                    title=title_str,
                    artist=artist_str,
                    creator=creator_str,
                    version=f"{model_variant}+Surgical {target_keys}K",
                    audio=audio_filename,
                    template_path=tpl,
                    max_rounds=0,
                    target_stars=target_diff,
                    director_prompt=director_prompt,
                    variation_seed=variation_seed,
                    musical_grid=use_musical_grid,
                    star_tier=cpop_cond["star_tier"],
                    stems=stems,
                    sample_rate=stem_sr,
                    section_boundaries_ms=v32_boundaries,
                    data_root=data_root,
                )
                effective_client = None

            edited = polished["edited"]
            last_ascii_preview = polished["ascii_preview"]
            agent_cand = copy.deepcopy(base_var)
            agent_cand["candidate_id"] = new_candidate_id()
            agent_cand["source_audio_sha256"] = audio_sha
            agent_cand["musical_grid"] = use_musical_grid
            agent_cand["notes"] = [n.data() for n in edited["notes"]]
            agent_cand["event_count"] = len(edited["notes"])
            agent_cand["agent_mode"] = "llm_agent" if effective_client is not None else "adaptive_fallback"
            agent_cand["ascii_preview"] = polished["ascii_preview"]
            agent_meta = dict(agent_cand.get("metadata") or {})
            agent_meta["creator"] = creator_str
            agent_meta["version_suffix"] = f"{base_suffix} V32+Agent".strip() if generation_mode == "ab_compare" else base_suffix
            agent_cand["metadata"] = agent_meta
            combined_notes = (edited["creation_notes"] or []) + (agent_cand.get("creation_notes") or [])
            combined_notes.sort(key=lambda x: int(x.get("time_ms", 0) or 0))
            agent_cand["creation_notes"] = combined_notes
            agent_cand["surgical_bookmarks"] = list(edited["bookmarks"])
            agent_trace = {
                "mode": agent_cand["agent_mode"],
                "model": effective_client.config.model if effective_client is not None else None,
                "fallback_reason": fallback_reason,
                "concept_title": concept.get("title", ""),
                "creative_highlights": concept.get("creative_highlights", []),
                "critic_rounds": polished["critic_rounds"],
                "approved": polished["approved"],
                "token_usage": dict(effective_client.usage_totals) if effective_client is not None else None,
                "arc_overrides_count": len(arc_overrides) if generation_mode == "v32_agent" else 0,
                "cpop_conditioning": dict(cpop_cond),
            }
            agent_rep = dict(agent_cand.get("report") or {})
            agent_rep["metrics"] = edited["metrics"]
            agent_rep["guardrails"] = edited["guardrail_report"]
            agent_rep["compile_ms"] = edited["compile_ms"]
            agent_rep["surgical_report"] = edited["surgical_report"]
            if polished.get("acoustic_audit"):
                agent_rep["acoustic_audit"] = polished["acoustic_audit"]
            agent_rep["director_concept"] = concept
            agent_rep["provenance"] = _make_provenance(generation_mode, note_count=len(base_notes))
            agent_rep["ascii_preview"] = polished["ascii_preview"]
            agent_rep["agent"] = agent_trace
            agent_rep["v32"] = {
                **(agent_rep.get("v32") or {}),
                "target_keys": target_keys,
                "model_variant": model_variant,
                "star_measurement": {"stars": edited["metrics"].get("stars", 0.0)},
                "rhythm_source": "v32_neural",
                "v32_model": model_variant,
                "stem_engine": stem_manifest["engine_id"],
                "neural_stems": bool(stem_manifest.get("neural", True)),
                "agent": agent_trace,
                "creation_notes": combined_notes,
            }
            agent_cand["report"] = agent_rep
            agent_cand["selection"] = {
                **(agent_cand.get("selection") or {}),
                "message": (
                    f"ManiaLab 3.0 满血 {model_variant} 旗舰基座 + 手术刀精修"
                    f"（保留原谱 {round(edited['surgical_report']['retained_ratio'] * 100)}%，"
                    f"应用 {edited['surgical_report']['applied_count']} 处微雕）。"
                ),
                "layout_origin": "v32_surgical_agent",
            }
            generated_candidates.append(agent_cand)

    if sha256_file(audio_path, cancelled=cb_cancel) != audio_sha:
        raise ValueError("生成期间项目音频发生变化，候选未保存")
    if cb_cancel():
        raise InterruptedError("已取消，原有候选已保留")

    state["variants"] = (state.get("variants", []) + generated_candidates)[-16:]
    state["active"] = len(state["variants"]) - 1
    state["settings"] = generated_candidates[-1]["settings"].copy()
    cb_progress(100, f"已完成（{model_variant} 旗舰基座），生成 {len(generated_candidates)} 份谱面")

    candidate_ids = [c["candidate_id"] for c in generated_candidates]
    result = {
        "candidate_ids": candidate_ids,
        "keysets": [int((c.get("settings") or {}).get("keys") or sorted_keysets[0]) for c in generated_candidates],
        "draw_count": len(generated_candidates),
        "reports": [c["report"] for c in generated_candidates],
        "agent_mode": generated_candidates[-1].get("agent_mode", "v32_pure"),
        "generation_mode": generation_mode,
        "model_variant": model_variant,
        "ascii_preview": last_ascii_preview,
        "bpm": tempo["bpm"],
        "offset": tempo["offset"],
        "elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "cache_hits": {
            "timing_cached": timing_cached,
            "stems_cached": bool(stem_manifest.get("cached", False)),
            "score_cached": bool(score_cached),
            "skeleton_cached": skel_cached,
        },
        "provenance": generated_candidates[-1]["report"]["provenance"],
    }
    if len(candidate_ids) == 1:
        result["candidate_id"] = candidate_ids[0]
        result["report"] = generated_candidates[0]["report"]
    del v32_engine, v32_result, draw_count
    return result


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
    llm_client: Any = None,
    v32_engine: Any = None,
    v32_operation_factory: Any = None,
    pid: str | None = None,
    generation_mode: str = "v32_agent",
    model_variant: str | None = None,
    resources: Path | None = None,
    progress: Callable[[int, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    """Execute ManiaLab 3.0 generation (flagship 2.0 V32 base + surgical Agent, or offline fallback)."""
    t_start = time.perf_counter()
    cb_progress = progress or (lambda _pct, _msg: None)
    cb_cancel = cancelled or (lambda: False)
    style_id = canonical_preset_id(style_preset or DEFAULT_PRESET)
    sorted_keysets = sorted({int(k) for k in keysets})
    draw_count = max(1, min(4, int(draw_count)))
    max_critic_rounds = max(0, min(2, int(max_critic_rounds)))
    if generation_mode not in VALID_GENERATION_MODES:
        generation_mode = "v32_agent"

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

    # 2. 5-Stem Separation (Layer 2 cache — prefers CUDA HDemucs 4s over spectral fallback)
    chosen_engine = stem_engine_id or preferred_stem_engine(data_root)
    cb_progress(12, "命中分轨缓存或执行神经分轨")
    stems, stem_manifest = stem_engine.separate_to_cache(
        audio_path,
        audio_sha256=audio_sha,
        media_cache=media_cache,
        engine_id=chosen_engine,
        work_dir=work_dir,
        progress=lambda pct, msg: cb_progress(12 + int(pct * 0.14), msg),
        cancelled=cb_cancel,
        allow_fallback=True,
        title=state.get("title"),
    )
    if cb_cancel():
        raise InterruptedError("已取消，原有候选已保留")

    # 3. Music Semantic Score (Layer 3 cache)
    cb_progress(27, "加载/生成 5 轨逐拍语义乐谱")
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

    # Resolve LLM client (pass llm_client=False to force 0-API local mode).
    client = None if llm_client is False else llm_client
    secret_to_scrub = ""
    if client is None and llm_client is not False:
        cfg = load_llm_config(data_root)
        secret_to_scrub = cfg.api_key
        if cfg.is_configured:
            client = OpenAICompatibleClient(cfg)
    elif client is not None:
        secret_to_scrub = getattr(getattr(client, "config", None), "api_key", "")

    # Preferred path: FULL 2.0 V32 FLAGSHIP BASE + optional non-destructive surgical Agent!
    selected_variant = None
    if v32_engine is not None and v32_operation_factory is not None:
        try:
            v32_status = v32_engine.status()
            if v32_status.get("available"):
                selected_variant = _select_v32_variant(v32_status, model_variant)
        except Exception:
            selected_variant = None

    if selected_variant is not None:
        return _run_flagship_v32_path(
            pid=pid or str(state.get("id") or "project"),
            state=state,
            data_root=data_root,
            audio_path=audio_path,
            audio_sha=audio_sha,
            tempo=tempo,
            music_score=music_score,
            stems=stems,
            stem_manifest=stem_manifest,
            timing_cached=timing_cached,
            score_cached=score_cached,
            v32_engine=v32_engine,
            v32_operation_factory=v32_operation_factory,
            resources=resources,
            sorted_keysets=sorted_keysets,
            style_id=style_id,
            difficulty=difficulty,
            draw_count=draw_count,
            director_prompt=director_prompt,
            variation_seed=variation_seed,
            max_critic_rounds=max_critic_rounds,
            generation_mode=generation_mode,
            model_variant=selected_variant,
            metadata_override=metadata_override,
            client=client,
            secret_to_scrub=secret_to_scrub,
            cb_progress=cb_progress,
            cb_cancel=cb_cancel,
            t_start=t_start,
        )

    # Offline / no-GPU fallback: ergonomic compiler (keeps unit tests & Playwright fast).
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
            meta_copy = {"creator": creator_str, "version_suffix": version_suffix}
            agent_trace: dict[str, Any] = {
                "mode": "llm_agent" if client is not None else "adaptive_fallback",
                "model": client.config.model if client is not None else None,
                "fallback_reason": None,
                "critic_rounds": [],
                "approved": True,
                "token_usage": None,
            }
            director_concept: dict[str, Any] = {}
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
                    director_concept = dict(concept)
                    agent_trace["concept_title"] = concept.get("title", "")
                    agent_trace["creative_highlights"] = concept.get("creative_highlights", [])
                    cb_progress(min(94, step_pct + 8), f"Stage 2 分段自由编舞 · {target_keys}K Take {take_idx}")
                    blueprint = choreograph_blueprint(
                        music_score, concept, client=client, keys=target_keys,
                        style_preset=style_id, target_stars=difficulty, director_prompt=director_prompt,
                    )
                    cb_progress(min(96, step_pct + 15), f"Stage 3 视觉化审谱自检 · {target_keys}K Take {take_idx}")
                    reviewed = critique_and_refine(
                        music_score, blueprint, client=client,
                        title=title_str, artist=artist_str, creator=creator_str,
                        version=chart_version, audio=audio_filename,
                        max_rounds=max_critic_rounds, target_stars=difficulty,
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
                    blueprint = build_adaptive_blueprint(
                        music_score, keys=target_keys, target_stars=difficulty,
                        style_preset=style_id, director_prompt=director_prompt,
                        variation_seed=variation_seed + (take_idx - 1) * 3,
                    )
                    compiled = compile_chart(
                        music_score, blueprint, title=title_str, artist=artist_str,
                        creator=creator_str, version=chart_version, audio=audio_filename,
                    )
                    ascii_preview = render_key_moments_ascii(
                        compiled["notes"], music_score, keys=target_keys, division=blueprint["division"], max_windows=4, window_bars=2,
                    )
            else:
                cb_progress(step_pct, f"离线自适应编舞 · {target_keys}K Take {take_idx}")
                blueprint = build_adaptive_blueprint(
                    music_score, keys=target_keys, target_stars=difficulty,
                    style_preset=style_id, director_prompt=director_prompt,
                    variation_seed=variation_seed + (take_idx - 1) * 3,
                )
                compiled = compile_chart(
                    music_score, blueprint, title=title_str, artist=artist_str,
                    creator=creator_str, version=chart_version, audio=audio_filename,
                )
                ascii_preview = render_key_moments_ascii(
                    compiled["notes"], music_score, keys=target_keys, division=blueprint["division"], max_windows=4, window_bars=2,
                )

            last_ascii_preview = ascii_preview
            metrics = compiled["metrics"]
            creation_notes = compiled["creation_notes"]
            provenance = {
                "timing_source": tempo.get("source", "auto"),
                "timing_bpm": tempo["bpm"],
                "timing_offset": tempo["offset"],
                "timing_confidence": tempo.get("confidence"),
                "timing_stable": bool(tempo.get("stable", True)),
                "timing_reliability": tempo.get("reliability", ""),
                "timing_candidates": tempo.get("candidates", []),
                "stem_engine": stem_manifest["engine_id"],
                "stem_source": stem_manifest.get("source", stem_manifest["engine_id"]),
                "neural_stems": bool(stem_manifest.get("neural", True)),
                "rhythm_source": "acoustic_onset_fallback",
                "v32_model": None,
                "generation_mode": generation_mode,
                "skeleton_cached": False,
                "skeleton_note_count": 0,
                "skeleton_fallback_reason": "v32_unavailable",
            }
            section_blueprint = [
                {
                    "section_id": s["section_id"],
                    "role": s["role"],
                    "start_bar": s["start_bar"],
                    "end_bar": s["end_bar"],
                    "primary_actors": list(s["layer_routing"]["primary_actors"]),
                    "lane_subset": s["spatial_topology"]["lane_subset"],
                    "motion": s["spatial_topology"]["motion"],
                    "tail_mode": s["tail_grammar"]["mode"],
                    "ln_ratio_target": s["tail_grammar"]["ln_ratio_target"],
                    "density_scale": s["density_dynamics"]["density_scale"],
                    "concept": s.get("concept", ""),
                }
                for s in blueprint["sections"]
            ]
            prefs = parameters({"keys": target_keys, "key_layout": DEFAULT_KEY_LAYOUTS[target_keys]})
            report = {
                "metrics": metrics,
                "guardrails": compiled["guardrail_report"],
                "compile_ms": compiled["compile_ms"],
                "provenance": provenance,
                "director_concept": director_concept,
                "section_blueprint": section_blueprint,
                "v32": {
                    "target_keys": target_keys,
                    "difficulty": difficulty if difficulty is not None else metrics.get("stars", 0.0),
                    "star_measurement": {"stars": metrics.get("stars", 0.0)},
                    "style_preset": style_id,
                    "director_prompt": director_prompt,
                    "creation_notes": creation_notes,
                    "stem_engine": stem_manifest["engine_id"],
                    "neural_stems": bool(stem_manifest.get("neural", True)),
                    "rhythm_source": "acoustic_onset_fallback",
                    "v32_model": None,
                    "cache": {
                        "timing_cached": timing_cached,
                        "stems_cached": bool(stem_manifest.get("cached", False)),
                        "score_cached": bool(score_cached),
                        "skeleton_cached": False,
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
            generated_candidates.append({
                "candidate_id": new_candidate_id(),
                "mode": "audio",
                "notes": [n.data() for n in compiled["notes"]],
                "settings": prefs,
                "report": report,
                "selection": {
                    "message": f"ManiaLab 3.0 离线回退原生 {target_keys}K 编译（Take {take_idx}）。",
                    "layout_origin": "agent_v3",
                    "preset": style_id,
                },
                "preset": style_id,
                "style_preset": style_id,
                "director_prompt": director_prompt,
                "take_index": take_idx,
                "timing_source": tempo.get("source", "auto"),
                "bpm": tempo["bpm"],
                "offset": tempo["offset"],
                "division": blueprint["division"],
                "meter": tempo["meter"],
                "audio_shift_ms": float(state.get("audio_shift_ms", 0) or 0),
                "timing_revision": 3,
                "timing_confirmed": True,
                "source_audio_sha256": audio_sha,
                "metadata": meta_copy,
                "creation_notes": creation_notes,
                "ascii_preview": ascii_preview,
                "agent_mode": agent_trace["mode"],
                "created": time.time(),
                "elapsed_seconds": round(time.perf_counter() - t_start, 3),
                "event_count": len(compiled["notes"]),
                "leak_radar_bookmarks": [],
            })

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
        "generation_mode": generation_mode,
        "ascii_preview": last_ascii_preview,
        "bpm": tempo["bpm"],
        "offset": tempo["offset"],
        "cache_hits": {
            "timing_cached": timing_cached,
            "stems_cached": bool(stem_manifest.get("cached", False)),
            "score_cached": bool(score_cached),
            "skeleton_cached": False,
        },
        "provenance": generated_candidates[-1]["report"]["provenance"],
    }
    if len(candidate_ids) == 1:
        result["candidate_id"] = candidate_ids[0]
        result["report"] = generated_candidates[0]["report"]
    return result
