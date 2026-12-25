"""Stage 3 LLM Critic: rosu-pp metrics + ASCII column-grid visual self-review."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from ..compiler.ascii_render import render_key_moments_ascii
from ..compiler.blueprint import validate_blueprint
from ..compiler.compiler import compile_chart
from .choreographer import sanitize_beat_overrides, sanitize_motif_links, sanitize_section_dict


_SYSTEM_PROMPT = """你是 ManiaLab 3.0 的审谱总监（osu!mania 6–10K）。
你会收到刚编译完成的真实谱面客观指标（rosu-pp 星数、LN 占比、峰值/平均 NPS、左右手负荷、最大同押、短纵连、护栏修复统计、各段落 NPS 对比），以及**关键转折小节的 ASCII 列网格谱面图**（时间从上往下读：o=单键, H=长条头, |=按住, ^=放手尾, .=空）。

请像人类顶尖谱师一样直接“看图”审视：
- 手感是否流畅、左右手是否失衡？
- 重点核查 `short_jack_count`（按 BPM 自适应检测短纵连）、`max_consecutive_same_lane`（连续同轨连打）与 `max_lane_share`（若 > 0.28 说明某列过度堆积，必须调整 `spatial_topology` / `anchor_lane`）！
- 段落转折是否清晰、副歌能量与主歌对比是否足够？
- 长条放手是否利落、有无挤在一起的乱团或太碎的短条？
- 是否兑现了 Stage 1 的编排亮点与用户意图？

若已经达到令人满意的水准，返回 `approved: true`。
若发现明显可优化之处，返回 `approved: false` 并提供精准局部补丁（只修改需要改进的 section 或新增 beat_overrides/motif_links）。

请只返回一个合法 JSON 对象：
{
  "approved": true/false,
  "verdict": "一句中文评价",
  "issues": ["发现的问题列表"],
  "section_patches": [
    {"section_id": "S2", "layer_routing": {...}, "spatial_topology": {...}, "tail_grammar": {...}, "density_dynamics": {...}, "concept": "..."}
  ],
  "motif_links_patch": null 或 [...],
  "beat_overrides_patch": null 或 [...],
  "creation_notes_additions": [
    {"time_ms": 整数毫秒, "section": "S2", "title": "修订说明", "detail": "具体调整原因"}
  ]
}"""


def _merge_section_patch(existing: dict, patch: dict, *, keys: int) -> dict:
    merged = copy.deepcopy(existing)
    for dim in ("layer_routing", "spatial_topology", "tail_grammar", "density_dynamics"):
        if isinstance(patch.get(dim), dict):
            merged[dim] = {**merged[dim], **patch[dim]}
    if isinstance(patch.get("concept"), str) and patch["concept"].strip():
        merged["concept"] = patch["concept"].strip()[:300]
    if isinstance(patch.get("role"), str) and patch["role"].strip():
        merged["role"] = patch["role"].strip()[:32]
    return sanitize_section_dict(merged, existing, keys=keys)


def critique_and_refine(
    music_score: dict,
    blueprint: dict,
    *,
    client: Any,
    skeleton_notes: list | None = None,
    title: str = "Untitled",
    artist: str = "Unknown",
    creator: str = "ManiaLab",
    version: str = "ManiaLab 3.0",
    audio: str = "audio.ogg",
    template_path: str | Path | None = None,
    max_rounds: int = 2,
    bookmarks_extra: tuple[int, ...] | list[int] = (),
    target_stars: float | None = None,
    director_prompt: str = "",
) -> dict:
    """Compile, inspect with ASCII grid + rosu-pp metrics, and patch up to max_rounds."""
    profile = music_score.get("song_profile") or {}
    meter = int(profile.get("meter") or 4)
    bar_count = max(len(music_score.get("bars") or []), int(profile.get("bar_count") or 1))
    current_bp = validate_blueprint(blueprint, bar_count=bar_count)
    keys = current_bp["keys"]

    def _compile(bp: dict) -> dict:
        return compile_chart(
            music_score,
            bp,
            skeleton_notes=skeleton_notes,
            title=title,
            artist=artist,
            creator=creator,
            version=version,
            audio=audio,
            template_path=template_path,
            bookmarks_extra=bookmarks_extra,
        )

    compiled = _compile(current_bp)
    rounds_trace: list[dict] = []
    approved = False

    for round_idx in range(1, max(0, int(max_rounds)) + 1):
        highlight_bars = sorted({int(ov["bar"]) for ov in current_bp.get("beat_overrides") or []})
        ascii_grid = render_key_moments_ascii(
            compiled["notes"],
            music_score,
            keys=keys,
            division=current_bp["division"],
            max_windows=6,
            window_bars=2,
            highlight_bars=highlight_bars,
        )
        payload = {
            "round": round_idx,
            "max_rounds": max_rounds,
            "target_keys": keys,
            "target_stars": target_stars,
            "user_director_prompt": director_prompt or "",
            "concept_summary": current_bp.get("concept_summary", ""),
            "metrics": compiled["metrics"],
            "guardrail_report": compiled["guardrail_report"],
            "current_sections": current_bp["sections"],
            "current_beat_overrides_count": len(current_bp.get("beat_overrides") or []),
            "ascii_chart_preview": ascii_grid,
        }
        review = client.chat_json(
            [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            temperature=0.35,
            max_tokens=3072,
        )
        round_approved = bool(review.get("approved", False))
        verdict = str(review.get("verdict") or "")[:300]
        issues = [str(x)[:200] for x in (review.get("issues") or []) if isinstance(x, str)][:8]
        patches_applied = 0

        next_bp = copy.deepcopy(current_bp)
        sec_patches = review.get("section_patches") if isinstance(review.get("section_patches"), list) else []
        if sec_patches:
            idx_by_id = {s["section_id"]: i for i, s in enumerate(next_bp["sections"])}
            for patch in sec_patches:
                if not isinstance(patch, dict):
                    continue
                sec_id = str(patch.get("section_id") or "")
                if sec_id not in idx_by_id:
                    continue
                idx = idx_by_id[sec_id]
                next_bp["sections"][idx] = _merge_section_patch(next_bp["sections"][idx], patch, keys=keys)
                patches_applied += 1

        if isinstance(review.get("motif_links_patch"), list):
            next_bp["motif_links"] = sanitize_motif_links(review["motif_links_patch"], bar_count=bar_count)
            patches_applied += 1

        if isinstance(review.get("beat_overrides_patch"), list):
            next_bp["beat_overrides"] = sanitize_beat_overrides(
                review["beat_overrides_patch"], keys=keys, bar_count=bar_count, meter=meter,
            )
            patches_applied += 1

        additions = review.get("creation_notes_additions") if isinstance(review.get("creation_notes_additions"), list) else []
        for item in additions:
            if isinstance(item, dict):
                try:
                    t_ms = max(0, int(round(float(item.get("time_ms", 0) or 0))))
                except (TypeError, ValueError):
                    t_ms = 0
                next_bp["creation_notes"].append({
                    "time_ms": t_ms,
                    "section": str(item.get("section") or "")[:64],
                    "title": str(item.get("title") or "审谱修订")[:120],
                    "detail": str(item.get("detail") or "")[:400],
                })
        next_bp["creation_notes"].sort(key=lambda n: n["time_ms"])

        rounds_trace.append({
            "round": round_idx,
            "approved": round_approved,
            "verdict": verdict,
            "issues": issues,
            "patches_applied": patches_applied,
            "stars_before": compiled["metrics"].get("stars", 0.0),
        })

        if patches_applied > 0:
            validated = validate_blueprint(next_bp, keys=keys, bar_count=bar_count)
            current_bp = validated
            compiled = _compile(current_bp)
            rounds_trace[-1]["stars_after"] = compiled["metrics"].get("stars", 0.0)
        else:
            rounds_trace[-1]["stars_after"] = compiled["metrics"].get("stars", 0.0)

        if round_approved or patches_applied == 0:
            approved = round_approved or (patches_applied == 0)
            break

    final_highlights = sorted({int(ov["bar"]) for ov in current_bp.get("beat_overrides") or []})
    ascii_preview = render_key_moments_ascii(
        compiled["notes"],
        music_score,
        keys=keys,
        division=current_bp["division"],
        max_windows=4,
        window_bars=2,
        highlight_bars=final_highlights,
    )
    return {
        "compiled": compiled,
        "blueprint": current_bp,
        "ascii_preview": ascii_preview,
        "critic_rounds": rounds_trace,
        "approved": approved,
    }
