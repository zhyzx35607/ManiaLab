"""Surgical LLM Director: V32 flagship pre-conditioning & non-destructive post-polish.

Instead of throwing away Mapperatorinator V32's human-grade lane writing, this
director operates in two surgical spots:
1. Pre-V32: gentle, strictly bounded per-section ``difficulty_delta`` and
   ``hold_note_ratio`` nudges fed into ``v32/pipeline.py``'s ``generate_sections``.
2. Post-V32: localized micro-design edits (Motif reuse/mirror, vocal phrase-end
   tail extensions, downbeat accents / breath cutouts, <= 4 highlight bars)
   enforced by ``validate_surgical_floor`` so quality never drops below 2.0.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..acoustic_audit import apply_acoustic_boundary_fixes, audit_chart_acoustics
from ..compiler.ascii_render import render_key_moments_ascii
from ..compiler.surgical_editor import apply_surgical_edits, density_profile_10, detect_unmapped_onsets
from ..compiler.guardrails import evaluate_compiled_chart


_ARC_SYSTEM_PROMPT = """你是 ManiaLab 3.0 的**华语歌曲专属** V32 旗舰模型前置导演（只做中文歌）。
底层会用十万张 Ranked 人类谱面训练的 Mapperatorinator V32 旗舰版直接写出整首歌的 6–10K 键型。
你的任务不是重写音符，而是给出贴合这首中文歌呼吸与副歌推进的**逐段起伏微调**（允许 `hold_note_ratio` 填 `null` 让模型直接听音频决定米/面比例）。

请只返回合法 JSON 对象：
{
  "section_arc_overrides": [
    {"start_ms": 整数毫秒, "end_ms": 整数毫秒, "difficulty_delta": -1.0到1.0之间的数字, "hold_note_ratio": null 或 0.12到0.82之间的数字, "reason": "简短中文原因"}
  ]
}"""


_SURGICAL_SYSTEM_PROMPT = """你是 ManiaLab 3.0 的**华语歌曲专属**后置手术刀精修谱师（osu!mania 6–10K）。
你面前是一份**已经由 Mapperatorinator V32 旗舰版写出、自带流畅人类级键型与多声部独立性的中文歌基座谱面**。
你的铁律是：**保留 V32 已经写得好的 80–90% 键型，绝对禁止推倒重写或把整首歌砍稀！**

【双重任务 — 补漏音 + 做出玩家一打就感受得到的小设计】
1. **检查声学漏音雷达 (`suspected_leaks`)**：
   我们已从 Demucs 分离出的人声/钢琴/吉他轨里筛出了疑似漏音候选（结合 `v32_base_ascii_preview` 上下文）。
   请逐条判断：真正漏掉的人声字音/主旋律起音用 `leak_fills` 补上（选不卡纵连的空闲列，长音可给 0.5–1.5 拍），伴奏残响/换气杂音/刻意留白则跳过不补！
   `[{"time_ms": int, "lane": 0..keys-1, "duration_beats": float, "reason": "为何是真漏音"}]`
2. **自由构思 4–8 处玩家能直观打到、听得懂的小设计**（禁止套用固定模板，一切由这首中文歌的情绪转折、字句气口与重复段落决定；拍位遵循 `1/4` 为主、少量 `1/8` 或 `1/3`/`1/6`/`1/12`，禁写 `1/9`）：
   - `motif_links`: 重复段落复用/镜像（仅限密度相近的重复段）
     `[{"source_start_bar": int, "source_end_bar": int, "target_start_bar": int, "transform": "exact"|"horizontal_mirror"|"plane_shift"}]`
   - `phrase_tail_extensions`: 人声乐句结尾遇到长气口时放手延展（仅改句尾音符）
     `[{"time_ms": float, "breath_gap_ms": float}]`
   - `bar_sculpts`: 局部呼应/对比/点缀/呼吸留白/放手接力（支持单小节，`end_bar == start_bar` 会自动视为该单小节）
     - `"horizontal_mirror"` / `"accent_downbeats"` / `"breath_cutout"` / `"polarize_window"`（1–4 小节）/ `"sustain_freeze"`（1–2 小节）/ `"release_cascade"`（1–4 小节连贯放手接力链）/ `"anchor_counterpoint"`（1–4 小节外侧长按锚点+内侧旋律对位，`anchor_side`: `"left_outer"`|`"right_outer"`|`"alternate"`）
     `[{"kind": "...", "start_bar": int, "end_bar": int, "beats": 0.75, "lane_subset": "even_polarity"|"odd_polarity"|"outer"|"inner", "anchor_side": "alternate"}]`
   - `beat_overrides`: **最多 12 个独立小节**的高光手绘小设计（每小节独立提交校验，放心创作转折起拍、记忆点乐句、呼应键型！）
     `[{"bar": int, "beat": float, "lane": 0..keys-1, "duration_beats": float, "replace_bar": bool, "note_tag": "说明"}]`

每补一处真漏音或应用一处小设计，必须输出对应精确 `time_ms`（毫秒）的中文 `creation_notes`，它们会被直接写入 `.osu` Bookmarks 书签供玩家在编辑器里逐处验收！只返回合法 JSON：
{
  "leak_fills": [],
  "motif_links": [],
  "phrase_tail_extensions": [],
  "bar_sculpts": [],
  "beat_overrides": [],
  "creation_notes": [{"time_ms": 整数毫秒, "section": "S2", "title": "简短标题", "detail": "中文说明"}],
  "summary": "一句中文总结"
}"""


_CRITIC_SYSTEM_PROMPT = """你是 ManiaLab 3.0 的手术刀审谱总监。
对比 V32 旗舰基座谱面 vs 手术刀精修后的指标、10 等分密度曲线、被安全下限拦截的补丁，以及关键段 ASCII 列网格图。
如果精修（含真漏音补全与小设计）自然、保留了流畅键型且没有断崖/纵连恶化，返回 `approved: true`。
否则返回 `approved: false` 并提供收敛后的精修补丁（空数组表示回退不改）。只返回合法 JSON：
{
  "approved": true/false,
  "verdict": "一句中文评语",
  "leak_fills": null 或 [...],
  "motif_links": null 或 [...],
  "phrase_tail_extensions": null 或 [...],
  "bar_sculpts": null 或 [...],
  "beat_overrides": null 或 [...]
}"""


def plan_v32_section_arc(
    music_score: dict,
    concept: dict,
    *,
    client: Any,
    target_stars: float | None = None,
    style_preset: str = "ai_auto",
) -> list[dict]:
    """Ask LLM for strictly bounded per-section V32 difficulty/LN nudges."""
    if client is None:
        return []
    payload = {
        "style_preset": style_preset,
        "target_stars": target_stars,
        "concept_direction": concept.get("overall_direction", ""),
        "target_ln_feel": concept.get("target_ln_feel", ""),
        "sections": music_score.get("sections") or [],
        "song_profile": music_score.get("song_profile") or {},
    }
    raw = client.chat_json(
        [
            {"role": "system", "content": _ARC_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        temperature=0.45,
        max_tokens=1536,
    )
    items = raw.get("section_arc_overrides") if isinstance(raw.get("section_arc_overrides"), list) else []
    cleaned = []
    for item in items[:24]:
        if not isinstance(item, dict):
            continue
        try:
            s_ms = int(round(float(item["start_ms"])))
            e_ms = int(round(float(item["end_ms"])))
            delta = max(-1.0, min(1.0, float(item.get("difficulty_delta", 0.0))))
            raw_ln = item.get("hold_note_ratio")
            ln = None if raw_ln is None else round(max(0.12, min(0.82, float(raw_ln))), 3)
        except (KeyError, TypeError, ValueError):
            continue
        if e_ms > s_ms >= 0:
            cleaned.append({
                "start_ms": s_ms,
                "end_ms": e_ms,
                "difficulty_delta": round(delta, 3),
                "hold_note_ratio": ln,
                "reason": str(item.get("reason") or "")[:120],
            })
    return cleaned


def build_adaptive_surgical_plan(
    music_score: dict,
    base_notes: list,
    *,
    keys: int,
    variation_seed: int = 0,
    suspected_leaks: list[dict] | None = None,
) -> dict:
    """0-API gentle non-destructive polish preserving 90%+ of V32's native chart."""
    sec_by_id = {s["section_id"]: s for s in (music_score.get("sections") or [])}
    motif_links = []
    transforms = ("horizontal_mirror", "exact")
    for g_idx, grp in enumerate(music_score.get("repeat_groups") or []):
        if float(grp.get("similarity") or 0.0) < 0.90:
            continue
        inst = grp.get("instances") or []
        if len(inst) < 2:
            continue
        src = sec_by_id.get(inst[0])
        tgt = sec_by_id.get(inst[1])
        if src and tgt:
            motif_links.append({
                "source_start_bar": int(src["start_bar"]),
                "source_end_bar": int(src["end_bar"]),
                "target_start_bar": int(tgt["start_bar"]),
                "transform": transforms[(g_idx + variation_seed) % len(transforms)],
            })

    leak_fills = []
    for leak in (suspected_leaks or []):
        if leak.get("actor") != "vocals" or float(leak.get("energy") or 0.0) < 0.65:
            continue
        ts = int(leak["time_ms"])
        if any(abs(n.start - ts) <= 90 for n in base_notes):
            continue
        free = leak.get("free_lanes") or []
        if not free:
            continue
        leak_fills.append({
            "time_ms": ts,
            "lane": int(free[len(free) // 2]),
            "duration_beats": float(leak.get("suggested_duration_beats") or 0.0),
            "reason": "高置信人声疑似漏音自动补全",
        })
        if len(leak_fills) >= 6:
            break

    tail_exts = []
    for ph in music_score.get("vocal_phrases") or []:
        gap = ph.get("breath_gap_after_ms")
        if isinstance(gap, (int, float)) and gap >= 550.0:
            tail_exts.append({
                "time_ms": float(ph["end_ms"]),
                "breath_gap_ms": float(gap),
            })
        if len(tail_exts) >= 8:
            break

    notes = []
    if leak_fills:
        notes.append({
            "time_ms": int(leak_fills[0]["time_ms"]),
            "section": "Leak",
            "title": "高置信人声漏音补全",
            "detail": f"检测到 {len(leak_fills)} 处高能量人声发声但谱面静音超过 ±90ms，已在空闲列温和补音。",
        })
    if motif_links:
        notes.append({
            "time_ms": int(round(float((sec_by_id.get((music_score.get("repeat_groups") or [{}])[0].get("instances", ["", ""])[1]) or {}).get("start_ms", 0)))),
            "section": "Motif",
            "title": "重复段落键型复用/镜像呼应",
            "detail": f"保留 V32 旗舰原谱高质量键型，对 {len(motif_links)} 组高相似度重复段执行复用/镜像。",
        })
    if tail_exts:
        notes.append({
            "time_ms": int(round(tail_exts[0]["time_ms"])),
            "section": "Vocal",
            "title": "人声句尾气口放手延展",
            "detail": f"在 {len(tail_exts)} 处长气口（≥550ms）轻柔延展长条尾端，不动其余键型。",
        })
    return {
        "leak_fills": leak_fills,
        "motif_links": motif_links,
        "phrase_tail_extensions": tail_exts,
        "bar_sculpts": [],
        "beat_overrides": [],
        "creation_notes": notes,
        "summary": "保留 V32 旗舰 90%+ 原生键型，执行高置信人声漏音补全、重复段 Motif 与长气口句尾微雕。",
    }


def direct_surgical_polish(
    base_notes: list,
    music_score: dict,
    concept: dict,
    *,
    client: Any,
    keys: int,
    bpm: float,
    offset_ms: float = 0.0,
    meter: int = 4,
    division: int = 4,
    title: str = "Untitled",
    artist: str = "Unknown",
    creator: str = "ManiaLab",
    version: str = "ManiaLab 3.0",
    audio: str = "audio.ogg",
    template_path: str | Path | None = None,
    max_rounds: int = 2,
    target_stars: float | None = None,
    director_prompt: str = "",
    variation_seed: int = 0,
    bookmarks_extra: tuple[int, ...] | list[int] = (),
    musical_grid: bool = False,
    star_tier: str = "mid_narrative",
    stems: dict[str, Any] | None = None,
    sample_rate: int = 22050,
    section_boundaries_ms: list[int | float] | tuple[int | float, ...] = (),
) -> dict:
    """Run Stage 0 acoustic boundary repair + Stage 2 surgical polish + Stage 3 critic review."""
    profile = music_score.get("song_profile") or {}
    dur_ms = float(profile.get("duration_s") or 0.0) * 1000.0
    audit = audit_chart_acoustics(
        base_notes,
        stems=stems,
        sample_rate=int(sample_rate or 22050),
        bpm=bpm,
        offset_ms=offset_ms,
        meter=meter,
        division=division,
        keys=keys,
        music_score=music_score,
        section_boundaries_ms=section_boundaries_ms,
        musical_grid=musical_grid,
    )
    working_notes, acoustic_fixes = apply_acoustic_boundary_fixes(
        base_notes,
        audit,
        keys=keys,
        bpm=bpm,
        offset_ms=offset_ms,
        division=division,
        musical_grid=musical_grid,
        auto_fill_high_conf_entries=(client is None),
    )
    merged_bookmarks = sorted({*bookmarks_extra, *(acoustic_fixes.get("timestamps_ms") or [])})

    base_bins = density_profile_10(working_notes, dur_ms)
    base_metrics = evaluate_compiled_chart(working_notes, osu_text="", keys=keys, bpm=bpm, offset_ms=offset_ms)
    suspected_leaks = detect_unmapped_onsets(
        working_notes,
        music_score,
        keys=keys,
        bpm=bpm,
        offset_ms=offset_ms,
        meter=meter,
        musical_grid=musical_grid,
        max_items=24,
    )

    def _run_edit(plan: dict) -> dict:
        res = apply_surgical_edits(
            working_notes,
            music_score,
            plan,
            keys=keys,
            bpm=bpm,
            offset_ms=offset_ms,
            meter=meter,
            division=division,
            title=title,
            artist=artist,
            creator=creator,
            version=version,
            audio=audio,
            template_path=template_path,
            bookmarks_extra=merged_bookmarks,
            musical_grid=musical_grid,
            star_tier=star_tier,
        )
        res["surgical_report"]["leaks_detected_count"] = len(suspected_leaks)
        if acoustic_fixes.get("creation_notes"):
            combined = list(acoustic_fixes["creation_notes"]) + list(res.get("creation_notes") or [])
            combined.sort(key=lambda x: int(x.get("time_ms", 0) or 0))
            res["creation_notes"] = combined
        return res

    if client is None:
        plan = build_adaptive_surgical_plan(
            music_score, working_notes, keys=keys, variation_seed=variation_seed, suspected_leaks=suspected_leaks,
        )
        edited = _run_edit(plan)
        ascii_preview = render_key_moments_ascii(edited["notes"], music_score, keys=keys, division=division, max_windows=4, window_bars=2)
        return {
            "edited": edited,
            "plan": plan,
            "ascii_preview": ascii_preview,
            "critic_rounds": [],
            "approved": True,
            "acoustic_audit": {
                "summary": audit["summary"],
                "fixes": {k: v for k, v in acoustic_fixes.items() if k != "creation_notes"},
                "available": bool(audit.get("available")),
                "first_audible_ms": audit.get("first_audible_ms", 0),
                "last_audible_ms": audit.get("last_audible_ms", 0),
            },
        }

    bar_ms = (60000.0 / max(10.0, float(bpm))) * max(1, int(meter))
    v32_bar_stats = []
    for bar in music_score.get("bars") or []:
        b_idx = int(bar.get("bar_index", 0))
        b_start = offset_ms + b_idx * bar_ms
        b_end = b_start + bar_ms
        b_notes = [n for n in working_notes if b_start <= n.start < b_end]
        v32_bar_stats.append({
            "bar": b_idx,
            "start_ms": int(round(b_start)),
            "note_count": len(b_notes),
            "hold_count": sum(1 for n in b_notes if n.end > n.start),
            "dominant_actor": str(bar.get("dominant_actor") or ""),
            "role": str(bar.get("section_role") or ""),
        })

    leak_bars = sorted({
        int(lk["bar"])
        for lk in (suspected_leaks[:8] + (audit.get("phrase_entry_leaks") or [])[:6])
    })
    base_ascii = render_key_moments_ascii(
        working_notes, music_score, keys=keys, division=division, max_windows=10, window_bars=2, highlight_bars=leak_bars,
    )
    req_payload = {
        "target_keys": keys,
        "target_stars": target_stars,
        "star_tier": star_tier,
        "user_director_prompt": director_prompt or "",
        "concept_title": concept.get("title", ""),
        "concept_direction": concept.get("overall_direction", ""),
        "song_profile": profile,
        "sections": music_score.get("sections") or [],
        "repeat_groups": music_score.get("repeat_groups") or [],
        "suspected_leaks": suspected_leaks,
        "phrase_entry_leaks": audit.get("phrase_entry_leaks") or [],
        "true_silence_notes": audit.get("true_silence_notes") or [],
        "vocal_phrase_gaps": [
            {
                "bar": int(p.get("end_bar", 0)),
                "end_ms": p["end_ms"],
                "breath_gap_after_ms": p["breath_gap_after_ms"],
            }
            for p in (music_score.get("vocal_phrases") or [])
            if isinstance(p.get("breath_gap_after_ms"), (int, float)) and p["breath_gap_after_ms"] >= 350.0
        ][:32],
        "v32_bar_stats": v32_bar_stats,
        "v32_base_metrics": base_metrics,
        "v32_base_density_10bins": base_bins,
        "v32_base_ascii_preview": base_ascii,
    }
    plan = client.chat_json(
        [
            {"role": "system", "content": _SURGICAL_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(req_payload, ensure_ascii=False)},
        ],
        temperature=0.6,
        max_tokens=4096,
    )
    if not isinstance(plan, dict):
        plan = {}
    edited = _run_edit(plan)
    critic_rounds = []
    approved = False

    for round_idx in range(1, max(0, int(max_rounds)) + 1):
        ascii_cur = render_key_moments_ascii(edited["notes"], music_score, keys=keys, division=division, max_windows=4, window_bars=2)
        crit_payload = {
            "round": round_idx,
            "base_metrics": base_metrics,
            "edited_metrics": edited["metrics"],
            "surgical_report": edited["surgical_report"],
            "ascii_preview": ascii_cur,
        }
        review = client.chat_json(
            [
                {"role": "system", "content": _CRITIC_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(crit_payload, ensure_ascii=False)},
            ],
            temperature=0.3,
            max_tokens=1536,
        )
        r_ok = bool(review.get("approved", True))
        verdict = str(review.get("verdict") or "")[:300]
        patched = False
        next_plan = dict(plan)
        for field in ("leak_fills", "motif_links", "phrase_tail_extensions", "bar_sculpts", "beat_overrides"):
            if isinstance(review.get(field), list):
                next_plan[field] = review[field]
                patched = True
        critic_rounds.append({
            "round": round_idx,
            "approved": r_ok,
            "verdict": verdict,
            "issues": [],
            "patches_applied": 1 if patched else 0,
            "stars_before": edited["metrics"].get("stars", 0.0),
        })
        if patched and not r_ok:
            plan = next_plan
            edited = _run_edit(plan)
            critic_rounds[-1]["stars_after"] = edited["metrics"].get("stars", 0.0)
        else:
            critic_rounds[-1]["stars_after"] = edited["metrics"].get("stars", 0.0)
            approved = r_ok
            break

    ascii_preview = render_key_moments_ascii(edited["notes"], music_score, keys=keys, division=division, max_windows=4, window_bars=2)
    return {
        "edited": edited,
        "plan": plan,
        "ascii_preview": ascii_preview,
        "critic_rounds": critic_rounds,
        "approved": approved,
        "acoustic_audit": {
            "summary": audit["summary"],
            "fixes": {k: v for k, v in acoustic_fixes.items() if k != "creation_notes"},
            "available": bool(audit.get("available")),
            "first_audible_ms": audit.get("first_audible_ms", 0),
            "last_audible_ms": audit.get("last_audible_ms", 0),
        },
    }
