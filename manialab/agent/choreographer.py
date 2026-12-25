"""Stage 2 LLM Choreographer: chunked beat-level 6-dimension ChartBlueprint."""
from __future__ import annotations

import json
import math
from typing import Any

from ..compiler.blueprint import (
    VALID_ACTORS,
    VALID_DIVISIONS,
    VALID_LANE_SUBSETS,
    VALID_MOTIF_TRANSFORMS,
    VALID_MOTIONS,
    VALID_TAIL_MODES,
    validate_blueprint,
)


_SYSTEM_PROMPT = """你是 ManiaLab 3.0 的编舞蓝图编译器导演（osu!mania 6–10K 原生目标键数）。
请依据给出的逐小节/逐拍 5 轨事件与 Stage 1 构思，输出当前段落分块（chunk）的编舞指令 JSON。

【6 个正交可组合维度 — 仅定义通用工具，无任何固定套路模板】
1. layer_routing:
   - primary_actors: 从 ["vocals","drums_kick","drums_snare","drums_cymbal","piano","guitar","other"] 选择（严禁 bass）
   - secondary_actors: 同上
   - actor_chord_size: 对象，例如 {"drums_kick": 2, "drums_snare": 3}（值 1..min(4, keys-1)）
   - anchor_actor: 可选锚点声部或 null
   - secondary_min_strength: 0.0–1.0
2. spatial_topology:
   - lane_subset: "all"|"outer"|"inner"|"even_polarity"|"odd_polarity"|"left_hand"|"right_hand" 或 0..keys-1 列号整数数组
   - motion: "pitch_contour"|"ascending"|"descending"|"alternating_hands"|"symmetric_mirror"|"inward_converge"|"outward_expand"|"anchor_plus_active"|"free_flow"
   - polarity_shift_at_bar: 可选小节号（在该小节翻转列集合）或 null
   - anchor_lane: 可选列号 0..keys-1 或 null
3. tail_grammar:
   - mode: "natural_sustain"|"staccato_tap"|"synced_release"|"staggered_release"|"tight_gap"|"interlocking"|"phrase_hold"
   - ln_ratio_target: 0.0–1.0
   - min_ln_beats: 0.125–4.0
   - release_gap_beats: 0.0–2.0
   - sync_release_beats: 0.25–8.0
4. density_dynamics:
   - density_scale: 0.1–2.5
   - max_chord_size: 1..(keys-1)
   - crescendo_bars: 整数 >= 0
   - breath_beats_before_end: 0.0–4.0
5. motif_links（跨段落复用，可选）:
   - {"source_start_bar": int, "source_end_bar": int, "target_start_bar": int, "transform": "exact"|"horizontal_mirror"|"plane_shift"|"density_upgrade"|"tail_rearticulate"|"chord_enrich"}
6. beat_overrides（关键拍手绘覆盖，可选；你可以自由用它在特定转折拍/重音拍/呼应拍落子）:
   - {"bar": int, "beat": float(小节内0-indexed拍位), "lane": 0..keys-1, "duration_beats": float(0为米/单键), "replace_bar": bool, "note_tag": "简短说明"}

请只返回合法 JSON 对象：
{
  "sections": [ ...当前分块每个 section 的完整 4 维配置 + section_id/role/start_bar/end_bar/concept... ],
  "motif_links": [ ...可选... ],
  "beat_overrides": [ ...可选... ],
  "creation_notes": [
    {"time_ms": 整数毫秒, "section": "S1", "title": "简短中文标题", "detail": "说明为何这样编排（中文）"}
  ],
  "closing_state": "本分块结尾手位/密度/情绪简述，供下一分块衔接"
}"""


def _chunk_sections(sections: list[dict], *, max_bars: int = 16) -> list[list[dict]]:
    chunks: list[list[dict]] = []
    current: list[dict] = []
    current_bars = 0
    for sec in sections:
        span = max(1, int(sec["end_bar"]) - int(sec["start_bar"]))
        if current and current_bars + span > max_bars:
            chunks.append(current)
            current = []
            current_bars = 0
        current.append(sec)
        current_bars += span
    if current:
        chunks.append(current)
    return chunks


def _filter_actors(items: Any, fallback: list[str]) -> list[str]:
    if not isinstance(items, list):
        return list(fallback)
    out = [
        str(a).strip() for a in items
        if isinstance(a, str) and str(a).strip() in VALID_ACTORS
    ]
    return out or list(fallback)


def sanitize_section_dict(raw: dict, fallback_sec: dict, *, keys: int) -> dict:
    """Defensively normalize an LLM-emitted section config onto valid bounds."""
    sb = int(fallback_sec["start_bar"])
    eb = int(fallback_sec["end_bar"])
    lr = raw.get("layer_routing") if isinstance(raw.get("layer_routing"), dict) else {}
    primary = _filter_actors(lr.get("primary_actors"), ["vocals", "drums_kick", "drums_snare"])
    secondary = [
        str(a).strip() for a in (lr.get("secondary_actors") or [])
        if isinstance(a, str) and str(a).strip() in VALID_ACTORS
    ]
    actor_sizes: dict[str, int] = {}
    if isinstance(lr.get("actor_chord_size"), dict):
        for actor, size in lr["actor_chord_size"].items():
            name = str(actor).strip()
            if name in VALID_ACTORS and isinstance(size, (int, float)) and not isinstance(size, bool):
                actor_sizes[name] = max(1, min(min(4, keys - 1), int(round(size))))
    anchor_actor = lr.get("anchor_actor")
    if not (isinstance(anchor_actor, str) and anchor_actor.strip() in VALID_ACTORS):
        anchor_actor = None
    else:
        anchor_actor = anchor_actor.strip()
    try:
        sec_min = max(0.0, min(1.0, float(lr.get("secondary_min_strength", 0.45))))
    except (TypeError, ValueError):
        sec_min = 0.45

    st = raw.get("spatial_topology") if isinstance(raw.get("spatial_topology"), dict) else {}
    lane_subset = st.get("lane_subset", "all")
    if isinstance(lane_subset, list):
        lanes = sorted({
            int(x) for x in lane_subset
            if isinstance(x, int) and not isinstance(x, bool) and 0 <= int(x) < keys
        })
        lane_subset = lanes if lanes else "all"
    elif lane_subset not in VALID_LANE_SUBSETS:
        lane_subset = "all"
    motion = st.get("motion", "free_flow")
    if motion not in VALID_MOTIONS:
        motion = "free_flow"
    pol_bar = st.get("polarity_shift_at_bar")
    if not (type(pol_bar) is int and sb <= pol_bar < eb):
        pol_bar = None
    anchor_lane = st.get("anchor_lane")
    if not (type(anchor_lane) is int and 0 <= anchor_lane < keys):
        anchor_lane = None

    tg = raw.get("tail_grammar") if isinstance(raw.get("tail_grammar"), dict) else {}
    tail_mode = tg.get("mode", "natural_sustain")
    if tail_mode not in VALID_TAIL_MODES:
        tail_mode = "natural_sustain"

    def _safe_float(d: dict, field: str, low: float, high: float, default: float) -> float:
        val = d.get(field, default)
        try:
            f = float(val)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(f):
            return default
        return max(low, min(high, f))

    dd = raw.get("density_dynamics") if isinstance(raw.get("density_dynamics"), dict) else {}
    raw_max_chord = dd.get("max_chord_size", min(4, keys - 1))
    try:
        max_chord = max(1, min(keys - 1, int(round(float(raw_max_chord)))))
    except (TypeError, ValueError):
        max_chord = min(4, keys - 1)
    raw_cresc = dd.get("crescendo_bars", 0)
    try:
        cresc = max(0, int(round(float(raw_cresc))))
    except (TypeError, ValueError):
        cresc = 0

    return {
        "section_id": str(fallback_sec.get("section_id") or raw.get("section_id") or "S1"),
        "role": str(raw.get("role") or fallback_sec.get("role") or "verse"),
        "start_bar": sb,
        "end_bar": eb,
        "concept": str(raw.get("concept") or "")[:300],
        "layer_routing": {
            "primary_actors": primary,
            "secondary_actors": secondary,
            "actor_chord_size": actor_sizes,
            "anchor_actor": anchor_actor,
            "secondary_min_strength": sec_min,
        },
        "spatial_topology": {
            "lane_subset": lane_subset,
            "motion": motion,
            "polarity_shift_at_bar": pol_bar,
            "anchor_lane": anchor_lane,
        },
        "tail_grammar": {
            "mode": tail_mode,
            "ln_ratio_target": _safe_float(tg, "ln_ratio_target", 0.0, 1.0, 0.4),
            "min_ln_beats": _safe_float(tg, "min_ln_beats", 0.125, 4.0, 0.5),
            "release_gap_beats": _safe_float(tg, "release_gap_beats", 0.0, 2.0, 0.25),
            "sync_release_beats": _safe_float(tg, "sync_release_beats", 0.25, 8.0, 1.0),
        },
        "density_dynamics": {
            "density_scale": _safe_float(dd, "density_scale", 0.1, 2.5, 1.0),
            "max_chord_size": max_chord,
            "crescendo_bars": cresc,
            "breath_beats_before_end": _safe_float(dd, "breath_beats_before_end", 0.0, 4.0, 0.0),
        },
    }


def sanitize_motif_links(raw_links: Any, *, bar_count: int) -> list[dict]:
    if not isinstance(raw_links, list):
        return []
    out = []
    for item in raw_links:
        if not isinstance(item, dict):
            continue
        ss = item.get("source_start_bar")
        se = item.get("source_end_bar")
        ts = item.get("target_start_bar")
        transform = item.get("transform", "exact")
        if (type(ss) is not int or type(se) is not int or type(ts) is not int
                or ss < 0 or se <= ss or ts < 0 or ts >= bar_count or se > bar_count):
            continue
        if transform not in VALID_MOTIF_TRANSFORMS:
            transform = "exact"
        out.append({
            "source_start_bar": ss,
            "source_end_bar": se,
            "target_start_bar": ts,
            "transform": transform,
        })
    return out


def sanitize_beat_overrides(raw_overrides: Any, *, keys: int, bar_count: int, meter: int) -> list[dict]:
    if not isinstance(raw_overrides, list):
        return []
    out = []
    for item in raw_overrides:
        if not isinstance(item, dict):
            continue
        bar = item.get("bar")
        lane = item.get("lane")
        if type(bar) is not int or not 0 <= bar < max(1, bar_count):
            continue
        if type(lane) is not int or not 0 <= lane < keys:
            continue
        try:
            beat = float(item.get("beat", 0.0))
            dur = float(item.get("duration_beats", 0.0))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(beat) and math.isfinite(dur)) or beat < 0 or beat >= meter + 0.01 or dur < 0:
            continue
        out.append({
            "bar": bar,
            "beat": round(beat, 4),
            "lane": lane,
            "duration_beats": round(min(16.0, dur), 4),
            "replace_bar": bool(item.get("replace_bar", False)),
            "note_tag": str(item.get("note_tag") or "")[:120],
        })
    return out


def choreograph_blueprint(
    music_score: dict,
    concept: dict,
    *,
    client: Any,
    keys: int = 7,
    style_preset: str = "ai_auto",
    target_stars: float | None = None,
    director_prompt: str = "",
    chunk_max_bars: int = 16,
) -> dict:
    """Run Stage 2 chunked LLM choreography and return a validated ChartBlueprint."""
    profile = music_score.get("song_profile") or {}
    bpm = float(profile.get("bpm") or 120.0)
    offset_ms = float(profile.get("offset_ms") or 0.0)
    meter = int(profile.get("meter") or 4)
    bars = music_score.get("bars") or []
    bar_count = max(len(bars), int(profile.get("bar_count") or 1))
    beat_ms = 60000.0 / max(10.0, bpm)
    bar_ms = beat_ms * meter

    sections = music_score.get("sections") or [{
        "section_id": "S1", "role": "verse", "start_bar": 0, "end_bar": bar_count,
    }]
    brief_by_id = {
        str(b.get("section_id")): b for b in (concept.get("section_briefs") or [])
        if isinstance(b, dict)
    }
    bars_by_index = {int(b["bar_index"]): b for b in bars if "bar_index" in b}
    division = int(concept.get("division") or 4)
    if division not in VALID_DIVISIONS:
        division = 4

    chunks = _chunk_sections(sections, max_bars=chunk_max_bars)
    all_sections: list[dict] = []
    all_motifs: list[dict] = []
    all_overrides: list[dict] = []
    all_notes: list[dict] = []
    prev_closing_state = "曲首，尚未开始"

    for c_idx, chunk in enumerate(chunks):
        c_start = int(chunk[0]["start_bar"])
        c_end = int(chunk[-1]["end_bar"])
        beat_detail = []
        for b_idx in range(c_start, c_end):
            bar = bars_by_index.get(b_idx)
            if not bar:
                continue
            compact_events = [
                {
                    "actor": ev.get("actor"),
                    "beat": round(float(ev.get("beat", 0.0)), 3),
                    "strength": round(float(ev.get("strength", 0.5)), 2),
                    "dur_ms": int(round(max(0.0, float(ev.get("end_ms", ev.get("time_ms", 0))) - float(ev.get("time_ms", 0))))),
                    **({"pitch_hz": round(float(ev["pitch_hz"]), 1)} if ev.get("pitch_hz") else {}),
                }
                for ev in (bar.get("beat_events") or [])
                if ev.get("actor") != "bass"
            ]
            beat_detail.append({
                "bar": b_idx,
                "start_ms": int(round(float(bar.get("start_ms", offset_ms + b_idx * bar_ms)))),
                "energy": round(float(bar.get("energy", 0.0)), 3),
                "dominant_actor": bar.get("dominant_actor", "other"),
                "bass_drop_cue": bool(bar.get("bass_drop_cue", False)),
                "events": compact_events,
            })

        payload = {
            "target_keys": keys,
            "division": division,
            "style_preset": style_preset,
            "target_stars": target_stars,
            "user_director_prompt": director_prompt or "",
            "song_profile": profile,
            "concept_summary": concept.get("overall_direction", ""),
            "motif_strategy": concept.get("motif_strategy", ""),
            "chunk_index": c_idx + 1,
            "chunk_total": len(chunks),
            "previous_chunk_closing_state": prev_closing_state,
            "repeat_groups": music_score.get("repeat_groups") or [],
            "sections_in_chunk": [
                {
                    **sec,
                    "brief": brief_by_id.get(str(sec.get("section_id")), {}),
                }
                for sec in chunk
            ],
            "beat_level_bars": beat_detail,
        }
        raw = client.chat_json(
            [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            temperature=0.65,
            max_tokens=4096,
        )
        raw_secs = raw.get("sections") if isinstance(raw.get("sections"), list) else []
        raw_by_id = {
            str(s.get("section_id")): s for s in raw_secs
            if isinstance(s, dict) and s.get("section_id")
        }
        for pos, sec in enumerate(chunk):
            sec_id = str(sec.get("section_id") or f"S{pos + 1}")
            candidate_raw = raw_by_id.get(sec_id) or (raw_secs[pos] if pos < len(raw_secs) and isinstance(raw_secs[pos], dict) else {})
            all_sections.append(sanitize_section_dict(candidate_raw, sec, keys=keys))

        all_motifs.extend(sanitize_motif_links(raw.get("motif_links"), bar_count=bar_count))
        all_overrides.extend(sanitize_beat_overrides(
            raw.get("beat_overrides"), keys=keys, bar_count=bar_count, meter=meter,
        ))
        raw_notes = raw.get("creation_notes") if isinstance(raw.get("creation_notes"), list) else []
        for item in raw_notes:
            if isinstance(item, dict):
                try:
                    t_ms = max(0, int(round(float(item.get("time_ms", 0) or 0))))
                except (TypeError, ValueError):
                    t_ms = 0
                all_notes.append({
                    "time_ms": t_ms,
                    "section": str(item.get("section") or "")[:64],
                    "title": str(item.get("title") or "")[:120],
                    "detail": str(item.get("detail") or "")[:400],
                })
        prev_closing_state = str(raw.get("closing_state") or prev_closing_state)[:300]

    # Ensure every section has at least one timestamped creation note.
    noted_secs = {n["section"] for n in all_notes if n.get("section")}
    for sec in all_sections:
        if sec["section_id"] not in noted_secs:
            all_notes.append({
                "time_ms": int(round(offset_ms + sec["start_bar"] * bar_ms)),
                "section": sec["section_id"],
                "title": f"{sec['role']} · {keys}K 编排",
                "detail": sec["concept"] or f"主奏 {', '.join(sec['layer_routing']['primary_actors'])}",
            })
    all_notes.sort(key=lambda item: item["time_ms"])

    return validate_blueprint(
        {
            "keys": keys,
            "division": division,
            "concept_summary": concept.get("overall_direction") or concept.get("title") or "",
            "sections": all_sections,
            "motif_links": all_motifs,
            "beat_overrides": all_overrides,
            "creation_notes": all_notes,
        },
        keys=keys,
        bar_count=bar_count,
    )
