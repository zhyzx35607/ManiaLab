"""Universal, template-free ChartBlueprint schema for ManiaLab 3.0.

Provides 6 orthogonal composable dimensions (plus human-readable creation notes):
1. ``layer_routing``    — which musical actors own which beats/chords
2. ``spatial_topology`` — lane subsets, geometric motion rules, polarity shifts
3. ``tail_grammar``     — release/sustain duration & handover rules
4. ``density_dynamics`` — density scaling, chord caps, crescendo & breath windows
5. ``motif_links``      — native target-keyset reuse & geometric transforms
6. ``beat_overrides``   — explicit per-beat/per-lane manual grid events
"""
from __future__ import annotations

import math
from typing import Any


SCHEMA_VERSION = 1

VALID_ACTORS = (
    "vocals",
    "drums_kick",
    "drums_snare",
    "drums_cymbal",
    "piano",
    "guitar",
    "other",
)
VALID_DIVISIONS = (3, 4, 6, 8, 12, 16)
VALID_LANE_SUBSETS = (
    "all",
    "outer",
    "inner",
    "even_polarity",
    "odd_polarity",
    "left_hand",
    "right_hand",
)
VALID_MOTIONS = (
    "pitch_contour",
    "ascending",
    "descending",
    "alternating_hands",
    "symmetric_mirror",
    "inward_converge",
    "outward_expand",
    "anchor_plus_active",
    "free_flow",
)
VALID_TAIL_MODES = (
    "natural_sustain",
    "staccato_tap",
    "synced_release",
    "staggered_release",
    "tight_gap",
    "interlocking",
    "phrase_hold",
)
VALID_MOTIF_TRANSFORMS = (
    "exact",
    "horizontal_mirror",
    "plane_shift",
    "density_upgrade",
    "tail_rearticulate",
    "chord_enrich",
)


def _check_actor(name: Any, field: str) -> str:
    if not isinstance(name, str):
        raise ValueError(f"{field} 必须为声部名称字符串")
    cleaned = name.strip()
    if cleaned == "bass":
        raise ValueError("bass 仅作低频能量辅助，禁止作为采音主角声部")
    if cleaned not in VALID_ACTORS:
        raise ValueError(f"{field} 包含无效声部：{cleaned}")
    return cleaned


def _validate_lane_subset(value: Any, keys: int) -> str | list[int]:
    if value is None:
        return "all"
    if isinstance(value, str):
        if value not in VALID_LANE_SUBSETS:
            raise ValueError(f"lane_subset 无效：{value}")
        return value
    if isinstance(value, list) and value:
        lanes = sorted({int(x) for x in value})
        if any(isinstance(x, bool) or not isinstance(x, int) for x in value):
            raise ValueError("lane_subset 列列表必须为整数")
        if any(l < 0 or l >= keys for l in lanes):
            raise ValueError(f"lane_subset 列号超出 {keys}K 范围")
        return lanes
    raise ValueError("lane_subset 必须为预设名称或非空列号列表")


def _clamp_float(val: Any, low: float, high: float, default: float, name: str) -> float:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{name} 必须为有限数字")
    return float(max(low, min(high, val)))


def _validate_section(raw: dict, *, keys: int, idx: int) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f"sections[{idx}] 必须为对象")
    start_bar = raw.get("start_bar", 0)
    end_bar = raw.get("end_bar", start_bar + 1)
    if type(start_bar) is not int or type(end_bar) is not int or start_bar < 0 or end_bar <= start_bar:
        raise ValueError(f"sections[{idx}] 小节区间无效")

    # Dimension 1: layer_routing
    lr = raw.get("layer_routing") or {}
    if not isinstance(lr, dict):
        raise ValueError(f"sections[{idx}].layer_routing 必须为对象")
    primary = [_check_actor(a, f"sections[{idx}].layer_routing.primary_actors") for a in (lr.get("primary_actors") or ["vocals", "drums_kick", "drums_snare"])]
    secondary = [_check_actor(a, f"sections[{idx}].layer_routing.secondary_actors") for a in (lr.get("secondary_actors") or [])]
    raw_sizes = lr.get("actor_chord_size") or {}
    if not isinstance(raw_sizes, dict):
        raise ValueError(f"sections[{idx}].layer_routing.actor_chord_size 必须为对象")
    actor_chord_size = {}
    for actor, size in raw_sizes.items():
        actor_key = _check_actor(actor, f"sections[{idx}].actor_chord_size")
        if type(size) is not int or not 1 <= size <= min(4, keys - 1):
            raise ValueError(f"{actor_key} 的押数必须在 1–{min(4, keys - 1)} 之间")
        actor_chord_size[actor_key] = size
    anchor_actor = lr.get("anchor_actor")
    if anchor_actor is not None:
        anchor_actor = _check_actor(anchor_actor, f"sections[{idx}].layer_routing.anchor_actor")
    secondary_min_strength = _clamp_float(lr.get("secondary_min_strength"), 0.0, 1.0, 0.45, "secondary_min_strength")

    # Dimension 2: spatial_topology
    st = raw.get("spatial_topology") or {}
    if not isinstance(st, dict):
        raise ValueError(f"sections[{idx}].spatial_topology 必须为对象")
    lane_subset = _validate_lane_subset(st.get("lane_subset", "all"), keys)
    motion = st.get("motion", "free_flow")
    if motion not in VALID_MOTIONS:
        raise ValueError(f"sections[{idx}].spatial_topology.motion 无效：{motion}")
    polarity_shift = st.get("polarity_shift_at_bar")
    if polarity_shift is not None and (type(polarity_shift) is not int or polarity_shift < start_bar or polarity_shift >= end_bar):
        polarity_shift = None
    anchor_lane = st.get("anchor_lane")
    if anchor_lane is not None and (type(anchor_lane) is not int or not 0 <= anchor_lane < keys):
        raise ValueError(f"anchor_lane 超出 {keys}K 范围")

    # Dimension 3: tail_grammar
    tg = raw.get("tail_grammar") or {}
    if not isinstance(tg, dict):
        raise ValueError(f"sections[{idx}].tail_grammar 必须为对象")
    tail_mode = tg.get("mode", "natural_sustain")
    if tail_mode not in VALID_TAIL_MODES:
        raise ValueError(f"sections[{idx}].tail_grammar.mode 无效：{tail_mode}")
    ln_ratio_target = _clamp_float(tg.get("ln_ratio_target"), 0.0, 1.0, 0.4, "ln_ratio_target")
    min_ln_beats = _clamp_float(tg.get("min_ln_beats"), 0.125, 4.0, 0.5, "min_ln_beats")
    release_gap_beats = _clamp_float(tg.get("release_gap_beats"), 0.0, 2.0, 0.25, "release_gap_beats")
    sync_release_beats = _clamp_float(tg.get("sync_release_beats"), 0.25, 8.0, 1.0, "sync_release_beats")

    # Dimension 4: density_dynamics
    dd = raw.get("density_dynamics") or {}
    if not isinstance(dd, dict):
        raise ValueError(f"sections[{idx}].density_dynamics 必须为对象")
    density_scale = _clamp_float(dd.get("density_scale"), 0.1, 2.5, 1.0, "density_scale")
    max_chord_size = dd.get("max_chord_size", min(4, keys - 1))
    if type(max_chord_size) is not int or not 1 <= max_chord_size <= keys - 1:
        raise ValueError(f"max_chord_size 必须在 1–{keys - 1} 之间")
    crescendo_bars = dd.get("crescendo_bars", 0)
    if type(crescendo_bars) is not int or crescendo_bars < 0:
        crescendo_bars = 0
    breath_beats_before_end = _clamp_float(dd.get("breath_beats_before_end"), 0.0, 4.0, 0.0, "breath_beats_before_end")

    return {
        "section_id": str(raw.get("section_id") or f"S{idx + 1}"),
        "role": str(raw.get("role") or "verse"),
        "start_bar": start_bar,
        "end_bar": end_bar,
        "concept": str(raw.get("concept") or "")[:300],
        "layer_routing": {
            "primary_actors": primary,
            "secondary_actors": secondary,
            "actor_chord_size": actor_chord_size,
            "anchor_actor": anchor_actor,
            "secondary_min_strength": secondary_min_strength,
        },
        "spatial_topology": {
            "lane_subset": lane_subset,
            "motion": motion,
            "polarity_shift_at_bar": polarity_shift,
            "anchor_lane": anchor_lane,
        },
        "tail_grammar": {
            "mode": tail_mode,
            "ln_ratio_target": ln_ratio_target,
            "min_ln_beats": min_ln_beats,
            "release_gap_beats": release_gap_beats,
            "sync_release_beats": sync_release_beats,
        },
        "density_dynamics": {
            "density_scale": density_scale,
            "max_chord_size": max_chord_size,
            "crescendo_bars": crescendo_bars,
            "breath_beats_before_end": breath_beats_before_end,
        },
    }


def validate_blueprint(
    blueprint: dict,
    *,
    keys: int | None = None,
    bar_count: int | None = None,
) -> dict:
    """Validate and normalize a template-free 6-dimension ChartBlueprint."""
    if not isinstance(blueprint, dict):
        raise ValueError("ChartBlueprint 必须为 JSON 对象")
    target_keys = keys if keys is not None else blueprint.get("keys", 7)
    if type(target_keys) is not int or target_keys not in range(6, 11):
        raise ValueError("ChartBlueprint 目标键数必须为 6–10")
    division = blueprint.get("division", 4)
    if type(division) is not int or division not in VALID_DIVISIONS:
        raise ValueError(f"division 必须为 {VALID_DIVISIONS}")

    raw_sections = blueprint.get("sections") or []
    if not isinstance(raw_sections, list):
        raise ValueError("sections 必须为列表")
    norm_sections = [
        _validate_section(sec, keys=target_keys, idx=i)
        for i, sec in enumerate(raw_sections)
    ]

    # Dimension 5: motif_links (native target-keyset)
    raw_motifs = blueprint.get("motif_links") or []
    if not isinstance(raw_motifs, list):
        raise ValueError("motif_links 必须为列表")
    norm_motifs = []
    for i, link in enumerate(raw_motifs):
        if not isinstance(link, dict):
            raise ValueError(f"motif_links[{i}] 必须为对象")
        ss = link.get("source_start_bar")
        se = link.get("source_end_bar")
        ts = link.get("target_start_bar")
        transform = link.get("transform", "exact")
        if (type(ss) is not int or type(se) is not int or type(ts) is not int
                or ss < 0 or se <= ss or ts < 0):
            raise ValueError(f"motif_links[{i}] 小节索引无效")
        if transform not in VALID_MOTIF_TRANSFORMS:
            raise ValueError(f"motif_links[{i}].transform 无效：{transform}")
        norm_motifs.append({
            "source_start_bar": ss,
            "source_end_bar": se,
            "target_start_bar": ts,
            "transform": transform,
        })

    # Dimension 6: beat_overrides (manual hand-drawn key beats)
    raw_overrides = blueprint.get("beat_overrides") or []
    if not isinstance(raw_overrides, list):
        raise ValueError("beat_overrides 必须为列表")
    norm_overrides = []
    for i, ov in enumerate(raw_overrides):
        if not isinstance(ov, dict):
            raise ValueError(f"beat_overrides[{i}] 必须为对象")
        bar = ov.get("bar")
        beat = ov.get("beat", 0.0)
        lane = ov.get("lane")
        dur = ov.get("duration_beats", 0.0)
        if type(bar) is not int or bar < 0:
            raise ValueError(f"beat_overrides[{i}].bar 无效")
        if bar_count is not None and bar >= bar_count + 1:
            raise ValueError(f"beat_overrides[{i}].bar 超出歌曲小节数")
        if isinstance(beat, bool) or not isinstance(beat, (int, float)) or not math.isfinite(beat) or beat < 0:
            raise ValueError(f"beat_overrides[{i}].beat 无效")
        if type(lane) is not int or not 0 <= lane < target_keys:
            raise ValueError(f"beat_overrides[{i}].lane 超出 {target_keys}K 范围")
        if isinstance(dur, bool) or not isinstance(dur, (int, float)) or not math.isfinite(dur) or dur < 0:
            raise ValueError(f"beat_overrides[{i}].duration_beats 无效")
        replace_bar = bool(ov.get("replace_bar", False))
        norm_overrides.append({
            "bar": bar,
            "beat": float(beat),
            "lane": lane,
            "duration_beats": float(dur),
            "replace_bar": replace_bar,
            "note_tag": str(ov.get("note_tag") or "")[:120],
        })

    raw_notes = blueprint.get("creation_notes") or []
    norm_notes = []
    if isinstance(raw_notes, list):
        for item in raw_notes:
            if isinstance(item, dict):
                norm_notes.append({
                    "time_ms": max(0, int(round(float(item.get("time_ms", 0) or 0)))),
                    "section": str(item.get("section") or "")[:64],
                    "title": str(item.get("title") or "")[:120],
                    "detail": str(item.get("detail") or "")[:400],
                })

    guard = blueprint.get("guardrails") or {}
    max_holds = guard.get("max_simultaneous_holds", min(4, target_keys - 1))
    max_per_hand = guard.get("max_holds_per_hand", min(3, max(1, target_keys // 2)))

    return {
        "schema_version": SCHEMA_VERSION,
        "keys": target_keys,
        "division": division,
        "concept_summary": str(blueprint.get("concept_summary") or "")[:600],
        "sections": norm_sections,
        "motif_links": norm_motifs,
        "beat_overrides": norm_overrides,
        "creation_notes": norm_notes,
        "guardrails": {
            "max_simultaneous_holds": max(1, min(target_keys - 1, int(max_holds))),
            "max_holds_per_hand": max(1, min(target_keys // 2 + 1, int(max_per_hand))),
        },
    }
