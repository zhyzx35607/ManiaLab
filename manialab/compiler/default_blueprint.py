"""Music-driven, template-free fallback blueprint generator (0-API mode)."""
from __future__ import annotations

from .blueprint import validate_blueprint


def build_adaptive_blueprint(
    music_score: dict,
    *,
    keys: int = 7,
    target_stars: float | None = None,
    style_preset: str = "ai_auto",
    director_prompt: str = "",
    variation_seed: int = 0,
) -> dict:
    """Derive a song-specific ChartBlueprint purely from acoustic semantics."""
    del director_prompt
    profile = music_score.get("song_profile") or {}
    bpm = float(profile.get("bpm") or 120.0)
    offset_ms = float(profile.get("offset_ms") or 0.0)
    meter = int(profile.get("meter") or 4)
    tempo_feel = str(profile.get("tempo_feel") or "mid_groove")
    drum_density = float(profile.get("drum_density_per_bar") or 0.0)
    piano_prom = float(profile.get("piano_prominence") or 0.0)
    guitar_prom = float(profile.get("guitar_prominence") or 0.0)
    vocal_cov = float(profile.get("vocal_coverage") or 0.0)
    beat_ms = 60000.0 / max(10.0, bpm)
    bar_ms = beat_ms * meter

    # Derive musical defaults strictly from the song's own profile & user intent.
    if style_preset in ("vocal_release", "tourney_release"):
        base_ln = 0.72
        base_tail = "phrase_hold"
        density_base = 0.85
    elif style_preset == "rhythm_percussive":
        base_ln = 0.12
        base_tail = "staccato_tap"
        density_base = 1.2
    elif style_preset == "pop_narrative":
        base_ln = 0.45
        base_tail = "natural_sustain"
        density_base = 1.0
    elif style_preset == "balanced":
        base_ln = 0.35
        base_tail = "natural_sustain"
        density_base = 1.0
    else:
        # ai_auto: adapt organically to BPM feel & dominant instrumentation
        if tempo_feel == "slow_ballad":
            base_ln = 0.72
            base_tail = "phrase_hold"
            density_base = 0.8
        elif tempo_feel == "high_bpm_fast" or drum_density >= 6.0:
            base_ln = 0.18
            base_tail = "tight_gap"
            density_base = 1.15
        else:
            base_ln = 0.48 if vocal_cov >= 0.4 else 0.32
            base_tail = "natural_sustain"
            density_base = 1.0

    if target_stars is not None:
        density_base *= max(0.55, min(1.6, float(target_stars) / 5.5))

    sections_in = music_score.get("sections") or [{
        "section_id": "S1", "role": "verse",
        "start_bar": 0, "end_bar": max(1, int(profile.get("bar_count") or 1)),
        "energy_mean": 0.5,
    }]
    sec_by_id = {s["section_id"]: s for s in sections_in}

    # Pick primary melodic/harmonic actors according to song prominence.
    melodic_actor = "piano" if piano_prom >= guitar_prom else "guitar"
    motion_cycle = ("pitch_contour", "alternating_hands", "symmetric_mirror", "free_flow", "outward_expand")
    bp_sections = []
    creation_notes = []

    for idx, sec in enumerate(sections_in):
        role = sec.get("role", "verse")
        sb = int(sec["start_bar"])
        eb = int(sec["end_bar"])
        energy = float(sec.get("energy_mean", 0.5))

        if role == "intro":
            primary = ["vocals", melodic_actor] if vocal_cov > 0.2 else [melodic_actor]
            secondary = ["drums_cymbal"]
            d_scale = density_base * 0.6
            max_chord = 2
            lane_subset = "outer" if (idx + variation_seed) % 2 == 0 else "inner"
            motion = "pitch_contour"
            tail_mode = base_tail
            breath = 0.5
        elif role == "chorus":
            primary = ["vocals", "drums_kick", "drums_snare"]
            secondary = [melodic_actor, "drums_cymbal"]
            d_scale = density_base * 1.15
            max_chord = min(4, keys - 1)
            lane_subset = "all"
            motion = motion_cycle[(variation_seed + 2) % len(motion_cycle)]
            tail_mode = "interlocking" if tempo_feel in ("upbeat_pop", "high_bpm_fast") and base_ln > 0.2 else base_tail
            breath = 0.0
        elif role == "pre_chorus":
            primary = ["vocals", "drums_snare", melodic_actor]
            secondary = ["drums_kick"]
            d_scale = density_base * 0.9
            max_chord = min(3, keys - 1)
            lane_subset = "even_polarity" if variation_seed % 2 == 0 else "odd_polarity"
            motion = "inward_converge"
            tail_mode = "synced_release" if base_ln >= 0.3 else "tight_gap"
            breath = 1.0
        elif role == "outro":
            primary = [melodic_actor, "vocals"]
            secondary = []
            d_scale = density_base * 0.55
            max_chord = 2
            lane_subset = "inner"
            motion = "descending"
            tail_mode = "phrase_hold" if base_ln >= 0.25 else "natural_sustain"
            breath = 0.0
        else:
            primary = ["vocals", "drums_kick", melodic_actor]
            secondary = ["drums_snare"]
            d_scale = density_base * (0.8 + 0.25 * energy)
            max_chord = min(3, keys - 1)
            lane_subset = "all"
            motion = motion_cycle[(idx + variation_seed) % len(motion_cycle)]
            tail_mode = base_tail
            breath = 0.0

        actor_sizes = {}
        if role == "chorus" and tempo_feel in ("upbeat_pop", "high_bpm_fast"):
            actor_sizes = {"drums_kick": 2, "drums_snare": min(3, keys - 1)}
        elif role == "verse" and tempo_feel == "high_bpm_fast":
            actor_sizes = {"drums_kick": 2}

        bp_sections.append({
            "section_id": sec["section_id"],
            "role": role,
            "start_bar": sb,
            "end_bar": eb,
            "concept": f"{role} driven by {', '.join(primary)} ({tail_mode}, {motion})",
            "layer_routing": {
                "primary_actors": primary,
                "secondary_actors": secondary,
                "actor_chord_size": actor_sizes,
                "secondary_min_strength": 0.45,
            },
            "spatial_topology": {
                "lane_subset": lane_subset,
                "motion": motion,
                "polarity_shift_at_bar": None,
                "anchor_lane": None,
            },
            "tail_grammar": {
                "mode": tail_mode,
                "ln_ratio_target": round(min(1.0, max(0.0, base_ln)), 2),
                "min_ln_beats": 0.5,
                "release_gap_beats": 0.25,
                "sync_release_beats": 1.0,
            },
            "density_dynamics": {
                "density_scale": round(d_scale, 2),
                "max_chord_size": max(1, max_chord),
                "crescendo_bars": 2 if role == "pre_chorus" else 0,
                "breath_beats_before_end": breath,
            },
        })
        creation_notes.append({
            "time_ms": int(round(offset_ms + sb * bar_ms)),
            "section": sec["section_id"],
            "title": f"{role} · {keys}K 声部与织体",
            "detail": f"主奏 {', '.join(primary)}；拓扑 {lane_subset}/{motion}；尾端 {tail_mode}；密度系数 {d_scale:.2f}",
        })

    # Convert detected repeat groups into native target-keyset motif links.
    transforms = ("horizontal_mirror", "exact", "density_upgrade")
    motif_links = []
    for g_idx, grp in enumerate(music_score.get("repeat_groups") or []):
        inst = grp.get("instances") or []
        if len(inst) < 2:
            continue
        src = sec_by_id.get(inst[0])
        if src is None:
            continue
        for t_idx, target_id in enumerate(inst[1:]):
            tgt = sec_by_id.get(target_id)
            if tgt is None:
                continue
            motif_links.append({
                "source_start_bar": int(src["start_bar"]),
                "source_end_bar": int(src["end_bar"]),
                "target_start_bar": int(tgt["start_bar"]),
                "transform": transforms[(g_idx + t_idx + variation_seed) % len(transforms)],
            })

    return validate_blueprint({
        "keys": keys,
        "division": 4 if tempo_feel == "slow_ballad" else 4,
        "concept_summary": (
            f"基于 {bpm:.1f} BPM ({tempo_feel}) 与 5 轨主导分布自动构建的 {keys}K 基础蓝图"
        ),
        "sections": bp_sections,
        "motif_links": motif_links,
        "beat_overrides": [],
        "creation_notes": creation_notes,
    }, keys=keys)
