"""Single-pass, template-free native 6-10K ergonomic choreography compiler.

Executes directly on the target keycount with zero post-pass 7K overwrites.
- When ``skeleton_notes`` from Mapperatorinator V32 are supplied, they serve
  as the primary rhythmic/melodic truth source (no notes hallucinated on silence).
- Lane allocation uses a dynamic ergonomic cost solver (voice separation around
  held LNs, strong unintended-jack avoidance, hand/lane load balancing, bounce
  motion trajectories) instead of naive modulo cycling.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from pathlib import Path
import time

from ..domain import Note, export_osu
from ..mania_schema import hand_partition
from .blueprint import validate_blueprint
from .guardrails import enforce_guardrails, evaluate_compiled_chart


@dataclass
class _ErgonomicState:
    keys: int
    last_hit_ms: list[float] = field(default_factory=list)
    occupied_until_ms: list[float] = field(default_factory=list)
    lane_load: list[float] = field(default_factory=list)
    hand_load: list[float] = field(default_factory=lambda: [0.0, 0.0])
    last_primary_lane: int = 0
    last_hand: int = 0  # -1 left, +1 right, 0 center
    direction: int = 1
    last_time_ms: float = 0.0
    last_pitch: float = 350.0
    cursor: int = 0

    def __post_init__(self) -> None:
        if not self.last_hit_ms:
            self.last_hit_ms = [-100000.0] * self.keys
        if not self.occupied_until_ms:
            self.occupied_until_ms = [-100000.0] * self.keys
        if not self.lane_load:
            self.lane_load = [0.0] * self.keys
        self.last_primary_lane = self.keys // 2

    def decay(self, now_ms: float, beat_ms: float) -> None:
        dt = max(0.0, now_ms - self.last_time_ms)
        if dt > 0:
            factor = math.exp(-dt / max(450.0, beat_ms * 3.0))
            self.lane_load = [v * factor for v in self.lane_load]
            self.hand_load = [v * factor for v in self.hand_load]
            self.last_time_ms = now_ms


def _resolve_lane_pool(subset: str | list[int], keys: int) -> list[int]:
    if isinstance(subset, list):
        return sorted({max(0, min(keys - 1, l)) for l in subset}) or list(range(keys))
    left, right, _center = hand_partition(keys)
    if subset == "outer":
        half = max(1, keys // 3)
        return sorted(set(range(0, half)) | set(range(keys - half, keys)))
    if subset == "inner":
        margin = max(1, keys // 5)
        inner = list(range(margin, keys - margin))
        return inner if len(inner) >= 2 else list(range(keys))
    if subset == "even_polarity":
        return [l for l in range(keys) if l % 2 == 0]
    if subset == "odd_polarity":
        return [l for l in range(keys) if l % 2 == 1]
    if subset == "left_hand":
        return sorted(left) or [0]
    if subset == "right_hand":
        return sorted(right) or [keys - 1]
    return list(range(keys))


def _flip_polarity(pool: list[int], keys: int) -> list[int]:
    complement = [l for l in range(keys) if l not in set(pool)]
    return complement if complement else pool


def _pick_lanes(
    pool: list[int],
    *,
    count: int,
    motion: str,
    keys: int,
    state: _ErgonomicState,
    start_ms: float,
    end_ms: float,
    beat_ms: float,
    beat_in_bar: float = 0.0,
    pitch_hz: float | None = None,
    anchor_lane: int | None = None,
    step_index: int = 0,
) -> list[int]:
    """Select ``count`` lanes via ergonomic + geometric cost optimization."""
    state.decay(start_ms, beat_ms)
    left, right, center = hand_partition(keys)
    min_gap_ms = max(90.0, beat_ms * 0.25)
    jack_window_ms = max(180.0, beat_ms * 0.55)
    anchor_cooldown_ms = max(250.0, beat_ms * 0.90)

    # Prefer strictly unoccupied lanes inside ``pool`` first (voice separation).
    free_in_pool = [l for l in pool if state.occupied_until_ms[l] <= start_ms + 1.0]
    free_all = [l for l in range(keys) if state.occupied_until_ms[l] <= start_ms + 1.0]
    # Keep polarity/subset strict whenever enough free lanes exist in the pool.
    if len(free_in_pool) >= min(count, len(pool)):
        usable = list(free_in_pool)
    elif len(free_in_pool) >= 1:
        usable = list(free_in_pool)
        if len(usable) < count:
            # Fill only deficit if caller genuinely asked for a chord bigger than free subset.
            usable.extend([l for l in free_all if l not in usable])
    else:
        usable = list(free_all) if free_all else list(pool)

    target_count = max(1, min(count, len(usable), keys - 1))
    mid = (keys - 1) / 2.0

    # Compute desired geometric target lane (with edge-bouncing flow).
    if motion == "pitch_contour" and pitch_hz is not None:
        norm = max(0.0, min(1.0, (pitch_hz - 160.0) / 480.0))
        target_lane = float(pool[int(round(norm * (len(pool) - 1)))])
        state.last_pitch = pitch_hz
    elif motion == "ascending":
        pos = max(0, min(len(pool) - 1, state.cursor))
        target_lane = float(pool[pos])
        if pos >= len(pool) - 1:
            state.direction = -1
        elif pos <= 0:
            state.direction = 1
        state.cursor = max(0, min(len(pool) - 1, pos + state.direction))
    elif motion == "descending":
        pos = max(0, min(len(pool) - 1, state.cursor))
        target_lane = float(pool[pos])
        if pos <= 0:
            state.direction = 1
        elif pos >= len(pool) - 1:
            state.direction = -1
        state.cursor = max(0, min(len(pool) - 1, pos + state.direction))
    elif motion == "inward_converge":
        ordered = sorted(pool, key=lambda l: (-abs(l - mid), l))
        target_lane = float(ordered[step_index % len(ordered)])
    elif motion == "outward_expand":
        ordered = sorted(pool, key=lambda l: (abs(l - mid), l))
        target_lane = float(ordered[step_index % len(ordered)])
    elif motion == "symmetric_mirror":
        ordered = sorted(pool, key=lambda l: (abs(l - mid), l))
        base = ordered[step_index % len(ordered)]
        target_lane = float(base)
    elif motion == "alternating_hands":
        want_right = state.last_hand <= 0
        side = [l for l in usable if (l in right if want_right else l in left)]
        target_lane = float(side[len(side) // 2]) if side else mid
    elif motion == "anchor_plus_active":
        # Active melody roams away from anchor; anchor only takes strong beats or cooled-down slots.
        anc = anchor_lane if (anchor_lane is not None and 0 <= anchor_lane < keys) else keys // 2
        other_pool = [l for l in usable if l != anc]
        target_lane = float(other_pool[(state.cursor) % len(other_pool)]) if other_pool else float(anc)
        state.cursor = (state.cursor + 1) % max(1, len(other_pool))
    else:
        # Smooth organic meandering across the pool with natural bounce.
        if state.last_primary_lane <= pool[0]:
            state.direction = 1
        elif state.last_primary_lane >= pool[-1]:
            state.direction = -1
        step_dir = state.direction if (step_index % 3 != 2) else -state.direction
        ideal = state.last_primary_lane + step_dir * (1 if (step_index % 2 == 0) else 2)
        target_lane = float(max(pool[0], min(pool[-1], ideal)))

    anc_lane_val = None
    if motion == "anchor_plus_active":
        anc_lane_val = anchor_lane if (anchor_lane is not None and 0 <= anchor_lane < keys) else keys // 2

    def _score_lane(lane: int, already: list[int]) -> float:
        cost = 0.0
        dt_hit = start_ms - state.last_hit_ms[lane]
        dt_rel = start_ms - state.occupied_until_ms[lane]

        # 1. Strong physical penalties against unintended jacks and tight release overlaps.
        if dt_hit < jack_window_ms:
            frac = 1.0 - max(0.0, dt_hit) / jack_window_ms
            cost += 12.0 + 18.0 * frac
            if lane == state.last_primary_lane:
                cost += 8.0
        if state.occupied_until_ms[lane] > state.last_hit_ms[lane] and dt_rel < min_gap_ms:
            cost += 8.0 + 10.0 * (1.0 - max(0.0, dt_rel) / min_gap_ms)
        if state.occupied_until_ms[lane] > start_ms:
            cost += 40.0

        # 2. Balanced lane load & hand load (prevents single-lane/center hoarding!).
        total_lane_load = sum(state.lane_load) + 1.0
        cost += (state.lane_load[lane] / total_lane_load) * 7.5
        total_hand = state.hand_load[0] + state.hand_load[1] + 1.0
        if lane in left:
            cost += (state.hand_load[0] / total_hand) * 3.5
            if motion == "alternating_hands" and state.last_hand < 0:
                cost += 2.8
        elif lane in right:
            cost += (state.hand_load[1] / total_hand) * 3.5
            if motion == "alternating_hands" and state.last_hand > 0:
                cost += 2.8
        elif center is not None and lane == center:
            cost += 0.5 * (state.lane_load[lane] / total_lane_load) * 6.0

        # 3. Motion geometry & smooth flow.
        cost += (abs(lane - target_lane) / max(1, keys - 1)) * 2.2
        if not already and lane == state.last_primary_lane and dt_hit < beat_ms * 1.1:
            cost += 3.5

        # 4. Anchor discipline: never hammer anchor lane every beat.
        if anc_lane_val is not None and lane == anc_lane_val:
            is_strong_beat = (beat_in_bar % 2.0) < 0.2 or abs((beat_in_bar % 2.0) - 2.0) < 0.2
            if dt_hit < anchor_cooldown_ms or (not is_strong_beat and len(usable) > target_count):
                cost += 18.0
            elif end_ms > start_ms and not already and len(already) == 0:
                # Slight encouragement only when cooled down & carrying a sustain.
                cost -= 0.4

        # 5. Chord geometry inside ``already``.
        if already:
            if motion == "symmetric_mirror":
                mirror_of = (keys - 1) - already[0]
                if lane == mirror_of:
                    cost -= 2.5
            else:
                same_side = (
                    (lane in left and any(a in left for a in already))
                    or (lane in right and any(a in right for a in already))
                )
                if same_side:
                    min_dist = min(abs(lane - a) for a in already)
                    if min_dist == 1:
                        cost += 0.6  # Slight spread feels cleaner on wide keysets.
                    elif min_dist > 3:
                        cost += 2.0
                else:
                    cost -= 0.6  # Cross-hand chords feel crisp and comfortable.
        return cost

    chosen: list[int] = []
    # For anchor_plus_active on strong cooled-down beats with count >= 2, consider anchoring once.
    if (
        anc_lane_val is not None
        and target_count >= 2
        and anc_lane_val in usable
        and (start_ms - state.last_hit_ms[anc_lane_val]) >= anchor_cooldown_ms
        and (beat_in_bar % 2.0) < 0.2
    ):
        chosen.append(anc_lane_val)

    while len(chosen) < target_count:
        remaining = [l for l in usable if l not in chosen]
        if not remaining:
            break
        best_lane = min(remaining, key=lambda l: (_score_lane(l, chosen), abs(l - target_lane), l))
        chosen.append(best_lane)

    # Update ergonomic state.
    hold_bonus = min(3.5, max(0.0, (end_ms - start_ms) / 1000.0))
    for l in chosen:
        state.last_hit_ms[l] = start_ms
        state.occupied_until_ms[l] = max(state.occupied_until_ms[l], end_ms)
        state.lane_load[l] += 1.0 + hold_bonus * 0.45
        if l in left:
            state.hand_load[0] += 1.0 + hold_bonus * 0.35
        elif l in right:
            state.hand_load[1] += 1.0 + hold_bonus * 0.35
        else:
            state.hand_load[0] += 0.5
            state.hand_load[1] += 0.5

    lead = chosen[0]
    if lead > state.last_primary_lane:
        state.direction = 1
    elif lead < state.last_primary_lane:
        state.direction = -1
    state.last_primary_lane = lead
    state.last_hand = 1 if lead in right else (-1 if lead in left else 0)
    return sorted(chosen)


def _shape_tail_ms(
    start_ms: float,
    raw_end_ms: float,
    *,
    bar_end_ms: float,
    section_end_ms: float,
    beat_ms: float,
    tail_cfg: dict,
    step_index: int,
    phrase_gap_ms: float | None = None,
    has_neural_hold: bool = False,
) -> int:
    mode = tail_cfg["mode"]
    min_ln_ms = float(tail_cfg["min_ln_beats"]) * beat_ms
    gap_ms = float(tail_cfg["release_gap_beats"]) * beat_ms
    ratio_target = float(tail_cfg["ln_ratio_target"])

    if mode == "staccato_tap" or ratio_target <= 0.01:
        return int(round(start_ms))

    raw_dur = max(0.0, raw_end_ms - start_ms)
    if mode == "phrase_hold":
        if phrase_gap_ms is not None and phrase_gap_ms > 200.0:
            end = min(section_end_ms, start_ms + max(min_ln_ms, raw_dur + phrase_gap_ms - gap_ms))
            return int(round(end))
        if has_neural_hold and raw_dur >= min_ln_ms * 0.7:
            return int(round(min(section_end_ms, max(raw_end_ms, start_ms + min_ln_ms))))
        end = max(raw_end_ms, start_ms + max(min_ln_ms, beat_ms * 0.75))
        return int(round(min(section_end_ms, end)))

    if mode == "synced_release":
        sync_ms = max(beat_ms * 0.25, float(tail_cfg["sync_release_beats"]) * beat_ms)
        if not has_neural_hold and raw_dur < min_ln_ms and ratio_target < 0.35:
            return int(round(start_ms))
        target = math.ceil((start_ms + max(min_ln_ms, raw_dur * 0.9)) / sync_ms) * sync_ms
        return int(round(min(bar_end_ms, target)))

    if mode == "staggered_release":
        dur = max(raw_dur, beat_ms * (0.5 + 0.5 * (step_index % 3)))
        if dur < min_ln_ms or (not has_neural_hold and step_index % 3 == 2 and ratio_target < 0.7):
            return int(round(start_ms))
        return int(round(min(bar_end_ms, start_ms + dur)))

    if mode == "interlocking":
        if has_neural_hold and raw_dur >= min_ln_ms:
            return int(round(min(bar_end_ms, raw_end_ms)))
        if step_index % 2 == 0 and ratio_target >= 0.25:
            return int(round(min(bar_end_ms, start_ms + max(min_ln_ms, beat_ms * 0.9))))
        return int(round(start_ms))

    if mode == "tight_gap":
        if raw_dur >= min_ln_ms:
            return int(round(max(start_ms, raw_end_ms - min(gap_ms * 0.5, 40.0))))
        return int(round(start_ms))

    # natural_sustain
    if raw_dur >= min_ln_ms:
        return int(round(raw_end_ms))
    if not has_neural_hold and ratio_target >= 0.5 and (step_index % max(1, round(1.0 / max(0.1, ratio_target))) == 0):
        return int(round(min(bar_end_ms, start_ms + max(min_ln_ms, beat_ms * 0.75))))
    return int(round(start_ms))


def _section_for_bar(bar_idx: int, bp_sections: list[dict]) -> dict | None:
    for sec in bp_sections:
        if sec["start_bar"] <= bar_idx < sec["end_bar"]:
            return sec
    return bp_sections[-1] if bp_sections else None


def _apply_motif_links(
    notes: list[Note],
    motif_links: list[dict],
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    meter: int,
) -> list[Note]:
    if not motif_links:
        return notes
    beat_ms = 60000.0 / max(10.0, bpm)
    bar_ms = beat_ms * meter
    result = list(notes)

    for link in motif_links:
        ss, se, ts = link["source_start_bar"], link["source_end_bar"], link["target_start_bar"]
        transform = link["transform"]
        src_start = offset_ms + ss * bar_ms
        src_end = offset_ms + se * bar_ms
        span_ms = src_end - src_start
        tgt_start = offset_ms + ts * bar_ms
        tgt_end = tgt_start + span_ms

        source_notes = [n for n in result if src_start <= n.start < src_end]
        if not source_notes:
            continue
        result = [n for n in result if not (tgt_start <= n.start < tgt_end)]
        shift_ms = tgt_start - src_start
        for n in source_notes:
            ns = int(round(n.start + shift_ms))
            ne = int(round(n.end + shift_ms))
            nl = n.lane
            if transform == "horizontal_mirror":
                nl = (keys - 1) - nl
            elif transform == "plane_shift":
                nl = (nl + 1) % keys
            elif transform == "tail_rearticulate" and ne > ns:
                ne = ns
            result.append(Note(start=ns, end=ne, lane=nl, strength=n.strength, source="motif:" + transform, id=n.id, raw="", voice=n.voice))
            if transform in ("density_upgrade", "chord_enrich"):
                extra_lane = (keys - 1) - nl
                if extra_lane != nl and (transform == "chord_enrich" or (n.start - src_start) % bar_ms < beat_ms * 1.1):
                    result.append(Note(start=ns, end=ns, lane=extra_lane, strength=n.strength, source="motif:" + transform, id="", raw="", voice=n.voice))
    return result


def _match_actors_for_time(t_ms: float, bar_events: list[dict], dominant_actor: str) -> tuple[set[str], float | None]:
    """Match nearby 5-stem semantic actors to a V32 neural skeleton timestamp."""
    actors: set[str] = set()
    pitch_hz: float | None = None
    for ev in bar_events:
        actor = str(ev.get("actor") or "")
        if not actor or actor == "bass":
            continue
        if abs(float(ev.get("time_ms", 0.0)) - t_ms) <= 95.0:
            actors.add(actor)
            if ev.get("pitch_hz"):
                pitch_hz = float(ev["pitch_hz"])
    if not actors:
        if dominant_actor == "drums":
            actors.add("drums_kick")
        elif dominant_actor and dominant_actor != "bass":
            actors.add(dominant_actor)
        else:
            actors.add("vocals")
    return actors, pitch_hz


def _build_skeleton_slices_for_bar(
    skel_notes: list[Note],
    bar_events: list[dict],
    dominant_actor: str,
    *,
    offset_ms: float,
    step_ms: float,
    cutoff_ms: float,
) -> list[dict]:
    """Group real V32 neural skeleton notes into musical time slices."""
    by_slot: dict[int, list[Note]] = defaultdict(list)
    for sn in skel_notes:
        if sn.start >= cutoff_ms:
            continue
        slot = int(round((sn.start - offset_ms) / step_ms))
        by_slot[slot].append(sn)
    slices = []
    for slot in sorted(by_slot):
        group = by_slot[slot]
        start_ms = max(0.0, offset_ms + slot * step_ms)
        raw_end_ms = max(float(n.end) for n in group)
        has_hold = any(int(n.end) > int(n.start) for n in group)
        actors, pitch_hz = _match_actors_for_time(start_ms, bar_events, dominant_actor)
        slices.append({
            "start_ms": start_ms,
            "raw_end_ms": raw_end_ms,
            "count": len(group),
            "has_hold": has_hold,
            "actors": actors,
            "pitch_hz": pitch_hz,
            "strength": min(1.0, 0.55 + 0.15 * len(group) + (0.2 if has_hold else 0.0)),
            "from_skeleton": True,
        })
    return slices


def compile_chart(
    music_score: dict,
    blueprint: dict,
    *,
    skeleton_notes: list[Note] | None = None,
    title: str = "Untitled",
    artist: str = "Unknown",
    creator: str = "ManiaLab",
    version: str = "ManiaLab 3.0",
    audio: str = "audio.ogg",
    template_path: str | Path | None = None,
    bookmarks_extra: tuple[int, ...] | list[int] = (),
) -> dict:
    """Compile ``music_score`` + ``blueprint`` (+ optional V32 skeleton) natively into target keycount."""
    t0 = time.perf_counter()
    profile = music_score.get("song_profile") or {}
    bpm = float(profile.get("bpm") or 120.0)
    offset_ms = float(profile.get("offset_ms") or 0.0)
    meter = int(profile.get("meter") or 4)
    bars = music_score.get("bars") or []
    bar_count = max(len(bars), int(profile.get("bar_count") or 0))
    beat_ms = 60000.0 / max(10.0, bpm)
    bar_ms = beat_ms * meter

    bp = validate_blueprint(blueprint, bar_count=bar_count if bar_count > 0 else None)
    keys = bp["keys"]
    division = bp["division"]
    bp_sections = bp["sections"]
    use_skeleton = bool(skeleton_notes)

    # Map vocal phrase end timestamps for phrase_hold breath gap lookups.
    phrase_gap_by_end: list[tuple[float, float]] = [
        (float(p["end_ms"]), float(p["breath_gap_after_ms"]))
        for p in music_score.get("vocal_phrases", [])
        if p.get("breath_gap_after_ms") is not None
    ]

    skel_by_bar: dict[int, list[Note]] = defaultdict(list)
    if use_skeleton:
        for sn in skeleton_notes:
            b_idx = max(0, int((sn.start - offset_ms) // bar_ms))
            skel_by_bar[b_idx].append(sn)

    hand = _ErgonomicState(keys=keys)
    generated: list[Note] = []
    step_counter = 0

    for bar in bars:
        bar_idx = int(bar["bar_index"])
        bar_start_ms = float(bar["start_ms"])
        bar_end_ms = float(bar["end_ms"])
        sec = _section_for_bar(bar_idx, bp_sections)
        if sec is None:
            continue
        sec_end_ms = offset_ms + sec["end_bar"] * bar_ms
        lr = sec["layer_routing"]
        st = sec["spatial_topology"]
        tg = sec["tail_grammar"]
        dd = sec["density_dynamics"]

        primary_set = set(lr["primary_actors"])
        secondary_set = set(lr["secondary_actors"])
        actor_chord_size = lr["actor_chord_size"]
        sec_min_strength = float(lr["secondary_min_strength"])

        pool = _resolve_lane_pool(st["lane_subset"], keys)
        shift_bar = st["polarity_shift_at_bar"]
        if shift_bar is not None and bar_idx >= shift_bar:
            pool = _flip_polarity(pool, keys)

        d_scale = float(dd["density_scale"])
        cresc = int(dd["crescendo_bars"])
        if cresc > 0 and bar_idx - sec["start_bar"] < cresc:
            frac = (bar_idx - sec["start_bar"] + 1) / float(cresc + 1)
            d_scale *= (0.45 + 0.55 * frac)

        breath_ms = float(dd["breath_beats_before_end"]) * beat_ms
        is_last_bar_in_sec = (bar_idx == sec["end_bar"] - 1)
        cutoff_ms = (bar_end_ms - breath_ms) if (is_last_bar_in_sec and breath_ms > 0) else bar_end_ms + 1.0
        step_ms = beat_ms / max(1, division)
        raw_events = list(bar.get("beat_events") or [])

        if use_skeleton:
            # Primary truth source: real V32 neural timing/melody skeleton (never hallucinate on silence).
            bar_skel = skel_by_bar.get(bar_idx) or []
            slices = _build_skeleton_slices_for_bar(
                bar_skel,
                raw_events,
                str(bar.get("dominant_actor") or "vocals"),
                offset_ms=offset_ms,
                step_ms=step_ms,
                cutoff_ms=cutoff_ms,
            )
            # Softly prune only when density_scale < 0.90 using musical salience (downbeat / hold / strength).
            if d_scale < 0.90 and len(slices) > 2:
                keep_n = max(1, int(round(len(slices) * max(0.25, d_scale))))
                scored = sorted(
                    enumerate(slices),
                    key=lambda item: (
                        item[1]["has_hold"],
                        (((item[1]["start_ms"] - bar_start_ms) / beat_ms) % 1.0) < 0.12,
                        item[1]["strength"],
                        -item[0],
                    ),
                    reverse=True,
                )
                keep_idxs = sorted(idx for idx, _ in scored[:keep_n])
                slices = [slices[i] for i in keep_idxs]
        else:
            # Fallback acoustic mode: denoised 5-stem beat_events filtered by layer_routing.
            slots: dict[int, list[dict]] = defaultdict(list)
            for ev in raw_events:
                actor = ev.get("actor", "")
                if actor == "bass":
                    continue
                strength = float(ev.get("strength", 0.5))
                if actor not in primary_set:
                    if actor in secondary_set and strength >= sec_min_strength:
                        pass
                    else:
                        continue
                t_ev = float(ev.get("time_ms", bar_start_ms))
                if t_ev >= cutoff_ms:
                    continue
                slot = int(round((t_ev - offset_ms) / step_ms))
                slots[slot].append(ev)

            slices = []
            for sk in sorted(slots):
                evs = slots[sk]
                start_ms = max(0.0, offset_ms + sk * step_ms)
                raw_end_ms = max(float(ev.get("end_ms", start_ms)) for ev in evs)
                pitch_hz = next((float(ev["pitch_hz"]) for ev in evs if ev.get("pitch_hz")), None)
                actors = {str(ev.get("actor", "vocals")) for ev in evs}
                slices.append({
                    "start_ms": start_ms,
                    "raw_end_ms": raw_end_ms,
                    "count": len(evs),
                    "has_hold": raw_end_ms > start_ms,
                    "actors": actors,
                    "pitch_hz": pitch_hz,
                    "strength": max(float(ev.get("strength", 0.5)) for ev in evs),
                    "from_skeleton": False,
                })

            # Priority-based density pruning for fallback events.
            if d_scale < 0.99 and len(slices) > 1:
                keep_n = max(1, int(round(len(slices) * max(0.20, d_scale))))
                scored = sorted(
                    enumerate(slices),
                    key=lambda item: (
                        (((item[1]["start_ms"] - bar_start_ms) / beat_ms) % 1.0) < 0.12,
                        item[1]["strength"],
                        item[1]["has_hold"],
                        -item[0],
                    ),
                    reverse=True,
                )
                keep_idxs = sorted(idx for idx, _ in scored[:keep_n])
                slices = [slices[i] for i in keep_idxs]

        for sl in slices:
            start_ms = sl["start_ms"]
            raw_end_ms = sl["raw_end_ms"]
            beat_in_bar = max(0.0, (start_ms - bar_start_ms) / beat_ms)
            desired_size = sl["count"] if sl["from_skeleton"] else 1
            for a in sl["actors"]:
                if a in actor_chord_size:
                    desired_size = max(desired_size, int(actor_chord_size[a]))
            if not sl["from_skeleton"] and sl["count"] > desired_size and d_scale >= 0.85:
                desired_size = max(desired_size, min(sl["count"], int(round(d_scale * sl["count"]))))
            desired_size = max(1, min(desired_size, int(dd["max_chord_size"]), keys - 1))

            phrase_gap = None
            if tg["mode"] == "phrase_hold":
                for p_end, p_gap in phrase_gap_by_end:
                    if abs(raw_end_ms - p_end) <= 180.0:
                        phrase_gap = p_gap
                        break
            tail_end_ms = _shape_tail_ms(
                start_ms,
                raw_end_ms,
                bar_end_ms=bar_end_ms,
                section_end_ms=sec_end_ms,
                beat_ms=beat_ms,
                tail_cfg=tg,
                step_index=step_counter,
                phrase_gap_ms=phrase_gap,
                has_neural_hold=bool(sl["from_skeleton"] and sl["has_hold"]),
            )
            lanes = _pick_lanes(
                pool,
                count=desired_size,
                motion=st["motion"],
                keys=keys,
                state=hand,
                start_ms=start_ms,
                end_ms=float(tail_end_ms),
                beat_ms=beat_ms,
                beat_in_bar=beat_in_bar,
                pitch_hz=sl["pitch_hz"],
                anchor_lane=st["anchor_lane"],
                step_index=step_counter,
            )
            lead_actor = "v32_skeleton" if sl["from_skeleton"] else next(iter(sl["actors"]), "vocals")
            for lane in lanes:
                generated.append(Note(
                    start=int(round(start_ms)),
                    end=int(round(tail_end_ms)),
                    lane=lane,
                    strength=float(sl["strength"]),
                    source=lead_actor,
                ))
            step_counter += 1

    # Dimension 5: native target-keyset motif links.
    generated = _apply_motif_links(
        generated, bp["motif_links"], keys=keys, bpm=bpm, offset_ms=offset_ms, meter=meter,
    )

    # Dimension 6: explicit beat_overrides (manual hand-drawn key moments).
    if bp["beat_overrides"]:
        replace_bars = {ov["bar"] for ov in bp["beat_overrides"] if ov["replace_bar"]}
        if replace_bars:
            generated = [
                n for n in generated
                if int((n.start - offset_ms) // bar_ms) not in replace_bars
            ]
        for ov in bp["beat_overrides"]:
            t_start = max(0.0, offset_ms + (ov["bar"] * meter + ov["beat"]) * beat_ms)
            t_end = t_start + ov["duration_beats"] * beat_ms if ov["duration_beats"] > 0 else t_start
            generated.append(Note(
                start=int(round(t_start)),
                end=int(round(t_end)),
                lane=ov["lane"],
                strength=1.0,
                source="override",
                id="",
                raw="",
                voice=ov["note_tag"],
            ))

    # Hard physical & ergonomic guardrails (incl. unintended rapid jack breaker).
    final_notes, guardrail_report = enforce_guardrails(
        generated,
        keys=keys,
        bpm=bpm,
        offset_ms=offset_ms,
        meter=meter,
        division=division,
        max_simultaneous_holds=bp["guardrails"]["max_simultaneous_holds"],
        max_holds_per_hand=bp["guardrails"]["max_holds_per_hand"],
    )

    bookmark_set: set[int] = set()
    for sec in bp_sections:
        bookmark_set.add(max(0, int(round(offset_ms + sec["start_bar"] * bar_ms))))
    for note in bp["creation_notes"]:
        bookmark_set.add(max(0, int(note["time_ms"])))
    for ov in bp["beat_overrides"]:
        bookmark_set.add(max(0, int(round(offset_ms + (ov["bar"] * meter + ov["beat"]) * beat_ms))))
    for bm in bookmarks_extra:
        bookmark_set.add(max(0, int(bm)))
    bookmarks = sorted(bookmark_set)

    tpl = Path(template_path) if template_path is not None else (
        Path(__file__).resolve().parents[2] / "vendor" / "mapperatorinator" / "template.osu"
    )
    osu_text = export_osu(
        final_notes,
        keys,
        tpl if tpl.is_file() else None,
        title=title,
        artist=artist,
        creator=creator,
        version=version,
        audio=audio,
        bpm=bpm,
        offset=offset_ms,
        meter=meter,
        bookmarks=bookmarks,
    )

    sec_eval = [
        {
            "section_id": s["section_id"],
            "role": s["role"],
            "start_ms": offset_ms + s["start_bar"] * bar_ms,
            "end_ms": offset_ms + s["end_bar"] * bar_ms,
        }
        for s in bp_sections
    ]
    metrics = evaluate_compiled_chart(
        final_notes, osu_text=osu_text, keys=keys, bpm=bpm, offset_ms=offset_ms, sections=sec_eval,
    )
    compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "notes": final_notes,
        "osu_text": osu_text,
        "bookmarks": bookmarks,
        "creation_notes": list(bp["creation_notes"]),
        "metrics": metrics,
        "guardrail_report": guardrail_report,
        "compile_ms": compile_ms,
        "blueprint": bp,
        "used_skeleton": use_skeleton,
    }
