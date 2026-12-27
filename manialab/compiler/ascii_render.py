"""ASCII column-grid chart visualizer for Stage 3 LLM Critic inspection."""
from __future__ import annotations

import math

from ..domain import Note


def _fmt_mmss(ms: float) -> str:
    total = max(0, int(round(ms)))
    minutes = total // 60000
    seconds = (total % 60000) / 1000.0
    return f"{minutes:02d}:{seconds:06.3f}"


def render_bars_ascii(
    notes: list[Note],
    *,
    keys: int,
    bpm: float,
    offset_ms: float = 0.0,
    meter: int = 4,
    start_bar: int = 0,
    end_bar: int = 4,
    division: int = 4,
    stem_energy_map: dict[tuple[int, int], dict[str, int]] | None = None,
    pitch_contour_map: dict[tuple[int, int], str] | None = None,
    audit_markers: dict[tuple[int, int], str] | None = None,
    zero_based_beats: bool = False,
) -> str:
    """Render bars [start_bar, end_bar) as a readable top-to-down column grid."""
    beat_ms = 60000.0 / max(10.0, float(bpm))
    step_ms = beat_ms / max(1, int(division))
    bar_steps = max(1, int(meter) * int(division))

    win_start = offset_ms + start_bar * meter * beat_ms
    win_end = offset_ms + end_bar * meter * beat_ms
    relevant = [n for n in notes if n.end >= win_start - step_ms and n.start < win_end + step_ms]

    show_keys: list[str] = []
    if stem_energy_map:
        for ch in ("v", "d", "p", "g"):
            if ch in ("v", "d") or any(
                int((stem_energy_map.get((b, s)) or {}).get(ch, 0)) > 0
                for b in range(start_bar, end_bar)
                for s in range(bar_steps)
            ):
                if any(ch in (stem_energy_map.get((b, s)) or {}) for b in range(start_bar, end_bar) for s in range(bar_steps)):
                    show_keys.append(ch)

    header_cols = " ".join(str(i + 1) if i + 1 < 10 else "0" for i in range(keys))
    energy_hint = " | Stem 0-9: " + " ".join(k.upper() for k in show_keys) if show_keys else ""
    lines = [
        f"Time flows TOP -> DOWN | {keys}K | BPM {bpm:.1f} | 1/{division} beat grid{energy_hint}",
        f"Legend: o=Tap  H=LN head  |=Hold  ^=LN tail  .=Empty",
        f"         {header_cols}",
    ]

    for bar in range(start_bar, end_bar):
        b_start_ms = offset_ms + bar * meter * beat_ms
        lines.append(f"=== Bar {bar:02d} ({_fmt_mmss(b_start_ms)}) ===")
        for s in range(bar_steps):
            t_ms = b_start_ms + s * step_ms
            beat_idx = s // division
            sub_idx = s % division
            if zero_based_beats:
                label = f"{bar:02d} +{s / division:0.2f}"
            else:
                label = f"{bar:02d}.{beat_idx + 1}" if sub_idx == 0 else f"  .{sub_idx}"
            cells = []
            for lane in range(keys):
                ch = "."
                for n in relevant:
                    if n.lane != lane:
                        continue
                    half = step_ms * 0.45
                    if n.end <= n.start:
                        if abs(n.start - t_ms) <= half:
                            ch = "o"
                            break
                    else:
                        if abs(n.start - t_ms) <= half:
                            ch = "H"
                            break
                        if abs(n.end - t_ms) <= half:
                            ch = "^"
                            break
                        if n.start + half < t_ms < n.end - half:
                            ch = "|"
                            break
                cells.append(ch)
            row = f"{label:>6} | {' '.join(cells)} |"
            if show_keys and stem_energy_map is not None:
                en = stem_energy_map.get((bar, s)) or {}
                row += " " + " ".join(f"{k.upper()}{int(en.get(k, 0))}" for k in show_keys)
            if pitch_contour_map and (bar, s) in pitch_contour_map:
                row += f" {pitch_contour_map[(bar, s)]}"
            if audit_markers and (bar, s) in audit_markers:
                row += f" <-- {audit_markers[(bar, s)]}"
            lines.append(row)
    return "\n".join(lines)


def render_key_moments_ascii(
    notes: list[Note],
    music_score: dict,
    *,
    keys: int,
    division: int = 4,
    max_windows: int = 6,
    window_bars: int = 2,
    highlight_bars: list[int] | tuple[int, ...] = (),
) -> str:
    """Select key section transitions, peaks & overridden bars for visual critique."""
    profile = music_score.get("song_profile") or {}
    bpm = float(profile.get("bpm") or 120.0)
    offset_ms = float(profile.get("offset_ms") or 0.0)
    meter = int(profile.get("meter") or 4)
    bar_count = max(1, int(profile.get("bar_count") or 1))

    candidates: list[tuple[int, str]] = []
    seen = set()

    def _add(bar_idx: int, reason: str) -> None:
        clamped = max(0, min(bar_count - 1, int(bar_idx)))
        if clamped not in seen and len(candidates) < max_windows:
            seen.add(clamped)
            candidates.append((clamped, reason))

    for b in highlight_bars:
        _add(b, "hand-drawn / highlighted")
    for sec in music_score.get("sections", []):
        role = sec.get("role", "section")
        sb = int(sec.get("start_bar", 0))
        if role in ("chorus", "pre_chorus") and sb > 0:
            _add(max(0, sb - 1), f"transition -> {role}")
        else:
            _add(sb, f"{role} start")
    if not candidates:
        _add(0, "opening")

    blocks = []
    for start_b, reason in sorted(candidates, key=lambda item: item[0]):
        end_b = min(bar_count, start_b + max(1, int(window_bars)))
        blocks.append(f"[Window: {reason}]")
        blocks.append(render_bars_ascii(
            notes,
            keys=keys,
            bpm=bpm,
            offset_ms=offset_ms,
            meter=meter,
            start_bar=start_b,
            end_bar=end_b,
            division=division,
        ))
    return "\n\n".join(blocks)
