"""C-Pop-focused V32 conditioning & dual-end star-tier resolver.

Supports:
- ``auto_natural``: leave ``difficulty=None`` and ``hold_note_ratio=None`` so
  Mapperatorinator V32 listens directly to the Chinese song's own audio.
- ``low_release`` (<= 3.8★): expressive, coordinated 2–3★ LN release.
- ``mid_narrative`` (3.8–6.8★ or explicit style without stars): balanced C-Pop
  storytelling with music-driven LN ratio unless user asks for rice/percussive.
- ``high_dense_ln`` (>= 6.8★ or explicit FLN/inverse request): slow-C-Pop BPM
  compensation + ``style/LN density`` (+ ``gimmick/LN inverse`` when asked) and
  FLN mode at 8.2★+.
"""
from __future__ import annotations


def resolve_cpop_v32_conditioning(
    *,
    style_preset: str,
    target_stars: float | None,
    bpm: float,
    keys: int = 7,
    director_prompt: str = "",
    explicit_hold_note_ratio: float | None = None,
) -> dict:
    """Resolve music-driven V32 conditioning tailored for Chinese songs."""
    del keys
    bpm_val = float(bpm or 120.0)
    slow_offset = (
        1.6 if bpm_val <= 90.0
        else 1.2 if bpm_val <= 110.0
        else 0.6 if bpm_val <= 130.0
        else 0.15
    )

    p = str(director_prompt or "").strip().lower()
    wants_rice = any(k in p for k in ("纯米", "纯点", "不要长条", "全米", "rice only"))
    wants_inverse = any(k in p for k in ("反键", "inverse", "全反"))
    wants_fln = wants_inverse or any(k in p for k in ("fln", "塞满", "全长条", "极限面"))
    wants_coord = any(k in p for k in ("协调", "coordination"))

    if target_stars is None and style_preset == "ai_auto" and not wants_fln and not wants_rice:
        # Keep hold_note_ratio=None so V32 decides tap vs LN directly from the audio,
        # while anchoring difficulty mid-range so soft C-Pop ballads don't collapse to 1.8★ rice.
        auto_anchor = round(max(4.6, min(6.4, 5.0 + slow_offset * 0.55)), 2)
        return {
            "star_tier": "auto_natural",
            "v32_difficulty": auto_anchor,
            "v32_hold_note_ratio": explicit_hold_note_ratio,
            "key_style": "auto",
            "descriptors": None,
            "torosu_ln_mode": "keep",
            "slow_offset": slow_offset,
            "label": "听歌自动",
        }

    if target_stars is not None and float(target_stars) <= 3.8 and not wants_fln:
        t = float(target_stars)
        v32_diff = round(max(1.5, min(5.4, t + slow_offset * 0.65)), 2)
        key_style = "ln_coordination" if wants_coord else "ln_release"
        ln_ratio = 0.16 if wants_rice else explicit_hold_note_ratio
        return {
            "star_tier": "low_release",
            "v32_difficulty": v32_diff,
            "v32_hold_note_ratio": ln_ratio,
            "key_style": key_style,
            "descriptors": None,
            "torosu_ln_mode": "keep",
            "slow_offset": slow_offset,
            "label": "低星协调放手",
        }

    if (target_stars is not None and float(target_stars) >= 6.8) or wants_fln:
        eff_target = float(target_stars if target_stars is not None else 8.0)
        v32_diff = round(
            max(8.5, min(15.0, eff_target + slow_offset * 1.65 + max(0.0, eff_target - 6.8) * 0.75)),
            2,
        )
        if wants_rice:
            return {
                "star_tier": "high_dense_ln",
                "v32_difficulty": v32_diff,
                "v32_hold_note_ratio": 0.15,
                "key_style": "chordstream",
                "descriptors": ("style/chordstream",),
                "torosu_ln_mode": "keep",
                "slow_offset": slow_offset,
                "label": "高星塞键米",
            }
        high_fln = eff_target >= 8.2 or wants_fln
        ln_ratio = (
            explicit_hold_note_ratio
            if explicit_hold_note_ratio is not None
            else (0.78 if high_fln else 0.66)
        )
        descriptors = (
            ("style/LN density", "gimmick/LN inverse")
            if wants_inverse
            else ("style/LN density",)
        )
        return {
            "star_tier": "high_dense_ln",
            "v32_difficulty": v32_diff,
            "v32_hold_note_ratio": ln_ratio,
            "key_style": "ln_density",
            "descriptors": descriptors,
            "torosu_ln_mode": "fln" if high_fln else "keep",
            "slow_offset": slow_offset,
            "label": "高星塞键LN",
        }

    v32_diff = (
        None
        if target_stars is None
        else round(max(3.5, min(9.5, float(target_stars) + slow_offset * 0.85)), 2)
    )
    key_style = "ln_release" if style_preset == "vocal_release" else "auto"
    ln_ratio = (
        explicit_hold_note_ratio
        if explicit_hold_note_ratio is not None
        else (0.18 if (style_preset == "rhythm_percussive" or wants_rice) else None)
    )
    return {
        "star_tier": "mid_narrative",
        "v32_difficulty": v32_diff,
        "v32_hold_note_ratio": ln_ratio,
        "key_style": key_style,
        "descriptors": None,
        "torosu_ln_mode": "keep",
        "slow_offset": slow_offset,
        "label": "中星叙事",
    }
