"""Pure V32 C-Pop conditioning resolver (Golden 20261226-141539 baseline + 2.0 tourney_release v7).

Core principles verified by human osu! playtesting:
1. **Zero wholesale Python overwriting of V32**: Flagship ``v32`` natively produces
   expressive vocal phrasing and human 7K LN geometry when conditioned in its
   natural sweet spot (``difficulty = 4.8..5.4``, ``hold_note_ratio = 0.58``,
   ``cfg_scale = 1.0``, ``timeshift_bias = 0.4``, ``ranked_polish_mode = 'balanced'``).
2. **Clean primary beat grid (``musical_grid = False``)**: 4/4 C-Pop songs snap to
   strict ``division=4`` (no mixed ``1/12`` mis-snapping of neural ±20ms jitter).
3. **First-class ManiaLab 2.0 ``tourney_release`` (赛图放手 v7)**: routes directly
   to ``pattern_composer_mode = 'tourney_release'`` (``sculptural/tourney_release.py``:
   3.5–6b long-rail locks + 0.5–1b flat release gates, zero fake rice notes,
   native two-hand balanced 6–10K).
"""
from __future__ import annotations


def estimate_music_driven_ln_ratio(
    music_score: dict | None,
    *,
    bpm: float,
    style_preset: str = "ai_auto",
) -> float:
    """Resolve clean V32 hold_note_ratio centered on the proven 0.58 C-Pop sweet spot."""
    bpm_val = float(bpm or 120.0)
    if style_preset == "rhythm_percussive":
        return 0.16
    if style_preset in ("vocal_release", "tourney_release"):
        return 0.58
    if style_preset == "pop_narrative":
        base = 0.46 if bpm_val <= 116.0 else 0.38
    elif style_preset == "balanced":
        base = 0.42 if bpm_val <= 116.0 else 0.34
    else:
        # ai_auto: match 20261226-141539 golden 0.58 on slow/mid lyrical C-Pop
        if bpm_val <= 116.0:
            base = 0.58
        elif bpm_val <= 138.0:
            base = 0.46
        else:
            base = 0.34

    if not isinstance(music_score, dict):
        return round(base, 3)

    profile = music_score.get("song_profile") or {}
    drum_sum = music_score.get("drum_summary") or {}
    vocal_cov = float(profile.get("vocal_coverage", 0.55) or 0.55)
    drum_nps = float(drum_sum.get("total_drum_nps", 2.5) or 2.5)
    # Only pull LN down gently if the song is genuinely drum-heavy & vocal-light.
    if drum_nps >= 6.0 and vocal_cov < 0.42:
        return round(max(0.20, base - 0.14), 3)
    return round(base, 3)


def resolve_cpop_v32_conditioning(
    *,
    style_preset: str,
    target_stars: float | None,
    bpm: float,
    keys: int = 7,
    director_prompt: str = "",
    explicit_hold_note_ratio: float | None = None,
    music_score: dict | None = None,
) -> dict:
    """Resolve pure, non-destructive V32 conditioning for Chinese songs."""
    del keys
    bpm_val = float(bpm or 120.0)
    p = str(director_prompt or "").strip().lower()

    wants_rice = style_preset == "rhythm_percussive" or any(
        k in p for k in ("纯米", "纯点", "不要长条", "全米", "rice only")
    )
    wants_fln = any(k in p for k in ("反键", "inverse", "全反", "fln", "全长条"))
    wants_tourney = (
        not wants_rice
        and (
            style_preset == "tourney_release"
            or any(k in p for k in ("赛图放手", "赛图", "长轨放手", "tourney_release", "tourney release"))
        )
    )
    wants_high_diff_release = (
        not wants_rice
        and not wants_tourney
        and (
            style_preset == "high_diff_release"
            or any(k in p for k in ("高难压放", "高难混条", "高难模式", "high_diff_release", "high diff release"))
            or (target_stars is not None and float(target_stars) >= 6.8)
        )
    )

    ln_ratio = (
        float(explicit_hold_note_ratio)
        if explicit_hold_note_ratio is not None
        else (0.16 if wants_rice else estimate_music_driven_ln_ratio(music_score, bpm=bpm_val, style_preset=style_preset))
    )

    # Golden native V32 auto difficulty curve (4.8 at <=92 BPM, 5.2 at 93-116 BPM, 5.5 above).
    if bpm_val <= 92.0:
        golden_auto_diff = 4.8
    elif bpm_val <= 116.0:
        golden_auto_diff = 5.2
    else:
        golden_auto_diff = 5.8 if wants_rice else 5.5

    # 1. ManiaLab 2.0 Classic Tourney Release v7 (赛图放手 · 长轨协调)
    if wants_tourney:
        v32_diff = (
            round(max(3.6, min(6.4, float(target_stars) + 0.8)), 2)
            if target_stars is not None
            else golden_auto_diff
        )
        return {
            "star_tier": "tourney_release",
            "v32_difficulty": v32_diff,
            "v32_hold_note_ratio": round(max(0.56, ln_ratio), 3),
            "cfg_scale": 1.0,
            "timeshift_bias": 0.4,
            "v32_bpm_multiplier": 1,
            "musical_grid": False,
            "pattern_composer_mode": "tourney_release",
            "ranked_polish_mode": "release_focus",
            "key_style": "auto",
            "descriptors": None,
            "negative_descriptors": None,
            "torosu_ln_mode": "keep",
            "label": "赛图放手(v7)",
        }

    # 1b. High-Difficulty Release/Hybrid Mode (7–10★): proven p1_cfg20_rel V32 skeleton + rosu-pp elevator
    if wants_high_diff_release:
        goal_sr = round(max(6.5, min(10.5, float(target_stars) if target_stars is not None else 7.8)), 2)
        hd_ln = round(
            0.72 if wants_fln else max(0.58, min(0.68, float(explicit_hold_note_ratio) if explicit_hold_note_ratio is not None else 0.62)),
            3,
        )
        return {
            "star_tier": "high_diff_release",
            "v32_difficulty": 9.5,
            "v32_hold_note_ratio": hd_ln,
            "cfg_scale": 1.0,
            "timeshift_bias": 0.4,
            "v32_bpm_multiplier": 1,
            "musical_grid": False,
            "pattern_composer_mode": "ranked_composer",
            "ranked_polish_mode": "balanced",
            "key_style": "auto",
            "descriptors": ("style/LN release", "style/LN density"),
            "negative_descriptors": None if wants_fln else ("gimmick/LN inverse",),
            "torosu_ln_mode": "fln" if wants_fln else "keep",
            "high_diff_target_stars": goal_sr,
            "label": f"高难压放混条 ({goal_sr:.1f}★目标)",
        }

    # 2. Default AI Free-Play / Pure Golden V32 (matches 20261226-141539 verbatim!)
    if target_stars is None:
        return {
            "star_tier": "auto_natural",
            "v32_difficulty": golden_auto_diff,
            "v32_hold_note_ratio": round(ln_ratio, 3),
            "cfg_scale": 1.0,
            "timeshift_bias": 0.4,
            "v32_bpm_multiplier": 1,
            "musical_grid": False,
            "pattern_composer_mode": "ranked_composer",
            "ranked_polish_mode": "balanced",
            "key_style": "chordstream" if wants_rice else "auto",
            "descriptors": ("style/chordstream",) if wants_rice else None,
            "negative_descriptors": None,
            "torosu_ln_mode": "fln" if wants_fln else "keep",
            "label": "听歌自动·踩鼓" if wants_rice else "听歌自动(V32原生)",
        }

    # 3. Explicit User Star Target — music-honest pure V32 difficulty (zero synthetic air-note stuffing!)
    t = float(target_stars)
    bpm_comp = 0.85 if bpm_val <= 95.0 else 0.65 if bpm_val <= 118.0 else 0.25
    if t <= 3.6:
        star_tier = "low_release"
        v32_diff = round(max(2.0, min(4.9, t + bpm_comp * 0.6)), 2)
        label = "低星原生放手"
    elif t >= 6.8:
        star_tier = "high_dense_ln"
        v32_diff = round(max(6.8, min(10.0, t + bpm_comp)), 2)
        label = "高星原生"
    else:
        star_tier = "mid_narrative"
        v32_diff = round(max(4.4, min(7.5, t + bpm_comp)), 2)
        label = "中星原生叙事"

    return {
        "star_tier": star_tier,
        "v32_difficulty": v32_diff,
        "v32_hold_note_ratio": round(0.72 if wants_fln else ln_ratio, 3),
        "cfg_scale": 1.0,
        "timeshift_bias": 0.4,
        "v32_bpm_multiplier": 1,
        "musical_grid": False,
        "pattern_composer_mode": "ranked_composer",
        "ranked_polish_mode": "balanced",
        "key_style": "chordstream" if wants_rice else "auto",
        "descriptors": ("style/chordstream",) if wants_rice else None,
        "negative_descriptors": None,
        "torosu_ln_mode": "fln" if wants_fln else "keep",
        "label": label,
    }
