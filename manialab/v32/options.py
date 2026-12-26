"""Request validation and payload normalization for ManiaLab 3.0 V32 generation."""
from __future__ import annotations

import math
import re

from ..arrange_config import DEFAULT_KEY_LAYOUTS, KEY_LAYOUT_PROFILES
from ..mania_schema import resolve_pattern_composer_mode
from ..presets import DEFAULT_PRESET, STYLE_PRESET_IDS, canonical_preset_id, v32_preset_options


DIVISIONS = (3, 4, 6, 8, 12, 16, 48)
TIMING_FIELDS = ("bpm", "offset", "division", "audio_shift_ms")
_ALLOWED_PAYLOAD = {
    "preset",
    "style_preset",
    "director_prompt",
    "draw_count",
    "variation_seed",
    "model_variant",
    "generation_strategy",
    "keys",
    "keysets",
    "key_layout",
    *TIMING_FIELDS,
    "torosu_density",
    "torosu_keep_jacks",
    "torosu_ln_mode",
    "difficulty",
    "cfg_scale",
    "hold_note_ratio",
    "descriptors",
    "negative_descriptors",
    "negative_filters_enabled",
    "musical_grid",
    "v32_bpm_multiplier",
    "timeshift_bias",
    "vocal_boost_mode",
    "vocal_gap_fill",
    "ranked_polish_mode",
    "pattern_composer_mode",
    "auto_kiai",
    "leak_radar",
    "timing_confirmed",
    "timing_source",
    "metadata",
    "section_arc_overrides",
}


def _analysis_audio_sha256(analysis: dict) -> str | None:
    identity = analysis.get("audio_sha256")
    if not isinstance(identity, str):
        separation = analysis.get("separation")
        identity = separation.get("audio_sha256") if isinstance(separation, dict) else None
    if not isinstance(identity, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", identity):
        return None
    return identity.lower()


def _request_options(payload: dict, engine) -> tuple[dict, bool]:
    unknown = set(payload) - _ALLOWED_PAYLOAD
    if unknown:
        raise ValueError("V32 请求含未知字段：" + ", ".join(sorted(unknown)))

    raw_style = payload.get("style_preset")
    raw_preset = payload.get("preset")
    if raw_style is not None:
        if not isinstance(raw_style, str) or raw_style.strip().casefold() not in STYLE_PRESET_IDS:
            raise ValueError("style_preset 必须为 " + "、".join(STYLE_PRESET_IDS))
        preset_id = canonical_preset_id(raw_style)
        style_preset = preset_id
    elif raw_preset is not None:
        preset_id = canonical_preset_id(raw_preset)
        style_preset = preset_id if preset_id in STYLE_PRESET_IDS else DEFAULT_PRESET
    else:
        preset_id = DEFAULT_PRESET
        style_preset = DEFAULT_PRESET

    director_prompt = payload.get("director_prompt", "")
    if director_prompt is None:
        director_prompt = ""
    if not isinstance(director_prompt, str) or len(director_prompt) > 600:
        raise ValueError("director_prompt 必须为不超过 600 字的文本")
    director_prompt = director_prompt.strip()

    draw_count = payload.get("draw_count", 1)
    if type(draw_count) is not int or not 1 <= draw_count <= 4:
        raise ValueError("draw_count 必须为 1–4 的整数")

    variation_seed = payload.get("variation_seed")
    if variation_seed is not None and (type(variation_seed) is not int or variation_seed < 0):
        raise ValueError("variation_seed 必须为非负整数")

    timing_source = payload.get("timing_source", "local_timing")
    if timing_source in ("manual", "v32_auto"):
        timing_source = "local_timing"
    if timing_source not in ("local_timing", "v32_super"):
        raise ValueError("timing_source 必须为 local_timing 或 v32_super")

    cfg_scale = payload.get("cfg_scale")
    has_explicit_descriptors = bool(payload.get("descriptors"))
    default_cfg = 1.5 if has_explicit_descriptors else 1.0
    base = v32_preset_options(
        preset_id,
        keys=payload.get("keys", 7),
        model_variant=payload.get("model_variant"),
        difficulty=payload.get("difficulty"),
        cfg_scale=cfg_scale if cfg_scale is not None else default_cfg,
        hold_note_ratio=payload.get("hold_note_ratio"),
        torosu_density=payload.get("torosu_density"),
        torosu_keep_jacks=payload.get("torosu_keep_jacks"),
        torosu_ln_mode=payload.get("torosu_ln_mode"),
    )
    model_variant = payload.get("model_variant", base["model_variant"])
    generation_strategy = payload.get("generation_strategy", base["generation_strategy"])
    torosu_density = payload.get("torosu_density", base["torosu_density"])
    keys = payload.get("keys", base["keys"])
    keysets = payload.get("keysets")
    if keysets is not None:
        if (not isinstance(keysets, list) or not 1 <= len(keysets) <= 5
                or any(type(value) is not int or value not in range(6, 11) for value in keysets)
                or len(set(keysets)) != len(keysets)):
            raise ValueError("keysets 必须是 6–10K 内不重复的键数列表")
        keysets = sorted(keysets)
        if keys != keysets[0]:
            raise ValueError("兼容字段 keys 必须与最小键数 keysets[0] 一致")
    cfg_scale = payload.get("cfg_scale", base.get("cfg_scale", 1.0))
    torosu_keep_jacks = payload.get("torosu_keep_jacks", base["torosu_keep_jacks"])
    torosu_ln_mode = payload.get("torosu_ln_mode", base["torosu_ln_mode"])
    if not isinstance(model_variant, str):
        raise ValueError("模型版本无效")
    if not isinstance(generation_strategy, str):
        raise ValueError("生成策略无效")
    if keysets and len(keysets) > 1:
        if generation_strategy == "7k_to_torosu_10k":
            generation_strategy = "7k_to_torosu"
        elif generation_strategy == "native_10k":
            generation_strategy = "native"
    if not isinstance(torosu_density, str):
        raise ValueError("Torosu 密度无效")
    if "difficulty" in payload and payload["difficulty"] is None:
        difficulty = None
    else:
        difficulty = payload.get("difficulty", base["difficulty"])
    if "hold_note_ratio" in payload and payload["hold_note_ratio"] is None:
        hold_note_ratio = None
    else:
        hold_note_ratio = payload.get("hold_note_ratio", base["hold_note_ratio"])
    raw_descriptors = payload.get("descriptors") if "descriptors" in payload else None
    raw_neg_descriptors = payload.get("negative_descriptors") if "negative_descriptors" in payload else None
    negative_filters_enabled = payload.get("negative_filters_enabled", False)
    if type(negative_filters_enabled) is not bool:
        raise ValueError("negative_filters_enabled 必须为布尔值")
    musical_grid = payload.get("musical_grid", False)
    if type(musical_grid) is not bool:
        raise ValueError("musical_grid 必须为布尔值")
    v32_bpm_multiplier = payload.get("v32_bpm_multiplier", 1)
    if type(v32_bpm_multiplier) is not int or v32_bpm_multiplier not in (1, 2):
        raise ValueError("v32_bpm_multiplier 必须为 1 或 2")
    leak_radar = payload.get("leak_radar", False)
    if type(leak_radar) is not bool:
        raise ValueError("疑似漏音书签雷达选项必须为布尔值")
    vocal_boost_mode = payload.get("vocal_boost_mode", "demucs")
    if vocal_boost_mode not in ("off", "dsp", "demucs"):
        raise ValueError("人声凸显模式必须为 off、dsp 或 demucs")
    vocal_gap_fill = payload.get("vocal_gap_fill", True)
    if type(vocal_gap_fill) is not bool:
        raise ValueError("双路人声补洞选项必须为布尔值")
    ranked_polish_mode = payload.get("ranked_polish_mode", "balanced")
    if ranked_polish_mode not in ("off", "balanced", "release_focus"):
        raise ValueError("Ranked 放手精雕模式必须为 off、balanced 或 release_focus")
    pattern_composer_mode, ranked_polish_mode = resolve_pattern_composer_mode(payload)
    auto_kiai = payload.get("auto_kiai", True)
    if type(auto_kiai) is not bool:
        raise ValueError("自动 Kiai 选项必须为布尔值")
    timeshift_bias = payload.get("timeshift_bias", 0.4)
    timing_confirmed = payload.get("timing_confirmed", False)
    if type(timing_confirmed) is not bool:
        raise ValueError("Timing 确认选项必须为布尔值")

    requested_keys = keys
    if keysets and len(keysets) > 1 and generation_strategy == "7k_to_torosu":
        keys = 7
    options = engine.validate_options(
        model_variant=model_variant,
        generation_strategy=generation_strategy,
        torosu_density=torosu_density,
        difficulty=difficulty,
        cfg_scale=cfg_scale,
        hold_note_ratio=hold_note_ratio,
        device="auto",
        keys=keys,
        torosu_keep_jacks=torosu_keep_jacks,
        torosu_ln_mode=torosu_ln_mode,
        preset=preset_id,
        descriptors=raw_descriptors if "descriptors" in payload else base["descriptors"],
        negative_descriptors=raw_neg_descriptors if "negative_descriptors" in payload else base["negative_descriptors"],
        year=base["year"],
        negative_filters_enabled=negative_filters_enabled,
        timing_source="manual" if timing_source == "local_timing" else timing_source,
        timeshift_bias=timeshift_bias,
    )
    key_layout = (
        DEFAULT_KEY_LAYOUTS[7]
        if keysets and len(keysets) > 1 and generation_strategy == "7k_to_torosu"
        else payload.get("key_layout", DEFAULT_KEY_LAYOUTS[options["keys"]])
    )
    if (not isinstance(key_layout, str)
            or key_layout not in KEY_LAYOUT_PROFILES[options["keys"]]):
        raise ValueError(f"{options['keys']}K 键型无效")
    for field, low, high in (
        ("bpm", 10, 1000),
        ("offset", -600000, 600000),
        ("audio_shift_ms", -100, 100),
    ):
        if field not in payload or payload[field] is None:
            continue
        value = payload[field]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not low <= value <= high):
            raise ValueError(f"{field} 超出有效范围")
    if "division" in payload and payload["division"] is not None and (
            type(payload["division"]) is not int or payload["division"] not in DIVISIONS):
        raise ValueError("拍内细分必须为 3、4、6、8、12、16 或 48")
    options["key_layout"] = key_layout
    options["requested_keys"] = requested_keys
    options["keysets"] = keysets or [requested_keys]
    options["style_preset"] = style_preset
    options["director_prompt"] = director_prompt
    options["draw_count"] = draw_count
    options["variation_seed"] = variation_seed
    options["leak_radar"] = leak_radar
    options["timing_source"] = timing_source
    options["engine_timing_source"] = (
        "manual" if timing_source == "local_timing" else timing_source
    )
    options["vocal_boost_mode"] = vocal_boost_mode
    options["vocal_gap_fill"] = vocal_gap_fill
    options["ranked_polish_mode"] = ranked_polish_mode
    options["pattern_composer_mode"] = pattern_composer_mode
    options["auto_kiai"] = auto_kiai
    options["musical_grid"] = musical_grid
    options["v32_bpm_multiplier"] = v32_bpm_multiplier
    raw_arc = payload.get("section_arc_overrides")
    cleaned_arc = []
    if isinstance(raw_arc, list):
        for item in raw_arc[:32]:
            if not isinstance(item, dict):
                continue
            try:
                s_ms = int(round(float(item["start_ms"])))
                e_ms = int(round(float(item["end_ms"])))
                delta = max(-1.0, min(1.0, float(item.get("difficulty_delta", 0.0))))
                raw_ln = item.get("hold_note_ratio")
                ln = None if raw_ln is None else max(0.12, min(0.82, float(raw_ln)))
            except (KeyError, TypeError, ValueError):
                continue
            if e_ms > s_ms >= 0:
                cleaned_arc.append({
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "difficulty_delta": round(delta, 3),
                    "hold_note_ratio": round(ln, 3) if ln is not None else None,
                })
    options["section_arc_overrides"] = cleaned_arc or None
    return options, timing_confirmed
