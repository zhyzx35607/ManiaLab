"""Canonical ManiaLab 3.0 style directions shared by single and batch workflows."""
from __future__ import annotations

from copy import deepcopy

from .arrange_config import DEFAULT_KEY_LAYOUTS, TOROSU_PLAYSTYLES
from .v32_descriptors import build_v32_descriptors


DEFAULT_PRESET = "ai_auto"

STYLE_PRESET_IDS = (
    "ai_auto",
    "vocal_release",
    "tourney_release",
    "high_diff_release",
    "pop_narrative",
    "rhythm_percussive",
    "balanced",
)

_PRESET_REGISTRY = {
    "ai_auto": {
        "id": "ai_auto",
        "label": "AI 自适应自由发挥",
        "description": "不预设套路，交给 AI 根据歌曲情绪、BPM 与 5 轨结构自由编排",
        "mode": "audio",
        "settings": {
            "density": 7,
            "ln_ratio": 0.42,
            "phrase_ln": 0.55,
            "min_ln": 240,
            "max_held": 4,
            "chord_size": 4,
            "focus": "balanced",
            "layout_engine": "torosu",
            "torosu_keep_jacks": True,
            "torosu_density": "none",
            "torosu_ln_mode": "keep",
        },
        "v32": {
            "model_variant": "v32-mini",
            "generation_strategy": "7k_to_torosu",
            "difficulty": 5.5,
            "cfg_scale": 1.0,
            "hold_note_ratio": 0.42,
        },
        "torosu": {"density": "dense", "keep_jacks": True, "ln_mode": "keep"},
    },
    "vocal_release": {
        "id": "vocal_release",
        "label": "华语放手",
        "description": "强调人声长句延续、呼吸气口与舒展放手",
        "mode": "audio",
        "settings": {
            "density": 6,
            "ln_ratio": 0.58,
            "phrase_ln": 0.78,
            "min_ln": 300,
            "max_held": 4,
            "chord_size": 3,
            "focus": "pitched",
            "layout_engine": "torosu",
            "torosu_keep_jacks": True,
            "torosu_density": "none",
            "torosu_ln_mode": "keep",
        },
        "v32": {
            "model_variant": "v32-mini",
            "generation_strategy": "7k_to_torosu",
            "difficulty": 5.2,
            "cfg_scale": 1.0,
            "hold_note_ratio": 0.58,
        },
        "torosu": {"density": "dense", "keep_jacks": True, "ln_mode": "keep"},
    },
    "tourney_release": {
        "id": "tourney_release",
        "label": "赛图放手（2.0 长轨协调）",
        "description": "复用 2.0 赛图放手协调（v7）：忠实 V32 采音与句间断条，3.5–6 拍长轨锁指搭配 0.5–1 拍短条齐放门，6–10K 双手均衡",
        "mode": "audio",
        "settings": {
            "density": 6,
            "ln_ratio": 0.58,
            "phrase_ln": 0.80,
            "min_ln": 300,
            "max_held": 4,
            "chord_size": 3,
            "focus": "pitched",
            "layout_engine": "torosu",
            "torosu_keep_jacks": True,
            "torosu_density": "none",
            "torosu_ln_mode": "keep",
        },
        "v32": {
            "model_variant": "v32-mini",
            "generation_strategy": "7k_to_torosu",
            "difficulty": 5.0,
            "cfg_scale": 1.0,
            "hold_note_ratio": 0.58,
        },
        "torosu": {"density": "dense", "keep_jacks": True, "ln_mode": "keep"},
    },
    "high_diff_release": {
        "id": "high_diff_release",
        "label": "高难压放混条（7–10★）",
        "description": "专攻 6.8–10★ 高难压放混条：解锁 V32 高难原生骨架，叠加分段落厚多押、高 RoP 压放接力与局部高潮 1/8 爆发（少反键紧盾），rosu-pp 闭环逼近目标星数",
        "mode": "audio",
        "settings": {
            "density": 9,
            "ln_ratio": 0.62,
            "phrase_ln": 0.72,
            "min_ln": 180,
            "max_held": 5,
            "chord_size": 4,
            "focus": "balanced",
            "layout_engine": "torosu",
            "torosu_keep_jacks": True,
            "torosu_density": "none",
            "torosu_ln_mode": "keep",
        },
        "v32": {
            "model_variant": "v32",
            "generation_strategy": "7k_to_torosu",
            "difficulty": 9.5,
            "cfg_scale": 1.0,
            "hold_note_ratio": 0.62,
        },
        "torosu": {"density": "dense", "keep_jacks": True, "ln_mode": "keep"},
    },
    "pop_narrative": {
        "id": "pop_narrative",
        "label": "流行叙事",
        "description": "兼顾主歌克制铺垫与副歌情绪抬升，旋律与伴奏层次分明",
        "mode": "audio",
        "settings": {
            "density": 7,
            "ln_ratio": 0.36,
            "phrase_ln": 0.52,
            "min_ln": 240,
            "max_held": 4,
            "chord_size": 4,
            "focus": "balanced",
            "layout_engine": "torosu",
            "torosu_keep_jacks": True,
            "torosu_density": "none",
            "torosu_ln_mode": "keep",
        },
        "v32": {
            "model_variant": "v32-mini",
            "generation_strategy": "7k_to_torosu",
            "difficulty": 5.5,
            "cfg_scale": 1.0,
            "hold_note_ratio": 0.36,
        },
        "torosu": {"density": "dense", "keep_jacks": True, "ln_mode": "keep"},
    },
    "rhythm_percussive": {
        "id": "rhythm_percussive",
        "label": "节奏踩鼓",
        "description": "强化鼓点与打击瞬态反馈，适合高 BPM 快歌与强节奏曲目",
        "mode": "audio",
        "settings": {
            "density": 8,
            "ln_ratio": 0.16,
            "phrase_ln": 0.24,
            "min_ln": 180,
            "max_held": 3,
            "chord_size": 4,
            "focus": "transient",
            "layout_engine": "torosu",
            "torosu_keep_jacks": False,
            "torosu_density": "none",
            "torosu_ln_mode": "keep",
        },
        "v32": {
            "model_variant": "v32-mini",
            "generation_strategy": "7k_to_torosu",
            "difficulty": 5.8,
            "cfg_scale": 1.0,
            "hold_note_ratio": 0.16,
        },
        "torosu": {"density": "dense", "keep_jacks": False, "ln_mode": "keep"},
    },
    "balanced": {
        "id": "balanced",
        "label": "综合平衡",
        "description": "米面均衡，适应面广，适合盲盒混排或快速出谱",
        "mode": "audio",
        "settings": {
            "density": 7,
            "ln_ratio": 0.30,
            "phrase_ln": 0.45,
            "min_ln": 240,
            "max_held": 5,
            "chord_size": 4,
            "focus": "balanced",
            "layout_engine": "torosu",
            "torosu_keep_jacks": True,
            "torosu_density": "none",
            "torosu_ln_mode": "keep",
        },
        "v32": {
            "model_variant": "v32-mini",
            "generation_strategy": "7k_to_torosu",
            "difficulty": 5.5,
            "cfg_scale": 1.0,
            "hold_note_ratio": 0.30,
        },
        "torosu": {"density": "dense", "keep_jacks": True, "ln_mode": "keep"},
    },
}
PRESET_IDS = tuple(_PRESET_REGISTRY)

_ALIASES = {
    "hybrid_adaptive": "balanced",
    "ln_focus": "vocal_release",
    "rice_stream": "rhythm_percussive",
    "rice_jack": "rhythm_percussive",
    "onset": "rhythm_percussive",
    "onsets": "rhythm_percussive",
    "onset_only": "rhythm_percussive",
    "sustain": "vocal_release",
    "rhythm": "pop_narrative",
}


def canonical_preset_id(preset_id: str) -> str:
    """Resolve canonical 3.0 style preset IDs and compatible historical aliases."""
    if not isinstance(preset_id, str):
        raise ValueError("风格方向必须为文本")
    key = preset_id.strip().casefold().replace("-", "_")
    canonical = _ALIASES.get(key, key)
    if canonical not in _PRESET_REGISTRY:
        raise ValueError(f"未知风格方向：{preset_id}")
    return canonical


def get_preset(preset_id: str = DEFAULT_PRESET) -> dict:
    """Return a fresh registry record with key-layout playstyles attached."""
    requested = preset_id.strip().casefold().replace("-", "_") if isinstance(preset_id, str) else preset_id
    canonical = canonical_preset_id(preset_id)
    result = deepcopy(_PRESET_REGISTRY[canonical])
    result["requested_id"] = requested
    result["aliases"] = tuple(
        alias for alias, target in _ALIASES.items() if target == canonical
    )
    result["torosu"]["playstyle_by_layout"] = dict(TOROSU_PLAYSTYLES)
    return result


def legacy_generation_settings(
    preset_id: str = DEFAULT_PRESET,
    *,
    keys: int = 7,
    density: float | None = None,
) -> dict:
    """Translate a style preset into ``parameters()`` settings."""
    if type(keys) is not int or keys not in DEFAULT_KEY_LAYOUTS:
        raise ValueError("目标键数必须为 6–10")
    preset = get_preset(preset_id)
    settings = deepcopy(preset["settings"])
    settings["keys"] = keys
    settings["key_layout"] = DEFAULT_KEY_LAYOUTS[keys]
    settings["torosu_density"] = preset["torosu"]["density"]
    settings["torosu_keep_jacks"] = preset["torosu"]["keep_jacks"]
    settings["torosu_ln_mode"] = preset["torosu"]["ln_mode"]
    if density is not None:
        settings["density"] = density
    return settings


def v32_preset_options(
    preset_id: str = DEFAULT_PRESET,
    *,
    keys: int = 7,
    model_variant: str | None = None,
    difficulty: float | None = None,
    cfg_scale: float | None = None,
    hold_note_ratio: float | None = None,
    torosu_density: str | None = None,
    torosu_keep_jacks: bool | None = None,
    torosu_ln_mode: str | None = None,
) -> dict:
    """Translate a style preset into validated V32 generation defaults."""
    if type(keys) is not int or keys not in DEFAULT_KEY_LAYOUTS:
        raise ValueError("目标键数必须为 6–10")
    preset = get_preset(preset_id)
    defaults = preset["v32"]
    torosu = preset["torosu"]
    resolved_ln_mode = torosu_ln_mode if torosu_ln_mode is not None else torosu["ln_mode"]
    descriptor_options = build_v32_descriptors(
        "auto",
        preset=preset["id"],
        torosu_ln_mode=resolved_ln_mode,
        symmetrical=False,
        positive_descriptors=None,
        negative_filters_enabled=False,
    )
    return {
        "preset": preset["id"],
        "keys": keys,
        "model_variant": model_variant if model_variant is not None else defaults["model_variant"],
        "generation_strategy": defaults["generation_strategy"],
        "difficulty": difficulty if difficulty is not None else defaults["difficulty"],
        "cfg_scale": cfg_scale if cfg_scale is not None else defaults["cfg_scale"],
        "hold_note_ratio": hold_note_ratio if hold_note_ratio is not None else defaults["hold_note_ratio"],
        "torosu_density": torosu_density if torosu_density is not None else torosu["density"],
        "torosu_keep_jacks": torosu_keep_jacks if torosu_keep_jacks is not None else torosu["keep_jacks"],
        "torosu_ln_mode": resolved_ln_mode,
        **descriptor_options,
    }
