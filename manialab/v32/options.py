"""Request validation, payload normalization, and local LoRA discovery for V32."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

from ..arrange_config import DEFAULT_KEY_LAYOUTS, KEY_LAYOUT_PROFILES
from ..mania_schema import resolve_pattern_composer_mode
from ..v32_mappers import resolve_v32_mapper_style


DIVISIONS = (3, 4, 6, 8, 12, 16, 48)
TIMING_FIELDS = ("bpm", "offset", "division", "audio_shift_ms")
_ALLOWED_PAYLOAD = {
    "preset",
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
    "mania_column_temperature",
    "key_style",
    "mapper_style",
    "mapper_id",
    "positive_descriptors",
    "negative_filters_enabled",
    "force_lora_descriptors",
    "timeshift_bias",
    "vocal_boost_mode",
    "vocal_gap_fill",
    "ranked_polish_mode",
    "pattern_composer_mode",
    "auto_kiai",
    "symmetrical",
    "star_lock_enabled",
    "paragraph_guard_enabled",
    "lora_path",
    "anti_capsule_mode",
    "motif_mode",
    "leak_radar",
    "timing_confirmed",
    "timing_source",
    "metadata",
}


def _analysis_audio_sha256(analysis: dict) -> str | None:
    identity = analysis.get("audio_sha256")
    if not isinstance(identity, str):
        separation = analysis.get("separation")
        identity = separation.get("audio_sha256") if isinstance(separation, dict) else None
    if not isinstance(identity, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", identity):
        return None
    return identity.lower()


def _read_lora_base_model(lora_path: str | Path | None) -> str | None:
    if not lora_path:
        return None
    manifest_path = Path(lora_path).expanduser().resolve() / "lora-manifest.json"
    if not manifest_path.is_file():
        raise ValueError("所选 LoRA 缺少 lora-manifest.json，无法验证训练底座；请重新导出适配器")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("LoRA 底座清单无法读取，请重新选择有效 LoRA") from error
    base_model = manifest.get("base_model") if isinstance(manifest, dict) else None
    base_variant = base_model.get("variant") if isinstance(base_model, dict) else None
    if base_variant not in ("v32", "v32-mini"):
        raise ValueError("LoRA 清单未声明有效的 base_model.variant（v32 或 v32-mini）")
    return base_variant


def _validate_lora_base_model(lora_path: str | Path | None, model_variant: str) -> None:
    base_variant = _read_lora_base_model(lora_path)
    if base_variant and base_variant != model_variant:
        raise ValueError(
            f"所选 LoRA 使用 {base_variant} 底座，但当前引擎为 {model_variant}；"
            "请切换到匹配的 V32 引擎或选择对应 LoRA"
        )


def _request_options(payload: dict, engine) -> tuple[dict, bool]:
    unknown = set(payload) - _ALLOWED_PAYLOAD
    if unknown:
        raise ValueError("V32 请求含未知字段：" + ", ".join(sorted(unknown)))

    from ..presets import v32_preset_options
    from ..v32_descriptors import build_v32_descriptors

    preset_id = payload.get("preset")
    key_style = payload.get("key_style", "auto")
    symmetrical = payload.get("symmetrical", False)
    positive_descriptors = payload.get("positive_descriptors")
    negative_filters_enabled = payload.get("negative_filters_enabled", False)
    force_lora_descriptors = payload.get("force_lora_descriptors", False)
    timing_source = payload.get("timing_source", "local_timing")
    if timing_source in ("manual", "v32_auto"):
        timing_source = "local_timing"
    if timing_source not in ("local_timing", "v32_super"):
        raise ValueError("timing_source 必须为 local_timing 或 v32_super")
    if type(symmetrical) is not bool:
        raise ValueError("V32 对称键型选项必须为布尔值")
    if type(negative_filters_enabled) is not bool:
        raise ValueError("V32 负向排雷选项必须为布尔值")
    if type(force_lora_descriptors) is not bool:
        raise ValueError("LoRA 标签覆盖选项必须为布尔值")
    if positive_descriptors is not None and not isinstance(positive_descriptors, list):
        raise ValueError("V32 正向 descriptor 必须为列表")
    resolved_mapper = resolve_v32_mapper_style(
        payload.get("mapper_style"),
        payload.get("mapper_id"),
    )
    cfg_scale = payload.get("cfg_scale")
    if cfg_scale is None:
        if resolved_mapper["mapper_id"] is not None:
            cfg_scale = resolved_mapper["recommended_cfg"] or 1.3
        else:
            cfg_scale = 1.0 if key_style == "auto" else 1.5
    if preset_id is not None:
        base = v32_preset_options(
            preset_id,
            keys=payload.get("keys", 10),
            model_variant=payload.get("model_variant"),
            difficulty=payload.get("difficulty"),
            cfg_scale=cfg_scale,
            hold_note_ratio=payload.get("hold_note_ratio"),
            mania_column_temperature=payload.get("mania_column_temperature"),
            torosu_density=payload.get("torosu_density"),
            torosu_keep_jacks=payload.get("torosu_keep_jacks"),
            torosu_ln_mode=payload.get("torosu_ln_mode"),
            key_style=key_style,
            symmetrical=symmetrical,
            positive_descriptors=positive_descriptors,
            negative_filters_enabled=negative_filters_enabled,
        )
        preset_id = base["preset"]
    else:
        descriptor_options = build_v32_descriptors(
            key_style,
            preset="hybrid_adaptive",
            torosu_ln_mode=payload.get("torosu_ln_mode", "keep"),
            symmetrical=symmetrical,
            positive_descriptors=positive_descriptors,
            negative_filters_enabled=negative_filters_enabled,
        )
        base = {
            "model_variant": "v32-mini",
            "generation_strategy": "7k_to_torosu_10k",
            "difficulty": 5.5,
            "cfg_scale": cfg_scale,
            "hold_note_ratio": 0.55,
            "mania_column_temperature": 1.0,
            "keys": 10,
            "torosu_density": "dense",
            "torosu_keep_jacks": True,
            "torosu_ln_mode": "keep",
            "preset": None,
            **descriptor_options,
        }
    model_variant = payload.get("model_variant", base["model_variant"])
    generation_strategy = payload.get(
        "generation_strategy", base["generation_strategy"],
    )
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
    cfg_scale = payload.get("cfg_scale", base.get("cfg_scale", cfg_scale))
    torosu_keep_jacks = payload.get(
        "torosu_keep_jacks", base["torosu_keep_jacks"],
    )
    torosu_ln_mode = payload.get(
        "torosu_ln_mode", base["torosu_ln_mode"],
    )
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
    difficulty = payload.get("difficulty", base["difficulty"])
    hold_note_ratio = payload.get("hold_note_ratio", base["hold_note_ratio"])
    mania_column_temperature = payload.get(
        "mania_column_temperature", base["mania_column_temperature"],
    )
    lora_path = payload.get("lora_path")
    if lora_path is not None and not isinstance(lora_path, str):
        raise ValueError("LoRA 路径必须为文本")
    if lora_path is not None:
        lora_path = lora_path.strip() or None
    anti_capsule_mode = payload.get("anti_capsule_mode", "off")
    if anti_capsule_mode not in ("off", "moderate", "strong"):
        raise ValueError("减胶囊档位必须为 off、moderate 或 strong")
    motif_mode = payload.get("motif_mode", "off")
    if motif_mode not in ("off", "mirror", "repeat"):
        raise ValueError("乐段记忆点模式必须为 off、mirror 或 repeat")
    leak_radar = payload.get("leak_radar", False)
    if type(leak_radar) is not bool:
        raise ValueError("疑似漏音书签雷达选项必须为布尔值")
    star_lock_enabled = payload.get("star_lock_enabled", False)
    if type(star_lock_enabled) is not bool:
        raise ValueError("V32 自动锁星选项必须为布尔值")
    paragraph_guard_enabled = payload.get("paragraph_guard_enabled", False)
    if type(paragraph_guard_enabled) is not bool:
        raise ValueError("V32 段落护栏选项必须为布尔值")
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
    _validate_lora_base_model(lora_path, model_variant)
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
        mania_column_temperature=mania_column_temperature,
        lora_path=lora_path,
        device="auto",
        keys=keys,
        torosu_keep_jacks=torosu_keep_jacks,
        torosu_ln_mode=torosu_ln_mode,
        preset=preset_id,
        descriptors=base["descriptors"],
        negative_descriptors=base["negative_descriptors"],
        year=base["year"],
        key_style=base["key_style"],
        symmetrical=symmetrical,
        force_lora_descriptors=force_lora_descriptors,
        timing_source="manual" if timing_source == "local_timing" else timing_source,
        timeshift_bias=timeshift_bias,
        mapper_style=resolved_mapper["mapper_style"],
        mapper_id=resolved_mapper["mapper_id"],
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
        if field not in payload:
            continue
        value = payload[field]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not low <= value <= high):
            raise ValueError(f"{field} 超出有效范围")
    if "division" in payload and (
            type(payload["division"]) is not int or payload["division"] not in DIVISIONS):
        raise ValueError("拍内细分必须为 3、4、6、8、12、16 或 48")
    options["key_layout"] = key_layout
    options["requested_keys"] = requested_keys
    options["keysets"] = keysets or [requested_keys]
    options["anti_capsule_mode"] = anti_capsule_mode
    options["negative_filters_enabled"] = negative_filters_enabled
    options["motif_mode"] = motif_mode
    options["leak_radar"] = leak_radar
    options["star_lock_enabled"] = star_lock_enabled
    options["paragraph_guard_enabled"] = paragraph_guard_enabled
    options["timing_source"] = timing_source
    options["engine_timing_source"] = (
        "manual" if timing_source == "local_timing" else timing_source
    )
    options["symmetrical"] = symmetrical
    options["vocal_boost_mode"] = vocal_boost_mode
    options["vocal_gap_fill"] = vocal_gap_fill
    options["ranked_polish_mode"] = ranked_polish_mode
    options["pattern_composer_mode"] = pattern_composer_mode
    options["auto_kiai"] = auto_kiai
    options["mapper_style"] = resolved_mapper["mapper_style"]
    options["mapper_id"] = resolved_mapper["mapper_id"]
    return options, timing_confirmed


def scan_local_loras(resources: str | Path) -> list[dict]:
    """List valid bundled or user-added LoRAs without following directory links."""
    def is_link(path: Path) -> bool:
        junction_check = getattr(path, "is_junction", None)
        return path.is_symlink() or bool(junction_check and junction_check())

    resource_root = Path(resources).resolve()
    roots = []
    from .. import v32_routes
    is_frozen = bool(getattr(v32_routes.sys, "frozen", False))
    if is_frozen:
        # The sibling directory is writable and lets users add adapters after
        # unpacking. It wins over a packaged adapter with the same folder name.
        roots.append(resource_root.parent / "assets" / "lora")
    roots.append(resource_root / "assets" / "lora")
    rows = []
    seen_ids = set()
    for root in roots:
        if not root.is_dir() or is_link(root):
            continue
        root = root.resolve()
        for directory in sorted(root.iterdir(), key=lambda item: item.name.casefold()):
            if (not directory.is_dir()
                    or is_link(directory)
                    or not directory.resolve().is_relative_to(root)):
                continue
            adapter_id = directory.name.casefold()
            if adapter_id in seen_ids:
                continue
            config = directory / "adapter_config.json"
            weights = directory / "adapter_model.safetensors"
            if (is_link(config) or is_link(weights)
                    or not config.is_file() or not weights.is_file()):
                continue
            try:
                if weights.stat().st_size <= 0:
                    continue
                config_data = json.loads(config.read_text(encoding="utf-8"))
                if not isinstance(config_data, dict):
                    continue
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
            manifest_path = directory / "lora-manifest.json"
            manifest = {}
            if manifest_path.is_file() and not is_link(manifest_path):
                try:
                    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if isinstance(raw_manifest, dict):
                        manifest = raw_manifest
                except (OSError, UnicodeError, json.JSONDecodeError):
                    pass
            model = manifest.get("base_model")
            variant = model.get("variant") if isinstance(model, dict) else None
            rows.append({
                "id": directory.name,
                "label": str(manifest.get("name") or directory.name),
                "path": str(directory.resolve()),
                "base_model": variant if isinstance(variant, str) else None,
                "location": "portable" if root == roots[0].resolve() and is_frozen else "bundle",
            })
            seen_ids.add(adapter_id)
    return rows
