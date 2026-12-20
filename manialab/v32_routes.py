"""HTTP route for cancellable Mapperatorinator V32 candidates."""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
from dataclasses import replace
from functools import partial
import math
from pathlib import Path
import re
import shutil
import tempfile
import time
import json
import sys
import uuid

import numpy as np
from flask import jsonify, request

from .arrange import assign_lanes, layout_metrics, parameters
from .arrange_config import (
    DEFAULT_KEY_LAYOUTS,
    KEY_LAYOUT_PROFILES,
    TOROSU_PLAYSTYLES,
)
from .audio_io import decode
from .audio_cache import sha256_file
from .chart_workspace import audio_work
from .candidate_identity import new_candidate_id
from .domain import (
    Note,
    export_osu,
    parse_osu,
    upstream_events,
    validate,
)
from .ln_patterns import analyze_ln_patterns
from .review import review_chart
from .stems import PROFILES
from .timing import grid_report
from .task_errors import UserVisibleTaskError
from .v32_charts import (
    _format_sections,
    _set_field,
    sections,
    sanitize_zero_length_model_holds,
    snap_chart_to_grid,
    clean_snapped_model_collisions,
    trim_air_ln_tails,
    enforce_minimum_ln_gap,
)
from .v32_timing import clock_from_timing_points
from .separation import Separator
from .torosu_bridge import analyze_osu_text, convert_osu_text, ln_shape_osu_text
from .v32_vocal_boost import prepare_vocal_boost, write_vocal_gap_feed
from .v32_vocal_fusion import (
    detect_abnormal_dropouts,
    merge_vocal_gap_fill,
    splice_inpainted_segment,
)
from .v32_structure_arc import analyze_structure_arc, add_kiai_timing_points
from .v32_mappers import resolve_v32_mapper_style
from .v32_phrase_composer import (
    compose_ranked_phrases,
    count_unresolved_release_collisions,
    measure_release_metrics,
    repair_release_handovers,
)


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


def detect_leak_radar_bookmarks(
    samples: np.ndarray,
    sample_rate: int,
    notes,
    *,
    minimum_gap_ms: int = 350,
) -> dict:
    """Find sustained elevated audio energy inside long chart gaps."""
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.ndim != 1 or sample_rate <= 0 or not np.isfinite(audio).all():
        raise ValueError("漏音雷达音频输入无效")
    if type(minimum_gap_ms) is not int or minimum_gap_ms < 350:
        raise ValueError("漏音雷达空白区间不得短于 350ms")
    window = max(1, round(sample_rate * 0.05))
    hop = max(1, round(sample_rate * 0.025))
    if not len(audio):
        return {"bookmarks": [], "threshold_rms": 0.0, "examined_gaps": 0}
    starts = np.arange(0, len(audio), hop, dtype=np.int64)
    ends = np.minimum(len(audio), starts + window)
    prefix = np.concatenate(([0.0], np.cumsum(np.square(audio, dtype=np.float64))))
    envelope = np.sqrt(
        np.maximum(0.0, (prefix[ends] - prefix[starts]) / np.maximum(1, ends - starts))
    )
    peak = float(np.percentile(envelope, 95)) if len(envelope) else 0.0
    threshold = max(1e-5, peak * 0.28)
    end_ms = round(len(audio) * 1000 / sample_rate)
    boundaries = sorted(
        (max(0, int(note.start)), min(end_ms, int(note.end)))
        for note in notes
        if 0 <= int(note.start) < end_ms
    )
    merged = []
    for start, end in boundaries:
        if merged and start <= merged[-1][1] + 30:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    gaps = []
    cursor = 0
    for start, end in merged:
        if start - cursor >= minimum_gap_ms:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if end_ms - cursor >= minimum_gap_ms:
        gaps.append((cursor, end_ms))

    bookmarks = []
    for gap_start, gap_end in gaps:
        first = max(0, int(np.searchsorted(starts, round(gap_start * sample_rate / 1000), side="left")))
        last = min(len(starts), int(np.searchsorted(starts, round(gap_end * sample_rate / 1000), side="left")))
        active = envelope[first:last] >= threshold
        if not active.any():
            continue
        indices = np.flatnonzero(active)
        run_start = indices[0]
        prior = indices[0]
        runs = []
        for index in indices[1:]:
            if index != prior + 1:
                runs.append((run_start, prior))
                run_start = index
            prior = index
        runs.append((run_start, prior))
        for left, right in runs:
            first_sample = first + int(left)
            last_sample = first + int(right)
            active_start = max(gap_start, round(starts[first_sample] * 1000 / sample_rate))
            active_end = min(gap_end, round(ends[last_sample] * 1000 / sample_rate))
            if active_end - active_start >= minimum_gap_ms:
                point = (active_start + active_end) // 2
                if not bookmarks or point - bookmarks[-1] >= 500:
                    bookmarks.append(point)
    return {
        "bookmarks": bookmarks,
        "threshold_rms": threshold,
        "examined_gaps": len(gaps),
    }


def _request_options(payload: dict, engine) -> tuple[dict, bool]:
    unknown = set(payload) - _ALLOWED_PAYLOAD
    if unknown:
        raise ValueError("V32 请求含未知字段：" + ", ".join(sorted(unknown)))

    from .presets import v32_preset_options
    from .v32_descriptors import build_v32_descriptors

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
    pattern_composer_mode = payload.get("pattern_composer_mode")
    composer_legacy_modes = {
        "off": "v32_raw",
        "balanced": "ranked_composer",
        "release_focus": "release_composer",
    }
    if pattern_composer_mode is None:
        pattern_composer_mode = composer_legacy_modes[ranked_polish_mode]
    if pattern_composer_mode not in (
        "ranked_composer",
        "release_composer",
        "sculptural_composer",
        "sculptural_legato",
        "sculptural_peak",
        "tourney_release",
        "v32_raw",
    ):
        raise ValueError(
            "pattern_composer_mode 必须为 ranked_composer、release_composer、sculptural_composer、sculptural_legato、sculptural_peak、tourney_release 或 v32_raw"
        )
    composer_reverse = {
        "v32_raw": "off",
        "ranked_composer": "balanced",
        "release_composer": "release_focus",
        "sculptural_composer": "release_focus",
        "sculptural_legato": "release_focus",
        "sculptural_peak": "balanced",
        "tourney_release": "release_focus",
    }
    ranked_polish_mode = composer_reverse[pattern_composer_mode]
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
                or not np.isfinite(value) or not low <= value <= high):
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


def _separation_energy(separator, audio_path, work_path, source_sha256, progress, cancelled):
    if not separator.status().get("available"):
        raise ValueError("V32 的分轨 LN 校验需要可用的六声部分离组件")
    Path(work_path).mkdir(parents=True, exist_ok=True)
    stem_directory, report = separator.separate(
        audio_path,
        work_path,
        progress=progress,
        cancelled=cancelled,
        include_beats=False,
    )
    if report.get("audio_sha256") != source_sha256:
        raise ValueError("六声部分离结果与当前输入音频身份不一致")
    voices = PROFILES["six"]["voices"]
    arrays = []
    for voice in voices:
        path = Path(stem_directory) / f"{voice}.npy"
        if not path.is_file():
            raise ValueError(f"六声部分离结果缺少 {voice} 声部")
        samples = np.load(path, allow_pickle=False)
        if samples.ndim != 1 or not np.isfinite(samples).all():
            raise ValueError(f"{voice} 声部能量数据无效")
        arrays.append(samples.astype(np.float32, copy=False))
    length = min(map(len, arrays), default=0)
    if length <= 0:
        raise ValueError("六声部分离没有有效采样")
    energy = np.zeros(length, dtype=np.float32)
    for samples in arrays:
        energy += np.square(samples[:length], dtype=np.float32)
    np.sqrt(energy, out=energy)
    return energy, report


def _mixed_audio_rms(samples: np.ndarray, *, sample_rate: int = 22050) -> np.ndarray:
    """Build a bounded acoustic envelope for lightweight portable profiles."""
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError("混音 RMS 输入无效")
    window = max(1, round(sample_rate * 0.04))
    padded_length = ((audio.size + window - 1) // window) * window
    padded = np.pad(audio, (0, padded_length - audio.size))
    frames = padded.reshape(-1, window)
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float32), axis=1))
    return np.repeat(rms, window)[:audio.size].astype(np.float32, copy=False)


def scan_local_loras(resources: str | Path) -> list[dict]:
    """List valid bundled or user-added LoRAs without following directory links."""
    def is_link(path: Path) -> bool:
        junction_check = getattr(path, "is_junction", None)
        return path.is_symlink() or bool(junction_check and junction_check())

    resource_root = Path(resources).resolve()
    roots = []
    if getattr(sys, "frozen", False):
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
                "location": "portable" if root == roots[0].resolve() and getattr(sys, "frozen", False) else "bundle",
            })
            seen_ids.add(adapter_id)
    return rows


def _repair_native_collisions(
    osu_text: str,
    keys: int,
    *,
    key_layout: str | None = None,
    force_reassign: bool = False,
    cancelled=lambda: False,
) -> tuple[str, dict]:
    if cancelled():
        raise InterruptedError("已取消，原有候选已保留")
    parsed = parse_osu(osu_text)
    before = validate(parsed["notes"], keys)
    if before["valid"] and not force_reassign:
        return osu_text, {
            "reassigned": False,
            "objects_before": len(parsed["notes"]),
            "objects_after": len(parsed["notes"]),
            "issues_before": [],
        }
    source_objects = Counter(
        tuple(field.strip() for field in note.raw.split(",")[1:])
        for note in parsed["notes"]
    )
    notes = assign_lanes(
        parsed["notes"],
        {
            "keys": keys,
            "key_layout": key_layout or DEFAULT_KEY_LAYOUTS[keys],
            "layout_engine": "beam",
        },
        timing_points=parsed["timing"],
        cancelled=cancelled,
    )
    if cancelled():
        raise InterruptedError("已取消，原有候选已保留")
    output = export_osu(
        notes,
        keys,
        None,
        original=osu_text,
        version=parsed["metadata"].get("Version", "V32 native"),
    )
    result = parse_osu(output)
    after = validate(result["notes"], keys)
    output_objects = Counter(
        tuple(field.strip() for field in note.raw.split(",")[1:])
        for note in result["notes"]
    )
    if not after["valid"] or output_objects != source_objects:
        raise ValueError(
            "native 冲突重排未保留全部物件字段："
            + (after["issues"][0] if after["issues"] else "物件数量/字段发生变化")
        )
    return output, {
        "reassigned": True,
        "objects_before": len(parsed["notes"]),
        "objects_after": len(result["notes"]),
        "issues_before": before["issues"],
        "issues_after": after["issues"],
    }


def _postprocess_generated_notes(
    notes,
    *,
    options: dict,
    audio: np.ndarray,
    sample_rate: int,
    bpm: float,
    offset_ms: float,
    keycount: int,
    cancelled,
) -> tuple[list, dict]:
    if cancelled():
        raise InterruptedError("已取消，原有候选已保留")
    from .v32_motifs import apply_motifs

    if options["pattern_composer_mode"] == "v32_raw":
        motif_notes = list(notes)
        motif_report = {"mode": "off", "reason": "raw_composer_mode"}
    else:
        motif_notes, motif_report = apply_motifs(
            notes,
            audio=audio,
            sample_rate=sample_rate,
            bpm=bpm,
            offset_ms=offset_ms,
            keycount=keycount,
            mode=options["motif_mode"],
        )
    if cancelled():
        raise InterruptedError("已取消，原有候选已保留")
    from .anti_capsule import reduce_capsules

    final_notes, capsule_report = reduce_capsules(
        motif_notes,
        keycount,
        mode=options["anti_capsule_mode"],
    )
    if len(final_notes) != len(notes):
        raise ValueError("V32 后处理改变了物件数量，候选未保存")
    for original, changed in zip(notes, final_notes):
        if (original.start, original.end) != (changed.start, changed.end):
            raise ValueError("V32 后处理改变了起音或长条长度，候选未保存")
    if not validate(final_notes, keycount)["valid"]:
        raise ValueError("V32 后处理产生轨道冲突，候选未保存")
    return final_notes, {
        "motif": motif_report,
        "anti_capsule": capsule_report,
    }


def _apply_structure_motif_links(
    notes,
    *,
    structure_arc: dict,
    audio: np.ndarray,
    sample_rate: int,
    bpm: float,
    offset_ms: float,
    keycount: int,
    options: dict,
) -> tuple[list, dict]:
    links = structure_arc.get("motif_links", [])
    report = {
        "enabled": bool(options.get("auto_kiai")),
        "structure_links": len(links),
        "reused_notes": 0,
        "reason": None,
    }
    if options.get("pattern_composer_mode") == "v32_raw":
        report["reason"] = "raw_composer_mode"
        return list(notes), report
    if not links:
        report["reason"] = "no_high_confidence_repeat_sections"
        return list(notes), report
    if options.get("motif_mode") != "off":
        report["reason"] = "explicit_motif_mode_already_applied"
        return list(notes), report
    if not options.get("auto_kiai") and not any(
        isinstance(link, dict) and link.get("detection_method") == "chroma_ssm"
        for link in links
    ):
        report["reason"] = "automatic_structure_disabled"
        return list(notes), report

    from .v32_motifs import apply_motifs

    before = list(notes)
    result, motif_report = apply_motifs(
        before,
        audio=audio,
        sample_rate=sample_rate,
        bpm=bpm,
        offset_ms=offset_ms,
        keycount=keycount,
        mode="mirror",
    )
    if (len(result) != len(before)
            or any((old.start, old.end) != (new.start, new.end)
                   for old, new in zip(before, result))
            or not validate(result, keycount)["valid"]):
        raise ValueError("Ranked 副歌形状复用违反保时、保数或轨道冲突护栏")
    report.update({
        "reason": "applied" if motif_report.get("reused_notes") else "no_safe_shape_match",
        "motif_mode": "mirror",
        "motif_report": motif_report,
        "reused_notes": motif_report.get("reused_notes", 0),
    })
    return result, report


def _surgical_release_handover(notes, *, options, tempo, timing_points, keycount):
    if options["pattern_composer_mode"] == "v32_raw":
        return list(notes), {
            "enabled": False,
            "reason": "raw_composer_mode",
            "lane_handover_repairs": 0,
            "release_alignments": 0,
        }
    return repair_release_handovers(
        notes, keys=keycount, bpm=tempo["bpm"], offset_ms=tempo["offset"],
        timing_points=timing_points, division=tempo["division"],
        preserve_fln=options["torosu_ln_mode"] == "fln",
        anti_capsule_mode=options["anti_capsule_mode"],
    )


def _run_sculptural_rearrange_with_fallback(
    notes,
    *,
    target_keys: int,
    model_keys: int,
    options: dict,
    tempo: dict,
    timing_points: list[str],
    structure_report: dict,
    analysis: dict | None,
) -> tuple[list, dict, dict]:
    """Run pure-V32 sculptural rearrangement plus mandatory surgical release handover fallback."""
    from .sculptural_composer import rearrange_v32_notes_sculptural

    rearrange_style = (
        "tourney_release"
        if options["pattern_composer_mode"] == "tourney_release"
        else (
            "legato_release"
            if options["pattern_composer_mode"] == "sculptural_legato"
            else "ranked_peak"
        )
    )
    rearranged, sculpt_report = rearrange_v32_notes_sculptural(
        notes,
        keys=target_keys,
        model_keys=model_keys,
        bpm=tempo["bpm"],
        offset_ms=tempo["offset"],
        division=tempo["division"],
        style=rearrange_style,
        timing_points=timing_points,
        structure_report=structure_report,
        preserve_fln=options["torosu_ln_mode"] == "fln",
        target_ln_ratio=options["hold_note_ratio"],
        analysis=analysis,
        audio_shift_ms=tempo["audio_shift_ms"],
        mapper_style=options["mapper_style"],
    )
    rearranged, handover_fallback = _surgical_release_handover(
        rearranged,
        keycount=target_keys,
        options=options,
        tempo=tempo,
        timing_points=timing_points,
    )
    rearranged, overlap_fallback = _resolve_lane_overlaps_on_grid(
        rearranged,
        keycount=target_keys,
        tempo=tempo,
        timing_points=timing_points,
    )
    merged_handover = dict(sculpt_report.get("release_handover", {}))
    merged_handover["lane_handover_repairs"] = (
        merged_handover.get("lane_handover_repairs", 0)
        + handover_fallback.get("lane_handover_repairs", 0)
    )
    merged_handover["timing_handover_repairs"] = (
        merged_handover.get("timing_handover_repairs", 0)
        + handover_fallback.get("timing_handover_repairs", 0)
    )
    merged_handover["unresolved_ln_collisions"] = handover_fallback.get(
        "unresolved_ln_collisions", 0,
    )
    merged_handover["surgical_fallback_applied"] = True
    if overlap_fallback.get("applied"):
        merged_handover["fallback_overlap_cleanup"] = overlap_fallback
    sculpt_report["release_handover"] = merged_handover
    sculpt_validation = validate(rearranged, target_keys)
    if not sculpt_validation["valid"]:
        raise ValueError(
            "V32 构型重排后的放手兜底未能消除轨道冲突："
            + sculpt_validation["issues"][0]
        )
    repair = {
        "reassigned": True,
        "objects_before": len(notes),
        "objects_after": len(rearranged),
        "sculptural_rearrange": True,
    }
    return rearranged, sculpt_report, repair


def _compose_ranked_phrase_chart(
    notes,
    *,
    options: dict,
    tempo: dict,
    timing_points: list[str],
    keycount: int,
    stems: dict,
    sample_rate: int,
    structure_report: dict,
) -> tuple[list, dict]:
    composed, report = compose_ranked_phrases(
        notes,
        keys=keycount,
        bpm=tempo["bpm"],
        offset_ms=tempo["offset"],
        division=tempo["division"],
        mode=options["pattern_composer_mode"],
        stems=stems,
        sample_rate=sample_rate,
        timing_points=timing_points,
        structure_report=structure_report,
        preserve_fln=(options["torosu_ln_mode"] == "fln"
                      or options["pattern_composer_mode"] == "v32_raw"),
        anti_capsule_mode=options["anti_capsule_mode"],
    )
    from .anti_capsule import reduce_capsules

    composed, capsule_report = reduce_capsules(
        composed, keycount, mode=options["anti_capsule_mode"],
    )
    composed, handover_report = _surgical_release_handover(
        composed, options=options, tempo=tempo,
        timing_points=timing_points, keycount=keycount,
    )
    _unchanged, final_capsule_audit = reduce_capsules(composed, keycount, mode="off")
    validation = validate(composed, keycount)
    if not validation["valid"]:
        raise ValueError("Ranked 乐句编排产生轨道冲突：" + validation["issues"][0])
    report["anti_capsule"] = capsule_report
    report["post_capsule_handover"] = handover_report
    report["final_anti_capsule"] = capsule_report
    report["final_capsule_audit"] = final_capsule_audit
    initial_handover = report.get("release_handover", {})
    report["final_handover"] = {
        "lane_handover_repairs": (
            initial_handover.get("lane_handover_repairs", 0)
            + handover_report.get("lane_handover_repairs", 0)
        ),
        "timing_handover_repairs": (
            initial_handover.get("timing_handover_repairs", 0)
            + handover_report.get("timing_handover_repairs", 0)
        ),
        "timing_handover_details": (
            initial_handover.get("timing_handover_details", [])
            + handover_report.get("timing_handover_details", [])
        ),
        "shortened_lns": (
            initial_handover.get("shortened_lns", 0)
            + handover_report.get("shortened_lns", 0)
        ),
        "release_alignments": (
            initial_handover.get("release_alignments", 0)
            + handover_report.get("release_alignments", 0)
        ),
        "unresolved_ln_collisions": handover_report.get(
            "unresolved_ln_collisions",
            initial_handover.get("unresolved_ln_collisions", 0),
        ),
        "surgical_health": handover_report.get(
            "surgical_health", initial_handover.get("surgical_health", {}),
        ),
    }
    report["final_validation"] = {
        "valid": validation["valid"],
        "same_lane_overlaps": validation["issue_count"],
        "objects": validation["notes"],
        "ln": validation["ln"],
    }
    return composed, report


def _dynamic_v32_sections(
    structure_arc: dict,
    *,
    duration_ms: int,
    difficulty: float,
    hold_note_ratio: float,
    pattern_composer_mode: str,
    descriptors,
    lora_active: bool,
    force_lora_descriptors: bool,
    year: int | None = None,
) -> list[dict]:
    """Turn detected texture arcs into conservative, neural section conditions."""
    if pattern_composer_mode not in (
        "ranked_composer",
        "release_composer",
        "sculptural_composer",
        "sculptural_legato",
        "sculptural_peak",
        "tourney_release",
    ):
        return []
    rows = structure_arc.get("segments", []) if isinstance(structure_arc, dict) else []
    normalized = []
    for row in rows:
        try:
            start = max(0, min(duration_ms, round(float(row["start_ms"]))))
            end = max(0, min(duration_ms, round(float(row["end_ms"]))))
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start:
            continue
        role = row.get("role")
        if role not in ("intro", "interlude", "outro", "verse", "pre_chorus", "chorus"):
            role = "verse"
        raw_delta = row.get("target_difficulty_delta")
        has_delta = (
            isinstance(raw_delta, (int, float))
            and not isinstance(raw_delta, bool)
            and math.isfinite(float(raw_delta))
        )
        is_final_flag = bool(row.get("is_final_chorus"))
        if (normalized and normalized[-1]["role"] == role
                and normalized[-1]["end_ms"] == start
                and not is_final_flag and not normalized[-1].get("is_final_chorus")):
            prev = normalized[-1]
            if has_delta and prev.get("target_difficulty_delta") is not None:
                prev_dur = max(1, prev["end_ms"] - prev["start_ms"])
                cur_dur = max(1, end - start)
                prev["target_difficulty_delta"] = round(
                    (prev["target_difficulty_delta"] * prev_dur + float(raw_delta) * cur_dur)
                    / (prev_dur + cur_dur),
                    3,
                )
            prev["end_ms"] = end
        else:
            features = row.get("features") if isinstance(row.get("features"), dict) else {}
            normalized.append({
                "start_ms": start,
                "end_ms": end,
                "role": role,
                "features": features,
                "target_difficulty_delta": float(raw_delta) if has_delta else None,
                "is_final_chorus": is_final_flag,
            })
    if len(normalized) < 2:
        return []
    # Anchor leading/trailing edge gaps so section-worker covers the full audio span
    if 0 < normalized[0]["start_ms"] <= 15_000:
        normalized[0]["start_ms"] = 0
    if 0 < duration_ms - normalized[-1]["end_ms"] <= 15_000:
        normalized[-1]["end_ms"] = duration_ms

    chorus_indexes = [index for index, row in enumerate(normalized)
                      if row["role"] == "chorus"]
    final_chorus = chorus_indexes[-1] if len(chorus_indexes) >= 2 else None
    allow_style_descriptors = not lora_active or force_lora_descriptors
    style_descriptors = list(descriptors or ())
    if allow_style_descriptors and pattern_composer_mode == "release_composer":
        style_descriptors.append("style/LN release")
    style_descriptors = list(dict.fromkeys(style_descriptors))

    role_difficulty = {
        "intro": -0.6,
        "interlude": -0.6,
        "outro": -0.6,
        "verse": 0.0,
        "pre_chorus": 0.25,
        "chorus": 0.55,
    }
    role_ln_arc = {
        "intro": 0.08,
        "interlude": 0.08,
        "outro": 0.08,
        "verse": 0.0,
        "pre_chorus": 0.0,
        "chorus": 0.0,
    }
    result = []
    for index, row in enumerate(normalized):
        role = (
            "final_chorus"
            if (index == final_chorus or row.get("is_final_chorus"))
            else row["role"]
        )
        if row.get("target_difficulty_delta") is not None:
            delta = float(row["target_difficulty_delta"])
        else:
            delta = 0.80 if role == "final_chorus" else role_difficulty[row["role"]]
        ln_delta = role_ln_arc[row["role"]]
        features = row.get("features") if isinstance(row.get("features"), dict) else {}
        vocal_share = float(features.get("vocals_rms", 0.0)) / max(
            float(features.get("total_rms", 0.0)), 1e-8,
        )
        if (pattern_composer_mode == "release_composer"
                and (row["role"] == "chorus" or vocal_share >= 0.25)):
            ln_delta = max(ln_delta, 0.10)
        section = {
            "start_ms": row["start_ms"],
            "end_ms": row["end_ms"],
            "role": role,
            "difficulty": round(max(
                1.0 if row["role"] in ("intro", "interlude", "outro") else 0.0,
                min(15.0, difficulty + delta),
            ), 3),
            "hold_note_ratio": round(max(
                0.0,
                min(
                    0.80 if pattern_composer_mode == "release_composer" else 0.85,
                    hold_note_ratio + ln_delta,
                ),
            ), 4),
            "mania_column_temperature": (
                0.72 if row["role"] in ("intro", "interlude", "outro")
                else 0.80 if row["role"] == "verse"
                else 0.82 if row["role"] == "pre_chorus"
                else 0.86 if row["role"] == "chorus"
                else 0.82
            ),
        }
        if style_descriptors and allow_style_descriptors:
            section_descriptors = list(style_descriptors)
            if (pattern_composer_mode == "release_composer"
                    and row["role"] == "chorus"):
                section_descriptors.append("style/LN coordination")
            section["descriptors"] = list(dict.fromkeys(section_descriptors))
            if year is not None:
                section["year"] = year
        result.append(section)
    return result


def _has_production_section_worker(engine, engine_type) -> bool:
    """Avoid entering the subprocess path when tests replace engine methods."""
    if not isinstance(engine, engine_type):
        return False
    for name in ("generate", "generate_sections"):
        method = getattr(engine, name, None)
        if (getattr(method, "__self__", None) is not engine
                or getattr(method, "__func__", None) is not getattr(engine_type, name)):
            return False
    return True


def _structure_arc_stems(stems: dict) -> dict:
    """Reduce bass dominance in texture segmentation without changing mix feeds."""
    weighted = dict(stems or {})
    bass = weighted.get("bass")
    if isinstance(bass, np.ndarray):
        weighted["bass"] = bass * 0.35
    return weighted


def _ln_gap_repairs_preserve_short_long_buckets(report: dict, *, bpm: float) -> bool:
    """Allow only a sub-eighth-beat safe-gap move that preserves its LN bucket."""
    repairs = report.get("repairs", []) if isinstance(report, dict) else []
    beat_ms = 60_000 / float(bpm)
    invalid_micro = beat_ms / 2

    def bucket(length):
        return 0 if length < beat_ms else 1 if length <= 2 * beat_ms else 2

    return bool(repairs) and all(
        (
            row.get("downgraded_to_tap") is True
            and int(row.get("old_end_ms", 0)) - int(row.get("start_ms", 0)) < invalid_micro
        )
        or (
            row.get("downgraded_to_tap") is False
            and bucket(int(row.get("old_end_ms", 0)) - int(row.get("start_ms", 0)))
            == bucket(int(row.get("new_end_ms", 0)) - int(row.get("start_ms", 0)))
        )
        for row in repairs
    )


def _resolve_lane_overlaps_on_grid(
    notes: list[Note],
    *,
    keycount: int,
    tempo: dict,
    timing_points: list[str] | None = None,
) -> tuple[list[Note], dict]:
    """Fallback repair for physical same-lane overlaps onto the active beat grid."""
    if validate(notes, keycount)["valid"]:
        return list(notes), {
            "applied": False,
            "trimmed_holds": 0,
            "downgraded_to_taps": 0,
            "duplicates_dropped": 0,
        }

    redlines: dict[float, float] = {}
    for line in timing_points or ():
        if not isinstance(line, str):
            continue
        fields = line.split(",")
        if len(fields) >= 7 and fields[6].strip() != "1":
            continue
        try:
            offset = float(fields[0])
            beat_len = float(fields[1])
        except (IndexError, ValueError):
            continue
        if math.isfinite(offset) and math.isfinite(beat_len) and beat_len > 0:
            redlines[offset] = beat_len
    if not redlines:
        redlines[float(tempo["offset"])] = 60_000.0 / float(tempo["bpm"])
    ordered_redlines = sorted(redlines.items())
    division = int(tempo.get("division", 12))

    def prev_grid_tick(limit_ms: int) -> int:
        selected = ordered_redlines[0]
        for point in ordered_redlines:
            if point[0] > limit_ms:
                break
            selected = point
        line_offset, beat_len = selected
        tick = beat_len / division
        grid_index = math.floor((limit_ms - line_offset) / tick + 1e-9)
        snapped = round(grid_index * tick + line_offset)
        while snapped > limit_ms:
            grid_index -= 1
            snapped = round(grid_index * tick + line_offset)
        return snapped

    def rewrite_raw(raw: str, *, new_end: int, is_tap: bool) -> str:
        if not raw:
            return ""
        fields = raw.split(",")
        if len(fields) < 6:
            return ""
        try:
            kind = int(fields[3])
        except ValueError:
            return ""
        tail = fields[5].split(":")
        if is_tap:
            fields[3] = str((kind & ~128) | 1)
            fields[5] = ":".join(tail[1:]) if len(tail) > 1 else "0:0:0:0:"
        else:
            tail[0] = str(new_end)
            fields[5] = ":".join(tail)
        return ",".join(fields)

    by_start_lane: dict[tuple[int, int], list[tuple[int, Note]]] = defaultdict(list)
    for idx, note in enumerate(notes):
        if 0 <= note.lane < keycount and note.start >= 0 and note.end >= note.start:
            by_start_lane[(note.start, note.lane)].append((idx, note))

    deduped: list[Note] = []
    duplicates_dropped = 0
    for rows in by_start_lane.values():
        rows.sort(key=lambda item: (0 if item[1].hold else 1, -(item[1].end - item[1].start), item[0]))
        deduped.append(rows[0][1])
        duplicates_dropped += len(rows) - 1

    by_lane: dict[int, list[Note]] = defaultdict(list)
    for note in deduped:
        by_lane[note.lane].append(note)

    repaired: list[Note] = []
    trimmed_holds = 0
    downgraded_to_taps = 0
    for lane_notes in by_lane.values():
        lane_notes.sort(key=lambda item: (item.start, item.end))
        for idx, note in enumerate(lane_notes):
            if note.hold and idx + 1 < len(lane_notes):
                next_start = lane_notes[idx + 1].start
                if note.end >= next_start:
                    safe_end = prev_grid_tick(next_start - 1)
                    if safe_end <= note.start:
                        note = replace(
                            note,
                            end=note.start,
                            raw=rewrite_raw(note.raw, new_end=note.start, is_tap=True),
                        )
                        downgraded_to_taps += 1
                    else:
                        note = replace(
                            note,
                            end=safe_end,
                            raw=rewrite_raw(note.raw, new_end=safe_end, is_tap=False),
                        )
                        trimmed_holds += 1
            repaired.append(note)

    repaired.sort(key=lambda item: (item.start, item.lane, item.end))
    return repaired, {
        "applied": True,
        "trimmed_holds": trimmed_holds,
        "downgraded_to_taps": downgraded_to_taps,
        "duplicates_dropped": duplicates_dropped,
    }


def _apply_paragraph_guard(
    notes,
    *,
    chart_text: str,
    audio: np.ndarray,
    timing_attacks,
    sample_rate: int,
    bpm: float,
    offset_ms: float,
    division: int,
    keycount: int,
    enabled: bool,
    cancelled,
) -> tuple[list, dict]:
    from .domain import export_osu
    from .v32_difficulty import measure_osu_chart
    from .v32_paragraph_guard import apply_paragraph_guard

    def measure_section(before, after):
        return {
            "before_stars": measure_osu_chart(
                export_osu(before, keycount, None, original=chart_text),
            )["stars"],
            "after_stars": measure_osu_chart(
                export_osu(after, keycount, None, original=chart_text),
            )["stars"],
        }

    try:
        changed, report = apply_paragraph_guard(
            notes,
            audio=audio,
            sample_rate=sample_rate,
            bpm=bpm,
            offset_ms=offset_ms,
            division=division,
            keycount=keycount,
            timing_attacks=timing_attacks,
            enabled=enabled,
            measure_section=measure_section,
            cancelled=cancelled,
        )
    except InterruptedError:
        raise
    except Exception as error:
        return list(notes), {
            "enabled": enabled,
            "status": "best_effort_error",
            "reason": "best_effort_error",
            "error": f"{type(error).__name__}: {str(error).splitlines()[0][:240]}",
            "added_objects": 0,
            "proposed_objects": 0,
            "rest": 0,
            "section_repairs": [],
        }
    if len(changed) < len(notes) or any(
        (old.start, old.end, old.lane) != (new.start, new.end, new.lane)
        for old, new in zip(notes, changed)
    ):
        return list(notes), {
            **report,
            "status": "rejected_mutation",
            "reason": "rejected_mutation",
            "added_objects": 0,
            "rest": int(report.get("proposed_objects", 0)),
        }
    if not validate(changed, keycount)["valid"]:
        return list(notes), {
            **report,
            "status": "rejected_validation",
            "reason": "rejected_validation",
            "added_objects": 0,
            "rest": int(report.get("proposed_objects", 0)),
        }
    return changed, report


def build_v32_operation(
    pid,
    payload,
    *,
    projects,
    current_audio,
    engine,
    resources,
    separator,
    requested_tempo,
    calibration_enabled=True,
):
    """Create the single-project V32 operation used by both single and batch routes."""
    if not isinstance(payload, dict):
        raise ValueError("V32 请求必须为 JSON 对象")
    options, timing_confirmed = _request_options(payload, engine)
    raw_metadata = payload.get("metadata", {})
    if not isinstance(raw_metadata, dict) or set(raw_metadata) - {"creator", "version_suffix"}:
        raise ValueError("V32 谱面元数据必须只包含 creator 与 version_suffix")
    creator = raw_metadata.get("creator", "ManiaLab")
    version_suffix = raw_metadata.get("version_suffix", "")
    if (not isinstance(creator, str) or not creator.strip()
            or len(creator.strip()) > 64 or any(ord(char) < 32 for char in creator)):
        raise ValueError("统一谱师名必须为 1–64 个可见字符")
    if (not isinstance(version_suffix, str) or len(version_suffix) > 48
            or any(ord(char) < 32 for char in version_suffix)):
        raise ValueError("预设版本后缀不能超过 48 个可见字符")
    metadata = {
        "creator": creator.strip(),
        "version_suffix": version_suffix.strip(),
    }

    def result_reports(result):
        reports = result.get("reports") if isinstance(result, dict) else None
        if isinstance(reports, list) and reports:
            return [report for report in reports if isinstance(report, dict)]
        report = result.get("report") if isinstance(result, dict) else None
        return [report] if isinstance(report, dict) else []

    def result_measurement(result):
        measured = [
            report.get("v32", {}).get("star_measurement")
            for report in result_reports(result)
            if isinstance(report.get("v32"), dict)
            and isinstance(report["v32"].get("star_measurement"), dict)
        ]
        if not measured:
            raise ValueError("V32 候选未提供本地星级测量")
        return {
            "stars": sum(float(item["stars"]) for item in measured) / len(measured),
            "ln_ratio": sum(float(item["ln_ratio"]) for item in measured) / len(measured),
        }

    def complete_calibration(initial_result, state, original_variants, task_progress, cancelled):
        if not calibration_enabled:
            task_progress(100, "V32 候选与自动校准完成")
            return initial_result
        if not options["star_lock_enabled"]:
            calibration_report = {
                "enabled": False,
                "reason": "disabled",
            }
            ids = set(initial_result.get("candidate_ids", []))
            for candidate in state.get("variants", []):
                if candidate.get("candidate_id") in ids:
                    candidate.get("report", {}).get("v32", {})["star_lock"] = calibration_report
            task_progress(100, "V32 候选已生成（自动锁星已关闭）")
            return initial_result
        else:
            initial_ids = list(initial_result.get("candidate_ids", []))
            by_id = {
                item.get("candidate_id"): item
                for item in state.get("variants", [])
                if isinstance(item, dict)
            }
            initial_group = [
                copy.deepcopy(by_id[candidate_id])
                for candidate_id in initial_ids
                if candidate_id in by_id
            ]
            try:
                result_measurement(initial_result)
            except Exception as error:
                calibration_report = {
                    "enabled": True,
                    "reason": "initial_measurement_failed",
                    "error": f"{type(error).__name__}: {str(error).splitlines()[0][:240]}",
                }
                chosen_result = initial_result
                chosen_group = initial_group
            else:
                retry_results = []

                def generate_retry(**parameters):
                    retry_payload = {
                        **payload,
                        "difficulty": parameters["difficulty"],
                        "hold_note_ratio": parameters["hold_note_ratio"],
                    }
                    retry_operation = build_v32_operation(
                        pid,
                        retry_payload,
                        projects=projects,
                        current_audio=current_audio,
                        engine=engine,
                        resources=resources,
                        separator=separator,
                        requested_tempo=requested_tempo,
                        calibration_enabled=False,
                    )
                    completed = False
                    try:
                        result = retry_operation(
                            state,
                            lambda percent, message: task_progress(
                                80 + round(percent * 0.2),
                                f"自动锁星校准 · {message}",
                            ),
                            cancelled,
                        )
                        completed = True
                        retry_results.append(result)
                        return result
                    finally:
                        retry_operation.cleanup(_committed=completed)

                from .v32_calibration import run_one_retry

                try:
                    chosen_result, calibration_report = run_one_retry(
                        initial_result,
                        difficulty=options["difficulty"],
                        hold_note_ratio=options["hold_note_ratio"],
                        target_stars=options["difficulty"],
                        target_ln_ratio=options["hold_note_ratio"],
                        measure=result_measurement,
                        generate=generate_retry,
                        enabled=True,
                    )
                except Exception as error:
                    calibration_report = {
                        "enabled": True,
                        "reason": "calibration_failed_keep_initial",
                        "error": f"{type(error).__name__}: {str(error).splitlines()[0][:240]}",
                    }
                    chosen_result = initial_result
                if calibration_report.get("selected") == "retry" and retry_results:
                    chosen_ids = list(chosen_result.get("candidate_ids", []))
                    retry_by_id = {
                        item.get("candidate_id"): item
                        for item in state.get("variants", [])
                        if isinstance(item, dict)
                    }
                    chosen_group = [
                        copy.deepcopy(retry_by_id[candidate_id])
                        for candidate_id in chosen_ids
                        if candidate_id in retry_by_id
                    ]
                    if len(chosen_group) != len(chosen_ids):
                        calibration_report["reason"] = "retry_result_not_recoverable_keep_initial"
                        calibration_report["selected"] = "initial"
                        chosen_result = initial_result
                        chosen_group = initial_group
                else:
                    chosen_result = initial_result
                    chosen_group = initial_group

        for candidate in chosen_group:
            report = candidate.get("report")
            if isinstance(report, dict) and isinstance(report.get("v32"), dict):
                report["v32"]["star_lock"] = copy.deepcopy(calibration_report)
        state["variants"] = (original_variants + chosen_group)[-8:]
        state["active"] = len(state["variants"]) - 1
        if chosen_group:
            state["settings"] = chosen_group[-1]["settings"].copy()
            state["audio_shift_ms"] = chosen_group[-1].get("audio_shift_ms")
        else:
            state["active"] = -1
        selected_ids = [item.get("candidate_id") for item in chosen_group]
        reports = [item.get("report", {}) for item in chosen_group]
        result = dict(chosen_result)
        result["candidate_ids"] = selected_ids
        result["reports"] = reports
        if len(selected_ids) == 1:
            result["candidate_id"] = selected_ids[0]
            result["report"] = reports[0]
        task_progress(100, "V32 候选与自动校准完成")
        return result

    if not engine.status().get("available"):
        raise ValueError("Mapperatorinator V32 推理环境未就绪")
    resources = Path(resources)
    run = {"inference_paths": []}

    def cleanup(_committed=False):
        run_path = run.get("path")
        inference_paths = run.get("inference_paths", [])
        if not inference_paths and run.get("inference_path") is not None:
            inference_paths = [run["inference_path"]]
        for inference_path in inference_paths:
            if inference_path.exists() and (
                    _committed or not (inference_path / "inference.log").is_file()):
                shutil.rmtree(inference_path)
        if run_path is not None and run_path.exists():
            shutil.rmtree(run_path)

    def operation(state, progress, cancelled):
        task_progress = progress
        original_variants = copy.deepcopy(state.get("variants", []))
        if calibration_enabled and options["star_lock_enabled"]:
            progress = lambda percent, message: task_progress(
                round(percent * 0.8), message,
            )
        requested_keysets = options.get("keysets") or [options["keys"]]
        if len(requested_keysets) > 1 and options["generation_strategy"] != "7k_to_torosu":
            candidate_ids = []
            reports = []
            for index, keycount in enumerate(requested_keysets):
                if cancelled():
                    raise InterruptedError("已取消，原有候选已保留")
                child_payload = {
                    **payload,
                    "keys": keycount,
                    "key_layout": DEFAULT_KEY_LAYOUTS[keycount],
                }
                child_payload.pop("keysets", None)
                child = build_v32_operation(
                    pid, child_payload, projects=projects, current_audio=current_audio,
                    engine=engine, resources=resources, separator=separator,
                    requested_tempo=requested_tempo,
                    calibration_enabled=False,
                )
                completed = False

                def child_progress(percent, message, *, item_index=index):
                    progress(
                        round((item_index * 100 + percent) / len(requested_keysets)),
                        f"{keycount}K · {message}",
                    )

                try:
                    result = child(state, child_progress, cancelled)
                    completed = True
                finally:
                    child.cleanup(_committed=completed)
                candidate_ids.append(result["candidate_id"])
                reports.append(result.get("report", {}))
            return complete_calibration(
                {"candidate_ids": candidate_ids, "reports": reports},
                state,
                original_variants,
                task_progress,
                cancelled,
            )

        if state.get("mode") != "audio":
            raise ValueError("V32 生成仅支持音频项目")
        analysis = state.get("analysis")
        if not isinstance(analysis, dict):
            raise ValueError("请先完成音频分析")
        if type(analysis.get("revision")) is not int or analysis["revision"] < 3:
            raise ValueError("该项目采音结果过旧，请重新分析后生成 V32 候选")
        audio_path = current_audio(state)
        if not audio_path.is_file():
            raise ValueError("项目音频文件不存在")
        source_sha256 = sha256_file(audio_path, cancelled=cancelled)
        if source_sha256 != _analysis_audio_sha256(analysis):
            raise ValueError("当前音频与分析音频不一致，请重新分析")

        tempo = requested_tempo(payload, state)
        fast_timing_only = bool(analysis.get("fast_timing_only"))
        timing_source = options["timing_source"]
        local_timing = timing_source == "local_timing"
        timing_gate_bypassed = (
            local_timing
            and not bool((analysis.get("tempo") or {}).get("stable", False))
            and timing_confirmed
        )
        if (
            local_timing
            and not bool((analysis.get("tempo") or {}).get("stable", False))
            and not timing_confirmed
        ):
            raise ValueError(
                "当前自动 Timing 未通过稳定性检查。请先校准 BPM / Offset，"
                "或勾选“允许按当前 BPM / Offset 继续”后重试"
            )
        timing_fallback = None
        auto_timing_fallback = False
        if cancelled():
            raise InterruptedError("已取消，原有候选已保留")
        target_keys = options["keys"]
        model_keys = options["model_keycount"]
        strategy = options["generation_strategy"]
        key_layout = options["key_layout"]
        torosu_key_layout = (
            key_layout if key_layout in TOROSU_PLAYSTYLES
            else DEFAULT_KEY_LAYOUTS[target_keys]
        )
        prefs = parameters({
            **(state.get("settings") if isinstance(state.get("settings"), dict) else {}),
            "keys": target_keys,
            "key_layout": key_layout,
            "layout_engine": (
                "torosu" if key_layout in TOROSU_PLAYSTYLES else "beam"
            ),
            "torosu_keep_jacks": options["torosu_keep_jacks"],
            "torosu_density": options["torosu_density"],
        })
        project_path = projects.path(pid)
        work = audio_work(project_path, state)
        work.mkdir(parents=True, exist_ok=True)
        run_path = Path(tempfile.mkdtemp(prefix="v32-", dir=work))
        run["path"] = run_path
        preview = run_path / "preview.wav"
        decoded_samples = decode(audio_path, run_path, cancelled=cancelled)
        if cancelled():
            raise InterruptedError("已取消，原有候选已保留")

        template = resources / "vendor" / "mapperatorinator" / "template.osu"
        # Mapperatorinator's slider parser requires a HitObjects section and at
        # least one object even when only TIMING is supplied as context.
        placeholder_time = max(0, round(tempo["offset"]))
        song_duration_ms = max(
            placeholder_time,
            round(len(decoded_samples) * 1000 / 22050),
        )
        reference = export_osu(
            [Note(
                song_duration_ms,
                song_duration_ms,
                0,
                id="timing-context-placeholder",
            )],
            model_keys,
            template,
            title=state.get("title", "Untitled"),
            artist=state.get("artist", "Unknown"),
            audio=preview.name,
            bpm=tempo["bpm"],
            offset=tempo["offset"],
            meter=tempo.get("meter", 4),
            version=f"V32 timing context {model_keys}K",
        )
        reference_parts = sections(reference)
        reference_parts["Editor"] = _set_field(
            reference_parts.get("Editor", []),
            "BeatDivisor",
            str(tempo["division"]),
        )
        reference = _format_sections(reference_parts)
        reference_path = run_path / "timing-context.osu"
        reference_path.write_text(reference, encoding="utf-8")
        progress(2, "准备 V32 人声凸显喂耳音频")
        vocal_boost = prepare_vocal_boost(
            audio_path,
            mode=options["vocal_boost_mode"],
            cache_root=work,
            output_dir=run_path / "vocal-feed",
            resources=resources,
            python=getattr(engine, "python", None),
            model_cache_root=projects.root.parent / "models" / "demucs",
            gap_fill=options["vocal_gap_fill"],
            progress=progress,
            cancelled=cancelled,
        )
        inference_audio_path = vocal_boost.inference_path

        def infer_audio(
            feed_path,
            *,
            difficulty_value,
            bias_value,
            start_ms=0,
            end_ms=None,
            lookback=None,
            message_prefix="",
        ):
            inference_path = work / ("v32-inference-" + uuid.uuid4().hex[:12])
            run["inference_paths"].append(inference_path)
            def inference_progress(percent, message):
                if message_prefix:
                    progress(percent, f"{message_prefix}{message}")
                else:
                    progress(percent, message)
            return engine.generate(
                model_variant=options["model_variant"],
                audio_path=feed_path,
                reference_chart=reference_path,
                output_dir=inference_path,
                keycount=model_keys,
                target_keycount=target_keys,
                generation_strategy=strategy,
                torosu_density=options["torosu_density"],
                torosu_keep_jacks=options["torosu_keep_jacks"],
                torosu_ln_mode=options["torosu_ln_mode"],
                preset=options["preset"],
                difficulty=difficulty_value,
                cfg_scale=options["cfg_scale"],
                hold_note_ratio=options["hold_note_ratio"],
                mania_column_temperature=options["mania_column_temperature"],
                descriptors=options["descriptors"],
                negative_descriptors=options["negative_descriptors"],
                year=options["year"],
                key_style=options["key_style"],
                mapper_style=options["mapper_style"],
                mapper_id=options["mapper_id"],
                symmetrical=options["symmetrical"],
                force_lora_descriptors=options["force_lora_descriptors"],
                timing_source=options["engine_timing_source"],
                auto_timing_fallback=auto_timing_fallback,
                timeshift_bias=bias_value,
                lookback=lookback,
                start_ms=start_ms,
                end_ms=end_ms,
                lora_path=options["lora_path"],
                device="auto",
                progress=inference_progress,
                cancelled=cancelled,
            )

        energy_sample_rate = 22050
        if separator.status().get("available"):
            progress(3, "准备六声部 RMS 能量校验")
            energy, separation_report = _separation_energy(
                separator,
                audio_path,
                work / ("v32-separation-" + source_sha256[:16]),
                source_sha256,
                progress,
                cancelled,
            )
            energy_source = "six_stem_rms"
        elif (isinstance(vocal_boost.stems, dict)
              and isinstance(vocal_boost.stems.get("vocals"), np.ndarray)
              and vocal_boost.stems["vocals"].size > 0):
            progress(3, "复用 Demucs 分轨声部包络保护人声长条")
            stem_arrays = [
                arr.astype(np.float32, copy=False)
                for key, arr in vocal_boost.stems.items()
                if key in ("vocals", "other", "drums", "bass", "piano")
                and isinstance(arr, np.ndarray) and arr.ndim == 1 and arr.size > 0
            ]
            length = min(len(arr) for arr in stem_arrays)
            stem_energy = np.zeros(length, dtype=np.float32)
            for arr in stem_arrays:
                stem_energy += np.square(arr[:length], dtype=np.float32)
            np.sqrt(stem_energy, out=stem_energy)
            energy = stem_energy
            energy_sample_rate = int(vocal_boost.sample_rate)
            separation_report = {
                "audio_sha256": source_sha256,
                "model": vocal_boost.report.get("demucs_model"),
                "model_sha256": vocal_boost.report.get("demucs_model_sha256"),
                "profile": "demucs_four_stem_rms",
            }
            energy_source = "demucs_four_stem_rms"
        else:
            progress(3, "便携轻量模式：从原混音计算 RMS 能量包络")
            energy = _mixed_audio_rms(decoded_samples)
            separation_report = {
                "audio_sha256": source_sha256,
                "model": None,
                "model_sha256": None,
                "profile": "mixed_rms_fallback",
            }
            energy_source = "mixed_audio_rms"
        if cancelled():
            raise InterruptedError("已取消，原有候选已保留")

        duration_ms = round(len(decoded_samples) * 1000 / 22050)
        preliminary_redlines = [
            line for line in reference_parts.get("TimingPoints", [])
            if line.strip()
        ]
        worker_structure_arc = None
        dynamic_sections = []
        if local_timing:
            worker_structure_arc = analyze_structure_arc(
                _structure_arc_stems(vocal_boost.stems),
                mixed_audio=decoded_samples,
                sample_rate=22050,
                timing_points=preliminary_redlines,
                bpm=tempo["bpm"],
                offset_ms=tempo["offset"],
                meter=tempo.get("meter", 4),
                duration_ms=duration_ms,
            )
            dynamic_sections = _dynamic_v32_sections(
                worker_structure_arc,
                duration_ms=duration_ms,
                difficulty=options["difficulty"],
                hold_note_ratio=options["hold_note_ratio"],
                pattern_composer_mode=options["pattern_composer_mode"],
                descriptors=options["descriptors"],
                lora_active=bool(options["lora_path"]),
                force_lora_descriptors=options["force_lora_descriptors"],
                year=options["year"],
            )

        from .v32_engine import V32Engine

        runtime_status = engine.status() if isinstance(engine, V32Engine) else {}
        runtime_python = runtime_status.get("runtime_python")
        worker_used = (
            _has_production_section_worker(engine, V32Engine)
            and isinstance(runtime_python, str)
            and Path(runtime_python).is_file()
            and runtime_status.get("source_available") is True
            and runtime_status.get("available") is True
            and local_timing
            and len(dynamic_sections) >= 2
        )
        worker_vocal_samples_path = None
        worker_mixed_samples_path = None
        if worker_used:
            inference_path = work / ("v32-section-inference-" + uuid.uuid4().hex[:12])
            run["inference_paths"].append(inference_path)
            additional_passes = []
            vocal_merge = None
            vocal_samples = vocal_boost.stems.get("vocals")
            if (options["vocal_gap_fill"] and isinstance(vocal_samples, np.ndarray)
                    and vocal_samples.size):
                gap_feed = run_path / "vocal-gap-feed.wav"
                write_vocal_gap_feed(vocal_boost.stems, output_path=gap_feed)
                worker_vocal_samples_path = run_path / "vocal-gap-samples.npy"
                np.save(worker_vocal_samples_path, vocal_samples, allow_pickle=False)
                additional_passes.append({
                    "name": "vocal_gap_fill",
                    "audio_path": str(gap_feed),
                    "reference_chart": str(reference_path),
                    "sections": [{
                        "start_ms": 0,
                        "end_ms": duration_ms,
                        "role": "vocal_gap_fill",
                        "difficulty": min(options["difficulty"], 4.5),
                        "timeshift_bias": min(
                            1.0, max(options["timeshift_bias"] + .3, .6),
                        ),
                        "lookback": 0.5,
                    }],
                })
                vocal_merge = {
                    "pass_name": "vocal_gap_fill",
                    "samples_path": str(worker_vocal_samples_path),
                    "sample_rate": vocal_boost.sample_rate,
                    "keycount": model_keys,
                    "bpm": tempo["bpm"],
                    "offset_ms": tempo["offset"],
                    "division": tempo["division"],
                    "preserve_active_vocal_holds": True,
                }
            worker_mixed_samples_path = run_path / "dropout-mix.npy"
            np.save(worker_mixed_samples_path, decoded_samples, allow_pickle=False)
            dropout_rescue = {
                "enabled": True,
                "samples_path": str(worker_mixed_samples_path),
                "sample_rate": 22050,
                "duration_ms": duration_ms,
                "keycount": model_keys,
                "timeshift_bias": min(1.5, max(options["timeshift_bias"] + .4, .8)),
                "vocal_merge": vocal_merge,
            }
            inference = engine.generate_sections(
                model_variant=options["model_variant"],
                audio_path=inference_audio_path,
                reference_chart=reference_path,
                output_dir=inference_path,
                keycount=model_keys,
                sections=dynamic_sections,
                additional_passes=additional_passes,
                dropout_rescue=dropout_rescue,
                section_cleanup={
                    "bpm": tempo["bpm"],
                    "offset_ms": tempo["offset"],
                    "division": tempo["division"],
                    "keycount": model_keys,
                },
                anti_inversion={
                    "enabled": True,
                    "max_rerolls": 2,
                    "keycount": model_keys,
                },
                difficulty=options["difficulty"],
                hold_note_ratio=options["hold_note_ratio"],
                cfg_scale=options["cfg_scale"],
                mania_column_temperature=options["mania_column_temperature"],
                lora_path=options["lora_path"],
                descriptors=options["descriptors"],
                negative_descriptors=options["negative_descriptors"],
                year=options["year"],
                key_style=options["key_style"],
                mapper_style=options["mapper_style"],
                mapper_id=options["mapper_id"],
                preset=options["preset"],
                torosu_ln_mode=options["torosu_ln_mode"],
                symmetrical=options["symmetrical"],
                positive_descriptors=payload.get("positive_descriptors"),
                negative_filters_enabled=options["negative_filters_enabled"],
                force_lora_descriptors=options["force_lora_descriptors"],
                timeshift_bias=options["timeshift_bias"],
                progress=progress,
                cancelled=cancelled,
            )
        else:
            inference = infer_audio(
                inference_audio_path,
                difficulty_value=options["difficulty"],
                bias_value=options["timeshift_bias"],
            )
        if cancelled():
            raise InterruptedError("已取消，原有候选已保留")
        raw_chart = Path(inference["map"]).read_text(encoding="utf-8-sig")
        log_path = inference.get("log") or run["inference_paths"][-1] / "inference.log"
        labels = options.get("descriptors")
        label_text = "未注入" if labels is None else ", ".join(labels) or "空列表"
        negative_labels = options.get("negative_descriptors")
        negative_label_text = (
            "未注入" if negative_labels is None
            else ", ".join(negative_labels) or "空列表"
        )
        lora_text = str(options["lora_path"]) if options["lora_path"] else "未加载"
        error_context = (
            f"模型：{options['model_variant']}；LoRA：{lora_text}；"
            f"正向标签：{label_text}；负向标签：{negative_label_text}；"
            f"year：{options.get('year')}；BPM：{tempo['bpm']}"
        )
        raw_hit_objects = sections(raw_chart).get("HitObjects")
        if raw_hit_objects is None or not any(line.strip() for line in raw_hit_objects):
            raise UserVisibleTaskError(
                "V32 本次没有生成任何 HitObjects。"
                f"{error_context}。请检查模型与 LoRA 训练前缀是否匹配，"
                "或关闭 LoRA/显式标签后重试。",
                log_path=log_path,
            )
        raw_chart, main_hold_repair = sanitize_zero_length_model_holds(
            raw_chart,
            error_context=error_context,
        )
        vocal_anti_leak = {
            "enabled": options["vocal_gap_fill"],
            "requested_timeshift_bias": options["timeshift_bias"],
            "vocal_boost": dict(vocal_boost.report),
            "vocal_gap_fill": (
                inference.get("vocal_merge")
                if worker_used and inference.get("vocal_merge") is not None
                else {"enabled": options["vocal_gap_fill"], "inserted_objects": 0}
            ),
            "dropout_inpaint": (
                inference.get("dropout_inpaint")
                if worker_used and inference.get("dropout_inpaint") is not None
                else {"detected_segments": 0, "repaired_segments": 0,
                      "inserted_objects": 0, "segments": []}
            ),
        }
        if worker_used:
            vocal_anti_leak["section_worker"] = {
                "enabled": True,
                "model_load_count": inference.get("model_load_count"),
                "sections": inference.get("sections", []),
                "passes": inference.get("passes", []),
                "elapsed_seconds": inference.get("elapsed_seconds"),
                "generation_elapsed_seconds": inference.get("generation_elapsed_seconds"),
                "peak_rss_bytes": inference.get("peak_rss_bytes"),
            }
        if (not worker_used and options["vocal_gap_fill"]
                and isinstance(vocal_boost.stems.get("vocals"), np.ndarray)):
            gap_feed = run_path / "vocal-gap-feed.wav"
            write_vocal_gap_feed(
                vocal_boost.stems,
                output_path=gap_feed,
            )
            vocal_inference = infer_audio(
                gap_feed,
                difficulty_value=min(options["difficulty"], 4.5),
                bias_value=min(1.0, max(options["timeshift_bias"] + .3, .6)),
                message_prefix="双路人声补洞 · ",
            )
            vocal_chart = Path(vocal_inference["map"]).read_text(encoding="utf-8-sig")
            vocal_chart, vocal_hold_repair = sanitize_zero_length_model_holds(
                vocal_chart,
                error_context=error_context + "；双路纯人声补洞输出",
            )
            vocal_parsed = parse_osu(vocal_chart)
            if vocal_parsed["keys"] != model_keys:
                raise ValueError(
                    f"V32 人声补洞输出应为 {model_keys}K，实际为 {vocal_parsed['keys']}K"
                )
            main_notes = parse_osu(raw_chart)["notes"]
            merged_notes, merge_report = merge_vocal_gap_fill(
                main_notes,
                vocal_parsed["notes"],
                vocal_boost.stems["vocals"],
                vocal_boost.sample_rate,
                keys=model_keys,
                bpm=tempo["bpm"],
                offset_ms=tempo["offset"],
                division=tempo["division"],
                preserve_active_vocal_holds=True,
            )
            raw_chart = export_osu(
                merged_notes, model_keys, None, original=raw_chart,
                version=f"V32 {options['model_variant']} vocal gap-fill",
            )
            vocal_anti_leak["vocal_gap_fill"] = merge_report | {
                "enabled": True,
                "zero_length_holds_repaired": vocal_hold_repair["downgraded"],
                "inference_seconds": vocal_inference.get("elapsed_seconds"),
                "inference_peak_rss_bytes": vocal_inference.get("peak_rss_bytes"),
                "timeshift_bias": min(1.0, max(options["timeshift_bias"] + .3, .6)),
                "difficulty": min(options["difficulty"], 4.5),
            }

            dropout_rows = detect_abnormal_dropouts(
                parse_osu(raw_chart)["notes"],
                decoded_samples,
                22050,
                duration_ms=round(len(decoded_samples) * 1000 / 22050),
                min_gap_ms=3000,
                max_segments=3,
            )
            dropout_report = vocal_anti_leak["dropout_inpaint"]
            dropout_report["detected_segments"] = len(dropout_rows)
            current_notes = parse_osu(raw_chart)["notes"]
            for index, gap in enumerate(dropout_rows):
                if cancelled():
                    raise InterruptedError("已取消断片局部自救，原有候选已保留")
                region_start = max(0, int(gap["core_start_ms"]) - 1000)
                region_end = min(
                    round(len(decoded_samples) * 1000 / 22050),
                    int(gap["core_end_ms"]) + 1000,
                )
                if region_end <= region_start:
                    continue
                patch = infer_audio(
                    inference_audio_path,
                    difficulty_value=options["difficulty"],
                    bias_value=min(1.5, max(options["timeshift_bias"] + .4, .8)),
                    start_ms=region_start,
                    end_ms=region_end,
                    lookback=0.0,
                    message_prefix=f"断片自救 {index + 1}/{len(dropout_rows)} · ",
                )
                patch_chart = Path(patch["map"]).read_text(encoding="utf-8-sig")
                patch_chart, patch_hold_repair = sanitize_zero_length_model_holds(
                    patch_chart,
                    error_context=(
                        error_context + f"；断片局部重绘 {index + 1}/{len(dropout_rows)}"
                    ),
                )
                patch_parsed = parse_osu(patch_chart)
                if patch_parsed["keys"] != model_keys:
                    raise ValueError(
                        f"断片局部重绘输出应为 {model_keys}K，实际为 {patch_parsed['keys']}K"
                    )
                current_notes, splice_report = splice_inpainted_segment(
                    current_notes,
                    patch_parsed["notes"],
                    core_start_ms=int(gap["core_start_ms"]),
                    core_end_ms=int(gap["core_end_ms"]),
                    keys=model_keys,
                )
                if splice_report.get("inserted_objects"):
                    raw_chart = export_osu(
                        current_notes, model_keys, None, original=raw_chart,
                        version=f"V32 {options['model_variant']} dropout inpaint",
                    )
                dropout_report["segments"].append({
                    **gap,
                    "context_start_ms": region_start,
                    "context_end_ms": region_end,
                    "lookback": 0.0,
                    "timeshift_bias": min(1.5, max(options["timeshift_bias"] + .4, .8)),
                    "inference_seconds": patch.get("elapsed_seconds"),
                    "zero_length_holds_repaired": patch_hold_repair["downgraded"],
                    "splice": splice_report,
                })
                dropout_report["repaired_segments"] += bool(
                    splice_report.get("inserted_objects")
                )
                dropout_report["inserted_objects"] += splice_report.get("inserted_objects", 0)

        hold_repair = main_hold_repair
        parsed_model = parse_osu(raw_chart)
        if parsed_model["keys"] != model_keys:
            raise ValueError(
                f"V32 输出应为 {model_keys}K，实际为 {parsed_model['keys']}K"
            )
        red_timing_points = (
            [line for line in parsed_model["timing"] if line.strip()]
            if not local_timing
            else [
                line for line in reference_parts.get("TimingPoints", [])
                if line.strip()
            ]
        )
        tempo = clock_from_timing_points(
            red_timing_points,
            tempo,
            source="manual" if local_timing else timing_source,
        )
        structure_arc = worker_structure_arc if worker_structure_arc is not None else analyze_structure_arc(
            _structure_arc_stems(vocal_boost.stems),
            mixed_audio=decoded_samples,
            sample_rate=22050,
            timing_points=red_timing_points,
            bpm=tempo["bpm"],
            offset_ms=tempo["offset"],
            meter=tempo.get("meter", 4),
            duration_ms=duration_ms,
        )
        native_timing_points, kiai_report = add_kiai_timing_points(
            red_timing_points,
            structure_arc,
            enabled=options["auto_kiai"],
        )
        reference_parts["TimingPoints"] = list(native_timing_points)
        reference = _format_sections(reference_parts)
        if not local_timing:
            native_chart, native_gap_report = enforce_minimum_ln_gap(
                raw_chart,
                division=tempo["division"],
                allow_fl_n=options["torosu_ln_mode"] == "fln",
            )
            snapped = native_chart
            grid_snap = {
                "enabled": False,
                "reason": "v32_native_resnap_events",
            }
            collision_grid_step = 1.0
        else:
            snapped, grid_snap = snap_chart_to_grid(
                raw_chart,
                bpm=tempo["bpm"],
                offset_ms=tempo["offset"],
                division=tempo["division"],
            )
            native_gap_report = None
            collision_grid_step = 60000 / tempo["bpm"] / tempo["division"]
        snapped, collision_cleanup = clean_snapped_model_collisions(
            snapped,
            model_keys=model_keys,
            grid_step_ms=collision_grid_step,
            preserve_ln_endpoints=True,
        )
        snapped_notes, pretrim_handover = _surgical_release_handover(
            parse_osu(snapped)["notes"],
            keycount=model_keys,
            options=options,
            tempo=tempo,
            timing_points=red_timing_points,
        )
        snapped_notes, pretrim_overlap_fallback = _resolve_lane_overlaps_on_grid(
            snapped_notes,
            keycount=model_keys,
            tempo=tempo,
            timing_points=red_timing_points,
        )
        if pretrim_overlap_fallback["applied"]:
            pretrim_handover["fallback_overlap_cleanup"] = pretrim_overlap_fallback
        snapped = export_osu(
            snapped_notes, model_keys, None, original=snapped,
            version=f"V32 {options['model_variant']} pre-trim handover",
        )
        if native_gap_report is None:
            snapped_parts = sections(snapped)
            snapped_parts["TimingPoints"] = list(red_timing_points)
            snapped = _format_sections(snapped_parts)
            snapped, pretrim_handover["minimum_ln_gap"] = enforce_minimum_ln_gap(
                snapped, division=tempo["division"],
                allow_fl_n=options["torosu_ln_mode"] == "fln",
            )
        else:
            pretrim_handover["minimum_ln_gap"] = native_gap_report
        snapped_notes = parse_osu(snapped)["notes"]
        snapped_notes, pretrim_postgap_fallback = _resolve_lane_overlaps_on_grid(
            snapped_notes,
            keycount=model_keys,
            tempo=tempo,
            timing_points=red_timing_points,
        )
        if pretrim_postgap_fallback["applied"]:
            pretrim_handover["post_gap_overlap_cleanup"] = pretrim_postgap_fallback
        pretrim_validation = validate(snapped_notes, model_keys)
        if not pretrim_validation["valid"]:
            raise ValueError(
                "V32 拍格碰撞无法安全接力："
                + pretrim_validation["issues"][0]
            )
        snapped = export_osu(
            snapped_notes, model_keys, None, original=snapped,
            version=f"V32 {options['model_variant']} pre-trim handover",
        )
        progress(93, "按声部 RMS 检查空气 LN 尾部")
        trimmed, trim_report = trim_air_ln_tails(
            snapped,
            energy,
            energy_sample_rate,
            grid_bpm=tempo["bpm"] if local_timing else None,
            grid_offset_ms=tempo["offset"],
            grid_division=tempo["division"],
            native_timing_grid=not local_timing,
        )
        if options["torosu_ln_mode"] != "keep":
            progress(94, f"应用 Torosu {options['torosu_ln_mode']} LN 形状")
            trimmed = ln_shape_osu_text(trimmed, options["torosu_ln_mode"])
        if cancelled():
            raise InterruptedError("已取消，原有候选已保留")

        # The 7K mother chart owns all shape decisions before key conversion.
        model_mother_chart = trimmed
        model_mother_notes = parse_osu(model_mother_chart)["notes"]
        model_mother_notes, pre_conversion_paragraph_guard = _apply_paragraph_guard(
            model_mother_notes,
            chart_text=model_mother_chart,
            audio=decoded_samples,
            timing_attacks=analysis.get("timing_attacks", []),
            sample_rate=22050,
            bpm=tempo["bpm"],
            offset_ms=tempo["offset"],
            division=tempo["division"],
            keycount=model_keys,
            enabled=options["paragraph_guard_enabled"],
            cancelled=cancelled,
        )
        if pre_conversion_paragraph_guard.get("added_objects"):
            model_mother_chart = export_osu(
                model_mother_notes, model_keys, None, original=model_mother_chart,
                version=f"V32 {options['model_variant']} · {strategy} mother chart",
            )
        pre_conversion_notes, pre_conversion_report = _postprocess_generated_notes(
            model_mother_notes,
            options=options,
            audio=decoded_samples,
            sample_rate=22050,
            bpm=tempo["bpm"],
            offset_ms=tempo["offset"],
            keycount=model_keys,
            cancelled=cancelled,
        )
        pre_conversion_notes, pre_conversion_report["ranked_structure_motifs"] = (
            _apply_structure_motif_links(
                pre_conversion_notes,
                structure_arc=structure_arc,
                audio=decoded_samples,
                sample_rate=22050,
                bpm=tempo["bpm"],
                offset_ms=tempo["offset"],
                keycount=model_keys,
                options=options,
            )
        )
        model_mother_chart = export_osu(
            pre_conversion_notes,
            model_keys,
            None,
            original=model_mother_chart,
            version=f"V32 {options['model_variant']} · {strategy} mother chart",
        )
        is_sculptural_rearrange = options["pattern_composer_mode"] in (
            "sculptural_legato",
            "sculptural_peak",
            "tourney_release",
        )
        mother_composer_options = (
            {**options, "pattern_composer_mode": "ranked_composer"}
            if is_sculptural_rearrange
            else options
        )
        pre_conversion_notes, pre_conversion_ranked_report = _compose_ranked_phrase_chart(
            pre_conversion_notes,
            options=mother_composer_options,
            stems=vocal_boost.stems,
            sample_rate=vocal_boost.sample_rate,
            tempo=tempo,
            timing_points=red_timing_points,
            keycount=model_keys,
            structure_report=structure_arc,
        )
        model_mother_chart = export_osu(
            pre_conversion_notes,
            model_keys,
            None,
            original=model_mother_chart,
            version=f"V32 {options['model_variant']} · {strategy} mother chart",
        )

        # Preserve the old native 10K route's no-density default unless a named
        # preset or the generalized 7K->target route was explicitly requested.
        torosu_density = options["torosu_density"]
        if (options["preset"] is None
                and strategy in ("native_10k", "native")):
            torosu_density = "none"
        retain_model_7k = (
            not is_sculptural_rearrange
            and len(requested_keysets) > 1
            and strategy == "7k_to_torosu"
            and target_keys == model_keys == 7
        )
        if is_sculptural_rearrange:
            converted_notes, sculpt_rearrange_report, repair_report = _run_sculptural_rearrange_with_fallback(
                pre_conversion_notes,
                target_keys=target_keys,
                model_keys=model_keys,
                options=options,
                tempo=tempo,
                timing_points=red_timing_points,
                structure_report=structure_arc,
                analysis=analysis,
            )
            layout_repair_report = None
            post_torosu_handover = sculpt_rearrange_report["release_handover"]
            pre_conversion_ranked_report = {
                **pre_conversion_ranked_report,
                "mode": options["pattern_composer_mode"],
                "status": "applied",
                "sculptural": sculpt_rearrange_report,
            }
            converted = export_osu(
                converted_notes,
                target_keys,
                None,
                original=model_mother_chart,
                version=f"V32 {options['model_variant']} · {options['pattern_composer_mode']}",
            )
        else:
            if retain_model_7k:
                converted = model_mother_chart
                repair_report = {
                    "reassigned": False,
                    "objects_before": len(parse_osu(model_mother_chart)["notes"]),
                    "objects_after": len(parse_osu(model_mother_chart)["notes"]),
                    "preserved_model_7k": True,
                }
                layout_repair_report = None
                torosu_density = "none"
            else:
                repaired_chart, repair_report = _repair_native_collisions(
                    model_mother_chart, model_keys, cancelled=cancelled,
                )
                converted = convert_osu_text(
                    repaired_chart,
                    target_keys,
                    playstyle=TOROSU_PLAYSTYLES[torosu_key_layout],
                    density=torosu_density,
                    keep_jacks=options["torosu_keep_jacks"],
                    strict=True,
                    cancelled=cancelled,
                )
                layout_repair_report = None
            if cancelled():
                raise InterruptedError("已取消，原有候选已保留")

            converted_notes = parse_osu(converted)["notes"]
            converted_notes, post_torosu_handover = _surgical_release_handover(
                converted_notes,
                keycount=target_keys,
                options=options,
                tempo=tempo,
                timing_points=red_timing_points,
            )
            converted_notes, post_torosu_fallback = _resolve_lane_overlaps_on_grid(
                converted_notes,
                keycount=target_keys,
                tempo=tempo,
                timing_points=red_timing_points,
            )
            if post_torosu_fallback["applied"]:
                post_torosu_handover["fallback_overlap_cleanup"] = post_torosu_fallback
            post_torosu_validation = validate(converted_notes, target_keys)
            if not post_torosu_validation["valid"]:
                raise ValueError(
                    "Torosu 键型转换后的放手碰撞无法安全接力："
                    + post_torosu_validation["issues"][0]
                )
            converted = export_osu(
                converted_notes, target_keys, None, original=converted,
                version=f"V32 {options['model_variant']} · {strategy} surgical handover",
            )
        initial_torosu = analyze_osu_text(
            converted,
            keys=target_keys,
            playstyle=TOROSU_PLAYSTYLES[torosu_key_layout],
        )
        postprocess_report = pre_conversion_report
        postprocess_report["mother_chart_composer"] = pre_conversion_ranked_report
        postprocess_report["torosu_target_rewrite"] = False
        postprocess_report["post_torosu_surgical_handover"] = post_torosu_handover
        postprocess_report["ranked_structure_motifs"] = pre_conversion_report.get(
            "ranked_structure_motifs", {},
        )
        if options["leak_radar"]:
            leak_radar_report = detect_leak_radar_bookmarks(
                decoded_samples,
                22050,
                converted_notes,
            )
        else:
            leak_radar_report = {"bookmarks": [], "threshold_rms": 0.0, "examined_gaps": 0}
        section_bookmarks = [
            int(round(segment["start_ms"]))
            for segment in structure_arc.get("segments", [])[1:]
            if isinstance(segment.get("start_ms"), (int, float))
            and 0 < segment["start_ms"] < structure_arc.get("duration_ms", 0)
        ]
        reference_parts = sections(reference)
        editor_values = []
        for line in reference_parts.get("Editor", []):
            key, delimiter, value = line.partition(":")
            if delimiter and key.strip().casefold() == "bookmarks":
                editor_values.extend(
                    int(item) for item in value.split(",")
                    if item.strip().isdigit()
                    and 0 < int(item.strip()) < structure_arc.get("duration_ms", 0)
                )
        all_bookmarks = sorted(set(
            editor_values + section_bookmarks + leak_radar_report["bookmarks"]
        ))
        bookmark_limit = 3 if round(len(decoded_samples) * 1000 / 22050) <= 60_000 else 10
        if len(all_bookmarks) > bookmark_limit:
            preferred = sorted(set(section_bookmarks + leak_radar_report["bookmarks"]))
            all_bookmarks = sorted(set(preferred[:bookmark_limit]))
        reference_parts["Editor"] = _set_field(
            reference_parts.get("Editor", []), "Bookmarks", ",".join(map(str, all_bookmarks)),
        )
        reference = _format_sections(reference_parts)
        output_text = export_osu(
            converted_notes,
            target_keys,
            None,
            original=reference,
            version=(
                f"V32 {options['model_variant']} · {strategy}"
                + (f" · {options['preset']}" if options["preset"] else "")
            ),
        )
        notes = converted_notes
        paragraph_guard = pre_conversion_paragraph_guard
        ranked_polish_report = copy.deepcopy(pre_conversion_ranked_report)
        output_text = export_osu(
            notes,
            target_keys,
            None,
            original=reference,
            bookmarks=all_bookmarks,
            version=(
                f"V32 {options['model_variant']} · {strategy}"
                + (f" · {options['preset']}" if options["preset"] else "")
            ),
        )
        output_text, minimum_ln_gap_report = enforce_minimum_ln_gap(
            output_text,
            division=tempo["division"],
            allow_fl_n=options["torosu_ln_mode"] == "fln",
        )
        minimum_ln_gap_report["short_long_buckets_preserved"] = (
            True
            if not (
                minimum_ln_gap_report.get("gaps_repaired")
                or minimum_ln_gap_report.get("holds_downgraded_to_taps")
            )
            else _ln_gap_repairs_preserve_short_long_buckets(
                minimum_ln_gap_report, bpm=tempo["bpm"],
            )
        )
        if native_gap_report is not None:
            minimum_ln_gap_report["pre_layout"] = native_gap_report
        notes = parse_osu(output_text)["notes"]
        final_handover = ranked_polish_report.setdefault("final_handover", {})
        final_handover["unresolved_ln_collisions"] = count_unresolved_release_collisions(
            notes,
            bpm=tempo["bpm"],
            offset_ms=tempo["offset"],
            timing_points=red_timing_points,
        )
        final_handover["final_minimum_gap_violations"] = minimum_ln_gap_report.get(
            "violations_after",
        )
        from .v32_difficulty import measure_osu_chart

        star_measurement = measure_osu_chart(output_text)
        report = validate(notes, target_keys)
        if not report["valid"]:
            raise ValueError("V32/Torosu 输出未通过结构校验：" + report["issues"][0])
        beat_ms = 60000 / tempo["bpm"]
        report["grid"] = grid_report(
            notes,
            tempo,
            timing_points=red_timing_points,
        )
        ranked_polish_report["release_metrics"] = measure_release_metrics(
            notes, bpm=tempo["bpm"], timing_points=red_timing_points,
            offset_ms=tempo["offset"], keys=target_keys,
        )
        ranked_polish_report["off_grid"] = report["grid"]["off_grid"]
        if not local_timing:
            report["grid"].update({
                "native_timing": True,
                "timing_source": timing_source,
                "validation": "native_redline_grid",
            })
        if report["grid"]["off_grid"]:
            raise ValueError(
                "V32/Torosu 输出存在未落拍物件，未保存候选："
                f"{report['grid']['off_grid']} 个端点，"
                f"最大偏差 {report['grid']['max_error_ms']}ms"
            )
        report["layout"] = layout_metrics(
            notes, target_keys, beat_ms, key_layout=key_layout,
        )
        report["review"] = review_chart(
            notes, target_keys, beat_ms, key_layout=key_layout,
        )
        report["ln_patterns"] = analyze_ln_patterns(
            notes, target_keys, beat_ms, key_layout=key_layout,
        )
        torosu_report = {
            **repair_report,
            **({"target_layout": layout_repair_report} if layout_repair_report else {}),
            "density": torosu_density,
            **({"retained_model_7k": True} if retain_model_7k else {}),
            "keep_jacks": options["torosu_keep_jacks"],
            "ln_mode": options["torosu_ln_mode"],
            "target_keys": target_keys,
            "playstyle": TOROSU_PLAYSTYLES[torosu_key_layout],
            "key_layout": key_layout,
        }
        torosu_report.update(analyze_osu_text(
            output_text,
            keys=target_keys,
            playstyle=TOROSU_PLAYSTYLES[torosu_key_layout],
        ))
        torosu_report["pill_before_postprocess"] = initial_torosu.get("pill_count", 0)
        torosu_report["pill_after_postprocess"] = torosu_report.get("pill_count", 0)
        torosu_report["playstyle"] = TOROSU_PLAYSTYLES[torosu_key_layout]
        torosu_report["key_layout"] = key_layout
        postprocess_report["anti_capsule"]["torosu_pill_before"] = initial_torosu.get("pill_count", 0)
        postprocess_report["anti_capsule"]["torosu_pill_after"] = torosu_report.get("pill_count", 0)
        report["v32"] = {
            "model_variant": inference["model_variant"],
            "model_revision": inference["model_revision"],
            "generation_strategy": strategy,
            "preset": options["preset"],
            "difficulty": options["difficulty"],
            "cfg_scale": options["cfg_scale"],
            "timeshift_bias": options["timeshift_bias"],
            "vocal_boost_mode": options["vocal_boost_mode"],
            "ranked_polish_mode": options["ranked_polish_mode"],
            "pattern_composer_mode": options["pattern_composer_mode"],
            "auto_kiai_enabled": options["auto_kiai"],
            "timing_source": timing_source,
            "timing_fallback": timing_fallback,
            "timing_generator": (
                "super" if timing_source == "v32_super" else "local_timing"
            ),
            "timing_points": len(red_timing_points),
            "ranked_structure_arc": structure_arc,
            "structure_bookmarks": section_bookmarks,
            "auto_kiai": kiai_report,
            "key_style": options["key_style"],
            "mapper_style": options["mapper_style"],
            "mapper_id": options["mapper_id"],
            "descriptors": (
                list(options["descriptors"])
                if options["descriptors"] is not None else None
            ),
            "negative_descriptors": (
                list(options["negative_descriptors"])
                if options["negative_descriptors"] is not None else None
            ),
            "year": options["year"],
            "star_measurement": star_measurement,
            "paragraph_guard": paragraph_guard,
            "fast_timing_only": fast_timing_only,
            "fast_timing_only_ignored_for_clock": not local_timing and fast_timing_only,
            "timing_confidence_gate_bypassed": bool(
                timing_gate_bypassed
            ),
            "audio_input": "original_source",
            "inference_audio_input": (
                "original_source" if vocal_boost.report.get("effective_mode") == "off"
                else vocal_boost.report.get("effective_mode", "original_source")
            ),
            "model_keycount": model_keys,
            "target_keys": target_keys,
            "device": inference.get("device") or inference.get("device_plan"),
            "fast_decoder_loop_active": bool(inference.get("fast_decoder_loop_active", False)),
            "lora_loaded": bool(inference.get("lora_loaded", False)),
            "lora_path": inference.get("lora_path"),
            "upstream_audio_preprocessing": "16 kHz mono (Mapperatorinator model input)",
            "elapsed_seconds": inference.get("elapsed_seconds"),
            "peak_rss_bytes": inference.get("peak_rss_bytes"),
            "hold_repair": hold_repair,
            "grid_snap": grid_snap,
            "minimum_ln_gap": minimum_ln_gap_report,
            "collision_cleanup": collision_cleanup,
            "pretrim_surgical_handover": pretrim_handover,
            "postprocess": postprocess_report,
            "energy_trim": trim_report,
            "energy_source": energy_source,
            "anti_inversion": inference.get("anti_inversion"),
            "vocal_anti_leak": vocal_anti_leak,
            "ranked_polish": ranked_polish_report,
            "leak_radar": {
                "enabled": options["leak_radar"],
                "bookmarks_written": len(leak_radar_report["bookmarks"]),
                "bookmarks": leak_radar_report["bookmarks"],
                "threshold_rms": leak_radar_report["threshold_rms"],
                "examined_gaps": leak_radar_report["examined_gaps"],
            },
            "separation": {
                "audio_sha256": separation_report.get("audio_sha256"),
                "model": separation_report.get("model"),
                "model_sha256": separation_report.get("model_sha256"),
                "profile": separation_report.get("profile"),
            },
            "torosu": torosu_report,
        }
        candidate = {
            "candidate_id": new_candidate_id(),
            "notes": [note.data() for note in notes],
            "settings": prefs,
            "mode": "audio",
            "report": report,
            "selection": {
                "message": (
                    (
                        f"由 Mapperatorinator {options['model_variant']} 听音分析，并经"
                        f"构型重排（{options['pattern_composer_mode']}）生成 {target_keys}K；"
                        "未经过 Torosu 键型转换，分轨 RMS 只用于裁切持续近静音的 LN 尾端。"
                    )
                    if is_sculptural_rearrange
                    else (
                        f"由 Mapperatorinator {options['model_variant']} 生成并经 Torosu "
                        f"{target_keys}K 校验；分轨 RMS 只用于裁切持续近静音的 LN 尾端。"
                    )
                ),
                "layout_origin": "mapperatorinator_v32",
                "generation_strategy": strategy,
                "preset": options["preset"],
                "model_revision": inference["model_revision"],
                "torosu": torosu_report,
                "structure": {
                    "segments": structure_arc["segments"],
                    "boundaries": sorted({
                        round(segment[key])
                        for segment in structure_arc["segments"]
                        for key in ("start_ms", "end_ms")
                    }),
                    "motif_links": structure_arc["motif_links"],
                },
            },
            "preset": options["preset"],
            "timing_source": timing_source,
            "metadata": metadata,
            "bpm": tempo["bpm"],
            "offset": tempo["offset"],
            "division": tempo["division"],
            "meter": tempo.get("meter", 4),
            "audio_shift_ms": tempo["audio_shift_ms"],
            "timing_revision": 3,
            "timing_confirmed": timing_confirmed,
            "native_timing_points": list(native_timing_points),
            "created": time.time(),
            "elapsed_seconds": inference.get("elapsed_seconds", 0.0),
            "region": None,
            "generation_origin": {"kind": "full_song_generation"},
            "event_count": len(upstream_events(notes)),
            "source_audio_sha256": source_sha256,
            "leak_radar_bookmarks": list(leak_radar_report["bookmarks"]),
        }
        if sha256_file(audio_path, cancelled=cancelled) != source_sha256:
            raise ValueError("生成期间项目音频发生变化，候选未保存")
        if cancelled():
            raise InterruptedError("已取消，原有候选已保留")
        generated_candidates = []
        if len(requested_keysets) == 1 or 7 in requested_keysets:
            generated_candidates.append(candidate)
        if len(requested_keysets) > 1 and strategy == "7k_to_torosu":
            for target_keys in requested_keysets:
                if target_keys == 7:
                    continue
                if cancelled():
                    raise InterruptedError("已取消，原有候选已保留")
                target_layout = DEFAULT_KEY_LAYOUTS[target_keys]
                target_playstyle = TOROSU_PLAYSTYLES[target_layout]
                target_sculpt_report = None
                if is_sculptural_rearrange:
                    target_notes, target_sculpt_report, repair = _run_sculptural_rearrange_with_fallback(
                        pre_conversion_notes,
                        target_keys=target_keys,
                        model_keys=model_keys,
                        options=options,
                        tempo=tempo,
                        timing_points=red_timing_points,
                        structure_report=structure_arc,
                        analysis=analysis,
                    )
                    target_post_torosu_handover = target_sculpt_report["release_handover"]
                    converted = export_osu(
                        target_notes,
                        target_keys,
                        None,
                        original=model_mother_chart,
                        version=(
                            f"V32 {options['model_variant']} · "
                            f"{options['pattern_composer_mode']} · {target_keys}K"
                        ),
                    )
                else:
                    repaired_chart, repair = _repair_native_collisions(
                        model_mother_chart, model_keys, cancelled=cancelled,
                    )
                    converted = convert_osu_text(
                        repaired_chart,
                        target_keys,
                        playstyle=target_playstyle,
                        density=torosu_density,
                        keep_jacks=options["torosu_keep_jacks"],
                        strict=True,
                        cancelled=cancelled,
                    )
                    target_notes = parse_osu(converted)["notes"]
                    target_notes, target_post_torosu_handover = _surgical_release_handover(
                        target_notes,
                        keycount=target_keys,
                        options=options,
                        tempo=tempo,
                        timing_points=red_timing_points,
                    )
                    target_notes, target_post_torosu_fallback = _resolve_lane_overlaps_on_grid(
                        target_notes,
                        keycount=target_keys,
                        tempo=tempo,
                        timing_points=red_timing_points,
                    )
                    if target_post_torosu_fallback["applied"]:
                        target_post_torosu_handover["fallback_overlap_cleanup"] = target_post_torosu_fallback
                    target_post_torosu_validation = validate(target_notes, target_keys)
                    if not target_post_torosu_validation["valid"]:
                        raise ValueError(
                            f"Torosu {target_keys}K 放手碰撞无法安全接力："
                            + target_post_torosu_validation["issues"][0]
                        )
                    converted = export_osu(
                        target_notes, target_keys, None, original=converted,
                        version=f"V32 {options['model_variant']} · {target_keys}K surgical handover",
                    )
                target_initial_torosu = analyze_osu_text(
                    converted,
                    keys=target_keys,
                    playstyle=target_playstyle,
                )
                target_postprocess_report = copy.deepcopy(pre_conversion_report)
                target_postprocess_report["post_torosu_surgical_handover"] = (
                    target_post_torosu_handover
                )
                if target_sculpt_report is not None:
                    target_ranked_composer_report = {
                        **copy.deepcopy(pre_conversion_ranked_report),
                        "mode": options["pattern_composer_mode"],
                        "status": "applied",
                        "sculptural": target_sculpt_report,
                    }
                    target_postprocess_report["mother_chart_composer"] = (
                        target_ranked_composer_report
                    )
                else:
                    target_ranked_composer_report = copy.deepcopy(
                        pre_conversion_ranked_report,
                    )
                target_structure_motifs = copy.deepcopy(
                    pre_conversion_report.get("ranked_structure_motifs", {}),
                )
                target_text = export_osu(
                    target_notes,
                    target_keys,
                    None,
                    original=reference,
                    version=(
                        f"V32 {options['model_variant']} · {strategy}"
                        + (f" · {options['preset']}" if options["preset"] else "")
                    ),
                )
                target_notes = parse_osu(target_text)["notes"]
                target_text = export_osu(
                    target_notes,
                    target_keys,
                    None,
                    original=reference,
                    bookmarks=all_bookmarks,
                    version=(
                        f"V32 {options['model_variant']} · {strategy}"
                        + (f" · {options['preset']}" if options["preset"] else "")
                    ),
                )
                target_text, target_minimum_ln_gap = enforce_minimum_ln_gap(
                    target_text,
                    division=tempo["division"],
                    allow_fl_n=options["torosu_ln_mode"] == "fln",
                )
                target_minimum_ln_gap["short_long_buckets_preserved"] = (
                    True
                    if not (
                        target_minimum_ln_gap.get("gaps_repaired")
                        or target_minimum_ln_gap.get("holds_downgraded_to_taps")
                    )
                    else _ln_gap_repairs_preserve_short_long_buckets(
                        target_minimum_ln_gap, bpm=tempo["bpm"],
                    )
                )
                target_notes = parse_osu(target_text)["notes"]
                target_star_measurement = measure_osu_chart(target_text)
                target_report = validate(target_notes, target_keys)
                if not target_report["valid"]:
                    raise ValueError(
                        f"V32/Torosu 输出未通过 {target_keys}K 结构校验："
                        + target_report["issues"][0]
                    )
                target_report["grid"] = grid_report(
                    target_notes,
                    tempo,
                    timing_points=red_timing_points,
                )
                target_ranked_polish_report = copy.deepcopy(
                    target_ranked_composer_report,
                )
                target_final_handover = target_ranked_polish_report.setdefault(
                    "final_handover", {},
                )
                target_final_handover["unresolved_ln_collisions"] = (
                    count_unresolved_release_collisions(
                        target_notes,
                        bpm=tempo["bpm"],
                        offset_ms=tempo["offset"],
                        timing_points=red_timing_points,
                    )
                )
                target_final_handover["final_minimum_gap_violations"] = (
                    target_minimum_ln_gap.get("violations_after")
                )
                target_ranked_polish_report["release_metrics"] = measure_release_metrics(
                    target_notes, bpm=tempo["bpm"], timing_points=red_timing_points,
                    offset_ms=tempo["offset"], keys=target_keys,
                )
                target_ranked_polish_report["off_grid"] = target_report["grid"]["off_grid"]
                if not local_timing:
                    target_report["grid"].update({
                        "native_timing": True,
                        "timing_source": timing_source,
                        "validation": "native_redline_grid",
                    })
                if target_report["grid"]["off_grid"]:
                    raise ValueError(
                        f"V32/Torosu {target_keys}K 输出存在未落拍物件，未保存候选："
                        f"{target_report['grid']['off_grid']} 个端点，"
                        f"最大偏差 {target_report['grid']['max_error_ms']}ms"
                    )
                target_report["layout"] = layout_metrics(
                    target_notes, target_keys, beat_ms,
                    key_layout=target_layout,
                )
                target_report["review"] = review_chart(
                    target_notes, target_keys, beat_ms,
                    key_layout=target_layout,
                )
                target_report["ln_patterns"] = analyze_ln_patterns(
                    target_notes, target_keys, beat_ms,
                    key_layout=target_layout,
                )
                target_torosu = {
                    **repair,
                    "density": torosu_density,
                    "keep_jacks": options["torosu_keep_jacks"],
                    "ln_mode": options["torosu_ln_mode"],
                    "target_keys": target_keys,
                    "playstyle": target_playstyle,
                    "key_layout": target_layout,
                    **analyze_osu_text(
                        target_text,
                        keys=target_keys,
                        playstyle=target_playstyle,
                    ),
                    "pill_before_postprocess": target_initial_torosu.get("pill_count", 0),
                }
                target_torosu["pill_after_postprocess"] = target_torosu.get("pill_count", 0)
                target_report["v32"] = copy.deepcopy(report["v32"])
                target_report["v32"]["target_keys"] = target_keys
                target_report["v32"]["star_measurement"] = target_star_measurement
                target_report["v32"]["paragraph_guard"] = pre_conversion_paragraph_guard
                target_report["v32"]["minimum_ln_gap"] = target_minimum_ln_gap
                target_report["v32"]["ranked_polish"] = target_ranked_polish_report
                target_report["v32"]["ranked_structure_motifs"] = target_structure_motifs
                target_report["v32"]["timing_source"] = timing_source
                target_report["v32"]["torosu"] = target_torosu
                target_postprocess_report["anti_capsule"]["torosu_pill_before"] = target_initial_torosu.get("pill_count", 0)
                target_postprocess_report["anti_capsule"]["torosu_pill_after"] = target_torosu.get("pill_count", 0)
                target_report["v32"]["postprocess"] = target_postprocess_report
                target_candidate = copy.deepcopy(candidate)
                target_candidate.update(
                    candidate_id=new_candidate_id(),
                    notes=[note.data() for note in target_notes],
                    settings=parameters({
                        **prefs,
                        "keys": target_keys,
                        "key_layout": target_layout,
                        "layout_engine": "torosu",
                    }),
                    report=target_report,
                    selection={
                        **candidate["selection"],
                        "message": (
                            (
                                f"复用同一次 Mapperatorinator {model_keys}K 听音推理，并经"
                                f"构型重排（{options['pattern_composer_mode']}）生成 "
                                f"{target_keys}K；未经过 Torosu 键型转换。"
                            )
                            if is_sculptural_rearrange
                            else (
                                f"复用同一次 Mapperatorinator 7K 推理，经 Torosu "
                                f"转换并校验为 {target_keys}K。"
                            )
                        ),
                        "torosu": target_torosu,
                    },
                    event_count=len(upstream_events(target_notes)),
                )
                generated_candidates.append(target_candidate)
        if not generated_candidates:
            raise ValueError("V32 未生成任何所选键数候选")
        generated_candidates.sort(key=lambda item: item["settings"]["keys"])
        state["variants"] = (
            state.get("variants", []) + generated_candidates
        )[-8:]
        state["active"] = len(state["variants"]) - 1
        state["settings"] = generated_candidates[-1]["settings"].copy()
        state["audio_shift_ms"] = tempo["audio_shift_ms"]
        candidate_ids = [item["candidate_id"] for item in generated_candidates]
        result = {
            "candidate_ids": candidate_ids,
            "keysets": [item["settings"]["keys"] for item in generated_candidates],
            "reports": [item["report"] for item in generated_candidates],
        }
        if len(generated_candidates) == 1:
            result["candidate_id"] = candidate_ids[0]
            result["report"] = generated_candidates[0]["report"]
        return complete_calibration(
            result,
            state,
            original_variants,
            task_progress,
            cancelled,
        )

    operation.options = options
    operation.cleanup = cleanup
    return operation


def register_v32_routes(
    app,
    *,
    engine,
    projects,
    submit,
    current_audio,
    requested_tempo,
    resources,
    separator=None,
    task_service=None,
):
    resources = Path(resources)
    separator = separator or Separator(resources, profile="six")
    task_service = task_service or app.extensions.get("task_service")
    app.extensions["v32_separator"] = separator
    app.extensions["v32_operation_factory"] = partial(
        build_v32_operation,
        projects=projects,
        current_audio=current_audio,
        engine=engine,
        resources=resources,
        separator=separator,
        requested_tempo=requested_tempo,
    )

    @app.get("/api/loras")
    def local_loras():
        return jsonify(items=scan_local_loras(resources))

    @app.post("/api/v32/lora-check")
    def check_lora_base():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or set(payload) != {"path", "model_variant"}:
            raise ValueError("LoRA 底座核验请求格式无效")
        lora_path = payload["path"]
        model_variant = payload["model_variant"]
        if not isinstance(lora_path, str) or not lora_path.strip():
            raise ValueError("请填写有效的 LoRA 目录路径")
        if model_variant not in ("v32", "v32-mini"):
            raise ValueError("V32 引擎类型无效")
        base_variant = _read_lora_base_model(lora_path.strip())
        return jsonify(
            base_model=base_variant,
            compatible=base_variant == model_variant,
        )

    @app.get("/api/v32/status")
    def v32_status():
        status = engine.status()
        status["separation_available"] = bool(separator.status().get("available"))
        return jsonify(status)

    def submit_v32_install():
        status = engine.status()
        if not status.get("install_available"):
            raise ValueError("当前发行包不含 V32 自动安装组件；请配置固定 Mapperatorinator 源码与运行环境")
        if task_service is None:
            raise ValueError("当前服务不支持全局后台任务")
        payload = request.get_json(silent=True)
        if payload is None:
            payload = {}
        if not isinstance(payload, dict) or set(payload) - {"use_mirrors"}:
            raise ValueError("V32 安装请求必须只包含国内镜像选项")
        use_mirrors = payload.get("use_mirrors", False)
        if type(use_mirrors) is not bool:
            raise ValueError("国内镜像选项必须为布尔值")

        def operation(_state, progress, cancelled):
            result = engine.install_runtime(
                progress=progress,
                cancelled=cancelled,
                use_mirrors=use_mirrors,
            )
            progress(100, "V32 推理环境已就绪")
            return result

        return jsonify(task_service.submit_global(
            operation,
            identity={"kind": "v32-runtime-install"},
        ))

    @app.post("/api/v32/install")
    def install_v32_global():
        return submit_v32_install()

    @app.get("/api/v32/install/<job_id>")
    def get_v32_install(job_id):
        if task_service is None:
            return jsonify(error="当前服务不支持全局后台任务"), 404
        job = task_service.get(job_id)
        if (not job or not job.get("global")
                or job.get("identity") != {"kind": "v32-runtime-install"}):
            return jsonify(error="V32 安装任务不存在"), 404
        return jsonify(job)

    @app.post("/api/projects/<pid>/v32-install")
    def install_v32_for_project(pid):
        return submit_v32_install()

    @app.post("/api/projects/<pid>/v32/generate")
    @app.post("/api/projects/<pid>/v32-generate")
    def generate_v32(pid):
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ValueError("V32 请求必须为 JSON 对象")
        operation = app.extensions["v32_operation_factory"](pid, payload)
        return submit(pid, operation, cleanup=operation.cleanup)
