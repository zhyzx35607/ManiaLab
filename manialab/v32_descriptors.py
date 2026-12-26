"""Curated Mapperatorinator V32 style descriptors for osu!mania charts."""
from __future__ import annotations

from collections.abc import Iterable
import json


KEY_STYLE_DESCRIPTORS = {
    "ln_release": "style/LN release",
    "ln_coordination": "style/LN coordination",
    "ln_density": "style/LN density",
    "ln_mixed": "style/LN mixed ",
    "chordjack": "style/chordjack",
    "speedjack": "skillset/speedjack",
    "jumpstream": "style/jumpstream",
    "handstream": "style/handstream",
    "chordstream": "style/chordstream",
    "generic_hybrid": "style/generic hybrid",
    "technical_hybrid": "tech/technical hybrid",
}

DEFAULT_POSITIVE_DESCRIPTORS = (
    "expression/repetition",
    "style/clean",
    "expression/progression",
)
OPTIONAL_POSITIVE_DESCRIPTORS = ("style/symmetrical",)
DEFAULT_NEGATIVE_DESCRIPTORS = (
    "style/messy",
    "expression/chaotic",
)
INVERSE_DESCRIPTOR = "gimmick/LN inverse"
V32_STYLE_YEAR = 2024

_KNOWN_DESCRIPTORS = frozenset((
    *KEY_STYLE_DESCRIPTORS.values(),
    "style/mixed rice",
    "style/vocal",
    "style/double bpm",
    "reading/overlaps",
    "expression/high contrast",
    "tech/flow",
    "tech/finger control",
    *DEFAULT_POSITIVE_DESCRIPTORS,
    *OPTIONAL_POSITIVE_DESCRIPTORS,
    *DEFAULT_NEGATIVE_DESCRIPTORS,
    INVERSE_DESCRIPTOR,
))


def _unique_descriptors(values: Iterable[str], *, field: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{field} 必须是 descriptor 字符串序列")
    try:
        items = tuple(values)
    except TypeError as error:
        raise ValueError(f"{field} 必须是 descriptor 字符串序列") from error
    if any(not isinstance(item, str) or item not in _KNOWN_DESCRIPTORS for item in items):
        raise ValueError(f"{field} 包含不支持的 V32 descriptor")
    return tuple(dict.fromkeys(items))


def build_v32_descriptors(
    key_style: str = "auto",
    *,
    preset: str = "hybrid_adaptive",
    torosu_ln_mode: str = "keep",
    symmetrical: bool = False,
    positive_descriptors: Iterable[str] | None = None,
    negative_descriptors: Iterable[str] | None = None,
    negative_filters_enabled: bool = False,
) -> dict[str, object]:
    """Resolve only explicitly selected V32 tags, leaving defaults untouched.

    Descriptor strings are returned exactly as present in the upstream
    tokenizer vocabulary. In particular, ``style/LN mixed `` has a trailing
    space which is semantically significant to the upstream lookup. ``None``
    is returned for empty inference overrides so callers can omit the Hydra
    parameter entirely instead of shifting a model's learned prefix.
    """
    if not isinstance(key_style, str) or (
            key_style != "auto" and key_style not in KEY_STYLE_DESCRIPTORS):
        raise ValueError("V32 键型风格无效")
    if torosu_ln_mode not in ("keep", "fln", "short_ln"):
        raise ValueError("Torosu LN 模式无效")
    if type(symmetrical) is not bool:
        raise ValueError("V32 对称键型选项必须为布尔值")
    if type(negative_filters_enabled) is not bool:
        raise ValueError("V32 负向屏蔽选项必须为布尔值")

    positive_selection_explicit = positive_descriptors is not None
    positives = list(
        _unique_descriptors(positive_descriptors, field="正向 descriptor")
        if positive_descriptors is not None else ()
    )
    user_negative = _unique_descriptors(
        negative_descriptors if negative_descriptors is not None else (),
        field="负向 descriptor",
    )
    if key_style != "auto":
        positives.append(KEY_STYLE_DESCRIPTORS[key_style])
    if symmetrical:
        positives.extend(OPTIONAL_POSITIVE_DESCRIPTORS)
    negatives = list(DEFAULT_NEGATIVE_DESCRIPTORS) if negative_filters_enabled else []
    if negative_filters_enabled and torosu_ln_mode != "fln":
        negatives.append(INVERSE_DESCRIPTOR)
    negatives.extend(user_negative)
    positive_items = tuple(dict.fromkeys(positives))
    negative_items = tuple(
        descriptor for descriptor in dict.fromkeys(negatives)
        if descriptor not in positive_items
    )
    return {
        "key_style": key_style,
        "descriptors": positive_items or None,
        "negative_descriptors": negative_items or None,
        "year": V32_STYLE_YEAR if positive_items else None,
        "positive_selection_explicit": positive_selection_explicit,
        "negative_selection_explicit": (
            negative_descriptors is not None or negative_filters_enabled
        ),
    }


def hydra_descriptor_list(values: Iterable[str]) -> str:
    """Encode a descriptor list as a Hydra-safe inline list expression."""
    items = _unique_descriptors(values, field="descriptor")
    return json.dumps(list(items), ensure_ascii=False, separators=(",", ":"))
