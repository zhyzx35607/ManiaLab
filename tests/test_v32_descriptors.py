from __future__ import annotations

import pytest

from manialab.v32_descriptors import (
    DEFAULT_NEGATIVE_DESCRIPTORS,
    DEFAULT_POSITIVE_DESCRIPTORS,
    INVERSE_DESCRIPTOR,
    KEY_STYLE_DESCRIPTORS,
    build_v32_descriptors,
    hydra_descriptor_list,
)


@pytest.mark.parametrize(
    "style,descriptor",
    [
        ("ln_release", "style/LN release"),
        ("ln_coordination", "style/LN coordination"),
        ("ln_density", "style/LN density"),
        ("ln_mixed", "style/LN mixed "),
        ("chordjack", "style/chordjack"),
        ("speedjack", "skillset/speedjack"),
        ("jumpstream", "style/jumpstream"),
        ("handstream", "style/handstream"),
        ("chordstream", "style/chordstream"),
        ("generic_hybrid", "style/generic hybrid"),
        ("technical_hybrid", "tech/technical hybrid"),
    ],
)
def test_explicit_key_styles_resolve_to_exact_upstream_vocabulary(style, descriptor):
    result = build_v32_descriptors(style)

    assert KEY_STYLE_DESCRIPTORS[style] == descriptor
    assert descriptor in result["descriptors"]
    assert result["year"] == 2024


def test_ln_mixed_trailing_space_survives_hydra_safe_serialization():
    result = build_v32_descriptors("ln_mixed")
    serialized = hydra_descriptor_list(result["descriptors"])

    assert '"style/LN mixed "' in serialized
    assert '"style/LN mixed"' not in serialized


def test_defaults_include_quality_memory_point_and_safety_descriptors():
    result = build_v32_descriptors("auto", preset="hybrid_adaptive")

    assert DEFAULT_POSITIVE_DESCRIPTORS == (
        "expression/repetition", "style/clean", "expression/progression",
    )
    assert DEFAULT_NEGATIVE_DESCRIPTORS == ("style/messy", "expression/chaotic")
    assert all(item in result["descriptors"] for item in DEFAULT_POSITIVE_DESCRIPTORS)
    assert all(item in result["negative_descriptors"] for item in DEFAULT_NEGATIVE_DESCRIPTORS)
    assert INVERSE_DESCRIPTOR in result["negative_descriptors"]
    assert result["year"] == 2024


@pytest.mark.parametrize(
    "preset,expected",
    [
        ("rice_stream", "style/mixed rice"),
        ("rice_jack", "style/chordjack"),
        ("hybrid_adaptive", "style/generic hybrid"),
        ("ln_focus", "style/LN release"),
    ],
)
def test_auto_style_follows_named_preset(preset, expected):
    result = build_v32_descriptors("auto", preset=preset)

    assert expected in result["descriptors"]
    assert result["key_style"] == "auto"


def test_symmetry_is_optional_and_fl_n_does_not_block_inverse():
    plain = build_v32_descriptors("auto")
    symmetric = build_v32_descriptors("auto", symmetrical=True)
    fln = build_v32_descriptors("ln_mixed", torosu_ln_mode="fln")

    assert "style/symmetrical" not in plain["descriptors"]
    assert symmetric["descriptors"].count("style/symmetrical") == 1
    assert INVERSE_DESCRIPTOR in plain["negative_descriptors"]
    assert INVERSE_DESCRIPTOR not in fln["negative_descriptors"]


def test_disabling_negative_filters_removes_all_automatic_negative_tags():
    result = build_v32_descriptors(
        "ln_mixed",
        negative_filters_enabled=False,
    )

    assert result["negative_descriptors"] == ()


def test_positive_selection_replaces_recommendations_without_removing_key_style():
    selected = build_v32_descriptors("ln_mixed", positive_descriptors=["style/clean"])
    all_unchecked = build_v32_descriptors("ln_mixed", positive_descriptors=[])

    assert selected["descriptors"] == ("style/clean", "style/LN mixed ")
    assert all_unchecked["descriptors"] == ("style/LN mixed ",)


@pytest.mark.parametrize("bad", ["", "style/not-a-real-style", None, 3, [], {}])
def test_unknown_or_invalid_style_is_rejected(bad):
    with pytest.raises(ValueError, match="键型风格"):
        build_v32_descriptors(bad)
