"""Unit tests for ManiaLab 3.0 canonical style presets and compatibility aliases."""
import pytest

from manialab.presets import (
    DEFAULT_PRESET,
    PRESET_IDS,
    STYLE_PRESET_IDS,
    canonical_preset_id,
    get_preset,
    legacy_generation_settings,
    v32_preset_options,
)


def test_default_preset_is_ai_auto():
    assert DEFAULT_PRESET == "ai_auto"
    assert set(STYLE_PRESET_IDS) == {
        "ai_auto", "vocal_release", "tourney_release", "high_diff_release", "pop_narrative", "rhythm_percussive", "balanced",
    }
    assert PRESET_IDS == STYLE_PRESET_IDS


@pytest.mark.parametrize("alias,expected", [
    ("hybrid_adaptive", "balanced"),
    ("ln_focus", "vocal_release"),
    ("rice_stream", "rhythm_percussive"),
    ("rice_jack", "rhythm_percussive"),
    ("onset", "rhythm_percussive"),
    ("sustain", "vocal_release"),
    ("rhythm", "pop_narrative"),
])
def test_historical_aliases_resolve_to_v3_directions(alias, expected):
    assert canonical_preset_id(alias) == expected
    record = get_preset(alias)
    assert record["id"] == expected
    assert record["mode"] == "audio"


def test_remap_preset_is_rejected():
    with pytest.raises(ValueError, match="未知风格方向"):
        canonical_preset_id("torosu_remap")


def test_preset_returns_independent_records():
    first = get_preset("ai_auto")
    first["settings"]["density"] = 99
    assert get_preset("ai_auto")["settings"]["density"] != 99


def test_v32_preset_options_and_overrides():
    opts = v32_preset_options("vocal_release", keys=10, difficulty=6.4, cfg_scale=1.2)
    assert opts["preset"] == "vocal_release"
    assert opts["keys"] == 10
    assert opts["difficulty"] == 6.4
    assert opts["cfg_scale"] == 1.2
    assert 0.0 <= opts["hold_note_ratio"] <= 1.0


def test_legacy_generation_settings_returns_valid_key_layout():
    settings = legacy_generation_settings("rhythm_percussive", keys=7, density=8)
    assert settings["keys"] == 7
    assert settings["density"] == 8
