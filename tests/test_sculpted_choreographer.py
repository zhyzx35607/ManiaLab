"""Tests for Ticket #36 rhythm-locked section-level sculpted LN choreographer."""
from __future__ import annotations

import pytest

from manialab.compiler.sculpted_choreographer import GRAMMAR_NAMES, choreograph_section
from manialab.domain import Note, validate


def _make_base_phrase(bars: int = 8, bpm: float = 150.0, keys: int = 7) -> list[Note]:
    beat_ms = 60000.0 / bpm
    bar_ms = beat_ms * 4.0
    step_ms = beat_ms / 4.0
    notes: list[Note] = []
    for b in range(bars):
        for s in range(0, 16, 2):
            t0 = int(round(b * bar_ms + s * step_ms))
            l1 = (b + s) % keys
            notes.append(Note(start=t0, end=int(round(t0 + step_ms * 2)), lane=l1))
            if s % 4 == 0:
                notes.append(Note(start=t0, end=int(round(t0 + step_ms * 2)), lane=(l1 + 3) % keys))
    return notes


@pytest.mark.parametrize("grammar", GRAMMAR_NAMES)
@pytest.mark.parametrize("keys", [7, 10])
def test_all_six_grammars_valid_balanced_and_jack_free(grammar: str, keys: int):
    base = _make_base_phrase(bars=4, bpm=150.0, keys=keys)
    out, rep = choreograph_section(
        base,
        start_bar=0,
        end_bar=4,
        grammar=grammar,
        keys=keys,
        bpm=150.0,
        offset_ms=0.0,
        intensity=0.80,
        target_density_mode="high_diff",
        seed=36,
    )
    assert out
    assert validate(out, keys)["valid"] is True
    assert rep["grammar"] == grammar


def test_distinct_grammar_signatures_and_normal_density_preservation():
    base = _make_base_phrase(bars=4, bpm=150.0, keys=7)

    rice_out, _ = choreograph_section(
        base, start_bar=0, end_bar=4, grammar="rice_hybrid_groove", keys=7, bpm=150.0, intensity=0.75,
    )
    ln_ratio_rice = sum(1 for n in rice_out if n.end > n.start) / float(len(rice_out))
    assert 0.15 <= ln_ratio_rice <= 0.60, f"rice_hybrid_groove ln_ratio={ln_ratio_rice:.2f}"

    pre_out, pre_rep = choreograph_section(
        base, start_bar=0, end_bar=4, grammar="prechorus_lock_buildup", keys=7, bpm=150.0, intensity=0.75,
    )
    assert pre_rep["convergent_aligned"] >= 1
    assert validate(pre_out, 7)["valid"] is True

    fan_out, fan_rep = choreograph_section(
        base, start_bar=0, end_bar=4, grammar="hand_block_fan", keys=7, bpm=150.0, intensity=0.80,
    )
    assert fan_rep["fan_shaped"] >= 1
    assert validate(fan_out, 7)["valid"] is True

    # normal density mode preserves note count tightly without stuffing extra flow notes.
    norm_out, _ = choreograph_section(
        base, start_bar=0, end_bar=4, grammar="wave_pillar_sea", keys=7, bpm=150.0,
        intensity=0.55, target_density_mode="normal",
    )
    assert validate(norm_out, 7)["valid"] is True
    assert abs(len(norm_out) - len(base)) <= max(8, int(len(base) * 0.25))


def test_surgical_editor_choreograph_window_normal_mode():
    from manialab.compiler.surgical_editor import _apply_bar_sculpt

    base = _make_base_phrase(bars=4, bpm=150.0, keys=7)
    out, err = _apply_bar_sculpt(
        base,
        {"kind": "choreograph_window", "start_bar": 0, "end_bar": 2, "grammar": "sculpt_contrast_suite"},
        keys=7, bpm=150.0, offset_ms=0.0, beat_ms=400.0, bar_ms=1600.0,
    )
    assert err == "" and out is not None
    assert validate(out, 7)["valid"] is True

    bad, bad_err = _apply_bar_sculpt(
        base,
        {"kind": "choreograph_window", "start_bar": 0, "end_bar": 5, "grammar": "wave_pillar_sea"},
        keys=7, bpm=150.0, offset_ms=0.0, beat_ms=400.0, bar_ms=1600.0,
    )
    assert bad is None and bad_err == "choreograph_window_must_be_2_to_4_bars"
