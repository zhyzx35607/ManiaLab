from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from manialab.domain import Note, export_osu, parse_osu, sections
from manialab.v32_structure_arc import analyze_structure_arc, add_kiai_timing_points


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "vendor" / "mapperatorinator" / "template.osu"


def _four_bar_stems(levels, *, sample_rate=1000, seconds_per_window=8.0):
    result = {name: [] for name in ("vocals", "drums", "bass", "other")}
    weights = {"vocals": 1.0, "drums": .8, "bass": .5, "other": .45}
    for level in levels:
        for name in result:
            amplitude = level.get(name, 0.0) if isinstance(level, dict) else level * weights[name]
            result[name].append(np.full(
                round(sample_rate * seconds_per_window), amplitude,
                dtype=np.float32,
            ))
    return {name: np.concatenate(parts) for name, parts in result.items()}


def test_four_stem_arc_classifies_sections_and_emits_advisory_repeat_links():
    # At 120 BPM and 4/4, each window spans exactly four bars (8 seconds).
    stems = _four_bar_stems([
        .08, .3, .48, .95,
        {"vocals": .002, "drums": .04, "bass": .04, "other": .04},
        .3, .48, .95, .08,
    ])
    report = analyze_structure_arc(
        stems,
        sample_rate=1000,
        timing_points=["0,500,4,2,0,70,1,0"],
    )

    assert report["audio_source"] == "demucs_four_stem"
    assert report["timing_modified"] is False
    assert report["bars_per_window"] == 4
    assert [row["role"] for row in report["segments"]] == [
        "intro", "verse", "pre_chorus", "chorus", "interlude",
        "verse", "pre_chorus", "chorus", "outro",
    ]
    assert all(row["bars"] == 4 for row in report["segments"])
    assert report["segments"][0]["start_ms"] == 0
    assert report["segments"][-1]["end_ms"] == pytest.approx(72_000)
    assert report["motif_links"]
    link = report["motif_links"][0]
    assert link["role"] in {"verse", "chorus"}
    assert link["similarity"] >= .965
    assert link["safe_for_chart_shape_review"] is True


def test_missing_or_incomplete_demucs_stems_falls_back_to_mix_envelope():
    sample_rate = 1000
    mix = np.concatenate([
        np.full(8_000, .05, dtype=np.float32),
        np.full(8_000, .8, dtype=np.float32),
        np.full(8_000, .06, dtype=np.float32),
    ])
    report = analyze_structure_arc(
        {"vocals": np.ones_like(mix)},
        mixed_audio=mix,
        sample_rate=sample_rate,
        timing_points=["0,500,4,2,0,70,1,0"],
    )
    assert report["audio_source"] == "mixed_audio_rms_fallback"
    assert [segment["features"].keys() for segment in report["segments"]] == [
        {"mix_rms", "total_rms"},
    ] * 3
    assert report["segments"][1]["role"] == "chorus"


def test_moderately_lifted_realistic_peak_is_chorus_without_promoting_flat_energy():
    redline = ["0,400,4,2,0,70,1,0"]
    lifted = analyze_structure_arc(
        _four_bar_stems([.84, .82, .95, .99, 1.0], seconds_per_window=6.4),
        sample_rate=1000,
        timing_points=redline,
    )
    flat = analyze_structure_arc(
        _four_bar_stems([.9] * 5, seconds_per_window=6.4),
        sample_rate=1000,
        timing_points=redline,
    )

    assert any(segment["role"] == "chorus" for segment in lifted["segments"])
    assert all(segment["role"] != "chorus" for segment in flat["segments"])


def test_variable_redlines_and_meters_restart_section_grid_without_crossing_clock():
    sample_rate = 1000
    mix = np.full(64_000, .3, dtype=np.float32)
    redlines = [
        "0,500,4,2,0,70,1,0",
        "16000,400,3,2,0,70,1,0",
    ]
    report = analyze_structure_arc(
        None,
        mixed_audio=mix,
        sample_rate=sample_rate,
        timing_points=redlines,
    )
    assert report["redlines"] == [
        {"offset_ms": 0, "beat_ms": 500, "meter": 4},
        {"offset_ms": 16000, "beat_ms": 400, "meter": 3},
    ]
    assert any(segment["start_ms"] == 16_000 and segment["meter"] == 3
               for segment in report["segments"])
    for segment in report["segments"]:
        assert segment["duration_ms"] > 0
        assert 0 < segment["bars"] <= 4
        assert segment["end_ms"] <= 64_000
    assert all(not (
        segment["start_ms"] < 16_000 < segment["end_ms"]
    ) for segment in report["segments"])


def test_empty_clock_fallback_validates_values_without_division_by_zero():
    audio = np.ones(1_000, dtype=np.float32)
    report = analyze_structure_arc(
        None,
        mixed_audio=audio,
        sample_rate=1000,
        timing_points=[],
        bpm=120,
        offset_ms=0,
        meter=4,
    )
    assert report["redline_count"] == 1
    assert report["segments"][0]["bars"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="BPM / Offset / Meter"):
        analyze_structure_arc(None, mixed_audio=audio, sample_rate=1000, bpm=0)


def test_kiai_insertion_preserves_authored_red_lines_and_is_idempotent():
    redlines = [
        "0,500,4,2,0,70,1,0",
        "16000,400,3,2,0,70,1,0",
    ]
    report = {"segments": [
        {"role": "intro", "start_ms": 0, "end_ms": 8_000},
        {"role": "chorus", "start_ms": 8_000, "end_ms": 16_000},
        {"role": "chorus", "start_ms": 16_000, "end_ms": 24_000},
        {"role": "verse", "start_ms": 24_000, "end_ms": 32_000},
    ], "redlines": [
        {"offset_ms": 0, "beat_ms": 500, "meter": 4},
        {"offset_ms": 16_000, "beat_ms": 400, "meter": 3},
    ]}

    first, first_report = add_kiai_timing_points(redlines, report)
    second, second_report = add_kiai_timing_points(first, report)

    assert first_report["kiai_segments"] == 1
    assert first_report["inserted_points"] == 2
    assert second == first
    assert second_report["kiai_segments"] == 1
    assert [line for line in first if line in redlines] == redlines
    assert "8000,-100,4,2,0,100,0,1" in first
    assert "23200,-100,4,2,0,100,0,0" in first
    assert "16000,500,4,2,0,70,1,0" not in first
    assert "16000,400,3,2,0,70,1,0" in first


def test_partial_tail_kiai_releases_at_nearest_previous_barline():
    timing, report = add_kiai_timing_points(
        ["381,400,4,2,0,70,1,0"],
        {
            "redlines": [{"offset_ms": 381, "beat_ms": 400, "meter": 4}],
            "segments": [{"role": "chorus", "start_ms": 25_981, "end_ms": 30_000}],
        },
    )

    assert "25981,-100,4,2,0,100,0,1" in timing
    assert "29181,-100,4,2,0,100,0,0" in timing
    assert "30000,-100,4,2,0,100,0,0" not in timing
    assert report["intervals"] == [{"start_ms": 25981, "end_ms": 29181}]
    assert report["skipped_unaligned_segments"] == 0


def test_kiai_lines_survive_standard_export_and_disabled_mode_is_byte_exact():
    authored = ["0,500,4,2,0,70,1,0"]
    structure = {"segments": [
        {"role": "chorus", "start_ms": 8_000, "end_ms": 16_000},
    ]}
    timing, _ = add_kiai_timing_points(authored, structure)
    disabled, disabled_report = add_kiai_timing_points(timing, structure, enabled=False)
    assert disabled == timing
    assert disabled_report["kiai_segments"] == 0

    base = export_osu(
        [Note(500, 500, 0)], 7, TEMPLATE,
        title="Arc fixture", artist="Unit", bpm=120, offset=0,
    )
    parts = sections(base)
    parts["TimingPoints"] = timing
    original = "\n".join(
        ["\n".join(parts.get("", ["osu file format v14"]))]
        + [f"[{name}]\n" + "\n".join(lines)
           for name, lines in parts.items() if name]
    ) + "\n"
    exported = export_osu(
        [Note(500, 500, 0)], 7, TEMPLATE,
        title="Arc fixture", artist="Unit", bpm=120, offset=0,
        original=original,
    )
    parsed = parse_osu(exported)
    assert [line for line in parsed["timing"] if line in authored] == authored
    assert "8000,-100,4,2,0,100,0,1" in parsed["timing"]
    assert "16000,-100,4,2,0,100,0,0" in parsed["timing"]


@pytest.mark.parametrize("invalid", [None, {}, {"segments": "bad"}])
def test_kiai_rejects_invalid_structure_reports(invalid):
    with pytest.raises(ValueError, match="结构报告"):
        add_kiai_timing_points(["0,500,4,2,0,70,1,0"], invalid)
