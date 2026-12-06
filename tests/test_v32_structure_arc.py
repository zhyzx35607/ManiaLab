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


def test_four_stem_arc_reports_sparse_texture_change_sections_and_kiai_windows():
    # At 120 BPM and 4/4, analysis windows span four bars (8 seconds),
    # but the report only exposes larger texture-change sections.
    stems = _four_bar_stems([
        .08, .08, .3, .3, .95, .95, .08, .08,
    ])
    report = analyze_structure_arc(
        stems,
        sample_rate=1000,
        timing_points=["0,500,4,2,0,70,1,0"],
    )

    assert report["audio_source"] == "demucs_four_stem"
    assert report["timing_modified"] is False
    assert report["bars_per_window"] == 4
    assert 2 <= len(report["segments"]) < 8
    assert len(report["kiai_segments"]) == 8
    assert report["segments"][0]["start_ms"] == 0
    assert report["segments"][-1]["end_ms"] == pytest.approx(64_000)
    assert report["texture_change_boundaries"] == [
        segment["start_ms"] for segment in report["segments"][1:]
    ]
    assert all("piano_melody_rms" in row["features"] for row in report["segments"])
    assert report["motif_links"] == []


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
    assert len(report["segments"]) == 3
    assert all("piano_melody_rms" in segment["features"]
               for segment in report["segments"])
    assert any(segment["role"] == "chorus" for segment in report["kiai_segments"])


def test_moderately_lifted_realistic_peak_is_chorus_without_promoting_flat_energy():
    redline = ["0,400,4,2,0,70,1,0"]
    lifted = analyze_structure_arc(
        _four_bar_stems([.05, .05, .95, .95], seconds_per_window=6.4),
        sample_rate=1000,
        timing_points=redline,
    )
    flat = analyze_structure_arc(
        _four_bar_stems([.9] * 4, seconds_per_window=6.4),
        sample_rate=1000,
        timing_points=redline,
    )

    assert any(segment["role"] == "chorus" for segment in lifted["kiai_segments"])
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
    assert report["segments"][0]["start_ms"] == 0
    assert report["segments"][-1]["end_ms"] == 64_000
    for segment in report["segments"]:
        assert segment["duration_ms"] > 0
        assert segment["bars"] > 0
        assert segment["end_ms"] <= 64_000
    assert report["texture_change_boundaries"] == []


def test_texture_change_sections_stay_sparse_for_short_and_song_length_pure_music():
    patterns = [
        {"vocals": 0.0, "drums": .35, "bass": .08, "other": .06},
        {"vocals": 0.0, "drums": .08, "bass": .06, "other": .42},
        {"vocals": 0.0, "drums": .22, "bass": .05, "other": .18},
        {"vocals": 0.0, "drums": .06, "bass": .08, "other": .50},
        {"vocals": 0.0, "drums": .30, "bass": .05, "other": .12},
        {"vocals": 0.0, "drums": .10, "bass": .07, "other": .36},
        {"vocals": 0.0, "drums": .40, "bass": .10, "other": .04},
        {"vocals": 0.0, "drums": .07, "bass": .06, "other": .46},
    ]
    levels = [patterns[(index // 2) % len(patterns)] for index in range(23)]
    stems = _four_bar_stems(levels)
    short = analyze_structure_arc(
        stems, sample_rate=1000, timing_points=["0,500,4,2,0,70,1,0"],
        duration_ms=30_000,
    )
    full = analyze_structure_arc(
        stems, sample_rate=1000, timing_points=["0,500,4,2,0,70,1,0"],
        duration_ms=180_000,
    )

    assert len(short["texture_change_boundaries"]) <= 3
    assert 5 <= len(full["texture_change_boundaries"]) <= 10
    assert all(abs(boundary / 2_000 - round(boundary / 2_000)) < 1e-6
               for boundary in full["texture_change_boundaries"])
    assert all(segment["features"]["vocals_rms"] == 0
               for segment in full["segments"])
    assert all(segment["features"]["piano_melody_rms"] > 0
               for segment in full["segments"])


def test_kiai_bridges_four_bar_short_valley_using_piecewise_redline_clock():
    timing, report = add_kiai_timing_points(
        ["0,500,4,2,0,70,1,0", "6000,400,3,2,0,70,1,0"],
        {
            "redlines": [
                {"offset_ms": 0, "beat_ms": 500, "meter": 4},
                {"offset_ms": 6000, "beat_ms": 400, "meter": 3},
            ],
            "segments": [],
            "kiai_segments": [
                {"role": "chorus", "start_ms": 2000, "end_ms": 4000},
                {"role": "chorus", "start_ms": 8400, "end_ms": 10800},
            ],
        },
    )

    assert report["kiai_segments"] == 1
    assert report["bridged_short_gaps"] == 1
    assert report["bridged_gap_bars"] == [3.0]
    assert report["intervals"] == [{"start_ms": 2000, "end_ms": 10800}]
    assert "2000,-100,4,2,0,100,0,1" in timing
    assert "10800,-100,4,2,0,100,0,0" in timing


def test_kiai_does_not_bridge_valley_longer_than_four_bars():
    timing, report = add_kiai_timing_points(
        ["0,500,4,2,0,70,1,0"],
        {
            "redlines": [{"offset_ms": 0, "beat_ms": 500, "meter": 4}],
            "kiai_segments": [
                {"role": "chorus", "start_ms": 0, "end_ms": 4000},
                {"role": "chorus", "start_ms": 14000, "end_ms": 18000},
            ],
        },
    )

    assert report["kiai_segments"] == 2
    assert report["bridged_short_gaps"] == 0
    assert "0,-100,4,2,0,100,0,1" in timing
    assert "14000,-100,4,2,0,100,0,1" in timing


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


def test_real_spectral_v5_detects_progressive_choruses_quiet_outro_and_chroma_repeats():
    sr = 22050
    # 120 BPM, 4/4 -> 4 bars = 8.0s. Synthesize 12 windows = 96s:
    # 0-16s intro (quiet C major), 16-32s verse1 (mid A minor),
    # 32-48s chorus1 (bright loud G+D+high shimmer), 48-64s verse2 (mid A minor),
    # 64-80s chorus2 (same G+D harmony, slightly brighter), 80-96s quiet outro (quiet C major)
    def make_block(seconds: float, freqs: tuple[float, ...], amp: float, hi_amp: float = 0.0) -> np.ndarray:
        t = np.arange(int(sr * seconds), dtype=np.float32) / sr
        sig = np.zeros_like(t)
        for f in freqs:
            sig += np.sin(2 * np.pi * f * t).astype(np.float32)
        sig *= amp / max(1, len(freqs))
        if hi_amp > 0:
            # Pulsed high-band rhythm on quarter beats (2 Hz)
            pulse = np.maximum(0.0, np.sin(2 * np.pi * 2.0 * t)).astype(np.float32)
            sig += hi_amp * pulse * np.sin(2 * np.pi * 3520.0 * t).astype(np.float32)
        return sig

    mix = np.concatenate([
        make_block(16.0, (261.63, 329.63, 392.00), 0.08, 0.0),          # intro
        make_block(16.0, (220.00, 261.63, 329.63), 0.22, 0.02),         # verse1
        make_block(16.0, (392.00, 493.88, 587.33), 0.55, 0.22),         # chorus1
        make_block(16.0, (220.00, 261.63, 329.63), 0.24, 0.02),         # verse2
        make_block(16.0, (392.00, 493.88, 587.33), 0.62, 0.26),         # chorus2
        make_block(16.0, (261.63, 329.63, 392.00), 0.06, 0.0),          # outro
    ])
    report = analyze_structure_arc(
        None,
        mixed_audio=mix,
        sample_rate=sr,
        timing_points=["0,500,4,2,0,70,1,0"],
    )
    assert report["algorithm"] == "ranked_structure_arc_v5_chroma_foote"
    segs = report["segments"]
    assert segs[0]["role"] == "intro"
    assert segs[0]["target_difficulty_delta"] <= -0.30
    assert segs[-1]["role"] == "outro"
    assert segs[-1]["target_difficulty_delta"] <= -0.55
    choruses = [s for s in segs if s["role"] == "chorus"]
    assert len(choruses) >= 2
    assert choruses[-1]["is_final_chorus"] is True
    assert choruses[-1]["target_difficulty_delta"] > choruses[0]["target_difficulty_delta"]
    assert any(link.get("detection_method") == "chroma_ssm" for link in report["motif_links"])

