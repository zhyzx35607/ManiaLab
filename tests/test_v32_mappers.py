"""Tests for curated V32 master-mapper styles and RC8 regression fixes."""
from __future__ import annotations

import numpy as np
import pytest

from manialab.domain import Note
from manialab.mapper_metadata import effective_metadata
from manialab.v32_device import DevicePlan
from manialab.v32_engine import V32Engine
from manialab.v32_mappers import (
    V32_MAPPER_STYLES,
    list_v32_mapper_styles,
    resolve_v32_mapper_style,
)
from manialab.v32_vocal_fusion import detect_abnormal_dropouts, splice_inpainted_segment


def test_mapper_style_registry_exposes_curated_masters_with_character_notes():
    styles = list_v32_mapper_styles()
    ids = [item["id"] for item in styles]
    assert ids == ["auto", "mochineko", "syrion", "irone_osu", "carpihat"]
    for item in styles:
        assert item["label"]
        assert item["summary"]
        assert item["badge"]
    assert V32_MAPPER_STYLES["mochineko"]["mapper_id"] == 3793196
    assert V32_MAPPER_STYLES["syrion"]["mapper_id"] == 15380643
    assert V32_MAPPER_STYLES["irone_osu"]["mapper_id"] == 10678230
    assert V32_MAPPER_STYLES["carpihat"]["mapper_id"] == 10085090
    assert V32_MAPPER_STYLES["irone_osu"]["caution"]
    assert V32_MAPPER_STYLES["carpihat"]["caution"]


def test_resolve_mapper_style_validates_curated_and_custom_ids():
    assert resolve_v32_mapper_style("mochineko")["mapper_id"] == 3793196
    assert resolve_v32_mapper_style("auto")["mapper_id"] is None
    custom = resolve_v32_mapper_style(None, 1234567)
    assert custom["mapper_style"] == "custom"
    assert custom["mapper_id"] == 1234567
    with pytest.raises(ValueError, match="不支持的谱师风格"):
        resolve_v32_mapper_style("nonexistent_mapper")
    with pytest.raises(ValueError, match="正整数"):
        resolve_v32_mapper_style(None, -5)


def test_v32_engine_build_command_injects_mapper_id_and_preserves_pure_cfg(tmp_path):
    engine = V32Engine(tmp_path / "data", tmp_path)
    plan = DevicePlan(
        device="cpu", name="CPU", memory_gib=None,
        precision="fp32", fast_decoder_loop=False, max_batch_size=1, cpu_threads=4,
    )
    cmd = engine.build_command(
        model_variant="v32",
        audio_path=tmp_path / "song.wav",
        reference_chart=tmp_path / "ref.osu",
        output_dir=tmp_path / "out",
        model_directory=tmp_path / "model",
        keycount=7,
        difficulty=5.0,
        hold_note_ratio=0.5,
        device_plan=plan,
        mapper_style="mochineko",
    )
    assert "mapper_id=3793196" in cmd
    assert "cfg_scale=1.300" in cmd
    # Pure mapper CFG must NOT inject conflicting descriptors by default
    assert not any(arg.startswith("descriptors=") for arg in cmd)
    assert not any(arg.startswith("negative_descriptors=") for arg in cmd)


def test_v32_version_label_includes_master_mapper_tag():
    state = {"title": "探故知", "artist": "浅影阿", "audio": "tan.mp3"}
    variant = {
        "preset": "hybrid_adaptive",
        "settings": {"keys": 7, "torosu_density": "none"},
        "metadata": {"creator": "zhyzx35607"},
        "report": {
            "v32": {
                "model_variant": "v32",
                "generation_strategy": "7k_to_torosu",
                "difficulty": 5.0,
                "cfg_scale": 1.6,
                "mapper_style": "mochineko",
                "mapper_id": 3793196,
                "key_style": "auto",
            },
        },
    }
    meta = effective_metadata(state, variant, notes=[Note(1000, 1400, 0)], keys=7)
    assert "Mochineko" in meta["Version"]
    assert "CFG1.6" in meta["Version"]


def test_dropout_detector_catches_phantom_long_hold_spanning_high_energy_blackout():
    sr = 22050
    t = np.arange(sr * 10, dtype=np.float32) / sr
    # Loud sustained chorus across the full 10s clip
    audio = 0.25 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    # Normal notes 0-2s, then ONE 5.2s phantom LN from 2000..7200ms covering 5s of zero attacks,
    # then normal notes resume at 7200..9000ms
    notes = [
        Note(400, 400, 0),
        Note(800, 800, 1),
        Note(1200, 1200, 2),
        Note(1600, 1600, 3),
        Note(2000, 7200, 4),  # 5.2s phantom LN hiding a 5.2s onset blackout!
        Note(7200, 7200, 1),
        Note(7600, 7600, 2),
    ]
    gaps = detect_abnormal_dropouts(notes, audio, sr, duration_ms=10000, min_gap_ms=3000)
    assert len(gaps) == 1
    assert gaps[0]["phantom_hold_span"] is True
    assert gaps[0]["core_start_ms"] == 2400
    assert gaps[0]["core_end_ms"] == 7200

    # Rescuing attacks inside the core must safely clip the phantom LN and insert attacks!
    patches = [
        Note(3000, 3400, 4),  # even on the same lane as the phantom hold!
        Note(3800, 3800, 2),
        Note(4600, 5000, 4),
    ]
    merged, report = splice_inpainted_segment(
        notes, patches, keys=7, core_start_ms=2400, core_end_ms=7200,
    )
    assert report["phantom_holds_clipped"] == 1
    assert report["inserted_objects"] == 3
    starts = {n.start for n in merged}
    assert {3000, 3800, 4600}.issubset(starts)
