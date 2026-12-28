from __future__ import annotations

import json
from pathlib import Path
import sys
from types import ModuleType
from types import SimpleNamespace

import numpy as np
import pytest

from manialab.domain import Note, export_osu, sections
from manialab.v32_engine import DevicePlan, V32Engine
from scripts import v32_section_worker


def _sections():
    return [
        {
            "start_ms": 0,
            "end_ms": 8000,
            "role": "verse",
            "difficulty": 5.8,
            "hold_note_ratio": 0.42,
            "mania_column_temperature": 0.8,
        },
        {
            "start_ms": 8000,
            "end_ms": 16000,
            "role": "chorus",
            "difficulty": 6.35,
            "hold_note_ratio": 0.5,
            "mania_column_temperature": 0.86,
        },
    ]


def test_section_sequence_reuses_model_and_chains_beatmap_outputs(tmp_path):
    audio = tmp_path / "song.wav"
    chart = tmp_path / "timing.osu"
    output = tmp_path / "output"
    audio.write_bytes(b"audio")
    chart.write_text("timing", encoding="utf-8")
    output.mkdir()
    model, tokenizer, logger = object(), object(), object()
    calls = []

    def generate(args, **kwargs):
        calls.append((args, kwargs))
        destination = output / f"section-{len(calls)}.osu"
        destination.write_text(f"generated {len(calls)}", encoding="utf-8")
        return "beatmap text", destination

    inference = SimpleNamespace(
        get_default_logger=lambda: logger,
        get_config=lambda args: (args.difficulty, args.hold_note_ratio),
        generate=generate,
    )
    args = SimpleNamespace(
        difficulty=5.5,
        hold_note_ratio=0.4,
        mania_column_temperature=0.75,
        descriptors=["style/clean"],
        negative_descriptors=None,
        year=2024,
        cfg_scale=1.0,
        temperature=0.9,
        gamemode=3,
        keycount=7,
        do_sample=True,
        num_beams=1,
        use_server=False,
        train=SimpleNamespace(data=SimpleNamespace(
            types_first=False,
            add_snapping=True,
        )),
        timeshift_bias=0.4,
        lookback=0.5,
    )

    report = v32_section_worker.generate_section_sequence(
        inference,
        args,
        model,
        tokenizer,
        _sections(),
        audio_path=audio,
        reference_chart=chart,
        output_dir=output,
    )

    assert report["map"] == str(output / "section-2.osu")
    assert [item["role"] for item in report["sections"]] == ["verse", "chorus"]
    assert [call[0].difficulty for call in calls] == [5.8, 6.35]
    assert [call[0].mania_column_temperature for call in calls] == [0.8, 0.86]
    assert [call[0].temperature for call in calls] == [0.9, 0.9]
    assert [row["temperature_scope"] for row in report["sections"]] == [
        "noop_adapter_unavailable", "noop_adapter_unavailable",
    ]
    assert [call[0].start_time for call in calls] == [0, 8000]
    assert all(call[0].add_to_beatmap for call in calls)
    assert all(call[1]["model"] is model for call in calls)
    assert all(call[1]["tokenizer"] is tokenizer for call in calls)
    assert all(call[1]["timing_model"] is model for call in calls)
    assert calls[0][1]["beatmap_path"] == str(chart.resolve())
    assert calls[1][1]["beatmap_path"] == str(output / "section-1.osu")


def test_section_temperature_never_overrides_global_temperature():
    fallback = SimpleNamespace(
        temperature=0.9,
        gamemode=3,
        do_sample=True,
        num_beams=1,
        use_server=False,
        train=SimpleNamespace(data=SimpleNamespace(
            types_first=False,
            add_snapping=True,
        )),
    )
    native = SimpleNamespace(
        temperature=0.9,
        gamemode=3,
        do_sample=True,
        num_beams=1,
        use_server=False,
        train=SimpleNamespace(data=SimpleNamespace(
            types_first=True,
            add_snapping=True,
        )),
    )
    unsupported = SimpleNamespace(
        temperature=0.9,
        gamemode=3,
        do_sample=False,
        num_beams=1,
        use_server=False,
        train=SimpleNamespace(data=SimpleNamespace(
            types_first=False,
            add_snapping=True,
        )),
    )
    section = {"mania_column_temperature": 0.86}

    assert v32_section_worker._apply_section_conditions(fallback, section) == "global_default"
    assert fallback.temperature == 0.9
    assert fallback.mania_column_temperature == 0.86
    assert v32_section_worker._apply_section_conditions(native, section) == "global_default"
    assert native.temperature == 0.9
    assert v32_section_worker._apply_section_conditions(unsupported, section) == "global_default"
    assert unsupported.temperature == 0.9


def test_section_boundary_is_sanitized_and_snapped_before_next_section(tmp_path):
    audio = tmp_path / "song.wav"
    chart = tmp_path / "timing.osu"
    output = tmp_path / "output"
    audio.write_bytes(b"audio")
    timing_chart = export_osu(
        [Note(125, 125, 0, id="placeholder")],
        6,
        Path(__file__).parents[1] / "vendor" / "mapperatorinator" / "template.osu",
        audio=audio.name,
        bpm=120,
        offset=0,
        grid_division=4,
    )
    chart.write_text(timing_chart, encoding="utf-8-sig")
    output.mkdir()
    calls = []

    def generated_chart(notes, *, zero_length_hold=False):
        text = export_osu(
            notes,
            6,
            None,
            original=timing_chart,
            audio=audio.name,
        )
        if not zero_length_hold:
            return text
        parts = sections(text)
        fields = parts["HitObjects"][0].split(",")
        fields[2] = "510"
        fields[3] = "128"
        fields[5] = "510:2:0:0:0:"
        parts["HitObjects"][0] = ",".join(fields)
        from manialab.v32_charts import _format_sections
        return _format_sections(parts)

    def generate(args, **kwargs):
        calls.append((args, kwargs))
        if len(calls) == 2:
            upstream_chart = Path(args.beatmap_path).read_text(encoding="utf-8-sig")
            parsed = __import__("manialab.domain", fromlist=["parse_osu"]).parse_osu(
                upstream_chart,
            )
            assert parsed["notes"][0].start == 500
            assert parsed["notes"][0].hold is False
        destination = output / f"section-{len(calls)}.osu"
        destination.write_text(
            generated_chart(
                [Note(500, 900, 0, id=f"section-{len(calls)}")],
                zero_length_hold=(len(calls) == 1),
            ),
            encoding="utf-8-sig",
        )
        return "beatmap text", destination

    inference = SimpleNamespace(
        get_default_logger=lambda: object(),
        get_config=lambda args: (args.difficulty, args.hold_note_ratio),
        generate=generate,
    )
    args = SimpleNamespace(
        difficulty=5.5,
        hold_note_ratio=0.4,
        mania_column_temperature=0.75,
        descriptors=None,
        negative_descriptors=None,
        year=None,
        cfg_scale=1.0,
        timeshift_bias=0.4,
        lookback=0.5,
    )

    report = v32_section_worker.generate_section_sequence(
        inference,
        args,
        object(),
        object(),
        _sections(),
        audio_path=audio,
        reference_chart=chart,
        output_dir=output,
        section_cleanup={
            "bpm": 120,
            "offset_ms": 0,
            "division": 4,
            "keycount": 6,
        },
    )

    assert report["sections"][0]["boundary_cleanup"]["zero_length_holds_repaired"] == 1
    assert report["sections"][0]["boundary_cleanup"]["grid_snap"]["adjusted_objects"] == 1


def test_section_cleanup_discards_negative_time_and_out_of_range_model_objects(tmp_path):
    from manialab.domain import parse_osu

    template = Path(__file__).parents[1] / "vendor" / "mapperatorinator" / "template.osu"
    chart = export_osu(
        [Note(500, 500, 0, id="valid")],
        7,
        template,
        audio="song.wav",
        bpm=120,
        offset=0,
        grid_division=4,
    )
    from manialab.v32_charts import _format_sections

    chart_parts = sections(chart)
    chart_parts["HitObjects"].extend([
        "-1,192,750,1,0,0:0:0:0:",
        "42,192,-25,1,0,0:0:0:0:",
    ])
    chart_path = tmp_path / "generated.osu"
    chart_path.write_text(
        _format_sections(chart_parts),
        encoding="utf-8-sig",
    )

    cleaned_path, report = v32_section_worker._prepare_generated_map(
        chart_path,
        cleanup={"bpm": 120, "offset_ms": 0, "division": 4, "keycount": 7},
        label="anti-inv-1",
    )

    assert report["invalid_object_lines_dropped"] == 2
    assert len(parse_osu(cleaned_path.read_text(encoding="utf-8-sig"))["notes"]) == 1


def test_section_cleanup_falls_back_when_preserving_ln_endpoints_leaves_overlap(tmp_path):
    from manialab.v32_charts import _format_sections

    chart = export_osu(
        [Note(0, 1000, 0, id="hold"), Note(500, 500, 1, id="tap")],
        6,
        Path(__file__).parents[1] / "vendor" / "mapperatorinator" / "template.osu",
        audio="song.wav",
        bpm=120,
        offset=0,
        grid_division=4,
    )
    parts = sections(chart)
    hit_objects = parts["HitObjects"]
    first = hit_objects[0].split(",")
    second = hit_objects[1].split(",")
    first[0] = second[0] = "42"
    first[2] = "0"
    second[2] = "500"
    parts["HitObjects"] = [",".join(first), ",".join(second)]
    chart = _format_sections(parts)
    path = tmp_path / "overlap.osu"
    path.write_text(chart, encoding="utf-8-sig")

    cleaned, report = v32_section_worker._prepare_generated_map(
        path,
        cleanup={"bpm": 120, "offset_ms": 0, "division": 4, "keycount": 6},
        label="fallback",
    )
    parsed = __import__("manialab.domain", fromlist=["parse_osu"]).parse_osu(
        cleaned.read_text(encoding="utf-8-sig"),
    )

    assert report["collision_cleanup_endpoint_fallback"]["preserve_ln_endpoints"] is False
    assert __import__("manialab.domain", fromlist=["validate"]).validate(
        parsed["notes"], 6,
    )["valid"]


def test_section_passes_reuse_loaded_model_across_alternate_feed(tmp_path):
    audio = tmp_path / "song.wav"
    vocal_feed = tmp_path / "vocal.wav"
    chart = tmp_path / "timing.osu"
    output = tmp_path / "output"
    for path in (audio, vocal_feed):
        path.write_bytes(path.name.encode())
    chart.write_text("timing", encoding="utf-8")
    output.mkdir()
    model, tokenizer = object(), object()
    calls = []

    def generate(args, **kwargs):
        calls.append((args, kwargs))
        destination = output / f"pass-{len(calls)}.osu"
        destination.write_text("generated", encoding="utf-8")
        return "beatmap text", destination

    inference = SimpleNamespace(
        get_default_logger=lambda: object(),
        get_config=lambda args: (args.difficulty, args.hold_note_ratio),
        generate=generate,
    )
    args = SimpleNamespace(
        difficulty=5.5,
        hold_note_ratio=0.4,
        mania_column_temperature=0.75,
        descriptors=None,
        negative_descriptors=None,
        year=None,
        cfg_scale=1.0,
        timeshift_bias=0.4,
        lookback=0.5,
    )
    passes = [
        {"name": "main", "audio_path": str(audio), "reference_chart": str(chart),
         "sections": _sections()},
        {"name": "vocal_gap_fill", "audio_path": str(vocal_feed),
         "reference_chart": "previous", "sections": [{
             "start_ms": 0, "end_ms": 8000, "role": "vocal_gap",
             "difficulty": 4.5, "timeshift_bias": 0.8, "lookback": 0.0,
         }]},
    ]

    report = v32_section_worker.generate_section_passes(
        inference, args, model, tokenizer, passes,
        audio_path=audio, reference_chart=chart, output_dir=output,
    )

    assert [item["name"] for item in report["passes"]] == ["main", "vocal_gap_fill"]
    assert report["passes"][1]["audio_path"] == str(vocal_feed.resolve())
    assert report["passes"][1]["reference_chart"] == str(output / "pass-2.osu")
    assert calls[2][0].timeshift_bias == 0.8
    assert calls[2][0].lookback == 0.0
    assert all(call[1]["model"] is model for call in calls)
    assert all(call[1]["tokenizer"] is tokenizer for call in calls)


def test_section_passes_sanitize_and_reuse_loaded_model_for_vocal_and_dropout_repairs(tmp_path):
    rate = 22050
    audio = tmp_path / "song.wav"
    vocal_feed = tmp_path / "vocal.wav"
    chart = tmp_path / "timing.osu"
    output = tmp_path / "output"
    output.mkdir()
    for path in (audio, vocal_feed):
        path.write_bytes(path.name.encode())
    timing_chart = export_osu(
        [Note(5000, 5000, 0, id="placeholder")],
        6,
        Path(__file__).parents[1] / "vendor" / "mapperatorinator" / "template.osu",
        audio=audio.name,
        bpm=120,
        offset=0,
    )
    chart.write_text(timing_chart, encoding="utf-8-sig")
    samples_path = tmp_path / "mix.npy"
    vocals_path = tmp_path / "vocals.npy"
    samples = np.full(rate * 5, 0.1, dtype="float32")
    np.save(samples_path, samples, allow_pickle=False)
    np.save(vocals_path, samples, allow_pickle=False)
    model, tokenizer = object(), object()
    calls = []

    def osu_text(notes, *, zero_length_hold=False):
        text = export_osu(
            notes,
            6,
            None,
            original=timing_chart,
            audio=audio.name,
        )
        if not zero_length_hold:
            return text
        parts = sections(text)
        fields = parts["HitObjects"][0].split(",")
        fields[3] = "128"
        fields[5] = f"{fields[2]}:2:0:0:0:"
        parts["HitObjects"][0] = ",".join(fields)
        from manialab.v32_charts import _format_sections
        return _format_sections(parts)

    def generate(args, **kwargs):
        calls.append((args, kwargs))
        if args.lookback == 0.0:
            notes = [Note(2500, 2500, 2, id="dropout-patch")]
        elif Path(args.audio_path).resolve() == vocal_feed.resolve():
            notes = [Note(500, 900, 0, id="invalid-vocal-ln")]
        else:
            notes = [
                Note(500, 500, 0, id="main-start"),
                Note(4500, 4500, 1, id="main-end"),
            ]
        destination = Path(args.output_path) / f"generated-{len(calls)}.osu"
        destination.write_text(
            osu_text(notes, zero_length_hold=Path(args.audio_path).resolve() == vocal_feed.resolve()),
            encoding="utf-8-sig",
        )
        return "generated", destination

    inference = SimpleNamespace(
        get_default_logger=lambda: object(),
        get_config=lambda args: (args.difficulty, args.hold_note_ratio),
        generate=generate,
    )
    args = SimpleNamespace(
        difficulty=5.5,
        hold_note_ratio=0.4,
        mania_column_temperature=0.75,
        descriptors=None,
        negative_descriptors=None,
        year=None,
        cfg_scale=1.0,
        timeshift_bias=0.4,
        lookback=0.5,
    )
    report = v32_section_worker.generate_section_passes(
        inference,
        args,
        model,
        tokenizer,
        [
            {"name": "main", "audio_path": str(audio), "reference_chart": str(chart),
             "sections": [{"start_ms": 0, "end_ms": 5000, "role": "verse"}]},
            {"name": "vocal_gap_fill", "audio_path": str(vocal_feed),
             "reference_chart": str(chart),
             "sections": [{"start_ms": 0, "end_ms": 5000, "role": "vocal_gap"}]},
        ],
        audio_path=audio,
        reference_chart=chart,
        output_dir=output,
        dropout_rescue={
            "enabled": True,
            "samples_path": str(samples_path),
            "sample_rate": rate,
            "duration_ms": 5000,
            "keycount": 6,
            "timeshift_bias": 0.8,
            "vocal_merge": {
                "pass_name": "vocal_gap_fill",
                "samples_path": str(vocals_path),
                "sample_rate": rate,
                "keycount": 6,
                "bpm": 120,
                "offset_ms": 0,
                "division": 4,
            },
        },
    )

    assert report["vocal_merge"]["vocal_zero_length_holds_repaired"] == 1
    assert report["dropout_inpaint"]["execution"] == "same_loaded_model_worker"
    assert report["dropout_inpaint"]["detected_segments"] == 1
    assert report["dropout_inpaint"]["inserted_objects"] == 1
    assert len(calls) == 3
    assert all(call[1]["model"] is model for call in calls)
    assert all(call[1]["tokenizer"] is tokenizer for call in calls)
    final_chart = Path(report["map"]).read_text(encoding="utf-8-sig")
    parsed_final = __import__("manialab.domain", fromlist=["parse_osu"]).parse_osu(final_chart)
    assert any(note.start == 2500 and note.lane == 2 for note in parsed_final["notes"])


def test_worker_request_loads_model_once_for_all_passes(tmp_path, monkeypatch):
    mapper = tmp_path / "mapper"
    mapper.mkdir()
    (mapper / "inference.py").write_text("# pinned source", encoding="utf-8")
    (mapper / "configs" / "inference").mkdir(parents=True)
    audio = tmp_path / "song.wav"
    vocal_feed = tmp_path / "vocal.wav"
    chart = tmp_path / "timing.osu"
    output = tmp_path / "output"
    output.mkdir()
    for path in (audio, vocal_feed):
        path.write_bytes(path.name.encode())
    chart.write_text("timing", encoding="utf-8")

    model, tokenizer = object(), object()
    load_calls = []
    generation_calls = []
    fake_inference = ModuleType("inference")
    fake_inference.compile_args = lambda _args: None
    fake_inference.setup_inference_environment = lambda _seed: None
    fake_inference.load_model_with_server = lambda *args, **kwargs: (
        load_calls.append((args, kwargs)) or (model, tokenizer)
    )
    fake_inference.get_default_logger = lambda: object()
    fake_inference.get_config = lambda args: (args.difficulty, args.hold_note_ratio)

    def generate(args, **kwargs):
        generation_calls.append((args, kwargs))
        destination = output / f"run-{len(generation_calls)}.osu"
        destination.write_text("generated", encoding="utf-8")
        return "beatmap", destination

    fake_inference.generate = generate
    fake_config = ModuleType("config")
    fake_config.InferenceConfig = object
    fake_hydra = ModuleType("hydra")

    class _HydraContext:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    fake_hydra.initialize_config_dir = lambda **_kwargs: _HydraContext()
    fake_hydra.compose = lambda **_kwargs: object()

    class _OmegaConf:
        @staticmethod
        def structured(_schema):
            return {}

        @staticmethod
        def merge(_base, _composed):
            return {
                "model_path": "local-model",
                "train": object(),
                "device": "cpu",
                "max_batch_size": 1,
                "precision": "fp32",
                "attn_implementation": "sdpa",
                "lora_path": None,
                "gamemode": 3,
                "auto_select_gamemode_model": False,
                "fast_decoder_loop": False,
                "seed": 1,
                "difficulty": 5.5,
                "hold_note_ratio": 0.4,
                "mania_column_temperature": 0.75,
                "descriptors": None,
                "negative_descriptors": None,
                "year": None,
                "cfg_scale": 1.0,
                "timeshift_bias": 0.4,
                "lookback": 0.5,
            }

        @staticmethod
        def update(config, name, value, **_kwargs):
            config[name] = value

        @staticmethod
        def to_object(config):
            return SimpleNamespace(**config)

    fake_omegaconf = ModuleType("omegaconf")
    fake_omegaconf.OmegaConf = _OmegaConf
    monkeypatch.setitem(sys.modules, "inference", fake_inference)
    monkeypatch.setitem(sys.modules, "config", fake_config)
    monkeypatch.setitem(sys.modules, "hydra", fake_hydra)
    monkeypatch.setitem(sys.modules, "omegaconf", fake_omegaconf)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(v32_section_worker.os, "chdir", lambda _path: None)
    request_path = output / "request.json"
    request_path.write_text(json.dumps({
        "mapper_repo": str(mapper),
        "model_variant": "v32-mini",
        "config_name": "v32-mini",
        "overrides": [],
        "audio_path": str(audio),
        "reference_chart": str(chart),
        "output_dir": str(output),
        "sections": _sections(),
        "passes": [
            {"name": "main", "audio_path": str(audio), "sections": _sections()},
            {"name": "vocal_gap_fill", "audio_path": str(vocal_feed),
             "reference_chart": "previous", "sections": [{
                 "start_ms": 0, "end_ms": 8000, "role": "vocal_gap",
             }]},
        ],
    }), encoding="utf-8")

    report = v32_section_worker.run_request(request_path)

    assert len(load_calls) == 1
    assert len(generation_calls) == 3
    assert all(call[1]["model"] is model for call in generation_calls)
    assert all(call[1]["tokenizer"] is tokenizer for call in generation_calls)
    assert report["model_load_count"] == 1
    assert len(report["passes"]) == 2
    assert len(report["sections"]) == 3


@pytest.mark.parametrize(
    "sections, message",
    [
        ([], "at least one"),
        ([{"start_ms": 10, "end_ms": 10}], "time bounds"),
        ([{"start_ms": 0, "end_ms": 10}, {"start_ms": 9, "end_ms": 20}], "overlap"),
        ([{"start_ms": 0, "end_ms": 10, "difficulty": 16}], "difficulty"),
    ],
)
def test_section_sequence_rejects_invalid_ranges_and_conditions(tmp_path, sections, message):
    with pytest.raises(ValueError, match=message):
        v32_section_worker._validated_sections(sections)


def test_engine_section_interface_uses_owned_single_worker(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setenv("MANIALAB_CACHE_ROOT", str(cache))
    data_root = tmp_path / "data"
    resources = tmp_path / "resources"
    resources.mkdir()
    engine = V32Engine(data_root, resources, mapper_repo=tmp_path / "mapper")
    audio = tmp_path / "song.wav"
    chart = tmp_path / "timing.osu"
    audio.write_bytes(b"audio")
    chart.write_text("timing", encoding="utf-8")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    monkeypatch.setattr(engine, "_device_plan", lambda **_kwargs: DevicePlan(
        "cpu", "CPU", None, "fp32", False, 1, 2,
    ))
    monkeypatch.setattr(engine, "ensure_model", lambda *_args, **_kwargs: model_dir)
    monkeypatch.setattr(engine, "_seed_whisper_config_cache", lambda _env: None)
    captured = {}

    def run(command, *, log_path, **_kwargs):
        captured["command"] = command
        request = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
        captured["request"] = request
        final_map = Path(request["output_dir"]) / "final.osu"
        final_map.write_text("final", encoding="utf-8")
        (Path(request["output_dir"]) / "section-report.json").write_text(
            json.dumps({
                "map": str(final_map),
                "sections": [
                    {"index": 1, "map": str(final_map)},
                    {"index": 2, "map": str(final_map)},
                    {"index": 3, "map": str(final_map)},
                ],
                "passes": [],
                "model_load_count": 1,
            }),
            encoding="utf-8",
        )
        return {
            "log": "loaded model once",
            "elapsed_seconds": 1.25,
            "peak_rss_bytes": 1024,
            "peak_rss_mib": 0.001,
        }

    monkeypatch.setattr(engine, "_run", run)
    progress = lambda *_args: None
    result = engine.generate_sections(
        model_variant="v32-mini",
        audio_path=audio,
        reference_chart=chart,
        output_dir=tmp_path / "section-output",
        keycount=7,
        sections=_sections(),
        section_cleanup={"bpm": 120, "offset_ms": 0, "division": 4, "keycount": 7},
        difficulty=5.5,
        hold_note_ratio=0.4,
        additional_passes=[{
            "name": "vocal_gap_fill",
            "audio_path": audio,
            "reference_chart": "previous",
            "sections": [{"start_ms": 0, "end_ms": 8000, "role": "vocal_gap"}],
        }],
        progress=progress,
        cancelled=lambda: False,
        device="cpu",
    )

    assert Path(result["map"]).read_text(encoding="utf-8") == "final"
    assert result["model_load_count"] == 1
    assert captured["request"]["sections"] == _sections()
    assert captured["request"]["passes"][1]["name"] == "vocal_gap_fill"
    assert captured["request"]["passes"][1]["reference_chart"] == "previous"
    assert captured["request"]["section_cleanup"] == {
        "bpm": 120.0, "offset_ms": 0.0, "division": 4, "keycount": 7,
    }
    assert "add_to_beatmap=true" in captured["request"]["overrides"]
    assert "overwrite_reference_beatmap=false" in captured["request"]["overrides"]
    assert captured["command"][1].endswith("v32_section_worker.py")


def test_anti_inversion_rerolls_inverted_early_verse_and_weak_final_chorus(tmp_path):
    """RC13 regression: worker detects Verse1 > FinalChorus inversion and monotonically fixes both."""
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"audio")
    output = tmp_path / "output"
    output.mkdir()
    template = Path(__file__).parents[1] / "vendor" / "mapperatorinator" / "template.osu"
    timing_chart = export_osu(
        [Note(500, 500, 0, id="seed")],
        7,
        template,
        audio="song.wav",
        bpm=120,
        offset=0,
        grid_division=12,
    )
    ref_chart = tmp_path / "timing.osu"
    ref_chart.write_text(timing_chart, encoding="utf-8-sig")

    plan_sections = [
        {"start_ms": 0, "end_ms": 10000, "role": "verse", "difficulty": 3.4},
        {"start_ms": 10000, "end_ms": 20000, "role": "final_chorus", "difficulty": 4.6},
    ]
    calls = []

    def make_notes(start_ms: int, end_ms: int, step_ms: int) -> list[Note]:
        out = []
        t = start_ms + 250
        lane = 0
        while t < end_ms - 100:
            out.append(Note(t, t, lane % 7, id=f"n-{t}-{lane}"))
            lane += 1
            t += step_ms
        return out

    def generate(args, **kwargs):
        from manialab.domain import parse_osu
        calls.append((args.start_time, args.end_time, args.difficulty))
        base_notes = parse_osu(Path(args.beatmap_path).read_text(encoding="utf-8-sig"))["notes"]
        # Remove seed placeholder if at 500ms on first section
        existing = [n for n in base_notes if not (args.start_time <= n.start < args.end_time)]
        if len(calls) == 1:
            # First pass Verse 1: accidentally spikes SUPER dense (step=100ms -> 10 NPS)!
            added = make_notes(args.start_time, args.end_time, 100)
        elif len(calls) == 2:
            # First pass Final Chorus: accidentally sags SUPER sparse (step=500ms -> 2 NPS)!
            added = make_notes(args.start_time, args.end_time, 500)
        elif args.start_time == 0:
            # Re-rolled Verse 1 with lower difficulty: now calm (step=350ms -> ~2.8 NPS)!
            added = make_notes(args.start_time, args.end_time, 350)
        else:
            # Re-rolled Final Chorus with higher difficulty: now climax dense (step=125ms -> ~8 NPS)!
            added = make_notes(args.start_time, args.end_time, 125)
        merged = sorted(existing + added, key=lambda n: (n.start, n.lane))
        dest = output / f"gen-{len(calls)}.osu"
        dest.write_text(
            export_osu(merged, 7, None, original=timing_chart, audio="song.wav"),
            encoding="utf-8-sig",
        )
        return "ok", dest

    inference = SimpleNamespace(
        get_default_logger=lambda: object(),
        get_config=lambda a: (a.difficulty, a.hold_note_ratio),
        generate=generate,
        setup_inference_environment=lambda seed: None,
    )
    args = SimpleNamespace(
        difficulty=4.0, hold_note_ratio=0.4, mania_column_temperature=1.0,
        descriptors=None, negative_descriptors=None, year=None, cfg_scale=1.0,
        temperature=0.9, gamemode=3, keycount=7, do_sample=True, num_beams=1,
        use_server=False, timeshift_bias=0.4, lookback=0.5, seed=20261205,
        train=SimpleNamespace(data=SimpleNamespace(types_first=False, add_snapping=True)),
    )

    result = v32_section_worker.generate_section_passes(
        inference,
        args,
        object(),
        object(),
        [{"name": "main", "audio_path": str(audio), "reference_chart": str(ref_chart), "sections": plan_sections}],
        audio_path=audio,
        reference_chart=ref_chart,
        output_dir=output,
        anti_inversion={"enabled": True, "max_rerolls": 2, "keycount": 7},
    )

    ai = result["anti_inversion"]
    assert ai["enabled"] is True
    assert ai["inversions_detected"] == 2
    assert ai["rerolls_attempted"] == 2
    assert ai["rerolls_accepted"] == 2
    # Verse 1 was pushed down and Final Chorus was pushed up
    reroll_by_role = {r["role"]: r for r in ai["rerolls"]}
    assert reroll_by_role["verse"]["new_difficulty"] < reroll_by_role["verse"]["old_difficulty"]
    assert reroll_by_role["verse"]["after_sr"] < reroll_by_role["verse"]["before_sr"]
    assert reroll_by_role["final_chorus"]["new_difficulty"] > reroll_by_role["final_chorus"]["old_difficulty"]
    assert reroll_by_role["final_chorus"]["after_sr"] > reroll_by_role["final_chorus"]["before_sr"]


def test_anti_inversion_rerolls_front_heavy_chorus_and_weak_final_chorus(tmp_path):
    """Reproduce 《冻结》-style inversion: Chorus 1 > Chorus 2 & Final Chorus."""
    from types import SimpleNamespace
    from pathlib import Path
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "v32_section_worker_t34",
        Path(__file__).resolve().parents[1] / "scripts" / "v32_section_worker.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF")
    ref_chart = tmp_path / "ref.osu"
    ref_chart.write_text(
        "osu file format v14\n\n[General]\nMode:3\n\n[Metadata]\nTitle:T\n\n"
        "[Difficulty]\nCircleSize:7\n\n[TimingPoints]\n0,500,4,2,0,70,1,0\n\n[HitObjects]\n",
        encoding="utf-8",
    )
    output = tmp_path / "out"
    output.mkdir()

    def make_objs(start_ms: int, end_ms: int, step_ms: int) -> str:
        lines = []
        t = start_ms + 200
        lane = 0
        while t < end_ms - 200:
            x = int((lane + 0.5) * 512 / 7)
            lines.append(f"{x},192,{t},1,0,0:0:0:0:")
            t += step_ms
            lane = (lane + 1) % 7
        return "\n".join(lines)

    plan_sections = [
        {"start_ms": 0, "end_ms": 12000, "role": "chorus", "difficulty": 5.8},
        {"start_ms": 12000, "end_ms": 24000, "role": "chorus", "difficulty": 6.2},
        {"start_ms": 24000, "end_ms": 36000, "role": "final_chorus", "difficulty": 6.6},
    ]

    def generate(gen_args, *, beatmap_path, output_path, **_kwargs):
        s, e = int(gen_args.start_time), int(gen_args.end_time)
        is_reroll = "anti-inversion-ctx-" in str(beatmap_path)
        if s == 0:
            step = 350 if is_reroll else 150  # Chorus 1 too hard initially
        elif s == 12000:
            step = 180 if is_reroll else 450  # Chorus 2 too easy initially
        else:
            step = 130 if is_reroll else 320  # Final Chorus too weak initially
        prev = Path(beatmap_path).read_text(encoding="utf-8")
        out_file = Path(output_path) / f"gen_{s}_{e}_{'rr' if is_reroll else 'init'}.osu"
        out_file.write_text(prev.rstrip() + "\n" + make_objs(s, e, step) + "\n", encoding="utf-8")
        return None, str(out_file)

    inference = SimpleNamespace(
        get_default_logger=lambda: object(),
        get_config=lambda a: (a.difficulty, a.hold_note_ratio),
        generate=generate,
        setup_inference_environment=lambda seed: None,
    )
    args = SimpleNamespace(
        difficulty=6.0, hold_note_ratio=0.45, mania_column_temperature=1.0,
        descriptors=None, negative_descriptors=None, year=None, cfg_scale=1.0,
        temperature=0.9, gamemode=3, keycount=7, do_sample=True, num_beams=1,
        use_server=False, timeshift_bias=0.4, lookback=0.5, seed=20261228,
        train=SimpleNamespace(data=SimpleNamespace(types_first=False, add_snapping=True)),
    )
    result = mod.generate_section_passes(
        inference, args, object(), object(),
        [{"name": "main", "audio_path": str(audio), "reference_chart": str(ref_chart), "sections": plan_sections}],
        audio_path=audio, reference_chart=ref_chart, output_dir=output,
        anti_inversion={"enabled": True, "max_rerolls": 3, "keycount": 7},
    )
    ai = result["anti_inversion"]
    reasons = {r["reason"] for r in ai["rerolls"]}
    assert "final_chorus_not_peak" in reasons
    assert "later_chorus_easier_than_earlier" in reasons
    assert ai["rerolls_accepted"] >= 2

