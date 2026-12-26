from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from manialab.v32_engine import DevicePlan, MODEL_SPECS, V32Engine, select_device_plan
from manialab.task_errors import UserVisibleTaskError


class FakeCuda:
    def __init__(self, *, available=True, memory_gib=6, bf16=True, name="RTX 4050"):
        self.available = available
        self.memory_gib = memory_gib
        self.bf16 = bf16
        self.name = name

    def is_available(self):
        return self.available

    def current_device(self):
        return 0

    def get_device_properties(self, _index):
        return SimpleNamespace(
            name=self.name,
            total_memory=self.memory_gib * 2**30,
        )

    def is_bf16_supported(self):
        return self.bf16


def _torch(cuda):
    return SimpleNamespace(cuda=cuda)


def test_cpu_device_plan_is_fp32_without_fast_decode(monkeypatch):
    monkeypatch.delenv("MANIALAB_V32_CPU_THREADS", raising=False)

    plan = select_device_plan(_torch(FakeCuda(available=False)), cpu_count=6)

    assert plan == DevicePlan("cpu", "CPU", None, "fp32", False, 1, 6)


def test_explicit_cpu_overrides_available_cuda():
    plan = select_device_plan(_torch(FakeCuda()), requested="cpu", cpu_threads=4)

    assert (plan.device, plan.precision, plan.fast_decoder_loop, plan.cpu_threads) == (
        "cpu", "fp32", False, 4,
    )


def test_six_gib_cuda_uses_bf16_fast_loop_and_single_safe_batch():
    plan = select_device_plan(_torch(FakeCuda(memory_gib=6)), cpu_threads=6)

    assert plan.device == "cuda"
    assert plan.name == "RTX 4050"
    assert plan.memory_gib == pytest.approx(6)
    assert plan.precision == "bf16"
    assert plan.fast_decoder_loop is True
    assert plan.max_batch_size == 1


def test_engine_production_probe_applies_six_gib_cuda_policy(tmp_path, monkeypatch):
    monkeypatch.delenv("MANIALAB_V32_CPU_THREADS", raising=False)
    engine = V32Engine(tmp_path / "data", tmp_path / "resources")
    engine._probe = lambda refresh=False: {
        "available": True,
        "cuda": True,
        "name": "RTX 4050",
        "memory_gib": 6.0,
        "bf16": True,
    }

    plan = engine._device_plan()

    assert plan.device == "cuda"
    assert plan.name == "RTX 4050"
    assert plan.precision == "bf16"
    assert plan.fast_decoder_loop is True
    assert plan.max_batch_size == 1


def test_engine_device_environment_override_can_force_cpu(tmp_path, monkeypatch):
    monkeypatch.setenv("MANIALAB_V32_DEVICE", "cpu")
    engine = V32Engine(tmp_path / "data", tmp_path / "resources")
    engine._probe = lambda refresh=False: {
        "available": True,
        "cuda": True,
        "name": "RTX 4050",
        "memory_gib": 6.0,
        "bf16": True,
    }

    plan = engine._device_plan()

    assert plan.device == "cpu"
    assert plan.precision == "fp32"
    assert plan.fast_decoder_loop is False


def test_status_reports_effective_device_override(tmp_path, monkeypatch):
    monkeypatch.setenv("MANIALAB_V32_DEVICE", "cpu")
    mapper = tmp_path / "mapper"
    mapper.mkdir()
    (mapper / "inference.py").write_text("# fixture", encoding="utf-8")
    engine = V32Engine(
        tmp_path / "data",
        tmp_path / "resources",
        mapper_repo=mapper,
    )
    engine._probe = lambda refresh=False: {
        "available": True,
        "cuda": True,
        "name": "RTX 4050",
        "memory_gib": 6.0,
        "bf16": True,
    }

    status = engine.status()

    assert status["available"] is True
    assert status["device"]["type"] == "cpu"
    assert status["device"]["precision"] == "fp32"
    assert status["device"]["fast_decoder_loop"] is False


def test_status_marks_unavailable_explicit_cuda_override(tmp_path, monkeypatch):
    monkeypatch.setenv("MANIALAB_V32_DEVICE", "cuda")
    mapper = tmp_path / "mapper"
    mapper.mkdir()
    (mapper / "inference.py").write_text("# fixture", encoding="utf-8")
    engine = V32Engine(
        tmp_path / "data",
        tmp_path / "resources",
        mapper_repo=mapper,
    )
    engine._probe = lambda refresh=False: {
        "available": True,
        "cuda": False,
    }

    status = engine.status()

    assert status["available"] is False
    assert "没有可用 CUDA" in status["device_override_error"]


def test_small_cuda_without_bf16_uses_fp16():
    plan = select_device_plan(
        _torch(FakeCuda(memory_gib=6, bf16=False)),
        cpu_threads=2,
    )

    assert plan.precision == "fp16"
    assert plan.fast_decoder_loop is True
    assert plan.max_batch_size == 1


def test_cuda_memory_policy_scales_batch_conservatively():
    assert select_device_plan(
        _torch(FakeCuda(memory_gib=10)),
    ).max_batch_size == 2
    assert select_device_plan(
        _torch(FakeCuda(memory_gib=16)),
    ).max_batch_size == 4


def test_explicit_cuda_requires_available_device():
    with pytest.raises(ValueError, match="没有可用 CUDA"):
        select_device_plan(
            _torch(FakeCuda(available=False)),
            requested="cuda",
        )


def test_command_selects_both_model_variants_and_forwards_controls(tmp_path):
    engine = V32Engine(
        tmp_path / "data",
        tmp_path / "resources",
        mapper_repo=tmp_path / "mapper",
        python=tmp_path / "python.exe",
    )
    lora = tmp_path / "lora"
    lora.mkdir()
    (lora / "adapter_config.json").write_text("{}", encoding="utf-8")
    (lora / "adapter_model.safetensors").write_bytes(b"adapter")
    plan = DevicePlan("cuda", "RTX 4050", 6.0, "bf16", True, 1, 6)

    for variant, config in (("v32", "v32"), ("v32-mini", "v32-mini")):
        command = engine.build_command(
            model_variant=variant,
            audio_path=tmp_path / "song.wav",
            reference_chart=tmp_path / "timing.osu",
            output_dir=tmp_path / f"out-{variant}",
            keycount=7,
            difficulty=15,
            cfg_scale=2.4,
            hold_note_ratio=0.55,
            mania_column_temperature=0.7,
            lora_path=lora,
            device_plan=plan,
            start_ms=1000,
            end_ms=31000,
        )
        joined = " ".join(command)

        assert f"--config-name {config}" in joined
        assert engine.model_directory(variant).as_posix() in joined
        assert "device=cuda" in command
        assert "precision=bf16" in command
        assert "fast_decoder_loop=true" in command
        assert "max_batch_size=1" in command
        assert "gamemode=3" in command
        assert "auto_select_gamemode_model=false" in command
        assert "keycount=7" in command
        assert "difficulty=15.000" in command
        assert "cfg_scale=2.400" in command
        assert "hold_note_ratio=0.5500" in command
        assert "mania_column_temperature=0.700" in command
        assert "start_time=1000" in command
        assert "end_time=31000" in command
        assert "hydra.run.dir=" in " ".join(command)
        assert any(arg.startswith("lora_path=") for arg in command)
        assert MODEL_SPECS[variant]["revision"][:7] in str(engine.model_directory(variant))
        assert "super_timing=false" in command
        assert "super_timing_fast_loop=false" in command
        assert not any(item.startswith("timer_iterations=") for item in command)
        assert "resnap_events=true" in command
        assert "in_context=[TIMING]" in command
        assert "output_type=[MAP]" in command


def test_timing_source_defaults_to_locked_local_context_and_keeps_optional_super(tmp_path):
    engine = V32Engine(
        tmp_path / "data", tmp_path / "resources",
        mapper_repo=tmp_path / "mapper", python=tmp_path / "python.exe",
    )
    base = dict(
        model_variant="v32-mini",
        audio_path=tmp_path / "song.wav",
        reference_chart=tmp_path / "timing.osu",
        output_dir=tmp_path / "output",
        keycount=7,
        difficulty=5.5,
        hold_note_ratio=0.3,
    )
    cpu = DevicePlan("cpu", "CPU", None, "fp32", False, 1, 6)
    gpu = DevicePlan("cuda", "RTX 4050", 6.0, "bf16", True, 1, 6)

    local_default = engine.build_command(**base, device_plan=cpu)
    assert "in_context=[TIMING]" in local_default
    assert "output_type=[MAP]" in local_default
    assert "super_timing=false" in local_default
    assert "super_timing_fast_loop=false" in local_default
    assert "resnap_events=true" in local_default
    assert not any(item.startswith("timer_iterations=") for item in local_default)
    assert "auto_select_gamemode_model=false" in local_default

    gpu_local_default = engine.build_command(**base, device_plan=gpu)
    assert "in_context=[TIMING]" in gpu_local_default
    assert "output_type=[MAP]" in gpu_local_default
    assert "super_timing=false" in gpu_local_default
    assert "super_timing_fast_loop=false" in gpu_local_default

    gpu_parallel = DevicePlan("cuda", "RTX 4050", 10.0, "bf16", True, 2, 6)
    super_timing = engine.build_command(
        **base, device_plan=gpu_parallel, timing_source="v32_super",
    )
    assert "in_context=[NONE]" in super_timing
    assert "output_type=[TIMING,MAP]" in super_timing
    assert "super_timing=true" in super_timing
    assert "timer_iterations=6" in super_timing
    assert "super_timing_fast_loop=false" in super_timing
    assert "max_batch_size=2" in super_timing

    octave_fallback = engine.build_command(
        **base, device_plan=cpu, timing_source="v32_auto", auto_timing_fallback=True,
    )
    assert "in_context=[NONE]" in octave_fallback
    assert "output_type=[TIMING,MAP]" in octave_fallback
    assert "super_timing=true" in octave_fallback
    assert "timer_iterations=1" in octave_fallback
    assert "resnap_events=true" in octave_fallback

    manual = engine.build_command(
        **base, device_plan=cpu, timing_source="manual",
    )
    assert "in_context=[TIMING]" in manual
    assert "output_type=[MAP]" in manual
    assert "super_timing=false" in manual
    assert "super_timing_fast_loop=false" in manual
    assert "resnap_events=true" in manual

    local_timing = engine.build_command(
        **base, device_plan=cpu, timing_source="local_timing",
    )
    assert local_timing == manual


def test_timing_source_is_validated_and_defaults_to_local_manual():
    options = V32Engine.validate_options(
        model_variant="v32-mini",
        generation_strategy="native",
        torosu_density="none",
        difficulty=5.5,
        hold_note_ratio=0.3,
        mania_column_temperature=1.0,
        lora_path=None,
        keys=7,
    )

    super_options = V32Engine.validate_options(
        model_variant="v32-mini",
        generation_strategy="native",
        torosu_density="none",
        difficulty=5.5,
        hold_note_ratio=0.3,
        mania_column_temperature=1.0,
        lora_path=None,
        keys=7,
        timing_source="v32_super",
    )
    local_options = V32Engine.validate_options(
        model_variant="v32-mini",
        generation_strategy="native",
        torosu_density="none",
        difficulty=5.5,
        hold_note_ratio=0.3,
        mania_column_temperature=1.0,
        lora_path=None,
        keys=7,
        timing_source="local_timing",
    )
    assert super_options["timing_source"] == "v32_super"
    assert local_options["timing_source"] == "manual"
    assert options["timing_source"] == "manual"
    assert options["timeshift_bias"] == 0.4
    assert options["lookback"] is None
    with pytest.raises(ValueError, match="timing_source"):
        V32Engine.validate_options(
            model_variant="v32-mini",
            generation_strategy="native",
            torosu_density="none",
            difficulty=5.5,
            hold_note_ratio=0.3,
            mania_column_temperature=1.0,
            lora_path=None,
            keys=7,
            timing_source="fast_timing",
        )


def test_timeshift_bias_and_local_lookback_are_forwarded_to_hydra(tmp_path):
    engine = V32Engine(
        tmp_path / "data", tmp_path / "resources",
        mapper_repo=tmp_path / "mapper", python=tmp_path / "python.exe",
    )
    base = dict(
        model_variant="v32-mini",
        audio_path=tmp_path / "song.wav",
        reference_chart=tmp_path / "timing.osu",
        output_dir=tmp_path / "output",
        keycount=7,
        difficulty=5.5,
        hold_note_ratio=0.3,
        device_plan=DevicePlan("cpu", "CPU", None, "fp32", False, 1, 6),
    )

    default = engine.build_command(**base)
    assert "timeshift_bias=0.400" in default
    assert not any(item.startswith("lookback=") for item in default)

    local_repair = engine.build_command(
        **base, timeshift_bias=1.5, lookback=0.0,
        start_ms=1000, end_ms=5000,
    )
    assert "timeshift_bias=1.500" in local_repair
    assert "lookback=0.000" in local_repair
    assert "start_time=1000" in local_repair
    assert "end_time=5000" in local_repair

    options = V32Engine.validate_options(
        model_variant="v32-mini",
        generation_strategy="native",
        torosu_density="none",
        difficulty=5.5,
        hold_note_ratio=0.3,
        mania_column_temperature=1.0,
        lora_path=None,
        keys=7,
        timeshift_bias=-0.5,
        lookback=0.8,
    )
    assert options["timeshift_bias"] == -0.5
    assert options["lookback"] == 0.8


@pytest.mark.parametrize(
    "values",
    [
        {"timeshift_bias": -0.6},
        {"timeshift_bias": 1.6},
        {"timeshift_bias": 0.45},
        {"timeshift_bias": True},
        {"timeshift_bias": float("nan")},
        {"lookback": -0.1},
        {"lookback": 0.9},
        {"lookback": True},
        {"lookback": float("inf")},
    ],
)
def test_timeshift_bias_and_lookback_reject_invalid_values(values):
    options = {
        "model_variant": "v32-mini",
        "generation_strategy": "native",
        "torosu_density": "none",
        "difficulty": 5.5,
        "hold_note_ratio": 0.3,
        "mania_column_temperature": 1.0,
        "lora_path": None,
        "keys": 7,
    }
    options.update(values)
    with pytest.raises(ValueError, match="timeshift_bias|lookback"):
        V32Engine.validate_options(**options)


def test_command_forwards_native_descriptors_negative_tags_year_and_cfg(tmp_path):
    engine = V32Engine(
        tmp_path / "data", tmp_path / "resources",
        mapper_repo=tmp_path / "mapper", python=tmp_path / "python.exe",
    )
    plan = DevicePlan("cuda", "RTX 4050", 6.0, "bf16", True, 1, 6)
    descriptors = (
        "expression/repetition", "style/clean", "expression/progression",
        "style/LN mixed ",
    )
    negatives = ("style/messy", "expression/chaotic", "gimmick/LN inverse")
    command = engine.build_command(
        model_variant="v32",
        audio_path=tmp_path / "song.wav",
        reference_chart=tmp_path / "timing.osu",
        output_dir=tmp_path / "out",
        keycount=10,
        difficulty=7.5,
        hold_note_ratio=0.55,
        cfg_scale=1.6,
        device_plan=plan,
        descriptors=descriptors,
        negative_descriptors=negatives,
        year=2024,
    )

    def override(name):
        value = next(item.split("=", 1)[1] for item in command if item.startswith(name + "="))
        return json.loads(value)

    assert "cfg_scale=1.600" in command
    assert "year=2024" in command
    assert override("descriptors") == list(descriptors)
    assert override("negative_descriptors") == list(negatives)


def test_command_omits_unselected_tags_and_year_but_keeps_explicit_base_style(tmp_path):
    engine = V32Engine(
        tmp_path / "data", tmp_path / "resources",
        mapper_repo=tmp_path / "mapper", python=tmp_path / "python.exe",
    )
    common = {
        "model_variant": "v32-mini",
        "audio_path": tmp_path / "song.wav",
        "reference_chart": tmp_path / "timing.osu",
        "output_dir": tmp_path / "out",
        "keycount": 7,
        "difficulty": 5.5,
        "hold_note_ratio": 0.3,
        "device_plan": DevicePlan("cpu", "CPU", None, "fp32", False, 1, 6),
    }

    default_command = engine.build_command(**common)
    selected_command = engine.build_command(**common, key_style="ln_release")
    selected_descriptors = next(
        item.split("=", 1)[1] for item in selected_command
        if item.startswith("descriptors=")
    )

    assert not any(
        item.startswith(("descriptors=", "negative_descriptors=", "year="))
        for item in default_command
    )
    assert json.loads(selected_descriptors) == ["style/LN release"]
    assert "year=2024" in selected_command


def test_command_lora_suppresses_tags_even_when_passed_directly(tmp_path):
    engine = V32Engine(
        tmp_path / "data", tmp_path / "resources",
        mapper_repo=tmp_path / "mapper", python=tmp_path / "python.exe",
    )
    lora = tmp_path / "adapter"
    lora.mkdir()
    (lora / "adapter_config.json").write_text("{}", encoding="utf-8")
    (lora / "adapter_model.safetensors").write_bytes(b"adapter")
    command = engine.build_command(
        model_variant="v32-mini", audio_path=tmp_path / "song.wav",
        reference_chart=tmp_path / "timing.osu", output_dir=tmp_path / "out",
        keycount=7, difficulty=5.5, hold_note_ratio=0.3,
        device_plan=DevicePlan("cpu", "CPU", None, "fp32", False, 1, 6),
        lora_path=lora, key_style="ln_release",
        descriptors=["style/LN release"],
        negative_descriptors=["style/messy"], year=2024,
    )

    assert not any(
        item.startswith(("descriptors=", "negative_descriptors=", "year="))
        for item in command
    )


def test_engine_defaults_to_preset_descriptors_and_conservative_cfg():
    options = V32Engine.validate_options(
        model_variant="v32-mini",
        generation_strategy="7k_to_torosu",
        torosu_density="dense",
        difficulty=5.5,
        hold_note_ratio=0.3,
        mania_column_temperature=1.0,
        lora_path=None,
        keys=10,
        preset="ln_focus",
    )

    assert options["cfg_scale"] == 1.0
    assert options["year"] is None
    assert options["descriptors"] is None
    assert options["negative_descriptors"] is None

    explicit_style = V32Engine.validate_options(
        model_variant="v32-mini",
        generation_strategy="7k_to_torosu",
        torosu_density="dense",
        difficulty=5.5,
        hold_note_ratio=0.3,
        mania_column_temperature=1.0,
        lora_path=None,
        keys=10,
        key_style="ln_release",
    )
    assert explicit_style["cfg_scale"] == 1.5
    assert explicit_style["descriptors"] == ("style/LN release",)
    assert explicit_style["negative_descriptors"] is None
    assert explicit_style["year"] == 2024


def test_explicit_positive_selection_adds_only_selected_tags_and_year():
    options = V32Engine.validate_options(
        model_variant="v32-mini",
        generation_strategy="native",
        torosu_density="none",
        difficulty=5.5,
        hold_note_ratio=0.3,
        mania_column_temperature=1.0,
        lora_path=None,
        keys=7,
        positive_descriptors=["style/clean"],
    )

    assert options["descriptors"] == ("style/clean",)
    assert options["negative_descriptors"] is None
    assert options["year"] == 2024


def test_lora_suppresses_implicit_or_user_descriptor_overrides_by_default(tmp_path):
    lora = tmp_path / "adapter"
    lora.mkdir()
    (lora / "adapter_config.json").write_text("{}", encoding="utf-8")
    (lora / "adapter_model.safetensors").write_bytes(b"adapter")
    values = {
        "model_variant": "v32-mini",
        "generation_strategy": "native",
        "torosu_density": "none",
        "difficulty": 5.5,
        "hold_note_ratio": 0.3,
        "mania_column_temperature": 1.0,
        "lora_path": lora,
        "keys": 7,
        "key_style": "ln_release",
        "positive_descriptors": ["style/clean"],
        "negative_filters_enabled": True,
        "year": 2024,
    }

    protected = V32Engine.validate_options(**values)
    forced = V32Engine.validate_options(**values, force_lora_descriptors=True)

    assert protected["descriptors"] is None
    assert protected["negative_descriptors"] is None
    assert protected["year"] is None
    assert forced["descriptors"] == ("style/clean", "style/LN release")
    assert forced["negative_descriptors"] == (
        "style/messy", "expression/chaotic", "gimmick/LN inverse",
    )
    assert forced["year"] == 2024


@pytest.mark.parametrize(
    "values,message",
    [
        ({"year": 2023}, "year=2024"),
        ({"descriptors": ["style/not-real"]}, "不支持的 V32 descriptor"),
        ({"negative_descriptors": "style/messy"}, "descriptor 字符串序列"),
        ({"key_style": "not-a-style"}, "键型风格"),
    ],
)
def test_engine_rejects_unsafe_or_invalid_descriptor_inputs(values, message):
    options = {
        "model_variant": "v32-mini",
        "generation_strategy": "native",
        "torosu_density": "none",
        "difficulty": 5.5,
        "hold_note_ratio": 0.3,
        "mania_column_temperature": 1.0,
        "lora_path": None,
        "keys": 10,
    }
    options.update(values)
    with pytest.raises(ValueError, match=message):
        V32Engine.validate_options(**options)


def test_hydra_paths_keep_unicode_and_escape_quotes(tmp_path):
    engine = V32Engine(
        tmp_path / "data", tmp_path / "resources",
        mapper_repo=tmp_path / "mapper", python=tmp_path / "python.exe",
    )
    unicode_dir = tmp_path / "\u8fb9\u7f18\u4e0b\u8f7d" / "ManiaLab \u8bd5\u7528"
    unicode_dir.mkdir(parents=True)
    audio = Path(str(unicode_dir / "\u6b4c\u66f2.wav").replace(
        "\u6b4c\u66f2.wav", '\u6b4c "demo".wav',
    ))
    chart = unicode_dir / "timing.osu"
    output = unicode_dir / "\u8f93\u51fa"
    command = engine.build_command(
        model_variant="v32-mini", audio_path=audio, reference_chart=chart,
        output_dir=output, keycount=7, difficulty=8,
        hold_note_ratio=0.5, device_plan=DevicePlan("cpu", "CPU", None, "fp32", False, 1, 2),
    )

    audio_override = next(value for value in command if value.startswith("audio_path="))
    decoded_path = json.loads(audio_override.split("=", 1)[1])
    assert "\u8fb9\u7f18\u4e0b\u8f7d" in decoded_path
    assert "ManiaLab \u8bd5\u7528" in decoded_path
    assert '\u6b4c "demo".wav' in decoded_path


def test_command_disables_cuda_fast_loop_for_cpu(tmp_path):
    engine = V32Engine(
        tmp_path / "data",
        tmp_path / "resources",
        mapper_repo=tmp_path / "mapper",
        python=tmp_path / "python.exe",
    )
    command = engine.build_command(
        model_variant="v32",
        audio_path=tmp_path / "song.wav",
        reference_chart=tmp_path / "timing.osu",
        output_dir=tmp_path / "out",
        keycount=10,
        difficulty=5.5,
        hold_note_ratio=0.55,
        device_plan=DevicePlan("cpu", "CPU", None, "fp32", False, 1, 6),
    )

    assert "device=cpu" in command
    assert "precision=fp32" in command
    assert "fast_decoder_loop=false" in command
    assert "max_batch_size=1" in command


@pytest.mark.parametrize(
    "strategy,keys,model_keys,target_keys",
    [
        ("7k_to_torosu", 6, 7, 6),
        ("7k_to_torosu", 7, 7, 7),
        ("7k_to_torosu", 8, 7, 8),
        ("7k_to_torosu", 9, 7, 9),
        ("7k_to_torosu", 10, 7, 10),
        ("native", 6, 6, 6),
        ("native", 10, 10, 10),
        ("7k_to_torosu_10k", 10, 7, 10),
        ("native_10k", 10, 10, 10),
    ],
)
def test_options_support_all_6_to_10k_modes_and_legacy_strategy_aliases(
    strategy, keys, model_keys, target_keys,
):
    options = V32Engine.validate_options(
        model_variant="v32-mini",
        generation_strategy=strategy,
        torosu_density="dense",
        difficulty=5.5,
        hold_note_ratio=0.12,
        mania_column_temperature=1.0,
        lora_path=None,
        keys=keys,
        torosu_keep_jacks=strategy != "7k_to_torosu",
        preset="rice_stream",
    )

    assert options["model_keycount"] == model_keys
    assert options["keys"] == target_keys
    assert options["preset"] == "rhythm_percussive"


def test_engine_normalizes_legacy_preset_names():
    options = V32Engine.validate_options(
        model_variant="v32-mini",
        generation_strategy="native_10k",
        torosu_density="none",
        difficulty=5.5,
        hold_note_ratio=0.55,
        mania_column_temperature=1.0,
        lora_path=None,
        preset="balanced",
    )

    assert options["preset"] == "balanced"


@pytest.mark.parametrize(
    "values,message",
    [
        ({"keys": 5}, "6–10"),
        ({"keys": 11}, "6–10"),
        ({"keys": 6, "generation_strategy": "native_10k"}, "固定为 10K"),
        ({"keys": 7, "generation_strategy": "7k_to_torosu_10k"}, "固定为 10K"),
        ({"torosu_keep_jacks": 1}, "布尔值"),
        ({"torosu_density": "invalid"}, "Torosu 密度"),
        ({"torosu_ln_mode": "invalid"}, "Torosu LN 模式"),
    ],
)
def test_options_reject_invalid_target_keycount_or_torosu_parameters(values, message):
    options = {
        "model_variant": "v32-mini",
        "generation_strategy": "native",
        "torosu_density": "none",
        "difficulty": 5.5,
        "hold_note_ratio": 0.55,
        "mania_column_temperature": 1.0,
        "lora_path": None,
        "keys": 10,
    }
    options.update(values)

    with pytest.raises(ValueError, match=message):
        V32Engine.validate_options(**options)


@pytest.mark.parametrize("keys", [6, 7, 8, 9, 10])
def test_command_build_supports_v32_keycount_tokens_across_6_to_10k(tmp_path, keys):
    engine = V32Engine(
        tmp_path / "data",
        tmp_path / "resources",
        mapper_repo=tmp_path / "mapper",
        python=tmp_path / "python.exe",
    )
    command = engine.build_command(
        model_variant="v32-mini",
        audio_path=tmp_path / "song.wav",
        reference_chart=tmp_path / "timing.osu",
        output_dir=tmp_path / "output",
        keycount=keys,
        difficulty=4.0,
        hold_note_ratio=0.2,
        device_plan=DevicePlan("cpu", "CPU", None, "fp32", False, 1, 6),
    )

    assert f"keycount={keys}" in command
    assert f"circle_size={keys}" in command


@pytest.mark.parametrize(
    "options, message",
    [
        ({"model_variant": "v31"}, "模型版本"),
        ({"generation_strategy": "unknown"}, "生成策略"),
        ({"torosu_density": "sparse"}, "Torosu 密度"),
        ({"difficulty": 15.1}, "difficulty"),
        ({"cfg_scale": 0.49}, "cfg_scale"),
        ({"cfg_scale": 1.05}, "cfg_scale"),
        ({"cfg_scale": 3.1}, "cfg_scale"),
        ({"hold_note_ratio": 0.86}, "hold_note_ratio"),
        ({"mania_column_temperature": 2.1}, "mania_column_temperature"),
        ({"device": "mps"}, "device"),
    ],
)
def test_generation_options_are_validated(tmp_path, options, message):
    values = {
        "model_variant": "v32",
        "generation_strategy": "7k_to_torosu_10k",
        "torosu_density": "dense",
        "difficulty": 5.5,
        "hold_note_ratio": 0.55,
        "mania_column_temperature": 0.8,
        "lora_path": None,
        "device": "auto",
    }
    values.update(options)

    with pytest.raises(ValueError, match=message):
        V32Engine.validate_options(**values)


def test_validate_and_build_command_allow_null_difficulty_and_hold_note_ratio(tmp_path):
    from manialab.media_cache import v32_skeleton_key

    validated = V32Engine.validate_options(
        model_variant="v32",
        generation_strategy="7k_to_torosu",
        torosu_density="none",
        difficulty=None,
        hold_note_ratio=None,
        keys=7,
    )
    assert validated["difficulty"] is None
    assert validated["hold_note_ratio"] is None

    engine = V32Engine(
        tmp_path / "data",
        tmp_path / "resources",
        mapper_repo=tmp_path / "mapper",
        python=tmp_path / "python.exe",
    )
    command = engine.build_command(
        model_variant="v32",
        audio_path=tmp_path / "song.wav",
        reference_chart=tmp_path / "timing.osu",
        output_dir=tmp_path / "output",
        keycount=7,
        difficulty=None,
        hold_note_ratio=None,
        device_plan=DevicePlan("cpu", "CPU", None, "fp32", False, 1, 6),
    )
    assert "difficulty=null" in command
    assert "hold_note_ratio=null" in command

    k_none = v32_skeleton_key(
        model_variant="v32", model_keys=7, bpm=86.0, offset_ms=0.0, division=4,
        timing_source="local_timing", difficulty=None, hold_note_ratio=None,
        vocal_boost_mode="demucs", musical_grid=True,
    )
    k_num = v32_skeleton_key(
        model_variant="v32", model_keys=7, bpm=86.0, offset_ms=0.0, division=4,
        timing_source="local_timing", difficulty=5.5, hold_note_ratio=0.42,
        vocal_boost_mode="demucs", musical_grid=False,
    )
    assert k_none != k_num


def test_lora_path_requires_native_adapter_files(tmp_path):
    lora = tmp_path / "lora"
    lora.mkdir()
    options = {
        "model_variant": "v32",
        "generation_strategy": "native_10k",
        "torosu_density": "none",
        "difficulty": 5.5,
        "hold_note_ratio": 0.55,
        "mania_column_temperature": 0.8,
        "lora_path": lora,
    }

    with pytest.raises(ValueError, match="LoRA 目录缺少"):
        V32Engine.validate_options(**options)

    (lora / "adapter_config.json").write_text("{}", encoding="utf-8")
    (lora / "adapter_model.safetensors").write_bytes(b"adapter")
    assert V32Engine.validate_options(**options)["lora_path"] == lora.resolve()


def test_runtime_environment_uses_configured_roots_without_creating_them(tmp_path, monkeypatch):
    root = tmp_path / "data"
    cache = tmp_path / "cache"
    temporary = tmp_path / "temp"
    engine = V32Engine(root, tmp_path / "resources", python=tmp_path / "missing.exe")

    for name in ("HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE", "TORCH_HOME",
                 "TORCHINDUCTOR_CACHE_DIR", "XDG_CACHE_HOME", "PIP_CACHE_DIR",
                 "UV_CACHE_DIR", "TMP", "TEMP", "TMPDIR",
                 "MANIALAB_CACHE_ROOT", "MANIALAB_TEMP_ROOT"):
        monkeypatch.delenv(name, raising=False)
    env = engine._runtime_environment()

    assert env["HF_HOME"] == str((root / "cache" / "huggingface").resolve())
    assert env["TORCH_HOME"] == str((root / "cache" / "torch").resolve())
    assert env["TEMP"] == str((root / "cache" / "tmp").resolve())
    assert not (root / "cache").exists()

    monkeypatch.setenv("MANIALAB_CACHE_ROOT", str(cache))
    monkeypatch.setenv("MANIALAB_TEMP_ROOT", str(temporary))
    configured = engine._runtime_environment()
    assert configured["HF_HOME"] == str((cache / "huggingface").resolve())
    assert configured["TEMP"] == str(temporary.resolve())


def test_whisper_config_cache_seeds_both_hub_roots_without_overwriting(
    tmp_path,
):
    from manialab.v32_engine import _WHISPER_CONFIGS

    engine = V32Engine(tmp_path / "data", Path(__file__).resolve().parents[1])
    hub_cache = tmp_path / "hub-cache"
    transformers_cache = tmp_path / "transformers-cache"
    existing_revision = "a" * 40
    existing_config = (
        hub_cache / "models--openai--whisper-base" / "snapshots"
        / existing_revision / "config.json"
    )
    existing_config.parent.mkdir(parents=True)
    existing_config.write_bytes(b'{"preserve":"user cache"}')
    existing_ref = (
        hub_cache / "models--openai--whisper-base" / "refs" / "main"
    )
    existing_ref.parent.mkdir(parents=True)
    existing_ref.write_text(existing_revision, encoding="utf-8")

    runtime_env = {
        "HF_HOME": str(tmp_path / "hf-home"),
        "HF_HUB_CACHE": str(hub_cache),
        "TRANSFORMERS_CACHE": str(transformers_cache),
    }
    engine._seed_whisper_config_cache(runtime_env)

    assert existing_ref.read_text(encoding="utf-8") == existing_revision
    assert existing_config.read_bytes() == b'{"preserve":"user cache"}'
    isolated_cache = Path(runtime_env["HF_HUB_CACHE"])
    assert isolated_cache == Path(runtime_env["TRANSFORMERS_CACHE"])
    assert isolated_cache != hub_cache
    assert isolated_cache != transformers_cache
    for repo, revision in _WHISPER_CONFIGS.items():
        ref = isolated_cache / repo / "refs" / "main"
        config = isolated_cache / repo / "snapshots" / revision / "config.json"
        assert ref.read_text(encoding="utf-8").strip() == revision
        raw = config.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf")
        assert json.loads(raw.decode("utf-8"))["model_type"] == "whisper"


def test_whisper_config_cache_can_use_localappdata_fallback(tmp_path):
    from manialab.v32_engine import _WHISPER_CONFIGS

    local_cache = tmp_path / "localappdata-cache"
    for repo, revision in _WHISPER_CONFIGS.items():
        snapshot = local_cache / repo / "snapshots" / revision
        refs = local_cache / repo / "refs"
        snapshot.mkdir(parents=True)
        refs.mkdir(parents=True)
        (snapshot / "config.json").write_text(
            '{"model_type":"whisper","fallback":true}', encoding="utf-8"
        )
        (refs / "main").write_text(revision, encoding="utf-8")

    engine = V32Engine(tmp_path / "data", tmp_path / "empty-resources")
    runtime_env = {
        "HF_HOME": str(tmp_path / "hf-home"),
        "MANIALAB_WHISPER_CONFIG_CACHE": str(local_cache),
    }

    engine._seed_whisper_config_cache(runtime_env)

    isolated_cache = Path(runtime_env["HF_HUB_CACHE"])
    assert isolated_cache != local_cache
    for repo, revision in _WHISPER_CONFIGS.items():
        copied_config = isolated_cache / repo / "snapshots" / revision / "config.json"
        assert json.loads(copied_config.read_text(encoding="utf-8"))["fallback"] is True


def test_model_cache_revision_mismatch_is_a_global_user_visible_error(tmp_path):
    cache = tmp_path / "models"
    destination = cache / "Mapperatorinator-v32-74f2258"
    checkpoint = destination / "gamemode=3"
    checkpoint.mkdir(parents=True)
    for name in ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json"):
        (checkpoint / name).write_bytes(b"fixture")
    (destination / "model-revision.json").write_text(
        json.dumps({"repo": MODEL_SPECS["v32"]["repo"], "revision": "0" * 40}),
        encoding="utf-8",
    )
    engine = V32Engine(tmp_path / "data", Path(__file__).resolve().parents[1], model_cache=cache)

    with pytest.raises(UserVisibleTaskError) as raised:
        engine.ensure_model(
            "v32",
            progress=lambda *_: None,
            cancelled=lambda: False,
        )

    assert raised.value.global_failure is True
    assert "revision 与固定版本不一致" in raised.value.user_message


def test_corrupt_model_cache_manifest_is_a_global_user_visible_error(tmp_path):
    cache = tmp_path / "models"
    destination = cache / "Mapperatorinator-v32-74f2258"
    checkpoint = destination / "gamemode=3"
    checkpoint.mkdir(parents=True)
    for name in ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json"):
        (checkpoint / name).write_bytes(b"fixture")
    (destination / "model-revision.json").write_text("{broken", encoding="utf-8")
    engine = V32Engine(
        tmp_path / "data",
        Path(__file__).resolve().parents[1],
        model_cache=cache,
    )

    with pytest.raises(UserVisibleTaskError) as raised:
        engine.ensure_model(
            "v32",
            progress=lambda *_: None,
            cancelled=lambda: False,
        )

    assert raised.value.global_failure is True
    assert "本地缓存清单校验失败" in raised.value.user_message


def test_model_cache_follows_huggingface_environment_root(tmp_path, monkeypatch):
    configured_cache = tmp_path / "large-cache"
    monkeypatch.delenv("MANIALAB_V32_MODEL_CACHE", raising=False)
    monkeypatch.delenv("MANIALAB_CACHE_ROOT", raising=False)
    monkeypatch.setenv("HF_HOME", str(configured_cache / "huggingface"))

    engine = V32Engine(tmp_path / "models", tmp_path / "resources")

    assert engine.model_cache == (configured_cache / "huggingface" / "manialab").resolve()


def test_model_cache_prefers_configured_application_cache_root(tmp_path, monkeypatch):
    configured_cache = tmp_path / "large-cache"
    monkeypatch.delenv("MANIALAB_V32_MODEL_CACHE", raising=False)
    monkeypatch.setenv("MANIALAB_CACHE_ROOT", str(configured_cache))

    engine = V32Engine(tmp_path / "models", tmp_path / "resources")

    assert engine.model_cache == (configured_cache / "huggingface" / "manialab").resolve()


def test_torch_cache_follows_huggingface_cache_when_only_hf_home_is_set(tmp_path, monkeypatch):
    cache_root = tmp_path / "large-cache"
    temp_root = cache_root / "tmp"
    monkeypatch.delenv("MANIALAB_CACHE_ROOT", raising=False)
    monkeypatch.delenv("TORCH_HOME", raising=False)
    monkeypatch.delenv("PIP_CACHE_DIR", raising=False)
    monkeypatch.delenv("UV_CACHE_DIR", raising=False)
    monkeypatch.setenv("HF_HOME", str(cache_root / "huggingface"))
    monkeypatch.setenv("MANIALAB_TEMP_ROOT", str(temp_root))
    engine = V32Engine(
        tmp_path / "app-data",
        tmp_path / "resources",
        python=tmp_path / "missing.exe",
    )

    env = engine._runtime_environment()

    assert env["HF_HOME"] == str((cache_root / "huggingface").resolve())
    assert env["TORCH_HOME"] == str((cache_root / "torch").resolve())
    assert env["PIP_CACHE_DIR"] == str((cache_root / "pip").resolve())
    assert env["TEMP"] == str(temp_root.resolve())


def test_external_mapperatorinator_source_disables_managed_runtime_install(tmp_path, monkeypatch):
    monkeypatch.delenv("MANIALAB_MAPPER_PYTHON", raising=False)
    engine = V32Engine(
        tmp_path / "data",
        tmp_path / "resources",
        mapper_repo=tmp_path / "external-mapperatorinator",
    )

    with pytest.raises(ValueError, match="外部 V32 运行环境"):
        engine.install_runtime(progress=lambda *_: None, cancelled=lambda: False)
