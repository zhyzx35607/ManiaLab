from __future__ import annotations

from types import ModuleType, SimpleNamespace

import pytest

from manialab.v32_column_temperature import (
    ColumnTemperature,
    install_column_temperature,
    sampling_scope,
)


def _tokenizer():
    return SimpleNamespace(
        event_start={
            "column": 10,
            "snap": 2,
            "circle": 40,
            "hold_note": 41,
            "hold_note_end": 42,
        },
        event_end={
            "column": 28,
            "snap": 19,
            "circle": 41,
            "hold_note": 42,
            "hold_note_end": 43,
        },
    )


def _column_processor(*, backend="cpu", types_first=False, top_p=0.92, top_k=0):
    return ColumnTemperature(
        10,
        28,
        keycount=7,
        temperature=0.9,
        column_temperature=0.45,
        top_p=top_p,
        top_k=top_k,
        types_first=types_first,
        mania_types=(40, 41, 42),
        snapping_start=2,
        snapping_end=19,
        backend=backend,
    )


def test_column_temperature_preserves_non_lane_logits_and_probability_mass():
    torch = pytest.importorskip("torch")
    scores = torch.full((1, 50), -5.0)
    scores[0, 3:10] = torch.tensor([4.5, 3.8, 3.0, 2.6, 1.2, 0.3, -0.2])
    scores[0, 10:17] = torch.tensor([2.0, 1.8, 1.5, 0.8, 0.4, -0.1, -0.6])
    input_ids = torch.tensor([[99, 6]])
    processor = _column_processor(top_p=0.995)

    baseline = processor._baseline_support(input_ids, scores)
    actual = processor(input_ids, scores)
    lane = slice(10, 17)

    assert torch.equal(torch.isfinite(actual), torch.isfinite(baseline))
    assert torch.equal(actual[:, :10], baseline[:, :10])
    assert torch.equal(actual[:, 17:], baseline[:, 17:])
    assert torch.allclose(
        torch.logsumexp(actual[:, lane], dim=-1),
        torch.logsumexp(baseline[:, lane], dim=-1),
        atol=1e-6,
    )
    before = baseline.softmax(dim=-1)
    after = actual.softmax(dim=-1)
    assert torch.allclose(before[:, :10], after[:, :10], atol=1e-6)
    assert torch.allclose(before[:, 17:], after[:, 17:], atol=1e-6)
    assert not torch.allclose(before[:, lane], after[:, lane])


@pytest.mark.parametrize("backend", ["cpu", "fast"])
@pytest.mark.parametrize("top_k,top_p", [(0, 0.92), (5, 1.0), (5, 0.9)])
def test_cpu_and_fast_adapter_keep_the_baseline_nucleus_support(backend, top_k, top_p):
    torch = pytest.importorskip("torch")
    scores = torch.tensor([[6.0, 5.0, 4.5, 3.9, 3.4, 2.7, 2.1, 1.3,
                            0.5, 0.0, 3.3, 3.1, 2.8, 1.7, 1.2, 0.7,
                            0.1, -0.2, -1.0, -2.0]])
    input_ids = torch.tensor([[90, 6]])
    processor = _column_processor(backend=backend, top_k=top_k, top_p=top_p)
    baseline = processor._baseline_support(input_ids, scores)

    changed = processor(input_ids, scores)

    assert torch.equal(torch.isfinite(changed), torch.isfinite(baseline))
    assert torch.allclose(
        torch.logsumexp(changed[:, 10:17], dim=-1),
        torch.logsumexp(baseline[:, 10:17], dim=-1),
        atol=1e-6,
    )
    assert torch.equal(changed[:, :10], baseline[:, :10])
    assert torch.equal(changed[:, 17:], baseline[:, 17:])


def test_column_temperature_only_changes_rows_at_lane_slots():
    torch = pytest.importorskip("torch")
    scores = torch.tensor([
        [2.0, 1.0, 0.5, 0.2, 0.0, -0.5, -1.0, -2.0,
         0.5, 0.4, 1.0, 0.7, 0.4, 0.1, -0.2, -0.5, -0.8, -1.1, -2.0, -3.0],
        [2.0, 1.0, 0.5, 0.2, 0.0, -0.5, -1.0, -2.0,
         0.5, 0.4, 1.0, 0.7, 0.4, 0.1, -0.2, -0.5, -0.8, -1.1, -2.0, -3.0],
    ])
    inputs = torch.tensor([[40, 6], [40, 21]])
    processor = _column_processor(top_p=1.0)
    actual = processor(inputs, scores)
    baseline = processor._baseline_support(inputs, scores)

    assert not torch.allclose(actual[0, 10:17], baseline[0, 10:17])
    assert torch.equal(actual[1], baseline[1])
    assert torch.equal(actual[:, :10], baseline[:, :10])
    assert torch.equal(actual[:, 17:], baseline[:, 17:])


def test_types_first_requires_a_mania_head_before_the_snap_column_slot():
    torch = pytest.importorskip("torch")
    scores = torch.arange(50, dtype=torch.float32).unsqueeze(0)
    processor = _column_processor(types_first=True, top_p=1.0)
    expected = processor._baseline_support(torch.tensor([[41, 7, 6]]), scores)

    head_slot = processor(torch.tensor([[41, 7, 6]]), scores)
    timing_slot = processor(torch.tensor([[7, 41, 6]]), scores)
    wrong_tail = processor(torch.tensor([[41, 7, 21]]), scores)

    assert not torch.allclose(head_slot[:, 10:17], expected[:, 10:17])
    assert torch.equal(timing_slot, expected)
    assert torch.equal(wrong_tail, expected)


def test_column_mass_guard_handles_all_masked_lane_choices():
    torch = pytest.importorskip("torch")
    scores = torch.full((1, 50), -torch.inf)
    scores[0, :10] = torch.arange(10, dtype=torch.float32)
    processor = _column_processor(top_p=1.0)

    result = processor(torch.tensor([[6]]), scores)

    assert torch.equal(result, scores)


def test_adapter_patches_eager_and_fast_builders_and_never_changes_global_temperature():
    calls = []
    tokenizer = _tokenizer()

    def builder_for(backend):
        def build(_tokenizer, _cfg, _bias, _types_first, temperature,
                  _timing_temp, column_temperature, _taiko_temp, _lookback, _device):
            calls.append((backend, temperature, column_temperature))
            return []
        return build

    server = ModuleType("server")
    server.build_logits_processors = builder_for("cpu")
    compiled = ModuleType("compiled")
    compiled.build_logits_processors = builder_for("fast")

    class FakeProcessor:
        def __init__(self, args):
            self.args = args
            self.tokenizer = tokenizer
            self.temperature = args.temperature
            self.mania_column_temperature = args.mania_column_temperature
            self.top_p = 0.92
            self.top_k = 0
            self.observed = []

        def model_generate(self, _model_kwargs, *, backend="cpu", context_type="map"):
            builder = (server.build_logits_processors if backend == "cpu"
                       else compiled.build_logits_processors)
            result = builder(
                self.tokenizer, 1.0, 0.0, False, self.temperature, 0.1,
                self.mania_column_temperature, 0.8, 0.0, "cpu",
            )
            self.observed.append((backend, context_type, self.top_p, self.top_k, result))
            return result

    fake_inference = SimpleNamespace(Processor=FakeProcessor)
    adapter = install_column_temperature(fake_inference, server=server, compiled=compiled)
    args = SimpleNamespace(
        gamemode=3,
        keycount=7,
        temperature=0.9,
        mania_column_temperature=0.45,
        top_p=0.92,
        top_k=0,
        do_sample=True,
        num_beams=1,
        use_server=False,
        train=SimpleNamespace(data=SimpleNamespace(types_first=False, add_snapping=True)),
    )
    processor = FakeProcessor(args)
    cpu = processor.model_generate({}, backend="cpu", context_type="map")
    fast = processor.model_generate({}, backend="fast", context_type="map")
    timing = processor.model_generate({}, backend="cpu", context_type="timing")

    assert calls == [("cpu", 0.9, 0.9), ("fast", 0.9, 0.9), ("cpu", 0.9, 0.9)]
    assert any(isinstance(item, ColumnTemperature) for item in cpu)
    assert any(isinstance(item, ColumnTemperature) for item in fast)
    assert not any(isinstance(item, ColumnTemperature) for item in timing)
    assert processor.top_p == pytest.approx(0.92)
    assert processor.top_k == 0
    assert adapter.snapshot()["cpu_calls"] == 1
    assert adapter.snapshot()["fast_calls"] == 1
    assert adapter.snapshot()["noop_calls"]["noop_non_map_context"] == 1


@pytest.mark.parametrize("fast_decoder_loop,backend", [(False, "cpu"), (True, "fast")])
def test_section_worker_reports_real_column_logits_processor_calls(
    tmp_path, fast_decoder_loop, backend,
):
    torch = pytest.importorskip("torch")
    from scripts.v32_section_worker import generate_section_sequence

    tokenizer = _tokenizer()
    output = tmp_path / "output"
    output.mkdir()
    audio = tmp_path / "audio.wav"
    reference = tmp_path / "timing.osu"
    audio.write_bytes(b"audio")
    reference.write_text("timing", encoding="utf-8")
    build_calls = []

    def build(_tokenizer, _cfg, _bias, _types_first, temperature,
              _timing_temp, column_temperature, _taiko_temp, _lookback, _device):
        build_calls.append((temperature, column_temperature))
        return []

    server = ModuleType("server")
    server.build_logits_processors = build
    compiled = ModuleType("compiled")
    compiled.build_logits_processors = build

    class FakeProcessor:
        def __init__(self, args):
            self.args = args
            self.tokenizer = tokenizer
            self.temperature = args.temperature
            self.mania_column_temperature = args.mania_column_temperature
            self.top_p, self.top_k = 0.95, 0
            self.fast_decoder_loop = args.fast_decoder_loop
            self.seen_top_p_top_k = []

        def model_generate(self, _model_kwargs, *, context_type="map"):
            selected = compiled if self.fast_decoder_loop else server
            processors = selected.build_logits_processors(
                self.tokenizer, 1.0, 0.0, False, self.temperature, 0.1,
                self.mania_column_temperature, 0.8, 0.0, "cpu",
            )
            self.seen_top_p_top_k.append((self.top_p, self.top_k))
            ids = torch.tensor([[100, 6]])
            scores = torch.arange(50, dtype=torch.float32).unsqueeze(0)
            for processor in processors:
                scores = processor(ids, scores)
            return scores

    fake_inference = SimpleNamespace(
        Processor=FakeProcessor,
        get_default_logger=lambda: object(),
        get_config=lambda args: (args.difficulty, args.hold_note_ratio),
    )
    adapter = install_column_temperature(
        fake_inference, server=server, compiled=compiled,
    )

    def generate(args, **_kwargs):
        processor = FakeProcessor(args)
        processor.model_generate({}, context_type="map")
        processor.model_generate({}, context_type="timing")
        destination = output / f"section-{len(list(output.glob('section-*.osu'))) + 1}.osu"
        destination.write_text("generated", encoding="utf-8")
        return "beatmap", destination

    fake_inference.generate = generate
    args = SimpleNamespace(
        difficulty=5.8,
        hold_note_ratio=0.4,
        mania_column_temperature=0.8,
        temperature=0.9,
        top_p=0.95,
        top_k=0,
        descriptors=None,
        negative_descriptors=None,
        year=None,
        cfg_scale=1.0,
        timeshift_bias=0.4,
        lookback=0.5,
        gamemode=3,
        keycount=7,
        do_sample=True,
        num_beams=1,
        use_server=False,
        fast_decoder_loop=fast_decoder_loop,
        train=SimpleNamespace(data=SimpleNamespace(
            types_first=False,
            add_snapping=True,
        )),
    )
    report = generate_section_sequence(
        fake_inference,
        args,
        object(),
        object(),
        [{
            "start_ms": 0,
            "end_ms": 8000,
            "role": "chorus",
            "mania_column_temperature": 0.55,
        }],
        audio_path=audio,
        reference_chart=reference,
        output_dir=output,
        column_temperature_adapter=adapter,
    )

    section = report["sections"][0]
    runtime = section["column_temperature_runtime"]
    assert args.temperature == pytest.approx(0.9)
    assert section["effective_sampling_temperature"] == pytest.approx(0.9)
    assert section["temperature_scope"] == "mania_columns_preserve_support_mass"
    assert runtime["logits_calls"] > 0
    assert runtime[f"{backend}_calls"] > 0
    assert build_calls[0] == pytest.approx((0.9, 0.9))



@pytest.mark.parametrize(
    "args, expected",
    [
        (SimpleNamespace(gamemode=3, do_sample=True, num_beams=1, use_server=False,
                         train=SimpleNamespace(data=SimpleNamespace(types_first=False, add_snapping=True))),
         "mania_columns_preserve_support_mass"),
        (SimpleNamespace(gamemode=3, do_sample=False, num_beams=1, use_server=False,
                         train=SimpleNamespace(data=SimpleNamespace(types_first=False, add_snapping=True))),
         "noop_greedy"),
        (SimpleNamespace(gamemode=3, do_sample=True, num_beams=2, use_server=False,
                         train=SimpleNamespace(data=SimpleNamespace(types_first=False, add_snapping=True))),
         "noop_beam"),
    ],
)
def test_sampling_scope_is_explicit_for_supported_and_noop_modes(args, expected):
    assert sampling_scope(args) == expected
