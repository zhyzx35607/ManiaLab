"""Worker-local mania lane sampling compatibility for Mapperatorinator."""
from __future__ import annotations

from contextvars import ContextVar
from functools import wraps
import importlib
import math


def sampling_scope(args) -> str:
    data = getattr(getattr(args, "train", None), "data", None)
    if getattr(args, "gamemode", None) != 3:
        return "noop_non_mania"
    if data is None or not getattr(data, "add_snapping", False):
        return "noop_ambiguous_time_first_layout"
    if not getattr(args, "do_sample", True):
        return "noop_greedy"
    if getattr(args, "num_beams", 1) != 1:
        return "noop_beam"
    if getattr(args, "use_server", False):
        return "noop_remote_server"
    return "mania_columns_preserve_support_mass"


class ColumnTemperature:
    """Change lane odds inside an unchanged baseline nucleus support."""

    def __init__(
        self, start, end, *, keycount, temperature, column_temperature, top_p, top_k,
        types_first, mania_types, snapping_start, snapping_end,
        backend="cpu", counters=None,
    ):
        if not (0 <= start < end):
            raise ValueError("Invalid mania-column token range")
        if not all(math.isfinite(value) and value > 0
                   for value in (temperature, column_temperature)):
            raise ValueError("Sampling temperatures must be positive and finite")
        if type(keycount) is not int or not 1 <= keycount <= end - start:
            raise ValueError("Invalid mania keycount for column temperature")
        self.start, self.end = start, start + keycount
        self.ratio = temperature / column_temperature
        self.top_p, self.top_k = top_p, top_k
        self.types_first = types_first
        self.mania_types = mania_types
        self.snapping_start, self.snapping_end = snapping_start, snapping_end
        self.backend = backend
        self.counters = counters

    def _baseline_support(self, input_ids, scores):
        import torch

        result = scores
        if self.top_k > 0:
            values = torch.topk(result, min(self.top_k, result.shape[-1])).values
            result = result.masked_fill(result < values[..., -1, None], -torch.inf)
        if 0 < self.top_p < 1:
            ordered, indexes = torch.sort(result, descending=True, dim=-1)
            remove = ordered.softmax(dim=-1).cumsum(dim=-1) > self.top_p
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            ordered = ordered.masked_fill(remove, -torch.inf)
            result = torch.full_like(result, -torch.inf).scatter(-1, indexes, ordered)
        return result

    def __call__(self, input_ids, scores):
        import torch

        baseline = self._baseline_support(input_ids, scores)
        if self.ratio == 1 or input_ids.ndim != 2 or input_ids.shape[0] != scores.shape[0]:
            return baseline
        if input_ids.shape[1] == 0:
            return baseline
        previous = input_ids[:, -1]
        snapping = (previous >= self.snapping_start) & (previous < self.snapping_end)
        if self.types_first:
            if input_ids.shape[1] < 3:
                return baseline
            prior_type = input_ids[:, -3]
            is_mania_type = prior_type == self.mania_types[0]
            for token_id in self.mania_types[1:]:
                is_mania_type |= prior_type == token_id
            lane_slot = snapping & is_mania_type
        else:
            lane_slot = snapping

        columns = baseline[..., self.start:self.end]
        scaled = columns * self.ratio
        old_mass = torch.logsumexp(columns, dim=-1, keepdim=True)
        new_mass = torch.logsumexp(scaled, dim=-1, keepdim=True)
        usable = torch.isfinite(old_mass) & torch.isfinite(new_mass)
        correction = torch.where(usable, old_mass - new_mass, 0)
        changed = torch.where(usable, scaled + correction, columns)
        changed = torch.where(lane_slot.unsqueeze(-1), changed, columns)
        result = baseline.clone()
        result[..., self.start:self.end] = changed
        if self.counters is not None:
            self.counters["logits_calls"] += 1
        return result


def _column_range(tokenizer):
    for event_type, start in tokenizer.event_start.items():
        if getattr(event_type, "value", event_type) == "column":
            end = tokenizer.event_end.get(event_type, start)
            if isinstance(start, int) and isinstance(end, int) and 0 <= start < end:
                return start, end
    return None


def _event_range(tokenizer, name):
    name = {"snapping": "snap"}.get(name, name)
    for event_type, start in tokenizer.event_start.items():
        if getattr(event_type, "value", event_type) == name:
            end = tokenizer.event_end.get(event_type, start)
            if isinstance(start, int) and isinstance(end, int) and 0 <= start < end:
                return start, end
    return None


def _event_ids(tokenizer, names):
    result = []
    for name in names:
        token_range = _event_range(tokenizer, name)
        if token_range is not None:
            result.extend(range(*token_range))
    return tuple(result)


class ColumnTemperatureAdapter:
    def __init__(self):
        self.context = ContextVar("manialab_column_temperature", default=None)
        self.counters = {"cpu_calls": 0, "fast_calls": 0, "logits_calls": 0}
        self.noop_calls = {}

    def snapshot(self):
        return {**self.counters, "noop_calls": dict(self.noop_calls)}

    def difference(self, before):
        return {
            **{name: value - before.get(name, 0)
               for name, value in self.counters.items()},
            "noop_calls": {
                name: value - before.get("noop_calls", {}).get(name, 0)
                for name, value in self.noop_calls.items()
                if value > before.get("noop_calls", {}).get(name, 0)
            },
        }

    def builder(self, original, backend):
        @wraps(original)
        def build(tokenizer, cfg_scale, timeshift_bias, types_first, temperature,
                  timing_temperature, mania_column_temperature,
                  taiko_hit_temperature, lookback_time, device):
            active = self.context.get()
            processors = original(
                tokenizer, cfg_scale, timeshift_bias, types_first, temperature,
                timing_temperature, (
                    temperature if active is not None else mania_column_temperature
                ),
                taiko_hit_temperature, lookback_time, device,
            )
            columns = _column_range(tokenizer) if active and active["enabled"] else None
            snapping_range = _event_range(tokenizer, "snapping")
            mania_types = _event_ids(tokenizer, ("circle", "hold_note", "hold_note_end"))
            if (columns is not None and snapping_range is not None
                    and (not active["types_first"] or mania_types)):
                processors.append(ColumnTemperature(
                    *columns,
                    keycount=active["keycount"],
                    temperature=temperature,
                    column_temperature=active["column_temperature"],
                    top_p=active["top_p"],
                    top_k=active["top_k"],
                    types_first=active["types_first"],
                    mania_types=mania_types,
                    snapping_start=snapping_range[0],
                    snapping_end=snapping_range[1],
                    backend=backend,
                    counters=self.counters,
                ))
                self.counters[f"{backend}_calls"] += 1
            return processors
        return build

    def method(self, original):
        @wraps(original)
        def generate(processor, model_kwargs, **generate_kwargs):
            scope = sampling_scope(processor.args)
            context_type = generate_kwargs.get("context_type")
            context_type = getattr(context_type, "value", context_type)
            if context_type != "map":
                scope = "noop_non_map_context"
            columns = _column_range(processor.tokenizer)
            data = processor.args.train.data
            if scope == "mania_columns_preserve_support_mass":
                snapping = _event_range(processor.tokenizer, "snapping")
                mania_types = _event_ids(
                    processor.tokenizer, ("circle", "hold_note", "hold_note_end"),
                )
                if columns is None:
                    scope = "noop_missing_column_tokens"
                elif snapping is None or (data.types_first and not mania_types):
                    scope = "noop_ambiguous_token_layout"
            if scope == "mania_columns_preserve_support_mass":
                column_temperature = float(processor.mania_column_temperature)
                enabled = True
            else:
                column_temperature = float(processor.temperature)
                enabled = False
            active = {
                "enabled": enabled,
                "keycount": int(processor.args.keycount),
                "types_first": bool(data.types_first),
                "column_temperature": column_temperature,
                "top_p": float(processor.top_p),
                "top_k": int(processor.top_k),
            }
            if scope != "mania_columns_preserve_support_mass":
                self.noop_calls[scope] = self.noop_calls.get(scope, 0) + 1
                token = self.context.set(active)
                try:
                    return original(processor, model_kwargs, **generate_kwargs)
                finally:
                    self.context.reset(token)
            original_p, original_k = processor.top_p, processor.top_k
            active.update({"top_p": original_p, "top_k": original_k})
            token = self.context.set(active)
            # Filtering is done once on baseline scores, before the lane-only
            # change, so the final sampler must not recompute the nucleus.
            processor.top_p, processor.top_k = 1.0, 0
            try:
                return original(processor, model_kwargs, **generate_kwargs)
            finally:
                processor.top_p, processor.top_k = original_p, original_k
                self.context.reset(token)
        return generate


def install_column_temperature(inference, *, server=None, compiled=None):
    """Patch only this worker process, covering eager and CUDA fast decoders."""
    processor = getattr(inference, "Processor", None)
    if processor is None or not callable(getattr(processor, "model_generate", None)):
        return None
    installed = getattr(processor, "_manialab_column_temperature", None)
    if installed is not None:
        return installed
    module = processor.__module__.rpartition(".")[0]
    server = server or importlib.import_module(f"{module}.server")
    compiled = compiled or importlib.import_module(f"{module}.compiled_decode")
    adapter = ColumnTemperatureAdapter()
    server.build_logits_processors = adapter.builder(server.build_logits_processors, "cpu")
    compiled.build_logits_processors = adapter.builder(compiled.build_logits_processors, "fast")
    processor.model_generate = adapter.method(processor.model_generate)
    processor._manialab_column_temperature = adapter
    return adapter
