from __future__ import annotations

import pytest

from manialab.v32_calibration import (
    ChartMeasurement,
    calibration_errors,
    compensation_parameters,
    needs_retry,
    run_one_retry,
)


def test_tolerance_is_inclusive_at_one_star_and_twenty_five_percentage_points():
    assert not needs_retry(
        {"stars": 4.0, "ln_ratio": 0.25},
        target_stars=5.0,
        target_ln_ratio=0.50,
    )
    assert needs_retry(
        {"stars": 3.999, "ln_ratio": 0.50},
        target_stars=5.0,
        target_ln_ratio=0.50,
    )
    assert needs_retry(
        {"stars": 5.0, "ln_ratio": 0.249},
        target_stars=5.0,
        target_ln_ratio=0.50,
    )


def test_compensation_moves_difficulty_and_hold_ratio_by_measured_errors():
    assert compensation_parameters(
        difficulty=5.5,
        hold_note_ratio=0.30,
        measured=ChartMeasurement(stars=4.0, ln_ratio=0.10),
        target_stars=6.0,
        target_ln_ratio=0.40,
    ) == {"difficulty": 7.5, "hold_note_ratio": 0.6}


@pytest.mark.parametrize(
    ("difficulty", "hold_note_ratio", "stars", "ln_ratio", "expected"),
    [
        (14.8, 0.80, 0.0, 0.50, {"difficulty": 15.0, "hold_note_ratio": 0.85}),
        (0.2, 0.10, 6.0, 0.50, {"difficulty": 0.0, "hold_note_ratio": 0.0}),
    ],
)
def test_compensation_clamps_to_v32_limits(
    difficulty, hold_note_ratio, stars, ln_ratio, expected
):
    assert compensation_parameters(
        difficulty=difficulty,
        hold_note_ratio=hold_note_ratio,
        measured={"stars": stars, "ln_ratio": ln_ratio},
        target_stars=15.0 if difficulty > 10 else 0.0,
        target_ln_ratio=0.85 if difficulty > 10 else 0.0,
    ) == expected


def test_disabled_or_within_tolerance_never_calls_generator():
    initial = object()
    calls = []
    result, report = run_one_retry(
        initial,
        difficulty=5.0,
        hold_note_ratio=0.30,
        target_stars=5.0,
        target_ln_ratio=0.30,
        measure=lambda _result: {"stars": 4.0, "ln_ratio": 0.30},
        generate=lambda **kwargs: calls.append(kwargs),
        enabled=True,
    )
    assert result is initial
    assert calls == []
    assert report["retry_triggered"] is False
    assert report["reason"] == "within_tolerance"

    result, report = run_one_retry(
        initial,
        difficulty=5.0,
        hold_note_ratio=0.30,
        target_stars=8.0,
        target_ln_ratio=0.70,
        measure=lambda _result: {"stars": 2.0, "ln_ratio": 0.10},
        generate=lambda **kwargs: calls.append(kwargs),
        enabled=False,
    )
    assert result is initial
    assert calls == []
    assert report["reason"] == "disabled"


def test_one_retry_uses_compensation_and_selects_closer_result():
    initial = {"name": "initial"}
    generated = []

    def generate(*, difficulty, hold_note_ratio):
        result = {"name": "retry", "difficulty": difficulty, "hold": hold_note_ratio}
        generated.append(result)
        return result

    def measure(result):
        if result is initial:
            return {"stars": 3.5, "ln_ratio": 0.10}
        return {"stars": 5.8, "ln_ratio": 0.58}

    result, report = run_one_retry(
        initial,
        difficulty=5.0,
        hold_note_ratio=0.30,
        target_stars=6.0,
        target_ln_ratio=0.50,
        measure=measure,
        generate=generate,
    )

    assert len(generated) == 1
    assert generated[0]["difficulty"] == 7.5
    assert generated[0]["hold"] == 0.7
    assert result is generated[0]
    assert report["retry_triggered"] is True
    assert report["selected"] == "retry"
    assert report["reason"] == "retry_closer_to_target"
    assert report["initial"]["measurement"] == {"stars": 3.5, "ln_ratio": 0.1}
    assert report["retry"]["measurement"] == {"stars": 5.8, "ln_ratio": 0.58}


def test_one_retry_keeps_initial_if_retry_is_worse_or_tied():
    for retry_stars in (7.5, 7.0):
        initial = object()
        retry_calls = []

        def generate(**kwargs):
            result = object()
            retry_calls.append(result)
            return result

        def measure(result):
            return {"stars": 3.0 if result is initial else retry_stars, "ln_ratio": 0.30}

        chosen, report = run_one_retry(
            initial,
            difficulty=5.0,
            hold_note_ratio=0.30,
            target_stars=5.0,
            target_ln_ratio=0.30,
            measure=measure,
            generate=generate,
        )
        assert len(retry_calls) == 1
        assert chosen is initial
        assert report["selected"] == "initial"
        assert report["reason"] == "initial_closer_or_tied"


def test_forced_guard_retry_applies_bounded_global_difficulty_adjustment_once():
    calls = []
    result, report = run_one_retry(
        "initial",
        difficulty=5.0,
        hold_note_ratio=0.30,
        target_stars=5.0,
        target_ln_ratio=0.30,
        measure=lambda _result: {"stars": 5.0, "ln_ratio": 0.30},
        generate=lambda **kwargs: calls.append(kwargs) or "retry",
        force_retry=True,
        extra_difficulty_adjustment=0.5,
    )

    assert result == "initial"
    assert calls == [{"difficulty": 5.5, "hold_note_ratio": 0.3}]
    assert report["forced_retry"] is True
    assert report["extra_difficulty_adjustment"] == 0.5
    assert report["reason"] == "initial_closer_or_tied"


def test_retry_failure_preserves_initial_candidate_and_records_error():
    initial = object()
    result, report = run_one_retry(
        initial,
        difficulty=5.0,
        hold_note_ratio=0.30,
        target_stars=6.0,
        target_ln_ratio=0.30,
        measure=lambda _result: {"stars": 3.0, "ln_ratio": 0.30},
        generate=lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("retry exploded\nextra")),
    )
    assert result is initial
    assert report["retry_triggered"] is True
    assert report["retry_error"] == {"type": "RuntimeError", "message": "retry exploded"}
    assert report["reason"] == "retry_failed_keep_initial"


@pytest.mark.parametrize(
    "arguments",
    [
        {"difficulty": 16, "hold_note_ratio": 0.3, "measured": {"stars": 3, "ln_ratio": 0.3}, "target_stars": 5, "target_ln_ratio": 0.3},
        {"difficulty": 5, "hold_note_ratio": 0.9, "measured": {"stars": 3, "ln_ratio": 0.3}, "target_stars": 5, "target_ln_ratio": 0.3},
        {"difficulty": 5, "hold_note_ratio": 0.3, "measured": {"stars": float("nan"), "ln_ratio": 0.3}, "target_stars": 5, "target_ln_ratio": 0.3},
        {"difficulty": 5, "hold_note_ratio": 0.3, "measured": {"stars": 3, "ln_ratio": 0.3}, "target_stars": 5, "target_ln_ratio": 2},
    ],
)
def test_invalid_measurement_and_v32_parameters_are_rejected(arguments):
    with pytest.raises(ValueError):
        compensation_parameters(**arguments)


def test_calibration_errors_are_target_minus_measured():
    assert calibration_errors(
        {"stars": 7.25, "ln_ratio": 0.65},
        target_stars=6.0,
        target_ln_ratio=0.40,
    ) == {"stars": -1.25, "ln_ratio": -0.25}
