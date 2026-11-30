"""One-retry, tolerance-based V32 star and LN calibration helpers."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, TypeVar


_Result = TypeVar("_Result")
DEFAULT_STAR_TOLERANCE = 1.0
DEFAULT_LN_RATIO_TOLERANCE = 0.25
_MAX_DIFFICULTY = 15.0
_MAX_HOLD_RATIO = 0.85


@dataclass(frozen=True)
class ChartMeasurement:
    stars: float
    ln_ratio: float

    def __post_init__(self) -> None:
        _finite_number("stars", self.stars)
        _bounded_number("ln_ratio", self.ln_ratio, 0.0, 1.0)


def _finite_number(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _bounded_number(name: str, value: float, low: float, high: float) -> float:
    result = _finite_number(name, value)
    if not low <= result <= high:
        raise ValueError(f"{name} must be between {low:g} and {high:g}")
    return result


def measurement_from(value: ChartMeasurement | dict) -> ChartMeasurement:
    """Normalize a result from a local star/LN estimator."""
    if isinstance(value, ChartMeasurement):
        return value
    if not isinstance(value, dict):
        raise ValueError("measurement must be ChartMeasurement or a mapping")
    return ChartMeasurement(
        stars=_finite_number("stars", value.get("stars")),
        ln_ratio=_bounded_number("ln_ratio", value.get("ln_ratio"), 0.0, 1.0),
    )


def calibration_errors(
    measurement: ChartMeasurement | dict,
    *,
    target_stars: float,
    target_ln_ratio: float,
) -> dict[str, float]:
    actual = measurement_from(measurement)
    target_stars = _bounded_number("target_stars", target_stars, 0.0, _MAX_DIFFICULTY)
    target_ln_ratio = _bounded_number("target_ln_ratio", target_ln_ratio, 0.0, 1.0)
    return {
        "stars": round(target_stars - actual.stars, 4),
        "ln_ratio": round(target_ln_ratio - actual.ln_ratio, 4),
    }


def needs_retry(
    measurement: ChartMeasurement | dict,
    *,
    target_stars: float,
    target_ln_ratio: float,
    star_tolerance: float = DEFAULT_STAR_TOLERANCE,
    ln_ratio_tolerance: float = DEFAULT_LN_RATIO_TOLERANCE,
) -> bool:
    """Use strict thresholds: exactly +/-1 star or 25pp does not retry."""
    actual = measurement_from(measurement)
    target_stars = _bounded_number("target_stars", target_stars, 0.0, _MAX_DIFFICULTY)
    target_ln_ratio = _bounded_number("target_ln_ratio", target_ln_ratio, 0.0, 1.0)
    star_tolerance = _bounded_number("star_tolerance", star_tolerance, 0.0, _MAX_DIFFICULTY)
    ln_ratio_tolerance = _bounded_number("ln_ratio_tolerance", ln_ratio_tolerance, 0.0, 1.0)
    return (
        abs(target_stars - actual.stars) > star_tolerance
        or abs(target_ln_ratio - actual.ln_ratio) > ln_ratio_tolerance
    )


def compensation_parameters(
    *,
    difficulty: float,
    hold_note_ratio: float,
    measured: ChartMeasurement | dict,
    target_stars: float,
    target_ln_ratio: float,
    extra_difficulty_adjustment: float = 0.0,
) -> dict[str, float]:
    """Apply observed errors once, clamped to the V32 option limits.

    V32's requested difficulty is expressed in the same star-like 0--15
    scale as the local estimator. Hold ratio uses a direct percentage-point
    correction. The caller must invoke this only when ``needs_retry`` is true.
    """
    difficulty = _bounded_number("difficulty", difficulty, 0.0, _MAX_DIFFICULTY)
    hold_note_ratio = _bounded_number("hold_note_ratio", hold_note_ratio, 0.0, _MAX_HOLD_RATIO)
    errors = calibration_errors(
        measured,
        target_stars=target_stars,
        target_ln_ratio=target_ln_ratio,
    )
    extra_difficulty_adjustment = _bounded_number(
        "extra_difficulty_adjustment", extra_difficulty_adjustment, -0.5, 0.5,
    )
    return {
        "difficulty": round(min(
            _MAX_DIFFICULTY,
            max(0.0, difficulty + errors["stars"] + extra_difficulty_adjustment),
        ), 3),
        "hold_note_ratio": round(
            min(_MAX_HOLD_RATIO, max(0.0, hold_note_ratio + errors["ln_ratio"])),
            4,
        ),
    }


def _fit_score(
    measurement: ChartMeasurement,
    *,
    target_stars: float,
    target_ln_ratio: float,
    star_tolerance: float,
    ln_ratio_tolerance: float,
) -> float:
    star_scale = max(star_tolerance, 1e-9)
    ln_scale = max(ln_ratio_tolerance, 1e-9)
    return (
        abs(target_stars - measurement.stars) / star_scale
        + abs(target_ln_ratio - measurement.ln_ratio) / ln_scale
    )


def run_one_retry(
    initial_result: _Result,
    *,
    difficulty: float,
    hold_note_ratio: float,
    target_stars: float,
    target_ln_ratio: float,
    measure: Callable[[_Result], ChartMeasurement | dict],
    generate: Callable[..., _Result],
    enabled: bool = True,
    star_tolerance: float = DEFAULT_STAR_TOLERANCE,
    ln_ratio_tolerance: float = DEFAULT_LN_RATIO_TOLERANCE,
    force_retry: bool = False,
    extra_difficulty_adjustment: float = 0.0,
) -> tuple[_Result, dict]:
    """Optionally generate one compensated candidate and keep the closer one.

    ``measure`` must be a local, deterministic star/LN estimator. ``generate``
    is called at most once and only with keyword ``difficulty`` and
    ``hold_note_ratio``. If the retry raises, the already-valid first result is
    retained and the failure is recorded in the report.
    """
    difficulty = _bounded_number("difficulty", difficulty, 0.0, _MAX_DIFFICULTY)
    hold_note_ratio = _bounded_number("hold_note_ratio", hold_note_ratio, 0.0, _MAX_HOLD_RATIO)
    target_stars = _bounded_number("target_stars", target_stars, 0.0, _MAX_DIFFICULTY)
    target_ln_ratio = _bounded_number("target_ln_ratio", target_ln_ratio, 0.0, 1.0)
    star_tolerance = _bounded_number("star_tolerance", star_tolerance, 0.0, _MAX_DIFFICULTY)
    ln_ratio_tolerance = _bounded_number("ln_ratio_tolerance", ln_ratio_tolerance, 0.0, 1.0)
    if type(force_retry) is not bool:
        raise ValueError("force_retry must be a boolean")
    extra_difficulty_adjustment = _bounded_number(
        "extra_difficulty_adjustment", extra_difficulty_adjustment, -0.5, 0.5,
    )

    first_measurement = measurement_from(measure(initial_result))
    first_score = _fit_score(
        first_measurement,
        target_stars=target_stars,
        target_ln_ratio=target_ln_ratio,
        star_tolerance=star_tolerance,
        ln_ratio_tolerance=ln_ratio_tolerance,
    )
    report = {
        "enabled": bool(enabled),
        "target_stars": target_stars,
        "target_ln_ratio": target_ln_ratio,
        "star_tolerance": star_tolerance,
        "ln_ratio_tolerance": ln_ratio_tolerance,
        "initial": {
            "measurement": {"stars": first_measurement.stars, "ln_ratio": first_measurement.ln_ratio},
            "score": round(first_score, 6),
            "parameters": {"difficulty": difficulty, "hold_note_ratio": hold_note_ratio},
        },
        "retry_triggered": False,
        "forced_retry": force_retry,
        "extra_difficulty_adjustment": extra_difficulty_adjustment,
        "retry_parameters": None,
        "retry": None,
        "selected": "initial",
        "selected_score": round(first_score, 6),
        "retry_error": None,
    }
    if not enabled or not (force_retry or needs_retry(
        first_measurement,
        target_stars=target_stars,
        target_ln_ratio=target_ln_ratio,
        star_tolerance=star_tolerance,
        ln_ratio_tolerance=ln_ratio_tolerance,
    )):
        report["reason"] = "disabled" if not enabled else "within_tolerance"
        return initial_result, report

    parameters = compensation_parameters(
        difficulty=difficulty,
        hold_note_ratio=hold_note_ratio,
        measured=first_measurement,
        target_stars=target_stars,
        target_ln_ratio=target_ln_ratio,
        extra_difficulty_adjustment=extra_difficulty_adjustment,
    )
    report["retry_parameters"] = parameters
    if parameters == {"difficulty": difficulty, "hold_note_ratio": hold_note_ratio}:
        report["reason"] = "compensation_clamped_to_original"
        return initial_result, report

    report["retry_triggered"] = True
    try:
        retry_result = generate(**parameters)
        retry_measurement = measurement_from(measure(retry_result))
    except Exception as error:
        report["retry_error"] = {
            "type": type(error).__name__,
            "message": str(error).splitlines()[0][:240],
        }
        report["reason"] = "retry_failed_keep_initial"
        return initial_result, report

    retry_score = _fit_score(
        retry_measurement,
        target_stars=target_stars,
        target_ln_ratio=target_ln_ratio,
        star_tolerance=star_tolerance,
        ln_ratio_tolerance=ln_ratio_tolerance,
    )
    report["retry"] = {
        "measurement": {"stars": retry_measurement.stars, "ln_ratio": retry_measurement.ln_ratio},
        "score": round(retry_score, 6),
    }
    if retry_score < first_score:
        report["selected"] = "retry"
        report["selected_score"] = round(retry_score, 6)
        report["reason"] = "retry_closer_to_target"
        return retry_result, report
    report["reason"] = "initial_closer_or_tied"
    return initial_result, report
