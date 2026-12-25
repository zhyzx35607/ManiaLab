"""Template-free native 6-10K choreography compiler package (ManiaLab 3.0)."""
from __future__ import annotations

from .ascii_render import render_bars_ascii, render_key_moments_ascii
from .blueprint import (
    SCHEMA_VERSION,
    VALID_ACTORS,
    VALID_LANE_SUBSETS,
    VALID_MOTIF_TRANSFORMS,
    VALID_MOTIONS,
    VALID_TAIL_MODES,
    validate_blueprint,
)
from .compiler import compile_chart
from .default_blueprint import build_adaptive_blueprint
from .guardrails import enforce_guardrails, evaluate_compiled_chart
from .surgical_editor import apply_surgical_edits, density_profile_10, validate_surgical_floor

__all__ = [
    "SCHEMA_VERSION",
    "VALID_ACTORS",
    "VALID_LANE_SUBSETS",
    "VALID_MOTIF_TRANSFORMS",
    "VALID_MOTIONS",
    "VALID_TAIL_MODES",
    "apply_surgical_edits",
    "build_adaptive_blueprint",
    "compile_chart",
    "density_profile_10",
    "enforce_guardrails",
    "evaluate_compiled_chart",
    "render_bars_ascii",
    "render_key_moments_ascii",
    "validate_blueprint",
    "validate_surgical_floor",
]
