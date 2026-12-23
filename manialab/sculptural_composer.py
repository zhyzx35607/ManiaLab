"""Compatibility facade for the modularized ``manialab.sculptural`` package."""
from __future__ import annotations

from .sculptural.analysis import _choose_section_style
from .sculptural.common import _HAND_LANES, _STYLES
from .sculptural.compose_full import compose_full_song_from_analysis
from .sculptural.metrics import compute_coordination_load_profile
from .sculptural.tourney_release import _rearrange_tourney_release
from .sculptural.v32_rearrange import rearrange_v32_notes_sculptural
from .sculptural.v32_refine import sculpt_v32_chart

__all__ = [
    "compose_full_song_from_analysis",
    "compute_coordination_load_profile",
    "rearrange_v32_notes_sculptural",
    "sculpt_v32_chart",
]
