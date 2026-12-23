"""Full-song 6-10K sculptural composition subpackage."""
from __future__ import annotations

from .analysis import _choose_section_style
from .common import _HAND_LANES, _STYLES
from .compose_full import compose_full_song_from_analysis
from .metrics import compute_coordination_load_profile
from .tourney_release import _rearrange_tourney_release
from .v32_rearrange import rearrange_v32_notes_sculptural
from .v32_refine import sculpt_v32_chart

__all__ = [
    "compose_full_song_from_analysis",
    "compute_coordination_load_profile",
    "rearrange_v32_notes_sculptural",
    "sculpt_v32_chart",
]
