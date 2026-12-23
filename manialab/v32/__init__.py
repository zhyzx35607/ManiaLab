"""Modular V32 request validation, post-processing, and generation pipeline."""
from __future__ import annotations

from .options import (
    DIVISIONS,
    TIMING_FIELDS,
    _ALLOWED_PAYLOAD,
    _analysis_audio_sha256,
    _read_lora_base_model,
    _request_options,
    _validate_lora_base_model,
    scan_local_loras,
)
from .pipeline import build_v32_operation
from .postprocess import (
    _analyze_torosu_metrics,
    _apply_paragraph_guard,
    _apply_structure_motif_links,
    _compose_ranked_phrase_chart,
    _dynamic_v32_sections,
    _has_production_section_worker,
    _ln_gap_repairs_preserve_short_long_buckets,
    _mixed_audio_rms,
    _postprocess_generated_notes,
    _repair_native_collisions,
    _resolve_lane_overlaps_on_grid,
    _run_sculptural_rearrange_with_fallback,
    _separation_energy,
    _structure_arc_stems,
    _surgical_release_handover,
    detect_leak_radar_bookmarks,
)

__all__ = [
    "build_v32_operation",
    "detect_leak_radar_bookmarks",
    "scan_local_loras",
]
