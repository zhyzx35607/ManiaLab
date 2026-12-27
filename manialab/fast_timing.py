"""Fast, model-free BPM/offset analysis for the V32 workflow."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .audio_io import decode
from .audio_analysis import rhythmic_evidence
from .audio_cache import sha256_file
from .audio_config import SR
from .timing_fitting import refine_bpm_phase_lock


def analyze_fast_timing(path, work, progress=lambda _percent, _message: None,
                        cancelled=lambda: False) -> dict:
    """Decode the mix, estimate its clock and waveform, and skip Basic Pitch."""
    started = time.perf_counter()
    source = Path(path)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    progress(5, "校验音频并准备快速拍线")
    audio_sha256 = sha256_file(source, cancelled=cancelled)
    if cancelled():
        raise InterruptedError("已取消极速拍线")

    progress(20, "快速解码混音")
    samples = decode(source, work, cancelled=cancelled)
    if cancelled():
        raise InterruptedError("已取消极速拍线")

    progress(55, "估计 BPM / Offset")
    attacks, detected_tempo = rhythmic_evidence(samples, estimate=True, cancelled=cancelled)
    if cancelled():
        raise InterruptedError("已取消极速拍线")
    if sha256_file(source, cancelled=cancelled) != audio_sha256:
        raise ValueError("测速期间音频文件发生变化，请重新导入")

    tempo = {
        "bpm": 120.0,
        "offset": 0.0,
        "division": 4,
        "estimated": True,
        "confidence": 0.0,
        "stable": False,
        "candidates": [],
        "precise_candidates": [],
        "sections": [],
        "sparse_windows": [],
        "tempo_ambiguity": None,
        "reliability": "快速混音测速仅提供 BPM / Offset；请试听确认后生成",
    }
    if isinstance(detected_tempo, dict):
        tempo.update(detected_tempo)
    tempo["division"] = tempo.get("division") or 4
    tempo["stable"] = bool(tempo.get("stable", False))
    try:
        lock = refine_bpm_phase_lock(
            samples, SR, coarse_bpm=float(tempo["bpm"]), coarse_offset=float(tempo["offset"]),
        )
        if lock.get("refined"):
            tempo["bpm"] = lock["bpm"]
            tempo["offset"] = lock["offset"]
            tempo["phase_lock"] = lock
    except Exception:
        pass

    progress(80, "整理波形与拍线")
    chunk_count = min(2400, len(samples))
    chunks = np.array_split(np.abs(samples), chunk_count)
    waveform = [round(float(np.max(chunk)), 4) for chunk in chunks if len(chunk)]
    elapsed = round(time.perf_counter() - started, 3)
    progress(100, "极速拍线完成（未运行 Basic Pitch）")
    return {
        "revision": 9,
        "duration": len(samples) / SR,
        "audio_sha256": audio_sha256,
        "waveform": waveform,
        "tempo": tempo,
        "elapsed_seconds": elapsed,
        "cached": False,
        "fast_timing_only": True,
        "candidates": [],
        "timing_attacks": [note.data() for note in attacks],
        "fused_attacks": 0,
        "engine": "Fast Timing Only · FFmpeg RMS/STFT · no Basic Pitch",
        "note": "此模式只估计 BPM / Offset 与波形；传统 CPU 生谱前请运行完整采音分析。",
    }
