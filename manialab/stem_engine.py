"""RTX 4050 (6 GB VRAM) 5-stem separation engine with global cache integration.

Primary musical actors: ``vocals``, ``drums``, ``piano``, ``guitar``, ``other``.
``bass`` is retained solely as an auxiliary low-end energy cue and never competes
as a primary note-taking actor.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, istft, sosfiltfilt, stft

from .audio_io import decode
from .cancellation import stop_process
from .media_cache import MediaCache
from .v32_vocal_boost import (
    DEMUCS_MODEL_FILENAME,
    DEMUCS_SAMPLE_RATE,
    _decode_stereo,
    _run_demucs_worker,
)
from .worker_process import start_worker


PRIMARY_ACTORS = ("vocals", "drums", "piano", "guitar", "other")
AUX_STEMS = ("bass",)
ALL_STEMS = (*PRIMARY_ACTORS, *AUX_STEMS)
TARGET_SR = 22050

ENGINE_BS_ROFORMER_SW = "bs_roformer_sw"
ENGINE_HTDEMUCS_6S = "htdemucs_6s"
ENGINE_HDEMUCS_4S = "hdemucs_4s"
ENGINE_SPECTRAL_FALLBACK = "spectral_fallback"
NEURAL_ENGINES = (ENGINE_BS_ROFORMER_SW, ENGINE_HTDEMUCS_6S)


def _safe_band(samples: np.ndarray, sr: int, low_hz: float | None, high_hz: float | None) -> np.ndarray:
    nyq = sr * 0.5
    if low_hz is not None and high_hz is not None:
        lo = max(1e-4, min(0.98, low_hz / nyq))
        hi = max(lo + 1e-4, min(0.99, high_hz / nyq))
        sos = butter(3, [lo, hi], btype="bandpass", output="sos")
    elif low_hz is not None:
        lo = max(1e-4, min(0.98, low_hz / nyq))
        sos = butter(3, lo, btype="highpass", output="sos")
    elif high_hz is not None:
        hi = max(1e-4, min(0.99, high_hz / nyq))
        sos = butter(3, hi, btype="lowpass", output="sos")
    else:
        return samples.astype(np.float32, copy=False)
    if samples.size < 32:
        return samples.astype(np.float32, copy=False)
    return sosfiltfilt(sos, samples.astype(np.float64, copy=False)).astype(np.float32)


def spectral_decompose_5stems(samples: np.ndarray, sample_rate: int = TARGET_SR) -> dict[str, np.ndarray]:
    """Deterministic CPU-only HPSS + frequency/timbre proxy decomposition.

    Explicitly marked ``neural=False, source="spectral_fallback"`` and stored
    under its own cache slot so it never masquerades as BS-Roformer/HTDemucs.
    """
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.ndim != 1 or sample_rate <= 0:
        raise ValueError("音频输入无效")
    n = int(audio.size)
    if n == 0:
        empty = np.empty(0, dtype=np.float32)
        return {name: empty.copy() for name in ALL_STEMS}

    if n < 256:
        zeros = np.zeros(n, dtype=np.float32)
        return {
            "vocals": zeros.copy(),
            "drums": zeros.copy(),
            "piano": zeros.copy(),
            "guitar": zeros.copy(),
            "other": audio.copy(),
            "bass": _safe_band(audio, sample_rate, None, 160.0),
        }

    # Lightweight HPSS via median filtering on magnitude STFT.
    nperseg = min(1024, max(256, 1 << int(np.floor(np.log2(n)))))
    noverlap = nperseg // 2
    freqs, _times, spec = stft(audio, fs=sample_rate, nperseg=nperseg, noverlap=noverlap, boundary="zeros")
    mag = np.abs(spec)
    harmonic_mag = median_filter(mag, size=(1, 9))
    percussive_mag = median_filter(mag, size=(9, 1))
    denom = harmonic_mag + percussive_mag + 1e-8
    h_mask = (harmonic_mag ** 2) / (harmonic_mag ** 2 + percussive_mag ** 2 + 1e-12)
    p_mask = 1.0 - h_mask
    del denom

    _, drums_raw = istft(spec * p_mask, fs=sample_rate, nperseg=nperseg, noverlap=noverlap, boundary=True)
    _, harm_raw = istft(spec * h_mask, fs=sample_rate, nperseg=nperseg, noverlap=noverlap, boundary=True)

    def _fit(arr: np.ndarray) -> np.ndarray:
        out = arr[:n].astype(np.float32, copy=False)
        if out.size < n:
            out = np.pad(out, (0, n - out.size))
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    drums = _fit(drums_raw)
    harm = _fit(harm_raw)
    bass = _fit(_safe_band(harm, sample_rate, 30.0, 180.0))
    vocals = _fit(_safe_band(harm, sample_rate, 280.0, 3400.0))
    piano = _fit(_safe_band(audio, sample_rate, 800.0, 5200.0) * 0.55)
    guitar = _fit(_safe_band(harm, sample_rate, 180.0, 1400.0) * 0.6)
    other = _fit(_safe_band(harm, sample_rate, 3400.0, min(9500.0, sample_rate * 0.45)))

    del freqs, spec, mag, harmonic_mag, percussive_mag, h_mask, p_mask
    return {
        "vocals": vocals,
        "drums": drums,
        "piano": piano,
        "guitar": guitar,
        "other": other,
        "bass": bass,
    }


def _find_roformer_model(resources: Path, data_root: Path) -> Path | None:
    env_model = os.environ.get("MANIALAB_ROFORMER_MODEL")
    if env_model:
        candidate = Path(env_model).expanduser()
        if candidate.is_file():
            return candidate.resolve()
    for base in (resources / "assets" / "deep", data_root / "models" / "stems"):
        if not base.is_dir():
            continue
        for item in sorted(base.iterdir()):
            if item.is_file() and "roformer" in item.name.casefold() and item.suffix.lower() in (".ckpt", ".onnx", ".pth", ".safetensors"):
                return item.resolve()
    return None


def _stem_python() -> Path | None:
    for env_name in ("MANIALAB_STEM_PYTHON", "MANIALAB_DEEP_PYTHON"):
        val = os.environ.get(env_name)
        if val and Path(val).expanduser().is_file():
            return Path(val).expanduser().resolve()
    return None


def _split_clean_other_stem(other_stem: np.ndarray, sample_rate: int = TARGET_SR) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a neural vocal/drum-free ``other`` stem into distinct piano/guitar/other proxies."""
    arr = np.asarray(other_stem, dtype=np.float32)
    n = int(arr.size)
    if n < 256:
        zeros = np.zeros(n, dtype=np.float32)
        return zeros.copy(), zeros.copy(), arr.copy()
    nperseg = min(1024, max(256, 1 << int(np.floor(np.log2(n)))))
    noverlap = nperseg // 2
    _freqs, _times, spec = stft(arr, fs=sample_rate, nperseg=nperseg, noverlap=noverlap, boundary="zeros")
    mag = np.abs(spec)
    h_mag = median_filter(mag, size=(1, 9))
    p_mag = median_filter(mag, size=(9, 1))
    h_mask = (h_mag ** 2) / (h_mag ** 2 + p_mag ** 2 + 1e-12)
    _, attack_raw = istft(spec * (1.0 - h_mask), fs=sample_rate, nperseg=nperseg, noverlap=noverlap, boundary=True)
    _, sustain_raw = istft(spec * h_mask, fs=sample_rate, nperseg=nperseg, noverlap=noverlap, boundary=True)

    def _fit(buf: np.ndarray) -> np.ndarray:
        out = buf[:n].astype(np.float32, copy=False)
        if out.size < n:
            out = np.pad(out, (0, n - out.size))
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    piano = _fit(_safe_band(_fit(attack_raw) * 0.75 + arr * 0.25, sample_rate, 600.0, 5600.0))
    guitar = _fit(_safe_band(_fit(sustain_raw), sample_rate, 180.0, 1800.0))
    other = _fit(_safe_band(_fit(sustain_raw), sample_rate, 1800.0, min(9500.0, sample_rate * 0.45)))
    return piano, guitar, other


def _find_hdemucs_4s_runtime(resources: Path, data_root: Path, v32_engine=None) -> tuple[Path | None, Path | None]:
    """Locate an installed V32/CUDA Python and local ``hdemucs_high_trained.pt`` checkpoint."""
    candidates_py: list[Path] = []
    if v32_engine is not None and getattr(v32_engine, "python", None) is not None:
        candidates_py.append(Path(v32_engine.python))
    env_py = _stem_python()
    if env_py is not None:
        candidates_py.append(env_py)
    candidates_py.extend([
        data_root / "mapperatorinator-v32" / "venv" / "Scripts" / "python.exe",
        data_root / "mapperatorinator-v32" / "venv" / "bin" / "python",
    ])
    py = next((p.resolve() for p in candidates_py if p.is_file()), None)

    candidates_model: list[Path] = [
        data_root / "models" / "demucs" / DEMUCS_MODEL_FILENAME,
        resources / "assets" / "deep" / DEMUCS_MODEL_FILENAME,
    ]
    env_cache = os.getenv("MANIALAB_CACHE_ROOT")
    if env_cache:
        candidates_model.append(Path(env_cache) / "demucs" / DEMUCS_MODEL_FILENAME)
    model = next((p.resolve() for p in candidates_model if p.is_file()), None)
    return py, model


class StemEngine:
    """Orchestrates cached 5-stem separation for RTX 4050 6 GB + CPU fallback."""

    def __init__(self, resources: str | Path, data_root: str | Path, *, separator=None, v32_engine=None):
        self.resources = Path(resources).resolve()
        self.data_root = Path(data_root).resolve()
        self.separator = separator
        self.v32_engine = v32_engine

    def status(self, preferred_engine: str = ENGINE_BS_ROFORMER_SW) -> dict:
        py = _stem_python()
        roformer_model = _find_roformer_model(self.resources, self.data_root)
        bs_ready = bool(py and roformer_model)
        demucs6_ready = bool(
            (self.separator is not None and self.separator.status().get("available"))
            or (py and (self.resources / "assets" / "deep" / "htdemucs_6s.th").is_file())
        )
        demucs4_py, demucs4_model = _find_hdemucs_4s_runtime(self.resources, self.data_root, self.v32_engine)
        demucs4_ready = bool(demucs4_py and demucs4_model)
        return {
            "preferred": preferred_engine if preferred_engine in NEURAL_ENGINES else ENGINE_BS_ROFORMER_SW,
            "primary_actors": list(PRIMARY_ACTORS),
            "aux_stems": list(AUX_STEMS),
            "engines": {
                ENGINE_BS_ROFORMER_SW: {
                    "available": bs_ready,
                    "label": "BS-Roformer-SW（6 轨高质 FP16）",
                    "neural": True,
                },
                ENGINE_HTDEMUCS_6S: {
                    "available": demucs6_ready,
                    "label": "HTDemucs-6s（CUDA 极速回退）",
                    "neural": True,
                },
                ENGINE_HDEMUCS_4S: {
                    "available": demucs4_ready,
                    "label": "HDemucs 4 轨神经分离（RTX 4050 CUDA + 干净伴奏拆分）",
                    "neural": True,
                },
                ENGINE_SPECTRAL_FALLBACK: {
                    "available": True,
                    "label": "轻量频谱近似（无 GPU/无权重离线回退）",
                    "neural": False,
                },
            },
        }

    def _run_gpu_worker(
        self,
        *,
        engine_id: str,
        audio_path: Path,
        output_dir: Path,
        cancelled,
        progress,
    ) -> tuple[dict[str, np.ndarray], int, dict]:
        py = _stem_python()
        worker_script = self.resources / "scripts" / "separate_5stems_worker.py"
        if not py or not worker_script.is_file():
            raise ValueError(f"分轨引擎 {engine_id} 的独立 GPU Worker 未就绪")
        output_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(py), str(worker_script),
            "--engine", engine_id,
            "--input", str(audio_path),
            "--output", str(output_dir),
            "--device", "auto",
            "--fp16",
        ]
        model_path = _find_roformer_model(self.resources, self.data_root) if engine_id == ENGINE_BS_ROFORMER_SW else None
        if model_path is not None:
            cmd.extend(["--model", str(model_path)])
        log_path = output_dir / "worker.log"
        started = time.monotonic()
        with log_path.open("w", encoding="utf-8") as log_stream:
            proc = start_worker(
                cmd,
                cancelled=cancelled,
                stdout=log_stream,
                stderr=log_stream,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                env=os.environ | {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
            )
            try:
                while proc.poll() is None:
                    if cancelled():
                        raise InterruptedError("已取消 5 轨分离")
                    if time.monotonic() - started > 3600:
                        raise ValueError("5 轨分离超过 1 小时，已中止")
                    progress(40, f"{engine_id} 顺序显存分轨中 · {int(time.monotonic() - started)}s")
                    time.sleep(0.25)
            finally:
                stop_process(proc, cancelled, terminate_timeout=10, kill_timeout=10)
        manifest_file = output_dir / "worker_manifest.json"
        if proc.returncode or not manifest_file.is_file():
            raise ValueError(f"5 轨分离子进程失败，详情见 {log_path}")
        meta = json.loads(manifest_file.read_text(encoding="utf-8"))
        sr = int(meta.get("sample_rate", TARGET_SR))
        stems = {}
        for name in ALL_STEMS:
            npy = output_dir / f"{name}.npy"
            if npy.is_file():
                stems[name] = np.load(npy, allow_pickle=False).astype(np.float32, copy=False)
        if not all(actor in stems for actor in PRIMARY_ACTORS):
            raise ValueError(f"5 轨分离输出缺少主角声部：{PRIMARY_ACTORS}")
        return stems, sr, meta

    def separate_to_cache(
        self,
        audio_path: str | Path,
        *,
        audio_sha256: str,
        media_cache: MediaCache,
        engine_id: str = ENGINE_BS_ROFORMER_SW,
        work_dir: str | Path | None = None,
        progress=lambda _p, _m: None,
        cancelled=lambda: False,
        allow_fallback: bool = True,
        title: str | None = None,
    ) -> tuple[dict[str, np.ndarray], dict]:
        if engine_id not in NEURAL_ENGINES:
            raise ValueError(f"不支持的 5 轨分离引擎：{engine_id}")
        source = Path(audio_path)

        # 1. Hit exact requested neural cache slot first.
        cached = media_cache.get_stems(audio_sha256, engine_id)
        if cached is not None:
            progress(60, f"命中全局 {engine_id} 5 轨缓存")
            return cached

        # 2. Try requested neural engine if available.
        st = self.status(engine_id)
        eng_info = st["engines"][engine_id]
        tmp_root = Path(tempfile.mkdtemp(prefix="ml-5stem-", dir=str(work_dir) if work_dir else None))
        try:
            if eng_info["available"]:
                if engine_id == ENGINE_HTDEMUCS_6S and self.separator is not None and self.separator.status().get("available") and not _stem_python():
                    progress(15, "调用 HTDemucs-6s 6 轨分离")
                    stem_dir, rep = self.separator.separate(
                        source, tmp_root, progress=progress, cancelled=cancelled, include_beats=False,
                    )
                    stems = {
                        name: np.load(Path(stem_dir) / f"{name}.npy", allow_pickle=False).astype(np.float32, copy=False)
                        for name in ALL_STEMS
                        if (Path(stem_dir) / f"{name}.npy").is_file()
                    }
                    manifest = media_cache.put_stems(
                        audio_sha256, engine_id, stems,
                        sample_rate=TARGET_SR, source="htdemucs_6s_local",
                        neural=True, model_info=rep, title=title,
                    )
                    return stems, manifest
                stems, sr, meta = self._run_gpu_worker(
                    engine_id=engine_id, audio_path=source, output_dir=tmp_root / "worker",
                    cancelled=cancelled, progress=progress,
                )
                manifest = media_cache.put_stems(
                    audio_sha256, engine_id, stems,
                    sample_rate=sr, source=engine_id, neural=True, model_info=meta, title=title,
                )
                return stems, manifest

            # 3. Try alternate neural engine if primary isn't installed.
            alt_engine = ENGINE_HTDEMUCS_6S if engine_id == ENGINE_BS_ROFORMER_SW else ENGINE_BS_ROFORMER_SW
            alt_cached = media_cache.get_stems(audio_sha256, alt_engine)
            if alt_cached is not None:
                progress(60, f"命中备选 {alt_engine} 5 轨缓存")
                return alt_cached

            # 3b. Auto-use locally installed V32 CUDA HDemucs 4-stem neural separator!
            demucs4_py, demucs4_model = _find_hdemucs_4s_runtime(self.resources, self.data_root, self.v32_engine)
            if demucs4_py is not None and demucs4_model is not None:
                d4_cached = media_cache.get_stems(audio_sha256, ENGINE_HDEMUCS_4S)
                if d4_cached is not None:
                    progress(60, "命中 HDemucs 4 轨神经分离缓存")
                    return d4_cached
                try:
                    source_wave = tmp_root / "source-44100.wav"
                    progress(10, "解码音频准备 HDemucs 神经分轨")
                    _decode_stereo(
                        source, source_wave, sample_rate=DEMUCS_SAMPLE_RATE,
                        progress=progress, cancelled=cancelled,
                    )
                    worker_out = tmp_root / "hdemucs4s"
                    report = _run_demucs_worker(
                        source_wave, worker_out, demucs4_model,
                        resources=self.resources, python=demucs4_py,
                        progress=progress, cancelled=cancelled,
                    )
                    vocals = np.load(worker_out / "vocals.npy", allow_pickle=False).astype(np.float32, copy=False)
                    drums = np.load(worker_out / "drums.npy", allow_pickle=False).astype(np.float32, copy=False)
                    bass = np.load(worker_out / "bass.npy", allow_pickle=False).astype(np.float32, copy=False)
                    raw_other = np.load(worker_out / "other.npy", allow_pickle=False).astype(np.float32, copy=False)
                    piano, guitar, other = _split_clean_other_stem(raw_other, sample_rate=TARGET_SR)
                    stems = {
                        "vocals": vocals,
                        "drums": drums,
                        "piano": piano,
                        "guitar": guitar,
                        "other": other,
                        "bass": bass,
                    }
                    manifest = media_cache.put_stems(
                        audio_sha256,
                        ENGINE_HDEMUCS_4S,
                        stems,
                        sample_rate=TARGET_SR,
                        source="hdemucs_4s_cuda",
                        neural=True,
                        model_info={
                            "requested_engine": engine_id,
                            "checkpoint": str(demucs4_model.name),
                            "elapsed_seconds": report.get("elapsed_seconds"),
                        },
                        title=title,
                    )
                    return stems, manifest
                except InterruptedError:
                    raise
                except Exception as exc:
                    if not allow_fallback:
                        raise ValueError(f"HDemucs 4 轨神经分离失败：{exc}") from exc
                    progress(30, f"HDemucs 分轨异常，降级为离线频谱近似：{str(exc)[:80]}")

            if not allow_fallback:
                raise ValueError(f"分轨引擎 {engine_id} 未就绪，且已禁用离线回退")

            # 4. Honest CPU spectral fallback cached in its OWN slot (never masks neural slots).
            fb_cached = media_cache.get_stems(audio_sha256, ENGINE_SPECTRAL_FALLBACK)
            if fb_cached is not None:
                progress(60, "命中离线频谱 5 轨缓存（非神经分离）")
                return fb_cached
            progress(20, "未检测到神经分轨权重，使用离线频谱 5 轨近似")
            samples = decode(source, tmp_root, cancelled=cancelled)
            stems = spectral_decompose_5stems(samples, sample_rate=TARGET_SR)
            manifest = media_cache.put_stems(
                audio_sha256,
                ENGINE_SPECTRAL_FALLBACK,
                stems,
                sample_rate=TARGET_SR,
                source=ENGINE_SPECTRAL_FALLBACK,
                neural=False,
                model_info={"requested_engine": engine_id, "fallback_reason": "neural_weights_unavailable"},
                title=title,
            )
            return stems, manifest
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
