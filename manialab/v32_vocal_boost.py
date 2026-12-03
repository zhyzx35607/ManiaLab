"""V32-only vocal-forward inference audio with original-source-safe caching."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid

import imageio_ffmpeg
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, sosfiltfilt

from .audio_io import run_hidden_cancellable
from .cancellation import stop_process
from .separation import MODEL_SHA256, sha256_file
from .worker_process import start_worker


SAMPLE_RATE = 22050
DEMUCS_SAMPLE_RATE = 44100
DEMUCS_MODEL_FILENAME = "hdemucs_high_trained.pt"
DEMUCS_MODEL_URL = f"https://download.pytorch.org/torchaudio/models/{DEMUCS_MODEL_FILENAME}"
DEMUCS_MODEL_BYTES = 334697255
SOURCES = ("vocals", "drums", "bass", "other")
_CACHE_REVISION = 3
_MAX_WORKER_SECONDS = 7200
_MODEL_DOWNLOAD_TIMEOUT_SECONDS = 120
_POLL_SECONDS = 0.25


@dataclass(frozen=True)
class VocalBoostResult:
    inference_path: Path
    stems: dict[str, np.ndarray]
    report: dict
    sample_rate: int = SAMPLE_RATE


def _cancelled(cancelled):
    if cancelled():
        raise InterruptedError("V32 人声凸显预处理已取消")


def _read_audio(path: Path) -> np.ndarray:
    """Read a finite stereo float WAV into a normalized float32 array."""
    sample_rate, data = wavfile.read(path)
    if sample_rate != SAMPLE_RATE or data.ndim != 2 or data.shape[1] != 2:
        raise ValueError("解码后的音频必须为 22050 Hz 立体声")
    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        scale = float(max(abs(info.min), info.max))
        samples = data.astype(np.float32) / scale
    else:
        samples = data.astype(np.float32, copy=False)
    if samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("音频为空或含有非有限样本")
    return np.ascontiguousarray(samples)


def _decode_stereo(
    audio_path: Path,
    wave_path: Path,
    *,
    sample_rate: int,
    progress,
    cancelled,
):
    _cancelled(cancelled)
    wave_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin", "-y",
        "-i", str(audio_path), "-vn", "-ac", "2", "-ar", str(sample_rate),
        "-c:a", "pcm_f32le", str(wave_path),
    ]
    try:
        result = run_hidden_cancellable(command, cancelled, timeout=180)
    except subprocess.TimeoutExpired as error:
        raise TimeoutError("FFmpeg 解码超过 180 秒，已停止人声预处理") from error
    _cancelled(cancelled)
    if result.returncode:
        message = result.stderr.decode("utf-8", errors="replace").splitlines()
        detail = message[-1][:240] if message else "FFmpeg 解码失败"
        raise ValueError(detail)
    progress(4, "V32 人声凸显音频已解码")


def _limited(samples: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 0.95:
        samples = samples * (0.95 / peak)
    return np.ascontiguousarray(samples, dtype=np.float32)


def write_stereo_feed(
    samples: np.ndarray,
    sample_rate: int,
    destination: str | Path,
) -> Path:
    """Write normalized mono/stereo float samples as stable 2-channel PCM16 WAV.

    Mono input is duplicated to left/right; this keeps the V32 input format
    consistent while its decoder folds it back to the model's mono stream. PCM16
    remains readable by the upstream pydub WAV decoder without a PATH FFmpeg.
    The source array and imported project audio are never modified.
    """
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("音频采样率必须为正整数")
    samples = np.asarray(samples)
    if samples.dtype != np.float32:
        samples = samples.astype(np.float32)
    if samples.ndim == 1:
        samples = np.column_stack((samples, samples))
    if (samples.ndim != 2 or samples.shape[1] != 2 or not len(samples)
            or not np.isfinite(samples).all()):
        raise ValueError("V32 临时喂耳音频必须是有限的 mono 或 stereo 样本")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}-{uuid.uuid4().hex}.pending.wav")
    try:
        pcm16 = np.rint(np.clip(samples, -0.95, 0.95) * 32767).astype(np.int16)
        wavfile.write(temporary, sample_rate, np.ascontiguousarray(pcm16))
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def write_vocal_gap_feed(
    stems: dict[str, np.ndarray],
    *,
    output_path: str | Path,
) -> Path:
    """Write the mono vocals + 0.15 drums second-pass feed for V32."""
    vocals = stems.get("vocals")
    if not isinstance(vocals, np.ndarray) or vocals.ndim != 1 or not len(vocals):
        raise ValueError("双路补洞需要有效的 mono vocals 声部")
    vocals = np.asarray(vocals, dtype=np.float32)
    drums = stems.get("drums")
    if drums is None:
        drums = np.zeros_like(vocals)
    if not isinstance(drums, np.ndarray) or drums.ndim != 1 or len(drums) != len(vocals):
        raise ValueError("双路补洞 drums 声部必须与 vocals 等长")
    mix = _limited(vocals + 0.15 * np.asarray(drums, dtype=np.float32))
    return write_stereo_feed(mix, SAMPLE_RATE, output_path)


def _dsp_process(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a narrowed/clarified stereo mix and a mono center-vocal reference."""
    left, right = samples[:, 0], samples[:, 1]
    mid = (left + right) * 0.5
    side = (left - right) * 0.5
    sos = butter(2, (600, 4500), btype="bandpass", fs=SAMPLE_RATE, output="sos")
    if len(mid) > 32:
        clarity = sosfiltfilt(sos, mid).astype(np.float32, copy=False)
    else:
        clarity = sosfilt(sos, mid).astype(np.float32, copy=False)
    center = mid + 0.25 * clarity
    boosted = np.column_stack((center + side * 0.35, center - side * 0.35))
    vocal_reference = _limited(center)
    return _limited(boosted), vocal_reference


def dsp_vocal_reference(
    audio_path: str | Path,
    *,
    cache_root: str | Path,
    progress=lambda _percent, _message: None,
    cancelled=lambda: False,
) -> np.ndarray:
    """Create/reuse the lightweight center-vocal reference for gap-fill only."""
    audio_path = Path(audio_path).resolve()
    cache_root = Path(cache_root).resolve()
    audio_sha = sha256_file(audio_path, cancelled=cancelled)
    cache = cache_root / "vocal-boost" / audio_sha
    cached_stem = cache / "dsp_vocals.npy"
    cached_manifest = cache / "dsp-cache.json"
    if cached_stem.is_file() and cached_manifest.is_file():
        try:
            identity = json.loads(cached_manifest.read_text(encoding="utf-8"))
            if identity == {"revision": _CACHE_REVISION, "audio_sha256": audio_sha,
                            "sample_rate": SAMPLE_RATE, "kind": "dsp_vocal_reference"}:
                samples = np.load(cached_stem, allow_pickle=False)
                if (samples.dtype == np.float32 and samples.ndim == 1 and len(samples)
                        and np.isfinite(samples).all()):
                    return samples
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dsp-decode-", dir=cache) as temporary:
        source_wave = Path(temporary) / "decoded.wav"
        _decode_stereo(audio_path, source_wave, sample_rate=SAMPLE_RATE,
                       progress=progress, cancelled=cancelled)
        samples = _read_audio(source_wave)
    _mix, vocals = _dsp_process(samples)
    _cancelled(cancelled)
    temporary_stem = cache / f".dsp-vocals-{uuid.uuid4().hex}.pending"
    try:
        with temporary_stem.open("xb") as stream:
            np.save(stream, vocals, allow_pickle=False)
        temporary_stem.replace(cached_stem)
        temporary_manifest = cache / f".dsp-cache-{uuid.uuid4().hex}.pending"
        try:
            temporary_manifest.write_text(json.dumps({
                "revision": _CACHE_REVISION,
                "audio_sha256": audio_sha,
                "sample_rate": SAMPLE_RATE,
                "kind": "dsp_vocal_reference",
            }, sort_keys=True), encoding="utf-8")
            temporary_manifest.replace(cached_manifest)
        finally:
            temporary_manifest.unlink(missing_ok=True)
    finally:
        temporary_stem.unlink(missing_ok=True)
    return vocals


def _default_model_cache_root(cache_root: Path) -> Path:
    """Find the application data root from its project/audio-work cache path."""
    for candidate in (cache_root, *cache_root.parents):
        if candidate.name.casefold() == "projects":
            return candidate.parent / "models" / "demucs"
    return cache_root.parent / "models" / "demucs"


def _download_demucs_weights(
    destination: Path,
    *,
    progress,
    cancelled,
    timeout: float = _MODEL_DOWNLOAD_TIMEOUT_SECONDS,
    opener=None,
) -> Path:
    """Download the pinned checkpoint into a per-user cache, never into resources."""
    destination = Path(destination)
    if timeout <= 0:
        raise ValueError("Demucs 下载超时必须为正数")
    destination.parent.mkdir(parents=True, exist_ok=True)
    opener = opener or urllib.request.urlopen
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.pending")
    deadline = time.monotonic() + timeout
    digest = hashlib.sha256()
    downloaded = 0
    last_progress = -1

    def time_remaining():
        _cancelled(cancelled)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Demucs 权重下载超过时限")
        return remaining

    try:
        with opener(DEMUCS_MODEL_URL, timeout=min(15.0, time_remaining())) as response:
            # HTTPResponse.read1 checks the clock between socket reads instead of
            # waiting for a full MiB when a slow server trickles data.
            read = getattr(response, "read1", response.read)
            with temporary.open("xb") as output:
                while True:
                    time_remaining()
                    chunk = read(min(1024 * 1024, DEMUCS_MODEL_BYTES - downloaded + 1))
                    if not chunk:
                        break
                    downloaded += len(chunk)
                    if downloaded > DEMUCS_MODEL_BYTES:
                        raise ValueError("Demucs 权重大小超过固定检查点")
                    digest.update(chunk)
                    output.write(chunk)
                    percent = round(20 * downloaded / DEMUCS_MODEL_BYTES)
                    if percent > last_progress:
                        progress(percent, (
                            f"按需下载 Hybrid Demucs 权重 · {downloaded // (1024 * 1024)} MiB"
                        ))
                        last_progress = percent
                output.flush()
                os.fsync(output.fileno())
        time_remaining()
        if downloaded != DEMUCS_MODEL_BYTES:
            raise ValueError(
                f"Demucs 权重大小不匹配：{downloaded} / {DEMUCS_MODEL_BYTES} bytes"
            )
        actual_hash = digest.hexdigest()
        if actual_hash != MODEL_SHA256:
            raise ValueError("Demucs 权重 SHA-256 校验失败")

        # Another task may have completed the same download while this one ran.
        if destination.is_file():
            try:
                if (destination.stat().st_size == DEMUCS_MODEL_BYTES
                        and sha256_file(destination, cancelled=cancelled) == MODEL_SHA256):
                    return destination
            except InterruptedError:
                raise
            except OSError:
                pass
        _cancelled(cancelled)
        temporary.replace(destination)
        progress(20, "Hybrid Demucs 权重已通过校验并缓存")
        return destination
    finally:
        temporary.unlink(missing_ok=True)


def _demucs_model(
    resources: Path,
    cache_root: Path,
    *,
    model_cache_root: str | Path | None,
    progress,
    cancelled,
) -> tuple[Path | None, list[str]]:
    cache_directory = (
        Path(model_cache_root).expanduser().resolve()
        if model_cache_root is not None
        else _default_model_cache_root(cache_root)
    )
    cached = cache_directory / DEMUCS_MODEL_FILENAME
    candidates = [resources / "assets" / "deep" / DEMUCS_MODEL_FILENAME, cached]
    configured = os.environ.get("MANIALAB_DEMUCS_MODEL")
    if configured:
        candidates.insert(0, Path(configured).expanduser())
    seen, reasons = set(), []
    for candidate in candidates:
        _cancelled(cancelled)
        try:
            resolved = candidate.resolve()
        except OSError:
            reasons.append(f"无法解析权重路径 {candidate}")
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if not resolved.is_file():
            reasons.append(f"权重不存在：{resolved}")
            continue
        try:
            if resolved.stat().st_size != DEMUCS_MODEL_BYTES:
                reasons.append(f"权重大小不匹配：{resolved}")
                continue
            digest = sha256_file(resolved, cancelled=cancelled)
        except InterruptedError:
            raise
        except OSError as error:
            reasons.append(f"权重不可读：{resolved}（{type(error).__name__}）")
            continue
        if digest != MODEL_SHA256:
            reasons.append(f"权重 SHA-256 不匹配：{resolved}")
            continue
        return resolved, reasons
    if any(os.getenv(name, "").strip().casefold() in {"1", "on", "yes", "true"}
           for name in ("MANIALAB_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")):
        reasons.append("已启用离线模式，跳过 Demucs 权重按需下载")
        return None, reasons
    try:
        downloaded = _download_demucs_weights(
            cached, progress=progress, cancelled=cancelled,
        )
        return downloaded.resolve(), reasons
    except InterruptedError:
        raise
    except Exception as error:
        _cancelled(cancelled)
        detail = str(error).partition("\n")[0][:160]
        reasons.append(f"按需下载失败：{type(error).__name__}: {detail}")
        return None, reasons


def _valid_demucs_cache(cache: Path, audio_sha: str):
    manifest_path = cache / "demucs-cache.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest != {
            "revision": _CACHE_REVISION,
            "audio_sha256": audio_sha,
            "model_sha256": MODEL_SHA256,
            "sample_rate": SAMPLE_RATE,
            "sources": list(SOURCES),
        }:
            return None
        stems = {}
        lengths = set()
        for name in SOURCES:
            stem = np.load(cache / "demucs" / f"{name}.npy", allow_pickle=False)
            if (stem.dtype != np.float32 or stem.ndim != 1 or not len(stem)
                    or not np.isfinite(stem).all()):
                return None
            stems[name] = stem
            lengths.add(len(stem))
        feed = cache / "demucs_feed.wav"
        if len(lengths) != 1 or not feed.is_file():
            return None
        separation = json.loads((cache / "demucs" / "separation.json").read_text(
            encoding="utf-8"))
        seconds = float(separation.get("elapsed_seconds", 0.0))
        if not np.isfinite(seconds) or seconds < 0:
            seconds = 0.0
        return stems, feed, seconds
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def _mix_demucs(stems: dict[str, np.ndarray]) -> np.ndarray:
    lengths = {len(stems[name]) for name in SOURCES}
    if len(lengths) != 1:
        raise ValueError("Demucs 声部长度不一致，拒绝生成喂耳混音")
    expected_length = next(iter(lengths))
    melody = stems["piano"] if "piano" in stems else stems["other"]
    if (not isinstance(melody, np.ndarray) or melody.ndim != 1
            or len(melody) != expected_length or not np.isfinite(melody).all()):
        raise ValueError("Demucs piano 声部无效或长度不一致，拒绝生成喂耳混音")
    mix = (
        1.35 * stems["vocals"] + 0.50 * stems["drums"]
        + 0.15 * stems["bass"] + 0.65 * melody
    )
    return _limited(mix)


def _atomic_wav(path: Path, samples: np.ndarray):
    write_stereo_feed(samples, SAMPLE_RATE, path)


def _run_demucs_worker(
    source_wave: Path,
    destination: Path,
    model_path: Path,
    *,
    resources: Path,
    python: str | Path | None,
    progress,
    cancelled,
) -> dict:
    if not python or not Path(python).is_file():
        raise FileNotFoundError("V32 venv Python 不可用")
    script = resources / "scripts" / "v32_separate_vocals.py"
    if not script.is_file():
        raise FileNotFoundError(f"V32 Demucs worker 脚本缺失：{script}")
    destination.mkdir(parents=True, exist_ok=True)
    log = destination / "worker.log"
    command = [
        str(python), str(script), "--source", str(source_wave),
        "--output", str(destination), "--model", str(model_path), "--threads", "2",
    ]
    started = time.monotonic()
    process = None
    try:
        with log.open("w", encoding="utf-8", errors="replace") as stream:
            process = start_worker(
                command, cancelled=cancelled, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            offset = 0
            while process.poll() is None:
                _cancelled(cancelled)
                if time.monotonic() - started > _MAX_WORKER_SECONDS:
                    stop_process(process, cancelled, terminate_timeout=10, kill_timeout=10)
                    raise TimeoutError("Demucs 人声分离超过两小时，已停止")
                try:
                    with log.open("r", encoding="utf-8", errors="replace") as reader:
                        reader.seek(offset)
                        lines = reader.readlines()
                        offset = reader.tell()
                    for line in lines:
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(record, dict) and isinstance(record.get("progress"), int):
                            progress(min(88, 4 + round(record["progress"] * 0.84)),
                                     record.get("message", "Demucs 人声分离中"))
                except OSError:
                    pass
                time.sleep(_POLL_SECONDS)
            if process.returncode:
                tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-1:]
                detail = tail[0][:240] if tail else "Demucs worker 返回错误"
                raise RuntimeError(detail)
    finally:
        if process is not None and process.poll() is None:
            stop_process(process, cancelled, terminate_timeout=10, kill_timeout=10)
    report_path = destination / "separation.json"
    if not report_path.is_file():
        raise RuntimeError("Demucs worker 未生成分离结果清单")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("model_sha256") != MODEL_SHA256:
        raise RuntimeError("Demucs worker 使用的权重不匹配")
    return report


def _prepare_demucs(
    audio_path: Path,
    *,
    audio_sha: str,
    cache: Path,
    resources: Path,
    python: str | Path | None,
    model_cache_root: str | Path | None,
    progress,
    cancelled,
):
    model, lookup_reasons = _demucs_model(
        resources,
        cache.parent.parent,
        model_cache_root=model_cache_root,
        progress=progress,
        cancelled=cancelled,
    )
    if model is None:
        key_reason = next((
            reason for reason in reversed(lookup_reasons)
            if "按需下载失败" in reason or "已启用离线模式" in reason
        ), None)
        raise FileNotFoundError(
            key_reason or "; ".join(lookup_reasons[-2:]) or "未找到有效 Demucs 权重"
        )
    cached = _valid_demucs_cache(cache, audio_sha)
    if cached is not None:
        stems, feed, seconds = cached
        return feed, stems, seconds, True

    cache.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    work = cache / f"demucs-work-{token}"
    work.mkdir()
    try:
        source_wave = work / "source-44100.wav"
        _decode_stereo(audio_path, source_wave, sample_rate=DEMUCS_SAMPLE_RATE,
                       progress=progress, cancelled=cancelled)
        started = time.monotonic()
        worker_output = work / "separated"
        worker_report = _run_demucs_worker(
            source_wave, worker_output, model,
            resources=resources, python=python, progress=progress,
            cancelled=cancelled,
        )
        separation_seconds = max(
            float(worker_report.get("elapsed_seconds", 0.0)),
            time.monotonic() - started,
        )
        stems = {}
        lengths = set()
        source_files = worker_report.get("sources")
        if not isinstance(source_files, dict):
            raise RuntimeError("Demucs worker 声部清单无效")
        staged_stems = cache / f"demucs-stems-{token}"
        staged_stems.mkdir()
        try:
            for name in SOURCES:
                filename = source_files.get(name)
                if not isinstance(filename, str) or Path(filename).name != filename:
                    raise RuntimeError(f"Demucs worker 缺少有效声部：{name}")
                stem = np.load(worker_output / filename, allow_pickle=False)
                if stem.ndim != 1 or not len(stem) or not np.isfinite(stem).all():
                    raise RuntimeError(f"Demucs worker 声部格式无效：{name}")
                stem = np.ascontiguousarray(stem, dtype=np.float32)
                stems[name] = stem
                lengths.add(len(stem))
                with (staged_stems / f"{name}.npy").open("xb") as stream:
                    np.save(stream, stem, allow_pickle=False)
            if len(lengths) != 1:
                raise RuntimeError("Demucs worker 声部时长不一致")
            mix = _mix_demucs(stems)
            feed = cache / "demucs_feed.wav"
            _atomic_wav(feed, mix)
            destination = cache / "demucs"
            destination.mkdir(exist_ok=True)
            for name in SOURCES:
                (staged_stems / f"{name}.npy").replace(destination / f"{name}.npy")
            separation_copy = {
                "elapsed_seconds": separation_seconds,
                "model_sha256": MODEL_SHA256,
                "sources": {name: f"{name}.npy" for name in SOURCES},
                "sample_rate": SAMPLE_RATE,
            }
            temporary_report = destination / f".separation-{token}.pending"
            try:
                temporary_report.write_text(json.dumps(separation_copy, sort_keys=True),
                                             encoding="utf-8")
                temporary_report.replace(destination / "separation.json")
            finally:
                temporary_report.unlink(missing_ok=True)
            identity = {
                "revision": _CACHE_REVISION,
                "audio_sha256": audio_sha,
                "model_sha256": MODEL_SHA256,
                "sample_rate": SAMPLE_RATE,
                "sources": list(SOURCES),
            }
            temporary_manifest = cache / f".demucs-cache-{token}.pending"
            try:
                temporary_manifest.write_text(json.dumps(identity, sort_keys=True),
                                              encoding="utf-8")
                temporary_manifest.replace(cache / "demucs-cache.json")
            finally:
                temporary_manifest.unlink(missing_ok=True)
        finally:
            staged_stems.rmdir()
        return feed, stems, separation_seconds, False
    finally:
        for child in work.iterdir():
            if child.is_dir():
                for nested in child.iterdir():
                    if nested.is_file():
                        nested.unlink(missing_ok=True)
                child.rmdir()
            elif child.is_file():
                child.unlink(missing_ok=True)
        work.rmdir()


def prepare_vocal_boost(
    audio_path: str | Path,
    *,
    mode: str,
    cache_root: str | Path,
    output_dir: str | Path,
    resources: str | Path,
    python: str | Path | None,
    model_cache_root: str | Path | None = None,
    gap_fill: bool,
    progress=lambda _percent, _message: None,
    cancelled=lambda: False,
) -> VocalBoostResult:
    """Prepare a temporary inference mix while leaving the imported audio untouched."""
    if mode not in ("off", "dsp", "demucs"):
        raise ValueError("人声凸显模式必须为 off、dsp 或 demucs")
    if type(gap_fill) is not bool:
        raise ValueError("双路人声补洞选项必须为布尔值")
    audio_path = Path(audio_path).resolve()
    cache_root = Path(cache_root).resolve()
    output_dir = Path(output_dir).resolve()
    resources = Path(resources).resolve()
    if not audio_path.is_file():
        raise ValueError("项目原始音频不存在")
    output_dir.mkdir(parents=True, exist_ok=True)
    _cancelled(cancelled)
    source_sha = sha256_file(audio_path, cancelled=cancelled)
    cache = cache_root / "vocal-boost" / source_sha
    cache.mkdir(parents=True, exist_ok=True)

    if mode == "off":
        stems = {}
        if gap_fill:
            stems["vocals"] = dsp_vocal_reference(
                audio_path, cache_root=cache_root,
                progress=progress, cancelled=cancelled,
            )
        return VocalBoostResult(
            audio_path,
            stems,
            dict(requested_mode="off", effective_mode="off", cache_hit=False,
                 separation_seconds=0.0, fallback_reason=None, audio_sha256=source_sha),
        )

    if mode == "demucs":
        try:
            feed, stems, seconds, cache_hit = _prepare_demucs(
                audio_path,
                audio_sha=source_sha,
                cache=cache,
                resources=resources,
                python=python,
                model_cache_root=model_cache_root,
                progress=progress,
                cancelled=cancelled,
            )
            _cancelled(cancelled)
            return VocalBoostResult(
                feed,
                stems,
                dict(requested_mode="demucs", effective_mode="demucs",
                     cache_hit=cache_hit, separation_seconds=seconds,
                     fallback_reason=None, audio_sha256=source_sha),
            )
        except InterruptedError:
            raise
        except Exception as error:
            _cancelled(cancelled)
            reason = f"{type(error).__name__}: {str(error).splitlines()[0][:240]}"
            progress(5, "Demucs 不可用，自动回退 DSP 人声凸显")
            fallback = prepare_vocal_boost(
                audio_path, mode="dsp", cache_root=cache_root,
                output_dir=output_dir, resources=resources, python=python,
                model_cache_root=model_cache_root,
                gap_fill=gap_fill, progress=progress, cancelled=cancelled,
            )
            return VocalBoostResult(
                fallback.inference_path,
                fallback.stems,
                fallback.report | {
                    "requested_mode": "demucs",
                    "effective_mode": "dsp_fallback",
                    "cache_hit": False,
                    "separation_seconds": 0.0,
                    "fallback_reason": reason,
                    "audio_sha256": source_sha,
                },
            )

    dsp_cache = cache / "dsp_feed.wav"
    dsp_stem = cache / "dsp_vocals.npy"
    dsp_manifest = cache / "dsp-cache.json"
    expected_dsp_manifest = {
        "revision": _CACHE_REVISION,
        "audio_sha256": source_sha,
        "sample_rate": SAMPLE_RATE,
        "kind": "dsp_vocal_boost",
    }
    if dsp_cache.is_file() and dsp_stem.is_file() and dsp_manifest.is_file():
        try:
            if json.loads(dsp_manifest.read_text(encoding="utf-8")) == expected_dsp_manifest:
                vocals = np.load(dsp_stem, allow_pickle=False)
                if vocals.dtype == np.float32 and vocals.ndim == 1 and len(vocals) \
                        and np.isfinite(vocals).all():
                    return VocalBoostResult(
                        dsp_cache, {"vocals": vocals},
                        dict(requested_mode="dsp", effective_mode="dsp", cache_hit=True,
                             separation_seconds=0.0, fallback_reason=None,
                             audio_sha256=source_sha),
                    )
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    with tempfile.TemporaryDirectory(prefix="dsp-decode-", dir=cache) as temporary:
        source_wave = Path(temporary) / "decoded.wav"
        _decode_stereo(audio_path, source_wave, sample_rate=SAMPLE_RATE,
                       progress=progress, cancelled=cancelled)
        samples = _read_audio(source_wave)
    _mix, vocals = _dsp_process(samples)
    _cancelled(cancelled)
    _atomic_wav(dsp_cache, _mix)
    temporary_stem = cache / f".dsp-vocals-{uuid.uuid4().hex}.pending"
    try:
        with temporary_stem.open("xb") as stream:
            np.save(stream, vocals, allow_pickle=False)
        temporary_stem.replace(dsp_stem)
    finally:
        temporary_stem.unlink(missing_ok=True)
    temporary_manifest = cache / f".dsp-cache-{uuid.uuid4().hex}.pending"
    try:
        temporary_manifest.write_text(json.dumps(expected_dsp_manifest, sort_keys=True),
                                      encoding="utf-8")
        temporary_manifest.replace(dsp_manifest)
    finally:
        temporary_manifest.unlink(missing_ok=True)
    progress(95, "DSP 中置人声提亮完成")
    return VocalBoostResult(
        dsp_cache,
        {"vocals": vocals},
        dict(requested_mode="dsp", effective_mode="dsp", cache_hit=False,
             separation_seconds=0.0, fallback_reason=None, audio_sha256=source_sha),
    )
