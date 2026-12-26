"""Global content-addressed cache keyed by ``audio_sha256``.

Shared across single-song projects and batch gacha runs so the same song is
never re-timed, re-separated, re-analyzed, or re-transcribed unnecessarily.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Any

import numpy as np


SCHEMA_VERSION = 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_ALLOWED_STEM_NAMES = ("vocals", "drums", "piano", "guitar", "other", "bass")


def _validate_sha256(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("audio_sha256 必须为 64 位十六进制字符串")
    cleaned = value.strip().lower()
    if not _SHA256_RE.fullmatch(cleaned):
        raise ValueError("audio_sha256 格式无效")
    return cleaned


def _validate_key(name: str, label: str) -> str:
    if not isinstance(name, str) or not _SAFE_KEY_RE.fullmatch(name) or ".." in name:
        raise ValueError(f"{label} 键名无效")
    return name


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False)
        Path(tmp_name).replace(path)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def _atomic_write_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(array, dtype=np.float32)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".npy.tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.save(stream, arr, allow_pickle=False)
        Path(tmp_name).replace(path)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def _dir_size(path: Path) -> int:
    if not path.is_dir():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file() and not item.is_symlink():
            try:
                total += item.stat().st_size
            except OSError:
                continue
    return total


def music_score_key(engine_id: str, bpm: float, offset_ms: float, meter: int = 4) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "engine_id": str(engine_id),
        "bpm": round(float(bpm), 4),
        "offset_ms": round(float(offset_ms), 2),
        "meter": int(meter),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return f"score-{engine_id}-{digest}"


def v32_skeleton_key(
    *,
    model_variant: str,
    model_keys: int,
    bpm: float,
    offset_ms: float,
    division: int,
    timing_source: str,
    difficulty: float | None,
    hold_note_ratio: float | None,
    vocal_boost_mode: str,
    key_style: str = "auto",
    descriptors: tuple[str, ...] | list[str] | None = None,
    negative_descriptors: tuple[str, ...] | list[str] | None = None,
    cfg_scale: float = 1.0,
    timeshift_bias: float = 0.4,
    v32_bpm_multiplier: int = 1,
    musical_grid: bool = False,
    torosu_ln_mode: str = "keep",
) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "model_variant": str(model_variant),
        "model_keys": int(model_keys),
        "bpm": round(float(bpm), 4),
        "offset_ms": round(float(offset_ms), 2),
        "division": int(division),
        "timing_source": str(timing_source),
        "difficulty": None if difficulty is None else round(float(difficulty), 2),
        "hold_note_ratio": None if hold_note_ratio is None else round(float(hold_note_ratio), 3),
        "vocal_boost_mode": str(vocal_boost_mode),
    }
    if key_style and key_style != "auto":
        payload["key_style"] = str(key_style)
    if descriptors:
        payload["descriptors"] = list(descriptors)
    if negative_descriptors:
        payload["negative_descriptors"] = list(negative_descriptors)
    if not abs(float(cfg_scale) - 1.0) < 1e-6:
        payload["cfg_scale"] = round(float(cfg_scale), 2)
    if not abs(float(timeshift_bias) - 0.4) < 1e-6:
        payload["timeshift_bias"] = round(float(timeshift_bias), 2)
    if int(v32_bpm_multiplier) != 1:
        payload["v32_bpm_multiplier"] = int(v32_bpm_multiplier)
    if musical_grid:
        payload["musical_grid"] = True
    if torosu_ln_mode and torosu_ln_mode != "keep":
        payload["torosu_ln_mode"] = str(torosu_ln_mode)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return f"skel-{model_variant}-{int(model_keys)}k-{digest}"


class MediaCache:
    """Thread-safe 4-layer global cache keyed strictly by ``audio_sha256``."""

    def __init__(self, root: str | Path | None = None):
        env_root = os.environ.get("MANIALAB_MEDIA_CACHE_ROOT")
        resolved = Path(env_root) if (root is None and env_root) else Path(root or "media_cache")
        self.root = resolved.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def song_dir(self, audio_sha256: str) -> Path:
        digest = _validate_sha256(audio_sha256)
        path = (self.root / digest).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("缓存路径越界")
        return path

    def _touch_meta(self, audio_sha256: str, title: str | None = None) -> None:
        folder = self.song_dir(audio_sha256)
        meta_path = folder / "meta.json"
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
            except (OSError, ValueError):
                meta = {}
        now = time.time()
        meta.setdefault("created_at", now)
        meta["updated_at"] = now
        meta["audio_sha256"] = _validate_sha256(audio_sha256)
        meta["schema_version"] = SCHEMA_VERSION
        if title:
            meta["title"] = str(title)[:200]
        _atomic_write_json(meta_path, meta)

    # ---------- Layer 1: Timing ----------

    def get_timing(self, audio_sha256: str) -> dict | None:
        path = self.song_dir(audio_sha256) / "timing.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (not isinstance(data, dict)
                or data.get("schema_version") != SCHEMA_VERSION
                or data.get("audio_sha256") != _validate_sha256(audio_sha256)
                or not isinstance(data.get("analysis"), dict)):
            return None
        return data["analysis"]

    def put_timing(self, audio_sha256: str, analysis: dict, *, title: str | None = None) -> None:
        digest = _validate_sha256(audio_sha256)
        if not isinstance(analysis, dict):
            raise ValueError("timing 缓存内容必须为对象")
        with self._lock:
            _atomic_write_json(self.song_dir(digest) / "timing.json", {
                "schema_version": SCHEMA_VERSION,
                "audio_sha256": digest,
                "saved_at": time.time(),
                "analysis": analysis,
            })
            self._touch_meta(digest, title=title)

    # ---------- Layer 2: 5-stem separation (+ auxiliary bass) ----------

    def get_stems(self, audio_sha256: str, engine_id: str) -> tuple[dict[str, np.ndarray], dict] | None:
        digest = _validate_sha256(audio_sha256)
        key = _validate_key(engine_id, "engine_id")
        stem_dir = self.song_dir(digest) / "stems" / key
        manifest_path = stem_dir / "manifest.json"
        if not manifest_path.is_file():
            return None
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (not isinstance(manifest, dict)
                or manifest.get("schema_version") != SCHEMA_VERSION
                or manifest.get("audio_sha256") != digest
                or manifest.get("engine_id") != key):
            return None
        stem_names = manifest.get("stems")
        if not isinstance(stem_names, list) or not stem_names:
            return None
        loaded: dict[str, np.ndarray] = {}
        try:
            for name in stem_names:
                if name not in _ALLOWED_STEM_NAMES:
                    return None
                npy_path = stem_dir / f"{name}.npy"
                if not npy_path.is_file():
                    return None
                arr = np.load(npy_path, allow_pickle=False)
                if arr.ndim != 1 or not np.isfinite(arr).all():
                    return None
                loaded[name] = arr.astype(np.float32, copy=False)
        except (OSError, ValueError):
            return None
        return loaded, {**manifest, "cached": True}

    def put_stems(
        self,
        audio_sha256: str,
        engine_id: str,
        stems: dict[str, np.ndarray],
        *,
        sample_rate: int,
        source: str,
        neural: bool = True,
        model_info: dict | None = None,
        title: str | None = None,
    ) -> dict:
        digest = _validate_sha256(audio_sha256)
        key = _validate_key(engine_id, "engine_id")
        if not isinstance(stems, dict) or not stems:
            raise ValueError("分轨数据不能为空")
        if sample_rate <= 0:
            raise ValueError("采样率无效")
        saved_names = []
        stem_dir = self.song_dir(digest) / "stems" / key
        with self._lock:
            stem_dir.mkdir(parents=True, exist_ok=True)
            for name, samples in stems.items():
                if name not in _ALLOWED_STEM_NAMES:
                    continue
                arr = np.asarray(samples, dtype=np.float32)
                if arr.ndim != 1 or not np.isfinite(arr).all():
                    raise ValueError(f"分轨 {name} 必须为有限 1D float32 数组")
                _atomic_write_npy(stem_dir / f"{name}.npy", arr)
                saved_names.append(name)
            if not saved_names:
                raise ValueError("未包含任何有效声部轨道")
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "audio_sha256": digest,
                "engine_id": key,
                "source": str(source),
                "neural": bool(neural),
                "sample_rate": int(sample_rate),
                "stems": saved_names,
                "model_info": dict(model_info or {}),
                "saved_at": time.time(),
            }
            _atomic_write_json(stem_dir / "manifest.json", manifest)
            self._touch_meta(digest, title=title)
        return {**manifest, "cached": False}

    # ---------- Layer 3: Full bar/beat semantic music score ----------

    def get_music_score(self, audio_sha256: str, score_key: str) -> dict | None:
        digest = _validate_sha256(audio_sha256)
        key = _validate_key(score_key, "score_key")
        path = self.song_dir(digest) / "music_score" / f"{key}.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (not isinstance(data, dict)
                or data.get("schema_version") != SCHEMA_VERSION
                or data.get("audio_sha256") != digest
                or not isinstance(data.get("score"), dict)):
            return None
        return data["score"]

    def put_music_score(
        self,
        audio_sha256: str,
        score_key: str,
        score: dict,
        *,
        title: str | None = None,
    ) -> None:
        digest = _validate_sha256(audio_sha256)
        key = _validate_key(score_key, "score_key")
        if not isinstance(score, dict):
            raise ValueError("music_score 必须为对象")
        with self._lock:
            _atomic_write_json(self.song_dir(digest) / "music_score" / f"{key}.json", {
                "schema_version": SCHEMA_VERSION,
                "audio_sha256": digest,
                "score_key": key,
                "saved_at": time.time(),
                "score": score,
            })
            self._touch_meta(digest, title=title)

    # ---------- Layer 4: V32 base rhythm skeleton ----------

    def get_v32_skeleton(self, audio_sha256: str, skeleton_key: str) -> dict | None:
        digest = _validate_sha256(audio_sha256)
        key = _validate_key(skeleton_key, "skeleton_key")
        path = self.song_dir(digest) / "v32_skeleton" / f"{key}.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (not isinstance(data, dict)
                or data.get("schema_version") != SCHEMA_VERSION
                or data.get("audio_sha256") != digest
                or not isinstance(data.get("skeleton"), dict)):
            return None
        return data["skeleton"]

    def put_v32_skeleton(
        self,
        audio_sha256: str,
        skeleton_key: str,
        skeleton: dict,
        *,
        title: str | None = None,
    ) -> None:
        digest = _validate_sha256(audio_sha256)
        key = _validate_key(skeleton_key, "skeleton_key")
        if not isinstance(skeleton, dict):
            raise ValueError("v32_skeleton 必须为对象")
        with self._lock:
            _atomic_write_json(self.song_dir(digest) / "v32_skeleton" / f"{key}.json", {
                "schema_version": SCHEMA_VERSION,
                "audio_sha256": digest,
                "skeleton_key": key,
                "saved_at": time.time(),
                "skeleton": skeleton,
            })
            self._touch_meta(digest, title=title)

    # ---------- Status / Stats / Clear ----------

    def song_cache_status(self, audio_sha256: str | None) -> dict:
        if not audio_sha256 or not isinstance(audio_sha256, str):
            return {
                "cached": False,
                "has_timing": False,
                "stem_engines": [],
                "has_score": False,
                "has_skeleton": False,
                "bytes": 0,
            }
        try:
            folder = self.song_dir(audio_sha256)
        except ValueError:
            return {
                "cached": False,
                "has_timing": False,
                "stem_engines": [],
                "has_score": False,
                "has_skeleton": False,
                "bytes": 0,
            }
        if not folder.is_dir():
            return {
                "cached": False,
                "has_timing": False,
                "stem_engines": [],
                "has_score": False,
                "has_skeleton": False,
                "bytes": 0,
            }
        has_timing = (folder / "timing.json").is_file()
        stems_root = folder / "stems"
        stem_engines = sorted(
            item.name for item in stems_root.iterdir()
            if item.is_dir() and (item / "manifest.json").is_file()
        ) if stems_root.is_dir() else []
        score_root = folder / "music_score"
        has_score = score_root.is_dir() and any(score_root.glob("*.json"))
        skel_root = folder / "v32_skeleton"
        has_skeleton = skel_root.is_dir() and any(skel_root.glob("*.json"))
        size = _dir_size(folder)
        return {
            "cached": bool(has_timing or stem_engines or has_score or has_skeleton),
            "has_timing": has_timing,
            "stem_engines": stem_engines,
            "has_score": has_score,
            "has_skeleton": has_skeleton,
            "bytes": size,
        }

    def stats(self) -> dict:
        songs = 0
        total_bytes = 0
        items = []
        if self.root.is_dir():
            for child in sorted(self.root.iterdir()):
                if not child.is_dir() or not _SHA256_RE.fullmatch(child.name):
                    continue
                status = self.song_cache_status(child.name)
                if not status["cached"]:
                    continue
                songs += 1
                total_bytes += status["bytes"]
                items.append({"audio_sha256": child.name, **status})
        return {"songs": songs, "bytes": total_bytes, "items": items}

    def clear(self, audio_sha256: str | None = None) -> dict:
        with self._lock:
            if audio_sha256 is not None:
                folder = self.song_dir(audio_sha256)
                if not folder.is_dir():
                    return {"cleared_songs": 0, "freed_bytes": 0}
                freed = _dir_size(folder)
                shutil.rmtree(folder, ignore_errors=True)
                return {"cleared_songs": 1, "freed_bytes": freed}
            cleared = 0
            freed = 0
            if self.root.is_dir():
                for child in list(self.root.iterdir()):
                    if not child.is_dir() or not _SHA256_RE.fullmatch(child.name):
                        continue
                    freed += _dir_size(child)
                    shutil.rmtree(child, ignore_errors=True)
                    cleared += 1
            return {"cleared_songs": cleared, "freed_bytes": freed}
