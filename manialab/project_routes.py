"""Audio and .osz source-pack import, project state, manual timing and metadata routes."""
from __future__ import annotations

import math
from pathlib import Path
import re
import shutil

from flask import jsonify, request

from .arrange_config import DEFAULTS
from .audio_cache import sha256_file
from .domain import parse_osu
from .mapper_metadata import audio_metadata, effective_metadata, online_metadata, override_metadata
from .meter import project_with_meter
from .storage import (
    AUDIO,
    MAX_IMPORT_BYTES,
    MAX_IMPORT_ENTRIES,
    extract_osz,
    resolve_project_reference,
    safe_path,
    validate_import_paths,
)
from .timing import DIVISIONS


_COVER_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _extract_osz_source_info(files_root: Path, osu_files: list[Path]) -> dict:
    """Extract only audio filename, cover filename, metadata, and first redline."""
    for chart_path in osu_files:
        try:
            text = chart_path.read_text(encoding="utf-8-sig")
            parsed = parse_osu(text)
        except (OSError, ValueError, UnicodeError, IndexError):
            continue
        general = parsed.get("general") or {}
        metadata = parsed.get("metadata") or {}
        timing_points = parsed.get("timing") or []
        redline = None
        for line in timing_points:
            if not isinstance(line, str):
                continue
            parts = line.split(",")
            if len(parts) < 2:
                continue
            try:
                tp_offset = float(parts[0])
                beat_length = float(parts[1])
                meter = int(parts[2]) if len(parts) >= 3 and parts[2].strip() else 4
                uninherited = parts[6].strip() != "0" if len(parts) >= 7 and parts[6].strip() else True
            except ValueError:
                continue
            if uninherited and beat_length > 0:
                redline = {"time": tp_offset, "beat_length": beat_length, "meter": meter}
                break
        audio_rel = None
        audio_name = str(general.get("AudioFilename") or "").strip()
        if audio_name:
            try:
                candidate = resolve_project_reference(
                    files_root, chart_path.parent.relative_to(files_root).as_posix(), audio_name,
                )
                if candidate.is_file() and candidate.suffix.lower() in AUDIO:
                    audio_rel = candidate.relative_to(files_root).as_posix()
            except ValueError:
                audio_rel = None
        cover_rel = None
        match = re.search(r'(?m)^\s*0\s*,\s*0\s*,\s*"([^"]+)"', text)
        if match:
            try:
                cover = resolve_project_reference(
                    files_root, chart_path.parent.relative_to(files_root).as_posix(), match.group(1),
                )
                if cover.is_file() and cover.suffix.lower() in _COVER_EXTENSIONS:
                    cover_rel = cover.relative_to(files_root).as_posix()
            except ValueError:
                cover_rel = None
        timing_info = None
        if redline is not None:
            bpm = 60000.0 / float(redline["beat_length"])
            offset = float(redline["time"])
            meter = int(redline.get("meter") or 4)
            if 10.0 <= bpm <= 1000.0 and abs(offset) <= 600000.0 and 1 <= meter <= 16:
                timing_info = {
                    "bpm": round(bpm, 4),
                    "offset": round(offset, 2),
                    "meter": meter,
                    "division": 4,
                    "source": "osz_redline",
                    "stable": True,
                }
        return {
            "audio_rel": audio_rel,
            "cover_rel": cover_rel,
            "timing": timing_info,
            "title": metadata.get("TitleUnicode") or metadata.get("Title"),
            "artist": metadata.get("ArtistUnicode") or metadata.get("Artist"),
            "source_album": metadata.get("Source") or "",
        }
    return {}


def register_project_routes(app, projects, task_service, *, parameters=None, media_cache=None):
    del parameters

    def _enrich(state: dict) -> dict:
        payload = project_with_meter(state)
        if media_cache is not None:
            payload["cache_status"] = media_cache.song_cache_status(state.get("audio_sha256"))
        return payload

    def import_files():
        files = request.files.getlist("files")
        if not files:
            raise ValueError("请选择音频或包含音频的 .osz 文件")
        if len(files) > MAX_IMPORT_ENTRIES:
            raise ValueError("导入文件数量超过安全上限")
        pid, path = projects.create()
        try:
            state = dict(
                id=pid,
                title="Untitled",
                artist="Unknown",
                mode="audio",
                settings=DEFAULTS.copy(),
                variants=[],
                active=-1,
                audio=None,
                cover=None,
                osz_timing=None,
                manual_timing=None,
            )
            imported_bytes = 0
            imported_entries = 0
            has_osz = False
            for file in files:
                name = Path(file.filename.replace("\\", "/")).name
                suffix = Path(name).suffix.lower()
                if suffix == ".osz":
                    has_osz = True
                    added_bytes, added_entries = extract_osz(
                        file.stream,
                        path / "files",
                        max_uncompressed_bytes=MAX_IMPORT_BYTES - imported_bytes,
                        max_entries=MAX_IMPORT_ENTRIES - imported_entries,
                    )
                    imported_bytes += added_bytes
                    imported_entries += added_entries
                elif suffix in AUDIO:
                    position = file.stream.tell()
                    file.stream.seek(0, 2)
                    added_bytes = file.stream.tell()
                    file.stream.seek(position)
                    if imported_bytes + added_bytes > MAX_IMPORT_BYTES:
                        raise ValueError("导入展开后的总数据量超过 512MB 安全上限")
                    if imported_entries >= MAX_IMPORT_ENTRIES:
                        raise ValueError("导入文件数量超过安全上限")
                    target, = validate_import_paths(path / "files", [(name, False)])
                    file.stream.seek(0)
                    with target.open("xb") as destination:
                        file.save(destination)
                    imported_bytes += added_bytes
                    imported_entries += 1
                else:
                    raise ValueError("仅支持 MP3/WAV/FLAC/OGG/M4A/OPUS/AAC 音频或包含音频的 .osz 音源包")
            files_root = path / "files"
            candidates = list(files_root.rglob("*"))
            audio_candidates = sorted(
                item for item in candidates
                if item.is_file() and item.suffix.lower() in AUDIO
            )
            if not audio_candidates:
                raise ValueError("导入的文件中不包含可用音频；3.0 不再支持纯 .osu 转键")
            osu_candidates = sorted(
                item for item in candidates
                if item.is_file() and item.suffix.lower() == ".osu"
            )
            cover_candidates = sorted(
                item for item in candidates
                if item.is_file() and item.suffix.lower() in _COVER_EXTENSIONS
            )

            osz_info = _extract_osz_source_info(files_root, osu_candidates) if has_osz and osu_candidates else {}
            if not has_osz and len(audio_candidates) > 1:
                raise ValueError("单次导入包含多个音频文件，请使用批量抽卡或一次上传一首")

            audio_path = (
                safe_path(files_root, osz_info["audio_rel"])
                if osz_info.get("audio_rel")
                else audio_candidates[0]
            )
            track_metadata = audio_metadata(audio_path)
            if osz_info.get("title"):
                track_metadata["TitleUnicode"] = osz_info["title"]
                if not track_metadata.get("Title") or track_metadata["Title"] == audio_path.stem:
                    track_metadata["Title"] = osz_info["title"]
            if osz_info.get("artist"):
                track_metadata["ArtistUnicode"] = osz_info["artist"]
                if not track_metadata.get("Artist") or track_metadata["Artist"] == "Unknown":
                    track_metadata["Artist"] = osz_info["artist"]
            if osz_info.get("source_album") and not track_metadata.get("Source"):
                track_metadata["Source"] = osz_info["source_album"]

            cover_rel = osz_info.get("cover_rel") or (
                cover_candidates[0].relative_to(files_root).as_posix() if cover_candidates else None
            )
            audio_sha = sha256_file(audio_path)
            state.update(
                audio=audio_path.relative_to(files_root).as_posix(),
                audio_sha256=audio_sha,
                cover=cover_rel,
                title=track_metadata["TitleUnicode"],
                artist=track_metadata["ArtistUnicode"],
                track_metadata=track_metadata,
                mode="audio",
            )
            if osz_info.get("timing"):
                state["osz_timing"] = dict(osz_info["timing"])
                state["analysis"] = {
                    "revision": 3,
                    "audio_sha256": audio_sha,
                    "tempo": dict(osz_info["timing"]),
                    "source": "osz_redline",
                    "fast_timing_only": True,
                }
            elif media_cache is not None:
                cached_timing = media_cache.get_timing(audio_sha)
                if isinstance(cached_timing, dict):
                    state["analysis"] = {**cached_timing, "cached": True}
            projects.save(state)
            return jsonify(_enrich(state))
        except Exception:
            shutil.rmtree(path, ignore_errors=True)
            raise

    def get_project(pid):
        state = projects.load(pid)
        return jsonify(_enrich(state))

    def save_manual_timing(pid):
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ValueError("Timing 请求必须为 JSON 对象")
        with task_service.lock:
            task_service.ensure_project_idle(pid)
            state = projects.load(pid)
            if payload.get("reset") is True:
                state["manual_timing"] = None
            else:
                bpm = payload.get("bpm")
                offset = payload.get("offset")
                division = payload.get("division", 4)
                if isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or not math.isfinite(bpm) or not 10 <= bpm <= 1000:
                    raise ValueError("BPM 必须在 10–1000 之间")
                if isinstance(offset, bool) or not isinstance(offset, (int, float)) or not math.isfinite(offset) or abs(offset) > 600000:
                    raise ValueError("Offset 必须在 -600000–600000 ms 之间")
                if type(division) is not int or division not in DIVISIONS:
                    raise ValueError("拍内细分必须为 3、4、6、8、12、16 或 48")
                state["manual_timing"] = {
                    "bpm": round(float(bpm), 4),
                    "offset": round(float(offset), 2),
                    "division": division,
                    "source": "manual",
                    "stable": True,
                }
            projects.save(state)
            return jsonify(project_with_meter(state))

    def choose_variant(pid):
        with task_service.lock:
            task_service.ensure_project_idle(pid)
            state = projects.load(pid)
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict):
                raise ValueError("候选版本无效")
            index = payload.get("index")
            if type(index) is not int or not 0 <= index < len(state["variants"]):
                raise ValueError("候选版本无效")
            variant = state["variants"][index]
            candidate_id = payload.get("candidate_id")
            if not isinstance(candidate_id, str) or candidate_id != variant.get("candidate_id"):
                raise ValueError("候选版本已经改变或页面版本过旧，请刷新后再切换")
            state["active"] = index
            state["settings"] = variant["settings"].copy()
            state.pop("expression", None)
            projects.save(state)
            return jsonify(project_with_meter(state))

    def get_metadata(pid):
        state = projects.load(pid)
        index = state.get("active", -1)
        variant = state["variants"][index] if 0 <= index < len(state.get("variants", [])) else {}
        notes = [parse_note(note) for note in variant.get("notes", [])]
        return jsonify(effective_metadata(
            state, variant, notes, variant.get("settings", state["settings"]).get("keys", 7),
            audio=state.get("audio"),
        ))

    def save_metadata(pid):
        with task_service.lock:
            task_service.ensure_project_idle(pid)
            state = projects.load(pid)
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict):
                raise ValueError("Metadata 必须为对象")
            state["export_metadata"] = override_metadata(payload)
            if state["export_metadata"].get("TitleUnicode"):
                state["title"] = state["export_metadata"]["TitleUnicode"]
            if state["export_metadata"].get("ArtistUnicode"):
                state["artist"] = state["export_metadata"]["ArtistUnicode"]
            projects.save(state)
        return jsonify(effective_metadata(state))

    def lookup_metadata(pid):
        state = projects.load(pid)
        current = effective_metadata(state)
        try:
            found = online_metadata(current)
        except Exception:
            found = {}
        if found:
            with task_service.lock:
                task_service.ensure_project_idle(pid)
                state = projects.load(pid)
                current.update(state.get("export_metadata", {}))
                current.update({key: value for key, value in found.items()
                                if key not in state.get("export_metadata", {})})
                state["export_metadata"] = override_metadata(current)
                projects.save(state)
        return jsonify(effective_metadata(state))

    from .domain import note_from as parse_note

    app.add_url_rule("/api/import", endpoint="import_files", view_func=import_files, methods=["POST"])
    app.add_url_rule("/api/projects/<pid>", endpoint="get_project", view_func=get_project, methods=["GET"])
    app.add_url_rule("/api/projects/<pid>/timing", endpoint="save_manual_timing", view_func=save_manual_timing,
                     methods=["POST", "PUT"])
    app.add_url_rule("/api/projects/<pid>/variant", endpoint="choose_variant", view_func=choose_variant,
                     methods=["POST"])
    app.add_url_rule("/api/projects/<pid>/metadata", endpoint="get_metadata",
                     view_func=get_metadata, methods=["GET"])
    app.add_url_rule("/api/projects/<pid>/metadata", endpoint="save_metadata",
                     view_func=save_metadata, methods=["PATCH", "PUT"])
    app.add_url_rule("/api/projects/<pid>/metadata/lookup", endpoint="lookup_metadata",
                     view_func=lookup_metadata, methods=["POST"])
