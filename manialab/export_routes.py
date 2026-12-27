from datetime import datetime
import io
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import unicodedata
import zipfile

from flask import request, send_file

from .domain import export_osu, note_from, parse_osu, sections, values
from .mapper_metadata import ascii_name, effective_metadata
from .storage import AUDIO, MAX_IMPORT_BYTES, MAX_IMPORT_ENTRIES, resolve_project_reference, safe_path
from .task_service import MAX_BATCH_SIZE


MAX_BATCH_EXPORT_ITEMS = MAX_BATCH_SIZE
MAX_BATCH_EXPORT_BYTES = MAX_IMPORT_BYTES * MAX_BATCH_EXPORT_ITEMS
_BATCH_EXPORT_DISK_RESERVE_BYTES = 256 * 1024 * 1024
_AUDIO_EXPORT_MODES = ("audio", "sculptural")
_COPY_CHUNK_BYTES = 1024 * 1024
_CANDIDATE_ID = re.compile(r"^[0-9a-f]{32}$")
_EXPORT_STAMP_RE = re.compile(r"(?:\s|^)(\d{8}-\d{6})$")
_GENERIC_AUDIO = re.compile(r"(?:audio|track|music|untitled)(?:[ _.-]*\d+)?", re.I)
_WINDOWS_RESERVED = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)", re.I)


def _export_timestamp(now=None):
    return (now or datetime.now()).strftime("%Y%m%d-%H%M%S")


def _append_export_stamp(text, stamp):
    base = str(text or "").strip()
    if not stamp:
        return base
    if _EXPORT_STAMP_RE.search(base):
        return base
    return f"{base} {stamp}" if base else stamp


def _safe_component(value, fallback, limit):
    value = unicodedata.normalize("NFKC", str(value or ""))
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]', "_", value)
    value = " ".join(value.split()).strip(" .")
    value = value.encode("utf-8")[:limit].decode("utf-8", "ignore").rstrip(" .") or fallback
    return "_" + value if _WINDOWS_RESERVED.match(value) else value


def _safe_title_component(value, fallback, limit):
    text = str(value or "").strip()
    match = _EXPORT_STAMP_RE.search(text)
    if match:
        stamp = match.group(1)
        prefix = text[:match.start()].strip()
        prefix_limit = max(8, limit - len(stamp) - 1)
        safe_prefix = _safe_component(prefix, fallback, prefix_limit)
        return f"{safe_prefix} {stamp}"
    return _safe_component(value, fallback, limit)


def _export_names(content):
    metadata = values(sections(content).get("Metadata", []))
    artist_value = metadata.get("Artist", "")
    title_value = metadata.get("Title", "")
    if not artist_value.isascii():
        artist_value = ascii_name(artist_value, "Unknown Artist")
    if not title_value.isascii():
        title_value = ascii_name(title_value, "Untitled")
    artist = _safe_component(artist_value, "Unknown Artist", 38)
    title = _safe_title_component(title_value, "Untitled", 64)
    creator = _safe_component(metadata.get("Creator"), "ManiaLab", 24)
    version = _safe_component(metadata.get("Version"), "Hybrid", 40)
    song = f"{artist} - {title} ({creator})"
    return song, f"{song} [{version}].osu"


def _audio_name(content):
    return values(sections(content).get("General", [])).get("AudioFilename", "")


def _audio_basename(audio_name):
    return PurePosixPath(audio_name.replace("\\", "/"))


def _relink_audio(content, old_name, new_name):
    if old_name == new_name:
        return content
    old_stem = _audio_basename(old_name).stem
    new_stem = _audio_basename(new_name).stem
    lines = content.splitlines(keepends=True)
    section = ""
    for index, line in enumerate(lines):
        trimmed = line.strip()
        if trimmed.startswith("[") and trimmed.endswith("]"):
            section = trimmed[1:-1]
        elif section == "General" and line.partition(":")[0].strip() == "AudioFilename":
            key, sep, value = line.partition(":")
            lines[index] = key + sep + value.replace(old_name, new_name, 1)
        elif section == "Events":
            match = re.match(r'\s*0\s*,\s*0\s*,\s*"([^"]+)"', line)
            if match and match[1].casefold() == f"{old_stem}.png".casefold():
                lines[index] = line[:match.start(1)] + f"{new_stem}.png" + line[match.end(1):]
    return "".join(lines)


def _choose_audio_name(content, used_stems):
    original = _audio_basename(_audio_name(content))
    stem = _safe_component(original.stem, "audio", 128)
    if _GENERIC_AUDIO.fullmatch(stem) or stem.casefold() in used_stems:
        stem = _export_names(content)[0]
    base, index = stem, 2
    while stem.casefold() in used_stems:
        stem = f"{base} ({index})"
        index += 1
    used_stems.add(stem.casefold())
    return stem + original.suffix


def _unique_chart_name(name, used):
    song, version = name.rsplit(" [", 1)
    candidate, index = name, 2
    while candidate.casefold() in used:
        candidate = f"{song} [{version[:-5]} ({index})].osu"
        index += 1
    used.add(candidate.casefold())
    return candidate


def _audio_export_sha256(variant):
    """Return the candidate's recorded source audio identity for OSZ validation."""
    if "source_audio_sha256" in variant:
        value = variant["source_audio_sha256"]
    else:
        value = None
        separation = variant.get("source_separation")
        if isinstance(separation, dict):
            details = separation.get("separation")
            if isinstance(details, dict):
                value = details.get("audio_sha256")
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError("该候选未保存有效的原始音频 SHA-256，无法安全导出 OSZ；请重新分析并生成候选")
    return value.lower()


def _validate_osz_audio_name(audio_name, allowed_extensions=None):
    if not audio_name:
        raise ValueError("谱面没有音频引用，无法验证 OSZ 中的音频成员")
    suffix = PurePosixPath(str(audio_name).replace("\\", "/")).suffix.lower()
    if suffix == ".osu":
        raise ValueError("谱面的 AudioFilename 不能引用 .osu 谱面文件")
    if allowed_extensions is not None and suffix not in allowed_extensions:
        raise ValueError("导出谱面的 AudioFilename 必须使用支持的音频格式")


def _verify_osz_audio(archive, base, folder, audio_name, expected_sha256,
                      allowed_extensions=None):
    _validate_osz_audio_name(audio_name, allowed_extensions)
    if audio_name not in archive.namelist() and folder == Path():
        matches = [info for info in archive.infolist()
                   if not info.is_dir() and info.filename.casefold() == audio_name.casefold()]
        if len(matches) == 1:
            if expected_sha256 is not None:
                digest = hashlib.sha256()
                with archive.open(matches[0], "r") as source:
                    for chunk in iter(lambda: source.read(_COPY_CHUNK_BYTES), b""):
                        digest.update(chunk)
                if digest.hexdigest() != expected_sha256:
                    raise ValueError("OSZ 中的原始音频与候选分析时的音频不一致")
            return
    referenced = resolve_project_reference(base, folder, audio_name)
    expected_name = ((folder / audio_name).as_posix()
                     if not referenced.exists() else referenced.relative_to(base).as_posix()).casefold()
    matches = [info for info in archive.infolist()
               if not info.is_dir() and info.filename.replace("\\", "/").casefold() == expected_name]
    if len(matches) != 1:
        raise ValueError("OSZ 中的谱面音频引用缺失或重复，无法验证音频成员")

    if expected_sha256 is None:
        return

    digest = hashlib.sha256()
    with archive.open(matches[0], "r") as source:
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    if digest.hexdigest() != expected_sha256:
        raise ValueError("OSZ 中的原始音频与候选分析时的音频不一致；请恢复原音频或重新分析并生成候选")


def sync_single_redline_timing_points(
    native_timing_points: list[str],
    bpm: float,
    offset: float,
    meter: int = 4,
) -> list[str]:
    """Sync a stale single uninherited redline to match variant bpm/offset.

    Multi-redline (variable-BPM) charts are left completely untouched.
    All inherited green lines (Kiai, SV, etc.) are preserved verbatim.
    """
    if not isinstance(native_timing_points, list):
        return native_timing_points
    target_bpm = float(bpm)
    target_offset = float(offset)
    if not (math.isfinite(target_bpm) and target_bpm > 0 and math.isfinite(target_offset)):
        return list(native_timing_points)

    redline_indices: list[int] = []
    redline_meta: list[tuple[float, float]] = []
    for idx, line in enumerate(native_timing_points):
        if not isinstance(line, str) or not line.strip():
            continue
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 2:
            continue
        try:
            tp_off = float(fields[0])
            beat_len = float(fields[1])
        except ValueError:
            continue
        if not (math.isfinite(tp_off) and math.isfinite(beat_len) and beat_len > 0):
            continue
        if len(fields) >= 7 and fields[6] != "1":
            continue
        redline_indices.append(idx)
        redline_meta.append((tp_off, beat_len))

    if len(redline_indices) != 1:
        return list(native_timing_points)

    red_off, red_bl = redline_meta[0]
    red_bpm = 60000.0 / red_bl
    if abs(red_bpm - target_bpm) <= 0.05 and abs(red_off - target_offset) <= 2.0:
        return list(native_timing_points)

    idx = redline_indices[0]
    fields = [f.strip() for f in native_timing_points[idx].split(",")]
    while len(fields) < 8:
        defaults = ("0", "500", "4", "2", "0", "70", "1", "0")
        fields.append(defaults[len(fields)])
    fields[0] = f"{target_offset:.3f}"
    fields[1] = f"{60000.0 / target_bpm:.8f}"
    fields[2] = str(int(meter or 4))
    fields[6] = "1"
    updated = list(native_timing_points)
    updated[idx] = ",".join(fields)
    return updated


def _candidate_osu_content(projects, resources, project_id, state, variant, *, export_stamp=None):
    if not isinstance(variant, dict):
        raise ValueError("请先为歌曲生成候选谱面")
    if variant["mode"] in ("audio", "sculptural") and variant.get("timing_revision", 0) < 3:
        raise ValueError("该候选来自旧版，未通过完整落线检查；请重新分析并生成整谱后导出")
    notes = [note_from(note) for note in variant["notes"]]
    base = projects.path(project_id) / "files"
    original = None
    folder = Path()
    native_timing_points = variant.get("native_timing_points")
    effective_timing_points = None
    if variant["mode"] == "audio" and native_timing_points is not None:
        if (not isinstance(native_timing_points, list)
                or any(not isinstance(line, str) for line in native_timing_points)):
            raise ValueError("候选原生 TimingPoints 数据无效")
        effective_timing_points = sync_single_redline_timing_points(
            native_timing_points,
            variant.get("bpm", 120),
            variant.get("offset", 0),
            variant.get("meter", 4),
        )
        valid_redlines = 0
        for line in effective_timing_points:
            fields = line.split(",")
            if len(fields) < 2:
                continue
            try:
                offset, beat_length = float(fields[0]), float(fields[1])
            except ValueError:
                continue
            if math.isfinite(offset) and math.isfinite(beat_length) and beat_length > 0:
                valid_redlines += 1
        if not valid_redlines:
            raise ValueError("V32 候选未包含有效原生 TimingPoints")
        template_path = resources / "vendor" / "mapperatorinator" / "template.osu"
        timing_context_text = export_osu(
            [],
            variant["settings"]["keys"],
            template_path,
            title=state.get("title", "Untitled"),
            artist=state.get("artist", "Unknown"),
            audio=state.get("audio") or "audio.ogg",
            bpm=variant.get("bpm", 120),
            offset=variant.get("offset", 0),
            meter=variant.get("meter", 4),
        )
        timing_context = sections(timing_context_text)
        timing_context["TimingPoints"] = list(effective_timing_points)
        general = timing_context.setdefault("General", [])
        timing_context["General"] = [
            line for line in general
            if line.partition(":")[0].strip().casefold() != "audiofilename"
        ] + [f"AudioFilename:{state.get('audio') or 'audio.ogg'}"]
        editor = timing_context.setdefault("Editor", [])
        timing_context["Editor"] = [
            line for line in editor
            if line.partition(":")[0].strip().casefold() != "beatdivisor"
        ] + [f"BeatDivisor:{variant.get('division', 12)}"]
        timing_context["HitObjects"] = []
        original = "\n".join(
            ["\n".join(timing_context.get("", ["osu file format v14"]))]
            + [f"[{name}]\n" + "\n".join(body)
               for name, body in timing_context.items() if name]
        ) + "\n"
    track_metadata = dict(effective_metadata(
        state, variant, notes, variant["settings"]["keys"], original=original,
        audio=state.get("audio"),
    ))
    if export_stamp:
        base_title = track_metadata.get("Title") or state.get("title") or "Untitled"
        base_unicode = track_metadata.get("TitleUnicode") or state.get("title") or base_title
        track_metadata["Title"] = _append_export_stamp(base_title, export_stamp)
        track_metadata["TitleUnicode"] = _append_export_stamp(base_unicode, export_stamp)
    metadata = variant.get("metadata") if isinstance(variant.get("metadata"), dict) else {}
    version = f'ManiaLab {variant["settings"]["seed"]}'
    preset_id = variant.get("preset") or variant.get("selection", {}).get("preset")
    if preset_id:
        version += f" {preset_id}"
    version_suffix = metadata.get("version_suffix")
    if isinstance(version_suffix, str) and version_suffix.strip():
        version += f" {version_suffix.strip()}"
    content = export_osu(
        notes,
        variant["settings"]["keys"],
        resources / "vendor" / "mapperatorinator" / "template.osu",
        title=state["title"],
        artist=state["artist"],
        audio=state.get("audio") or "audio.ogg",
        bpm=variant["bpm"],
        offset=variant["offset"],
        original=original,
        meter=variant.get("meter", 4),
        grid_division=(
            variant["division"]
            if variant["mode"] in ("audio", "sculptural") and native_timing_points is None else None
        ),
        musical_grid=bool(variant.get("musical_grid", False)),
        version=version,
        creator=metadata.get("creator") if isinstance(metadata.get("creator"), str) else "ManiaLab",
        track_metadata=track_metadata,
        bookmarks=sorted({
            max(0, math.floor(time - variant.get("audio_shift_ms", 0) + .5))
            for time in (
                *variant.get("selection", {}).get("structure", {}).get("boundaries", [])[1:-1],
                *(variant.get("leak_radar_bookmarks", [])
                  if isinstance(variant.get("leak_radar_bookmarks", []), list) else []),
                *(variant.get("surgical_bookmarks", [])
                  if isinstance(variant.get("surgical_bookmarks", []), list) else []),
            )
            if isinstance(time, (int, float)) and math.isfinite(time)
        }),
    )
    if effective_timing_points is not None:
        exported_timing = [
            line for line in sections(content).get("TimingPoints", []) if line.strip()
        ]
        expected_timing = [line for line in effective_timing_points if line.strip()]
        if exported_timing != expected_timing:
            raise ValueError("导出谱面没有完整保留 V32 原生 TimingPoints")
    elif variant.get("provided_timing"):
        from .upstream import verify_fixed_timing

        verify_fixed_timing(content, variant["provided_timing"])
    return content, base, folder


def _build_osz_file(projects, current_audio, project_id, state, variant, content,
                    base, folder, *, temp_dir=None, additional_charts=(),
                    additional_variants=()):
    audio_name = _audio_name(content)
    _validate_osz_audio_name(audio_name, None)
    source = current_audio(state)
    expected_audio_sha256 = _audio_export_sha256(variant) if variant["mode"] in ("audio", "sculptural") else None
    buffer = tempfile.TemporaryFile(mode="w+b", dir=temp_dir)
    try:
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            chart_used = set()
            for chart_content in (content, *additional_charts):
                chart_audio = _audio_name(chart_content)
                if chart_audio != audio_name:
                    raise ValueError("多难度谱面必须引用同一份音频")
                chart_name = _unique_chart_name(_export_names(chart_content)[1], chart_used)
                archive.writestr((folder / chart_name).as_posix(), chart_content)
            renamed_audio = (variant["mode"] in ("audio", "sculptural")
                             and source.relative_to(base).as_posix() != audio_name)
            for file in base.rglob("*"):
                if file.is_symlink():
                    raise ValueError("项目文件不能包含符号链接")
                if file.is_file() and file.suffix.lower() != ".osu":
                    if renamed_audio and file == source:
                        archive.write(file, audio_name)
                        continue
                    archive.write(file, file.relative_to(base).as_posix())
            # A separately uploaded audio file can satisfy a nested chart by basename.
            # Keep the chart's timing metadata while closing its audio reference in the archive.
            if audio_name:
                referenced = resolve_project_reference(base, folder, audio_name)
                archived_names = {
                    info.filename.replace("\\", "/").casefold()
                    for info in archive.filelist if not info.is_dir()
                }
                reference_name = referenced.relative_to(base).as_posix()
                if not referenced.is_file() and reference_name.casefold() not in archived_names:
                    archive.write(source, reference_name)
        with zipfile.ZipFile(buffer, "r") as archive:
            _verify_osz_audio(archive, base, folder, audio_name, expected_audio_sha256,
                              None)
            for index, chart_content in enumerate(additional_charts):
                other_variant = (
                    additional_variants[index]
                    if index < len(additional_variants)
                    else variant
                )
                other_variant_sha = (
                    _audio_export_sha256(other_variant)
                    if other_variant["mode"] in _AUDIO_EXPORT_MODES
                    else None
                )
                _verify_osz_audio(
                    archive, base, folder, _audio_name(chart_content), other_variant_sha,
                    None,
                )
        buffer.seek(0)
        return buffer
    except BaseException:
        buffer.close()
        raise


def _estimate_osz_uncompressed_size(base, folder, content, source_name):
    """Bound each generated OSZ and the full batch before allocating its bundle."""
    names = set()
    total = len(content.encode("utf-8"))
    entry_count = 1
    for path in base.rglob("*"):
        if path.is_symlink():
            raise ValueError("项目文件不能包含符号链接")
        if not path.is_file() or path.suffix.lower() == ".osu":
            continue
        entry_count += 1
        if entry_count > MAX_IMPORT_ENTRIES:
            raise ValueError("项目文件数量超过批量谱包安全上限")
        names.add(path.relative_to(base).as_posix().casefold())
        total += path.stat().st_size
        if total > MAX_IMPORT_BYTES:
            raise ValueError("单首歌曲的 OSZ 超过 512MB 批量导出上限")
    audio_name = source_name
    if audio_name:
        referenced = resolve_project_reference(base, folder, audio_name)
        reference_name = referenced.relative_to(base).as_posix()
        if reference_name.casefold() not in names:
            if not referenced.is_file():
                raise ValueError("项目引用的音频文件不存在，无法导出 OSZ")
            total += referenced.stat().st_size
    if total > MAX_IMPORT_BYTES:
        raise ValueError("单首歌曲的 OSZ 超过 512MB 批量导出上限")
    return total


def _safe_osz_member_name(stem, used):
    name, suffix = f"{stem}.osz", 2
    while name.casefold() in used:
        name, suffix = f"{stem}-{suffix}.osz", suffix + 1
    used.add(name.casefold())
    return name


def register_export_routes(app, projects, resources, current_audio):
    @app.get("/api/projects/<pid>/export/<kind>")
    def export(pid, kind):
        export_stamp = _export_timestamp()
        state = projects.load(pid)
        variants = state.get("variants", [])
        active = state.get("active", -1)
        variant = (variants[active] if isinstance(active, int)
                   and 0 <= active < len(variants) else None)
        expected_id = request.args.get("candidate_id")
        requested_ids = request.args.get("candidate_ids")
        if expected_id is not None and requested_ids is not None:
            raise ValueError("只能指定 candidate_id 或 candidate_ids 其中一项")
        variants_by_id = {
            item.get("candidate_id"): item for item in variants
            if isinstance(item, dict) and isinstance(item.get("candidate_id"), str)
        }
        if requested_ids is not None:
            if kind != "osz":
                raise ValueError("多候选导出仅支持 OSZ")
            candidate_ids = requested_ids.split(",")
            if (not 1 <= len(candidate_ids) <= 20
                    or any(not _CANDIDATE_ID.fullmatch(value) for value in candidate_ids)
                    or len(set(candidate_ids)) != len(candidate_ids)):
                raise ValueError("候选列表无效（需要 1–20 个不同候选）")
            selected_variants = [variants_by_id.get(value) for value in candidate_ids]
            if any(item is None for item in selected_variants):
                raise ValueError("指定候选已不存在，请刷新项目后重试")
            if any(item.get("mode") not in _AUDIO_EXPORT_MODES for item in selected_variants):
                raise ValueError("多难度同包导出仅支持同一歌曲的音频候选")
            if len({item.get("source_audio_sha256") for item in selected_variants}) != 1:
                raise ValueError("多难度候选的原始音频不同，不能打入同一谱集")
            if len(selected_variants) == 1:
                variant = selected_variants[0]
            else:
                chart_data = [
                    _candidate_osu_content(
                        projects, resources, pid, state, item, export_stamp=export_stamp,
                    )
                    for item in selected_variants
                ]
                first_content, base, folder = chart_data[0]
                source_name = Path(state["audio"]).name
                audio_name = (
                    source_name if _audio_basename(_audio_name(first_content)).name.casefold()
                    == source_name.casefold() else _choose_audio_name(first_content, set())
                )
                chart_contents = []
                for content, _base, _folder in chart_data:
                    if _base != base or _folder != folder:
                        raise ValueError("多难度候选的素材路径不一致")
                    chart_contents.append(_relink_audio(content, _audio_name(content), audio_name))
                buffer = _build_osz_file(
                    projects, current_audio, pid, state, selected_variants[0],
                    chart_contents[0], base, folder, temp_dir=projects.root,
                    additional_charts=chart_contents[1:],
                    additional_variants=selected_variants[1:],
                )
                response = send_file(
                    buffer,
                    download_name=f"{_export_names(chart_contents[0])[0]} - Multi-Keyset.osz",
                    as_attachment=True,
                    mimetype="application/octet-stream",
                )
                response.call_on_close(buffer.close)
                return response
        elif expected_id is not None:
            if expected_id == "":
                if variant is not None:
                    raise ValueError("当前候选已经改变，请刷新项目后再导出")
            elif not _CANDIDATE_ID.fullmatch(expected_id):
                raise ValueError("候选身份无效")
            else:
                variant = variants_by_id.get(expected_id)
                if variant is None:
                    raise ValueError("指定候选已不存在，请刷新项目后重试")
        if kind == "json":
            if not state.get("analysis") and variant is None:
                raise ValueError("请先分析音频或生成候选，再下载分析 JSON")
            evidence = {"title": state["title"],
                        "variant": dict(variant) if variant is not None else None,
                        "analysis": state.get("analysis")}
            return send_file(io.BytesIO(json.dumps(evidence, ensure_ascii=False, indent=2).encode()),
                             download_name="ManiaLab-analysis.json", as_attachment=True,
                             mimetype="application/json")
        if variant is None:
            raise ValueError("请先生成谱面")
        content, base, folder = _candidate_osu_content(
            projects, resources, pid, state, variant, export_stamp=export_stamp,
        )
        if variant["mode"] in _AUDIO_EXPORT_MODES:
            source_name = Path(state["audio"]).name
            chosen = (source_name if _audio_basename(_audio_name(content)).name.casefold() == source_name.casefold()
                      else _choose_audio_name(content, set()))
            content = _relink_audio(content, _audio_name(content), chosen)
        song_name, chart_name = _export_names(content)
        if kind == "osu":
            return send_file(io.BytesIO(content.encode("utf-8")), download_name=chart_name,
                             as_attachment=True, mimetype="application/octet-stream")
        if kind != "osz":
            raise ValueError("不支持的导出格式")
        buffer = _build_osz_file(
            projects, current_audio, pid, state, variant, content, base, folder, temp_dir=projects.root,
        )
        response = send_file(buffer, download_name=f"{song_name}.osz", as_attachment=True,
                             mimetype="application/octet-stream")
        response.call_on_close(buffer.close)
        return response

    @app.route("/api/batch/export-osz", methods=["GET", "POST"])
    @app.route("/api/batch/export-pack", methods=["GET", "POST"])
    def export_batch_osz():
        export_stamp = _export_timestamp()
        pack = request.path.endswith("/export-pack")
        if request.method == "GET":
            encoded_items = request.args.get("items", "")
            if len(encoded_items) > 2048:
                raise ValueError("批量谱包下载请求过长")
            items = []
            if encoded_items:
                for value in encoded_items.split(","):
                    parts = value.split(":")
                    if len(parts) != 2:
                        raise ValueError("批量谱包候选列表无效")
                    candidate_ids = parts[1].split("+")
                    items.append({
                        "project": parts[0],
                        "candidate_ids": candidate_ids,
                    })
        else:
            payload = request.get_json()
            items = payload.get("items") if isinstance(payload, dict) else None
        if not isinstance(items, list) or not 1 <= len(items) <= MAX_BATCH_EXPORT_ITEMS:
            raise ValueError(f"批量谱包需要 1–{MAX_BATCH_EXPORT_ITEMS} 首歌曲")
        task_service = app.extensions.get("task_service")
        if task_service is None:
            raise ValueError("当前服务不支持批量谱包")

        normalized_items = []
        seen_projects = set()
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("批量谱包项目无效")
            project_id = item.get("project")
            candidate_ids = item.get("candidate_ids")
            if candidate_ids is None:
                candidate_ids = [item.get("candidate_id")]
            if (not isinstance(project_id, str)
                    or not isinstance(candidate_ids, list)
                    or not 1 <= len(candidate_ids) <= 5
                    or any(not isinstance(value, str) or not _CANDIDATE_ID.fullmatch(value)
                           for value in candidate_ids)
                    or len(set(candidate_ids)) != len(candidate_ids)):
                raise ValueError("批量谱包项目 ID 或候选身份无效")
            if project_id in seen_projects:
                raise ValueError("批量谱包不能重复包含同一项目")
            seen_projects.add(project_id)
            projects.path(project_id)
            normalized_items.append((project_id, candidate_ids))

        snapshots = []
        estimated_total = 0
        for project_id, candidate_ids in normalized_items:
            if task_service.has_active_for(project_id):
                raise ValueError("批量谱包中的项目有任务正在运行，请等待后重新导出")
            state = projects.load(project_id)
            if state.get("id") != project_id:
                raise ValueError("项目身份无效")
            active = state.get("active", -1)
            variants = state.get("variants", [])
            variant = (variants[active] if isinstance(active, int)
                       and 0 <= active < len(variants) else None)
            variants_by_id = {
                item.get("candidate_id"): item for item in variants
                if isinstance(item, dict) and isinstance(item.get("candidate_id"), str)
            }
            selected_variants = [variants_by_id.get(value) for value in candidate_ids]
            if any(item is None for item in selected_variants):
                raise ValueError("候选已改变或不存在，请刷新批次后重新导出")
            if len(candidate_ids) == 1 and (
                    not isinstance(variant, dict)
                    or variant.get("candidate_id") != candidate_ids[0]):
                raise ValueError("候选已改变或不是当前候选，请刷新批次后重新导出")
            if any(item.get("mode") not in _AUDIO_EXPORT_MODES for item in selected_variants):
                raise ValueError("批量谱包只支持音频制谱候选")
            variant = selected_variants[0]
            if len({item.get("source_audio_sha256") for item in selected_variants}) != 1:
                raise ValueError("同一歌曲的多难度候选原始音频不一致")
            chart_data = [
                _candidate_osu_content(
                    projects, resources, project_id, state, item, export_stamp=export_stamp,
                )
                for item in selected_variants
            ]
            content, base, folder = chart_data[0]
            for chart_content, _base, _folder in chart_data:
                if _base != base or _folder != folder:
                    raise ValueError("多难度候选的素材路径不一致")
                estimated_total += _estimate_osz_uncompressed_size(
                    base, folder, chart_content, state["audio"],
                )
            if estimated_total > MAX_BATCH_EXPORT_BYTES:
                raise ValueError("批量 OSZ 总展开大小超过安全上限")
            export_variant = {"mode": variant["mode"]}
            if variant["mode"] in _AUDIO_EXPORT_MODES:
                export_variant["source_audio_sha256"] = _audio_export_sha256(variant)
            snapshots.append(dict(
                project=project_id,
                candidate_ids=candidate_ids,
                state={"id": project_id, "audio": state.get("audio")},
                variant=export_variant,
                variants=[dict(mode=item["mode"], source_audio_sha256=_audio_export_sha256(item))
                          for item in selected_variants],
                contents=[item[0] for item in chart_data],
                base=base,
                folder=folder,
            ))

        output_directory = Path(projects.root)
        if shutil.disk_usage(output_directory).free < (
                estimated_total + _BATCH_EXPORT_DISK_RESERVE_BYTES):
            raise ValueError("磁盘可用空间不足，无法安全创建批量谱包")
        outer_buffer = tempfile.TemporaryFile(mode="w+b", dir=output_directory)
        used_names = set()
        used_audio_stems = set()
        pack_audio = []
        try:
            with zipfile.ZipFile(outer_buffer, "w", compression=zipfile.ZIP_STORED,
                                 allowZip64=True) as outer:
                for snapshot in snapshots:
                    if task_service.has_active_for(snapshot["project"]):
                        raise ValueError("项目任务已启动，请等待后重新导出批量谱包")
                    content = snapshot["contents"][0]
                    old_audio = _audio_name(content)
                    source_name = Path(snapshot["state"]["audio"]).name
                    if _audio_basename(old_audio).name.casefold() == source_name.casefold():
                        new_audio = source_name
                    else:
                        new_audio = _choose_audio_name(content, used_audio_stems if pack else set())
                    if pack and PurePosixPath(new_audio).stem.casefold() in used_audio_stems:
                        new_audio = _choose_audio_name(content, used_audio_stems)
                    elif pack:
                        used_audio_stems.add(PurePosixPath(new_audio).stem.casefold())
                    chart_contents = [
                        _relink_audio(chart, _audio_name(chart), new_audio)
                        for chart in snapshot["contents"]
                    ]
                    content = chart_contents[0]
                    song_name, chart_name = _export_names(content)
                    if pack:
                        _validate_osz_audio_name(new_audio, AUDIO)
                        for chart_content in chart_contents:
                            chart_name = _unique_chart_name(
                                _export_names(chart_content)[1], used_names,
                            )
                            outer.writestr(chart_name, chart_content)
                        audio_path = current_audio(snapshot["state"])
                        outer.write(audio_path, new_audio)
                        pack_audio.append((snapshot["base"], new_audio,
                                           snapshot["variants"][0]["source_audio_sha256"]))
                        continue
                    inner = _build_osz_file(
                        projects, current_audio, snapshot["project"], snapshot["state"],
                        snapshot["variant"], content, snapshot["base"],
                        snapshot["folder"], temp_dir=output_directory,
                        additional_charts=chart_contents[1:],
                        additional_variants=snapshot["variants"][1:],
                    )
                    try:
                        inner.seek(0, 2)
                        inner_size = inner.tell()
                        member_name = _safe_osz_member_name(song_name, used_names)
                        info = zipfile.ZipInfo(member_name)
                        info.compress_type = zipfile.ZIP_STORED
                        info.file_size = inner_size
                        with outer.open(info, "w", force_zip64=True) as destination:
                            inner.seek(0)
                            shutil.copyfileobj(inner, destination, _COPY_CHUNK_BYTES)
                    finally:
                        inner.close()

            if pack:
                with zipfile.ZipFile(outer_buffer) as archive:
                    for base, name, digest in pack_audio:
                        _validate_osz_audio_name(name, AUDIO)
                        match = next((entry for entry in archive.infolist()
                                      if entry.filename.casefold() == name.casefold()), None)
                        if match is None:
                            raise ValueError("合集 OSZ 缺少引用音频")
                        actual = hashlib.sha256(archive.read(match)).hexdigest()
                        if actual != digest:
                            raise ValueError("合集 OSZ 音频 SHA-256 校验失败")
                    if archive.testzip() is not None:
                        raise ValueError("合集谱包 ZIP CRC 校验失败")

            # Do not return a bundle if an item changed while its ZIP was built.
            for snapshot in snapshots:
                    if task_service.has_active_for(snapshot["project"]):
                        raise ValueError("项目任务已启动，请重新生成批量谱包")
                    latest = projects.load(snapshot["project"])
                    variants = latest.get("variants", [])
                    latest_ids = {
                        item.get("candidate_id") for item in variants
                        if isinstance(item, dict)
                    }
                    if (latest.get("id") != snapshot["project"]
                            or any(value not in latest_ids for value in snapshot["candidate_ids"])):
                        raise ValueError("候选在打包时已改变，请刷新批次后重新导出")
            outer_buffer.seek(0)
            response = send_file(
                outer_buffer,
                download_name=(
                    f"ManiaLab-Pack-{export_stamp}.osz"
                    if pack
                    else f"ManiaLab-批量谱包-{export_stamp}.zip"
                ),
                as_attachment=True,
                mimetype="application/zip",
            )
            response.call_on_close(outer_buffer.close)
            return response
        except BaseException:
            outer_buffer.close()
            raise
