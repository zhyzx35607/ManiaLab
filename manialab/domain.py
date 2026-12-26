from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import re
from string import Template

# These endings describe absent, exhausted or broken model context, not a supported
# musical release. Preserve attacks and raw ends, but do not auto-create LNs.
# Kong's bare "reattack" explicitly has release_observed=False: its prior-frame
# cutoff is not an observed release. Basic Pitch's "same_pitch_reattack" retains
# its separate, documented musical-boundary policy; do not conflate the labels.
UNOBSERVED_RELEASES = frozenset(('duration_limit', 'input_boundary',
    'forced_segment_boundary', 'unresolved_or_postprocessed', 'frame_inactive', 'reattack'))


@dataclass
class Note:
    start: int
    end: int
    lane: int = -1
    pitch: int = 60
    strength: float = 1.0
    source: str = "import"
    id: str = ""
    raw: str = ""
    voice: str = "mix"
    phrase: bool = False
    support: tuple = ()
    support_coverage: float = 0.0
    evidence_start: int | None = None
    evidence_end: int | None = None
    release_reason: str = ''
    # Optional model-predicted instrument class, scoped by model (not a new
    # isolated track or verified physical instrument). Empty means unknown.
    instrument_id: str = ''
    # Original audio onset, before mapping shift/clipping/quantization. Used
    # for musical section membership; evidence_start stays in chart time.
    audio_start: int | None = None

    @property
    def hold(self):
        return self.end > self.start

    def data(self):
        result = asdict(self)
        if self.audio_start is None:
            result.pop('audio_start')
        return result


def note_from(data):
    n = Note(**{k: v for k, v in data.items() if k in Note.__dataclass_fields__})
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in (n.start, n.end, n.lane, n.pitch)):
        raise ValueError("音符时间、轨道和音高必须是整数")
    if n.start < 0 or n.end < n.start or n.end > 24 * 3600 * 1000:
        raise ValueError("音符时间无效")
    if n.audio_start is not None and (type(n.audio_start) is not int or not 0 <= n.audio_start <= 24 * 3600 * 1000):
        raise ValueError("原始音频起点无效")
    if (not isinstance(n.instrument_id, str) or len(n.instrument_id) > 128
            or any(ord(c) < 32 for c in n.instrument_id)):
        raise ValueError("音符的乐器标识无效")
    return n


def sections(text):
    result = defaultdict(list)
    section = ""
    for line in text.lstrip("\ufeff").splitlines():
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
        else:
            result[section].append(line)
    return dict(result)


def values(lines):
    return {k.strip(): v.strip() for line in lines if ":" in line for k, v in [line.split(":", 1)]}


def parse_osu(text):
    s = sections(text)
    general, metadata, difficulty = [values(s.get(k, [])) for k in ("General", "Metadata", "Difficulty")]
    if general.get("Mode") != "3":
        raise ValueError("仅支持原生 osu!mania 谱面（Mode:3）")
    keys = int(float(difficulty.get("CircleSize", "0")))
    if not 1 <= keys <= 18:
        raise ValueError("谱面键数无效")
    notes = []
    for line in s.get("HitObjects", []):
        if not line.strip() or line.startswith("//"):
            continue
        p = line.split(",")
        if len(p) < 5:
            raise ValueError("HitObjects 行不完整")
        x, start, kind = int(p[0]), int(p[2]), int(p[3])
        if not 0 <= x < 512 or start < 0:
            raise ValueError("谱面含无效坐标或负时间")
        if kind & 128:
            end = int(p[5].split(":", 1)[0])
            if end <= start:
                raise ValueError(f"{start}ms 存在长度不为正的 LN")
        elif kind & 1:
            end = start
        else:
            raise ValueError(f"{start}ms 存在不支持的物件类型 {kind}")
        notes.append(Note(start, end, min(keys - 1, x * keys // 512), 60, 1, "import", f"i{len(notes)}", line))
    if not notes:
        raise ValueError("谱面没有音符")
    return {"keys": keys, "metadata": metadata, "general": general, "timing": s.get("TimingPoints", []), "notes": notes}


def upstream_events(notes):
    """Compatibility entry for the Mapperatorinator event adapter."""
    from .mapper_event_adapter import upstream_events as convert
    return convert(notes)


def __getattr__(name):
    if name in ("Event", "EventType"):
        from .mapper_event_adapter import Event, EventType
        return Event if name == "Event" else EventType
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def validate(notes, keys):
    if keys not in range(6, 11):
        raise ValueError("目标键数必须为 6–10")
    issues, busy, previous = [], [-1] * keys, [-1] * keys
    for n in sorted(notes, key=lambda n: (n.start, n.lane, n.end)):
        if not 0 <= n.lane < keys:
            issues.append(f"{n.start}ms：轨道越界")
            continue
        if n.start < 0 or n.end < n.start:
            issues.append(f"{n.start}ms：无效时间")
        if previous[n.lane] == n.start or busy[n.lane] > n.start:
            issues.append(f"{n.start}ms：第 {n.lane + 1} 轨重叠")
        busy[n.lane] = max(busy[n.lane], n.end)
        previous[n.lane] = n.start
    holds = [n for n in notes if n.hold]
    sweep = sorted([(n.start, 1) for n in holds] + [(n.end, -1) for n in holds])
    active = peak = 0
    for _, delta in sweep:
        active += delta
        peak = max(peak, active)
    return {"valid": not issues, "issues": issues[:100], "issue_count": len(issues), "notes": len(notes),
            "ln": len(holds), "ln_ratio": round(len(holds) / max(1, len(notes)), 3),
            "max_held": peak, "longest_ln_ms": max([n.end - n.start for n in holds], default=0),
            "lane_counts": [sum(n.lane == k for n in notes) for k in range(keys)]}


def clean_meta(value):
    return re.sub(r"[\r\n\x00]", " ", str(value))[:200]


def fixed_red_line(bpm, offset, meter=4):
    if type(meter) is not int or not 0 < meter < 2**53:
        raise ValueError("红线每小节拍数无效")
    return f"{float(offset):.3f},{60000 / float(bpm):.8f},{meter},2,0,70,1,0"


def export_osu(notes, keys, template_path: Path, title="Untitled", artist="Unknown", audio="audio.ogg",
               bpm=120.0, offset=0.0, original=None, version="ManiaLab", creator="ManiaLab", grid_division=None,
               bookmarks=None, meter=4, track_metadata=None, musical_grid=False):
    report = validate(notes, keys)
    if not report["valid"]:
        raise ValueError("谱面未通过结构校验：" + report["issues"][0])
    lines = []
    for n in sorted(notes, key=lambda n: (n.start, n.lane)):
        x = int((n.lane + .5) * 512 / keys)
        if n.raw:
            p = n.raw.split(",")
            p[0] = str(x)
            if n.hold and len(p) >= 4:
                try:
                    hit_type = int(p[3])
                except ValueError:
                    raise ValueError("LN HitObject type 无效")
                # The circle bit takes precedence in osu! consumers when
                # combined with the hold bit. Serialize mania holds as type
                # 128 while preserving the NewCombo flag and other metadata.
                if len(p) >= 6:
                    tail = p[5].split(":")
                    if hit_type & 1 and len(tail) == 5 and tail[-1] == "":
                        # Repair the historical type-129 promotion bug, which
                        # overwrote the first tap sample field with the LN end.
                        tail.insert(1, tail[1])
                    minimum_tail_fields = 6 if tail[-1] == "" else 5
                    if len(tail) < minimum_tail_fields:
                        missing_fields = minimum_tail_fields - len(tail)
                        insert_at = len(tail) - 1 if tail[-1] == "" else len(tail)
                        tail[insert_at:insert_at] = ["0"] * missing_fields
                    p[5] = ":".join(tail)
                p[3] = str((hit_type & ~(1 | 2 | 8 | 128)) | 128)
            lines.append(",".join(p))
        else:
            tail = f"{n.end}:0:0:0:0:" if n.hold else "0:0:0:0:"
            lines.append(f"{x},192,{n.start},{128 if n.hold else 1},0,{tail}")
    if original:
        s = sections(original)
        for name, changes in {
            "Difficulty": {"CircleSize": keys},
            "Metadata": {"Version": f"{version} {keys}K", "BeatmapID": 0, "BeatmapSetID": -1},
        }.items():
            retained = [line for line in s.get(name, []) if line.split(":", 1)[0].strip() not in changes]
            s[name] = retained + [f"{k}:{clean_meta(v)}" for k, v in changes.items()]
        s["HitObjects"] = lines
        overrides = track_metadata or {}
        metadata = dict(overrides)
        for key in ("Title", "TitleUnicode", "Artist", "ArtistUnicode", "Creator", "Version", "Source", "Tags"):
            if key in metadata:
                s["Metadata"] = [line for line in s.get("Metadata", [])
                                 if line.partition(":")[0].strip() != key]
                s["Metadata"].append(f"{key}:{clean_meta(metadata[key])}")
        for key in ("OverallDifficulty", "HPDrainRate"):
            if key in metadata:
                s["Difficulty"] = [line for line in s.get("Difficulty", [])
                                   if line.partition(":")[0].strip() != key]
                s["Difficulty"].append(f"{key}:{metadata[key]}")
        if "Background" in metadata:
            background = metadata["Background"]
            replaced = False
            events = []
            for line in s.get("Events", []):
                if re.match(r'\s*0\s*,\s*0\s*,', line):
                    if not replaced and background:
                        events.append(f'0,0,"{clean_meta(background)}",0,0')
                    replaced = True
                else:
                    events.append(line)
            if background and not replaced:
                events.append(f'0,0,"{clean_meta(background)}",0,0')
            s["Events"] = events
        if bookmarks is not None:
            editor = s.setdefault("Editor", [])
            bookmark_values = ",".join(str(value) for value in sorted(set(bookmarks)))
            s["Editor"] = [
                line for line in editor
                if line.partition(":")[0].strip().casefold() != "bookmarks"
            ] + [f"Bookmarks:{bookmark_values}"]
        return "\n".join(["\n".join(s.get("", ["osu file format v14"]))] +
                         [f"[{name}]\n" + "\n".join(body) for name, body in s.items() if name]) + "\n"
    metadata = track_metadata or {}
    od = metadata.get("OverallDifficulty", 8 if not notes or sum(n.hold for n in notes) * 10 < len(notes) * 3 else 6 if keys <= 8 else 5)
    hp = metadata.get("HPDrainRate", 8 if not notes or sum(n.hold for n in notes) * 10 < len(notes) * 3 else 6 if keys <= 8 else 5)
    background = metadata.get("Background", Path(audio).stem + ".png")
    substitutions = dict(audio_filename=clean_meta(audio), preview_time=-1, mode=3,
        title=clean_meta(metadata.get("Title", title)),
        title_unicode=clean_meta(metadata.get("TitleUnicode", title)),
        artist=clean_meta(metadata.get("Artist", artist)), artist_unicode=clean_meta(metadata.get("ArtistUnicode", artist)),
        creator=clean_meta(metadata.get("Creator", creator)), version=clean_meta(metadata.get("Version", f"{version} {keys}K")),
        source=clean_meta(metadata.get("Source", "")), tags=clean_meta(metadata.get("Tags", "ManiaLab generated")),
        hp_drain_rate=hp, circle_size=keys, overall_difficulty=od, approach_rate=5,
        slider_multiplier=1.4, slider_tick_rate=1, background_line=f'0,0,"{clean_meta(background)}",0,0' if background else "",
        timing_points=fixed_red_line(bpm, offset, meter), hit_objects="\n".join(lines))
    content = Template(template_path.read_text(encoding="utf-8")).substitute(substitutions)
    # New charts must not inherit the template's placeholder bookmark, including
    # songs with no internal section boundaries. Imported charts return above.
    bookmark_values = "" if bookmarks is None else ",".join(
        str(value) for value in sorted(set(bookmarks))
    )
    content = re.sub(r'(?m)^Bookmarks:.*$', 'Bookmarks: ' + bookmark_values, content)
    if grid_division is not None:
        from .timing import grid_report
        content = re.sub(r"(?m)^BeatDivisor:.*$", f"BeatDivisor: {grid_division}", content)
        # Verify serialized hit objects against the serialized red line, not
        # just an earlier in-memory candidate that may differ from the export.
        parsed = parse_osu(content)
        red = next(line.split(",") for line in parsed["timing"] if line.strip())
        check = grid_report(
            parsed["notes"],
            dict(bpm=60000 / float(red[1]), offset=float(red[0]), division=grid_division),
            musical_grid=bool(musical_grid),
        )
        if check["off_grid"]:
            raise ValueError(f"导出落线检查失败：{check['off_grid']} 个起点或 LN 尾端偏离拍线，请重新生成整谱")
    return content


def invariant(notes):
    return Counter((n.id, n.start, n.end, n.raw, n.instrument_id) for n in notes)
