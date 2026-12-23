"""Generate a Torosu remapped candidate from an imported osu!mania chart.

Legacy CPU audio transcription/arrangement generation has been removed in favor
of Mapperatorinator V32 (see ``manialab/v32``).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import time

from .arrange import assign_lanes, layout_metrics
from .arrange_config import TOROSU_PLAYSTYLES
from .candidate_identity import new_candidate_id
from .domain import export_osu, note_from, upstream_events, validate
from .ln_patterns import analyze_ln_patterns
from .review import review_chart


def generate_variant(state, payload, prefs, tempo, progress, cancelled):
    mode = payload.get("mode", "audio")
    region = payload.get("region")
    use_torosu = prefs["layout_engine"] == "torosu"
    if mode != "remap":
        raise ValueError("传统 CPU 生谱引擎已下线，请使用 V32 引擎（/api/projects/<pid>/v32-generate）")
    if use_torosu and region is not None:
        raise ValueError("Torosu 不支持局部重写；请重新生成整谱或选用其他定轨引擎")
    if not state.get("input_notes"):
        raise ValueError("请先导入原生 mania 谱面")

    started = time.perf_counter()
    progress(15, "读取导入谱面物件")
    selected = [note_from(n) for n in state["input_notes"]]
    torosu_ln_mode = prefs.get("torosu_ln_mode", "keep")
    if use_torosu and torosu_ln_mode != "keep":
        from .torosu_bridge import ln_shape_notes

        selected = ln_shape_notes(
            selected,
            state["input_keys"],
            torosu_ln_mode,
            timing_points=state.get("input_timing", []),
            beat_ms=60000 / tempo["bpm"],
            offset_ms=tempo["offset"],
            meter=tempo.get("meter", 4),
        )
    if not use_torosu:
        selected = [
            replace(
                n,
                lane=min(prefs["keys"] - 1, int((n.lane + .5) * prefs["keys"] / state["input_keys"])),
            )
            for n in selected
        ]
    selection = {
        "message": (
            f"Torosu {torosu_ln_mode} LN 改造后严格转键；"
            "保留物件数量、起点、轨道与非 LN 字段。"
            if use_torosu and torosu_ln_mode != "keep"
            else "严格保留音符数量、起止时间、物件类型、音效和原始变速。"
        ),
        "torosu_ln_mode": torosu_ln_mode,
    }

    locked = []
    locked_edits = []
    if region is not None:
        if state["active"] < 0:
            raise ValueError("请先生成完整谱面")
        variant = state["variants"][state["active"]]
        if variant["settings"]["keys"] != prefs["keys"] or variant["mode"] != mode:
            raise ValueError("局部重写不能改变键数或生成模式")
        if (
            not isinstance(region, list)
            or len(region) != 2
            or not all(type(x) in (int, float) for x in region)
            or not 0 <= region[0] < region[1]
        ):
            raise ValueError("局部时间范围无效")
        a, b = region
        previous = [note_from(n) for n in variant["notes"]]
        locked = [n for n in previous if not a <= n.start < b]
        locked_ids = {n.id for n in locked}
        locked_edits = [
            deepcopy(edit) for edit in variant.get("edits", [])
            if (edit.get("after") or {}).get("id") in locked_ids
            or (
                edit.get("op") == "delete"
                and isinstance(edit.get("before"), dict)
                and not a <= edit["before"].get("start", a) < b
            )
        ]
        selected = [n for n in selected if a <= n.start < b]
        if locked_ids & {n.id for n in selected}:
            raise ValueError("局部转键与保留物件的标识冲突；请重新生成整谱")

    progress(45, "分配轨道并检查 LN 占轨")
    original_timing = state.get("input_timing", [])
    source_layout = dict(source_keys=state["input_keys"], offset_ms=tempo["offset"], meter=4) if use_torosu else {}
    output = assign_lanes(
        selected, prefs, locked,
        beat_ms=60000 / tempo["bpm"],
        progress=progress,
        cancelled=cancelled,
        timing_points=original_timing,
        key_layout=prefs["key_layout"],
        **source_layout,
    )

    progress(90, "校验谱面并保存候选")
    report = validate(output, prefs["keys"])
    beat_ms = 60000 / tempo["bpm"]
    report["layout"] = layout_metrics(output, prefs["keys"], beat_ms, original_timing, key_layout=prefs["key_layout"])
    report["review"] = review_chart(output, prefs["keys"], beat_ms, original_timing, key_layout=prefs["key_layout"])
    report["ln_patterns"] = analyze_ln_patterns(output, prefs["keys"], beat_ms, original_timing, key_layout=prefs["key_layout"])

    if use_torosu:
        from .torosu_bridge import analyze_osu_text

        template = Path(__file__).resolve().parents[1] / "vendor" / "mapperatorinator" / "template.osu"
        chart_text = export_osu(
            output,
            prefs["keys"],
            template,
            title=state.get("title", "Untitled"),
            artist=state.get("artist", "Unknown"),
            audio=state.get("audio") or "audio.ogg",
            bpm=tempo["bpm"],
            offset=tempo["offset"],
            original=None,
            meter=4,
            grid_division=None,
            creator=(
                state["variants"][state["active"]].get("metadata", {}).get("creator", "ManiaLab")
                if isinstance(state.get("active"), int)
                and 0 <= state["active"] < len(state.get("variants", []))
                else "ManiaLab"
            ),
        )
        report["torosu"] = analyze_osu_text(
            chart_text,
            keys=prefs["keys"],
            playstyle=TOROSU_PLAYSTYLES[prefs["key_layout"]],
        )

    variant = dict(
        candidate_id=new_candidate_id(),
        notes=[n.data() for n in output],
        settings=prefs,
        mode=mode,
        report=report,
        selection=selection,
        bpm=tempo["bpm"],
        offset=tempo["offset"],
        division=tempo["division"],
        audio_shift_ms=tempo["audio_shift_ms"],
        timing_revision=3,
        timing_sections=[],
        timing_diagnostics=None,
        snap=payload.get("snap", True) is True,
        timing_confirmed=payload.get("timing_confirmed", False) is True,
        elapsed_seconds=round(time.perf_counter() - started, 2),
        created=time.time(),
        region=region,
        generation_origin=(
            dict(kind="regional_generation", region=deepcopy(region))
            if region is not None else dict(kind="full_song_generation")
        ),
        event_count=len(upstream_events(output)),
    )
    if locked_edits:
        variant["edits"] = locked_edits
    state["variants"] = (state["variants"] + [variant])[-8:]
    state["active"] = len(state["variants"]) - 1
    state["settings"] = prefs
    state["audio_shift_ms"] = tempo["audio_shift_ms"]
    return report
