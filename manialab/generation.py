"""Generate a candidate from saved project evidence, independent of HTTP/storage.

The caller owns serialization and commits state only after successful completion.
"""
from dataclasses import replace
from copy import deepcopy
import math
from pathlib import Path
import time

from .arrange import assign_lanes, layout_metrics
from .arrange_config import TOROSU_PLAYSTYLES
from .candidate_identity import new_candidate_id
from .candidate_selection import select_notes
from .domain import export_osu, note_from, validate, upstream_events
from .timing import align_candidates, chart_clock_notes, grid_report, analysis_timing_diagnostics
from .voices import apply_phrase_evidence
from .review import review_chart
from .ln_patterns import analyze_ln_patterns
from .meter import meter_for_clock
from .preferences import ChartPreferences
from .evidence import capture_source_evidence
from .selection_report import regional_selection_report
from .regional import validate_phrase_scope
from .recommendation_plan import adjusted_segments, plan_evidence, validate_plan
from .stems import separation_identity


def _analysis_audio_identity(analysis):
    identity = analysis.get('audio_sha256')
    if isinstance(identity, str) and identity:
        return identity
    separation = analysis.get('separation')
    identity = separation.get('audio_sha256') if isinstance(separation, dict) else None
    return identity if isinstance(identity, str) and identity else None


def _candidate_audio_identity(variant):
    if 'source_audio_sha256' in variant:
        identity = variant.get('source_audio_sha256')
        return identity if isinstance(identity, str) and identity else None
    source = variant.get('source_separation')
    separation = source.get('separation') if isinstance(source, dict) else None
    identity = separation.get('audio_sha256') if isinstance(separation, dict) else None
    return identity if isinstance(identity, str) and identity else None


def generate_variant(state, payload, prefs, tempo, progress, cancelled):
    mode = payload.get("mode", "audio")
    region = payload.get("region")
    use_torosu = prefs["layout_engine"] == "torosu"
    if use_torosu and region is not None:
        raise ValueError("Torosu 不支持局部重写；请重新生成整谱或选用其他定轨引擎")
    if region is not None and mode == 'audio' and state.get('active', -1) >= 0:
        previous = state['variants'][state['active']]
        previous_audio_identity = _candidate_audio_identity(previous)
        current_audio_identity = _analysis_audio_identity(state.get('analysis') or {})
        if previous_audio_identity != current_audio_identity:
            raise ValueError('局部重写不能混用不同或未知的声轨来源；请先重新生成整谱')
        previous_source = previous.get('source_separation')
        current_separation = (state.get('analysis') or {}).get('separation')
        previous_identity = None
        if isinstance(previous_source, dict) and isinstance(previous_source.get('separation'), dict):
            try:
                previous_identity = separation_identity(previous_source['separation'])
            except KeyError:
                pass
            if previous_identity != previous_source.get('identity'):
                previous_identity = None
        try:
            current_identity = separation_identity(current_separation) if current_separation else None
        except KeyError as exc:
            raise ValueError('当前分析的声轨来源身份无效，请重新分析') from exc
        if (previous_source is not None or current_separation is not None) and (
                previous_identity is None or current_identity is None or
                previous_identity != current_identity):
            raise ValueError('局部重写不能混用不同或未知的声轨来源；请先重新生成整谱')
    started = time.perf_counter()
    segment_preferences=adjusted_segments(state.get('plan',{}),prefs)
    onsets_only = mode == 'audio' and prefs['ln_ratio'] == 0
    if onsets_only:
        segment_preferences = [dict(segment, preferences={
            **segment['preferences'], 'ln_ratio': 0, 'phrase_ln': 0,
        }) for segment in segment_preferences]
    progress(15, "选择音乐物件 / 保留原始物件")
    if mode == "sculptural":
        if region is not None:
            raise ValueError("构型作曲不支持局部重写；请重新生成整谱")
        if not state.get("analysis"):
            raise ValueError("请先完成音频分析")
        from .sculptural_composer import compose_full_song_from_analysis

        sculptural_style = payload.get("sculptural_style", "auto")
        raw_target_diff = payload.get("target_difficulty")
        target_diff = None
        if raw_target_diff is not None and raw_target_diff != "":
            target_diff = float(raw_target_diff)
            if not math.isfinite(target_diff) or not 1.5 <= target_diff <= 12.0:
                raise ValueError("构型作曲目标难度必须在 1.5–12.0 之间")
        progress(35, "分析声部乐段与构型编排")
        output, sculpt_report = compose_full_song_from_analysis(
            state["analysis"],
            keys=prefs["keys"],
            bpm=tempo["bpm"],
            offset_ms=tempo["offset"],
            division=tempo["division"],
            target_difficulty=target_diff,
            style=sculptural_style,
            audio_shift_ms=tempo["audio_shift_ms"],
        )
        evidence = []
        selected = output
        selection = {
            "message": (
                f"构型作曲 ({sculpt_report['style_used']}) 完成："
                f"{sculpt_report['objects']} 物件 ({sculpt_report['ln_pct']}% LN)，"
                f"漏音分段 {sculpt_report['audible_bar_dropout_count']}，零星小叠 {sculpt_report['minijacks_lt_half_beat']}"
            ),
            "sculptural": sculpt_report,
            "structure": {
                "boundaries": [
                    *[s["start_ms"] for s in sculpt_report.get("sections", ())],
                    *([sculpt_report["sections"][-1]["end_ms"]] if sculpt_report.get("sections") else []),
                ],
                "segments": sculpt_report.get("sections", ()),
            },
        }
        original_timing = []
        audio_meter = tempo["meter"] if "meter" in tempo else meter_for_clock(state["analysis"], tempo)
    elif mode == "remap":
        if not state["input_notes"]:
            raise ValueError("请先导入原生 mania 谱面")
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
        # Torosu uses the real source layout to recognize patterns before conversion.
        if not use_torosu:
            selected = [replace(n, lane=min(prefs["keys"] - 1, int((n.lane + .5) * prefs["keys"] / state["input_keys"]))) for n in selected]
        selection = {
            "message": (
                f"Torosu {torosu_ln_mode} LN 改造后严格转键；"
                "保留物件数量、起点、轨道与非 LN 字段。"
                if use_torosu and torosu_ln_mode != "keep"
                else "严格保留音符数量、起止时间、物件类型、音效和原始变速。"
            ),
            "torosu_ln_mode": torosu_ln_mode,
        }
    else:
        if not state.get("analysis"):
            raise ValueError("请先完成音频分析")
        validate_plan(state.get('plan',{}),state['analysis'],prefs['keys'],tempo['bpm'])
        if state["analysis"].get("revision", 1) < 3:
            raise ValueError("该项目使用旧版采音结果，请先点击「分析音频」更新拍线和 LN 候选；音高缓存会自动复用")
        detected, phrases, weak_omitted = plan_evidence(state['analysis'],state.get('plan',{}))
        expression = None
        if state['analysis'].get('structure'):
            from .expression import propose_expression, validate_expression, expression_evidence, select_expression
            expression = state.get('expression')
            if not expression or expression.get('source') == 'automatic':
                expression = propose_expression(
                    state['analysis'], prefs, segment_preferences=segment_preferences,
                    phrase_evidence=phrases)
            validate_expression(expression, state['analysis'])
            evidence, expression_meta, decisions = expression_evidence(
                state['analysis'], expression, prefs, segment_preferences=segment_preferences,
                candidate_evidence=detected, phrase_evidence=phrases, onsets_only=onsets_only)
            phrase_report = dict(used=sum(n.phrase for n in evidence), explanation='由段落声部策略选择连续乐句表达')
            state['expression'] = expression
        else:
            evidence, phrase_report = apply_phrase_evidence([note_from(n) for n in detected],
                [note_from(n) for n in phrases], prefs["phrase_ln"], segment_preferences)
        candidates, alignment = align_candidates(chart_clock_notes(evidence, tempo["audio_shift_ms"]),
            tempo, enabled=payload.get("snap", True) is True, confirmed=payload.get("timing_confirmed", False) is True)
        segment_preferences = ChartPreferences(segment_preferences, tempo["audio_shift_ms"])
        progress(25, "按段落声部方案选择音组，检查完整持续音的占轨")
        if expression:
            selected, selection = select_expression(candidates, expression_meta, decisions, prefs,
                60000/tempo['bpm'], segment_preferences)
            selection['expression'] = expression
            selection['structure'] = state['analysis']['structure']
        else:
            selected, selection = select_notes(candidates, prefs, segment_preferences)
        selection["phrases"] = phrase_report
        selection['recommendation_weak_candidates_omitted']=weak_omitted
        selection["alignment"] = alignment
        selection["message"] += (f" 量化起点 {alignment['moved']} 个、LN 尾端 {alignment['tails_moved']} 个；"
            f"{alignment['large_attack_shifts']} 个候选起音移动超过 30ms，本谱保留 {selection.get('selected_large_attack_shifts', 0)} 个。" + alignment["reason"])
        if not selected:
            raise ValueError("未找到可生成的采音候选，请检查声部权重、检测阈值或音源")
    locked = []
    previous_evidence = None
    previous_meter = None
    locked_edits = []
    if region is not None:
        if state["active"] < 0:
            raise ValueError("请先生成完整谱面")
        variant = state["variants"][state["active"]]
        if variant["settings"]["keys"] != prefs["keys"] or variant["mode"] != mode:
            raise ValueError("局部重写不能改变键数或生成模式")
        if mode == "audio" and (variant.get("timing_revision", 0) < 3 or
            any(variant.get(k, 0) != tempo[k] for k in ("bpm", "offset", "division", "audio_shift_ms"))):
            raise ValueError("Timing 已改变或候选来自旧版，请先重新生成整谱，避免局部重写混用不同拍线")
        if not isinstance(region, list) or len(region) != 2 or not all(type(x) in (int, float) and math.isfinite(x) for x in region) or not 0 <= region[0] < region[1]:
            raise ValueError("局部时间范围无效")
        a, b = region
        previous = [note_from(n) for n in variant["notes"]]
        locked = [n for n in previous if not a <= n.start < b]
        if mode == 'audio':
            previous_meter = variant.get("meter", 4)
            validate_phrase_scope(state['analysis'], candidates, selection, region, tempo, locked)
        previous_evidence = variant.get('source_evidence')
        locked_ids = {n.id for n in locked}
        locked_edits = [deepcopy(edit) for edit in variant.get('edits', [])
            if (edit.get('after') or {}).get('id') in locked_ids
            or (edit.get('op') == 'delete' and isinstance(edit.get('before'), dict)
                and not a <= edit['before'].get('start', a) < b)]
        selected = [n for n in selected if a <= n.start < b]
        if locked_ids & {n.id for n in selected}:
            raise ValueError('局部采音与保留物件的标识冲突；请重新生成整谱，避免混用不同分析的音符')
    if mode != "sculptural":
        progress(45, "分配轨道并检查 LN 占轨")
        original_timing = state.get("input_timing", []) if mode == "remap" else []
        audio_meter = None
        if mode == "audio":
            audio_meter = previous_meter if region is not None else (
                tempo["meter"] if "meter" in tempo else meter_for_clock(state["analysis"], tempo))
        source_layout = dict(
            source_keys=state["input_keys"] if mode == "remap" else None,
            offset_ms=tempo["offset"], meter=audio_meter if mode == "audio" else 4,
        ) if use_torosu else {}
        output = assign_lanes(selected, prefs, locked, beat_ms=60000 / tempo["bpm"], progress=progress, cancelled=cancelled,
                              segment_preferences=segment_preferences, timing_points=original_timing,
                              key_layout=prefs["key_layout"], **source_layout)
    progress(90, "校验谱面并保存候选")
    report = validate(output, prefs["keys"])
    if mode in ("audio", "sculptural"):
        report["clock"] = dict(audio_shift_ms=tempo["audio_shift_ms"],
            explanation="正数表示谱面起止比原始采音提前；未改变音频或原始检测。试听按实际导出时间播放提示音。")
        report["grid"] = grid_report(output, tempo)
        if report["grid"]["off_grid"]:
            raise ValueError("生成结果存在离线音符，未保存；请重新分析并生成整谱")
    report["layout"] = layout_metrics(output, prefs["keys"], 60000 / tempo["bpm"], original_timing,
                                      key_layout=prefs["key_layout"])
    report["review"] = review_chart(output, prefs["keys"], 60000 / tempo["bpm"], original_timing,
                                    key_layout=prefs["key_layout"])
    report["ln_patterns"] = analyze_ln_patterns(
        output, prefs["keys"], 60000 / tempo["bpm"], original_timing,
        key_layout=prefs["key_layout"],
    )
    if prefs["layout_engine"] == "torosu" and mode != "sculptural":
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
            meter=audio_meter or 4,
            grid_division=tempo["division"] if mode == "audio" else None,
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
    timing_diagnostics = analysis_timing_diagnostics(state.get('analysis', {}), tempo) if mode in ('audio', 'sculptural') else None
    if region is not None:
        selection = regional_selection_report(selection, output, locked)
    variant = dict(candidate_id=new_candidate_id(), notes=[n.data() for n in output], settings=prefs,
                   mode=mode, report=report, selection=selection,
                   bpm=tempo["bpm"], offset=tempo["offset"], division=tempo["division"],
                   audio_shift_ms=tempo["audio_shift_ms"],
                   timing_revision=3,
                   timing_sections=timing_diagnostics['sections'] if timing_diagnostics else [],
                   timing_diagnostics=timing_diagnostics,
                   snap=payload.get("snap", True) is True, timing_confirmed=payload.get("timing_confirmed", False) is True,
                   elapsed_seconds=round(time.perf_counter() - started, 2), created=time.time(), region=region,
                   generation_origin=dict(kind='regional_generation', region=deepcopy(region))
                       if region is not None else dict(kind='full_song_generation'),
                   event_count=len(upstream_events(output)))
    if mode in ('audio', 'sculptural'):
        source_audio_identity = _analysis_audio_identity(state['analysis'])
        if region is not None:
            previous = state['variants'][state['active']]
            previous_audio_identity = _candidate_audio_identity(previous)
            if (previous_audio_identity is None or source_audio_identity is None
                    or previous_audio_identity != source_audio_identity):
                source_audio_identity = None
        variant['source_audio_sha256'] = source_audio_identity
        variant["meter"] = audio_meter
        variant['source_evidence'] = capture_source_evidence(state['analysis'], evidence, output,
            locked=locked, previous=previous_evidence) if mode == 'audio' else []
        separation = state['analysis'].get('separation')
        if separation:
            variant['source_separation'] = {
                'identity': separation_identity(separation),
                'separation': deepcopy(separation),
            }
    if locked_edits:
        variant['edits'] = locked_edits
    state["variants"] = (state["variants"] + [variant])[-8:]
    state["active"] = len(state["variants"]) - 1
    state["settings"] = prefs
    state["audio_shift_ms"] = tempo["audio_shift_ms"]
    return report
