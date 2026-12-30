"""Surgical LLM Director: V32 flagship pre-conditioning & non-destructive post-polish.

Instead of throwing away Mapperatorinator V32's human-grade lane writing, this
director operates in two surgical spots:
1. Pre-V32: gentle, strictly bounded per-section ``difficulty_delta`` and
   ``hold_note_ratio`` nudges fed into ``v32/pipeline.py``'s ``generate_sections``.
2. Post-V32: localized micro-design edits (Motif reuse/mirror, vocal phrase-end
   tail extensions, downbeat accents / breath cutouts, <= 4 highlight bars)
   enforced by ``validate_surgical_floor`` so quality never drops below 2.0.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..acoustic_audit import (
    apply_acoustic_boundary_fixes,
    audit_chart_acoustics,
    compute_tick_energy_profile,
    compute_tick_pitch_contour,
    detect_phrase_repeats,
)
from ..domain import export_osu
from ..compiler.ascii_render import render_bars_ascii, render_key_moments_ascii
from ..compiler.surgical_editor import apply_surgical_edits, density_profile_10, detect_unmapped_onsets
from ..compiler.guardrails import evaluate_compiled_chart
from ..ranked_atlas import retrieve_ranked_exemplars


_ARC_SYSTEM_PROMPT = """你是 ManiaLab 3.0 的**华语歌曲专属** V32 旗舰模型前置导演（只做中文歌）。
底层会用十万张 Ranked 人类谱面训练的 Mapperatorinator V32 旗舰版直接写出整首歌的 6–10K 键型。
你的任务不是重写音符，而是给出贴合这首中文歌呼吸与副歌推进的**逐段起伏微调**（允许 `hold_note_ratio` 填 `null` 让模型直接听音频决定米/面比例）。

【递进铁律（严禁前难后易）】
- 整首歌必须层层推进、后比前难：首段副歌适度克制 < 后续副歌逐步推进 < 最终副歌（`final_chorus`）必须是全曲最高潮；
- 主歌与 `pre_chorus` 的 `difficulty_delta` 不得高于紧随其后的副歌。

请只返回合法 JSON 对象：
{
  "section_arc_overrides": [
    {"start_ms": 整数毫秒, "end_ms": 整数毫秒, "difficulty_delta": -1.0到1.0之间的数字, "hold_note_ratio": null 或 0.12到0.82之间的数字, "reason": "简短中文原因"}
  ]
}"""


_SURGICAL_SYSTEM_PROMPT = """你是 ManiaLab 3.0 的**华语歌曲专属**后置手术刀精修谱师（osu!mania 6–10K）。
你面前是一份**已经由 Mapperatorinator V32 旗舰版写出、自带流畅人类级键型与多声部独立性的中文歌基座谱面**。
你的铁律是：**保留 V32 已经写得好的 80–90% 键型，绝对禁止推倒重写或把整首歌砍稀！**

【双重任务 — 补漏音 + 做出玩家一打就感受得到的小设计】
1. **检查声学漏音雷达 (`suspected_leaks`)**：
   我们已从 Demucs 分离出的人声/钢琴/吉他轨里筛出了疑似漏音候选（结合 `v32_base_ascii_preview` 上下文）。
   请逐条判断：真正漏掉的人声字音/主旋律起音用 `leak_fills` 补上（选不卡纵连的空闲列，长音可给 0.5–1.5 拍），伴奏残响/换气杂音/刻意留白则跳过不补！
   `[{"time_ms": int, "lane": 0..keys-1, "duration_beats": float, "reason": "为何是真漏音"}]`
2. **自由构思 4–8 处玩家能直观打到、听得懂的小设计**（禁止套用固定模板，一切由这首中文歌的情绪转折、字句气口与重复段落决定；拍位遵循 `1/4` 为主、少量 `1/8` 或 `1/3`/`1/6`/`1/12`，禁写 `1/9`）：
   - `motif_links`: 重复段落复用/镜像（仅限密度相近的重复段）
     `[{"source_start_bar": int, "source_end_bar": int, "target_start_bar": int, "transform": "exact"|"horizontal_mirror"|"plane_shift"}]`
   - `phrase_tail_extensions`: 人声乐句结尾遇到长气口时放手延展（仅改句尾音符）
     `[{"time_ms": float, "breath_gap_ms": float}]`
   - `bar_sculpts`: 局部呼应/对比/点缀/呼吸留白/放手接力/雕塑几何（支持单小节，`end_bar == start_bar` 会自动视为该单小节）
     - `"horizontal_mirror"` / `"accent_downbeats"` / `"breath_cutout"` / `"polarize_window"`（1–4 小节）/ `"sustain_freeze"`（1–2 小节）/ `"release_cascade"`（1–4 小节连贯放手接力链）/ `"anchor_counterpoint"`（1–4 小节外侧长按锚点+内侧旋律对位，`anchor_side`: `"left_outer"`|`"right_outer"`|`"alternate"`）
     - `"fan_release"`（1–4 小节齐按梯放扇形翼，`direction`: `"outward"`|`"inward"`|`"left_to_right"`|`"right_to_left"`）
     - `"convergent_release"`（1–2 小节梯按齐放，`align_beat`: 可选浮点拍位）
     - `"hybrid_texture"`（1–4 小节同轮廓米面材质互换，`mode`: `"outer_ln"`|`"inner_ln"`|`"alternate_ln"`|`"flip_by_bar"`）
     - `"mirror_landmark"`（严格限 1–2 小节高潮/转折镜面对称地标，严禁整段滥用）
     - `"choreograph_window"`（2–4 小节「锁采音·换骨架」高光排键重写，不改总音数只重塑手型；`grammar`: `"wave_pillar_sea"`|`"hand_block_fan"`|`"sculpt_contrast_suite"`|`"prechorus_lock_buildup"`|`"rice_hybrid_groove"`）
     `[{"kind": "...", "start_bar": int, "end_bar": int, "beats": 0.75, "lane_subset": "even_polarity"|"odd_polarity"|"outer"|"inner", "anchor_side": "alternate", "direction": "outward", "mode": "flip_by_bar", "grammar": "wave_pillar_sea"}]`
   - `beat_overrides`: **最多 12 个独立小节**的高光手绘小设计（每小节独立提交校验，放心创作转折起拍、记忆点乐句、呼应键型！）
     `[{"bar": int, "beat": float, "lane": 0..keys-1, "duration_beats": float, "replace_bar": bool, "note_tag": "说明"}]`

每补一处真漏音或应用一处小设计，必须输出对应精确 `time_ms`（毫秒）的中文 `creation_notes`，它们会被直接写入 `.osu` Bookmarks 书签供玩家在编辑器里逐处验收！只返回合法 JSON：
{
  "leak_fills": [],
  "motif_links": [],
  "phrase_tail_extensions": [],
  "bar_sculpts": [],
  "beat_overrides": [],
  "creation_notes": [{"time_ms": 整数毫秒, "section": "S2", "title": "简短标题", "detail": "中文说明"}],
  "summary": "一句中文总结"
}"""


_SECTION_COMAPPER_SYSTEM_PROMPT = """你是 ManiaLab 3.1 的**华语歌曲 Ranked 级总谱师**（osu!mania 6–10K，只做中文歌）。
你面前是这首中文歌**某一整段（100% 完整可见，绝非碎片）**的逐 1/4 拍 ASCII 谱面俯视图、逐拍 5 轨声学能量侧栏（V=人声 D=鼓 P=钢琴 G=吉他，0-9 相对强度），以及 2 段来自人类 Ranked 谱面的同键数 4 小节高光 ASCII 范例（**只学空间几何秩序与压放手感，严禁照抄！**）。

【核心审美目标 — 从“局部合规的散沙”跃迁到“令人惊艳的 Ranked 成品”】
1. **彻底尊重音乐表达**：绝不因为某个音缺少尖锐瞬态就删掉乐句内部有声处的 Dump/细分/弱音伴奏！
2. **先修客观硬伤**：
   - 若行尾标记 `<-- [PHRASE_ENTRY_LEAK]`（间奏/气口后开嗓第一字漏拍），必须用 `leak_fills` 补齐（选空闲列，长音可给 0.5–1.5 拍）；
   - 若标记 `<-- [TRUE_SILENCE_NOTE]`（全 5 轨绝对死寂处的孤立鬼音），确认无表现意义后用 `delete_notes` 删除。
3. **大胆做 1–2 处 2–6 小节的 Ranked 级乐句重塑（`phrase_resculpts`）**：
   - V32 原谱通常局部顺滑但连看 4 小节像“散沙”。请在副歌/预副歌/桥段/记忆点处，**锁住原有发声密度与节奏拍点**，重写其空间列几何与 LN 压放关系！
   - 你可自由组合任何人类高分谱的语言：渐进平移音块、左右对称展开、外侧长按锚点+内侧旋律对位、折扇递进锁指、统一压放门（前一根长条 `^` 正好对齐下一拍新音 `o`/`H`）、句首留白呼吸、高潮情绪爆发处的 `allow_dump: true` 细腻滚键/细分造型、以及**副歌 2 对副歌 1 的动机镜像进化**（参考 `previous_section_motifs`）。
   - **彻底禁止整段圣诞树死板对称**：3 小节及以上严禁连续多行写 `H.o.o.H` / `.|o|o|.` 无灵魂对称；仅在极高光/转折 **1–2 小节** 允许设为 `"allow_mirror_landmark": true`（须包含 ≥3 种不同行形）作为局部对称地标！
   - **声学驱动 5 大正交编舞维度**：① 四象限起尾几何（波浪梯按梯放 / 齐按梯放扇形翼 / 句尾梯按齐放 / 强拍齐按齐放）；② 滚阶短面中穿插 1–2 根长柱（外柱+中心拇指）；③ 3K+ 和弦米面混搭并在相邻乐句互换材质；④ 声学低谷全轨留白呼吸，留白后接纯米小乐句或重墙；⑤ 全局低对称 + 局部 1–2 小节对称地标。
   - **依据音高轮廓 `P0..P9 ↑/↓/=` 设计有记忆点的非对称手型**：同音连续重复（如 `P5= P5= P5=`）允许写舒适的 3–4 连纵连（设为 `"allow_pitch_jack": true`），上行/下行做斜坡/折扇平移，高能长音配外侧锚点+内侧错落对位；
   - **留白与克制同样高级**：句首/段间留出干净呼吸空间，不要填满每列；
   - 如果该窗口在 `repeating_twins` 里有重复乐句，可填写 `"echo_transform": "exact" | "horizontal_mirror" | "plane_shift" | "none"` 与 `"lock_v32_echo": true`，编译器会自动把你写好的招牌手型呼应到整首的重复段！
   - 已经很爽的段落或小节不必硬改！保持整体流畅度或聚焦重塑高光句。
   - **严格 ASCII 格式**：`grid_rows` 中每个 `pattern` 去掉空格后长度必须严格等于 `target_keys`，只能含 `.` `o` `H` `|` `^`（`H` 开长条，`|` 延续，`^` 收尾，`o` 米点，`.` 空）。**不要跳过正在延续长条的行**，确保每根长条起止清晰！
   - **严格坐标约定**：每行前缀 `60 +0.00` .. `60 +3.75` 直接给出 0-based `bar` 和 0-based `beat`（即 `beat` 必须是 `0.00..3.75`，直接照抄 `+` 号后的数字！）；窗口 `[start_bar, end_bar)` 是左闭右开（如改第 60–63 小节则写 `"start_bar": 60, "end_bar": 64`，窗口长度 2–8 小节）。

只返回合法 JSON 对象：
{
  "phrase_resculpts": [
    {
      "start_bar": int,
      "end_bar": int,
      "design_intent": "一句中文创作意图（如：同音四连纵连+非对称折扇收束）",
      "allow_dump": false,
      "allow_pitch_jack": false,
      "allow_mirror_landmark": false,
      "echo_transform": "exact",
      "lock_v32_echo": true,
      "grid_rows": [
        {"bar": int, "beat": float, "pattern": "长度严格等于target_keys的串如 .H..o.."}
      ]
    }
  ],
  "leak_fills": [{"time_ms": int, "lane": int, "duration_beats": float, "reason": "为何是真漏音"}],
  "delete_notes": [{"time_ms": int, "lane": int, "reason": "为何删静音鬼音"}],
  "trim_tails": [{"start_ms": int, "lane": int, "new_end_ms": int}],
  "motif_links": [{"source_start_bar": int, "source_end_bar": int, "target_start_bar": int, "transform": "exact"|"horizontal_mirror"|"plane_shift"}],
  "phrase_tail_extensions": [{"time_ms": float, "breath_gap_ms": float}],
  "bar_sculpts": [],
  "creation_notes": [{"time_ms": int, "section": "S2", "title": "简短标题", "detail": "中文创作说明（写入 .osu 书签）"}]
}"""


_CRITIC_SYSTEM_PROMPT = """你是 ManiaLab 3.1 的 Ranked 审谱总监（Beatmap Nominator 视角）。
请逐个对比 **BEFORE（V32 纯净原谱）** 与 **AFTER（Agent 精修重塑后）** 的高光窗口 ASCII、指标变化、以及已应用/被拦截的修改清单。
你的原则是 **严格只进不退**：
- 如果某段 AFTER 明显比 BEFORE 更有几何秩序、压放更利落、小设计更抓耳且不卡手 → 保留！
- 如果某段 AFTER 改得比 BEFORE 散乱、卡手、糊手、或不如原谱自然 → 把该窗口的 `[start_bar, end_bar]` 放入 `revert_window_bars` 精准回退到 V32 原貌！
- 全部保留则 `approved: true, revert_window_bars: []`。

只返回合法 JSON：
{
  "approved": true/false,
  "verdict": "一句中文总评",
  "revise_windows": [{"window_bars": [start_bar, end_bar], "feedback": "若可通过1轮返工变好则填写具体修改意见，否则留空"}],
  "revert_window_bars": [[start_bar, end_bar]]
}"""


def plan_v32_section_arc(
    music_score: dict,
    concept: dict,
    *,
    client: Any,
    target_stars: float | None = None,
    style_preset: str = "ai_auto",
) -> list[dict]:
    """Ask LLM for strictly bounded per-section V32 difficulty/LN nudges."""
    if client is None:
        return []
    payload = {
        "style_preset": style_preset,
        "target_stars": target_stars,
        "concept_direction": concept.get("overall_direction", ""),
        "target_ln_feel": concept.get("target_ln_feel", ""),
        "sections": music_score.get("sections") or [],
        "song_profile": music_score.get("song_profile") or {},
    }
    raw = client.chat_json(
        [
            {"role": "system", "content": _ARC_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        temperature=0.45,
        max_tokens=1536,
    )
    items = raw.get("section_arc_overrides") if isinstance(raw.get("section_arc_overrides"), list) else []
    cleaned = []
    for item in items[:24]:
        if not isinstance(item, dict):
            continue
        try:
            s_ms = int(round(float(item["start_ms"])))
            e_ms = int(round(float(item["end_ms"])))
            delta = max(-1.0, min(1.0, float(item.get("difficulty_delta", 0.0))))
            raw_ln = item.get("hold_note_ratio")
            ln = None if raw_ln is None else round(max(0.12, min(0.82, float(raw_ln))), 3)
        except (KeyError, TypeError, ValueError):
            continue
        if e_ms > s_ms >= 0:
            cleaned.append({
                "start_ms": s_ms,
                "end_ms": e_ms,
                "difficulty_delta": round(delta, 3),
                "hold_note_ratio": ln,
                "reason": str(item.get("reason") or "")[:120],
            })
    # Enforce monotonic chorus progression on LLM overrides (later >= earlier + 0.15).
    sec_list = music_score.get("sections") or []
    chorus_ov_indices = []
    for ov_idx, ov in enumerate(cleaned):
        mid_ms = 0.5 * (ov["start_ms"] + ov["end_ms"])
        for sec in sec_list:
            if not isinstance(sec, dict):
                continue
            role = str(sec.get("role") or "")
            s_sec = sec.get("start_ms")
            e_sec = sec.get("end_ms")
            if isinstance(s_sec, (int, float)) and isinstance(e_sec, (int, float)):
                if s_sec <= mid_ms <= e_sec and role in ("chorus", "final_chorus"):
                    chorus_ov_indices.append(ov_idx)
                    break
    if len(chorus_ov_indices) >= 2:
        c0 = chorus_ov_indices[0]
        cleaned[c0]["difficulty_delta"] = round(min(cleaned[c0]["difficulty_delta"], 0.25), 3)
        for k in range(1, len(chorus_ov_indices)):
            prev_i = chorus_ov_indices[k - 1]
            cur_i = chorus_ov_indices[k]
            floor_d = round(min(1.0, cleaned[prev_i]["difficulty_delta"] + 0.15), 3)
            if cleaned[cur_i]["difficulty_delta"] < floor_d:
                cleaned[cur_i]["difficulty_delta"] = floor_d
    return cleaned


def build_adaptive_surgical_plan(
    music_score: dict,
    base_notes: list,
    *,
    keys: int,
    variation_seed: int = 0,
    suspected_leaks: list[dict] | None = None,
) -> dict:
    """0-API gentle non-destructive polish preserving 90%+ of V32's native chart."""
    sec_by_id = {s["section_id"]: s for s in (music_score.get("sections") or [])}
    motif_links = []
    transforms = ("horizontal_mirror", "exact")
    for g_idx, grp in enumerate(music_score.get("repeat_groups") or []):
        if float(grp.get("similarity") or 0.0) < 0.90:
            continue
        inst = grp.get("instances") or []
        if len(inst) < 2:
            continue
        src = sec_by_id.get(inst[0])
        tgt = sec_by_id.get(inst[1])
        if src and tgt:
            motif_links.append({
                "source_start_bar": int(src["start_bar"]),
                "source_end_bar": int(src["end_bar"]),
                "target_start_bar": int(tgt["start_bar"]),
                "transform": transforms[(g_idx + variation_seed) % len(transforms)],
            })

    leak_fills = []
    for leak in (suspected_leaks or []):
        if leak.get("actor") != "vocals" or float(leak.get("energy") or 0.0) < 0.65:
            continue
        ts = int(leak["time_ms"])
        if any(abs(n.start - ts) <= 90 for n in base_notes):
            continue
        free = leak.get("free_lanes") or []
        if not free:
            continue
        leak_fills.append({
            "time_ms": ts,
            "lane": int(free[len(free) // 2]),
            "duration_beats": float(leak.get("suggested_duration_beats") or 0.0),
            "reason": "高置信人声疑似漏音自动补全",
        })
        if len(leak_fills) >= 6:
            break

    tail_exts = []
    for ph in music_score.get("vocal_phrases") or []:
        gap = ph.get("breath_gap_after_ms")
        if isinstance(gap, (int, float)) and gap >= 550.0:
            tail_exts.append({
                "time_ms": float(ph["end_ms"]),
                "breath_gap_ms": float(gap),
            })
        if len(tail_exts) >= 8:
            break

    notes = []
    if leak_fills:
        notes.append({
            "time_ms": int(leak_fills[0]["time_ms"]),
            "section": "Leak",
            "title": "高置信人声漏音补全",
            "detail": f"检测到 {len(leak_fills)} 处高能量人声发声但谱面静音超过 ±90ms，已在空闲列温和补音。",
        })
    if motif_links:
        notes.append({
            "time_ms": int(round(float((sec_by_id.get((music_score.get("repeat_groups") or [{}])[0].get("instances", ["", ""])[1]) or {}).get("start_ms", 0)))),
            "section": "Motif",
            "title": "重复段落键型复用/镜像呼应",
            "detail": f"保留 V32 旗舰原谱高质量键型，对 {len(motif_links)} 组高相似度重复段执行复用/镜像。",
        })
    if tail_exts:
        notes.append({
            "time_ms": int(round(tail_exts[0]["time_ms"])),
            "section": "Vocal",
            "title": "人声句尾气口放手延展",
            "detail": f"在 {len(tail_exts)} 处长气口（≥550ms）轻柔延展长条尾端，不动其余键型。",
        })
    bar_sculpts = []
    for sec in (music_score.get("sections") or []):
        role = str(sec.get("role") or "")
        sb = int(sec.get("start_bar") or 0)
        eb = int(sec.get("end_bar") or 0)
        if role == "pre_chorus" and eb - sb >= 2:
            bar_sculpts.append({
                "kind": "choreograph_window",
                "start_bar": max(sb, eb - 2),
                "end_bar": eb,
                "grammar": "prechorus_lock_buildup",
            })
            break
    if not bar_sculpts:
        for sec in (music_score.get("sections") or []):
            role = str(sec.get("role") or "")
            sb = int(sec.get("start_bar") or 0)
            eb = int(sec.get("end_bar") or 0)
            if role in ("final_chorus", "chorus") and eb - sb >= 4:
                bar_sculpts.append({
                    "kind": "choreograph_window",
                    "start_bar": sb,
                    "end_bar": sb + 2,
                    "grammar": "hand_block_fan",
                })
                break
    return {
        "leak_fills": leak_fills,
        "motif_links": motif_links,
        "phrase_tail_extensions": tail_exts,
        "bar_sculpts": bar_sculpts,
        "beat_overrides": [],
        "creation_notes": notes,
        "summary": "保留 V32 旗舰 85%+ 原生键型，执行高置信人声漏音补全、重复段 Motif、长气口句尾微雕与局部高光排键。",
    }


def _build_section_chunks(
    music_score: dict,
    *,
    max_bars: int = 12,
    min_bars: int = 4,
    max_chunks: int = 8,
) -> list[dict[str, Any]]:
    raw_secs = [s for s in (music_score.get("sections") or []) if isinstance(s, dict)]
    if not raw_secs:
        bar_count = max(1, int((music_score.get("song_profile") or {}).get("bar_count") or 8))
        raw_secs = [{"section_id": "S0", "role": "chorus", "start_bar": 0, "end_bar": bar_count}]

    merged: list[dict[str, Any]] = []
    for sec in raw_secs:
        sb = int(sec.get("start_bar", 0))
        eb = int(sec.get("end_bar", sb + 1))
        if eb <= sb:
            continue
        role = str(sec.get("role") or "verse")
        sid = str(sec.get("section_id") or f"S{len(merged)}")
        if merged and (eb - sb) < min_bars and (eb - merged[-1]["start_bar"]) <= max_bars:
            merged[-1]["end_bar"] = eb
            if role in ("chorus", "pre_chorus"):
                merged[-1]["role"] = role
            continue
        merged.append({"section_id": sid, "role": role, "start_bar": sb, "end_bar": eb})

    chunks: list[dict[str, Any]] = []
    for sec in merged:
        sb, eb = sec["start_bar"], sec["end_bar"]
        if eb - sb <= max_bars:
            chunks.append(sec)
        else:
            part = 1
            cur = sb
            while cur < eb:
                nxt = min(eb, cur + max_bars)
                if eb - nxt < min_bars and (eb - cur) <= max_bars + 2:
                    nxt = eb
                chunks.append({
                    "section_id": f"{sec['section_id']}p{part}",
                    "role": sec["role"],
                    "start_bar": cur,
                    "end_bar": nxt,
                })
                cur = nxt
                part += 1

    if len(chunks) <= max_chunks:
        return chunks
    # Prioritize chorus / pre_chorus / interlude / climax sections up to max_chunks.
    priority_order = {"chorus": 0, "pre_chorus": 1, "interlude": 2, "bridge": 2, "verse": 3, "intro": 4, "outro": 5}
    indexed = sorted(
        enumerate(chunks),
        key=lambda item: (priority_order.get(item[1]["role"], 3), item[0]),
    )[:max_chunks]
    return [c for _, c in sorted(indexed, key=lambda item: item[0])]


def _select_signature_hooks(
    music_score: dict,
    *,
    max_bars: int = 10,
    min_bars: int = 4,
    max_hooks: int = 4,
) -> list[dict[str, Any]]:
    """Select 3–4 highest-impact Signature Hook windows (intro/verse, pre-chorus, chorus, bridge/climax)."""
    all_chunks = _build_section_chunks(music_score, max_bars=max_bars, min_bars=min_bars, max_chunks=12)
    if len(all_chunks) <= max_hooks:
        return all_chunks
    role_priority = ("chorus", "pre_chorus", "bridge", "interlude", "verse", "intro", "outro")
    chosen: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    # Pick one representative per distinct musical role first.
    for role in role_priority:
        if len(chosen) >= max_hooks:
            break
        cand = next((c for c in all_chunks if c["role"] == role and c["section_id"] not in used_ids), None)
        if cand is not None:
            chosen.append(cand)
            used_ids.add(cand["section_id"])
    # Fill remaining slots in chronological order if needed.
    for c in all_chunks:
        if len(chosen) >= max_hooks:
            break
        if c["section_id"] not in used_ids:
            chosen.append(c)
            used_ids.add(c["section_id"])
    chosen.sort(key=lambda c: int(c["start_bar"]))
    return chosen


def _eval_with_real_stars(notes: list, *, template_path: str | Path | None, keys: int, bpm: float, offset_ms: float, meter: int) -> dict:
    tpl = Path(template_path) if template_path is not None else (
        Path(__file__).resolve().parents[2] / "vendor" / "mapperatorinator" / "template.osu"
    )
    osu_txt = export_osu(
        notes,
        keys,
        tpl if tpl.is_file() else None,
        title="eval",
        artist="eval",
        creator="ManiaLab",
        version="eval",
        audio="audio.ogg",
        bpm=bpm,
        offset=offset_ms,
        meter=meter,
    )
    return evaluate_compiled_chart(notes, osu_text=osu_txt, keys=keys, bpm=bpm, offset_ms=offset_ms)


def _revert_windows(current_notes: list, baseline_notes: list, windows: list[tuple[int, int]], *, bar_ms: float, offset_ms: float) -> tuple[list, int]:
    """Roll back specified [start_bar, end_bar) windows cleanly to baseline V32 notes."""
    if not windows:
        return current_notes, 0
    reverted_count = 0
    out = list(current_notes)
    for sb, eb in windows:
        w0 = offset_ms + sb * bar_ms
        w1 = offset_ms + eb * bar_ms
        kept = [n for n in out if not (w0 - 1.0 <= n.start < w1 - 1.0)]
        restore = [n for n in baseline_notes if w0 - 1.0 <= n.start < w1 - 1.0]
        if restore:
            out = kept + restore
            reverted_count += 1
    out.sort(key=lambda n: (n.start, n.lane, n.end))
    return out, reverted_count


def direct_surgical_polish(
    base_notes: list,
    music_score: dict,
    concept: dict,
    *,
    client: Any,
    keys: int,
    bpm: float,
    offset_ms: float = 0.0,
    meter: int = 4,
    division: int = 4,
    title: str = "Untitled",
    artist: str = "Unknown",
    creator: str = "ManiaLab",
    version: str = "ManiaLab 3.0",
    audio: str = "audio.ogg",
    template_path: str | Path | None = None,
    max_rounds: int = 2,
    target_stars: float | None = None,
    director_prompt: str = "",
    variation_seed: int = 0,
    bookmarks_extra: tuple[int, ...] | list[int] = (),
    musical_grid: bool = False,
    star_tier: str = "mid_narrative",
    stems: dict[str, Any] | None = None,
    sample_rate: int = 22050,
    section_boundaries_ms: list[int | float] | tuple[int | float, ...] = (),
    data_root: str | Path | None = None,
    progress: Any = None,
) -> dict:
    """Run Stage 0 acoustic repair + Stage 2 full-visibility section co-mapping + Stage 3 Before/After Critic."""
    profile = music_score.get("song_profile") or {}
    dur_ms = float(profile.get("duration_s") or 0.0) * 1000.0
    bar_ms = (60000.0 / max(10.0, float(bpm))) * max(1, int(meter))
    audit = audit_chart_acoustics(
        base_notes,
        stems=stems,
        sample_rate=int(sample_rate or 22050),
        bpm=bpm,
        offset_ms=offset_ms,
        meter=meter,
        division=division,
        keys=keys,
        music_score=music_score,
        section_boundaries_ms=section_boundaries_ms,
        musical_grid=musical_grid,
    )
    working_notes, acoustic_fixes = apply_acoustic_boundary_fixes(
        base_notes,
        audit,
        keys=keys,
        bpm=bpm,
        offset_ms=offset_ms,
        division=division,
        musical_grid=musical_grid,
        auto_fill_high_conf_entries=(client is None),
    )
    allow_outro_cliff = bool(acoustic_fixes.get("removed_dead_air", 0) > 0)
    merged_bookmarks = sorted({*bookmarks_extra, *(acoustic_fixes.get("timestamps_ms") or [])})

    base_metrics = _eval_with_real_stars(working_notes, template_path=template_path, keys=keys, bpm=bpm, offset_ms=offset_ms, meter=meter)
    suspected_leaks = detect_unmapped_onsets(
        working_notes,
        music_score,
        keys=keys,
        bpm=bpm,
        offset_ms=offset_ms,
        meter=meter,
        musical_grid=musical_grid,
        max_items=24,
    )

    def _run_edit(source_notes: list, plan: dict) -> dict:
        res = apply_surgical_edits(
            source_notes,
            music_score,
            plan,
            keys=keys,
            bpm=bpm,
            offset_ms=offset_ms,
            meter=meter,
            division=division,
            title=title,
            artist=artist,
            creator=creator,
            version=version,
            audio=audio,
            template_path=template_path,
            bookmarks_extra=merged_bookmarks,
            musical_grid=musical_grid,
            star_tier=star_tier,
            stems=stems,
            sample_rate=int(sample_rate or 22050),
            allow_outro_cliff=allow_outro_cliff,
        )
        res["surgical_report"]["leaks_detected_count"] = len(suspected_leaks)
        if acoustic_fixes.get("creation_notes"):
            combined = list(acoustic_fixes["creation_notes"]) + list(res.get("creation_notes") or [])
            combined.sort(key=lambda x: int(x.get("time_ms", 0) or 0))
            res["creation_notes"] = combined
        return res

    audit_payload = {
        "summary": audit["summary"],
        "fixes": {k: v for k, v in acoustic_fixes.items() if k != "creation_notes"},
        "available": bool(audit.get("available")),
        "first_audible_ms": audit.get("first_audible_ms", 0),
        "last_audible_ms": audit.get("last_audible_ms", 0),
    }

    if client is None:
        plan = build_adaptive_surgical_plan(
            music_score, working_notes, keys=keys, variation_seed=variation_seed, suspected_leaks=suspected_leaks,
        )
        edited = _run_edit(working_notes, plan)
        edited["surgical_report"]["section_passes"] = 0
        edited["surgical_report"]["reverted_windows_count"] = 0
        edited["surgical_report"]["ranked_exemplars_used"] = 0
        ascii_preview = render_key_moments_ascii(edited["notes"], music_score, keys=keys, division=division, max_windows=4, window_bars=2)
        return {
            "edited": edited,
            "plan": plan,
            "ascii_preview": ascii_preview,
            "critic_rounds": [],
            "approved": True,
            "acoustic_audit": audit_payload,
        }

    # Stage 2: Focused Signature Hook Co-Mapper passes (3–4 high-impact windows + automatic echo propagation)
    bar_count_total = max(1, int((music_score.get("song_profile") or {}).get("bar_count") or 8))
    chunks = _select_signature_hooks(music_score, max_bars=10, min_bars=4, max_hooks=4)
    phrase_repeats = detect_phrase_repeats(
        stems, int(sample_rate or 22050),
        bpm=bpm, offset_ms=offset_ms, meter=meter, bar_count=bar_count_total,
    )
    current_notes = list(working_notes)
    all_applied_ops: list[dict] = []
    all_rejected_ops: list[dict] = []
    all_creation_notes: list[dict] = list(acoustic_fixes.get("creation_notes") or [])
    all_edit_ts: list[int] = list(acoustic_fixes.get("timestamps_ms") or [])
    sculpted_windows: list[dict[str, Any]] = []
    previous_motifs: list[dict[str, Any]] = []
    total_leaks_filled = 0
    total_resculpts = 0
    total_echoes = 0
    ranked_exemplars_used = 0
    last_plan: dict[str, Any] = {}

    entry_leaks_all = audit.get("phrase_entry_leaks") or []
    true_sil_all = audit.get("true_silence_notes") or []
    succeeded_chunks = 0
    last_chunk_err: Exception | None = None

    for c_idx, chunk in enumerate(chunks):
        sb, eb = int(chunk["start_bar"]), int(chunk["end_bar"])
        role = str(chunk.get("role") or "verse")
        if callable(progress):
            pct = 86 + int(10 * c_idx / max(1, len(chunks)))
            progress(pct, f"Stage 2 招牌手型重塑 {c_idx + 1}/{len(chunks)} · {chunk['section_id']} ({role})")

        w0 = offset_ms + sb * bar_ms
        w1 = offset_ms + eb * bar_ms
        sec_notes = [n for n in current_notes if w0 - 1.0 <= n.start < w1 - 1.0]
        sec_dur_s = max(0.5, ((eb - sb) * bar_ms) / 1000.0)
        sec_nps = round(len(sec_notes) / sec_dur_s, 2)
        sec_ln_ratio = round(sum(1 for n in sec_notes if n.end > n.start) / max(1, len(sec_notes)), 3) if sec_notes else 0.5

        emap = compute_tick_energy_profile(
            stems, int(sample_rate or 22050),
            bpm=bpm, offset_ms=offset_ms, meter=meter, division=division,
            start_bar=max(0, sb - 1), end_bar=eb,
        )
        pmap = compute_tick_pitch_contour(
            stems, int(sample_rate or 22050),
            bpm=bpm, offset_ms=offset_ms, meter=meter, division=division,
            start_bar=max(0, sb - 1), end_bar=eb,
        )
        markers: dict[tuple[int, int], str] = {}
        sec_entries = []
        for lk in entry_leaks_all:
            if sb <= int(lk["bar"]) < eb:
                step = max(0, min(meter * division - 1, int(round(float(lk["beat"]) * division))))
                markers[(int(lk["bar"]), step)] = f"[PHRASE_ENTRY_LEAK gap={lk['gap_before_s']}s V={lk['voc_energy']}]"
                sec_entries.append(lk)
        sec_sil = []
        for sn in true_sil_all:
            if sb <= int(sn["bar"]) < eb:
                step = max(0, min(meter * division - 1, int(round(float(sn["beat"]) * division))))
                markers[(int(sn["bar"]), step)] = f"[TRUE_SILENCE_NOTE lane={sn['lane']}]"
                sec_sil.append(sn)
        sec_suspected = [lk for lk in suspected_leaks if sb <= int(lk["bar"]) < eb]
        sec_twins = [
            rep for rep in phrase_repeats
            if sb <= int(rep["source_start_bar"]) < eb and int(rep["source_end_bar"]) <= eb + 1
        ]

        section_ascii = render_bars_ascii(
            current_notes,
            keys=keys,
            bpm=bpm,
            offset_ms=offset_ms,
            meter=meter,
            start_bar=max(0, sb - 1),
            end_bar=eb,
            division=division,
            stem_energy_map=emap,
            pitch_contour_map=pmap,
            audit_markers=markers,
            zero_based_beats=True,
        )
        exemplars = retrieve_ranked_exemplars(
            data_root,
            keys=keys,
            bpm=bpm,
            nps=sec_nps,
            ln_ratio=sec_ln_ratio,
            role=role,
            style_hint=director_prompt,
            top_k=2,
        )
        ranked_exemplars_used += len(exemplars)

        sec_payload = {
            "section_id": chunk["section_id"],
            "role": role,
            "start_bar": sb,
            "end_bar": eb,
            "target_keys": keys,
            "bpm": round(float(bpm), 2),
            "offset_ms": round(float(offset_ms), 2),
            "meter": meter,
            "division": division,
            "section_nps": sec_nps,
            "section_ln_ratio": sec_ln_ratio,
            "target_stars": target_stars,
            "user_director_prompt": director_prompt or "",
            "concept_title": concept.get("title", ""),
            "concept_direction": concept.get("overall_direction", ""),
            "previous_section_motifs": previous_motifs[-4:],
            "repeating_twins": sec_twins[:4],
            "phrase_entry_leaks": sec_entries,
            "true_silence_notes": sec_sil,
            "suspected_leaks": sec_suspected,
            "ranked_human_exemplars": exemplars,
            "full_section_ascii": section_ascii,
        }
        try:
            sec_plan = client.chat_json(
                [
                    {"role": "system", "content": _SECTION_COMAPPER_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(sec_payload, ensure_ascii=False)},
                ],
                temperature=0.55,
                max_tokens=4096,
            )
            succeeded_chunks += 1
        except Exception as err:
            last_chunk_err = err
            all_rejected_ops.append({
                "kind": "section_pass",
                "label": f"{chunk['section_id']} ({sb}-{eb})",
                "reason": f"llm_error:{type(err).__name__}",
            })
            continue
        if not isinstance(sec_plan, dict):
            continue
        last_plan = sec_plan
        # Keep only operations belonging to valid bars; apply incrementally on current_notes!
        step_edited = apply_surgical_edits(
            current_notes,
            music_score,
            sec_plan,
            keys=keys,
            bpm=bpm,
            offset_ms=offset_ms,
            meter=meter,
            division=division,
            title=title,
            artist=artist,
            creator=creator,
            version=version,
            audio=audio,
            template_path=template_path,
            bookmarks_extra=merged_bookmarks,
            musical_grid=musical_grid,
            star_tier=star_tier,
            stems=stems,
            sample_rate=int(sample_rate or 22050),
            allow_outro_cliff=allow_outro_cliff,
        )
        sr_step = step_edited["surgical_report"]
        current_notes = step_edited["notes"]
        all_applied_ops.extend(sr_step["applied_ops"])
        all_rejected_ops.extend(sr_step["rejected_ops"])
        all_edit_ts.extend(sr_step["edit_timestamps_ms"])
        all_creation_notes.extend(step_edited["creation_notes"])
        total_leaks_filled += int(sr_step.get("leaks_filled_count") or 0)
        total_resculpts += int(sr_step.get("phrase_resculpts_count") or 0)

        # Track sculpted highlight windows for Stage 3 Before/After review & Chorus 2 memory.
        echo_links: list[dict[str, Any]] = []
        for rs in (sec_plan.get("phrase_resculpts") or [])[:4]:
            if isinstance(rs, dict) and isinstance(rs.get("start_bar"), int) and isinstance(rs.get("end_bar"), int):
                rs_sb, rs_eb = int(rs["start_bar"]), int(rs["end_bar"])
                if any(op["kind"] == "phrase_resculpt" and f"resculpt@{rs_sb}-{rs_eb}" in op["label"] for op in sr_step["applied_ops"]):
                    sculpted_windows.append({
                        "start_bar": rs_sb,
                        "end_bar": rs_eb,
                        "role": role,
                        "design_intent": str(rs.get("design_intent") or "")[:80],
                    })
                    previous_motifs.append({
                        "section_id": chunk["section_id"],
                        "role": role,
                        "start_bar": rs_sb,
                        "end_bar": rs_eb,
                        "intent": str(rs.get("design_intent") or "")[:80],
                    })
                    echo_xform = str(rs.get("echo_transform") or "exact")
                    if echo_xform != "none" and bool(rs.get("lock_v32_echo", True)):
                        for rep in phrase_repeats:
                            ov_s = max(rs_sb, int(rep["source_start_bar"]))
                            ov_e = min(rs_eb, int(rep["source_end_bar"]))
                            if ov_e - ov_s >= 2:
                                shift_bars = ov_s - int(rep["source_start_bar"])
                                tgt_s = int(rep["target_start_bar"]) + shift_bars
                                if tgt_s >= rs_eb or tgt_s + (ov_e - ov_s) <= rs_sb:
                                    echo_links.append({
                                        "source_start_bar": ov_s,
                                        "source_end_bar": ov_e,
                                        "target_start_bar": tgt_s,
                                        "transform": echo_xform if echo_xform in ("exact", "horizontal_mirror", "plane_shift") else "exact",
                                    })
        if echo_links:
            seen_echo: set[tuple[int, int, int]] = set()
            dedup_echo: list[dict[str, Any]] = []
            for lk in echo_links:
                ek = (int(lk["source_start_bar"]), int(lk["source_end_bar"]), int(lk["target_start_bar"]))
                if ek not in seen_echo:
                    seen_echo.add(ek)
                    dedup_echo.append(lk)
            echo_edited = apply_surgical_edits(
                current_notes,
                music_score,
                {"motif_links": dedup_echo[:4]},
                keys=keys,
                bpm=bpm,
                offset_ms=offset_ms,
                meter=meter,
                division=division,
                title=title,
                artist=artist,
                creator=creator,
                version=version,
                audio=audio,
                template_path=template_path,
                bookmarks_extra=merged_bookmarks,
                musical_grid=musical_grid,
                star_tier=star_tier,
                stems=stems,
                sample_rate=int(sample_rate or 22050),
                allow_outro_cliff=allow_outro_cliff,
            )
            current_notes = echo_edited["notes"]
            echo_sr = echo_edited["surgical_report"]
            all_applied_ops.extend(echo_sr["applied_ops"])
            all_rejected_ops.extend(echo_sr["rejected_ops"])
            all_edit_ts.extend(echo_sr["edit_timestamps_ms"])
            total_echoes += int(echo_sr["applied_count"])

    if chunks and succeeded_chunks == 0 and last_chunk_err is not None:
        raise last_chunk_err

    # Safety net: deterministically fill uncovered high-confidence post-gap vocal entries
    # outside (or skipped by) the focused Signature Hook chunks.
    remaining_entries = [
        lk for lk in (audit.get("phrase_entry_leaks") or [])
        if not any(abs(n.start - int(lk["time_ms"])) <= 85 for n in current_notes)
    ]
    if remaining_entries:
        remaining_audit = {
            "available": True,
            "dead_air_notes": [],
            "dead_air_tails": [],
            "seam_dropouts": [],
            "phrase_entry_leaks": remaining_entries,
        }
        current_notes, post_fixes = apply_acoustic_boundary_fixes(
            current_notes,
            remaining_audit,
            keys=keys,
            bpm=bpm,
            offset_ms=offset_ms,
            division=division,
            musical_grid=musical_grid,
            auto_fill_high_conf_entries=True,
        )
        if post_fixes.get("filled_entries", 0) > 0:
            total_leaks_filled += int(post_fixes["filled_entries"])
            all_edit_ts.extend(post_fixes.get("timestamps_ms") or [])
            all_creation_notes.extend(post_fixes.get("creation_notes") or [])

    # Stage 3: Before vs After Visual Critic Loop (monotonically non-regressive!)
    critic_rounds = []
    approved = True
    reverted_windows_count = 0
    for round_idx in range(1, max(0, int(max_rounds)) + 1):
        if not sculpted_windows:
            break
        review_wins = sculpted_windows[:4]
        comparisons = []
        for w in review_wins:
            wsb, web = int(w["start_bar"]), int(w["end_bar"])
            pmap_w = compute_tick_pitch_contour(
                stems, int(sample_rate or 22050),
                bpm=bpm, offset_ms=offset_ms, meter=meter, division=division,
                start_bar=wsb, end_bar=web,
            )
            before_ascii = render_bars_ascii(
                working_notes, keys=keys, bpm=bpm, offset_ms=offset_ms, meter=meter,
                start_bar=wsb, end_bar=web, division=division, pitch_contour_map=pmap_w, zero_based_beats=True,
            )
            after_ascii = render_bars_ascii(
                current_notes, keys=keys, bpm=bpm, offset_ms=offset_ms, meter=meter,
                start_bar=wsb, end_bar=web, division=division, pitch_contour_map=pmap_w, zero_based_beats=True,
            )
            comparisons.append({
                "window_bars": [wsb, web],
                "role": w["role"],
                "design_intent": w["design_intent"],
                "before_v32_ascii": before_ascii,
                "after_agent_ascii": after_ascii,
            })

        cur_metrics = _eval_with_real_stars(current_notes, template_path=template_path, keys=keys, bpm=bpm, offset_ms=offset_ms, meter=meter)
        crit_payload = {
            "round": round_idx,
            "base_metrics": base_metrics,
            "after_metrics": cur_metrics,
            "applied_ops_count": len(all_applied_ops),
            "rejected_ops_count": len(all_rejected_ops),
            "window_comparisons": comparisons,
        }
        review = client.chat_json(
            [
                {"role": "system", "content": _CRITIC_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(crit_payload, ensure_ascii=False)},
            ],
            temperature=0.25,
            max_tokens=1024,
        )
        r_ok = bool(review.get("approved", True))
        verdict = str(review.get("verdict") or "")[:300]
        raw_reverts = review.get("revert_window_bars") if isinstance(review.get("revert_window_bars"), list) else []
        valid_reverts: list[tuple[int, int]] = []
        allowed_pairs = {(int(w["start_bar"]), int(w["end_bar"])) for w in review_wins}
        for pair in raw_reverts:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                try:
                    tpair = (int(pair[0]), int(pair[1]))
                except (TypeError, ValueError):
                    continue
                if tpair in allowed_pairs:
                    valid_reverts.append(tpair)

        # Optional 1-round targeted re-sculpt requested by Critic before reverting.
        revised_now = 0
        raw_revises = review.get("revise_windows") if isinstance(review.get("revise_windows"), list) else []
        if round_idx == 1 and int(max_rounds) >= 2 and raw_revises:
            for req in raw_revises[:2]:
                if not isinstance(req, dict):
                    continue
                wpair = req.get("window_bars")
                if not (isinstance(wpair, (list, tuple)) and len(wpair) == 2):
                    continue
                try:
                    wsb, web = int(wpair[0]), int(wpair[1])
                except (TypeError, ValueError):
                    continue
                if (wsb, web) not in allowed_pairs or (wsb, web) in set(valid_reverts):
                    continue
                fb = str(req.get("feedback") or "")[:300]
                emap_r = compute_tick_energy_profile(
                    stems, int(sample_rate or 22050),
                    bpm=bpm, offset_ms=offset_ms, meter=meter, division=division,
                    start_bar=wsb, end_bar=web,
                )
                pmap_r = compute_tick_pitch_contour(
                    stems, int(sample_rate or 22050),
                    bpm=bpm, offset_ms=offset_ms, meter=meter, division=division,
                    start_bar=wsb, end_bar=web,
                )
                rev_payload = {
                    "section_id": f"revise_{wsb}_{web}",
                    "role": next((w["role"] for w in review_wins if (int(w["start_bar"]), int(w["end_bar"])) == (wsb, web)), "chorus"),
                    "start_bar": wsb,
                    "end_bar": web,
                    "target_keys": keys,
                    "bpm": round(float(bpm), 2),
                    "offset_ms": round(float(offset_ms), 2),
                    "meter": meter,
                    "division": division,
                    "critic_feedback": fb,
                    "full_section_ascii": render_bars_ascii(
                        current_notes, keys=keys, bpm=bpm, offset_ms=offset_ms, meter=meter,
                        start_bar=wsb, end_bar=web, division=division,
                        stem_energy_map=emap_r, pitch_contour_map=pmap_r, zero_based_beats=True,
                    ),
                }
                try:
                    rev_plan = client.chat_json(
                        [
                            {"role": "system", "content": _SECTION_COMAPPER_SYSTEM_PROMPT},
                            {"role": "user", "content": json.dumps(rev_payload, ensure_ascii=False)},
                        ],
                        temperature=0.45,
                        max_tokens=3072,
                    )
                except Exception:
                    continue
                if isinstance(rev_plan, dict):
                    rev_edited = apply_surgical_edits(
                        current_notes, music_score, rev_plan,
                        keys=keys, bpm=bpm, offset_ms=offset_ms, meter=meter, division=division,
                        title=title, artist=artist, creator=creator, version=version, audio=audio,
                        template_path=template_path, bookmarks_extra=merged_bookmarks,
                        musical_grid=musical_grid, star_tier=star_tier, stems=stems,
                        sample_rate=int(sample_rate or 22050), allow_outro_cliff=allow_outro_cliff,
                    )
                    if rev_edited["surgical_report"].get("phrase_resculpts_count", 0) > 0:
                        current_notes = rev_edited["notes"]
                        revised_now += 1
                        all_applied_ops.extend(rev_edited["surgical_report"]["applied_ops"])
                        all_rejected_ops.extend(rev_edited["surgical_report"]["rejected_ops"])

        reverted_now = 0
        if valid_reverts:
            current_notes, reverted_now = _revert_windows(
                current_notes, working_notes, valid_reverts, bar_ms=bar_ms, offset_ms=offset_ms,
            )
            reverted_windows_count += reverted_now
            sculpted_windows = [w for w in sculpted_windows if (int(w["start_bar"]), int(w["end_bar"])) not in set(valid_reverts)]

        after_metrics = _eval_with_real_stars(current_notes, template_path=template_path, keys=keys, bpm=bpm, offset_ms=offset_ms, meter=meter)
        critic_rounds.append({
            "round": round_idx,
            "approved": r_ok,
            "verdict": verdict,
            "issues": [],
            "patches_applied": reverted_now + revised_now,
            "stars_before": cur_metrics.get("stars", 0.0),
            "stars_after": after_metrics.get("stars", 0.0),
        })
        approved = r_ok or (reverted_now == 0 and revised_now == 0)
        if r_ok or (not valid_reverts and revised_now == 0):
            break

    # Final authoritative export + metrics pass over the completed section-edited notes.
    final_bookmarks = sorted({*merged_bookmarks, *all_edit_ts})
    final_edited = apply_surgical_edits(
        current_notes,
        music_score,
        {},
        keys=keys,
        bpm=bpm,
        offset_ms=offset_ms,
        meter=meter,
        division=division,
        title=title,
        artist=artist,
        creator=creator,
        version=version,
        audio=audio,
        template_path=template_path,
        bookmarks_extra=final_bookmarks,
        musical_grid=musical_grid,
        star_tier=star_tier,
        stems=stems,
        sample_rate=int(sample_rate or 22050),
        allow_outro_cliff=allow_outro_cliff,
    )
    # Report retention strictly against the original untouched V32 baseline (or post-Stage-0 base).
    from ..compiler.surgical_editor import _retained_note_ratio
    final_edited["surgical_report"].update({
        "retained_ratio": _retained_note_ratio(working_notes, final_edited["notes"]),
        "base_note_count": len(base_notes),
        "edited_note_count": len(final_edited["notes"]),
        "base_density_bins": density_profile_10(base_notes, dur_ms),
        "edited_density_bins": density_profile_10(final_edited["notes"], dur_ms),
        "applied_ops": all_applied_ops,
        "rejected_ops": all_rejected_ops,
        "edit_timestamps_ms": sorted(set(all_edit_ts)),
        "applied_count": len(all_applied_ops),
        "rejected_count": len(all_rejected_ops),
        "leaks_filled_count": total_leaks_filled,
        "leaks_detected_count": len(suspected_leaks),
        "phrase_resculpts_count": total_resculpts,
        "echo_links_applied": total_echoes,
        "section_passes": len(chunks),
        "reverted_windows_count": reverted_windows_count,
        "ranked_exemplars_used": ranked_exemplars_used,
    })
    all_creation_notes.sort(key=lambda x: int(x.get("time_ms", 0) or 0))
    final_edited["creation_notes"] = all_creation_notes

    highlight_bars = sorted({int(w["start_bar"]) for w in sculpted_windows[:4]})
    ascii_preview = render_key_moments_ascii(
        final_edited["notes"], music_score, keys=keys, division=division,
        max_windows=4, window_bars=2, highlight_bars=highlight_bars,
    )
    return {
        "edited": final_edited,
        "plan": last_plan,
        "ascii_preview": ascii_preview,
        "critic_rounds": critic_rounds,
        "approved": approved,
        "acoustic_audit": audit_payload,
    }
