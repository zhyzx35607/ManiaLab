"""Stage 1 LLM Director Analyst: full-song musical understanding & concept."""
from __future__ import annotations

import json
from typing import Any


_SYSTEM_PROMPT = """你是 ManiaLab 3.0 的**华语歌曲专属**主谱师导演（服务 osu!mania 6–10K，有且只有中文歌：华语抒情、流行 R&B、国风古风、摇滚、电子/说唱快歌等）。
你的职责是在真正动笔编舞前，先读懂这首中文歌**完整逐小节的 5 轨语义乐谱**（人声、鼓 kick/snare/cymbal、钢琴、吉他、其他；bass 仅作低频drop/副歌能量提示，严禁把 bass 当作采音主角）。
华语歌曲的核心规律：
- 多数华语抒情/流行基础 BPM ≤ 85（或倍频 120–170），**人声字句、呼吸气口与副歌情绪递进是灵魂**。
- 节奏主体落在 `1/4`，少数转音/琶音/填拍落在 `1/8` 或 `1/3` / `1/6` / `1/12`（切勿设计 `1/9` 等非自然拍位）。
- 音符写成米还是长条（LN）应跟随音乐延音与气口本身，避免机械一刀切。

【反模板铁律】
- 禁止套用固定套路清单或千篇一律的“主歌/副歌公式”。
- 每一首中文歌的速度感、配器主次、人声呼吸、段落转折都独一无二。你必须针对**眼前这首歌**的数据，自由构思属于它的编排意图与有记忆点的小设计。
- 如果用户要求了不同版本（take_index > 1）并附带了 prior_concepts，必须主动采取明显不同的音乐切入点与织体构思。

请只返回一个合法 JSON 对象，字段如下：
{
  "title": "本版构思标题（简短中文）",
  "overall_direction": "整曲核心表达与能量起伏策略（中文）",
  "take_angle": "本版区别于其他抽卡版本的创意切角",
  "target_ln_feel": "对长短条比例与放手呼吸的整体意图",
  "division": 4,
  "motif_strategy": "重复段落之间是完全复用、镜像、换平面还是递进升级",
  "section_briefs": [
    {
      "section_id": "S1",
      "role": "intro/verse/pre_chorus/chorus/bridge/outro",
      "intent": "该段落的情绪与采音策略",
      "lead_actors": ["vocals", "drums_kick"],
      "micro_idea": "针对该段音乐特征自由构思的小设计（无固定套路）"
    }
  ],
  "creative_highlights": [
    "2–4 条最有记忆点的全曲编排亮点"
  ]
}"""


def build_bar_level_summary(music_score: dict) -> dict:
    """Summarize full-song bar-level semantics without dropping structural info."""
    bars_compact = []
    for bar in music_score.get("bars") or []:
        events = bar.get("beat_events") or []
        counts: dict[str, int] = {}
        for ev in events:
            actor = str(ev.get("actor") or "")
            if actor and actor != "bass":
                counts[actor] = counts.get(actor, 0) + 1
        bars_compact.append({
            "bar": int(bar.get("bar_index", 0)),
            "start_ms": int(round(float(bar.get("start_ms", 0.0)))),
            "energy": round(float(bar.get("energy", 0.0)), 3),
            "dominant_actor": str(bar.get("dominant_actor") or "other"),
            "bass_drop_cue": bool(bar.get("bass_drop_cue", False)),
            "event_counts": counts,
        })
    return {
        "song_profile": music_score.get("song_profile") or {},
        "drum_summary": music_score.get("drum_summary") or {},
        "sections": music_score.get("sections") or [],
        "repeat_groups": music_score.get("repeat_groups") or [],
        "vocal_phrases": [
            {
                "start_ms": int(round(float(p.get("start_ms", 0)))),
                "end_ms": int(round(float(p.get("end_ms", 0)))),
                "breath_gap_after_ms": int(round(float(p.get("breath_gap_after_ms", 0) or 0))),
            }
            for p in (music_score.get("vocal_phrases") or [])[:48]
        ],
        "bars": bars_compact,
    }


def _normalize_concept(raw: dict, music_score: dict, *, take_index: int) -> dict:
    div = raw.get("division", 4)
    if div not in (3, 4, 6, 8, 12, 16):
        div = 4
    briefs_in = raw.get("section_briefs") if isinstance(raw.get("section_briefs"), list) else []
    briefs = []
    for item in briefs_in:
        if not isinstance(item, dict):
            continue
        actors = [
            str(a).strip() for a in (item.get("lead_actors") or [])
            if isinstance(a, str) and str(a).strip() != "bass"
        ]
        briefs.append({
            "section_id": str(item.get("section_id") or ""),
            "role": str(item.get("role") or "verse"),
            "intent": str(item.get("intent") or "")[:300],
            "lead_actors": actors[:4],
            "micro_idea": str(item.get("micro_idea") or "")[:300],
        })
    highlights = [
        str(x)[:200] for x in (raw.get("creative_highlights") or [])
        if isinstance(x, str) and x.strip()
    ][:6]
    if not briefs:
        for sec in music_score.get("sections") or []:
            briefs.append({
                "section_id": str(sec.get("section_id") or ""),
                "role": str(sec.get("role") or "verse"),
                "intent": "",
                "lead_actors": [],
                "micro_idea": "",
            })
    return {
        "title": str(raw.get("title") or f"Take {take_index} 编排构思")[:120],
        "overall_direction": str(raw.get("overall_direction") or "")[:600],
        "take_angle": str(raw.get("take_angle") or f"Take {take_index}")[:300],
        "target_ln_feel": str(raw.get("target_ln_feel") or "")[:300],
        "division": int(div),
        "motif_strategy": str(raw.get("motif_strategy") or "")[:300],
        "section_briefs": briefs,
        "creative_highlights": highlights,
    }


def analyze_song_concept(
    music_score: dict,
    *,
    client: Any,
    keys: int = 7,
    style_preset: str = "ai_auto",
    target_stars: float | None = None,
    director_prompt: str = "",
    take_index: int = 1,
    prior_concepts: list[dict] | tuple[dict, ...] = (),
) -> dict:
    """Run Stage 1 LLM song analysis and return a normalized concept dict."""
    summary = build_bar_level_summary(music_score)
    user_payload = {
        "target_keys": keys,
        "style_preset": style_preset,
        "target_stars": target_stars,
        "user_director_prompt": director_prompt or "无额外限定，由你自由发挥",
        "take_index": take_index,
        "prior_concepts": [
            {
                "title": c.get("title", ""),
                "take_angle": c.get("take_angle", ""),
                "overall_direction": c.get("overall_direction", ""),
            }
            for c in prior_concepts
        ],
        "music_score_summary": summary,
    }
    raw = client.chat_json(
        [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        temperature=0.85 if take_index > 1 else 0.7,
        max_tokens=3072,
    )
    return _normalize_concept(raw, music_score, take_index=take_index)
