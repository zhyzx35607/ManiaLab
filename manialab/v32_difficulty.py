"""Fast local osu!mania difficulty and LN-ratio measurements."""
from __future__ import annotations

import math

from .domain import parse_osu


def measure_osu_chart(osu_text: str) -> dict[str, float | int]:
    """Measure a chart with rosu-pp without network access or external tools."""
    if not isinstance(osu_text, str) or not osu_text.strip():
        raise ValueError("星级校准需要非空 .osu 文本")
    try:
        import rosu_pp_py as rosu
    except ImportError as error:
        raise RuntimeError("缺少本地 rosu-pp-py，无法进行 V32 星级校准") from error

    parsed = parse_osu(osu_text)
    notes = parsed["notes"]
    if not notes:
        raise ValueError("空谱面不能进行星级校准")
    beatmap = rosu.Beatmap(content=osu_text)
    if beatmap.mode != rosu.GameMode.Mania:
        raise ValueError("V32 星级校准只支持 osu!mania 谱面")
    if beatmap.is_suspicious():
        raise ValueError("谱面结构异常，已跳过 V32 星级校准")
    stars = float(rosu.Difficulty().calculate(beatmap).stars)
    if not math.isfinite(stars) or stars < 0:
        raise ValueError("rosu-pp 返回了无效星级")
    holds = sum(note.hold for note in notes)
    return {
        "stars": round(stars, 4),
        "ln_ratio": round(holds / len(notes), 6),
        "objects": len(notes),
        "holds": holds,
    }
