"""Pinned Mapperatorinator V32 revision constants and fixed-timing verification."""
from __future__ import annotations

SOURCE_COMMIT = "98c71eafdc13cd30968ea4523009f36d0d2e4d59"
MODEL_REVISION = "74f22583400d259bf424819e11027c17933efe54"


def verify_fixed_timing(content, tempo):
    """Check serialized red line and object times, including raw hitobject rows."""
    from .domain import parse_osu
    from .timing import grid_report

    parsed = parse_osu(content)
    red = [
        line.split(",") for line in parsed["timing"]
        if line.strip() and not line.startswith("//")
        and float(line.split(",")[1]) > 0
    ]
    if (
        len(red) != 1
        or abs(float(red[0][0]) - tempo["offset"]) > .001
        or abs(float(red[0][1]) - 60000 / tempo["bpm"]) > .00001
        or len(red[0]) < 3
        or red[0][2].strip() != str(tempo.get("meter", 4))
    ):
        raise ValueError("原模型输出的红线与确认的 BPM、Offset 或每小节拍数不一致，请重新生成")
    report = grid_report(
        parsed["notes"],
        dict(
            bpm=60000 / float(red[0][1]),
            offset=float(red[0][0]),
            division=tempo.get("division", 4),
        ),
    )
    if report["off_grid"]:
        raise ValueError("原模型输出未通过完整落线检查，请重新生成；原始结果保留在模型运行目录")
    return report
