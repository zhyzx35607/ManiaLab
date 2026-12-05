"""Curated Mapperatorinator V32 master-mapper style presets (7K & 10K)."""
from __future__ import annotations

from copy import deepcopy


DEFAULT_MAPPER_STYLE = "auto"

V32_MAPPER_STYLES: dict[str, dict] = {
    "auto": {
        "id": "auto",
        "mapper_id": None,
        "name": "默认平衡",
        "short_tag": "",
        "label": "默认平衡 · 随歌自由发挥",
        "badge": "通用",
        "recommended_cfg": None,
        "typical_ln": "跟随上方 LN 比例",
        "summary": "不锁定特定谱师，由 V32 旗舰底座按歌曲本身配器与你选的预设/LN 比例自由发挥。",
        "best_for": "各类曲风通用对照",
        "caution": "",
    },
    "mochineko": {
        "id": "mochineko",
        "mapper_id": 3793196,
        "name": "Mochineko",
        "short_tag": "Mochineko",
        "label": "Mochineko · 经典公式 Ranked（推荐）",
        "badge": "推荐 · 公式感",
        "recommended_cfg": 1.6,
        "typical_ln": "偏清爽 ~30%",
        "summary": "V32 收录 409 张的顶级 Ranked 谱师。采音极准、单双押利落干净、1↔7 轨交替大锚点长条，最贴近正统公式写法。",
        "best_for": "7K 公式打底 / 抒情流行 / 古风",
        "caution": "",
    },
    "syrion": {
        "id": "syrion",
        "mapper_id": 15380643,
        "name": "Syrion-",
        "short_tag": "Syrion",
        "label": "Syrion- · 进阶放手协调",
        "badge": "进阶 · 放手面",
        "recommended_cfg": 1.6,
        "typical_ln": "高比例 ~75–80%",
        "summary": "V32 收录 144 张的纯正放手协调大神（零反键）。难度与密度明显抬升，对称骨架与同拍齐放丰富，耐玩度高。",
        "best_for": "7K / 10K 进阶放手协调谱",
        "caution": "",
    },
    "irone_osu": {
        "id": "irone_osu",
        "mapper_id": 10678230,
        "name": "Irone OSU",
        "short_tag": "IroneOSU",
        "label": "Irone OSU · 7K/10K 双修平衡",
        "badge": "7K / 10K 双修",
        "recommended_cfg": 1.6,
        "typical_ln": "中高 ~50–64%",
        "summary": "V32 收录 286 张的 7K/10K 双修 Ranked 谱师。中高比例长条，原生 10K 下的左右对称放手编排尤为自然。",
        "best_for": "7K/10K 平衡混合 · 尝试原生 10K",
        "caution": "采音诠释相对自由，建议导入后重点复核人声细节。",
    },
    "carpihat": {
        "id": "carpihat",
        "mapper_id": 10085090,
        "name": "Carpihat",
        "short_tag": "Carpihat",
        "label": "Carpihat · 极致均衡齐放 LN",
        "badge": "高 LN · 极低纵连",
        "recommended_cfg": 1.6,
        "typical_ln": "超高 ~85%",
        "summary": "V32 收录 183 张的放手协调谱师。超高 LN 占比、极低纵连、近 50/50 极致左右手均衡，偏整拍双三押交替接力。",
        "best_for": "高比例齐放面条 / 均衡协调练习",
        "caution": "采音诠释相对自由，适合偏好密集整拍齐放的谱面。",
    },
}


def list_v32_mapper_styles() -> list[dict]:
    """Return ordered curated mapper style metadata for API/UI consumption."""
    return [deepcopy(spec) for spec in V32_MAPPER_STYLES.values()]


def resolve_v32_mapper_style(
    mapper_style: str | None = None,
    mapper_id: int | None = None,
) -> dict:
    """Validate and resolve a curated mapper_style or explicit osu! mapper_id."""
    if mapper_style is None or mapper_style == "":
        style_key = DEFAULT_MAPPER_STYLE
    else:
        if not isinstance(mapper_style, str):
            raise ValueError("mapper_style 必须为字符串")
        style_key = mapper_style.strip().lower()
        if style_key not in V32_MAPPER_STYLES:
            allowed = ", ".join(V32_MAPPER_STYLES)
            raise ValueError(f"不支持的谱师风格：{mapper_style}（可选：{allowed}）")

    resolved_id = V32_MAPPER_STYLES[style_key]["mapper_id"]
    if mapper_id is not None:
        if isinstance(mapper_id, bool) or not isinstance(mapper_id, int) or not 1 <= mapper_id <= 2_000_000_000:
            raise ValueError("mapper_id 必须为正整数 osu! 用户 ID")
        resolved_id = int(mapper_id)
        matched = next(
            (key for key, item in V32_MAPPER_STYLES.items() if item["mapper_id"] == resolved_id),
            None,
        )
        if matched is not None:
            style_key = matched
        elif style_key == DEFAULT_MAPPER_STYLE:
            return {
                "mapper_style": "custom",
                "mapper_id": resolved_id,
                "name": f"Mapper #{resolved_id}",
                "short_tag": f"m{resolved_id}",
                "recommended_cfg": 1.6,
                "summary": f"自定义 osu! 谱师 ID（{resolved_id}）。",
            }

    spec = V32_MAPPER_STYLES[style_key]
    return {
        "mapper_style": style_key,
        "mapper_id": resolved_id,
        "name": spec["name"],
        "short_tag": spec["short_tag"],
        "recommended_cfg": spec["recommended_cfg"],
        "summary": spec["summary"],
    }
