from pathlib import Path

import pytest

from manialab.domain import Note, export_osu
from manialab.v32_difficulty import measure_osu_chart


ROOT = Path(__file__).parents[1]


def _chart():
    return export_osu(
        [
            Note(0, 250, 0, id="ln-1"),
            Note(250, 250, 1, id="tap"),
            Note(500, 1000, 2, id="ln-2"),
        ],
        6,
        ROOT / "vendor" / "mapperatorinator" / "template.osu",
        bpm=120,
        grid_division=4,
    )


def test_measure_osu_chart_uses_local_mania_star_rating_and_actual_ln_ratio():
    measured = measure_osu_chart(_chart())

    assert measured["stars"] > 0
    assert measured["ln_ratio"] == pytest.approx(2 / 3)
    assert measured["objects"] == 3
    assert measured["holds"] == 2


@pytest.mark.parametrize("osu_text", ["", "not an osu chart"])
def test_measure_osu_chart_rejects_empty_or_malformed_input(osu_text):
    with pytest.raises((ValueError, RuntimeError)):
        measure_osu_chart(osu_text)
