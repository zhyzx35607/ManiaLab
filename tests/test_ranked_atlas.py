"""Tests for Ticket #21 strictly read-only local Ranked Pattern Atlas RAG."""
from __future__ import annotations

from pathlib import Path

from manialab.ranked_atlas import (
    ATLAS_FILENAME,
    atlas_status,
    build_ranked_atlas,
    retrieve_ranked_exemplars,
)
from manialab.server import create_app


def _write_osu(
    path: Path,
    *,
    keys: int,
    set_id: int,
    title: str,
    creator: str,
    bpm: float = 120.0,
    bars: int = 16,
    ln_ratio: float = 0.6,
) -> str:
    beat_ms = 60000.0 / bpm
    bar_ms = beat_ms * 4.0
    lines = [
        "osu file format v14",
        "",
        "[General]",
        "AudioFilename: audio.mp3",
        "Mode: 3",
        "",
        "[Metadata]",
        f"Title: {title}",
        f"TitleUnicode: {title}",
        "Artist: TestArtist",
        "ArtistUnicode: 测试歌手",
        f"Creator: {creator}",
        f"Version: {keys}K Ranked",
        f"BeatmapSetID: {set_id}",
        "",
        "[Difficulty]",
        f"CircleSize: {keys}",
        "",
        "[TimingPoints]",
        f"0,{beat_ms},4,2,0,100,1,0",
        "",
        "[HitObjects]",
    ]
    # Construct symmetrical/progressive balanced patterns with release-on-press LNs.
    for b in range(bars):
        for s in range(4):
            t = int(round(b * bar_ms + s * beat_ms))
            # Asymmetric interlocking pair + progressive shift (avoid palindromic Christmas tree)
            l1 = (b + s) % (keys // 2)
            l2 = (keys - 1) - ((b + s + 1) % (keys // 2))
            x1 = int(round((l1 + 0.5) * 512 / keys))
            x2 = int(round((l2 + 0.5) * 512 / keys))
            if (b + s) % 5 < int(ln_ratio * 5):
                e = int(round(t + beat_ms))
                lines.append(f"{x1},192,{t},128,0,{e}:0:0:0:0:")
                lines.append(f"{x2},192,{t},128,0,{e}:0:0:0:0:")
            else:
                lines.append(f"{x1},192,{t},1,0,0:0:0:0:")
                lines.append(f"{x2},192,{t},1,0,0:0:0:0:")
    content = "\n".join(lines) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return content


def test_build_atlas_read_only_excludes_draft_and_ai_maps(tmp_path):
    songs = tmp_path / "Songs"
    c1 = _write_osu(songs / "s1" / "m7a.osu", keys=7, set_id=10001, title="晴天", creator="MapperA", bpm=120.0)
    c2 = _write_osu(songs / "s2" / "m7b.osu", keys=7, set_id=10002, title="夜曲", creator="MapperB", bpm=96.0)
    _write_osu(songs / "s3" / "m10.osu", keys=10, set_id=20001, title="星河", creator="MapperC", bpm=132.0)
    _write_osu(songs / "draft" / "d.osu", keys=7, set_id=-1, title="Draft", creator="MapperD")
    _write_osu(songs / "ai" / "a.osu", keys=7, set_id=30001, title="AI", creator="ManiaLab")

    data_root = tmp_path / "data"
    assert retrieve_ranked_exemplars(data_root, keys=7, bpm=120.0) == []

    summary = build_ranked_atlas(songs, data_root / ATLAS_FILENAME, min_notes=50)
    assert summary["exists"] is True
    assert summary["maps_indexed"] == 3
    assert summary["by_keys"].get("7", 0) >= 2
    assert summary["by_keys"].get("10", 0) >= 1

    # Strictly read-only: source files untouched.
    assert (songs / "s1" / "m7a.osu").read_text(encoding="utf-8") == c1
    assert (songs / "s2" / "m7b.osu").read_text(encoding="utf-8") == c2

    # Keyset match + beatmapset diversity (never 2 from same set when 2 sets exist).
    exs = retrieve_ranked_exemplars(data_root, keys=7, bpm=118.0, nps=4.0, ln_ratio=0.6, role="chorus", top_k=2)
    assert len(exs) == 2
    titles = {e["title"] for e in exs}
    assert titles == {"晴天", "夜曲"}
    assert all("ManiaLab" not in e["creator"] for e in exs)
    assert all(e["ascii"] for e in exs)

    st = atlas_status(data_root)
    assert st["exists"] is True
    assert st["maps_indexed"] == 3


def test_settings_ranked_atlas_build_route(tmp_path):
    songs = tmp_path / "Songs"
    _write_osu(songs / "s1" / "m7.osu", keys=7, set_id=12345, title="七里香", creator="HumanMapper", bpm=110.0, bars=60)

    app = create_app(Path(__file__).resolve().parents[1], tmp_path / "data")
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}

    s0 = client.get("/api/settings").get_json()
    assert s0["ranked_atlas"]["exists"] is False

    bad = client.post("/api/settings/ranked-atlas/build", json={"songs_dir": str(tmp_path / "missing")}, headers=headers)
    assert bad.status_code == 400

    ok = client.post("/api/settings/ranked-atlas/build", json={"songs_dir": str(songs)}, headers=headers)
    assert ok.status_code == 200
    body = ok.get_json()
    assert body["ok"] is True
    assert body["ranked_atlas"]["maps_indexed"] == 1

    s1 = client.get("/api/settings").get_json()
    assert s1["ranked_atlas"]["exists"] is True
    assert s1["ranked_atlas"]["excerpt_count"] >= 1
    app.extensions["task_service"].shutdown()


def test_ranked_atlas_tags_sculpted_hybrid_and_fan_release():
    from manialab.ranked_atlas import _score_and_tag_window

    bar_ms = 2000.0
    # 4 bars with 3K hybrid rice+LN chords and a 3-LN fan release (200, 350, 500ms)
    win = []
    for b in range(4):
        t0 = int(b * bar_ms)
        win.extend([
            (t0, 0, t0 + 250),
            (t0, 2, t0 + 400),
            (t0, 4, t0 + 550),
            (t0, 3, t0),
            (t0 + 1000, 1, t0 + 1000),
            (t0 + 1000, 5, t0 + 1300),
        ])
    scored = _score_and_tag_window(win, keys=7, bpm=120.0, bar_ms=bar_ms, meter=4)
    assert scored is not None
    _score, tags, _nps, _lnr = scored
    assert "hybrid_chord" in tags
    assert "fan_release" in tags
    assert "breath_contrast" in tags
