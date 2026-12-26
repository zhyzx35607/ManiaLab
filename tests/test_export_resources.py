import io
import hashlib
from pathlib import Path
import re
from urllib.parse import unquote
import zipfile

from manialab.domain import Note, parse_osu
from manialab.export_routes import _export_names
from manialab.server import create_app


ROOT = Path(__file__).resolve().parents[1]
_STAMP_RE = re.compile(r"\d{8}-\d{6}")


def _disposition_filename(header: str) -> str:
    match = re.search(r"filename\*\s*=\s*UTF-8''([^;\r\n]+)", header, re.I)
    if match:
        return unquote(match.group(1).strip().strip('"'))
    match = re.search(r'filename\s*=\s*"([^"]+)"', header, re.I)
    if match:
        return match.group(1)
    match = re.search(r"filename\s*=\s*([^;\r\n]+)", header, re.I)
    assert match, f"missing filename in Content-Disposition: {header}"
    return match.group(1).strip()


def export_project(tmp_path):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    imported = client.post("/api/import", data={
        "files": (io.BytesIO(b"synthetic audio"), "song.wav"),
    }, headers=headers)
    assert imported.status_code == 200, imported.json
    project_id = imported.json["id"]
    projects = app.extensions["projects"]
    state = projects.load(project_id)
    state["variants"] = [{
        "mode": "audio",
        "timing_revision": 3,
        "settings": {"keys": 6, "seed": 1},
        "notes": [Note(1000, 1500, 1).data()],
        "bpm": 120,
        "offset": 0,
        "division": 4,
        "meter": 4,
        "source_audio_sha256": hashlib.sha256(b"synthetic audio").hexdigest(),
    }]
    state["active"] = 0
    projects.save(state)
    return app, client, f"/api/projects/{project_id}/export/osz"


def test_osz_export_uses_temporary_file_and_closes_after_response(tmp_path, monkeypatch):
    from manialab import export_routes

    app, client, path = export_project(tmp_path)
    real_temporary_file = export_routes.tempfile.TemporaryFile
    files = []

    def tracked_temporary_file(*args, **kwargs):
        file = real_temporary_file(*args, **kwargs)
        files.append(file)
        return file

    monkeypatch.setattr(export_routes.tempfile, "TemporaryFile", tracked_temporary_file)
    try:
        response = client.get(path, buffered=False)
        assert response.status_code == 200
        assert len(files) == 1
        assert not files[0].closed

        payload = b"".join(response.response)
        response.close()

        assert files[0].closed
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            assert archive.testzip() is None
            chart_name = next(name for name in archive.namelist() if name.endswith(".osu"))
            assert len(archive.namelist()) == 2
            assert archive.read("song.wav") == b"synthetic audio"
            assert b"128,192,1000,128,0,1500:0:0:0:0:" in archive.read(chart_name) or b"128,192,1000,128,0,1500:0:0:0:" in archive.read(chart_name)
    finally:
        app.extensions["executor"].shutdown()


def test_osz_export_closes_temporary_file_when_archive_build_fails(tmp_path, monkeypatch):
    from manialab import export_routes

    app, client, path = export_project(tmp_path)
    real_temporary_file = export_routes.tempfile.TemporaryFile
    real_writestr = export_routes.zipfile.ZipFile.writestr
    files = []

    def tracked_temporary_file(*args, **kwargs):
        file = real_temporary_file(*args, **kwargs)
        files.append(file)
        return file

    def fail_after_write(archive, *args, **kwargs):
        real_writestr(archive, *args, **kwargs)
        raise OSError("synthetic archive failure")

    monkeypatch.setattr(export_routes.tempfile, "TemporaryFile", tracked_temporary_file)
    monkeypatch.setattr(export_routes.zipfile.ZipFile, "writestr", fail_after_write)
    try:
        response = client.get(path)
        assert response.status_code == 500
        assert len(files) == 1
        assert files[0].closed
    finally:
        app.extensions["executor"].shutdown()


def _timestamped_variant(candidate_id, keys=7, seed=1, *, audio_sha256):
    return {
        "candidate_id": candidate_id,
        "mode": "audio",
        "timing_revision": 3,
        "settings": {"keys": keys, "seed": seed},
        "notes": [Note(1000, 1500, 1).data()],
        "bpm": 120,
        "offset": 0,
        "division": 4,
        "meter": 4,
        "source_audio_sha256": audio_sha256,
    }


def test_single_osu_and_osz_exports_include_matching_timestamp(tmp_path):
    app, client, path = export_project(tmp_path)
    try:
        osz_resp = client.get(path)
        assert osz_resp.status_code == 200
        osz_name = _disposition_filename(osz_resp.headers["Content-Disposition"])
        osz_match = _STAMP_RE.search(osz_name)
        assert osz_match, f"expected timestamp in {osz_name}"
        stamp = osz_match.group(0)
        with zipfile.ZipFile(io.BytesIO(osz_resp.data)) as archive:
            chart_name = next(name for name in archive.namelist() if name.endswith(".osu"))
            assert stamp in chart_name
            parsed = parse_osu(archive.read(chart_name).decode("utf-8"))
            assert parsed["metadata"]["Title"].endswith(stamp)
            assert parsed["metadata"]["TitleUnicode"].endswith(stamp)

        osu_path = path.removesuffix("/osz") + "/osu"
        osu_resp = client.get(osu_path)
        assert osu_resp.status_code == 200
        osu_name = _disposition_filename(osu_resp.headers["Content-Disposition"])
        osu_match = _STAMP_RE.search(osu_name)
        assert osu_match, f"expected timestamp in {osu_name}"
        osu_stamp = osu_match.group(0)
        parsed_osu = parse_osu(osu_resp.data.decode("utf-8"))
        assert parsed_osu["metadata"]["Title"].endswith(osu_stamp)
        assert parsed_osu["metadata"]["TitleUnicode"].endswith(osu_stamp)
    finally:
        app.extensions["executor"].shutdown()


def test_export_names_preserves_timestamp_for_long_titles():
    stamp = "20261226-141530"
    long_title = "VeryLongSongTitleWithoutSpaces_" * 4 + f" {stamp}"
    song, chart = _export_names(
        f"[Metadata]\nTitle:{long_title}\nArtist:Tester\nCreator:ManiaLab\nVersion:7K\n"
    )
    assert song.endswith(f"{stamp} (ManiaLab)")
    assert chart.endswith(f"{stamp} (ManiaLab) [7K].osu")


def test_multi_candidate_osz_stamps_all_charts_consistently(tmp_path):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    try:
        imported = client.post("/api/import", data={
            "files": (io.BytesIO(b"synthetic audio"), "song.wav"),
        }, headers=headers)
        assert imported.status_code == 200
        project_id = imported.json["id"]
        sha = hashlib.sha256(b"synthetic audio").hexdigest()
        projects = app.extensions["projects"]
        state = projects.load(project_id)
        cid1, cid2 = "a" * 32, "b" * 32
        state["title"] = "樱花草"
        state["track_metadata"] = {"Title": "Ying Hua Cao", "TitleUnicode": "樱花草"}
        state["variants"] = [
            _timestamped_variant(cid1, keys=6, seed=1, audio_sha256=sha),
            _timestamped_variant(cid2, keys=7, seed=2, audio_sha256=sha),
        ]
        state["active"] = 0
        projects.save(state)

        resp = client.get(f"/api/projects/{project_id}/export/osz?candidate_ids={cid1},{cid2}")
        assert resp.status_code == 200
        download_name = _disposition_filename(resp.headers["Content-Disposition"])
        match = _STAMP_RE.search(download_name)
        assert match, f"expected timestamp in {download_name}"
        stamp = match.group(0)
        with zipfile.ZipFile(io.BytesIO(resp.data)) as archive:
            charts = [name for name in archive.namelist() if name.endswith(".osu")]
            assert len(charts) == 2
            for chart_name in charts:
                assert stamp in chart_name
                parsed = parse_osu(archive.read(chart_name).decode("utf-8"))
                assert parsed["metadata"]["Title"].endswith(stamp)
                assert parsed["metadata"]["TitleUnicode"].endswith(stamp)
                assert parsed["metadata"]["TitleUnicode"].startswith("樱花草 ")
    finally:
        app.extensions["executor"].shutdown()


def test_batch_export_osz_and_pack_include_timestamps(tmp_path):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {"X-ManiaLab-Token": app.config["TOKEN"]}
    try:
        imported = client.post("/api/import", data={
            "files": (io.BytesIO(b"synthetic batch audio"), "batch_song.wav"),
        }, headers=headers)
        assert imported.status_code == 200
        project_id = imported.json["id"]
        sha = hashlib.sha256(b"synthetic batch audio").hexdigest()
        cid = "c" * 32
        projects = app.extensions["projects"]
        state = projects.load(project_id)
        state["title"] = "测试曲目"
        state["variants"] = [_timestamped_variant(cid, keys=7, seed=1, audio_sha256=sha)]
        state["active"] = 0
        projects.save(state)

        body = {"items": [{"project": project_id, "candidate_ids": [cid]}]}
        zip_resp = client.post("/api/batch/export-osz", headers=headers, json=body)
        assert zip_resp.status_code == 200
        zip_name = _disposition_filename(zip_resp.headers["Content-Disposition"])
        zip_match = _STAMP_RE.search(zip_name)
        assert zip_match, f"expected timestamp in {zip_name}"
        zip_stamp = zip_match.group(0)
        with zipfile.ZipFile(io.BytesIO(zip_resp.data)) as outer:
            inner_name = next(name for name in outer.namelist() if name.endswith(".osz"))
            assert zip_stamp in inner_name
            with zipfile.ZipFile(io.BytesIO(outer.read(inner_name))) as inner:
                chart_name = next(name for name in inner.namelist() if name.endswith(".osu"))
                assert zip_stamp in chart_name
                parsed = parse_osu(inner.read(chart_name).decode("utf-8"))
                assert parsed["metadata"]["Title"].endswith(zip_stamp)
                assert parsed["metadata"]["TitleUnicode"].endswith(zip_stamp)

        pack_resp = client.post("/api/batch/export-pack", headers=headers, json=body)
        assert pack_resp.status_code == 200
        pack_name = _disposition_filename(pack_resp.headers["Content-Disposition"])
        pack_match = _STAMP_RE.search(pack_name)
        assert pack_match, f"expected timestamp in {pack_name}"
        pack_stamp = pack_match.group(0)
        with zipfile.ZipFile(io.BytesIO(pack_resp.data)) as pack_zip:
            chart_name = next(name for name in pack_zip.namelist() if name.endswith(".osu"))
            assert pack_stamp in chart_name
            parsed = parse_osu(pack_zip.read(chart_name).decode("utf-8"))
            assert parsed["metadata"]["Title"].endswith(pack_stamp)
            assert parsed["metadata"]["TitleUnicode"].endswith(pack_stamp)
    finally:
        app.extensions["task_service"].shutdown()
