"""Uploads must preserve source identity and leave export references usable."""
import io
import logging
import posixpath
from pathlib import Path
import struct
import threading
import time
import zipfile

import numpy as np
import pytest
from scipy.io import wavfile

from manialab import server
from manialab import project_routes, storage
from manialab.domain import Note, export_osu, parse_osu
from manialab.storage import MAX_IMPORT_BYTES, MAX_IMPORT_ENTRIES, extract_osz


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / 'vendor/mapperatorinator/template.osu'


def package(entries):
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w') as archive:
        for name, content in entries:
            archive.writestr(name, content)
    data.seek(0)
    return data


def test_archive_entry_limit_is_checked_before_zipfile_materializes_entries(
    tmp_path, monkeypatch
):
    uploaded = package([
        ('first.wav', b'first'),
        ('second.wav', b'second'),
        ('third.wav', b'third'),
    ])

    def unexpected_zipfile(*args, **kwargs):
        raise AssertionError('ZipFile should not parse an over-limit central directory')

    monkeypatch.setattr(storage.zipfile, 'ZipFile', unexpected_zipfile)

    with pytest.raises(ValueError, match='文件数量'):
        extract_osz(uploaded, tmp_path, max_entries=2)

    assert uploaded.tell() == 0
    assert list(tmp_path.iterdir()) == []


def test_archive_central_directory_size_is_checked_before_zipfile_reads_it(
    tmp_path, monkeypatch
):
    uploaded = package([('song.osu', b'chart')])
    archive_bytes = bytearray(uploaded.getvalue())
    endrec_offset = archive_bytes.rfind(zipfile.stringEndArchive)
    assert endrec_offset >= 0
    endrec = list(struct.unpack_from(zipfile.structEndArchive, archive_bytes, endrec_offset))
    endrec[zipfile._ECD_SIZE] = storage.MAX_IMPORT_CENTRAL_DIRECTORY_BYTES + 1
    struct.pack_into(zipfile.structEndArchive, archive_bytes, endrec_offset, *endrec)
    uploaded = io.BytesIO(archive_bytes)

    def unexpected_zipfile(*args, **kwargs):
        raise AssertionError('ZipFile should not read an oversized central directory')

    monkeypatch.setattr(storage.zipfile, 'ZipFile', unexpected_zipfile)

    with pytest.raises(ValueError, match='中央目录'):
        extract_osz(uploaded, tmp_path)

    assert uploaded.tell() == 0
    assert list(tmp_path.iterdir()) == []


def wave(seconds=1):
    data = io.BytesIO()
    wavfile.write(data, 22050, np.zeros(round(22050 * seconds), dtype=np.int16))
    data.seek(0)
    return data


def wait_job(client, job):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        result = client.get('/api/jobs/' + job['id']).json
        if result['status'] not in ('queued', 'running'):
            return result
        time.sleep(.01)
    raise AssertionError('task did not finish')


@pytest.fixture
def api(tmp_path):
    app = server.create_app(ROOT, tmp_path)
    try:
        yield app.test_client(), {'X-ManiaLab-Token': app.config['TOKEN']}, app
    finally:
        app.extensions['executor'].shutdown()


@pytest.mark.parametrize('entries', [
    [('new.wav', b'new'), ('SONG.WAV', b'changed')],
    [('new.wav', b'new'), ('song.wav/child.wav', b'child')],
    [('new.wav', b'new'), ('song.wav/', b'')],
])
def test_archive_conflict_does_not_touch_existing_or_write_earlier_members(tmp_path, entries):
    original = tmp_path / 'song.wav'
    original.write_bytes(b'original')
    with pytest.raises(ValueError, match='同名|冲突'):
        extract_osz(package(entries), tmp_path)
    assert original.read_bytes() == b'original'
    assert list(tmp_path.iterdir()) == [original]


@pytest.mark.parametrize('entries', [
    [('nested/child.wav', b'child'), ('NESTED', b'file')],
    [('nested', b'file'), ('NESTED/child.wav', b'child')],
    [('nested/', b''), ('NESTED', b'file')],
    [('song.wav', b'first'), ('SONG.WAV', b'second')],
])
def test_archive_rejects_internal_file_directory_and_case_collisions(tmp_path, entries):
    with pytest.raises(ValueError, match='同名|冲突'):
        extract_osz(package(entries), tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('inputs', [
    'audio_then_archive', 'archive_then_audio', 'two_archives',
    'archive_directory_then_audio', 'audio_then_archive_directory',
])
def test_import_rejects_cross_input_collisions_and_keeps_other_projects(api, tmp_path, inputs):
    client, headers, app = api
    previous = client.post('/api/import', data={'files': (io.BytesIO(b'previous'), 'old.wav')}, headers=headers).json
    first = (io.BytesIO(b'first'), 'song.wav')
    second = (package([('SONG.WAV', b'second')]), 'second.osz')
    if inputs == 'archive_then_audio':
        first, second = second, first
    elif inputs == 'two_archives':
        first = (package([('song.wav', b'first')]), 'first.osz')
    elif inputs == 'archive_directory_then_audio':
        first, second = (package([('SONG.WAV/', b'')]), 'first.osz'), first
    elif inputs == 'audio_then_archive_directory':
        second = (package([('SONG.WAV/', b'')]), 'second.osz')
    response = client.post('/api/import', data={'files': [first, second]}, headers=headers)
    assert response.status_code == 400
    assert [p.name for p in (tmp_path / 'projects').iterdir()] == [previous['id']]
    assert (tmp_path / 'projects' / previous['id'] / 'files/old.wav').read_bytes() == b'previous'


@pytest.mark.parametrize(('byte_limit', 'entry_limit', 'files'), [
    (
        10,
        MAX_IMPORT_ENTRIES,
        [
            (package([('first.wav', b'123456')]), 'first.osz'),
            (package([('second.wav', b'abcdef')]), 'second.osz'),
        ],
    ),
    (
        MAX_IMPORT_BYTES,
        1,
        [
            (package([('first.wav', b'123456')]), 'first.osz'),
            (package([('second.wav', b'abcdef')]), 'second.osz'),
        ],
    ),
    (
        10,
        MAX_IMPORT_ENTRIES,
        [
            (io.BytesIO(b'123456'), 'first.wav'),
            (package([('second.wav', b'abcdef')]), 'second.osz'),
        ],
    ),
])
def test_import_enforces_total_output_budget_and_cleans_new_project(
    api, tmp_path, monkeypatch, byte_limit, entry_limit, files
):
    client, headers, _ = api
    previous = client.post(
        '/api/import',
        data={'files': (io.BytesIO(b'previous'), 'old.wav')},
        headers=headers,
    ).json
    monkeypatch.setattr(project_routes, 'MAX_IMPORT_BYTES', byte_limit)
    monkeypatch.setattr(project_routes, 'MAX_IMPORT_ENTRIES', entry_limit)

    response = client.post('/api/import', data={'files': files}, headers=headers)

    assert response.status_code == 400
    assert '安全上限' in response.json['error']
    assert [path.name for path in (tmp_path / 'projects').iterdir()] == [previous['id']]
    assert (
        tmp_path / 'projects' / previous['id'] / 'files/old.wav'
    ).read_bytes() == b'previous'


def test_import_does_not_parse_osu_named_directories_as_charts(api):
    client, headers, _ = api
    response = client.post('/api/import', data={'files': (package([
        ('unused.osu/', b''), ('song.wav', b'audio'),
    ]), 'song.osz')}, headers=headers)
    assert response.status_code == 200
    assert response.json['audio'] == 'song.wav'
    assert response.json['mode'] == 'audio'


def import_mix(client, headers):
    response = client.post('/api/import', data={'files': (wave(), 'mix.wav')}, headers=headers)
    assert response.status_code == 200
    return response.json['id']
