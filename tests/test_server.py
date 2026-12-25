import asyncio
import io
import json
import os
from pathlib import Path
import select
import socket
import socketserver
import ssl
import subprocess
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
import zipfile
import pytest

from manialab.server import create_app
from manialab.domain import Note, export_osu, parse_osu
from manialab.storage import Projects

ROOT=Path(__file__).parents[1]


def fake_mapper_install(data_root):
    root=Path(data_root)/'mapperatorinator'
    python=root/'venv'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    python.parent.mkdir(parents=True,exist_ok=True);python.touch()
    (root/'ready.json').write_text('{}',encoding='utf-8')


@pytest.mark.parametrize(('method', 'path'), [
    ('get', '/api/jobs/missing'),
    ('post', '/api/jobs/missing/cancel'),
])
def test_unknown_job_returns_not_found(tmp_path, method, path):
    app = create_app(ROOT, tmp_path)
    try:
        response = app.test_client().open(
            path,
            method=method,
            headers={'X-ManiaLab-Token': app.config['TOKEN']},
        )
        assert response.status_code == 404
        assert response.json == {'error': '任务不存在'}
    finally:
        app.extensions['executor'].shutdown()


def test_failed_import_removes_partial_project(tmp_path):
    app=create_app(ROOT,tmp_path);client=app.test_client()
    headers={'X-ManiaLab-Token':app.config['TOKEN']}
    response=client.post('/api/import',data={'files':[
        (io.BytesIO(b'partial-audio'),'song.wav'),
        (io.BytesIO(b'unsupported'),'notes.txt'),
    ]},headers=headers)
    assert response.status_code==400
    assert list((tmp_path/'projects').iterdir())==[]
    app.extensions['executor'].shutdown()


def test_import_removes_project_when_creation_fails_after_parent_mkdir(tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {'X-ManiaLab-Token': app.config['TOKEN']}
    project_root = tmp_path / 'projects'
    original_mkdir = Path.mkdir

    def fail_files_creation(path, *args, **kwargs):
        if path.name == 'files' and path.parent.parent == project_root:
            original_mkdir(path.parent)
            raise OSError('synthetic files directory failure')
        return original_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'mkdir', fail_files_creation)
    try:
        response = client.post(
            '/api/import',
            data={'files': (io.BytesIO(b'synthetic audio'), 'song.wav')},
            headers=headers,
        )
        assert response.status_code == 500
        assert list(project_root.iterdir()) == []
    finally:
        app.extensions['executor'].shutdown()




def test_status_exposes_portable_v32_runtime_without_loading_models(tmp_path, monkeypatch):
    monkeypatch.setenv("MANIALAB_V32_MODEL_CACHE", str(tmp_path / "isolated-model-cache"))
    app = create_app(ROOT, tmp_path)
    try:
        response = app.test_client().get('/api/status')
        assert response.status_code == 200
        status = response.json['v32_engine']
        assert status['available'] is False
        assert status['source_available'] is False
        assert status['runtime_available'] is False
        assert status['device']['type'] == 'cpu'
        assert status['models']['v32']['ready'] is False
        assert status['models']['v32-mini']['ready'] is False
        assert status['lora'] == {'loaded': False, 'path': None}
        assert isinstance(status['separation_available'], bool)
        assert not (tmp_path / 'mapperatorinator').exists()
        assert not (tmp_path / 'models').exists()
    finally:
        app.extensions['executor'].shutdown()


def wait_job(client, job):
    for _ in range(500):
        result=client.get('/api/jobs/'+job['id']).json
        if result['status'] in ('done','error','cancelled'):
            return result
        time.sleep(.02)
    raise AssertionError('job timed out')


def test_http_cancel_waits_for_project_commit_and_preserves_done_result(tmp_path, monkeypatch):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {'X-ManiaLab-Token': app.config['TOKEN']}
    imported = client.post(
        '/api/import',
        data={'files': (io.BytesIO(b'synthetic audio'), 'song.wav')},
        headers=headers,
    )
    assert imported.status_code == 200
    project_id = imported.json['id']
    projects = app.extensions['projects']
    service = app.extensions['task_service']
    save_entered, release_save = threading.Event(), threading.Event()
    cancel_lock_contended, cancel_finished = threading.Event(), threading.Event()
    original_save = projects.save
    original_cancel = service.cancel
    cancel_result = {}
    cancel_thread = None
    cancel_thread_id = [None]

    class ObservedRLock:
        def __init__(self, lock):
            self.lock = lock

        def acquire(self, blocking=True, timeout=-1):
            if (blocking and timeout == -1 and
                    threading.get_ident() == cancel_thread_id[0]):
                if not self.lock.acquire(blocking=False):
                    cancel_lock_contended.set()
                    return self.lock.acquire()
                return True
            if timeout == -1:
                return self.lock.acquire(blocking)
            return self.lock.acquire(blocking, timeout)

        def release(self):
            return self.lock.release()

        def __enter__(self):
            self.acquire()
            return self

        def __exit__(self, *_):
            self.release()

    service.lock = ObservedRLock(service.lock)

    def gated_save(state):
        if state.get('transaction_marker') == 'committed':
            save_entered.set()
            assert release_save.wait(5)
        return original_save(state)

    def observed_cancel(job_id):
        cancel_thread_id[0] = threading.get_ident()
        return original_cancel(job_id)

    monkeypatch.setattr(projects, 'save', gated_save)
    monkeypatch.setattr(service, 'cancel', observed_cancel)

    def operation(state, progress, cancelled):
        state['transaction_marker'] = 'committed'
        return {'saved': True}

    try:
        job = service.submit(project_id, operation)
        assert save_entered.wait(5)

        def request_cancel():
            try:
                with app.test_client() as cancel_client:
                    response = cancel_client.post(
                        f"/api/jobs/{job['id']}/cancel", headers=headers
                    )
                    cancel_result.update(status=response.status_code, body=response.json)
            except BaseException as error:
                cancel_result['error'] = error
            finally:
                cancel_finished.set()

        cancel_thread = threading.Thread(target=request_cancel, daemon=True)
        cancel_thread.start()
        assert cancel_lock_contended.wait(5)

        release_save.set()
        cancel_thread.join(timeout=5)
        assert not cancel_thread.is_alive()
        assert cancel_result == {'status': 200, 'body': {'ok': True}}

        result = wait_job(client, job)
        assert result['status'] == 'done'
        assert result['result'] == {'saved': True}
        assert result['cancel'] is False
        assert projects.load(project_id)['transaction_marker'] == 'committed'
        assert service._idle.is_set()
    finally:
        release_save.set()
        if cancel_thread is not None:
            cancel_thread.join(timeout=5)
        app.extensions['executor'].shutdown()
