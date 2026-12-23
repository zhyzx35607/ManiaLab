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


def test_full_remap_export(tmp_path):
    app=create_app(ROOT,tmp_path); client=app.test_client(); headers={'X-ManiaLab-Token':app.config['TOKEN']}
    original=export_osu([Note(1000,4000,0),Note(1000,5000,3),Note(2000,2000,8)],10,ROOT/'vendor/mapperatorinator/template.osu',audio='song.wav')
    data={'files':[(io.BytesIO(original.encode()),'chart.osu'),(io.BytesIO(b'fake-audio'),'song.wav')]}
    response=client.post('/api/import',data=data,headers=headers)
    assert response.status_code==200,response.json
    pid=response.json['id']
    denied=client.post(f'/api/projects/{pid}/generate',json={})
    assert denied.status_code==403
    response=client.post(f'/api/projects/{pid}/generate',json={'mode':'remap','settings':{'keys':10}},headers=headers)
    jid=response.json['id']
    for _ in range(100):
        job=client.get('/api/jobs/'+jid).json
        if job['status'] in ('done','error'):break
        time.sleep(.02)
    assert job['status']=='done',job
    exported=client.get(f'/api/projects/{pid}/export/osu')
    assert exported.status_code==200
    parsed=parse_osu(exported.data.decode())
    assert [(n.start,n.end) for n in parsed['notes']]==[(1000,4000),(1000,5000),(2000,2000)]
    package=client.get(f'/api/projects/{pid}/export/osz')
    with zipfile.ZipFile(io.BytesIO(package.data)) as z:
        chart_name = next(name for name in z.namelist() if name.endswith('.osu'))
        chart = parse_osu(z.read(chart_name).decode())
        assert z.read(chart['general']['AudioFilename']) == b'fake-audio'
        assert 'ManiaLab.osu' not in z.namelist()
    assert client.get('/api/status',headers={'Host':'evil.example'}).status_code==403
    assert client.get('/api/status',headers={'Origin':'https://evil.example'}).status_code==403
    app.extensions['executor'].shutdown()
































def test_timing_check_defaults_to_precise_clock_and_respects_explicit_override(tmp_path):
    app = create_app(ROOT, tmp_path)
    client = app.test_client()
    headers = {'X-ManiaLab-Token': app.config['TOKEN']}
    imported = client.post(
        '/api/import',
        data={'files': (io.BytesIO(b'placeholder'), 'song.wav')},
        headers=headers,
    )
    assert imported.status_code == 200
    project_id = imported.json['id']
    state = app.extensions['projects'].load(project_id)
    attacks = [Note(19 + index * 1000, 19 + index * 1000).data() for index in range(20)]
    state['analysis'] = {
        'revision': 3,
        'duration': 20,
        'timing_attacks': attacks,
        'tempo': {
            'bpm': 70.0,
            'offset': 387,
            'division': 4,
            'stable': False,
            'precise_candidates': [{
                'bpm': 69.9762,
                'offset': 339.079,
                'division': 4,
                'score': 0.5344,
                'precision_suggestion': True,
                'rounding_drift_ms': 88,
            }],
        },
    }
    app.extensions['projects'].save(state)

    inferred = client.post(
        f'/api/projects/{project_id}/timing-check',
        json={},
        headers=headers,
    )
    assert inferred.status_code == 200, inferred.json
    assert inferred.json['clock']['bpm'] == pytest.approx(69.9762)
    assert inferred.json['clock']['offset'] == pytest.approx(339.079)
    assert inferred.json['clock']['precision_source'] == 'analysis_precise_candidate'

    explicit = client.post(
        f'/api/projects/{project_id}/timing-check',
        json={'bpm': 70, 'offset': 387},
        headers=headers,
    )
    assert explicit.status_code == 200, explicit.json
    assert explicit.json['clock']['bpm'] == 70
    assert explicit.json['clock']['offset'] == 387
    app.extensions['task_service'].shutdown(wait=True)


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


























def test_archive_active_chart_removes_partial_snapshot_after_write_failure(tmp_path,monkeypatch):
    from manialab.chart_workspace import archive_active_chart, chart_workspace_snapshot_path

    project=tmp_path/'project'
    project.mkdir()
    state={'audio':'song.wav','original':None,'charts':[],'settings':{}}
    snapshot_path=chart_workspace_snapshot_path(project,None)
    temporary=snapshot_path.with_suffix('.tmp')
    write_text=Path.write_text

    def fail_after_partial_write(path,text,*args,**kwargs):
        if path==temporary:
            with path.open('w',encoding=kwargs.get('encoding','utf-8')) as output:
                output.write(text[:8])
                output.flush()
            raise OSError('simulated snapshot write failure')
        return write_text(path,text,*args,**kwargs)

    monkeypatch.setattr(Path,'write_text',fail_after_partial_write)
    with pytest.raises(OSError,match='simulated snapshot write failure'):
        archive_active_chart(project,state)

    assert not temporary.exists()
    assert not snapshot_path.exists()


def test_archive_active_chart_preserves_write_failure_when_temporary_cleanup_fails(
        tmp_path,monkeypatch):
    from manialab.chart_workspace import archive_active_chart, chart_workspace_snapshot_path

    project=tmp_path/'project'
    project.mkdir()
    state={'audio':'song.wav','original':None,'charts':[],'settings':{}}
    snapshot_path=chart_workspace_snapshot_path(project,None)
    temporary=snapshot_path.with_suffix('.tmp')
    write_text=Path.write_text
    unlink=Path.unlink

    def fail_after_partial_write(path,text,*args,**kwargs):
        if path==temporary:
            with path.open('w',encoding=kwargs.get('encoding','utf-8')) as output:
                output.write(text[:8])
                output.flush()
            raise OSError('simulated snapshot write failure')
        return write_text(path,text,*args,**kwargs)

    def fail_temporary_unlink(path,*args,**kwargs):
        if path==temporary:
            raise PermissionError('simulated temporary cleanup failure')
        return unlink(path,*args,**kwargs)

    monkeypatch.setattr(Path,'write_text',fail_after_partial_write)
    monkeypatch.setattr(Path,'unlink',fail_temporary_unlink)
    try:
        with pytest.raises(OSError,match='simulated snapshot write failure') as raised:
            archive_active_chart(project,state)

        assert any('ManiaLab恢复提示：' in note and str(temporary) in note
                   for note in raised.value.__notes__)
        assert any('simulated temporary cleanup failure' in note
                   for note in raised.value.__notes__)
        assert temporary.exists()
        assert not snapshot_path.exists()
    finally:
        unlink(temporary,missing_ok=True)


def test_archive_active_chart_reports_temporary_cleanup_failure_after_publish(
        tmp_path,monkeypatch):
    from manialab.chart_workspace import archive_active_chart, chart_workspace_snapshot_path

    project=tmp_path/'project'
    project.mkdir()
    state={'audio':'song.wav','original':None,'charts':[],'settings':{}}
    snapshot_path=chart_workspace_snapshot_path(project,None)
    temporary=snapshot_path.with_suffix('.tmp')
    unlink=Path.unlink

    def fail_temporary_unlink(path,*args,**kwargs):
        if path==temporary:
            raise PermissionError('simulated temporary cleanup failure')
        return unlink(path,*args,**kwargs)

    monkeypatch.setattr(Path,'unlink',fail_temporary_unlink)
    try:
        with pytest.raises(PermissionError,match='simulated temporary cleanup failure') as raised:
            archive_active_chart(project,state)

        assert any('ManiaLab恢复提示：' in note and str(temporary) in note
                   for note in raised.value.__notes__)
        assert snapshot_path.is_file()
        assert not temporary.exists()
    finally:
        unlink(temporary,missing_ok=True)




def test_reference_style_preserves_audio_candidates_and_target_keys(tmp_path):
    app=create_app(ROOT,tmp_path);client=app.test_client();headers={'X-ManiaLab-Token':app.config['TOKEN']}
    state=client.post('/api/import',data={'files':(io.BytesIO(b'placeholder'),'song.wav')},headers=headers).json
    projects=Projects(tmp_path/'projects');state['settings']['keys']=10
    state['analysis']={'sentinel':'original evidence'};projects.save(state)
    notes=[Note(t,t+500 if i%2 else t,i%10) for i,t in enumerate(range(0,10000,250))]
    text=export_osu(notes,10,ROOT/'vendor/mapperatorinator/template.osu')
    response=client.post(f"/api/projects/{state['id']}/reference-style",data={'file':(io.BytesIO(text.encode()),'reference.osu'),
        'settings':json.dumps({'keys':6,'pitch_follow':.7})},headers=headers)
    assert response.status_code==200,response.json
    saved=response.json
    assert saved['audio']=='song.wav' and saved['analysis']==state['analysis']
    assert saved['settings']['keys']==6 and saved['settings']['ln_ratio']==.5
    assert saved['settings']['pitch_follow']==.7
    assert saved['reference_style']['keys']==10 and saved['reference_style']['objects']==40
    assert saved['variants']==[] and saved['original'] is None
    app.extensions['executor'].shutdown()


def test_audition_http_preserves_project_and_returns_aligned_wave(tmp_path):
    import numpy as np
    from scipy.io import wavfile
    app=create_app(ROOT,tmp_path);client=app.test_client();headers={'X-ManiaLab-Token':app.config['TOKEN']}
    state=client.post('/api/import',data={'files':(io.BytesIO(b'placeholder'),'song.wav')},headers=headers).json
    pid=state['id'];url=f'/api/projects/{pid}/audition'
    assert client.post(url,json={},headers=headers).status_code==400
    preview=tmp_path/'projects'/pid/'preview.wav'
    wavfile.write(preview,22050,np.zeros(22050*10,dtype=np.int16))
    before=(preview.parent/'state.json').read_bytes()
    result=client.post(url,json={'bpm':120,'offset':91,'start_ms':0,'duration_ms':5000},headers=headers)
    assert result.status_code==200 and result.mimetype=='audio/wav'
    sr,content=wavfile.read(io.BytesIO(result.data))
    assert sr==22050 and content.shape==(110250,2)
    first=np.flatnonzero(content[:,0])[0]
    assert abs(first/22.05-91)<.1
    assert (preview.parent/'state.json').read_bytes()==before
    assert client.post(url,json={'duration_ms':float('nan')},headers=headers).status_code==400
    assert client.post(url,json={'mode':'chart'},headers=headers).status_code==400
    app.extensions['executor'].shutdown()
