"""Disposable synthetic project for UI checks; never runs a neural model."""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import wave

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from manialab.arrange import parameters
from manialab.chart_workspace import audio_work
from manialab.domain import Note
from manialab.expression import propose_expression
from manialab.generation import generate_variant
from manialab import server
from manialab.planner import validate_plan
from manialab.server import create_app
from manialab.structure import edit_boundaries
from manialab.timing import grid_diagnostics
from waitress import serve


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timing_fixture(projects, title, duration_seconds=12):
    pid, folder = projects.create()
    with wave.open(str(folder / 'files/synthetic.wav'), 'wb') as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(22050)
        output.writeframes(b'\0\0' * 22050 * duration_seconds)
    shutil.copyfile(folder / 'files/synthetic.wav', folder / 'preview.wav')
    notes = [Note(1115+i*500, 1865+i*500, pitch=60+i%8, source='pitch', id=f'timing{i}') for i in range(20)]
    projects.save(dict(id=pid, title=title, artist='Fixture', mode='audio', settings=parameters({'ln_ratio':1}),
        variants=[], active=-1, charts=[], audio='synthetic.wav', original=None, input_notes=[], audio_shift_ms=22.5,
        analysis=dict(revision=3, duration=duration_seconds, audio_sha256=sha256(folder / 'files/synthetic.wav'),
            candidates=[n.data() for n in notes],
            timing_attacks=[n.data() for n in notes], waveform=[0]*100,
            tempo=dict(bpm=120, offset=115, division=4, stable=True,
                reliability='起音与网格整体一致；仍需试听确认',
                sections=grid_diagnostics(notes,120,115,4)))))
    return pid


def precise_timing_fixture(projects, title='UI timing precision'):
    pid = timing_fixture(projects, title)
    state = projects.load(pid)
    state['analysis']['tempo'].update(
        bpm=120,
        offset=115.25,
        stable=False,
        candidates=[dict(bpm=120, offset=115.25, division=4, coverage=.95)],
        precise_candidates=[dict(
            bpm=120.37, offset=115.25, division=4, coverage=.95,
            precision_suggestion=True, rounding_drift_ms=37,
        )],
    )
    projects.save(state)
    return pid


def offset_rounding_fixture(projects):
    pid = timing_fixture(projects, 'UI timing offset rounding')
    state = projects.load(pid)
    state['audio_shift_ms'] = 0
    state['analysis']['tempo'].update(
        offset=21,
        candidates=[dict(bpm=120, offset=21, division=4, coverage=.95)],
        precise_candidates=[],
    )
    projects.save(state)
    return pid


def manual_expression_fixture(projects, title):
    pid = timing_fixture(projects, title)
    state = projects.load(pid)
    notes = [
        Note(t, t + 100, source='pitch', voice='vocals', id=f'{section}-{part}')
        for section, start in (('early', 1000), ('late', 7000))
        for part, t in (('head', start), ('support', start + 500))
    ]
    analysis = state['analysis']
    analysis.update(candidates=[n.data() for n in notes],
        timing_attacks=[n.data() for n in notes],
        phrase_candidates=[
            dict(head.data(), end=head.start + 1000, phrase=True,
                 support=[head.id, support.id], support_coverage=1.,
                 release_reason='vocal_activity_decay')
            for head, support in zip(notes[::2], notes[1::2])
        ],
        tempo=dict(bpm=120, offset=0, division=4, stable=True))
    analysis['structure'] = edit_boundaries({}, [6000], analysis)
    analysis['segments'] = analysis['structure']['segments']
    state.update(audio_shift_ms=0, settings=parameters({'phrase_ln': 0}))
    state['expression'] = propose_expression(analysis, state['settings'])
    projects.save(state)


def audio_meter_fixture(projects):
    pid = timing_fixture(projects, 'UI audio meter')
    state = projects.load(pid)
    beats = [115 + i * 500 for i in range(24)]
    state['analysis']['separation'] = dict(profile='four',
        audio_sha256=state['analysis']['audio_sha256'],
        model_sha256='b'*64, input_processing=dict(revision=2), algorithm_revision=1,
        beat_evidence=dict(beats_ms=beats, downbeats_ms=beats[::3]))
    projects.save(state)
    return pid


def ln_remap_fixture(projects):
    pid = timing_fixture(projects, 'UI LN navigation remap')
    state = projects.load(pid)
    state.update(mode='remap', input_keys=10, input_timing=[
        '115,500,3', '1615,-50,4,2,0,70,0,0', '3115,400,2,2,0,70,1,0', '3115,250,5,2,0,70,1,0'],
        input_notes=[dict(n, source='import', lane=i%10)
                     for i,n in enumerate(state['analysis']['candidates'])])
    projects.save(state)


def evidence_fixture(projects, title):
    pid, folder = projects.create()
    with wave.open(str(folder / 'files/synthetic.wav'), 'wb') as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(22050)
        output.writeframes(b'\0\0' * 22050 * 12)
    shutil.copyfile(folder / 'files/synthetic.wav', folder / 'preview.wav')
    stem_folder = folder / 'stems-provided' / ('a' * 64)
    stem_folder.mkdir(parents=True)
    for voice in ('other', 'piano'):
        shutil.copyfile(folder / 'preview.wav', stem_folder / f'{voice}.wav')
    decoded_files = {voice:dict(wav_sha256=sha256(stem_folder/f'{voice}.wav'))
                     for voice in ('other', 'piano')}
    audio_sha256 = sha256(folder / 'files/synthetic.wav')
    notes = [Note(1040+i*500, 1710+i*500, pitch=60+i%8, source='pitch', voice='other',
        id=f'evidence{i}', release_reason='model_predicted_offset') for i in range(14)]
    notes += [Note(9000, 9600, source='pitch', voice='other', id='unobserved', release_reason='input_boundary'),
              Note(10000, 10250, source='pitch', voice='piano', id='unknown')]
    projects.save(dict(id=pid, title=title, artist='Fixture', mode='audio', settings=parameters({'ln_ratio':1}),
        variants=[], active=-1, charts=[], audio='synthetic.wav', original=None, input_notes=[], audio_shift_ms=22.5,
        analysis=dict(revision=13, duration=12, audio_sha256=audio_sha256,
            candidates=[n.data() for n in notes], phrase_candidates=[],
            timing_attacks=[n.data() for n in notes], waveform=[0]*100,
            voices=[dict(voice=v) for v in ('other', 'piano')],
            separation=dict(source='provided', audio_sha256=audio_sha256, voices=['other', 'piano'],
                set_sha256='a'*64, decoded_files=decoded_files),
            structure=dict(boundaries=[0,12000], segments=[dict(start_ms=0,end_ms=12000)]),
            tempo=dict(bpm=120, offset=0, division=4, stable=True))))
    return pid


def evidence_source_identity_fixture(projects):
    pid = evidence_fixture(projects, 'UI evidence source identity')
    state = projects.load(pid)
    generate_variant(state, dict(mode='audio', timing_confirmed=True), state['settings'],
        dict(bpm=120, offset=-22, division=4, audio_shift_ms=22.5), lambda *_:None, lambda:False)
    state['analysis']['separation'] = dict(
        source='provided', audio_sha256=state['analysis']['audio_sha256'],
        voices=['other', 'piano'], set_sha256='b'*64)
    state['analysis']['candidates'] = [
        note | {'start': note['start'] + 400, 'end': note['end'] + 400}
        for note in state['analysis']['candidates']
    ]
    work = audio_work(projects.path(pid), state)
    for identity, sample in (('a'*64, 2205), ('b'*64, 13230)):
        samples = bytearray(22050 * 12 * 2)
        start = sample * 2
        samples[start:start+2] = b'\x00\x7f'
        path = work / 'stems-provided' / identity / 'other.wav'
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), 'wb') as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(22050)
            output.writeframes(samples)
        shutil.copyfile(projects.path(pid)/'preview.wav', path.parent/'piano.wav')
    references = (
        (state['variants'][state['active']]['source_separation']['separation'],
            work/'stems-provided'/('a'*64)),
        (state['analysis']['separation'], work/'stems-provided'/('b'*64)),
    )
    for separation, folder in references:
        separation['decoded_files'] = {
            voice:dict(wav_sha256=sha256(folder/f'{voice}.wav'))
            for voice in ('other', 'piano')
        }
    projects.save(state)
    return pid


def legacy_region_fixture(projects):
    pid = evidence_fixture(projects, 'UI evidence legacy region')
    state = projects.load(pid)
    generate_variant(state, dict(mode='audio', timing_confirmed=True), state['settings'],
        dict(bpm=120, offset=-22, division=4, audio_shift_ms=22.5), lambda *_:None, lambda:False)
    # Model a saved legacy chart followed by reanalysis. Only this disposable
    # fixture changes; the browser then exercises the real regional API.
    del state['variants'][state['active']]['source_evidence']
    next(n for n in state['analysis']['candidates'] if n['id']=='evidence0')['end'] = 2310
    projects.save(state)


def plan_fixture(projects, title):
    pid = evidence_fixture(projects, title)
    state = projects.load(pid)
    state['analysis']['segments'] = state['analysis']['structure']['segments']
    state['plan'] = dict(preferences={'density':4}, segments=[], explanation='Existing fixture plan')
    projects.save(state)


def regional_audit_fixture(projects, title):
    pid = timing_fixture(projects, title)
    state = projects.load(pid)
    notes = [Note(1000, 1800, id='locked', source='pitch', voice='piano'),
             Note(3500, 4200, id='region', source='pitch', voice='bass')]
    state['audio_shift_ms'] = 0
    state['analysis'].update(duration=5, candidates=[n.data() for n in notes],
        timing_attacks=[n.data() for n in notes], phrase_candidates=[],
        voices=[dict(voice=v) for v in ('piano', 'bass')],
        structure=dict(boundaries=[0,3000,5000],
            segments=[dict(start_ms=0,end_ms=3000),dict(start_ms=3000,end_ms=5000)]),
        tempo=dict(bpm=120, offset=0, division=4, stable=True))
    projects.save(state)
    return pid


def reanalyzed_regional_fixture(projects):
    pid = regional_audit_fixture(projects, 'UI regional audit reanalyzed')
    state = projects.load(pid)
    generate_variant(state, dict(mode='audio', timing_confirmed=True), state['settings'],
        dict(bpm=120, offset=0, division=4, audio_shift_ms=0), lambda *_:None, lambda:False)
    # Simulate a later analysis reusing the old ordinal ID for another onset.
    # The UI then performs the real regional generate/save operation.
    current = next(n for n in state['analysis']['candidates'] if n['id']=='locked')
    current.update(start=3000, end=3300, pitch=72)
    state['analysis']['timing_attacks'] = state['analysis']['candidates']
    projects.save(state)


def install_fixture_planner(app):
    # Replace only this disposable server's external call. Real plan HTTP,
    # queued jobs, cancellation, validation and project commits still execute.
    waiting = threading.Event()
    def fixture_plan(endpoint, model, key, instruction, segments, current, review=None, cancelled=None):
        if endpoint != 'fixture://planner' or model not in ('success', 'error', 'cancel'):
            raise ValueError('Fixture planner rejects external requests')
        if model == 'error':
            raise ValueError('Deterministic fixture planner error')
        if model == 'cancel':
            waiting.set()
            try:
                while True:
                    if cancelled is not None and cancelled():
                        raise InterruptedError('已取消，原有谱面已保留')
                    time.sleep(0.01)
            finally:
                waiting.clear()
        return validate_plan(dict(preferences={'density':11}, segments=[],
            explanation='Deterministic fixture plan'), segments)
    app.extensions['planner'] = fixture_plan
    @app.get('/__fixture/planner-state')
    def planner_state():
        return dict(waiting=waiting.is_set())


def install_fixture_batch_export(app):
    projects = app.extensions['projects']
    tasks = app.extensions['task_service']

    def generate_keys(keysets):
        def generate(state, progress, cancelled):
            candidate_ids = []
            tempo = dict(bpm=120, offset=93, division=4, audio_shift_ms=22.5)
            for keys in keysets:
                generate_variant(state, dict(mode='audio', timing_confirmed=True),
                    parameters({'keys': keys}), tempo, progress, cancelled)
                candidate_ids.append(state['variants'][state['active']]['candidate_id'])
            return dict(candidate_id=candidate_ids[0], candidate_ids=candidate_ids)
        return generate

    def hold_until_cancelled(_state, progress, cancelled):
        progress(25, 'Waiting while the browser exports completed songs')
        deadline = time.monotonic() + 60
        while not cancelled() and time.monotonic() < deadline:
            time.sleep(0.02)
        raise InterruptedError('Fixture generation cancelled')

    @app.post('/__fixture/batch-export')
    def start_fixture_batch_export():
        entries, songs = [], []
        for index, (title, operation) in enumerate((
            ('UI export single', generate_keys((7,))),
            ('UI export multiple', generate_keys((7, 10))),
            ('UI export running', hold_until_cancelled),
        )):
            # Intentionally use the same source filename but different audio bytes.
            pid = timing_fixture(projects, title, duration_seconds=12 + index)
            audio_sha256 = projects.load(pid)['analysis']['audio_sha256']
            entries.append(dict(project=pid, title=title, operation=operation))
            songs.append(dict(id=pid, title=title, audio_sha256=audio_sha256))
        job = tasks.submit_batch(entries, max_parallel=1,
                                 persistent_spec={'kind': 'v32-generation'})
        return dict(id=job['id'], songs=songs)


def fixture_v32_inference(app):
    """Keep V32 routes live while replacing only model inference in browser tests."""
    engine = app.extensions['v32_engine']

    def status():
        return {
            'available': True,
            'source_available': True,
            'runtime_available': True,
            'runtime_error': None,
            'install_available': False,
            'host_cuda_available': False,
            'runtime_needs_cuda': False,
            'runtime_python': None,
            'device_override_error': None,
            'device': {
                'type': 'cpu', 'name': 'Fixture CPU', 'memory_gib': None,
                'precision': 'fp32', 'fast_decoder_loop': False,
            },
            'models': {
                variant: {'ready': True, 'revision': f'{variant}-fixture'}
                for variant in ('v32', 'v32-mini')
            },
            'lora': {'loaded': False, 'path': None},
        }

    def generate(**options):
        output = Path(options['output_dir'])
        output.mkdir(parents=True, exist_ok=True)
        keys = options['keycount']
        rows = []
        for index in range(12):
            lane = index % keys
            x = round((lane + 0.5) * 512 / keys)
            timestamp = 500 + index * 500
            rows.append(f'{x},192,{timestamp},1,0,0:0:0:0:')
        chart = '\n'.join((
            'osu file format v14',
            '',
            '[General]',
            'AudioFilename: fixture.wav',
            'Mode: 3',
            '',
            '[Metadata]',
            'Title: Browser fixture',
            'Artist: ManiaLab',
            'Creator: fixture',
            'Version: V32 inference fixture',
            '',
            '[Difficulty]',
            f'CircleSize: {keys}',
            'OverallDifficulty: 5',
            'HPDrainRate: 5',
            '',
            '[TimingPoints]',
            '0,500,4,2,0,70,1,0',
            '',
            '[HitObjects]',
            *rows,
            '',
        ))
        map_path = output / 'fixture.osu'
        map_path.write_text(chart, encoding='utf-8')
        log_path = output / 'inference.log'
        log_path.write_text('Fixture inference; model subprocess replaced.\n', encoding='utf-8')
        variant = options['model_variant']
        return {
            'map': map_path,
            'log': log_path,
            'model_variant': variant,
            'model_revision': f'{variant}-fixture',
            'device': {
                'type': 'cpu', 'name': 'Fixture CPU', 'memory_gib': None,
                'precision': 'fp32', 'fast_decoder_loop': False,
            },
            'fast_decoder_loop_active': False,
            'lora_loaded': False,
            'lora_path': None,
            'elapsed_seconds': 0.001,
            'peak_rss_bytes': 1,
        }

    engine.status = status
    engine.generate = generate
    app.extensions['v32_separator'].status = lambda: {
        'available': False,
        'profiles': {},
        'profile': 'six',
    }
    return status


def include_fixture_projects_in_recent(projects):
    fixture_ids = tuple(sorted(path.parent.name for path in projects.root.glob('*/state.json')))
    recent = projects.recent

    def recent_with_fixtures():
        def project_entry(project_id):
            try:
                project_path = projects.path(project_id) / 'state.json'
                state = projects.load(project_id)
                modified = project_path.stat().st_mtime
                if not isinstance(state, dict) or state.get('id') != project_id:
                    return None
                return modified, {
                    'id': project_id, 'title': state['title'], 'mode': state['mode'],
                }
            except (OSError, TypeError, ValueError, KeyError):
                return None

        try:
            recent_projects = recent()
        except (OSError, TypeError, ValueError, KeyError):
            paths = []
            for path in projects.root.glob('*/state.json'):
                try:
                    paths.append((path.stat().st_mtime, path.parent.name))
                except OSError:
                    continue
            recent_projects = []
            for _, project_id in sorted(paths, reverse=True):
                entry = project_entry(project_id)
                if entry is not None:
                    recent_projects.append(entry[1])
                    if len(recent_projects) == 30:
                        break

        entries = {}
        for project in recent_projects:
            if isinstance(project, dict) and 'id' in project:
                entry = project_entry(project['id'])
                if entry is not None:
                    entries[project['id']] = entry

        for project_id in fixture_ids:
            entry = project_entry(project_id)
            if entry is not None:
                entries[project_id] = entry

        return [project for _, project in sorted(entries.values(), key=lambda item: item[0], reverse=True)]

    projects.recent = recent_with_fixtures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='manialab-ui-') as work:
        app = create_app(ROOT, work)
        install_fixture_planner(app)
        install_fixture_batch_export(app)
        original_v32_status = app.extensions['v32_engine'].status
        original_v32_generate = app.extensions['v32_engine'].generate
        original_separator_status = app.extensions['v32_separator'].status
        from manialab import v32_routes
        original_structure_analyzer = v32_routes.analyze_structure_arc
        @app.post('/__fixture/enable-v32-inference')
        def enable_v32_inference():
            app.extensions['v32_engine'].status = fixture_v32_inference(app)
            return {'enabled': True}

        @app.post('/__fixture/disable-v32-inference')
        def disable_v32_inference():
            app.extensions['v32_engine'].status = original_v32_status
            app.extensions['v32_engine'].generate = original_v32_generate
            app.extensions['v32_separator'].status = original_separator_status
            v32_routes.analyze_structure_arc = original_structure_analyzer
            return {'enabled': False}

        @app.post('/__fixture/force-ranked-chorus')
        def force_ranked_chorus():
            """Make the measured V32 route emit one known bar-aligned Kiai interval."""
            def structure(_stems=None, **kwargs):
                duration = int(kwargs.get('duration_ms') or 0)
                end = min(4000, duration)
                start = min(2000, max(0, end - 1))
                return {
                    'algorithm': 'playwright-kiai-fixture',
                    'audio_source': 'mixed_audio_rms_fallback',
                    'sample_rate': 22050,
                    'duration_ms': duration,
                    'redline_count': len(kwargs.get('timing_points') or []),
                    'segments': ([{'role': 'chorus', 'start_ms': start, 'end_ms': end,
                                   'confidence': 0.99, 'evidence': ['fixture']}]
                                 if end > start else []),
                    'motif_links': [],
                    'timing_modified': False,
                }
            v32_routes.analyze_structure_arc = structure
            return {'enabled': True}

        projects = app.extensions['projects']
        pid, folder = projects.create()
        with wave.open(str(folder / 'files/synthetic.wav'), 'wb') as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(22050)
            output.writeframes(b'\0\0' * 22050 * 12)
        notes = [Note(1000 + i * 500, 1250 + i * 500, pitch=60+i%8, source='pitch', id=str(i)).data() for i in range(20)]
        projects.save(dict(id=pid, title='UI synthetic', artist='Fixture', mode='audio', settings=parameters(),
            variants=[], active=-1, charts=[], audio='synthetic.wav', original=None, input_notes=[], audio_shift_ms=0,
            analysis=dict(revision=3, duration=12,
                audio_sha256=sha256(folder / 'files/synthetic.wav'), candidates=notes, timing_attacks=notes,
                tempo=dict(bpm=120, offset=0, division=4, stable=True), waveform=[0]*100)))
        timing_fixture(projects, 'UI project race generation')
        evidence_fixture(projects, 'UI project race expression')
        timing_fixture(projects, 'UI timing clock')
        timing_fixture(projects, 'UI onset stale')
        timing_fixture(projects, 'UI acquisition settings')
        timing_fixture(projects, 'UI timing navigation', duration_seconds=30)
        timing_fixture(projects, 'UI timing wave')
        timing_fixture(projects, 'UI timing saved')
        timing_fixture(projects, 'UI timing style')
        precise_timing_fixture(projects)
        precise_timing_fixture(projects, 'UI timing precision default')
        offset_rounding_fixture(projects)
        for title in ('UI manual expression', 'UI stale expression'):
            manual_expression_fixture(projects, title)
        audio_meter_fixture(projects)
        timing_fixture(projects, 'UI LN navigation audio')
        ln_remap_fixture(projects)
        for title in ('UI evidence review', 'UI evidence edits', 'UI evidence snapshots',
                      'UI evidence legend',
                      'UI draft expression', 'UI draft structure', 'UI draft recommendation'):
            evidence_fixture(projects, title)
        evidence_source_identity_fixture(projects)
        legacy_region_fixture(projects)
        for action in ('clear', 'success', 'error', 'cancel', 'scope'):
            plan_fixture(projects, f'UI plan {action}')
        for action in ('current', 'legacy', 'full', 'edit'):
            regional_audit_fixture(projects, f'UI regional audit {action}')
        reanalyzed_regional_fixture(projects)
        include_fixture_projects_in_recent(projects)
        try:
            serve(app, host='127.0.0.1', port=args.port, threads=4)
        finally:
            app.extensions['task_service'].shutdown()


if __name__ == '__main__':
    main()
