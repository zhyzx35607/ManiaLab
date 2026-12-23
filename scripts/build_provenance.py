"""Check that packaged workers were built from the current local sources."""
import hashlib
import io
import json
import os
from pathlib import Path
from pathlib import PurePosixPath
import subprocess
import urllib.request
import zipfile
from scripts.worker_inventory import verify_worker_inventory

V32_VOCAL_WORKER_FILES = (
    'v32_separate_vocals.py',
    'v32_section_worker.py',
    'separate_audio.py',
    'worker_lifetime.py',
)
V32_WORKER_VENDOR_FILES = (
    'vendor/__init__.py',
    'vendor/mapperatorinator/__init__.py',
    'vendor/mapperatorinator/event.py',
    'vendor/mapperatorinator/template.osu',
)


def _source_tree_files(root, relative_directory):
    root = Path(root).resolve()
    directory = root / relative_directory
    if directory.is_symlink() or directory.is_junction():
        raise ValueError(f'Source tree must not contain links: {relative_directory}')
    if not directory.exists():
        return []
    if not directory.is_dir():
        raise ValueError(f'Source tree is not a directory: {relative_directory}')

    files = []
    pending = [directory]
    while pending:
        current = pending.pop()
        if not current.resolve().is_relative_to(root):
            raise ValueError(f'Source tree escapes build root: {relative_directory}')
        for path in sorted(current.iterdir()):
            if path.is_symlink() or path.is_junction():
                raise ValueError(f'Source tree must not contain links: {path}')
            if not path.resolve().is_relative_to(root):
                raise ValueError(f'Source tree escapes build root: {path}')
            if path.is_dir():
                pending.append(path)
            elif path.is_file():
                files.append(path)
            else:
                raise ValueError(f'Source tree contains a non-file: {path}')
    return sorted(files)


def _manialab_python_files(root):
    root = Path(root).resolve()
    return tuple(
        path
        for path in _source_tree_files(root, 'manialab')
        if path.suffix == '.py' and '__pycache__' not in path.relative_to(root).parts
    )


def source_snapshot_paths(root, enabled):
    """Return the canonical source inputs hashed into a portable build manifest."""
    from scripts.package_assets import MAPPER_INSTALLER_FILES, lora_adapter_files

    root = Path(root).resolve()
    license_directory = root / 'licenses'
    license_inputs = (
        sorted(path for path in license_directory.iterdir()
               if path.name != 'runtime-inventory.json' and path.is_file())
        if license_directory.is_dir() else []
    )
    documentation_inputs = _source_tree_files(root, 'docs')
    files = [
        root / 'launcher.py', root / 'README.md', root / 'LICENSE',
        root / 'THIRD_PARTY_NOTICES.md',
        root / 'requirements-lock.txt',
        root / 'scripts/build_windows.py', root / 'scripts/package_assets.py',
        root / 'scripts/worker_inventory.py', root / 'scripts/build_provenance.py',
        *_manialab_python_files(root),
        *sorted((root / 'assets').glob('*.py')),
        *sorted((root / 'vendor').rglob('*.py')),
        root / 'vendor/mapperatorinator/template.osu',
        *sorted(path for path in (root / 'static').rglob('*') if path.is_file()),
        *documentation_inputs,
        root / 'assets/pattern-prior.json', root / 'assets/arrangement-profiles.json',
        root / 'assets/model-manifest.json', root / 'assets/piano-model.json',
        root / 'assets/guitar-model.json', root / 'assets/deep-models.json',
        root / 'manialab/tsumugi-source.json', *license_inputs,
    ]
    engine_root = root / 'engines' / 'torosu_cli'
    if engine_root.is_dir():
        files.extend(
            engine_root / name
            for name in ('Cargo.toml', 'Cargo.lock', 'LICENSE', 'README.md', 'UPSTREAM.md')
            if (engine_root / name).is_file()
        )
        files.extend(_source_tree_files(root, 'engines/torosu_cli/src'))
    if enabled['separation_four']:
        files.append(root / 'requirements-deep-lock.txt')
    if enabled['mapperatorinator_install']:
        files.extend(
            root / 'assets' / name
            for name in MAPPER_INSTALLER_FILES
            if name != 'runtime/uv.exe'
        )
        files.extend(root / 'scripts' / name for name in V32_VOCAL_WORKER_FILES)
    if enabled.get('lora_support'):
        files.extend(lora_adapter_files(root / 'assets' / 'lora'))
    unique_files = []
    seen_keys = set()
    for path in files:
        key = path.relative_to(root).as_posix()
        if key not in seen_keys:
            unique_files.append(path)
            seen_keys.add(key)
    return tuple(unique_files)


def verify_v32_vocal_worker_files(source_root, packaged_root):
    """Verify the tiny worker scripts staged in the app without model weights."""
    source_root = Path(source_root).resolve()
    packaged_root = Path(packaged_root)
    if packaged_root.is_symlink() or packaged_root.is_junction():
        raise ValueError('V32 worker resource directory must not be a link')
    if not packaged_root.is_dir():
        raise ValueError('Packaged V32 worker resource directory is missing')
    expected_names = set(V32_VOCAL_WORKER_FILES)
    actual_names = {path.name for path in packaged_root.iterdir() if path.is_file()}
    actual_dirs = {path.name for path in packaged_root.iterdir() if path.is_dir()}
    if actual_names != expected_names or actual_dirs:
        raise ValueError(
            f'Packaged V32 worker resources differ: extra={sorted(actual_names - expected_names)}, '
            f'missing={sorted(expected_names - actual_names)}, dirs={sorted(actual_dirs)}'
        )
    inventory = {}
    for name in V32_VOCAL_WORKER_FILES:
        source = source_root / 'scripts' / name
        target = packaged_root / name
        if (not source.is_file() or source.is_symlink()
                or not target.is_file() or target.is_symlink()):
            raise ValueError(f'V32 worker script is missing or linked: {name}')
        source_hash = sha256(source)
        if target.stat().st_size != source.stat().st_size or sha256(target) != source_hash:
            raise ValueError(f'Packaged V32 worker script differs from source: {name}')
        inventory[name] = dict(bytes=target.stat().st_size, sha256=source_hash)
    return dict(sorted(inventory.items()))


def v32_worker_source_mirror_files(source_root):
    """Return relative POSIX paths of pure-Python modules required by external V32 workers."""
    source_root = Path(source_root).resolve()
    manialab_files = sorted(
        path.relative_to(source_root).as_posix()
        for path in _manialab_python_files(source_root)
    )
    if not manialab_files:
        raise ValueError('No manialab/**/*.py modules found for V32 worker source mirror')
    vendor_files = []
    for relative in V32_WORKER_VENDOR_FILES:
        candidate = source_root / relative
        if not candidate.is_file():
            raise ValueError(f'Missing V32 worker vendor file: {relative}')
        vendor_files.append(relative)
    return tuple((*manialab_files, *vendor_files))


def stage_v32_worker_source_mirror(source_root, destination):
    """Copy pure-Python manialab/vendor modules into a dedicated directory for frozen workers."""
    import shutil

    source_root = Path(source_root).resolve()
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for relative in v32_worker_source_mirror_files(source_root):
        source = source_root / relative
        if source.is_symlink() or source.is_junction():
            raise ValueError(f'V32 worker module must not be a link: {relative}')
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return verify_v32_worker_source_mirror(source_root, destination)


def verify_v32_worker_source_mirror(source_root, packaged_root):
    """Verify the packaged worker_src mirror matches source manialab/vendor modules exactly."""
    source_root = Path(source_root).resolve()
    packaged_root = Path(packaged_root)
    if packaged_root.is_symlink() or packaged_root.is_junction():
        raise ValueError('Packaged V32 worker source mirror must not be a link')
    if not packaged_root.is_dir():
        raise ValueError('Packaged V32 worker source mirror is missing')
    expected = set(v32_worker_source_mirror_files(source_root))
    actual = set()
    pending = [packaged_root]
    resolved_root = packaged_root.resolve()
    while pending:
        current = pending.pop()
        for entry in sorted(current.iterdir()):
            if entry.is_symlink() or entry.is_junction():
                raise ValueError(f'Packaged V32 worker source mirror must not contain links: {entry}')
            if not entry.resolve().is_relative_to(resolved_root):
                raise ValueError(f'Packaged V32 worker source mirror path escapes root: {entry}')
            if entry.is_dir():
                if entry.name == '__pycache__':
                    raise ValueError('Packaged V32 worker source mirror must not contain __pycache__')
                pending.append(entry)
            elif entry.is_file():
                actual.add(entry.relative_to(packaged_root).as_posix())
            else:
                raise ValueError(f'Packaged V32 worker source mirror contains a non-file: {entry}')
    if actual != expected:
        raise ValueError(
            f'Packaged V32 worker source mirror differs: '
            f'extra={sorted(actual - expected)[:10]}, missing={sorted(expected - actual)[:10]}'
        )
    inventory = {}
    for relative in sorted(expected):
        source = source_root / relative
        target = packaged_root / relative
        source_hash = sha256(source)
        if target.stat().st_size != source.stat().st_size or sha256(target) != source_hash:
            raise ValueError(f'Packaged V32 worker module differs from source: {relative}')
        inventory[relative] = dict(bytes=target.stat().st_size, sha256=source_hash)
    return inventory


def torosu_cli_binary(root, *, environment=None):
    """Locate the already built native CLI selected for the portable bundle."""
    root = Path(root).resolve()
    environment = os.environ if environment is None else environment
    configured = environment.get('MANIALAB_TOROSU_CLI')
    if configured:
        candidates = [Path(configured)]
    else:
        target_root = Path(environment.get(
            'CARGO_TARGET_DIR', root / 'engines' / 'torosu_cli' / 'target'
        ))
        candidates = [
            target_root / triple / 'release' / 'torosu-cli.exe'
            for triple in ('x86_64-pc-windows-msvc', 'x86_64-pc-windows-gnu')
        ]
        candidates.append(target_root / 'release' / 'torosu-cli.exe')
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        'Built Torosu CLI was not found. Build engines/torosu_cli in release mode '
        'or set MANIALAB_TOROSU_CLI to its executable.'
    )


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def archive_payload_inventory(directory):
    """Inventory the final portable directory before its self-referencing manifest exists."""
    directory = Path(directory)
    if directory.is_symlink() or directory.is_junction() or not directory.is_dir():
        raise ValueError('Portable package directory must be a real directory')
    root = directory.resolve()
    files = {}
    directories = {'ManiaLab/'}
    pending = [directory]
    while pending:
        current = pending.pop()
        if not current.resolve().is_relative_to(root):
            raise ValueError(f'Portable package path escapes its root: {current}')
        for path in sorted(current.iterdir()):
            if path.is_symlink() or path.is_junction():
                raise ValueError(f'Portable package must not contain links: {path}')
            resolved = path.resolve()
            if not resolved.is_relative_to(root):
                raise ValueError(f'Portable package path escapes its root: {path}')
            relative = path.relative_to(directory).as_posix()
            posix = PurePosixPath(relative)
            if (not relative or posix.is_absolute() or posix.as_posix() != relative
                    or '..' in posix.parts or '\\' in relative or ':' in relative):
                raise ValueError(f'Portable package has a non-canonical path: {path}')
            archive_path = 'ManiaLab/' + relative
            if path.is_dir():
                directories.add(archive_path + '/')
                pending.append(path)
            elif path.is_file():
                if relative != 'release-manifest.json':
                    files[archive_path] = sha256(resolved)
            else:
                raise ValueError(f'Portable package contains a non-file: {path}')
    folded_paths = [name.casefold() for name in (*files, *directories)]
    if len(folded_paths) != len(set(folded_paths)):
        raise ValueError('Portable package has case-insensitive path collisions')
    return {
        'files': dict(sorted(files.items())),
        'directories': sorted(directories),
    }


def remove_duplicate_parent_torch_cpu_dll(directory):
    """Drop only PyInstaller's verified duplicate of the isolated audio-worker runtime."""
    root = Path(directory)
    if root.is_symlink() or root.is_junction() or not root.is_dir():
        raise ValueError('Portable package directory must be a real directory')
    root = root.resolve()
    parent = root / '_internal/torch_cpu.dll'
    worker = root / '_internal/assets/deep/ManiaLabAudio/_internal/torch/lib/torch_cpu.dll'
    for path in (parent, worker):
        if path.is_symlink() or path.is_junction():
            raise ValueError(f'Portable runtime must not contain links: {path}')
        if not path.resolve().is_relative_to(root):
            raise ValueError(f'Portable runtime path escapes its root: {path}')

    if not parent.exists():
        return dict(removed=False, reason='parent_runtime_not_present')
    if not parent.is_file():
        raise ValueError('Portable app torch_cpu.dll is not a regular file')
    if not worker.is_file():
        return dict(removed=False, reason='audio_worker_runtime_not_present')

    parent_size = parent.stat().st_size
    worker_size = worker.stat().st_size
    parent_sha256 = sha256(parent)
    worker_sha256 = sha256(worker)
    if parent_size != worker_size or parent_sha256 != worker_sha256:
        return dict(removed=False, reason='runtime_identity_differs',
                    parent_bytes=parent_size, parent_sha256=parent_sha256,
                    worker_bytes=worker_size, worker_sha256=worker_sha256)

    parent.unlink()
    return dict(removed=True, reason='identical_audio_worker_runtime',
                path='_internal/torch_cpu.dll', bytes=parent_size, sha256=parent_sha256)


UV_RELEASE = {
    'version': '0.12.1',
    'target': 'x86_64-pc-windows-msvc',
    'archive_name': 'uv-x86_64-pc-windows-msvc.zip',
    'archive_bytes': 19073343,
    'archive_sha256': '8fcb0cb46e1229065e344758980924e569bef5882ef45f46fada8fb24e06b74a',
    'executable_name': 'uv.exe',
    'executable_bytes': 48254464,
    'executable_sha256': 'f537cc65c1791d9d1a022132302b21ecd48cdf0a605a7b345809fbe8af4e807d',
}


def uv_release_identity(release=UV_RELEASE):
    """Return the reviewed upstream archive and extracted executable identity."""
    return {
        'version': release['version'],
        'target': release['target'],
        'archive_url': (
            'https://github.com/astral-sh/uv/releases/download/'
            f"{release['version']}/{release['archive_name']}"
        ),
        'archive_bytes': release['archive_bytes'],
        'archive_sha256': release['archive_sha256'],
        'filename': release['executable_name'],
        'bytes': release['executable_bytes'],
        'sha256': release['executable_sha256'],
    }


def verify_uv_binary(path, *, release=UV_RELEASE, check_version=True):
    """Verify the pinned uv executable bytes and optionally its reported target."""
    path = Path(path)
    identity = uv_release_identity(release)
    if not path.is_file() or path.stat().st_size != identity['bytes']:
        raise ValueError('uv executable size differs from the pinned release identity')
    if sha256(path) != identity['sha256']:
        raise ValueError('uv executable checksum differs from the pinned release identity')
    if check_version:
        result = subprocess.run(
            [str(path), '--version'], check=True, capture_output=True, text=True, timeout=30
        )
        output = result.stdout.strip()
        if not output.startswith(f"uv {identity['version']} ") or identity['target'] not in output:
            raise ValueError('uv executable reports an unexpected version or target')
    return identity


def download_uv_binary(destination, *, release=UV_RELEASE, opener=None):
    """Fetch only the reviewed Windows release archive and extract its verified uv.exe."""
    destination = Path(destination)
    identity = uv_release_identity(release)
    open_url = opener or urllib.request.urlopen
    with open_url(identity['archive_url'], timeout=60) as response:
        archive_bytes = response.read(identity['archive_bytes'] + 1)
    if len(archive_bytes) != identity['archive_bytes']:
        raise ValueError('uv release archive size differs from the pinned identity')
    if hashlib.sha256(archive_bytes).hexdigest() != identity['archive_sha256']:
        raise ValueError('uv release archive checksum differs from the pinned identity')
    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            matches = [entry for entry in archive.infolist()
                if entry.filename == release['executable_name'] and not entry.is_dir()]
            if len(matches) != 1 or matches[0].file_size != identity['bytes']:
                raise ValueError('uv release archive has an unexpected executable inventory')
            executable_bytes = archive.read(matches[0])
    except zipfile.BadZipFile as exc:
        raise ValueError('uv release archive is not a valid ZIP') from exc
    if hashlib.sha256(executable_bytes).hexdigest() != identity['sha256']:
        raise ValueError('uv executable checksum differs from the pinned release identity')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as stream:
        stream.write(executable_bytes)
    return verify_uv_binary(destination, release=release)


def worker_sources(root):
    return {name: sha256(Path(root)/name) for name in
            ('scripts/separate_audio.py', 'scripts/separate_six.py',
             'scripts/worker_lifetime.py')}


def validate_piano_model_metadata(root):
    from manialab.piano import MODEL_BYTES, MODEL_SHA256

    root = Path(root)
    manifest = root/'assets/piano-model.json'
    if not manifest.is_file():
        raise ValueError('Piano model metadata is missing')
    identity = json.loads(manifest.read_text(encoding='utf-8'))
    expected = dict(
        name='High-resolution Piano Transcription with Pedals by Regressing Onsets and Offsets Times',
        authors=['Qiuqiang Kong', 'Bochen Li', 'Xuchen Song', 'Yuan Wan', 'Yuxuan Wang'],
        model_record='https://zenodo.org/records/4034264',
        upstream_checkpoint_url='https://zenodo.org/api/records/4034264/files/CRNN_note_F1=0.9677_pedal_F1=0.9186.pth/content',
        upstream_checkpoint_bytes=171966578,
        upstream_checkpoint_md5='22b961b77c1878239fec963362097045',
        upstream_checkpoint_sha256='c3fa9730725bf4a762f1c14bc80cd5986eacda01b026f5a4a2525cd607876141',
        source_commit='0226e74cbc805660e34bbd6a8fed2083890ebb88',
        source_repository='https://github.com/qiuqiangkong/piano_transcription_inference',
        source_archive_url='https://codeload.github.com/qiuqiangkong/piano_transcription_inference/zip/0226e74cbc805660e34bbd6a8fed2083890ebb88',
        source_archive_bytes=411788,
        source_archive_sha256='ac7062720a03feb965ffc9e48e6246497c415d90a60780ea98206fb89cbff7e7',
        license='CC-BY-4.0',
        license_file='licenses/PianoRegression-CC-BY-4.0.txt',
        license_sha256='9e5f1b3c610b9c2da5c313bf81d577a7d1acec686bdb0384edefa6df0f90cd94',
        modification='Fixed batch-1, 10-second ONNX graph exported from the verified original weights; no fine-tuning. ManiaLab provides overlap stitching and release provenance.',
        filename='piano-regression.onnx',
        sha256=MODEL_SHA256,
        bytes=MODEL_BYTES,
        sample_rate=16000,
        input_samples=160000,
        export=dict(torch='2.9.1+cpu', onnx='1.19.1', numpy='2.3.5', opset=17),
        intended_source='isolated piano',
        default_enabled=False,
        research_validation='docs/piano-acoustic-research.md',
    )
    if identity != expected:
        raise ValueError('Piano model identity differs from the reviewed release contract')
    license_path = root/identity['license_file']
    if not license_path.is_file() or sha256(license_path) != identity['license_sha256']:
        raise ValueError('Piano model license/attribution evidence is missing or changed')
    return identity


def verify_piano_model(root):
    """Verify the required optional piano graph and its source/license identity."""
    root = Path(root)
    identity = validate_piano_model_metadata(root)
    from manialab.piano import piano_model_path
    model = piano_model_path(root)
    if not model.is_file():
        raise ValueError('Required piano model is missing; run scripts/fetch_piano_model.py')
    if model.stat().st_size != identity['bytes'] or sha256(model) != identity['sha256']:
        raise ValueError('Piano model size or checksum differs from the verified export')
    return identity


def verify_worker(root, directory):
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('worker_sources') != worker_sources(root):
        raise ValueError('Audio worker sources changed or are unrecorded; rebuild scripts/build_audio_worker.py')
    if manifest.get('worker_sha256') != sha256(directory/'ManiaLabAudio/ManiaLabAudio.exe'):
        raise ValueError('Audio worker executable does not match its build manifest')
    verify_worker_inventory(directory/'ManiaLabAudio', manifest.get('worker_files'))
    return manifest


def verify_guitar_model(root):
    """Verify an optional graph and its actual upstream license declarations."""
    from manialab.guitar import CHECKPOINT_SHA256, MODEL_SHA256, OUTPUTS, THRESHOLDS
    root = Path(root)
    model = root/'assets/deep/guitar-fl.onnx'
    if not model.exists():
        return None
    manifest = root/'assets/guitar-model.json'
    if not manifest.is_file():
        raise ValueError('Guitar model metadata is missing')
    identity = json.loads(manifest.read_text(encoding='utf-8'))
    expected = dict(filename='guitar-fl.onnx',sha256=MODEL_SHA256,
        upstream_checkpoint_sha256=CHECKPOINT_SHA256,license='MIT',
        model_revision='b7bec65a2b860aca72856b0feef58b5df407b777',
        source_commit='0226e74cbc805660e34bbd6a8fed2083890ebb88',
        sample_rate=16000,input_samples=160000,output_names=list(OUTPUTS),thresholds=THRESHOLDS)
    if any(identity.get(key) != value for key,value in expected.items()):
        raise ValueError('Guitar model identity differs from the verified runtime contract')
    if any(identity.get(key) is not False for key in
           ('default_enabled','predicted_releases_default','normalization')):
        raise ValueError('Guitar model must preserve explicit opt-in and unchanged input gain')
    if not model.is_file() or sha256(model) != MODEL_SHA256:
        raise ValueError('Guitar model checksum differs from the verified export')
    for field, name in (
        ('license','HFGuitar-Model-Card.md'),
        ('source_license_declaration','HFGuitar-Source-Setup.py.txt'),
        ('notice','HFGuitar-NOTICE.txt')):
        path = 'licenses/'+name
        expected_sha = identity.get(field+'_sha256')
        if (identity.get(field+'_file') != path or not isinstance(expected_sha,str)
                or len(expected_sha) != 64 or not (root/path).is_file()
                or sha256(root/path) != expected_sha):
            raise ValueError('Guitar license/attribution evidence is missing or changed: '+name)
    if (identity['license_sha256'] != 'e5717f0ce6570ecc9ad961e0ceaf6ab9c56f061eb497650132da7b4ceee3c2d8'
            or identity['source_license_declaration_sha256'] != '3d6fcb0cace324891df2eac75104d8bedabef9e38ab313eb7ed380b89f10eb7d'):
        raise ValueError('Guitar upstream license declarations differ from the reviewed revisions')
    return identity


def verify_instrument_worker(root, directory):
    from manialab.instrument_bundle import MODELS, runtime_identity, verify_model, verify_source
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('worker_sources') != runtime_identity(root):
        raise ValueError('Instrument worker sources changed; rebuild scripts/build_instrument_worker.py')
    executable = directory/'ManiaLabInstrument/ManiaLabInstrument.exe'
    if manifest.get('worker_sha256') != sha256(executable):
        raise ValueError('Instrument worker executable changed')
    verify_worker_inventory(executable.parent, manifest.get('worker_files'))
    if manifest.get('portable_runtime_verified') is not True:
        raise ValueError('Instrument worker requires successful packaged real-audio parity checks')
    if set(manifest.get('verified_models',[])) != set(MODELS):
        raise ValueError('Packaged instrument checks must cover both bundled weights')
    verification_path = directory/'verification.json'
    if not verification_path.is_file() or manifest.get('verification_sha256') != sha256(verification_path):
        raise ValueError('Instrument real-audio verification evidence is missing or changed')
    verification = json.loads(verification_path.read_text(encoding='utf-8'))
    if (verification.get('worker_sha256') != manifest['worker_sha256']
            or verification.get('worker_sources') != manifest['worker_sources']
            or verification.get('worker_files') != manifest['worker_files']
            or verification.get('models') != MODELS
            or verification.get('portable_runtime_verified') is not True):
        raise ValueError('Instrument verification belongs to another build')
    cases = verification.get('cases',[])
    if (len(cases) != 4 or {(c['model'],c['allow_predicted_releases']) for c in cases}
            != {(model,release) for model in MODELS for release in (False,True)}
            or not all(c.get('raw_evidence_equal') is True and c.get('cache_reused') is True for c in cases)):
        raise ValueError('Instrument verification must cover both models, release modes and cache')
    if verify_source(directory/'source') != manifest['source_files']:
        raise ValueError('Instrument source bundle changed')
    for model in MODELS:
        verify_model(directory/'checkpoints',model)
    return manifest
