import ast
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

from scripts import build_provenance
from scripts.build_provenance import sha256, verify_worker, worker_sources
from scripts.package_assets import MAPPER_INSTALLER_FILES, capabilities
from scripts.worker_inventory import worker_inventory


def test_source_snapshot_paths_deduplicates_installer_python_files(tmp_path):
    assets = tmp_path / 'assets'
    assets.mkdir()
    installer_scripts = [name for name in MAPPER_INSTALLER_FILES if name.endswith('.py')]
    for name in installer_scripts:
        (assets / name).write_text('# synthetic installer source', encoding='utf-8')

    for profile in ('workbench',):
        paths = build_provenance.source_snapshot_paths(tmp_path, capabilities(profile))
        keys = [path.relative_to(tmp_path).as_posix() for path in paths]
        assert len(keys) == len(set(keys))
        for name in installer_scripts:
            assert keys.count(f'assets/{name}') == 1






def test_torosu_cli_binary_lookup_honors_target_and_explicit_path(tmp_path):
    root = tmp_path / 'repo'
    target = tmp_path / 'cargo-target'
    binary = target / 'x86_64-pc-windows-gnu' / 'release' / 'torosu-cli.exe'
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b'torosu')

    assert build_provenance.torosu_cli_binary(
        root, environment={'CARGO_TARGET_DIR': str(target)},
    ) == binary.resolve()
    assert build_provenance.torosu_cli_binary(
        root, environment={'MANIALAB_TOROSU_CLI': str(binary)},
    ) == binary.resolve()


@pytest.mark.parametrize(('profile', 'includes_deep_lock'), (
    ('workbench', False),
))
def test_build_source_snapshot_hashes_profile_dependency_locks(
        tmp_path, profile, includes_deep_lock):
    lock_contents = {
        'requirements-lock.txt': b'core lock fixture',
        'requirements-deep-lock.txt': b'deep lock fixture',
    }
    lock_paths = {}
    for name, contents in lock_contents.items():
        path = tmp_path / name
        path.write_bytes(contents)
        lock_paths[path.resolve()] = name

    build_script = Path(build_provenance.__file__).resolve().parents[1] / 'scripts' / 'build_windows.py'
    source = ast.parse(build_script.read_text(encoding='utf-8'))
    function = next(
        node for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name == 'source_snapshot'
    )

    def synthetic_sha256(path):
        path = Path(path)
        if path in lock_paths:
            return build_provenance.sha256(path)
        return 'a' * 64

    namespace = {
        'ROOT': tmp_path,
        'enabled': capabilities(profile),
        'source_snapshot_paths': build_provenance.source_snapshot_paths,
        'sha256': synthetic_sha256,
    }
    module = ast.Module(body=[function], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), 'source-snapshot-only', 'exec'), namespace)
    snapshot = namespace['source_snapshot']()

    assert snapshot['requirements-lock.txt'] == build_provenance.sha256(
        tmp_path / 'requirements-lock.txt'
    )
    if includes_deep_lock:
        assert snapshot['requirements-deep-lock.txt'] == build_provenance.sha256(
            tmp_path / 'requirements-deep-lock.txt'
        )
    else:
        assert 'requirements-deep-lock.txt' not in snapshot




def test_archive_payload_inventory_covers_final_tree_except_root_manifest(tmp_path):
    package = tmp_path / 'ManiaLab'
    runtime = package / '_internal' / 'runtime.dll'
    guide = package / 'docs' / 'release-manifest.json'
    runtime.parent.mkdir(parents=True)
    guide.parent.mkdir(parents=True)
    runtime.write_bytes(b'runtime')
    guide.write_bytes(b'nested manifest is ordinary payload')
    (package / 'release-manifest.json').write_bytes(b'self reference is excluded')

    inventory = build_provenance.archive_payload_inventory(package)

    assert inventory == {
        'files': {
            'ManiaLab/_internal/runtime.dll': hashlib.sha256(b'runtime').hexdigest(),
            'ManiaLab/docs/release-manifest.json': hashlib.sha256(
                b'nested manifest is ordinary payload'
            ).hexdigest(),
        },
        'directories': ['ManiaLab/', 'ManiaLab/_internal/', 'ManiaLab/docs/'],
    }












@pytest.mark.parametrize('escape', ['link', 'resolved_path'])
def test_archive_payload_inventory_rejects_links_and_resolved_escapes(
    tmp_path, monkeypatch, escape
):
    package = tmp_path / 'ManiaLab'
    package.mkdir()
    payload = package / 'runtime.dll'
    payload.write_bytes(b'runtime')

    if escape == 'link':
        original_is_symlink = Path.is_symlink

        def mark_payload_link(path):
            return path == payload or original_is_symlink(path)

        monkeypatch.setattr(Path, 'is_symlink', mark_payload_link)
        message = 'must not contain links'
    else:
        original_resolve = Path.resolve
        outside = tmp_path / 'outside' / 'runtime.dll'

        def resolve_outside_payload(path, *args, **kwargs):
            if path == payload:
                return outside
            return original_resolve(path, *args, **kwargs)

        monkeypatch.setattr(Path, 'resolve', resolve_outside_payload)
        message = 'escapes its root'

    with pytest.raises(ValueError, match=message):
        build_provenance.archive_payload_inventory(package)




def test_packaging_rejects_stale_worker_sources_and_executable(tmp_path):
    scripts = tmp_path/'scripts'
    scripts.mkdir()
    for name in ('separate_audio.py', 'separate_six.py', 'worker_lifetime.py'):
        (scripts/name).write_text('# original', encoding='utf-8')
    directory = tmp_path/'assets/deep'
    worker = directory/'ManiaLabAudio/ManiaLabAudio.exe'
    worker.parent.mkdir(parents=True)
    worker.write_bytes(b'original executable')
    manifest = directory/'manifest.json'
    manifest.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='unrecorded'):
        verify_worker(tmp_path, directory)
    identity = dict(worker_sources=worker_sources(tmp_path), worker_sha256=sha256(worker),
        worker_files=worker_inventory(worker.parent))
    manifest.write_text(json.dumps(identity), encoding='utf-8')
    assert verify_worker(tmp_path, directory) == identity
    (scripts/'separate_audio.py').write_text('# float input fix', encoding='utf-8')
    with pytest.raises(ValueError, match='sources changed'):
        verify_worker(tmp_path, directory)
    (scripts/'separate_audio.py').write_text('# original', encoding='utf-8')
    (scripts/'separate_six.py').write_text('# six-source change', encoding='utf-8')
    with pytest.raises(ValueError, match='sources changed'):
        verify_worker(tmp_path, directory)
    (scripts/'separate_six.py').write_text('# original', encoding='utf-8')
    worker.write_bytes(b'old executable')
    with pytest.raises(ValueError, match='executable'):
        verify_worker(tmp_path, directory)




def test_uv_download_checks_pinned_archive_binary_and_reported_target(tmp_path, monkeypatch):
    executable = b'synthetic uv executable'
    archive_bytes = io.BytesIO()
    with zipfile.ZipFile(archive_bytes, 'w') as archive:
        archive.writestr('uv.exe', executable)
    archive_bytes = archive_bytes.getvalue()
    release = {
        'version': '1.2.3',
        'target': 'x86_64-pc-windows-msvc',
        'archive_name': 'uv-test.zip',
        'archive_bytes': len(archive_bytes),
        'archive_sha256': hashlib.sha256(archive_bytes).hexdigest(),
        'executable_name': 'uv.exe',
        'executable_bytes': len(executable),
        'executable_sha256': hashlib.sha256(executable).hexdigest(),
    }
    monkeypatch.setattr(
        build_provenance.subprocess,
        'run',
        lambda *args, **kwargs: SimpleNamespace(stdout='uv 1.2.3 (commit x86_64-pc-windows-msvc)'),
    )
    destination = tmp_path / 'inputs' / 'uv.exe'
    identity = build_provenance.download_uv_binary(
        destination,
        release=release,
        opener=lambda url, timeout: io.BytesIO(archive_bytes),
    )

    assert destination.read_bytes() == executable
    assert identity['version'] == '1.2.3'
    assert identity['archive_sha256'] == release['archive_sha256']
    assert identity['sha256'] == release['executable_sha256']


def test_uv_download_rejects_wrong_archive_or_executable(tmp_path):
    executable = b'synthetic uv executable'
    archive_bytes = io.BytesIO()
    with zipfile.ZipFile(archive_bytes, 'w') as archive:
        archive.writestr('uv.exe', executable)
    archive_bytes = archive_bytes.getvalue()
    release = {
        'version': '1.2.3',
        'target': 'x86_64-pc-windows-msvc',
        'archive_name': 'uv-test.zip',
        'archive_bytes': len(archive_bytes),
        'archive_sha256': '0' * 64,
        'executable_name': 'uv.exe',
        'executable_bytes': len(executable),
        'executable_sha256': hashlib.sha256(executable).hexdigest(),
    }
    with pytest.raises(ValueError, match='archive checksum'):
        build_provenance.download_uv_binary(
            tmp_path / 'uv.exe', release=release,
            opener=lambda url, timeout: io.BytesIO(archive_bytes),
        )

    release['archive_sha256'] = hashlib.sha256(archive_bytes).hexdigest()
    release['executable_sha256'] = '1' * 64
    with pytest.raises(ValueError, match='executable checksum'):
        build_provenance.download_uv_binary(
            tmp_path / 'uv.exe', release=release,
            opener=lambda url, timeout: io.BytesIO(archive_bytes),
        )
