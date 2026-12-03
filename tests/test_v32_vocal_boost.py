import hashlib
import json
from types import SimpleNamespace
import urllib.error

import numpy as np
import pytest
from scipy.io import wavfile

from manialab import v32_vocal_boost as boost
from scripts import build_provenance
from scripts.package_assets import capabilities


@pytest.fixture(autouse=True)
def _isolate_model_environment(monkeypatch):
    for name in ("MANIALAB_DEMUCS_MODEL", "MANIALAB_OFFLINE", "HF_HUB_OFFLINE",
                 "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name, raising=False)


def _fake_decode(_source, destination, *, sample_rate, progress, cancelled):
    assert not cancelled()
    t = np.arange(sample_rate, dtype=np.float32) / sample_rate
    center = 0.35 * np.sin(2 * np.pi * 900 * t)
    side = 0.2 * np.sin(2 * np.pi * 180 * t)
    samples = np.column_stack((center + side, center - side)).astype(np.float32)
    wavfile.write(destination, sample_rate, samples)
    progress(4, "fixture decode")


def _source(tmp_path):
    source = tmp_path / "source.wav"
    source.write_bytes(b"original user audio bytes")
    return source, hashlib.sha256(source.read_bytes()).hexdigest()


def test_dsp_feed_is_cached_and_does_not_modify_original(tmp_path, monkeypatch):
    source, source_hash = _source(tmp_path)
    calls = []
    monkeypatch.setattr(boost, "_decode_stereo", lambda *args, **kwargs: (
        calls.append(args[1]) or _fake_decode(*args, **kwargs)
    ))
    cache = tmp_path / "project-audio-work"

    first = boost.prepare_vocal_boost(
        source, mode="dsp", cache_root=cache, output_dir=tmp_path / "job-1",
        resources=tmp_path / "resources", python=None, gap_fill=True,
    )
    assert first.inference_path != source
    assert first.sample_rate == 22050
    assert first.report == {
        "requested_mode": "dsp", "effective_mode": "dsp", "cache_hit": False,
        "separation_seconds": 0.0, "fallback_reason": None,
        "audio_sha256": source_hash,
    }
    assert set(first.stems) == {"vocals"}
    assert first.stems["vocals"].dtype == np.float32
    assert first.stems["vocals"].ndim == 1
    assert first.stems["vocals"].size == 22050
    rate, feed = wavfile.read(first.inference_path)
    assert rate == 22050
    assert feed.dtype == np.int16 and feed.shape == (22050, 2)
    assert float(np.max(np.abs(feed.astype(np.float32) / 32767))) <= 0.950001

    second = boost.prepare_vocal_boost(
        source, mode="dsp", cache_root=cache, output_dir=tmp_path / "job-2",
        resources=tmp_path / "resources", python=None, gap_fill=True,
    )
    assert second.report["cache_hit"] is True
    assert second.inference_path == first.inference_path
    assert len(calls) == 1
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash


def test_off_mode_keeps_original_inference_path_but_returns_gap_fill_reference(
    tmp_path, monkeypatch,
):
    source, source_hash = _source(tmp_path)
    monkeypatch.setattr(boost, "_decode_stereo", _fake_decode)
    result = boost.prepare_vocal_boost(
        source, mode="off", cache_root=tmp_path / "cache",
        output_dir=tmp_path / "job", resources=tmp_path / "resources",
        python=None, gap_fill=True,
    )
    assert result.inference_path == source.resolve()
    assert set(result.stems) == {"vocals"}
    assert result.report["effective_mode"] == "off"
    assert result.report["audio_sha256"] == source_hash

    no_gap = boost.prepare_vocal_boost(
        source, mode="off", cache_root=tmp_path / "cache",
        output_dir=tmp_path / "job", resources=tmp_path / "resources",
        python=None, gap_fill=False,
    )
    assert no_gap.inference_path == source.resolve()
    assert no_gap.stems == {}


def test_missing_checkpoint_falls_back_to_dsp_without_network_or_source_changes(
    tmp_path, monkeypatch,
):
    source, source_hash = _source(tmp_path)
    monkeypatch.setattr(boost, "_decode_stereo", _fake_decode)
    monkeypatch.setattr(boost, "_demucs_model", lambda *_, **__: (None, ["offline: no checkpoint"]))
    result = boost.prepare_vocal_boost(
        source, mode="demucs", cache_root=tmp_path / "cache",
        output_dir=tmp_path / "job", resources=tmp_path / "resources",
        python=tmp_path / "missing-python.exe", gap_fill=True,
    )
    assert result.report["requested_mode"] == "demucs"
    assert result.report["effective_mode"] == "dsp_fallback"
    assert "offline" in result.report["fallback_reason"]
    assert set(result.stems) == {"vocals"}
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash


def test_verified_demucs_stems_are_cached_and_mixed_separately_from_original(
    tmp_path, monkeypatch,
):
    source, source_hash = _source(tmp_path)
    monkeypatch.setattr(boost, "_demucs_model", lambda *_, **__: (tmp_path / "weights.pt", []))
    worker_calls = []

    def fake_worker(_source_wave, destination, _model, **_kwargs):
        destination.mkdir(parents=True, exist_ok=True)
        names = ("drums", "bass", "other", "vocals")
        sources = {}
        for index, name in enumerate(names, start=1):
            path = destination / f"{name}.npy"
            np.save(path, np.full(22050, index / 10, dtype=np.float32), allow_pickle=False)
            sources[name] = path.name
        report = {"model_sha256": boost.MODEL_SHA256, "sources": sources,
                  "elapsed_seconds": 2.75}
        (destination / "separation.json").write_text(json.dumps(report), encoding="utf-8")
        worker_calls.append(1)
        return report

    monkeypatch.setattr(boost, "_run_demucs_worker", fake_worker)
    monkeypatch.setattr(boost, "_decode_stereo", _fake_decode)
    cache = tmp_path / "audio-work"
    first = boost.prepare_vocal_boost(
        source, mode="demucs", cache_root=cache, output_dir=tmp_path / "job-1",
        resources=tmp_path / "resources", python=tmp_path / "python.exe", gap_fill=True,
    )
    assert first.report["effective_mode"] == "demucs"
    assert first.report["cache_hit"] is False
    assert first.report["separation_seconds"] == 2.75
    assert set(first.stems) == {"vocals", "drums", "bass", "other"}
    expected_mono = 1.35 * .4 + .50 * .1 + .15 * .2 + .65 * .3
    rate, mixed = wavfile.read(first.inference_path)
    assert rate == 22050 and mixed.shape == (22050, 2) and mixed.dtype == np.int16
    normalized = mixed.astype(np.float32) / 32767
    assert np.allclose(normalized[:, 0], expected_mono, atol=1 / 32767)
    assert np.allclose(normalized[:, 1], expected_mono, atol=1 / 32767)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash

    second = boost.prepare_vocal_boost(
        source, mode="demucs", cache_root=cache, output_dir=tmp_path / "job-2",
        resources=tmp_path / "resources", python=tmp_path / "python.exe", gap_fill=True,
    )
    assert second.report["cache_hit"] is True
    assert second.inference_path == first.inference_path
    assert len(worker_calls) == 1
    assert second.stems["vocals"].shape == (22050,)


def test_demucs_mix_uses_independent_piano_instead_of_double_counting_other():
    stems = {
        "vocals": np.full(8, 0.4, dtype=np.float32),
        "drums": np.full(8, 0.1, dtype=np.float32),
        "bass": np.full(8, 0.2, dtype=np.float32),
        "other": np.full(8, 0.3, dtype=np.float32),
        "piano": np.full(8, 0.5, dtype=np.float32),
    }

    mixed = boost._mix_demucs(stems)

    assert np.allclose(mixed, 1.35 * 0.4 + 0.50 * 0.1 + 0.15 * 0.2 + 0.65 * 0.5)


def test_demucs_mix_rejects_an_independent_piano_with_a_different_length():
    stems = {
        name: np.ones(8, dtype=np.float32)
        for name in boost.SOURCES
    }
    stems["piano"] = np.ones(7, dtype=np.float32)

    with pytest.raises(ValueError, match="piano 声部无效或长度不一致"):
        boost._mix_demucs(stems)


def test_vocal_gap_feed_uses_vocals_and_drums_and_writes_pcm16_wav(tmp_path):
    vocals = np.full(16, 0.5, dtype=np.float32)
    drums = np.full(16, 0.2, dtype=np.float32)
    destination = boost.write_vocal_gap_feed(
        {"vocals": vocals, "drums": drums}, output_path=tmp_path / "gap.wav",
    )
    rate, feed = wavfile.read(destination)
    assert rate == 22050
    assert feed.shape == (16, 2)
    assert feed.dtype == np.int16
    assert np.allclose(feed.astype(np.float32) / 32767, 0.53, atol=1 / 32767)
    assert np.all(vocals == 0.5) and np.all(drums == 0.2)


def test_workbench_source_snapshot_includes_only_small_worker_scripts(tmp_path):
    root = tmp_path / "repo"
    for name in build_provenance.V32_VOCAL_WORKER_FILES:
        path = root / "scripts" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# worker", encoding="utf-8")
    paths = build_provenance.source_snapshot_paths(root, capabilities("workbench"))
    names = {path.relative_to(root).as_posix() for path in paths}
    assert {f"scripts/{name}" for name in build_provenance.V32_VOCAL_WORKER_FILES} <= names
    assert "assets/deep/hdemucs_high_trained.pt" not in names


def test_packaged_v32_worker_resource_inventory_rejects_checkpoint(tmp_path):
    source = tmp_path / "repo"
    packaged = tmp_path / "bundle" / "scripts"
    packaged.mkdir(parents=True)
    for name in build_provenance.V32_VOCAL_WORKER_FILES:
        source_path = source / "scripts" / name
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_text(name, encoding="utf-8")
        (packaged / name).write_text(name, encoding="utf-8")
    identity = build_provenance.verify_v32_vocal_worker_files(source, packaged)
    assert set(identity) == set(build_provenance.V32_VOCAL_WORKER_FILES)

    (packaged / "hdemucs_high_trained.pt").write_bytes(b"not bundled")
    with pytest.raises(ValueError, match="resources differ"):
        build_provenance.verify_v32_vocal_worker_files(source, packaged)


class _FakeResponse:
    def __init__(self, payload, *, chunk_size=7):
        self.payload = payload
        self.chunk_size = chunk_size
        self.offset = 0

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, size=-1):
        if self.offset >= len(self.payload):
            return b""
        size = min(size, self.chunk_size)
        chunk = self.payload[self.offset:self.offset + size]
        self.offset += len(chunk)
        return chunk


def test_model_downloader_hashes_stream_and_atomically_publishes(tmp_path, monkeypatch):
    payload = b"small fake pinned checkpoint"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(boost, "DEMUCS_MODEL_BYTES", len(payload))
    monkeypatch.setattr(boost, "MODEL_SHA256", digest)
    calls = []

    def opener(url, *, timeout):
        calls.append((url, timeout))
        return _FakeResponse(payload)

    destination = tmp_path / "data" / "models" / "demucs" / "hdemucs_high_trained.pt"
    result = boost._download_demucs_weights(
        destination, progress=lambda *_args: None, cancelled=lambda: False, opener=opener,
    )
    assert result == destination
    assert destination.read_bytes() == payload
    assert calls == [(boost.DEMUCS_MODEL_URL, 15.0)]
    assert not list(destination.parent.glob("*.pending"))


def test_model_downloader_rejects_hash_and_cleans_pending_file(tmp_path, monkeypatch):
    payload = b"not the pinned model"
    monkeypatch.setattr(boost, "DEMUCS_MODEL_BYTES", len(payload))
    monkeypatch.setattr(boost, "MODEL_SHA256", "0" * 64)
    destination = tmp_path / "models" / "demucs" / "hdemucs_high_trained.pt"
    with pytest.raises(ValueError, match="SHA-256"):
        boost._download_demucs_weights(
            destination, progress=lambda *_args: None, cancelled=lambda: False,
            opener=lambda *_args, **_kwargs: _FakeResponse(payload),
        )
    assert not destination.exists()
    assert not list(destination.parent.glob("*.pending"))


def test_model_downloader_cancellation_removes_partial_checkpoint(tmp_path, monkeypatch):
    payload = b"large in test, streamed in chunks"
    monkeypatch.setattr(boost, "DEMUCS_MODEL_BYTES", len(payload))
    monkeypatch.setattr(boost, "MODEL_SHA256", hashlib.sha256(payload).hexdigest())
    checks = 0

    def cancelled():
        nonlocal checks
        checks += 1
        return checks >= 3

    destination = tmp_path / "models" / "demucs" / "hdemucs_high_trained.pt"
    with pytest.raises(InterruptedError):
        boost._download_demucs_weights(
            destination, progress=lambda *_args: None, cancelled=cancelled,
            opener=lambda *_args, **_kwargs: _FakeResponse(payload, chunk_size=3),
        )
    assert not destination.exists()
    assert not list(destination.parent.glob("*.pending"))


def test_model_downloader_total_timeout_removes_partial_checkpoint(tmp_path, monkeypatch):
    ticks = iter([0.0, 0.0, 0.1, 2.0])
    monkeypatch.setattr(boost, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    destination = tmp_path / "hdemucs_high_trained.pt"
    with pytest.raises(TimeoutError, match="权重下载超过时限"):
        boost._download_demucs_weights(
            destination, progress=lambda *_args: None, cancelled=lambda: False,
            timeout=1.0, opener=lambda *_args, **_kwargs: _FakeResponse(b"partial result"),
        )
    assert not destination.exists()
    assert not list(destination.parent.glob("*.pending"))


@pytest.mark.parametrize("failure", ["network", "hash"])
def test_demucs_download_failure_falls_back_to_dsp(tmp_path, monkeypatch, failure):
    source, source_hash = _source(tmp_path)
    monkeypatch.setattr(boost, "_decode_stereo", _fake_decode)

    def open_checkpoint(*_args, **_kwargs):
        if failure == "network":
            raise urllib.error.URLError("offline")
        return _FakeResponse(b"bad checkpoint")

    monkeypatch.setattr(boost.urllib.request, "urlopen", open_checkpoint)
    monkeypatch.setattr(boost, "DEMUCS_MODEL_BYTES", len(b"bad checkpoint"))
    model_cache_root = tmp_path / "user-data" / "models" / "demucs"
    result = boost.prepare_vocal_boost(
        source,
        mode="demucs",
        cache_root=tmp_path / "project" / "audio-work",
        model_cache_root=model_cache_root,
        output_dir=tmp_path / "job",
        resources=tmp_path / "resources",
        python=tmp_path / "python.exe",
        gap_fill=True,
    )
    assert result.report["effective_mode"] == "dsp_fallback"
    assert "按需下载失败" in result.report["fallback_reason"]
    assert not (tmp_path / "resources" / "assets" / "deep" / "hdemucs_high_trained.pt").exists()
    assert not list(model_cache_root.glob("*.pending"))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash


def test_existing_resources_checkpoint_precedes_model_cache_download(tmp_path, monkeypatch):
    model = tmp_path / "resources" / "assets" / "deep" / "hdemucs_high_trained.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"verified test model")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    monkeypatch.setattr(boost, "MODEL_SHA256", digest)
    monkeypatch.setattr(boost, "DEMUCS_MODEL_BYTES", model.stat().st_size)
    monkeypatch.setattr(
        boost.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: pytest.fail("valid resources weight must be reused"),
    )
    result = boost._demucs_model(
        tmp_path / "resources",
        tmp_path / "project" / "audio-work",
        model_cache_root=tmp_path / "user-data" / "models" / "demucs",
        progress=lambda *_args: None,
        cancelled=lambda: False,
    )
    assert result[0] == model.resolve()
    assert not (tmp_path / "user-data" / "models" / "demucs").exists()


def test_missing_model_is_downloaded_only_to_explicit_user_cache(tmp_path, monkeypatch):
    payload = b"mock model downloaded into the user data cache"
    monkeypatch.setattr(boost, "MODEL_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(boost, "DEMUCS_MODEL_BYTES", len(payload))
    monkeypatch.setattr(boost.urllib.request, "urlopen", lambda *_args, **_kwargs: _FakeResponse(payload))
    resources = tmp_path / "resources"
    cache_root = tmp_path / "data" / "projects" / "project-id" / "audio-work"
    user_model_cache = tmp_path / "data" / "models" / "demucs"

    model, _reasons = boost._demucs_model(
        resources,
        cache_root,
        model_cache_root=user_model_cache,
        progress=lambda *_args: None,
        cancelled=lambda: False,
    )

    assert model == (user_model_cache / "hdemucs_high_trained.pt").resolve()
    assert model.read_bytes() == payload
    assert not (resources / "assets" / "deep" / "hdemucs_high_trained.pt").exists()
    assert not list(user_model_cache.glob("*.pending"))


def test_configured_model_is_checked_before_resources_checkpoint(tmp_path, monkeypatch):
    configured = tmp_path / "configured.pt"
    configured.write_bytes(b"configured verified model")
    resource = tmp_path / "resources" / "assets" / "deep" / "hdemucs_high_trained.pt"
    resource.parent.mkdir(parents=True)
    resource.write_bytes(b"other model bytes")
    digest = hashlib.sha256(configured.read_bytes()).hexdigest()
    monkeypatch.setattr(boost, "MODEL_SHA256", digest)
    monkeypatch.setattr(boost, "DEMUCS_MODEL_BYTES", configured.stat().st_size)
    monkeypatch.setenv("MANIALAB_DEMUCS_MODEL", str(configured))

    model, _reasons = boost._demucs_model(
        tmp_path / "resources",
        tmp_path / "data" / "projects" / "project-id",
        model_cache_root=tmp_path / "data" / "models" / "demucs",
        progress=lambda *_args: None,
        cancelled=lambda: False,
    )
    assert model == configured.resolve()


@pytest.mark.parametrize("cache_present", [False, True])
def test_offline_never_downloads_but_uses_existing_user_cache(tmp_path, monkeypatch, cache_present):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(
        boost.urllib.request, "urlopen",
        lambda *_args, **_kwargs: pytest.fail("offline mode must not open a URL"),
    )
    cache_root = tmp_path / "data" / "projects" / "project-id" / "audio-work"
    checkpoint = tmp_path / "data" / "models" / "demucs" / "hdemucs_high_trained.pt"
    if cache_present:
        payload = b"previously downloaded test checkpoint"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(payload)
        monkeypatch.setattr(boost, "MODEL_SHA256", hashlib.sha256(payload).hexdigest())
        monkeypatch.setattr(boost, "DEMUCS_MODEL_BYTES", len(payload))

    model, reasons = boost._demucs_model(
        tmp_path / "resources", cache_root, model_cache_root=None,
        progress=lambda *_args: None, cancelled=lambda: False,
    )
    if cache_present:
        assert model == checkpoint.resolve()
    else:
        assert model is None
        assert "已启用离线模式" in reasons[-1]
        assert not checkpoint.parent.exists()
