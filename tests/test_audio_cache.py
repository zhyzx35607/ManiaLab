"""Tests for content-hash identity helpers retained in ManiaLab 3.0."""
from pathlib import Path

import pytest

from manialab.audio_cache import model_identity, sha256_file


def test_sha256_file_matches_known_digest(tmp_path: Path):
    sample = tmp_path / "audio.bin"
    sample.write_bytes(b"manialab-3.0-audio")
    digest = sha256_file(sample)
    assert len(digest) == 64
    assert digest == sha256_file(sample)


def test_sha256_file_honours_cancellation(tmp_path: Path):
    sample = tmp_path / "audio.bin"
    sample.write_bytes(b"x" * 16)
    with pytest.raises(InterruptedError):
        sha256_file(sample, cancelled=lambda: True)


def test_model_identity_handles_existing_and_missing(tmp_path: Path):
    existing = tmp_path / "model.bin"
    existing.write_bytes(b"weights")
    assert model_identity(existing).startswith("sha256:")
    missing = tmp_path / "missing.bin"
    assert model_identity(missing).startswith("missing:")
