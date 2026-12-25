"""Content identity helpers without legacy Basic Pitch activation caches."""
import hashlib
from pathlib import Path


_SHA256_CHUNK_SIZE = 1024 * 1024


def model_identity(path, cancelled=None):
    """Use model bytes when available; keep synthetic/cache-only paths stable."""
    path = Path(path)
    if path.is_file():
        return "sha256:" + sha256_file(path, cancelled)
    return "missing:" + str(path.resolve())


def sha256_file(path, cancelled=None):
    """Hash a file incrementally without copying its full contents into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            if cancelled is not None and cancelled():
                raise InterruptedError("已取消音频校验")
            chunk = stream.read(_SHA256_CHUNK_SIZE)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)
