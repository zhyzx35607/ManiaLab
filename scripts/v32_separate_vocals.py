"""Explicit-weight V32 worker using the isolated V32 Python environment."""
from __future__ import annotations

if __name__ == "__main__":
    from worker_lifetime import watch_parent
    watch_parent()

import argparse
from pathlib import Path

from separate_audio import separate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1 or args.threads > 64:
        parser.error("--threads must be between 1 and 64")
    if not args.model.is_file():
        raise FileNotFoundError(f"Explicit Demucs checkpoint is missing: {args.model}")
    separate(
        args.source,
        args.output,
        args.model,
        threads=args.threads,
        algorithm_revision=2,
        allow_download=False,
    )


if __name__ == "__main__":
    main()
