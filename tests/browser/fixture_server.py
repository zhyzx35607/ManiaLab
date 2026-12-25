"""Minimal offline fixture HTTP server for ManiaLab 3.0 Playwright E2E tests.

Uses the REAL 5-stem spectral fallback + semantic score + native 6-10K compiler
+ /agent-generate + /batch/agent-generate pipeline, with a mock transport ONLY
for the settings drawer's "Test LLM" button so tests never touch the network.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import tempfile

from werkzeug.serving import make_server

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from manialab.server import create_app


def _mock_llm_test_transport(_endpoint, body, _cfg):
    return {
        "choices": [{"message": {"content": '{"ok": true, "message": "fixture ready"}'}}],
        "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
        "model": body.get("model", "fixture"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8977)
    args = parser.parse_args()
    tmp_dir = Path(tempfile.mkdtemp(prefix="manialab-v3-fixture-"))
    app = create_app(REPO_ROOT, tmp_dir)
    app.extensions["llm_test_transport"] = _mock_llm_test_transport
    server = make_server("127.0.0.1", args.port, app, threaded=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
