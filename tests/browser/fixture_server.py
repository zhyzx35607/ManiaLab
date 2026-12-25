"""Minimal offline fixture HTTP server for ManiaLab 3.0 Playwright E2E tests."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

from werkzeug.serving import make_server

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from manialab.audio_cache import sha256_file
from manialab.domain import Note
from manialab.server import create_app


class _StubEngine:
    def status(self):
        return {
            "available": True,
            "source_available": True,
            "install_available": False,
            "runtime_python": sys.executable,
            "device": {"device": "cpu", "name": "fixture"},
            "models": {"v32-mini": {"available": True}},
            "mapper_styles": [],
            "lora": {"loaded": False, "path": None},
        }


def _install_stub_v32(app):
    app.extensions["v32_engine"] = _StubEngine()
    projects = app.extensions["projects"]

    def fake_factory(pid, options):
        def operation(state, progress, cancelled):
            del cancelled
            progress(40, "Fixture 编排中")
            time.sleep(0.05)
            draw_count = int(options.get("draw_count") or 1)
            keysets = options.get("keysets") or [options.get("keys", 7)]
            audio_file = projects.path(pid) / "files" / state["audio"]
            audio_sha = sha256_file(audio_file)
            tempo = (
                state.get("manual_timing")
                or (state.get("analysis") or {}).get("tempo")
                or state.get("osz_timing")
                or {"bpm": 120.0, "offset": 0.0}
            )
            bpm = float(options.get("bpm") or tempo["bpm"])
            offset = float(options.get("offset") or tempo["offset"])
            ids = []
            for take_idx in range(1, draw_count + 1):
                for keys in keysets:
                    notes = [
                        Note(int(round(offset)), int(round(offset)), 0),
                        Note(
                            int(round(offset + 60000 / bpm)),
                            int(round(offset + 2 * 60000 / bpm)),
                            min(keys - 1, 3),
                        ),
                    ]
                    cid = f"{take_idx:08x}{keys:08x}{len(state['variants']):016x}"[:32]
                    suffix = str((options.get("metadata") or {}).get("version_suffix") or "").strip()
                    if draw_count > 1:
                        suffix = f"{suffix} Take {take_idx}".strip()
                    creation_notes = [
                        {
                            "time_ms": int(round(offset)),
                            "section": "Intro",
                            "title": f"Intro · {keys}K 铺垫",
                            "detail": options.get("director_prompt") or "AI 自适应自由发挥",
                        },
                        {
                            "time_ms": int(round(offset + 2 * 60000 / bpm)),
                            "section": "Chorus",
                            "title": f"Chorus · {keys}K 推进",
                            "detail": f"风格 {options.get('style_preset', 'ai_auto')} · BPM {bpm:.1f}",
                        },
                    ]
                    variant = {
                        "candidate_id": cid,
                        "mode": "audio",
                        "notes": [n.data() for n in notes],
                        "settings": {"keys": keys, "key_layout": f"{keys}k", "seed": take_idx},
                        "preset": options.get("style_preset", "ai_auto"),
                        "style_preset": options.get("style_preset", "ai_auto"),
                        "director_prompt": options.get("director_prompt", ""),
                        "take_index": take_idx,
                        "metadata": {
                            "creator": (options.get("metadata") or {}).get("creator", "ManiaLab"),
                            "version_suffix": suffix,
                        },
                        "bpm": bpm,
                        "offset": offset,
                        "division": 4,
                        "meter": 4,
                        "audio_shift_ms": 0,
                        "timing_revision": 3,
                        "source_audio_sha256": audio_sha,
                        "report": {
                            "v32": {
                                "target_keys": keys,
                                "difficulty": options.get("difficulty", 5.5),
                                "star_measurement": {"stars": options.get("difficulty", 5.5)},
                                "creation_notes": creation_notes,
                            }
                        },
                        "creation_notes": creation_notes,
                        "created": time.time(),
                    }
                    state["variants"].append(variant)
                    state["active"] = len(state["variants"]) - 1
                    ids.append(cid)
            progress(100, "Fixture 完成")
            result = {"candidate_ids": ids, "draw_count": draw_count}
            if len(ids) == 1:
                result["candidate_id"] = ids[0]
            return result

        operation.cleanup = lambda _committed=False: None
        return operation

    app.extensions["v32_operation_factory"] = fake_factory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8977)
    args = parser.parse_args()
    tmp_dir = Path(tempfile.mkdtemp(prefix="manialab-v3-fixture-"))
    app = create_app(REPO_ROOT, tmp_dir)
    _install_stub_v32(app)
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
