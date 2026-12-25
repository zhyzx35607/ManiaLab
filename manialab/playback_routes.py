"""Lightweight HTML5 audio playback route for listening alongside creation notes."""
from flask import request, send_file


def _validate_audio_reference(state, expected_audio):
    if expected_audio is not None and expected_audio != (state.get("audio") or ""):
        raise ValueError("试听音频已切换，请刷新项目后重试")


def register_playback_routes(app, *, projects, current_audio, requested_tempo=None):
    del requested_tempo

    @app.get("/api/projects/<pid>/audio")
    def audio(pid):
        state = projects.load(pid)
        _validate_audio_reference(state, request.args.get("audio"))
        source = current_audio(state)
        preview = projects.path(pid) / "preview.wav"
        return send_file(preview if preview.is_file() else source, conditional=True)
