"""Local user settings routes for OpenAI-compatible LLM, stem engine and cache."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import threading
from urllib.parse import urlparse

from flask import jsonify, request


STEM_ENGINES = ("bs_roformer_sw", "htdemucs_6s")
PROVIDER_PRESETS = {
    "deepseek": {
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
    },
    "siliconflow": {
        "label": "SiliconFlow",
        "base_url": "https://api.siliconflow.cn/v1",
        "model": "deepseek-ai/DeepSeek-V3",
    },
    "openrouter": {
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "deepseek/deepseek-chat",
    },
    "ollama": {
        "label": "本地 Ollama",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5:14b",
    },
    "custom": {
        "label": "自定义 OpenAI 兼容",
        "base_url": "",
        "model": "",
    },
}

_SETTINGS_LOCK = threading.Lock()


def _default_settings() -> dict:
    return {
        "llm": {
            "provider_preset": "deepseek",
            "base_url": PROVIDER_PRESETS["deepseek"]["base_url"],
            "model": PROVIDER_PRESETS["deepseek"]["model"],
            "api_key": "",
        },
        "stem_engine": "bs_roformer_sw",
        "osu_songs_dir": "",
    }


def mask_api_key(key: str) -> str:
    """Never leak raw API keys to the browser, logs, or exported artifacts."""
    cleaned = (key or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:4]}...{cleaned[-4:]}"


def _settings_path(data_root: Path) -> Path:
    return Path(data_root).resolve() / "user_settings.json"


def _load_raw_settings(data_root: Path) -> dict:
    path = _settings_path(data_root)
    defaults = _default_settings()
    if not path.is_file():
        return defaults
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return defaults
    if not isinstance(loaded, dict):
        return defaults
    llm = loaded.get("llm") if isinstance(loaded.get("llm"), dict) else {}
    provider = llm.get("provider_preset", defaults["llm"]["provider_preset"])
    if provider not in PROVIDER_PRESETS:
        provider = "custom"
    stem_engine = loaded.get("stem_engine", defaults["stem_engine"])
    if stem_engine not in STEM_ENGINES:
        stem_engine = defaults["stem_engine"]
    return {
        "llm": {
            "provider_preset": provider,
            "base_url": str(llm.get("base_url") or "")[:300],
            "model": str(llm.get("model") or "")[:160],
            "api_key": str(llm.get("api_key") or "")[:512],
        },
        "stem_engine": stem_engine,
        "osu_songs_dir": str(loaded.get("osu_songs_dir") or "")[:512],
    }


def _save_raw_settings(data_root: Path, settings: dict) -> None:
    path = _settings_path(data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".user_settings.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(settings, handle, ensure_ascii=False, indent=2)
        Path(temp_name).replace(path)
    finally:
        Path(temp_name).unlink(missing_ok=True)


def public_settings(data_root: Path, media_cache=None) -> dict:
    from .ranked_atlas import atlas_status

    raw = _load_raw_settings(data_root)
    llm = raw["llm"]
    api_key = llm.get("api_key", "")
    cache_stats = media_cache.stats() if media_cache is not None else {"songs": 0, "bytes": 0}
    return {
        "llm": {
            "provider_preset": llm["provider_preset"],
            "base_url": llm["base_url"],
            "model": llm["model"],
            "api_key_configured": bool(api_key),
            "api_key_masked": mask_api_key(api_key),
        },
        "stem_engine": raw["stem_engine"],
        "osu_songs_dir": raw.get("osu_songs_dir", ""),
        "ranked_atlas": atlas_status(data_root, songs_dir=raw.get("osu_songs_dir")),
        "cache": {"songs": cache_stats["songs"], "bytes": cache_stats["bytes"]},
        "provider_presets": PROVIDER_PRESETS,
        "stem_engines": list(STEM_ENGINES),
    }


def settings_summary(data_root: Path, media_cache=None) -> dict:
    raw = _load_raw_settings(data_root)
    cache_stats = media_cache.stats() if media_cache is not None else {"songs": 0, "bytes": 0}
    return {
        "stem_engine": raw["stem_engine"],
        "llm_configured": bool(raw["llm"].get("api_key")),
        "llm_model": raw["llm"].get("model") or "",
        "cache_songs": cache_stats["songs"],
        "cache_bytes": cache_stats["bytes"],
    }


def preferred_stem_engine(data_root: Path) -> str:
    return _load_raw_settings(data_root)["stem_engine"]


def _validate_base_url(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("LLM Base URL 必须为合法的 http/https 地址")
    return cleaned.rstrip("/")[:300]


def register_settings_routes(app, *, data_root: Path, media_cache=None):
    data_root = Path(data_root).resolve()

    @app.get("/api/settings")
    def get_settings():
        return jsonify(public_settings(data_root, media_cache=media_cache))

    @app.put("/api/settings")
    def update_settings():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ValueError("设置请求必须为 JSON 对象")
        with _SETTINGS_LOCK:
            current = _load_raw_settings(data_root)
            if "stem_engine" in payload:
                stem_engine = payload["stem_engine"]
                if stem_engine not in STEM_ENGINES:
                    raise ValueError("分轨引擎必须为 bs_roformer_sw 或 htdemucs_6s")
                current["stem_engine"] = stem_engine
            if "osu_songs_dir" in payload:
                songs_dir = payload["osu_songs_dir"]
                if not isinstance(songs_dir, str):
                    raise ValueError("osu! Songs 目录必须为字符串")
                current["osu_songs_dir"] = songs_dir.strip()[:512]
            llm_patch = payload.get("llm")
            if llm_patch is not None:
                if not isinstance(llm_patch, dict):
                    raise ValueError("llm 设置必须为对象")
                if "provider_preset" in llm_patch:
                    provider = llm_patch["provider_preset"]
                    if provider not in PROVIDER_PRESETS:
                        raise ValueError("LLM 服务商预设无效")
                    current["llm"]["provider_preset"] = provider
                if "base_url" in llm_patch:
                    if not isinstance(llm_patch["base_url"], str):
                        raise ValueError("Base URL 必须为字符串")
                    current["llm"]["base_url"] = _validate_base_url(llm_patch["base_url"])
                if "model" in llm_patch:
                    if not isinstance(llm_patch["model"], str):
                        raise ValueError("Model 必须为字符串")
                    current["llm"]["model"] = llm_patch["model"].strip()[:160]
                if llm_patch.get("clear_api_key") is True:
                    current["llm"]["api_key"] = ""
                elif "api_key" in llm_patch:
                    api_key = llm_patch["api_key"]
                    if not isinstance(api_key, str):
                        raise ValueError("API Key 必须为字符串")
                    stripped = api_key.strip()
                    if stripped:
                        current["llm"]["api_key"] = stripped[:512]
            _save_raw_settings(data_root, current)
        return jsonify(public_settings(data_root, media_cache=media_cache))

    @app.post("/api/settings/test-llm")
    def test_llm_connection():
        from .agent.llm_client import LLMClientError, LLMConfig, OpenAICompatibleClient, scrub_secret

        payload = request.get_json(silent=True) or {}
        if not isinstance(payload, dict):
            raise ValueError("测试请求必须为 JSON 对象")
        raw = _load_raw_settings(data_root)
        saved = raw["llm"]
        provider = str(payload.get("provider_preset") or saved["provider_preset"] or "custom")
        base_url = str(payload.get("base_url") if payload.get("base_url") is not None else saved["base_url"]).strip()
        if base_url:
            base_url = _validate_base_url(base_url)
        model = str(payload.get("model") if payload.get("model") is not None else saved["model"]).strip()[:160]
        raw_key = payload.get("api_key")
        api_key = str(raw_key).strip()[:512] if isinstance(raw_key, str) and raw_key.strip() else saved["api_key"]
        cfg = LLMConfig(
            base_url=base_url,
            model=model,
            api_key=api_key,
            provider_preset=provider,
            timeout_seconds=20.0,
        )
        if not cfg.is_configured:
            return jsonify(ok=False, error="请先填写 Base URL、Model 与 API Key（本地 Ollama 可留空 Key）"), 400
        transport = app.extensions.get("llm_test_transport")
        client = OpenAICompatibleClient(cfg, transport=transport)
        try:
            res = client.test_connection()
            return jsonify(ok=bool(res["ok"]), model=res["model"], latency_ms=res["latency_ms"], message=res["message"])
        except LLMClientError as err:
            return jsonify(ok=False, error=scrub_secret(err, api_key)), 502

    @app.post("/api/settings/cache/clear")
    def clear_cache():
        payload = request.get_json(silent=True) or {}
        sha = payload.get("audio_sha256") if isinstance(payload, dict) else None
        if media_cache is None:
            return jsonify(ok=True, cleared_songs=0, freed_bytes=0)
        result = media_cache.clear(sha)
        return jsonify(ok=True, **result)

    @app.post("/api/settings/ranked-atlas/build")
    def build_ranked_atlas_route():
        from .ranked_atlas import ATLAS_FILENAME, build_ranked_atlas, default_osu_songs_dir

        payload = request.get_json(silent=True) or {}
        if not isinstance(payload, dict):
            raise ValueError("图谱构建请求必须为 JSON 对象")
        raw = _load_raw_settings(data_root)
        songs_raw = str(payload.get("songs_dir") if payload.get("songs_dir") is not None else raw.get("osu_songs_dir") or "").strip()
        target_dir = Path(songs_raw) if songs_raw else default_osu_songs_dir()
        if target_dir is None or not target_dir.is_dir():
            return jsonify(ok=False, error="未找到有效的 osu! Songs 目录，请手动填写路径"), 400
        try:
            summary = build_ranked_atlas(target_dir, data_root / ATLAS_FILENAME)
        except Exception as err:
            return jsonify(ok=False, error=f"构建参考图谱失败：{str(err)[:200]}"), 500
        return jsonify(ok=True, ranked_atlas=summary)
