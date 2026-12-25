"""Standard-library OpenAI-compatible JSON LLM client for ManiaLab 3.0."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from ..settings_routes import _load_raw_settings


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def scrub_secret(text: Any, secret: str | None) -> str:
    """Replace any occurrence of ``secret`` with ``***`` in error/log strings."""
    rendered = str(text or "")
    cleaned = (secret or "").strip()
    if len(cleaned) >= 4:
        rendered = rendered.replace(cleaned, "***")
    return rendered


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    model: str
    api_key: str = ""
    provider_preset: str = "custom"
    timeout_seconds: float = 120.0

    @property
    def is_local(self) -> bool:
        if self.provider_preset == "ollama":
            return True
        try:
            host = (urlparse(self.base_url).hostname or "").lower()
        except ValueError:
            return False
        return host in _LOCAL_HOSTS

    @property
    def is_configured(self) -> bool:
        if not self.base_url.strip() or not self.model.strip():
            return False
        return bool(self.api_key.strip()) or self.is_local

    def safe_summary(self) -> dict:
        return {
            "provider_preset": self.provider_preset,
            "base_url": self.base_url,
            "model": self.model,
            "configured": self.is_configured,
            "is_local": self.is_local,
        }


def load_llm_config(data_root) -> LLMConfig:
    """Load OpenAI-compatible LLM configuration from local user settings."""
    raw = _load_raw_settings(data_root)
    llm = raw.get("llm") or {}
    return LLMConfig(
        base_url=str(llm.get("base_url") or "").strip().rstrip("/"),
        model=str(llm.get("model") or "").strip(),
        api_key=str(llm.get("api_key") or "").strip(),
        provider_preset=str(llm.get("provider_preset") or "custom").strip(),
    )


def extract_json_object(text: str) -> dict:
    """Parse a JSON object from LLM text, stripping <think> blocks and fences."""
    if not isinstance(text, str):
        raise ValueError("LLM 返回内容非文本")
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    candidates = [cleaned]
    for match in _CODE_FENCE_RE.finditer(cleaned):
        candidates.insert(0, match.group(1).strip())
    for cand in candidates:
        if not cand:
            continue
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    # Fallback: locate the outermost balanced JSON object.
    start = cleaned.find("{")
    if start != -1:
        depth = 0
        in_string = False
        escape = False
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        snippet = cleaned[start:idx + 1]
                        try:
                            parsed = json.loads(snippet)
                            if isinstance(parsed, dict):
                                return parsed
                        except json.JSONDecodeError:
                            break
    raise ValueError("LLM 响应中未找到合法 JSON 对象")


class LLMClientError(RuntimeError):
    """Sanitized LLM request error guaranteed not to leak API keys."""


class OpenAICompatibleClient:
    """Zero-dependency OpenAI Chat Completions JSON client."""

    def __init__(self, config: LLMConfig, *, transport=None):
        self.config = config
        self._transport = transport
        self.usage_totals = {
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    def _endpoint(self) -> str:
        base = self.config.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def _post_json(self, body: dict, *, timeout: float) -> dict:
        if self._transport is not None:
            return self._transport(self._endpoint(), body, self.config)
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "ManiaLab/3.0",
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        req = Request(self._endpoint(), data=encoded, headers=headers, method="POST")
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        retries: int = 2,
        timeout: float | None = None,
    ) -> dict:
        if not self.config.is_configured:
            raise LLMClientError("LLM API 尚未配置 Base URL / Model / API Key")
        use_timeout = float(timeout if timeout is not None else self.config.timeout_seconds)
        use_response_format = True
        last_error: str = "未知 LLM 请求错误"

        for attempt in range(retries + 1):
            body: dict[str, Any] = {
                "model": self.config.model,
                "messages": messages,
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
            }
            if use_response_format:
                body["response_format"] = {"type": "json_object"}
            try:
                data = self._post_json(body, timeout=use_timeout)
                self.usage_totals["requests"] += 1
                usage = data.get("usage") if isinstance(data, dict) else None
                if isinstance(usage, dict):
                    self.usage_totals["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                    self.usage_totals["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                    self.usage_totals["total_tokens"] += int(usage.get("total_tokens") or 0)
                choices = data.get("choices") if isinstance(data, dict) else None
                if not isinstance(choices, list) or not choices:
                    raise LLMClientError("LLM 响应缺少 choices 字段")
                message = choices[0].get("message") if isinstance(choices[0], dict) else None
                content = message.get("content") if isinstance(message, dict) else ""
                if isinstance(content, list):
                    content = "\n".join(
                        str(part.get("text", "")) for part in content if isinstance(part, dict)
                    )
                return extract_json_object(str(content or ""))
            except HTTPError as err:
                try:
                    detail = err.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    detail = ""
                safe_detail = scrub_secret(detail, self.config.api_key)
                if err.code == 400 and use_response_format and "response_format" in safe_detail.lower():
                    use_response_format = False
                    last_error = f"HTTP 400 (已自动重试关闭 response_format): {safe_detail}"
                    continue
                last_error = f"LLM HTTP {err.code}: {safe_detail or err.reason}"
                if err.code in (429, 500, 502, 503, 504) and attempt < retries:
                    time.sleep(0.5 * (2 ** attempt))
                    continue
                raise LLMClientError(scrub_secret(last_error, self.config.api_key)) from None
            except (URLError, TimeoutError, OSError) as err:
                last_error = f"LLM 网络错误: {scrub_secret(err, self.config.api_key)}"
                if attempt < retries:
                    time.sleep(0.5 * (2 ** attempt))
                    continue
                raise LLMClientError(last_error) from None
            except ValueError as err:
                last_error = f"LLM JSON 解析失败: {scrub_secret(err, self.config.api_key)}"
                if attempt < retries:
                    time.sleep(0.25)
                    continue
                raise LLMClientError(last_error) from None
            except LLMClientError:
                raise
            except Exception as err:
                last_error = f"LLM 请求异常: {scrub_secret(err, self.config.api_key)}"
                raise LLMClientError(last_error) from None

        raise LLMClientError(scrub_secret(last_error, self.config.api_key))

    def test_connection(self) -> dict:
        """Send a minimal JSON ping to verify endpoint, model and credentials."""
        t0 = time.perf_counter()
        parsed = self.chat_json(
            [
                {"role": "system", "content": "Return a compact JSON object only."},
                {"role": "user", "content": 'Respond with {"ok": true, "message": "ready"}.'},
            ],
            temperature=0.0,
            max_tokens=64,
            retries=1,
            timeout=20.0,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "ok": bool(parsed.get("ok", True)),
            "model": self.config.model,
            "latency_ms": latency_ms,
            "message": scrub_secret(str(parsed.get("message") or "连接成功"), self.config.api_key)[:120],
        }
