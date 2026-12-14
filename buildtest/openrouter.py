"""OpenRouter chat completions client for buildtest.build."""

from __future__ import annotations

import http.client
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Callable

from buildtest.client import BuildError, Client, ClientReply, ToolCall

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
REQUEST_TIMEOUT_SECONDS = 600


def _format_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for tool in tools:
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            formatted.append(tool)
        else:
            func = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            formatted.append(
                {
                    "type": "function",
                    "function": {
                        "name": func["name"],
                        "description": func.get("description", ""),
                        "parameters": func.get("parameters", {"type": "object", "properties": {}}),
                    },
                }
            )
    return formatted


def _retry_after_seconds(headers: Any) -> float | None:
    if headers is None:
        return None
    raw = headers.get("Retry-After")
    if raw is None:
        return None
    try:
        delay = float(str(raw).strip())
    except ValueError:
        return None
    return max(0.0, delay)


def _parse_tool_call(
    raw_call: dict[str, Any],
    index: int = 0,
    seen_ids: set[str] | None = None,
    *,
    cut_off: bool = False,
) -> ToolCall:
    raw_id = raw_call.get("id")
    tc_id = str(raw_id).strip() if raw_id is not None else ""
    if not tc_id:
        tc_id = f"call_{index}"
    if seen_ids is not None:
        while tc_id in seen_ids:
            tc_id = f"{tc_id}_{index}"
    func = raw_call.get("function")
    if not isinstance(func, dict):
        func = {}
    name = str(func.get("name") or "")
    raw_args = func.get("arguments")
    if isinstance(raw_args, dict):
        arguments = raw_args
    elif isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            arguments = parsed if isinstance(parsed, dict) else {"_raw": raw_args}
        except json.JSONDecodeError:
            arguments = {"_raw": raw_args}
    elif raw_args is None:
        arguments = {"_raw": None} if cut_off else {}
    else:
        arguments = {"_raw": str(raw_args)}
    return ToolCall(name=name, arguments=arguments, id=tc_id)


def _parse_int_usage(usage: dict[str, Any], key: str) -> int:
    raw = usage.get(key)
    if raw is None:
        return 0
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        raise BuildError(f"OpenRouter response has non-numeric usage.{key}: {raw!r}")
    return int(raw)


def _count_or_zero(value: Any) -> int:
    """Cache counts are only statistics, so an odd value must not stop a paid run."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _parse_cost(usage: dict[str, Any], require_cost: bool) -> float:
    raw_cost = usage.get("cost")
    if raw_cost is None:
        if require_cost:
            raise BuildError("OpenRouter API gave no cost in response")
        return 0.0
    if isinstance(raw_cost, bool) or not isinstance(raw_cost, (int, float)) or not math.isfinite(float(raw_cost)):
        raise BuildError(f"OpenRouter response has non-numeric usage.cost: {raw_cost!r}")
    return float(raw_cost)


def _validate_base_url(base_url: str) -> str:
    if not isinstance(base_url, str) or not base_url.strip():
        raise BuildError(f"invalid OpenRouter base_url: {base_url!r}")
    cleaned = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and host:
        return cleaned
    if scheme == "http" and host in ("127.0.0.1", "localhost"):
        return cleaned
    raise BuildError(f"OpenRouter base_url must use https:// (got {base_url!r})")


def _parse_json_object(body_text: str) -> dict[str, Any]:
    try:
        data = json.loads(body_text)
    except json.JSONDecodeError as exc:
        raise BuildError(f"invalid JSON from OpenRouter: {exc}") from exc
    if not isinstance(data, dict):
        raise BuildError("OpenRouter response must be a JSON object")
    return data


def _extract_error(data: dict[str, Any]) -> tuple[int | None, str] | None:
    err = data.get("error")
    if not isinstance(err, dict):
        choices = data.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if isinstance(choice, dict) and isinstance(choice.get("error"), dict):
                    err = choice["error"]
                    break
    if not isinstance(err, dict):
        return None
    raw_code = err.get("code")
    code = raw_code if isinstance(raw_code, int) and not isinstance(raw_code, bool) else None
    raw_msg = err.get("message")
    msg = str(raw_msg) if raw_msg is not None else json.dumps(err)
    return code, msg


def _parse_reply(data: dict[str, Any], *, require_cost: bool = False, seconds: float = 0.0) -> ClientReply:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise BuildError("OpenRouter response missing choices")
    choice0 = choices[0]
    message = choice0.get("message")
    if not isinstance(message, dict):
        raise BuildError("OpenRouter response missing message")
    content = message.get("content")
    text = "" if content is None else str(content)
    raw_finish = choice0.get("finish_reason")
    finish_reason = str(raw_finish) if raw_finish is not None else None
    raw_tool_calls = message.get("tool_calls")
    tool_calls: list[ToolCall] = []
    seen_ids: set[str] = set()
    if isinstance(raw_tool_calls, list):
        for idx, item in enumerate(raw_tool_calls):
            if isinstance(item, dict):
                tc = _parse_tool_call(item, idx, seen_ids, cut_off=finish_reason == "length")
                seen_ids.add(tc.id)
                tool_calls.append(tc)
    raw_usage = data.get("usage")
    usage = dict(raw_usage) if isinstance(raw_usage, dict) else {}
    tokens_in = _parse_int_usage(usage, "prompt_tokens")
    tokens_out = _parse_int_usage(usage, "completion_tokens")
    cost = _parse_cost(usage, require_cost)
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict):
        details = {}
    tokens_cached = _count_or_zero(details.get("cached_tokens"))
    tokens_cache_written = _count_or_zero(details.get("cache_write_tokens"))
    raw_model = data.get("model")
    model = str(raw_model) if raw_model is not None else None
    raw_provider = data.get("provider")
    provider = str(raw_provider) if raw_provider is not None else None
    raw_id = data.get("id")
    reply_id = str(raw_id) if raw_id is not None else None
    return ClientReply(
        text=text,
        tool_calls=tool_calls,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        tokens_cached=tokens_cached,
        tokens_cache_written=tokens_cache_written,
        cost=cost,
        raw_message=message,
        finish_reason=finish_reason,
        model=model,
        provider=provider,
        id=reply_id,
        usage=dict(raw_usage) if isinstance(raw_usage, dict) else None,
        seconds=seconds,
    )


def _is_timeout(exc: BaseException) -> bool:
    return isinstance(exc, TimeoutError) or (
        isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError)
    )


class OpenRouterClient(Client):
    """LLM client using the OpenRouter chat completions API."""

    def __init__(
        self,
        model_id: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        require_cost: bool = False,
        max_retries: int = 4,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
        max_tokens: int = 32000,
        sleep: Callable[[float], Any] = time.sleep,
    ) -> None:
        """Initialize the OpenRouter client.

        Reads the API key strictly from OPENROUTER_API_KEY.
        """
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise BuildError("OPENROUTER_API_KEY is not set")
        if not model_id or not model_id.strip():
            raise BuildError("OpenRouter model_id must not be empty")
        self._model_id = model_id
        self._api_key = api_key
        self._base_url = _validate_base_url(base_url)
        self._require_cost = require_cost
        self._max_retries = max_retries
        self.timeout = timeout
        self.max_tokens = max_tokens
        self._sleep = sleep
        # One id per start of the program, so that all calls reach the same provider and its cache.
        self._session_id = uuid.uuid4().hex

    def append_assistant_turn(self, messages: list[dict[str, Any]], reply: ClientReply) -> None:
        """Append the raw assistant message when present, otherwise fall back to base."""
        if reply.raw_message is not None:
            message = dict(reply.raw_message)
            message["role"] = "assistant"
            if reply.tool_calls:
                # The answers use the cleaned ids, so the calls sent back must carry the same ones.
                raw_calls = [item for item in message["tool_calls"] if isinstance(item, dict)]
                message["tool_calls"] = [
                    {**raw_call, "id": tc.id} for raw_call, tc in zip(raw_calls, reply.tool_calls)
                ]
            else:
                message.pop("tool_calls", None)
            messages.append(message)
        else:
            super().append_assistant_turn(messages, reply)

    def next_turn(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ClientReply:
        """Send one chat completions request to OpenRouter and parse the reply."""
        t0 = time.monotonic()
        url = f"{self._base_url}/chat/completions"
        payload = {
            "model": self._model_id,
            "messages": messages,
            "tools": _format_tools(tools),
            "max_tokens": self.max_tokens,
            "usage": {"include": True},
            "session_id": self._session_id,
        }
        if self._model_id.startswith("anthropic/"):
            payload["cache_control"] = {"type": "ephemeral"}
        body_bytes = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        total_tries = self._max_retries + 1
        retried_timeout = False
        for attempt in range(total_tries):
            req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    resp_text = resp.read().decode("utf-8", errors="replace")
                    resp_headers = resp.headers
            except urllib.error.HTTPError as exc:
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")
                except (OSError, ValueError):
                    err_body = ""
                finally:
                    exc.close()
                err_code: int | None = exc.code
                err_text = err_body
                err_headers: Any = exc.headers
                err_cause: BaseException | None = exc
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
                safe_err = str(exc).replace(self._api_key, "[redacted]")
                if _is_timeout(exc):
                    if not retried_timeout and attempt < self._max_retries:
                        retried_timeout = True
                        print("openrouter: request timed out, retrying once", file=sys.stderr)
                        self._sleep(float(2**attempt))
                        continue
                    raise BuildError(
                        f"OpenRouter request timed out after {attempt + 1} tries: {safe_err}"
                    ) from exc
                if attempt < self._max_retries:
                    self._sleep(float(2**attempt))
                    continue
                raise BuildError(
                    f"OpenRouter request failed after {total_tries} tries: {safe_err}"
                ) from exc
            else:
                data = _parse_json_object(resp_text)
                embedded = _extract_error(data)
                if embedded is None:
                    return _parse_reply(data, require_cost=self._require_cost, seconds=time.monotonic() - t0)
                err_code, err_text = embedded
                err_headers = resp_headers
                err_cause = None

            safe_msg = err_text.replace(self._api_key, "[redacted]")[:300]
            if err_code is not None and (err_code == 429 or 500 <= err_code < 600):
                if attempt < self._max_retries:
                    retry_after = _retry_after_seconds(err_headers)
                    delay = retry_after if retry_after is not None else float(2**attempt)
                    self._sleep(delay)
                    continue
                raise BuildError(
                    f"OpenRouter HTTP {err_code} after {total_tries} tries: {safe_msg}"
                ) from err_cause
            label = f"HTTP {err_code}" if err_code is not None else "error"
            raise BuildError(f"OpenRouter {label}: {safe_msg}") from err_cause
        raise BuildError(f"OpenRouter request failed after {total_tries} tries")
