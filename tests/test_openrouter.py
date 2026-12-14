"""Tests for buildtest.openrouter using a local fake HTTP server."""

from __future__ import annotations

import contextlib
import http.server
import io
import json
import os
import pathlib
import subprocess
import sys
import threading
import urllib.request
import time
from typing import Any, Iterator

from PIL import Image
import pytest

from buildtest import build
from buildtest.client import BuildError, ClientReply
from buildtest.openrouter import REQUEST_TIMEOUT_SECONDS, OpenRouterClient, _parse_reply

FAKE_KEY = "test-key-not-real"


@pytest.fixture(autouse=True)
def _block_non_local_http(monkeypatch: pytest.MonkeyPatch) -> None:
    real_urlopen = urllib.request.urlopen

    def guarded_urlopen(url: Any, *args: Any, **kwargs: Any) -> Any:
        target = url.full_url if isinstance(url, urllib.request.Request) else str(url)
        if not target.startswith("http://127.0.0.1:"):
            raise AssertionError(f"Refusing non-local HTTP request in test: {target}")
        return real_urlopen(url, *args, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", guarded_urlopen)


class _FakeOpenRouterServer:
    """Local HTTP server recording requests and replaying queued responses."""

    def __init__(
        self,
        responses: list[tuple[int, dict[str, Any] | str, dict[str, str]]],
        delay: float = 0.0,
    ) -> None:
        self._responses = list(responses)
        self._delay = delay
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length).decode("utf-8", errors="replace")
                try:
                    parsed_body: Any = json.loads(raw_body)
                except json.JSONDecodeError:
                    parsed_body = raw_body
                req_record = {
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": parsed_body,
                }
                with outer._lock:
                    outer.requests.append(req_record)
                    if outer._responses:
                        status, body, extra_headers = outer._responses.pop(0)
                    else:
                        status, body, extra_headers = 500, {"error": "no queued response"}, {}
                if outer._delay > 0:
                    time.sleep(outer._delay)
                payload = json.dumps(body) if isinstance(body, dict) else str(body)
                encoded = payload.encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(encoded)))
                    for key, val in extra_headers.items():
                        self.send_header(key, val)
                    self.end_headers()
                    self.wfile.write(encoded)
                except (BrokenPipeError, ConnectionResetError):
                    return

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._httpd.server_port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


@contextlib.contextmanager
def _run_fake_server(
    responses: list[tuple[int, dict[str, Any] | str, dict[str, str]]],
    delay: float = 0.0,
) -> Iterator[_FakeOpenRouterServer]:
    server = _FakeOpenRouterServer(responses, delay=delay)
    server.start()
    try:
        yield server
    finally:
        server.stop()


def _ok_payload(
    text: str | None = "",
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    cost: float | None = 0.01,
) -> dict[str, Any]:
    message: dict[str, Any] = {"content": text}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }
    if cost is not None:
        usage["cost"] = cost
    return {"choices": [{"message": message}], "usage": usage}


def _make_png_bytes(colour: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (32, 32), colour)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_ldraw_lib(tmp_path: pathlib.Path) -> pathlib.Path:
    lib_dir = tmp_path / "ldraw"
    (lib_dir / "parts").mkdir(parents=True)
    (lib_dir / "p").mkdir(parents=True)
    (lib_dir / "LDConfig.ldr").write_text(
        "0 !COLOUR Blue CODE 1 VALUE #0055BF EDGE #333333\n"
        "0 !COLOUR Red CODE 4 VALUE #C91A09 EDGE #333333\n"
        "0 !COLOUR Main_Colour CODE 16 VALUE #FFFFFF EDGE #333333\n",
        encoding="utf-8",
    )
    (lib_dir / "p" / "stud.dat").write_text(
        "0 Stud\n4 16 -6 0 -6 6 0 -6 6 0 6 -6 0 6\n",
        encoding="utf-8",
    )
    (lib_dir / "parts" / "3001.dat").write_text(
        "0 Brick  2 x  4\n"
        "4 16 -40 0 -20 40 0 -20 40 0 20 -40 0 20\n"
        "4 16 -40 -24 -20 40 -24 -20 40 -24 20 -40 -24 20\n"
        "1 16 0 -24 0 1 0 0 0 1 0 0 0 1 stud.dat\n",
        encoding="utf-8",
    )
    (lib_dir / "parts" / "3003.dat").write_text(
        "0 Brick  2 x  2\n"
        "4 16 -20 0 -20 20 0 -20 20 0 20 -20 0 20\n"
        "4 16 -20 -24 -20 20 -24 -20 20 -24 20 -20 -24 20\n"
        "1 16 0 -24 0 1 0 0 0 1 0 0 0 1 stud.dat\n",
        encoding="utf-8",
    )
    return lib_dir


def _make_model_dir(tmp_path: pathlib.Path, name: str = "twobrick") -> pathlib.Path:
    model_dir = tmp_path / name
    steps_dir = model_dir / "steps"
    steps_dir.mkdir(parents=True)
    task = {
        "name": name,
        "steps": 2,
        "bricks": [
            {
                "part": "3001",
                "colour": 4,
                "colour_name": "Red",
                "title": "Brick 2 x 4",
                "size": {"studs": [4.0, 2.0], "plates": 3.0},
                "quantity": 1,
            },
            {
                "part": "3003",
                "colour": 1,
                "colour_name": "Blue",
                "title": "Brick 2 x 2",
                "size": {"studs": [2.0, 2.0], "plates": 3.0},
                "quantity": 1,
            },
        ],
    }
    (model_dir / "task.json").write_text(json.dumps(task, indent=2), encoding="utf-8")
    Image.new("RGB", (64, 64), (240, 200, 200)).save(steps_dir / "001.png")
    Image.new("RGB", (64, 64), (200, 200, 240)).save(steps_dir / "002.png")
    return model_dir


class _FakeBuildRenderer:
    def __enter__(self) -> _FakeBuildRenderer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        return None

    def picture_build(self, placed_steps: Any) -> bytes:
        return _make_png_bytes((220, 240, 255))

    def picture_brick(self, brick: str) -> bytes:
        return _make_png_bytes((255, 240, 220))


def test_request_shape_headers_and_image_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Step 1"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }
    ]
    with _run_fake_server([(200, _ok_payload(text="ok"), {})]) as server:
        client = OpenRouterClient("anthropic/claude-3.5-sonnet", base_url=server.base_url)
        reply = client.next_turn(messages, build.TOOLS)

    assert reply.text == "ok"
    assert len(server.requests) == 1
    req = server.requests[0]
    assert req["path"] == "/chat/completions"
    assert req["headers"]["authorization"] == f"Bearer {FAKE_KEY}"
    assert req["headers"]["content-type"] == "application/json"
    assert req["body"]["model"] == "anthropic/claude-3.5-sonnet"
    assert req["body"]["messages"] == messages
    assert req["body"]["tools"] == build.TOOLS
    assert req["body"]["max_tokens"] == 32000
    assert req["body"]["usage"] == {"include": True}


def test_cache_control_for_anthropic_only_and_one_session_id_per_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    messages = [{"role": "user", "content": "hi"}]
    responses = [(200, _ok_payload(text="ok"), {}) for _ in range(5)]
    with _run_fake_server(responses) as server:
        anthropic = OpenRouterClient("anthropic/claude-3.5-sonnet", base_url=server.base_url)
        other = OpenRouterClient("openai/gpt-4o", base_url=server.base_url)
        anthropic.next_turn(messages, build.TOOLS)
        anthropic.next_turn(messages, build.TOOLS)
        anthropic.next_turn(messages, build.TOOLS)
        other.next_turn(messages, build.TOOLS)
        other.next_turn(messages, build.TOOLS)

    bodies = [req["body"] for req in server.requests]
    assert [body.get("cache_control") for body in bodies[:3]] == [{"type": "ephemeral"}] * 3
    assert all("cache_control" not in body for body in bodies[3:])
    anthropic_ids = {body["session_id"] for body in bodies[:3]}
    other_ids = {body["session_id"] for body in bodies[3:]}
    assert len(anthropic_ids) == 1
    assert len(other_ids) == 1
    assert anthropic_ids != other_ids
    assert len(next(iter(anthropic_ids))) == 32
    # The messages sent are the ones given, not changed by the client.
    assert messages == [{"role": "user", "content": "hi"}]


def test_cached_token_counts_parsed_and_missing_or_null_is_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    with_details = _ok_payload(text="a")
    with_details["usage"]["prompt_tokens_details"] = {"cached_tokens": 40, "cache_write_tokens": 12}
    null_details = _ok_payload(text="b")
    null_details["usage"]["prompt_tokens_details"] = {"cached_tokens": None, "cache_write_tokens": None}
    no_details = _ok_payload(text="c")
    details_null = _ok_payload(text="d")
    details_null["usage"]["prompt_tokens_details"] = None
    responses = [(200, body, {}) for body in (with_details, null_details, no_details, details_null)]
    with _run_fake_server(responses) as server:
        client = OpenRouterClient("some/model", base_url=server.base_url)
        replies = [client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS) for _ in range(4)]

    assert (replies[0].tokens_cached, replies[0].tokens_cache_written) == (40, 12)
    for reply in replies[1:]:
        assert (reply.tokens_cached, reply.tokens_cache_written) == (0, 0)


def test_parse_text_and_tool_call_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    tool_calls = [
        {
            "id": "call_abc",
            "type": "function",
            "function": {
                "name": "place_bricks",
                "arguments": json.dumps(
                    {"placements": [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]}
                ),
            },
        }
    ]
    payload = _ok_payload(
        text="Placing brick.",
        tool_calls=tool_calls,
        prompt_tokens=120,
        completion_tokens=35,
        cost=0.0042,
    )
    none_text_payload = _ok_payload(text=None, tool_calls=[], prompt_tokens=10, completion_tokens=2, cost=None)
    with _run_fake_server([(200, payload, {}), (200, none_text_payload, {})]) as server:
        client = OpenRouterClient("some/model", base_url=server.base_url)
        reply = client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)
        reply2 = client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)

    assert reply.text == "Placing brick."
    assert len(reply.tool_calls) == 1
    assert reply.tool_calls[0].name == "place_bricks"
    assert reply.tool_calls[0].id == "call_abc"
    assert reply.tool_calls[0].arguments == {
        "placements": [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    }
    assert reply.tokens_in == 120
    assert reply.tokens_out == 35
    assert reply.cost == pytest.approx(0.0042)
    assert reply2.text == ""
    assert reply2.cost == 0.0


def test_bad_json_tool_arguments_preserved_under_raw(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    payload = _ok_payload(
        text="",
        tool_calls=[
            {
                "id": "call_bad",
                "type": "function",
                "function": {"name": "place_bricks", "arguments": "{not valid json"},
            }
        ],
    )
    with _run_fake_server([(200, payload, {})]) as server:
        client = OpenRouterClient("some/model", base_url=server.base_url)
        reply = client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)

    assert len(reply.tool_calls) == 1
    assert reply.tool_calls[0].arguments == {"_raw": "{not valid json"}


def test_429_then_200_retries_with_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    sleeps: list[float] = []
    responses = [
        (429, {"error": "rate limited"}, {}),
        (200, _ok_payload(text="recovered"), {}),
    ]
    with _run_fake_server(responses) as server:
        client = OpenRouterClient("some/model", base_url=server.base_url, sleep=sleeps.append)
        reply = client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)

    assert reply.text == "recovered"
    assert len(server.requests) == 2
    assert sleeps == [1.0]


def test_500_exhausts_retries_and_omits_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    sleeps: list[float] = []
    responses = [(500, {"error": "upstream failure"}, {}) for _ in range(5)]
    with _run_fake_server(responses) as server:
        client = OpenRouterClient("some/model", base_url=server.base_url, max_retries=4, sleep=sleeps.append)
        with pytest.raises(BuildError) as exc_info:
            client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)

    msg = str(exc_info.value)
    assert "500" in msg
    assert "5" in msg
    assert FAKE_KEY not in msg
    assert len(server.requests) == 5
    assert sleeps == [1.0, 2.0, 4.0, 8.0]


def test_400_raises_at_once_without_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    sleeps: list[float] = []
    responses = [(400, {"error": "bad request payload"}, {})]
    with _run_fake_server(responses) as server:
        client = OpenRouterClient("some/model", base_url=server.base_url, sleep=sleeps.append)
        with pytest.raises(BuildError) as exc_info:
            client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)

    msg = str(exc_info.value)
    assert "400" in msg
    assert "bad request payload" in msg
    assert len(server.requests) == 1
    assert sleeps == []


def test_missing_api_key_raises_before_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with _run_fake_server([]) as server:
        with pytest.raises(BuildError, match="OPENROUTER_API_KEY is not set"):
            OpenRouterClient("some/model", base_url=server.base_url)
        monkeypatch.setenv("OPENROUTER_API_KEY", "")
        with pytest.raises(BuildError, match="OPENROUTER_API_KEY is not set"):
            OpenRouterClient("some/model", base_url=server.base_url)

    assert server.requests == []


def test_retry_after_header_honoured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    sleeps: list[float] = []
    responses = [
        (429, {"error": "slow down"}, {"Retry-After": "7"}),
        (200, _ok_payload(text="done"), {}),
    ]
    with _run_fake_server(responses) as server:
        client = OpenRouterClient("some/model", base_url=server.base_url, sleep=sleeps.append)
        reply = client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)

    assert reply.text == "done"
    assert sleeps == [7.0]


def test_non_local_base_url_blocked_in_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    client = OpenRouterClient("some/model")
    with pytest.raises(AssertionError, match="Refusing non-local HTTP request"):
        client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)


def test_base_url_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    with pytest.raises(BuildError, match="https://"):
        OpenRouterClient("some/model", base_url="http://openrouter.ai/api/v1")
    with pytest.raises(BuildError, match="https://"):
        OpenRouterClient("some/model", base_url="http://127.0.0.1.evil.com/api/v1")
    with pytest.raises(BuildError, match="https://"):
        OpenRouterClient("some/model", base_url="ftp://localhost/api/v1")
    OpenRouterClient("some/model", base_url="http://localhost:9000/v1")
    OpenRouterClient("some/model", base_url="http://127.0.0.1:9000/v1")


def test_require_cost_and_non_numeric_usage_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    missing_cost = _ok_payload(cost=None)
    bad_cost = _ok_payload(cost="not-a-number")  # type: ignore[arg-type]
    bad_prompt_tokens = _ok_payload(prompt_tokens="ten", cost=0.01)  # type: ignore[arg-type]
    bad_completion_tokens = _ok_payload(completion_tokens=True, cost=0.01)  # type: ignore[arg-type]
    responses = [
        (200, missing_cost, {}),
        (200, bad_cost, {}),
        (200, bad_prompt_tokens, {}),
        (200, bad_completion_tokens, {}),
    ]
    with _run_fake_server(responses) as server:
        strict_client = OpenRouterClient("some/model", base_url=server.base_url, require_cost=True)
        with pytest.raises(BuildError, match="no cost"):
            strict_client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)

        client = OpenRouterClient("some/model", base_url=server.base_url)
        with pytest.raises(BuildError, match="non-numeric usage.cost"):
            client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)
        with pytest.raises(BuildError, match="non-numeric usage.prompt_tokens"):
            client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)
        with pytest.raises(BuildError, match="non-numeric usage.completion_tokens"):
            client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)


def test_tool_call_missing_and_duplicate_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    payload = _ok_payload(
        tool_calls=[
            {"type": "function", "function": {"name": "next_step", "arguments": "{}"}},
            {"id": "", "type": "function", "function": {"name": "next_step", "arguments": "{}"}},
            {"id": "dup", "type": "function", "function": {"name": "next_step", "arguments": "{}"}},
            {"id": "dup", "type": "function", "function": {"name": "next_step", "arguments": "{}"}},
        ]
    )
    with _run_fake_server([(200, payload, {})]) as server:
        client = OpenRouterClient("some/model", base_url=server.base_url)
        reply = client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)

    assert [tc.id for tc in reply.tool_calls] == ["call_0", "call_1", "dup", "dup_3"]


def test_cli_openrouter_end_to_end_and_requires_max_cost(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    model_dir = _make_model_dir(tmp_path)
    out_root = tmp_path / "runs"
    monkeypatch.setattr(build, "BuildRenderer", _FakeBuildRenderer)

    with pytest.raises(SystemExit) as exc_no_cost:
        build.main([str(model_dir), "--llm", "openrouter:some/model", "--run", "1", "--out", str(out_root)])
    assert exc_no_cost.value.code == 2
    assert "--max-cost is required for openrouter" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_empty_model:
        build.main([str(model_dir), "--llm", "openrouter:", "--run", "1", "--out", str(out_root), "--max-cost", "1.0"])
    assert exc_empty_model.value.code == 2

    step1_calls = [
        {
            "id": "s1_place",
            "type": "function",
            "function": {
                "name": "place_bricks",
                "arguments": json.dumps(
                    {"placements": [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]}
                ),
            },
        },
        {"id": "s1_next", "type": "function", "function": {"name": "next_step", "arguments": "{}"}},
    ]
    step2_calls = [
        {
            "id": "s2_place",
            "type": "function",
            "function": {
                "name": "place_bricks",
                "arguments": json.dumps(
                    {"placements": [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]}
                ),
            },
        },
        {"id": "s2_next", "type": "function", "function": {"name": "next_step", "arguments": "{}"}},
    ]
    responses = [
        (200, _ok_payload(tool_calls=step1_calls, prompt_tokens=100, completion_tokens=20, cost=0.12), {}),
        (200, _ok_payload(tool_calls=step2_calls, prompt_tokens=110, completion_tokens=25, cost=0.18), {}),
    ]
    with _run_fake_server(responses) as server:
        monkeypatch.setitem(OpenRouterClient.__init__.__kwdefaults__, "base_url", server.base_url)
        rc = build.main(
            [str(model_dir), "--llm", "openrouter:some/model", "--run", "1", "--out", str(out_root), "--max-cost", "1.0"]
        )

    assert rc == 0
    summary_path = out_root / "twobrick" / "openrouter-some-model" / "1" / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["stop_reason"] == "done"
    assert summary["steps_done"] == 2
    assert summary["cost"] == pytest.approx(0.3)
    assert summary["tokens_in"] == 210
    assert summary["tokens_out"] == 45


def test_reasoning_raw_message_preserved_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    raw_msg = {
        "role": "assistant",
        "content": "",
        "reasoning": "Need a 2x4 brick at origin.",
        "reasoning_details": [{"type": "reasoning.text", "text": "Need a 2x4 brick at origin."}],
        "tool_calls": [
            {"id": "call_r1", "type": "function", "function": {"name": "next_step", "arguments": "{}"}}
        ],
    }
    responses = [
        (200, {"choices": [{"message": raw_msg}], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.01}}, {}),
        (200, _ok_payload(text="done"), {}),
    ]
    messages: list[dict[str, Any]] = [{"role": "user", "content": "Step 1"}]
    with _run_fake_server(responses) as server:
        client = OpenRouterClient("some/model", base_url=server.base_url)
        reply1 = client.next_turn(messages, build.TOOLS)
        assert reply1.raw_message == raw_msg
        client.append_assistant_turn(messages, reply1)
        client.append_tool_result(messages, reply1.tool_calls[0], "Step 1 finished.")
        reply2 = client.next_turn(messages, build.TOOLS)

    assert reply2.text == "done"
    assert server.requests[1]["body"]["messages"][1] == raw_msg

    fallback_messages: list[dict[str, Any]] = []
    client.append_assistant_turn(fallback_messages, ClientReply(text="plain", tool_calls=[]))
    assert fallback_messages == [{"role": "assistant", "content": "plain"}]


def test_timeout_retried_at_most_once_with_warning(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    assert REQUEST_TIMEOUT_SECONDS == 600
    sleeps: list[float] = []
    responses = [(200, _ok_payload(text="late"), {}), (200, _ok_payload(text="late"), {})]
    with _run_fake_server(responses, delay=0.25) as server:
        client = OpenRouterClient("some/model", base_url=server.base_url, timeout=0.05, sleep=sleeps.append)
        with pytest.raises(BuildError, match="timed out"):
            client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)

    assert len(server.requests) == 2
    assert sleeps == [1.0]
    assert "openrouter: request timed out, retrying once" in capsys.readouterr().err


def test_max_tokens_default_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    with _run_fake_server([(200, _ok_payload(text="a"), {}), (200, _ok_payload(text="b"), {})]) as server:
        default_client = OpenRouterClient("some/model", base_url=server.base_url)
        custom_client = OpenRouterClient("some/model", base_url=server.base_url, max_tokens=4096)
        default_client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)
        custom_client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)

    assert server.requests[0]["body"]["max_tokens"] == 32000
    assert server.requests[1]["body"]["max_tokens"] == 4096


def test_http_200_embedded_error_retries_and_redacts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    sleeps: list[float] = []
    responses = [
        (200, {"error": {"code": 429, "message": "rate limited"}}, {}),
        (200, {"choices": [{"error": {"code": 502, "message": "upstream down"}}]}, {}),
        (200, _ok_payload(text="ok"), {}),
        (200, {"error": {"code": 400, "message": f"bad key {FAKE_KEY}"}}, {}),
    ]
    with _run_fake_server(responses) as server:
        client = OpenRouterClient("some/model", base_url=server.base_url, sleep=sleeps.append)
        reply = client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)
        assert reply.text == "ok"
        assert len(server.requests) == 3
        assert sleeps == [1.0, 2.0]

        with pytest.raises(BuildError) as exc_info:
            client.next_turn([{"role": "user", "content": "hi"}], build.TOOLS)

    assert len(server.requests) == 4
    assert FAKE_KEY not in str(exc_info.value)
    assert "[redacted]" in str(exc_info.value)


def test_calls_sent_back_carry_the_ids_of_their_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    call = {"type": "function", "function": {"name": "next_step", "arguments": "{}"}}
    raw_msg = {"content": None, "reasoning": "r", "tool_calls": [{**call, "id": "a"}, "junk", {**call, "id": "a"}, call]}
    payload = {"choices": [{"message": raw_msg}], "usage": {"cost": 0.01}}
    messages: list[dict[str, Any]] = []
    with _run_fake_server([(200, payload, {})]) as server:
        client = OpenRouterClient("some/model", base_url=server.base_url)
        reply = client.next_turn(messages, build.TOOLS)
        client.append_assistant_turn(messages, reply)
    sent_ids = [item["id"] for item in messages[0]["tool_calls"]]
    assert sent_ids == [tc.id for tc in reply.tool_calls]
    assert len(set(sent_ids)) == 3
    assert messages[0]["role"] == "assistant"
    assert messages[0]["reasoning"] == "r"


def test_openrouter_reply_event_logs_full_usage_and_metadata(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    model_dir = _make_model_dir(tmp_path)
    out_root = tmp_path / "runs"
    monkeypatch.setattr(build, "BuildRenderer", _FakeBuildRenderer)

    usage1 = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "cost": 0.12,
        "prompt_tokens_details": {"cached_tokens": 50, "cache_write_tokens": 7},
    }
    usage2 = {"prompt_tokens": 110, "completion_tokens": 25, "cost": 0.18}
    resp1 = {
        "id": "gen-1",
        "model": "some/model",
        "provider": "TestProvider",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning": "step 1 plan",
                    "tool_calls": [
                        {
                            "id": "s1_place",
                            "type": "function",
                            "function": {
                                "name": "place_bricks",
                                "arguments": json.dumps(
                                    {"placements": [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]}
                                ),
                            },
                        },
                        {"id": "s1_next", "type": "function", "function": {"name": "next_step", "arguments": "{}"}},
                    ],
                },
            }
        ],
        "usage": usage1,
    }
    resp2 = _ok_payload(
        tool_calls=[
            {
                "id": "s2_place",
                "type": "function",
                "function": {
                    "name": "place_bricks",
                    "arguments": json.dumps(
                        {"placements": [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]}
                    ),
                },
            },
            {"id": "s2_next", "type": "function", "function": {"name": "next_step", "arguments": "{}"}},
        ],
        prompt_tokens=110,
        completion_tokens=25,
        cost=0.18,
    )
    with _run_fake_server([(200, resp1, {}), (200, resp2, {})]) as server:
        monkeypatch.setitem(OpenRouterClient.__init__.__kwdefaults__, "base_url", server.base_url)
        rc = build.main(
            [str(model_dir), "--llm", "openrouter:some/model", "--run", "1", "--out", str(out_root), "--max-cost", "1.0"]
        )
    assert rc == 0
    run_dir = out_root / "twobrick" / "openrouter-some-model" / "1"
    log_text = (run_dir / "log.jsonl").read_text(encoding="utf-8")
    assert FAKE_KEY not in log_text
    assert "data:image/png" not in log_text
    log_lines = [json.loads(line) for line in log_text.splitlines()]
    assert [ev["tool"] for ev in log_lines] == ["reply", "place_bricks", "next_step", "reply", "place_bricks", "next_step"]
    assert log_lines[0]["id"] == "gen-1"
    assert log_lines[0]["model"] == "some/model"
    assert log_lines[0]["provider"] == "TestProvider"
    assert log_lines[0]["finish_reason"] == "tool_calls"
    assert log_lines[0]["message"]["reasoning"] == "step 1 plan"
    assert log_lines[0]["usage"] == usage1
    assert log_lines[1].get("cost") is None
    assert "tokens" not in log_lines[1]
    assert log_lines[3]["usage"] == usage2
    assert log_lines[0]["tokens"] == {"in": 100, "out": 20, "cached": 50, "cache_written": 7}
    assert log_lines[3]["tokens"] == {"in": 110, "out": 25, "cached": 0, "cache_written": 0}
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["tokens_cached"] == 50
    assert summary["tokens_cache_written"] == 7
    run_info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run_info["limits"]["max_tokens"] == 32000
    assert run_info["limits"]["timeout"] == REQUEST_TIMEOUT_SECONDS
    assert run_info["limits"]["max_cost"] == 1.0


def test_cli_missing_api_key_subprocess_exits_cleanly(tmp_path: pathlib.Path) -> None:
    env = os.environ.copy()
    env.pop("OPENROUTER_API_KEY", None)
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "buildtest.build",
            str(tmp_path / "model"),
            "--llm",
            "openrouter:some/model",
            "--run",
            "1",
            "--out",
            str(tmp_path / "runs"),
            "--max-cost",
            "1",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 2
    assert "Traceback" not in res.stderr
    lines = res.stderr.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("error: ")


def test_cutoff_null_arguments_openrouter_end_to_end(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    model_dir = _make_model_dir(tmp_path)
    out_root = tmp_path / "runs"

    step1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    step2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]
    responses = [
        (
            200,
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {"id": "cut_p", "type": "function", "function": {"name": "place_bricks"}},
                                {
                                    "id": "cut_n",
                                    "type": "function",
                                    "function": {"name": "next_step", "arguments": None},
                                },
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "cost": 0.01},
            },
            {},
        ),
        (
            200,
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "s1_p",
                                    "type": "function",
                                    "function": {"name": "place_bricks", "arguments": json.dumps({"placements": step1})},
                                },
                                {
                                    "id": "s1_n",
                                    "type": "function",
                                    "function": {"name": "next_step", "arguments": None},
                                },
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.01},
            },
            {},
        ),
        (
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "s2_p",
                                    "type": "function",
                                    "function": {"name": "place_bricks", "arguments": json.dumps({"placements": step2})},
                                },
                                {"id": "s2_n", "type": "function", "function": {"name": "next_step"}},
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.01},
            },
            {},
        ),
    ]
    with _run_fake_server(responses) as server:
        client = OpenRouterClient("some/model", base_url=server.base_url)
        summary = build.run_build(
            model_dir,
            client,
            out_root,
            "openrouter:some/model",
            1,
            max_cost=1.0,
            renderer=_FakeBuildRenderer(),
        )

    assert summary["stop_reason"] == "done"
    assert summary["steps_done"] == 2
    assert summary["replies_cut_off"] == 1
    assert summary["calls"] == {"look_at_brick": 0, "read_brick_data": 0, "place_bricks": 2, "next_step": 2}
    assert summary["placed_per_step"] == [1, 1]
    run_dir = out_root / "twobrick" / "openrouter-some-model" / "1"
    log_lines = [json.loads(line) for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert log_lines[1]["tool"] == "place_bricks"
    assert log_lines[1]["answer"] == build.CUT_OFF_CALL_NOT_RUN_TEXT
    assert log_lines[2]["tool"] == "next_step"
    assert log_lines[2]["answer"] == build.CUT_OFF_CALL_NOT_RUN_TEXT


def test_odd_cache_counts_do_not_stop_a_run() -> None:
    for odd in ("12", True, -1, 1.5, None):
        data = {
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 1,
                "cost": 0.1,
                "prompt_tokens_details": {"cached_tokens": odd, "cache_write_tokens": odd},
            },
        }
        reply = _parse_reply(data, require_cost=True)
        assert (reply.tokens_in, reply.tokens_cached, reply.tokens_cache_written) == (5, 0, 0)
