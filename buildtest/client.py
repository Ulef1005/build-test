"""Client interface, reply types, and mock client for buildtest.build."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import re
from typing import Any

_STEP_RE = re.compile(r"\bStep\s+(\d+)\s+of\s+\d+")


class BuildError(Exception):
    """Raised when a build run cannot start, resume, or complete."""


@dataclasses.dataclass
class ToolCall:
    """One tool invocation returned by an LLM client."""

    name: str
    arguments: dict[str, Any]
    id: str


@dataclasses.dataclass
class ClientReply:
    """One model reply returned by Client.next_turn."""

    text: str
    tool_calls: list[ToolCall]
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_cached: int = 0
    tokens_cache_written: int = 0
    cost: float = 0.0
    raw_message: dict[str, Any] | None = None
    finish_reason: str | None = None
    model: str | None = None
    provider: str | None = None
    id: str | None = None
    usage: dict[str, Any] | None = None
    seconds: float = 0.0


class Client:
    """Base interface for LLM and mock builder clients."""

    max_tokens: int | None = None
    timeout: float | None = None

    def next_turn(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ClientReply:
        """Return the next assistant reply for the current conversation."""
        raise NotImplementedError

    def append_assistant_turn(self, messages: list[dict[str, Any]], reply: ClientReply) -> None:
        """Append the assistant reply to the conversation messages."""
        entry: dict[str, Any] = {"role": "assistant", "content": reply.text}
        if reply.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments if isinstance(tc.arguments, str) else json.dumps(tc.arguments),
                    },
                }
                for tc in reply.tool_calls
            ]
        messages.append(entry)

    def append_tool_result(
        self,
        messages: list[dict[str, Any]],
        tool_call: ToolCall,
        text: str,
    ) -> None:
        """Append a text-only tool result to the conversation messages."""
        messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": text})

    def append_user_pictures(
        self,
        messages: list[dict[str, Any]],
        pictures: list[tuple[str, str]],
    ) -> None:
        """Append one user message holding labeled pictures from tool calls."""
        if not pictures:
            return
        content: list[dict[str, Any]] = []
        for label, image_b64 in pictures:
            content.append({"type": "text", "text": label})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}})
        messages.append({"role": "user", "content": content})

    def append_user_nudge(self, messages: list[dict[str, Any]], text: str) -> None:
        """Append a user prompt after a text-only assistant reply."""
        messages.append({"role": "user", "content": [{"type": "text", "text": text}]})


class MockClient(Client):
    """Offline client that plays back a placement script per step."""

    def __init__(self, steps: list[list[dict[str, Any]]]) -> None:
        self._steps = [list(step) for step in steps]
        self._cursor = 0

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> MockClient:
        """Load a mock script JSON file written by score.py --make-script."""
        try:
            data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BuildError(f"cannot read mock script {path}: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
            raise BuildError(f"invalid mock script format in {path}")
        for idx, step in enumerate(data["steps"], start=1):
            if not isinstance(step, list):
                raise BuildError(f"invalid mock script step {idx} in {path}")
        return cls(data["steps"])

    def _step_index_from_messages(self, messages: list[dict[str, Any]]) -> int:
        for message in reversed(messages):
            if message.get("role") != "user":
                continue
            content = message.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        match = _STEP_RE.search(str(part.get("text", "")))
                        if match:
                            return int(match.group(1)) - 1
            elif isinstance(content, str):
                match = _STEP_RE.search(content)
                if match:
                    return int(match.group(1)) - 1
        idx = self._cursor
        self._cursor += 1
        return idx

    def next_turn(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ClientReply:
        step_idx = self._step_index_from_messages(messages)
        if step_idx < 0 or step_idx >= len(self._steps):
            raise BuildError(f"mock script has no placements for step {step_idx + 1}")
        placements = self._steps[step_idx]
        call_prefix = f"mock_step{step_idx + 1}"
        return ClientReply(
            text="",
            tool_calls=[
                ToolCall("place_bricks", {"placements": placements}, f"{call_prefix}_place"),
                ToolCall("next_step", {}, f"{call_prefix}_next"),
            ],
            tokens_in=0,
            tokens_out=0,
            cost=0.0,
        )
