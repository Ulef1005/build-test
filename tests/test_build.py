"""Tests for buildtest.build using synthetic models, mock scripts, and fake renderers."""

from __future__ import annotations

import io
import json
import os
import pathlib
import shutil
import subprocess
from typing import Any

from PIL import Image
import pytest

from buildtest import build
from buildtest import physics
from buildtest import render
from buildtest import score


def _make_png_bytes(colour: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (32, 32), colour)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_ldraw_lib(tmp_path: pathlib.Path, extra_long_part: bool = False) -> pathlib.Path:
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
    if extra_long_part:
        long_comments = "\n".join(f"0 comment line {i:05d} padding text" for i in range(1000))
        (lib_dir / "parts" / "9999.dat").write_text(
            f"0 Brick  1 x  1\n{long_comments}\n4 16 -10 0 -10 10 0 -10 10 0 10 -10 0 10\n",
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


class FakeRenderer:
    """In-memory fake renderer matching BuildRenderer's two methods."""

    def __init__(self) -> None:
        self.build_calls: list[int] = []
        self.brick_calls: list[str] = []

    def picture_build(self, placed_steps) -> bytes:
        self.build_calls.append(sum(len(step) for step in placed_steps))
        return _make_png_bytes((220, 240, 255))

    def picture_brick(self, brick: str) -> bytes:
        self.brick_calls.append(brick)
        return _make_png_bytes((255, 240, 220))


class RecordingMockClient(build.MockClient):
    """MockClient that records the message count and the step message at the start of each step."""

    def __init__(self, steps: list[list[dict[str, Any]]]) -> None:
        super().__init__(steps)
        self.initial_message_lengths: list[int] = []
        self.first_user_contents: list[list[dict[str, Any]]] = []

    def next_turn(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> build.ClientReply:
        last = messages[-1]
        content = last.get("content")
        if (
            last.get("role") == "user"
            and isinstance(content, list)
            and str(content[0].get("text", "")).startswith("Model: ")
        ):
            self.initial_message_lengths.append(len(messages))
            self.first_user_contents.append(list(content))
        return super().next_turn(messages, tools)


def _last_step_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        content = message.get("content")
        if message.get("role") == "user" and isinstance(content, list):
            for part in content:
                if part.get("type") == "text" and str(part["text"]).startswith("Model: "):
                    return str(part["text"])
    return ""


def _read_conversation(run_dir: pathlib.Path) -> dict[str, Any]:
    return json.loads((run_dir / "conversation.json").read_text(encoding="utf-8"))


def _step_texts(messages: list[dict[str, Any]]) -> list[str]:
    texts: list[str] = []
    for message in messages:
        content = message.get("content")
        if message.get("role") == "user" and isinstance(content, list):
            texts.extend(str(part["text"]) for part in content if part.get("type") == "text")
    return texts


class ScriptedTurnClient(build.Client):
    """Client playing back predetermined replies per turn."""

    def __init__(self, replies: list[build.ClientReply]) -> None:
        self._replies = list(replies)
        self.seen_histories: list[list[dict[str, Any]]] = []
        self.index = 0

    def next_turn(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> build.ClientReply:
        self.seen_histories.append(json.loads(json.dumps(messages)))
        reply = self._replies[self.index]
        self.index += 1
        return reply


def test_mock_oracle_run_outputs_and_one_conversation(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    assert not (model_dir / "truth.ldr").exists()

    script_steps = [
        [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}],
        [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}],
    ]
    client = RecordingMockClient(script_steps)
    renderer = FakeRenderer()
    out_root = tmp_path / "runs"

    summary = build.run_build(
        model_dir=model_dir,
        client=client,
        out_root=out_root,
        llm_name="mock:oracle",
        run=1,
        renderer=renderer,
    )

    assert client.initial_message_lengths == [1, 6]
    for index, content in enumerate(client.first_user_contents):
        text_joined = "\n".join(b["text"] for b in content if b["type"] == "text")
        assert ("3622" in text_joined) == (index == 0)
        assert ("Rules:" in text_joined) == (index == 0)
        assert f"Step {index + 1} of 2." in text_joined
        images = [b["image_url"]["url"] for b in content if b["type"] == "image_url"]
        assert len(images) == 2
        assert all(url.startswith("data:image/png;base64,") for url in images)

    run_dir = out_root / "twobrick" / "mock-oracle" / "1"
    conversation = _read_conversation(run_dir)
    assert conversation["step_ends"] == [5, 10]
    assert len(conversation["messages"]) == 10
    build_ldr = (run_dir / "build.ldr").read_text(encoding="utf-8")
    assert sum(1 for line in build_ldr.splitlines() if line.strip() == "0 STEP") == 2
    assert "3001.dat" in build_ldr
    assert "3003.dat" in build_ldr

    attempts = json.loads((run_dir / "attempts.json").read_text(encoding="utf-8"))
    assert [(entry["step"], entry["call"]) for entry in attempts] == [(1, 1), (2, 1)]

    log_lines = [json.loads(line) for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [entry["tool"] for entry in log_lines] == [
        "reply",
        "place_bricks",
        "next_step",
        "reply",
        "place_bricks",
        "next_step",
    ]
    reply_events = [entry for entry in log_lines if entry["tool"] == "reply"]
    tool_events = [entry for entry in log_lines if entry["tool"] != "reply"]
    assert len(reply_events) == 2
    assert all("cost" in entry and "tokens" in entry and "seconds" in entry for entry in reply_events)
    assert all("cost" not in entry and "tokens" not in entry for entry in tool_events)
    assert (run_dir / "run.json").is_file()

    parsed_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert parsed_summary == summary
    assert summary["stop_reason"] == "done"
    assert summary["steps_done"] == 2
    assert summary["last_step"] == 2
    assert summary["bricks_opened"] == 0
    assert summary["bricks_left_over"] == []
    assert summary["replies_cut_off"] == 0
    assert summary["resumes"] == 0
    assert summary["calls"] == {"look_at_brick": 0, "read_brick_data": 0, "place_bricks": 2, "next_step": 2}


def _make_odd_model_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    model_dir = _make_model_dir(tmp_path, "oddmodel")
    task_path = model_dir / "task.json"
    task = json.loads(task_path.read_text(encoding="utf-8"))
    task["odd_angles"] = True
    task_path.write_text(json.dumps(task, indent=2), encoding="utf-8")
    return model_dir


def test_rules_and_tools_unchanged_without_odd_angles() -> None:
    assert build._rules_text(False) == build.RULES_TEXT
    assert build._tools_for(False) == build.TOOLS
    props = build.TOOLS[2]["function"]["parameters"]["properties"]["placements"]["items"]["properties"]
    assert "at" not in props
    import hashlib

    h = hashlib.sha256()
    h.update(build.RULES_TEXT.encode("utf-8"))
    h.update(b"\0")
    h.update(json.dumps(build.TOOLS, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    assert build._rules_sha256() == h.hexdigest()


def test_rules_and_tools_extended_with_odd_angles() -> None:
    assert build._rules_text(True) == build.RULES_TEXT + "\n" + build.ODD_ANGLES_TEXT
    tools = build._tools_for(True)
    props = tools[2]["function"]["parameters"]["properties"]["placements"]["items"]["properties"]
    assert props["at"] == {"type": "string", "enum": ["corner", "centre"]}
    props_module = build.TOOLS[2]["function"]["parameters"]["properties"]["placements"]["items"]["properties"]
    assert "at" not in props_module
    assert build._rules_sha256(True) != build._rules_sha256(False)


def test_at_refused_without_odd_angles_and_accepted_with(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    box = {("3001", 4): 1}
    item = {"brick": "3001", "colour": 4, "x": 2.0, "z": 1.0, "y": 1.5, "yaw": 0, "at": "centre"}
    placed, norm, error = build._validate_placements([item], 1, box, {}, 1)
    assert placed is None and norm is None
    assert error and "'at'" in error
    placed, norm, error = build._validate_placements([item], 1, box, {}, 1, True)
    assert error is None and placed is not None and norm is not None
    assert norm[0]["at"] == "centre"
    # centre of the 4 x 2 x 3 brick: low corner is (0, 0, 0)
    corner_item = {"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0, "at": "corner"}
    placed_c, norm_c, error_c = build._validate_placements([corner_item], 1, box, {}, 1, True)
    assert error_c is None and "at" not in norm_c[0]
    assert placed_c[0].origin == pytest.approx(placed[0].origin)
    bad = dict(item, at="middle")
    _, _, error_bad = build._validate_placements([bad], 1, box, {}, 1, True)
    assert error_bad


def test_odd_angles_run_and_resume(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_odd_model_dir(tmp_path)
    steps = [
        [{"brick": "3001", "colour": 4, "x": 2, "z": 1, "y": 1.5, "yaw": 0, "at": "centre"}],
        [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}],
    ]
    out_root = tmp_path / "runs"
    summary = build.run_build(
        model_dir=model_dir,
        client=RecordingMockClient(steps),
        out_root=out_root,
        llm_name="mock:oracle",
        run=1,
        renderer=FakeRenderer(),
    )
    assert summary["stop_reason"] == "done"
    run_dir = out_root / "oddmodel" / "mock-oracle" / "1"
    run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run_json["rules_sha256"] == build._rules_sha256(True)
    attempts = json.loads((run_dir / "attempts.json").read_text(encoding="utf-8"))
    assert attempts[0]["placements"][0]["at"] == "centre"
    conversation = _read_conversation(run_dir)
    assert build.ODD_ANGLES_TEXT in "\n".join(_step_texts(conversation["messages"]))
    # Replaying the saved attempts for a resume must work with the centre placement.
    box = {("3001", 4): 1, ("3003", 1): 1}
    placed, _, error = build._validate_placements(attempts[0]["placements"], 1, box, {}, 1, True)
    assert error is None and placed is not None


def test_fourth_place_bricks_refused_and_bad_input_counts(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    valid_step1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    valid_step2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]
    bad_unknown = [{"brick": "999999", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    bad_not_number = [{"brick": "3001", "colour": 4, "x": "nope", "z": 0, "y": 0, "yaw": 0}]
    bad_over_box = [
        {"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0},
        {"brick": "3001", "colour": 4, "x": 4, "z": 0, "y": 0, "yaw": 0},
    ]
    bad_missing = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0}]

    replies = [
        build.ClientReply(
            text="",
            tool_calls=[
                build.ToolCall("place_bricks", {"placements": valid_step1}, "c1"),
                build.ToolCall("place_bricks", {"placements": bad_unknown}, "c2"),
                build.ToolCall("place_bricks", {"placements": bad_not_number}, "c3"),
                build.ToolCall("place_bricks", {"placements": valid_step2}, "c4"),
            ],
        ),
        build.ClientReply(
            text="",
            tool_calls=[
                build.ToolCall("place_bricks", {"placements": bad_over_box}, "d1"),
                build.ToolCall("place_bricks", {"placements": bad_missing}, "d2"),
                build.ToolCall("place_bricks", {"placements": valid_step2}, "d3"),
            ],
        ),
    ]
    client = ScriptedTurnClient(replies)
    out_root = tmp_path / "runs"

    summary = build.run_build(model_dir, client, out_root, "mock:random", 1, renderer=FakeRenderer())
    assert summary["stop_reason"] == "done"

    run_dir = out_root / "twobrick" / "mock-random" / "1"
    log_lines = [json.loads(line) for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    tool_logs = [entry for entry in log_lines if entry["tool"] != "reply"]
    assert "unknown brick" in tool_logs[1]["answer"].lower()
    assert "invalid 'x'" in tool_logs[2]["answer"].lower()
    assert "limit reached" in tool_logs[3]["answer"].lower()
    assert "not enough" in tool_logs[4]["answer"].lower()
    assert "missing field 'yaw'" in tool_logs[5]["answer"].lower()

    attempts = json.loads((run_dir / "attempts.json").read_text(encoding="utf-8"))
    assert len(attempts) == 2
    assert (attempts[0]["step"], attempts[0]["call"]) == (1, 1)
    assert attempts[0]["placements"][0]["brick"] == "3001"
    assert (attempts[1]["step"], attempts[1]["call"]) == (2, 3)
    assert attempts[1]["placements"][0]["brick"] == "3003"


def test_place_bricks_replaces_step_and_reports_physics(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    step1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    floating_step2 = [{"brick": "3003", "colour": 1, "x": 10, "z": 10, "y": 10, "yaw": 0}]
    connected_step2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]
    replies = [
        build.ClientReply(
            text="",
            tool_calls=[
                build.ToolCall("place_bricks", {"placements": step1}, "p1"),
                build.ToolCall("next_step", {}, "n1"),
            ],
        ),
        build.ClientReply(
            text="",
            tool_calls=[
                build.ToolCall("place_bricks", {"placements": floating_step2}, "p2a"),
                build.ToolCall("place_bricks", {"placements": connected_step2}, "p2b"),
                build.ToolCall("next_step", {}, "n2"),
            ],
        ),
    ]
    out_root = tmp_path / "runs"
    summary = build.run_build(model_dir, ScriptedTurnClient(replies), out_root, "mock:oracle", 1, renderer=FakeRenderer())
    assert summary["physics_problems"] == []

    run_dir = out_root / "twobrick" / "mock-oracle" / "1"
    log_lines = [json.loads(line) for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    place_logs = [entry for entry in log_lines if entry["tool"] == "place_bricks"]
    assert "not held by any stud" in place_logs[1]["answer"].lower()
    assert "physical problems: none." in place_logs[2]["answer"].lower()

    attempts = json.loads((run_dir / "attempts.json").read_text(encoding="utf-8"))
    assert [(entry["step"], entry["call"]) for entry in attempts] == [(1, 1), (2, 1), (2, 2)]
    assert attempts[2]["placements"][0]["x"] == 1.0


def test_looking_tools_limit_and_truncation(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path, extra_long_part=True)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)

    step1_calls = [build.ToolCall("look_at_brick", {"brick": "3001"}, f"l{i}") for i in range(5)]
    step1_calls += [build.ToolCall("read_brick_data", {"brick": "9999"}, f"r{i}") for i in range(6)]
    replies = [
        build.ClientReply(text="", tool_calls=step1_calls),
        build.ClientReply(
            text="",
            tool_calls=[
                build.ToolCall(
                    "place_bricks",
                    {"placements": [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]},
                    "p1",
                ),
                build.ToolCall("next_step", {}, "n1"),
            ],
        ),
        build.ClientReply(
            text="",
            tool_calls=[
                build.ToolCall("look_at_brick", {"brick": "3003"}, "l_step2"),
                build.ToolCall("next_step", {}, "n2"),
            ],
        ),
    ]
    client = ScriptedTurnClient(replies)
    out_root = tmp_path / "runs"

    summary = build.run_build(model_dir, client, out_root, "mock:oracle", 1, renderer=FakeRenderer())
    run_dir = out_root / "twobrick" / "mock-oracle" / "1"
    log_lines = [json.loads(line) for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()]

    tool_logs = [entry for entry in log_lines if entry["tool"] != "reply"]
    assert "truncated" in tool_logs[5]["answer"].lower()
    assert len(tool_logs[5]["answer"]) <= build.MAX_BRICK_DATA_CHARS
    assert tool_logs[10]["answer"] == "limit reached"
    assert summary["bricks_opened"] == 3
    assert len(summary["bricks_left_over"]) == 1
    assert summary["bricks_left_over"][0]["part"] == "3003"


def test_twelve_turn_limit_ends_step(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)

    replies = [build.ClientReply(text=f"thinking {i}", tool_calls=[]) for i in range(12)]
    replies.append(
        build.ClientReply(
            text="",
            tool_calls=[
                build.ToolCall(
                    "place_bricks",
                    {"placements": [{"brick": "3003", "colour": 1, "x": 0, "z": 0, "y": 0, "yaw": 0}]},
                    "p2",
                ),
                build.ToolCall("next_step", {}, "n2"),
            ],
        )
    )
    client = ScriptedTurnClient(replies)
    out_root = tmp_path / "runs"

    summary = build.run_build(model_dir, client, out_root, "mock:oracle", 1, renderer=FakeRenderer())
    assert summary["steps_done"] == 2
    assert summary["stop_reason"] == "done"

    run_dir = out_root / "twobrick" / "mock-oracle" / "1"
    log_lines = [json.loads(line) for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    step1_logs = [entry for entry in log_lines if entry["step"] == 1]
    assert len(step1_logs) == 12
    assert all(entry["tool"] == "reply" for entry in step1_logs)
    build_ldr = (run_dir / "build.ldr").read_text(encoding="utf-8")
    assert sum(1 for line in build_ldr.splitlines() if line.strip() == "0 STEP") == 2


def test_cost_limit_and_resume_and_existing_dir_refused(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    out_root = tmp_path / "runs"

    wrong_step1 = [{"brick": "3001", "colour": 4, "x": 5, "z": 5, "y": 0, "yaw": 0}]
    right_step1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    right_step2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]

    first_replies = [
        build.ClientReply(
            text="",
            tool_calls=[build.ToolCall("place_bricks", {"placements": wrong_step1}, "a1")],
            tokens_in=10,
            tokens_out=5,
            cost=0.25,
        ),
        build.ClientReply(
            text="",
            tool_calls=[
                build.ToolCall("place_bricks", {"placements": right_step1}, "a2"),
                build.ToolCall("next_step", {}, "a3"),
            ],
            tokens_in=12,
            tokens_out=6,
            cost=0.35,
        ),
    ]
    summary1 = build.run_build(
        model_dir,
        ScriptedTurnClient(first_replies),
        out_root,
        "mock:oracle",
        1,
        max_cost=0.5,
        renderer=FakeRenderer(),
    )
    assert summary1["stop_reason"] == "cost_limit"
    assert summary1["steps_done"] == 1
    assert summary1["last_step"] == 1
    assert summary1["cost"] == pytest.approx(0.6)

    with pytest.raises(build.BuildError, match="already exists"):
        build.run_build(
            model_dir,
            build.MockClient([right_step1, right_step2]),
            out_root,
            "mock:oracle",
            1,
            renderer=FakeRenderer(),
        )

    resume_client = RecordingMockClient([right_step1, right_step2])
    summary2 = build.run_build(
        model_dir,
        resume_client,
        out_root,
        "mock:oracle",
        1,
        max_cost=2.0,
        resume=True,
        renderer=FakeRenderer(),
    )
    assert summary2["stop_reason"] == "done"
    assert summary2["steps_done"] == 2
    assert summary2["cost"] == pytest.approx(0.6)
    assert summary2["tokens_in"] == 22
    assert summary2["tokens_out"] == 11
    assert len(resume_client.initial_message_lengths) == 1
    step2_intro = resume_client.first_user_contents[0][0]["text"]
    assert "Step 2 of 2" in step2_intro
    assert '"x": 0.0' in step2_intro
    assert '"x": 5.0' not in step2_intro


def test_works_in_copy_without_truth_ldr(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    src_dir = _make_model_dir(tmp_path, name="orig")
    (src_dir / "truth.ldr").write_text("0 secret\n", encoding="utf-8")

    copy_dir = tmp_path / "public_copy"
    shutil.copytree(src_dir, copy_dir, ignore=shutil.ignore_patterns("truth.ldr"))
    assert not (copy_dir / "truth.ldr").exists()

    script_steps = [
        [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}],
        [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}],
    ]
    summary = build.run_build(
        copy_dir,
        build.MockClient(script_steps),
        tmp_path / "runs",
        "mock:oracle",
        1,
        renderer=FakeRenderer(),
    )
    assert summary["stop_reason"] == "done"
    assert summary["steps_done"] == 2


def test_cli_validation_and_mock_script(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    script_path = tmp_path / "script.json"
    script_path.write_text(
        json.dumps(
            {
                "kind": "oracle",
                "steps": [
                    [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}],
                    [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}],
                ],
            }
        ),
        encoding="utf-8",
    )
    out_root = tmp_path / "runs"

    with pytest.raises(SystemExit) as exc_unknown:
        build.main([str(model_dir), "--llm", "unknown:model", "--run", "1", "--out", str(out_root)])
    assert exc_unknown.value.code == 2

    with pytest.raises(SystemExit) as exc_noscript:
        build.main([str(model_dir), "--llm", "mock:oracle", "--run", "1", "--out", str(out_root)])
    assert exc_noscript.value.code == 2

    class FakeBuildRenderer(FakeRenderer):
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            pass

    monkeypatch.setattr(build, "BuildRenderer", FakeBuildRenderer)
    rc = build.main(
        [
            str(model_dir),
            "--llm",
            "mock:random",
            "--run",
            "7",
            "--out",
            str(out_root),
            "--script",
            str(script_path),
        ]
    )
    assert rc == 0
    run_dir = out_root / "twobrick" / "mock-random" / "7"
    assert (run_dir / "build.ldr").is_file()
    assert (run_dir / "summary.json").is_file()
    assert (run_dir / "attempts.json").is_file()
    assert (run_dir / "log.jsonl").is_file()


@pytest.mark.skipif(not os.environ.get("LDRAW_DIR"), reason="LDRAW_DIR is not set")
def test_real_ldraw_library_parts_with_fake_renderer(tmp_path: pathlib.Path) -> None:
    model_dir = _make_model_dir(tmp_path, name="realparts")
    script_steps = [
        [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}],
        [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}],
    ]
    summary = build.run_build(
        model_dir,
        build.MockClient(script_steps),
        tmp_path / "runs",
        "mock:oracle",
        1,
        renderer=FakeRenderer(),
    )
    assert summary["stop_reason"] == "done"
    assert summary["steps_done"] == 2


def test_build_then_score_build_with_correction(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    (model_dir / "truth.ldr").write_text(
        "0 truth\n"
        "1 4 40 0 20 1 0 0 0 1 0 0 0 1 3001.dat\n"
        "0 STEP\n"
        "1 1 40 -24 20 1 0 0 0 1 0 0 0 1 3003.dat\n"
        "0 STEP\n",
        encoding="utf-8",
    )

    step1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    wrong_step2 = [{"brick": "3003", "colour": 1, "x": 10, "z": 10, "y": 10, "yaw": 0}]
    right_step2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]
    replies = [
        build.ClientReply(
            text="",
            tool_calls=[
                build.ToolCall("place_bricks", {"placements": step1}, "p1"),
                build.ToolCall("next_step", {}, "n1"),
            ],
        ),
        build.ClientReply(
            text="",
            tool_calls=[
                build.ToolCall("place_bricks", {"placements": wrong_step2}, "p2a"),
                build.ToolCall("place_bricks", {"placements": right_step2}, "p2b"),
                build.ToolCall("next_step", {}, "n2"),
            ],
        ),
    ]
    out_root = tmp_path / "runs"
    build.run_build(model_dir, ScriptedTurnClient(replies), out_root, "mock:oracle", 1, renderer=FakeRenderer())
    run_dir = out_root / "twobrick" / "mock-oracle" / "1"
    score._sampled_outline.cache_clear()
    try:
        scored = score.score_build(model_dir, run_dir)
    finally:
        score._sampled_outline.cache_clear()
    assert isinstance(scored, dict)
    assert "corrections" in scored
    assert scored["corrections"]["tried"] == 1
    assert scored["corrections"]["fixed"] == 1


def test_missing_steps_pictures_fails_before_step_one(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    shutil.rmtree(model_dir / "steps")
    out_root = tmp_path / "runs"

    with pytest.raises(build.BuildError, match=f"no steps/ pictures in {model_dir}; run prep without --no-pictures"):
        build.run_build(
            model_dir,
            build.MockClient([[{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]]),
            out_root,
            "mock:oracle",
            1,
            renderer=FakeRenderer(),
        )
    assert not (out_root / "twobrick").exists()


def test_resume_validation_and_log_truncation(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    out_root = tmp_path / "runs"

    # Missing run folder on --resume must fail and not create the folder.
    missing_run = out_root / "twobrick" / "mock-oracle" / "9"
    with pytest.raises(build.BuildError, match=f"no run to resume at {missing_run}"):
        build.run_build(model_dir, build.MockClient([]), out_root, "mock:oracle", 9, resume=True, renderer=FakeRenderer())
    assert not missing_run.exists()

    # Finished run (stop_reason done) must not be reset via resume.
    step1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    step2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]
    done_summary = build.run_build(
        model_dir, build.MockClient([step1, step2]), out_root, "mock:oracle", 1, renderer=FakeRenderer()
    )
    assert done_summary["placed_per_step"] == [1, 1]
    with pytest.raises(build.BuildError, match="already finished"):
        build.run_build(model_dir, build.MockClient([step1, step2]), out_root, "mock:oracle", 1, resume=True, renderer=FakeRenderer())

    # Corrupt summary.json raises BuildError (main prints error: and exits 2).
    run2_dir = out_root / "twobrick" / "mock-oracle" / "2"
    run2_dir.mkdir(parents=True)
    run_info_text = json.dumps(build._make_run_info(model_dir, 2, "mock:oracle", build.MockClient([]), None))
    (run2_dir / "run.json").write_text(run_info_text, encoding="utf-8")
    (run2_dir / "summary.json").write_text("{corrupt", encoding="utf-8")
    script_path = tmp_path / "script.json"
    script_path.write_text(json.dumps({"steps": [step1, step2]}), encoding="utf-8")
    rc = build.main(
        [str(model_dir), "--llm", "mock:oracle", "--run", "2", "--out", str(out_root), "--script", str(script_path), "--resume"]
    )
    assert rc == 2
    assert "error:" in capsys.readouterr().err

    # Inconsistent run folder (0 STEP without attempts entry or empty placed_per_step) writes nothing.
    run3_dir = out_root / "twobrick" / "mock-oracle" / "3"
    run3_dir.mkdir(parents=True)
    (run3_dir / "run.json").write_text(run_info_text, encoding="utf-8")
    build_ldr_text = "0 twobrick\n1 4 40 0 20 1 0 0 0 1 0 0 0 1 3001.dat\n0 STEP\n"
    (run3_dir / "build.ldr").write_text(build_ldr_text, encoding="utf-8")
    (run3_dir / "attempts.json").write_text("[]\n", encoding="utf-8")
    with pytest.raises(build.BuildError, match="run folder is inconsistent, not resuming"):
        build.run_build(model_dir, build.MockClient([step1, step2]), out_root, "mock:oracle", 3, resume=True, renderer=FakeRenderer())
    assert not (run3_dir / "summary.json").exists()
    assert (run3_dir / "build.ldr").read_text(encoding="utf-8") == build_ldr_text

    # Known empty step (placed_per_step: [0]) resumes cleanly, appends a resume event, and keeps prior log events.
    run4_dir = out_root / "twobrick" / "mock-oracle" / "4"
    run4_dir.mkdir(parents=True)
    (run4_dir / "run.json").write_text(run_info_text, encoding="utf-8")
    (run4_dir / "build.ldr").write_text("0 twobrick\n0 STEP\n", encoding="utf-8")
    (run4_dir / "attempts.json").write_text("[]\n", encoding="utf-8")
    (run4_dir / "conversation.json").write_text(
        json.dumps({"step_ends": [1], "messages": [{"role": "user", "content": "x"}]}), encoding="utf-8"
    )
    (run4_dir / "summary.json").write_text(
        json.dumps(
            {
                "cost": 0.99,
                "tokens_in": 999,
                "tokens_out": 999,
                "seconds": 9.0,
                "bricks_opened": 0,
                "calls": {"look_at_brick": 0, "read_brick_data": 0, "place_bricks": 1, "next_step": 1},
                "stop_reason": "error",
                "steps_done": 1,
                "last_step": 1,
                "placed_per_step": [0],
            }
        ),
        encoding="utf-8",
    )
    log_events = [
        {"step": 1, "tool": "next_step", "arguments": {}, "answer": "Step 1 finished.", "tokens": {"in": 5, "out": 2}, "cost": 0.1, "seconds": 0.1},
        {"step": 2, "tool": "place_bricks", "arguments": {}, "answer": "partial", "tokens": {"in": 90, "out": 90}, "cost": 0.89, "seconds": 8.9},
    ]
    (run4_dir / "log.jsonl").write_text("\n".join(json.dumps(ev) for ev in log_events) + "\n", encoding="utf-8")
    resumed = build.run_build(
        model_dir,
        build.MockClient([[], step2]),
        out_root,
        "mock:oracle",
        4,
        resume=True,
        renderer=FakeRenderer(),
    )
    assert resumed["stop_reason"] == "done"
    assert resumed["placed_per_step"] == [0, 1]
    assert resumed["cost"] == pytest.approx(0.99)
    assert resumed["tokens_in"] == 999
    assert resumed["tokens_out"] == 999
    assert resumed["tokens_cached"] == 0
    assert resumed["tokens_cache_written"] == 0
    assert resumed["calls"] == {"look_at_brick": 0, "read_brick_data": 0, "place_bricks": 2, "next_step": 2}
    final_log = [json.loads(line) for line in (run4_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(ev["step"], ev["tool"]) for ev in final_log] == [
        (1, "next_step"),
        (2, "place_bricks"),
        (2, "resume"),
        (2, "reply"),
        (2, "place_bricks"),
        (2, "next_step"),
    ]
    assert final_log[2]["arguments"]["last_step"] == 1
    assert "time" in final_log[2]["arguments"]


def test_physics_feedback_splits_step_and_truncates_earlier(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path, name="manyproblems")
    task = json.loads((model_dir / "task.json").read_text(encoding="utf-8"))
    task["bricks"][0]["quantity"] = 13
    task["bricks"][1]["quantity"] = 2
    (model_dir / "task.json").write_text(json.dumps(task, indent=2), encoding="utf-8")

    step1 = [
        {"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0},
        {"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0},
    ] + [{"brick": "3001", "colour": 4, "x": 10 * (i + 1), "z": 0, "y": 0, "yaw": 0} for i in range(12)]
    step2 = [{"brick": "3003", "colour": 1, "x": 200, "z": 200, "y": 5, "yaw": 0}]

    out_root = tmp_path / "runs"
    build.run_build(model_dir, build.MockClient([step1, step2]), out_root, "mock:oracle", 1, renderer=FakeRenderer())

    run_dir = out_root / "manyproblems" / "mock-oracle" / "1"
    log_lines = [json.loads(line) for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    place_logs = [entry for entry in log_lines if entry["tool"] == "place_bricks"]
    step2_answer = place_logs[1]["answer"]
    assert "Problems with this step's bricks:" in step2_answer
    assert "Problems from earlier steps:" in step2_answer
    step_section, earlier_section = step2_answer.split("Problems from earlier steps:\n", 1)
    assert "3003 #15" in step_section
    earlier_lines = earlier_section.splitlines()
    assert len(earlier_lines) == 11
    assert earlier_lines[-1] == "and 2 more"


def _place_and_next(placements: list[dict[str, Any]], tag: str) -> build.ClientReply:
    return build.ClientReply(
        text="",
        tool_calls=[
            build.ToolCall("place_bricks", {"placements": placements}, f"p{tag}"),
            build.ToolCall("next_step", {}, f"n{tag}"),
        ],
    )


def test_next_step_after_refused_placements_keeps_step_open(tmp_path: pathlib.Path, monkeypatch) -> None:
    monkeypatch.setenv("LDRAW_DIR", str(_make_ldraw_lib(tmp_path)))
    model_dir = _make_model_dir(tmp_path)
    good1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    good2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]
    client = ScriptedTurnClient(
        [_place_and_next(good1 * 50, "a"), _place_and_next(good1, "b"), _place_and_next(good2, "c")]
    )
    result = build.run_build(model_dir, client, tmp_path / "runs", "mock", 1, renderer=FakeRenderer())
    assert client.index == 3
    assert result["calls"]["next_step"] == 2
    run_dir = tmp_path / "runs" / model_dir.name / "mock" / "1"
    events = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]
    answers = [event["answer"] for event in events if event["tool"] == "next_step"]
    assert answers == [build.STEP_STAYS_OPEN_TEXT, "Step 1 finished.", "Step 2 finished."]
    assert "3001" in (run_dir / "build.ldr").read_text()


def test_refused_last_try_with_next_step_ends_step(tmp_path: pathlib.Path, monkeypatch) -> None:
    monkeypatch.setenv("LDRAW_DIR", str(_make_ldraw_lib(tmp_path)))
    model_dir = _make_model_dir(tmp_path)
    bad = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}] * 50
    good2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]
    client = ScriptedTurnClient([_place_and_next(bad, tag) for tag in "abc"] + [_place_and_next(good2, "d")])
    result = build.run_build(model_dir, client, tmp_path / "runs", "mock", 1, renderer=FakeRenderer())
    assert client.index == 4
    assert result["calls"]["next_step"] == 2


def test_calls_after_next_step_are_not_run(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)

    class RecordingToolResultClient(ScriptedTurnClient):
        def __init__(self, replies: list[build.ClientReply]) -> None:
            super().__init__(replies)
            self.tool_results: list[tuple[str, str]] = []

        def append_tool_result(self, messages: list[dict[str, Any]], tool_call: build.ToolCall, text: str) -> None:
            self.tool_results.append((tool_call.id, text))
            super().append_tool_result(messages, tool_call, text)

    step1_a = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    step1_b = [{"brick": "3001", "colour": 4, "x": 5, "z": 5, "y": 0, "yaw": 0}]
    step2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]
    client = RecordingToolResultClient(
        [
            build.ClientReply(
                text="",
                tool_calls=[
                    build.ToolCall("place_bricks", {"placements": step1_a}, "p1"),
                    build.ToolCall("next_step", {}, "n1"),
                    build.ToolCall("place_bricks", {"placements": step1_b}, "p1_ignored"),
                    build.ToolCall("next_step", {}, "n1_ignored"),
                ],
            ),
            build.ClientReply(
                text="",
                tool_calls=[
                    build.ToolCall("place_bricks", {"placements": step2}, "p2"),
                    build.ToolCall("next_step", {}, "n2"),
                ],
            ),
        ]
    )
    renderer = FakeRenderer()
    out_root = tmp_path / "runs"

    summary = build.run_build(model_dir, client, out_root, "mock:oracle", 1, renderer=renderer)
    assert summary["calls"] == {"look_at_brick": 0, "read_brick_data": 0, "place_bricks": 2, "next_step": 2}
    assert renderer.build_calls == [0, 1, 1, 2]
    assert client.tool_results[2] == ("p1_ignored", "Step already ended; this call was not run.")
    assert client.tool_results[3] == ("n1_ignored", "Step already ended; this call was not run.")

    run_dir = out_root / "twobrick" / "mock-oracle" / "1"
    attempts = json.loads((run_dir / "attempts.json").read_text(encoding="utf-8"))
    assert [(entry["step"], entry["call"]) for entry in attempts] == [(1, 1), (2, 1)]
    assert attempts[0]["placements"][0]["x"] == 0.0


def test_tool_messages_text_only_and_one_user_picture_message(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)

    step1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    step2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]
    client = ScriptedTurnClient(
        [
            build.ClientReply(
                text="",
                tool_calls=[
                    build.ToolCall("look_at_brick", {"brick": "3001"}, "l1"),
                    build.ToolCall("read_brick_data", {"brick": "3001"}, "r1"),
                    build.ToolCall("place_bricks", {"placements": step1}, "p1"),
                ],
            ),
            build.ClientReply(
                text="",
                tool_calls=[build.ToolCall("next_step", {}, "n1")],
            ),
            build.ClientReply(
                text="",
                tool_calls=[
                    build.ToolCall("place_bricks", {"placements": step2}, "p2"),
                    build.ToolCall("next_step", {}, "n2"),
                ],
            ),
        ]
    )

    build.run_build(model_dir, client, tmp_path / "runs", "mock:oracle", 1, renderer=FakeRenderer())

    turn2_history = client.seen_histories[1]
    tool_messages = [msg for msg in turn2_history if msg["role"] == "tool"]
    assert len(tool_messages) == 3
    assert all(isinstance(msg["content"], str) for msg in tool_messages)

    user_messages = [msg for msg in turn2_history if msg["role"] == "user"]
    assert len(user_messages) == 2
    assert turn2_history[-1] == user_messages[1]
    pic_parts = user_messages[1]["content"]
    assert [part["type"] for part in pic_parts] == ["text", "image_url", "text", "image_url"]
    assert "look_at_brick" in pic_parts[0]["text"]
    assert "3001" in pic_parts[0]["text"]
    assert "place_bricks" in pic_parts[2]["text"]

    step2_history = client.seen_histories[2]
    assert len(step2_history) == 9
    assert step2_history[:8] == client.seen_histories[1] + step2_history[6:8]
    step2_text = step2_history[-1]["content"][0]["text"]
    assert step2_text.startswith("Model: twobrick. Step 2 of 2.")
    assert "Rules:" not in step2_text


def test_count_build_ldr_steps_skips_step_header(tmp_path: pathlib.Path) -> None:
    empty_ldr = tmp_path / "step_header_only.ldr"
    empty_ldr.write_text("0 STEP\n", encoding="utf-8")
    assert build._count_build_ldr_steps(empty_ldr) == 0

    one_step_ldr = tmp_path / "step_header_one_step.ldr"
    one_step_ldr.write_text("0 STEP\n1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n0 STEP\n", encoding="utf-8")
    assert build._count_build_ldr_steps(one_step_ldr) == 1


def _make_three_step_model_dir(tmp_path: pathlib.Path, name: str = "threebrick") -> pathlib.Path:
    model_dir = tmp_path / name
    steps_dir = model_dir / "steps"
    steps_dir.mkdir(parents=True)
    task = {
        "name": name,
        "steps": 3,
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
                "quantity": 2,
            },
        ],
    }
    (model_dir / "task.json").write_text(json.dumps(task, indent=2), encoding="utf-8")
    for step in range(1, 4):
        Image.new("RGB", (64, 64), (200, 200, 240)).save(steps_dir / f"{step:03d}.png")
    return model_dir


def test_resume_keeps_failed_step_cost_and_appends_log(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_three_step_model_dir(tmp_path)
    out_root = tmp_path / "runs"

    step1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    step2 = [{"brick": "3003", "colour": 1, "x": 0, "z": 0, "y": 3, "yaw": 0}]
    step3 = [{"brick": "3003", "colour": 1, "x": 2, "z": 0, "y": 3, "yaw": 0}]

    class FailOnSecondStep3Call(build.Client):
        def __init__(self) -> None:
            self.step3_calls = 0

        def next_turn(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> build.ClientReply:
            text = _last_step_text(messages)
            if "Step 1 of 3" in text:
                return build.ClientReply(
                    text="",
                    tool_calls=[
                        build.ToolCall("place_bricks", {"placements": step1}, "p1"),
                        build.ToolCall("next_step", {}, "n1"),
                    ],
                    tokens_in=10,
                    tokens_out=5,
                    cost=0.10,
                )
            if "Step 2 of 3" in text:
                return build.ClientReply(
                    text="",
                    tool_calls=[
                        build.ToolCall("place_bricks", {"placements": step2}, "p2"),
                        build.ToolCall("next_step", {}, "n2"),
                    ],
                    tokens_in=10,
                    tokens_out=5,
                    cost=0.10,
                )
            self.step3_calls += 1
            if self.step3_calls == 1:
                return build.ClientReply(
                    text="",
                    tool_calls=[build.ToolCall("look_at_brick", {"brick": "3001"}, "l3")],
                    tokens_in=20,
                    tokens_out=10,
                    cost=0.50,
                )
            raise RuntimeError("client boom on step 3")

    with pytest.raises(RuntimeError, match="client boom on step 3"):
        build.run_build(model_dir, FailOnSecondStep3Call(), out_root, "mock:oracle", 1, renderer=FakeRenderer())

    run_dir = out_root / "threebrick" / "mock-oracle" / "1"
    mid_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert mid_summary["stop_reason"] == "error"
    assert mid_summary["last_step"] == 2
    assert mid_summary["cost"] == pytest.approx(0.70)

    resumed = build.run_build(
        model_dir,
        ScriptedTurnClient(
            [
                build.ClientReply(
                    text="",
                    tool_calls=[
                        build.ToolCall("place_bricks", {"placements": step3}, "p3"),
                        build.ToolCall("next_step", {}, "n3"),
                    ],
                    tokens_in=8,
                    tokens_out=4,
                    cost=0.25,
                )
            ]
        ),
        out_root,
        "mock:oracle",
        1,
        resume=True,
        renderer=FakeRenderer(),
    )
    assert resumed["stop_reason"] == "done"
    assert resumed["steps_done"] == 3
    assert resumed["cost"] == pytest.approx(0.95)
    assert resumed["tokens_in"] == 48
    assert resumed["tokens_out"] == 24
    assert resumed["bricks_opened"] == 1
    assert resumed["calls"] == {"look_at_brick": 1, "read_brick_data": 0, "place_bricks": 3, "next_step": 3}
    final_log = [json.loads(line) for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(ev["step"], ev["tool"]) for ev in final_log] == [
        (1, "reply"),
        (1, "place_bricks"),
        (1, "next_step"),
        (2, "reply"),
        (2, "place_bricks"),
        (2, "next_step"),
        (3, "reply"),
        (3, "look_at_brick"),
        (3, "resume"),
        (3, "reply"),
        (3, "place_bricks"),
        (3, "next_step"),
    ]
    assert final_log[8]["arguments"]["last_step"] == 2


def test_resume_after_kill_after_first_save_write(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    out_root = tmp_path / "runs"
    step1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    step2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]

    orig_replace = os.replace
    replace_count = 0

    def kill_after_first(src, dst) -> None:
        nonlocal replace_count
        replace_count += 1
        orig_replace(src, dst)
        if replace_count == 3:
            raise RuntimeError("killed after build.ldr")

    monkeypatch.setattr(os, "replace", kill_after_first)
    with pytest.raises(RuntimeError, match="killed after build.ldr"):
        build.run_build(model_dir, build.MockClient([step1, step2]), out_root, "mock:oracle", 1, renderer=FakeRenderer())

    monkeypatch.setattr(os, "replace", orig_replace)
    run_dir = out_root / "twobrick" / "mock-oracle" / "1"
    assert (run_dir / "build.ldr").is_file()
    assert not (run_dir / "attempts.json").exists()
    assert not (run_dir / "summary.json").exists()

    resumed = build.run_build(
        model_dir,
        RecordingMockClient([step1, step2]),
        out_root,
        "mock:oracle",
        1,
        resume=True,
        renderer=FakeRenderer(),
    )
    assert resumed["stop_reason"] == "done"
    assert resumed["placed_per_step"] == [1, 1]


def test_resume_after_kill_on_second_save_file(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    out_root = tmp_path / "runs"
    step1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    step2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]

    orig_replace = os.replace
    replace_count = 0

    def kill_on_second_file(src, dst) -> None:
        nonlocal replace_count
        replace_count += 1
        if replace_count == 8:
            raise RuntimeError("killed replacing attempts.json")
        orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", kill_on_second_file)
    with pytest.raises(RuntimeError, match="killed replacing attempts.json"):
        build.run_build(model_dir, build.MockClient([step1, step2]), out_root, "mock:oracle", 1, renderer=FakeRenderer())

    monkeypatch.setattr(os, "replace", orig_replace)
    run_dir = out_root / "twobrick" / "mock-oracle" / "1"
    assert build._count_build_ldr_steps(run_dir / "build.ldr") == 2
    assert json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["last_step"] == 1
    assert len(json.loads((run_dir / "attempts.json").read_text(encoding="utf-8"))) == 1

    client = RecordingMockClient([step1, step2])
    resumed = build.run_build(model_dir, client, out_root, "mock:oracle", 1, resume=True, renderer=FakeRenderer())
    assert resumed["stop_reason"] == "done"
    assert resumed["placed_per_step"] == [1, 1]
    assert len(client.initial_message_lengths) == 1
    assert "Step 2 of 2" in client.first_user_contents[0][0]["text"]


def test_resume_after_kill_on_third_save_file(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    out_root = tmp_path / "runs"
    step1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    step2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]

    orig_replace = os.replace
    replace_count = 0

    def kill_on_third_file(src, dst) -> None:
        nonlocal replace_count
        replace_count += 1
        if replace_count == 9:
            raise RuntimeError("killed replacing summary.json")
        orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", kill_on_third_file)
    with pytest.raises(RuntimeError, match="killed replacing summary.json"):
        build.run_build(model_dir, build.MockClient([step1, step2]), out_root, "mock:oracle", 1, renderer=FakeRenderer())

    monkeypatch.setattr(os, "replace", orig_replace)
    run_dir = out_root / "twobrick" / "mock-oracle" / "1"
    assert build._count_build_ldr_steps(run_dir / "build.ldr") == 2
    assert json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["last_step"] == 1
    assert len(json.loads((run_dir / "attempts.json").read_text(encoding="utf-8"))) == 2

    resumed = build.run_build(model_dir, build.MockClient([step1, step2]), out_root, "mock:oracle", 1, resume=True, renderer=FakeRenderer())
    assert resumed["stop_reason"] == "done"
    assert resumed["placed_per_step"] == [1, 1]
    attempts = json.loads((run_dir / "attempts.json").read_text(encoding="utf-8"))
    assert [(entry["step"], entry["call"]) for entry in attempts] == [(1, 1), (2, 1)]
    final_log = [json.loads(line) for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(ev["step"], ev["tool"]) for ev in final_log] == [
        (1, "reply"),
        (1, "place_bricks"),
        (1, "next_step"),
        (2, "reply"),
        (2, "place_bricks"),
        (2, "next_step"),
        (2, "resume"),
        (2, "reply"),
        (2, "place_bricks"),
        (2, "next_step"),
    ]


def test_resume_refuses_summary_ahead_and_bad_attempts(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    out_root = tmp_path / "runs"
    step1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    run_info_text = json.dumps(build._make_run_info(model_dir, 2, "mock:oracle", build.MockClient([]), None))

    # Summary ahead of build.ldr is refused.
    run1_dir = out_root / "twobrick" / "mock-oracle" / "1"
    run1_dir.mkdir(parents=True)
    (run1_dir / "run.json").write_text(run_info_text, encoding="utf-8")
    (run1_dir / "build.ldr").write_text("0 twobrick\n1 4 40 0 20 1 0 0 0 1 0 0 0 1 3001.dat\n0 STEP\n", encoding="utf-8")
    (run1_dir / "attempts.json").write_text(json.dumps([{"step": 1, "call": 1, "placements": step1}]), encoding="utf-8")
    (run1_dir / "summary.json").write_text(
        json.dumps({"stop_reason": "error", "steps_done": 2, "last_step": 2, "placed_per_step": [1, 0]}),
        encoding="utf-8",
    )
    with pytest.raises(build.BuildError, match="run folder is inconsistent, not resuming"):
        build.run_build(model_dir, build.MockClient([]), out_root, "mock:oracle", 1, resume=True, renderer=FakeRenderer())
    assert not (run1_dir / "log.jsonl").exists()

    # Attempts entry without a placements list is refused and writes nothing.
    run2_dir = out_root / "twobrick" / "mock-oracle" / "2"
    run2_dir.mkdir(parents=True)
    (run2_dir / "run.json").write_text(run_info_text, encoding="utf-8")
    (run2_dir / "build.ldr").write_text("0 twobrick\n1 4 40 0 20 1 0 0 0 1 0 0 0 1 3001.dat\n0 STEP\n", encoding="utf-8")
    (run2_dir / "attempts.json").write_text(json.dumps([{"step": 1, "call": 1}]), encoding="utf-8")
    (run2_dir / "summary.json").write_text(
        json.dumps({"stop_reason": "error", "steps_done": 1, "last_step": 1, "placed_per_step": [1]}),
        encoding="utf-8",
    )
    with pytest.raises(build.BuildError, match="placements"):
        build.run_build(model_dir, build.MockClient([]), out_root, "mock:oracle", 2, resume=True, renderer=FakeRenderer())
    assert not (run2_dir / "log.jsonl").exists()

    # Attempts entry whose count differs from placed_per_step is refused and writes nothing.
    run3_dir = out_root / "twobrick" / "mock-oracle" / "3"
    run3_dir.mkdir(parents=True)
    (run3_dir / "run.json").write_text(run_info_text, encoding="utf-8")
    (run3_dir / "build.ldr").write_text("0 twobrick\n1 4 40 0 20 1 0 0 0 1 0 0 0 1 3001.dat\n0 STEP\n", encoding="utf-8")
    (run3_dir / "attempts.json").write_text(json.dumps([{"step": 1, "call": 1, "placements": step1}]), encoding="utf-8")
    (run3_dir / "summary.json").write_text(
        json.dumps({"stop_reason": "error", "steps_done": 1, "last_step": 1, "placed_per_step": [2]}),
        encoding="utf-8",
    )
    with pytest.raises(build.BuildError, match="placed_per_step"):
        build.run_build(model_dir, build.MockClient([]), out_root, "mock:oracle", 3, resume=True, renderer=FakeRenderer())
    assert not (run3_dir / "log.jsonl").exists()


@pytest.mark.parametrize(
    ("filename", "payload"),
    [
        ("summary.json", b"[]\n"),
        ("attempts.json", b'"not a list"\n'),
        ("log.jsonl", b"not json\n"),
        ("build.ldr", b"\xff\xfe0 STEP\n"),
    ],
)
def test_resume_refuses_corrupt_run_files_cleanly(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    filename: str,
    payload: bytes,
) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    out_root = tmp_path / "runs"
    step1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    step2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]

    run_dir = out_root / "twobrick" / "mock-oracle" / "1"
    run_dir.mkdir(parents=True)
    run_info_text = json.dumps(build._make_run_info(model_dir, 2, "mock:oracle", build.MockClient([]), None))
    (run_dir / "run.json").write_text(run_info_text, encoding="utf-8")
    (run_dir / "build.ldr").write_text("0 twobrick\n0 STEP\n", encoding="utf-8")
    (run_dir / "attempts.json").write_text("[]\n", encoding="utf-8")
    (run_dir / "summary.json").write_text(
        json.dumps({"stop_reason": "error", "steps_done": 1, "last_step": 1, "placed_per_step": [0]}),
        encoding="utf-8",
    )
    (run_dir / "log.jsonl").write_text("", encoding="utf-8")
    (run_dir / filename).write_bytes(payload)

    with pytest.raises(build.BuildError):
        build.run_build(model_dir, build.MockClient([step1, step2]), out_root, "mock:oracle", 1, resume=True, renderer=FakeRenderer())

    script_path = tmp_path / "script.json"
    script_path.write_text(json.dumps({"steps": [step1, step2]}), encoding="utf-8")
    rc = build.main(
        [str(model_dir), "--llm", "mock:oracle", "--run", "1", "--out", str(out_root), "--script", str(script_path), "--resume"]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "error:" in err
    assert "Traceback" not in err


def test_build_renderer_uses_front_and_back_views(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))

    class FakeSingleRenderer:
        def __init__(self) -> None:
            self.calls: list[tuple[str, render.View, tuple[int, int]]] = []

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            pass

        def close(self) -> None:
            pass

        def render_image(self, ldr_text: str, view: render.View, size: tuple[int, int]) -> Image.Image:
            self.calls.append((ldr_text, view, size))
            colour = (230, 240, 250) if abs(view.az - 40.0) < 1e-3 else (210, 250, 220)
            return Image.new("RGB", size, colour)

    fake = FakeSingleRenderer()
    monkeypatch.setattr(build.render, "Renderer", lambda: fake)

    with build.BuildRenderer() as br:
        empty_png = br.picture_build([])
        assert fake.calls == []
        with Image.open(io.BytesIO(empty_png)) as empty_img:
            assert empty_img.size == (
                2 * build.PICTURE_SIZE[0] + render.VIEW_SEPARATOR_WIDTH,
                build.PICTURE_SIZE[1] + render.VIEW_LABEL_HEIGHT,
            )

        origin, matrix = build.ldraw.place("3001.dat", 0, 0, 0, 0, 0, 0)
        placed = physics.Placed(part="3001.dat", colour=4, origin=origin, matrix=matrix, step=1, label="3001 #1")
        build_png = br.picture_build([[placed]])
        assert len(fake.calls) == 2
        assert fake.calls[0][1].az == 40.0
        assert fake.calls[1][1].az == 220.0
        assert fake.calls[0][1].el == fake.calls[1][1].el == 30.0
        assert fake.calls[0][2] == fake.calls[1][2] == build.PICTURE_SIZE
        with Image.open(io.BytesIO(build_png)) as build_img:
            assert build_img.size == (
                2 * build.PICTURE_SIZE[0] + render.VIEW_SEPARATOR_WIDTH,
                build.PICTURE_SIZE[1] + render.VIEW_LABEL_HEIGHT,
            )

        brick_png = br.picture_brick("3001")
        assert len(fake.calls) == 4
        assert (fake.calls[2][1].az, fake.calls[3][1].az) == (40.0, 220.0)
        assert fake.calls[2][2] == fake.calls[3][2] == build.BRICK_PICTURE_SIZE
        with Image.open(io.BytesIO(brick_png)) as brick_img:
            assert brick_img.size == (
                2 * build.BRICK_PICTURE_SIZE[0] + render.VIEW_SEPARATOR_WIDTH,
                build.BRICK_PICTURE_SIZE[1] + render.VIEW_LABEL_HEIGHT,
            )


def test_resume_skips_half_written_last_log_line_and_ended_calls(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    run_dir = tmp_path / "runs" / "twobrick" / "mock-oracle" / "1"
    run_dir.mkdir(parents=True)
    ended = {"step": 1, "tool": "look_at_brick", "arguments": {"brick": "3001"}, "answer": build.STEP_ENDED_TEXT, "cost": 0.5}
    (run_dir / "log.jsonl").write_text(json.dumps(ended) + '\n{"step": 1, "tool": "pla', encoding="utf-8")
    state = build._load_resume_state(run_dir, 2, {})
    assert state["cost"] == 0.5
    assert state["calls"]["look_at_brick"] == 0
    assert state["bricks_opened"] == set()
    assert (run_dir / "log.jsonl").read_text(encoding="utf-8") == json.dumps(ended) + "\n"


def test_rules_text_worked_example_and_notices() -> None:
    assert "3622" in build.RULES_TEXT
    assert "3010" not in build.RULES_TEXT
    assert "The body includes everything that sticks out sideways, so a low corner is not always on a whole stud." in build.RULES_TEXT
    assert "'Physical problems: none' never means that the build is right: the check for overlaps covers only plain bricks, plates and tiles." in build.RULES_TEXT
    assert "The picture of your build is zoomed to that build, so its scale differs from the instruction picture." in build.RULES_TEXT
    assert (
        "turns the 3-stud length to run along +z from z=2 to z=5 and the 1-stud width along +x "
        "from x=4 to x=5, with its underside 3 plates (1 brick) above the ground."
    ) in build.RULES_TEXT


@pytest.mark.skipif(not os.environ.get("LDRAW_DIR"), reason="LDRAW_DIR is not set")
def test_worked_example_3622_extents() -> None:
    origin, matrix = build.ldraw.place("3622.dat", 4, 3, 2, 90, 0, 0)
    world = build.ldraw.contact_points("3622.dat") @ matrix.T + origin
    lo = world.min(axis=0)
    hi = world.max(axis=0)
    assert lo[0] / 20.0 == pytest.approx(4.0, abs=1e-4)
    assert hi[0] / 20.0 == pytest.approx(5.0, abs=1e-4)
    assert lo[2] / 20.0 == pytest.approx(2.0, abs=1e-4)
    assert hi[2] / 20.0 == pytest.approx(5.0, abs=1e-4)
    assert -hi[1] / 8.0 == pytest.approx(3.0, abs=1e-4)
    assert -lo[1] / 8.0 == pytest.approx(6.0, abs=1e-4)


def test_look_at_brick_studs_truncation_and_none(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    stud_lines = "\n".join(
        f"1 16 {x} -24 {z} 1 0 0 0 1 0 0 0 1 stud.dat"
        for x in (-40, -20, 0, 20, 40)
        for z in (-10, 10)
    )
    (lib_dir / "parts" / "1010.dat").write_text(
        "0 Brick  2 x  5\n"
        "4 16 -50 0 -20 50 0 -20 50 0 20 -50 0 20\n"
        "4 16 -50 -24 -20 50 -24 -20 50 -24 20 -50 -24 20\n"
        f"{stud_lines}\n",
        encoding="utf-8",
    )
    (lib_dir / "parts" / "3070.dat").write_text(
        "0 Tile  1 x  1\n"
        "4 16 -10 0 -10 10 0 -10 10 0 10 -10 0 10\n"
        "4 16 -10 -8 -10 10 -8 -10 10 -8 10 -10 -8 10\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))

    text_many, _, _ = build._handle_look_at_brick({"brick": "1010"}, 0, set(), FakeRenderer())
    assert "Studs on top, from the low corner (x, z):" in text_many
    assert "and 2 more" in text_many
    assert text_many.split("Studs on top, from the low corner (x, z):", 1)[1].count("(") == 8

    text_none, _, _ = build._handle_look_at_brick({"brick": "3070"}, 0, set(), FakeRenderer())
    assert "Studs on top, from the low corner (x, z): none." in text_none


@pytest.mark.skipif(not os.environ.get("LDRAW_DIR"), reason="LDRAW_DIR is not set")
def test_look_at_brick_3001_studs_real_library() -> None:
    text, img_b64, calls = build._handle_look_at_brick({"brick": "3001"}, 0, set(), FakeRenderer())
    assert img_b64 is not None
    assert calls == 1
    assert "more" not in text
    assert (
        "Studs on top, from the low corner (x, z): "
        "(0.5, 0.5), (0.5, 1.5), (1.5, 0.5), (1.5, 1.5), "
        "(2.5, 0.5), (2.5, 1.5), (3.5, 0.5), (3.5, 1.5)."
    ) in text


def test_placements_so_far_one_line_per_step(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_three_step_model_dir(tmp_path)
    step1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    step2 = [
        {"brick": "3003", "colour": 1, "x": 0, "z": 0, "y": 3, "yaw": 0},
        {"brick": "3003", "colour": 1, "x": 2, "z": 0, "y": 3, "yaw": 0},
    ]
    step3: list[dict[str, Any]] = []
    client = RecordingMockClient([step1, step2, step3])
    build.run_build(model_dir, client, tmp_path / "runs", "mock:oracle", 1, renderer=FakeRenderer())

    step1_intro = client.first_user_contents[0][0]["text"]
    assert step1_intro.endswith("Your placements so far:\nnone.")

    step3_intro = client.first_user_contents[2][0]["text"]
    so_far = step3_intro.split("Your placements so far:\n", 1)[1]
    lines = so_far.splitlines()
    assert len(lines) == 2
    assert all(line == line.lstrip() for line in lines)
    assert lines[0].startswith("Step 1: ")
    assert lines[1].startswith("Step 2: ")
    assert len(json.loads(f"[{lines[0].split(': ', 1)[1]}]")) == 1
    assert len(json.loads(f"[{lines[1].split(': ', 1)[1]}]")) == 2


def test_length_finish_reason_skips_unreadable_call_and_sends_cutoff(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    out_root = tmp_path / "runs"

    step1_wrong = [{"brick": "3001", "colour": 4, "x": 5, "z": 5, "y": 0, "yaw": 0}]
    step1_right = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    step2_right = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]

    client = ScriptedTurnClient(
        [
            build.ClientReply(
                text="too long",
                tool_calls=[build.ToolCall("place_bricks", {"_raw": '{"placements": ['}, "cut1")],
                finish_reason="length",
                tokens_in=50,
                tokens_out=2048,
                cost=0.05,
            ),
            build.ClientReply(
                text="",
                tool_calls=[build.ToolCall("place_bricks", {"placements": step1_wrong}, "p1a")],
            ),
            build.ClientReply(
                text="",
                tool_calls=[build.ToolCall("place_bricks", {"placements": step1_wrong}, "p1b")],
            ),
            build.ClientReply(
                text="",
                tool_calls=[build.ToolCall("place_bricks", {"placements": step1_right}, "p1c")],
            ),
            build.ClientReply(
                text="",
                tool_calls=[
                    build.ToolCall("place_bricks", {"placements": step2_right}, "p2"),
                    build.ToolCall("next_step", {}, "n2"),
                ],
            ),
        ]
    )
    client.max_tokens = 2048
    summary = build.run_build(model_dir, client, out_root, "mock:oracle", 1, renderer=FakeRenderer())

    assert summary["stop_reason"] == "done"
    assert summary["replies_cut_off"] == 1
    assert summary["calls"]["place_bricks"] == 4
    turn2_user_texts = [
        part["text"]
        for msg in client.seen_histories[1]
        if msg["role"] == "user" and isinstance(msg["content"], list)
        for part in msg["content"]
        if part.get("type") == "text"
    ]
    assert any("cut off" in text.lower() and "2048" in text and "shorter" in text.lower() for text in turn2_user_texts)

    run_dir = out_root / "twobrick" / "mock-oracle" / "1"
    attempts = json.loads((run_dir / "attempts.json").read_text(encoding="utf-8"))
    assert [(entry["step"], entry["call"]) for entry in attempts] == [(1, 1), (1, 2), (1, 3), (2, 1)]
    log_lines = [json.loads(line) for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert log_lines[1]["tool"] == "place_bricks"
    assert log_lines[1]["answer"] == build.CUT_OFF_CALL_NOT_RUN_TEXT


def test_run_json_written_once_and_resume_checks(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    out_root = tmp_path / "runs"

    step1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    step2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]
    first_summary = build.run_build(
        model_dir,
        ScriptedTurnClient(
            [
                build.ClientReply(
                    text="",
                    tool_calls=[
                        build.ToolCall("place_bricks", {"placements": step1}, "p1"),
                        build.ToolCall("next_step", {}, "n1"),
                    ],
                    cost=0.5,
                )
            ]
        ),
        out_root,
        "mock:oracle",
        1,
        max_cost=0.4,
        renderer=FakeRenderer(),
    )
    assert first_summary["stop_reason"] == "cost_limit"
    assert first_summary["resumes"] == 0

    run_dir = out_root / "twobrick" / "mock-oracle" / "1"
    run_info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    for key in ("date", "code_version", "task_sha256", "pictures_sha256", "rules_sha256", "llm", "memory", "limits", "versions", "ldconfig_sha256"):
        assert key in run_info
    assert run_info["memory"] == "whole run"
    assert set(run_info["limits"]) == {"turns", "looks", "placements", "max_tokens", "timeout", "max_cost"}
    assert set(run_info["versions"]) == {"python", "three", "chrome"}

    task_path = model_dir / "task.json"
    orig_task = task_path.read_text(encoding="utf-8")
    changed_task = json.loads(orig_task)
    changed_task["bricks"][0]["colour_name"] = "Dark Red"
    task_path.write_text(json.dumps(changed_task, indent=2), encoding="utf-8")
    with pytest.raises(build.BuildError, match="task"):
        build.run_build(model_dir, build.MockClient([step1, step2]), out_root, "mock:oracle", 1, max_cost=1.0, resume=True, renderer=FakeRenderer())
    task_path.write_text(orig_task, encoding="utf-8")

    resumed = build.run_build(
        model_dir,
        build.MockClient([step1, step2]),
        out_root,
        "mock:oracle",
        1,
        max_cost=1.0,
        resume=True,
        renderer=FakeRenderer(),
    )
    assert resumed["stop_reason"] == "done"
    assert resumed["resumes"] == 1
    assert json.loads((run_dir / "run.json").read_text(encoding="utf-8")) == run_info


def test_resume_missing_run_json(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    out_root = tmp_path / "runs"
    step1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    step2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]

    build.run_build(
        model_dir,
        ScriptedTurnClient(
            [
                build.ClientReply(
                    text="",
                    tool_calls=[
                        build.ToolCall("place_bricks", {"placements": step1}, "p1"),
                        build.ToolCall("next_step", {}, "n1"),
                    ],
                    cost=0.5,
                )
            ]
        ),
        out_root,
        "mock:oracle",
        1,
        max_cost=0.4,
        renderer=FakeRenderer(),
    )
    run_dir = out_root / "twobrick" / "mock-oracle" / "1"
    (run_dir / "run.json").unlink()
    with pytest.raises(build.BuildError, match="run.json is missing"):
        build.run_build(
            model_dir,
            build.MockClient([step1, step2]),
            out_root,
            "mock:oracle",
            1,
            max_cost=1.0,
            resume=True,
            renderer=FakeRenderer(),
        )


def test_code_version_ignores_untracked_and_handles_git_status_failure(tmp_path: pathlib.Path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    (repo / "buildtest").mkdir(parents=True)
    build_file = repo / "buildtest" / "build.py"
    build_file.write_text("# dummy\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "buildtest/build.py"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-m", "init"],
        check=True,
        capture_output=True,
    )
    monkeypatch.setattr(build, "__file__", str(build_file))

    clean = build._code_version()
    assert clean != "unknown"
    assert not clean.endswith("+dirty")

    (repo / "untracked.txt").write_text("run output\n", encoding="utf-8")
    assert build._code_version() == clean

    build_file.write_text("# changed\n", encoding="utf-8")
    assert build._code_version() == f"{clean}+dirty"

    orig_run = subprocess.run

    def fail_status(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "status" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "status failed")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fail_status)
    assert build._code_version() == "unknown"

    def timeout_status(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "status" in cmd:
            raise subprocess.TimeoutExpired(cmd, 5)
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", timeout_status)
    assert build._code_version() == "unknown"


def test_format_studs_text_ignores_side_studs_and_duplicates(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    (lib_dir / "parts" / "4070s.dat").write_text(
        "0 Brick  1 x  1 with Headlight\n"
        "4 16 -10 0 -10 10 0 -10 10 0 10 -10 0 10\n"
        "4 16 -10 -24 -10 10 -24 -10 10 -24 10 -10 -24 10\n"
        "1 16 0 -24 0 1 0 0 0 1 0 0 0 1 stud.dat\n"
        "1 16 0 -24 0 1 0 0 0 1 0 0 0 1 stud.dat\n"
        "1 16 0 -12 -14 1 0 0 0 0 1 0 -1 0 stud.dat\n",
        encoding="utf-8",
    )
    (lib_dir / "parts" / "4071s.dat").write_text(
        "0 Side Stud Only\n"
        "4 16 -10 0 -10 10 0 -10 10 0 10 -10 0 10\n"
        "4 16 -10 -24 -10 10 -24 -10 10 -24 10 -10 -24 10\n"
        "1 16 10 -12 0 0 -1 0 1 0 0 0 0 1 stud.dat\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))

    text, _, _ = build._handle_look_at_brick({"brick": "4070s"}, 0, set(), FakeRenderer())
    assert "Studs on top, from the low corner (x, z): (0.5, 0.7)." in text

    text_side_only, _, _ = build._handle_look_at_brick({"brick": "4071s"}, 0, set(), FakeRenderer())
    assert "Studs on top, from the low corner (x, z): none." in text_side_only


@pytest.mark.skipif(not os.environ.get("LDRAW_DIR"), reason="LDRAW_DIR is not set")
def test_look_at_brick_side_stud_part_real_library() -> None:
    parts_dir = pathlib.Path(build.ldraw.library_dir()) / "parts"
    chosen: str | None = None
    for name in ("4070.dat", "87087.dat", "4733.dat", "30414.dat", "47905.dat"):
        if (parts_dir / name).is_file():
            part_studs = build.ldraw.studs(name)
            if any(build._is_upward(up) for _, up in part_studs) and any(
                not build._is_upward(up) for _, up in part_studs
            ):
                chosen = name
                break
    if chosen is None:
        for path in sorted(parts_dir.glob("*.dat")):
            part_studs = build.ldraw.studs(path.name)
            if any(build._is_upward(up) for _, up in part_studs) and any(
                not build._is_upward(up) for _, up in part_studs
            ):
                chosen = path.name
                break
    assert chosen is not None
    origin, _ = build.ldraw.place(chosen, 0, 0, 0)
    top_coords = sorted(
        {
            (round(float(origin[0] + pos[0]) / 20.0, 2) + 0.0, round(float(origin[2] + pos[2]) / 20.0, 2) + 0.0)
            for pos, up in build.ldraw.studs(chosen)
            if build._is_upward(up)
        }
    )
    side_coords = {
        (round(float(origin[0] + pos[0]) / 20.0, 2) + 0.0, round(float(origin[2] + pos[2]) / 20.0, 2) + 0.0)
        for pos, up in build.ldraw.studs(chosen)
        if not build._is_upward(up)
    } - set(top_coords)
    text, _, _ = build._handle_look_at_brick({"brick": chosen}, 0, set(), FakeRenderer())
    expected = ", ".join(f"({sx}, {sz})" for sx, sz in top_coords[:8])
    assert f"Studs on top, from the low corner (x, z): {expected}" in text
    for sx, sz in side_coords:
        assert f"({sx}, {sz})" not in text


def test_cutoff_next_step_null_arguments(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    model_dir = _make_model_dir(tmp_path)
    out_root = tmp_path / "runs"

    step1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
    step2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]
    client = ScriptedTurnClient(
        [
            build.ClientReply(
                text="",
                tool_calls=[build.ToolCall("next_step", None, "cut_next")],  # type: ignore[arg-type]
                finish_reason="length",
            ),
            build.ClientReply(
                text="",
                tool_calls=[
                    build.ToolCall("place_bricks", {"placements": step1}, "p1"),
                    build.ToolCall("next_step", None, "ok_next1"),  # type: ignore[arg-type]
                ],
                finish_reason="tool_calls",
            ),
            build.ClientReply(
                text="",
                tool_calls=[
                    build.ToolCall("place_bricks", {"placements": step2}, "p2"),
                    build.ToolCall("next_step", None, "ok_next2"),  # type: ignore[arg-type]
                ],
                finish_reason="stop",
            ),
        ]
    )
    summary = build.run_build(model_dir, client, out_root, "mock:oracle", 1, renderer=FakeRenderer())
    assert summary["stop_reason"] == "done"
    assert summary["steps_done"] == 2
    assert summary["replies_cut_off"] == 1
    assert summary["calls"] == {"look_at_brick": 0, "read_brick_data": 0, "place_bricks": 2, "next_step": 2}
    assert summary["placed_per_step"] == [1, 1]


STEP1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
STEP2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]


def _stopped_after_step1(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    tokens_cached: int = 0,
    tokens_cache_written: int = 0,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    monkeypatch.setenv("LDRAW_DIR", str(_make_ldraw_lib(tmp_path)))
    model_dir = _make_model_dir(tmp_path)
    out_root = tmp_path / "runs"
    reply = _place_and_next(STEP1, "1")
    reply.cost = 0.5
    reply.tokens_cached = tokens_cached
    reply.tokens_cache_written = tokens_cache_written
    summary = build.run_build(
        model_dir, ScriptedTurnClient([reply]), out_root, "mock:oracle", 1, max_cost=0.4, renderer=FakeRenderer()
    )
    assert summary["stop_reason"] == "cost_limit"
    return model_dir, out_root, out_root / "twobrick" / "mock-oracle" / "1"


def test_second_step_request_keeps_first_step_as_prefix_and_rules_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LDRAW_DIR", str(_make_ldraw_lib(tmp_path)))
    model_dir = _make_model_dir(tmp_path)
    client = ScriptedTurnClient(
        [
            build.ClientReply(text="", tool_calls=[build.ToolCall("look_at_brick", {"brick": "3001"}, "l1")]),
            _place_and_next(STEP1, "1"),
            _place_and_next(STEP2, "2"),
        ]
    )
    build.run_build(model_dir, client, tmp_path / "runs", "mock:oracle", 1, renderer=FakeRenderer())

    step1_last = client.seen_histories[1]
    step2_first = client.seen_histories[2]
    assert len(step2_first) > len(step1_last)
    assert step2_first[: len(step1_last)] == step1_last
    rules_block = f"Rules:\n{build.RULES_TEXT}"
    assert sum(text.count(rules_block) for text in _step_texts(step2_first)) == 1
    assert rules_block in step1_last[0]["content"][0]["text"]
    step2_text = _last_step_text(step2_first)
    assert step2_text.startswith("Model: twobrick. Step 2 of 2.")
    assert "Rules:" not in step2_text
    assert "Box of bricks left:" in step2_text
    assert "Your placements so far:\nStep 1: " in step2_text
    assert "All steps are one conversation" in build.RULES_TEXT


def test_resume_after_stop_sends_saved_conversation(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, out_root, run_dir = _stopped_after_step1(tmp_path, monkeypatch)
    saved = _read_conversation(run_dir)
    assert saved["step_ends"] == [len(saved["messages"])]

    client = ScriptedTurnClient([_place_and_next(STEP2, "2")])
    summary = build.run_build(
        model_dir, client, out_root, "mock:oracle", 1, max_cost=2.0, resume=True, renderer=FakeRenderer()
    )
    assert summary["stop_reason"] == "done"
    first_request = client.seen_histories[0]
    assert first_request[:-1] == saved["messages"]
    assert "Step 2 of 2." in first_request[-1]["content"][0]["text"]
    assert "Rules:" not in first_request[-1]["content"][0]["text"]
    final = _read_conversation(run_dir)
    assert len(final["step_ends"]) == 2
    assert final["step_ends"][0] == len(saved["messages"])


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "not json",
        "not an object",
        "no step_ends",
        "too few step_ends",
        "not increasing",
        "out of range",
        "zero",
        "not an int",
        "messages not a list",
    ],
)
def test_resume_refuses_missing_or_damaged_conversation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    model_dir, out_root, run_dir = _stopped_after_step1(tmp_path, monkeypatch)
    messages = _read_conversation(run_dir)["messages"]
    n = len(messages)
    path = run_dir / "conversation.json"
    texts = {
        "not json": "{broken",
        "not an object": "[]",
        "no step_ends": json.dumps({"messages": messages}),
        "too few step_ends": json.dumps({"step_ends": [], "messages": messages}),
        "not increasing": json.dumps({"step_ends": [n, n], "messages": messages}),
        "out of range": json.dumps({"step_ends": [n + 1], "messages": messages}),
        "zero": json.dumps({"step_ends": [0], "messages": messages}),
        "not an int": json.dumps({"step_ends": ["5"], "messages": messages}),
        "messages not a list": json.dumps({"step_ends": [n], "messages": "x"}),
    }
    if damage == "missing":
        path.unlink()
    else:
        path.write_text(texts[damage], encoding="utf-8")
    client = ScriptedTurnClient([_place_and_next(STEP2, "2")])
    with pytest.raises(build.BuildError, match="conversation.json"):
        build.run_build(model_dir, client, out_root, "mock:oracle", 1, max_cost=2.0, resume=True, renderer=FakeRenderer())
    assert client.index == 0
    assert '"resume"' not in (run_dir / "log.jsonl").read_text(encoding="utf-8")


def test_resume_refuses_run_without_memory_key(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, out_root, run_dir = _stopped_after_step1(tmp_path, monkeypatch)
    info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert info["memory"] == "whole run"
    del info["memory"]
    (run_dir / "run.json").write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(build.BuildError, match="memory differ"):
        build.run_build(
            model_dir,
            ScriptedTurnClient([_place_and_next(STEP2, "2")]),
            out_root,
            "mock:oracle",
            1,
            max_cost=2.0,
            resume=True,
            renderer=FakeRenderer(),
        )


def test_conversation_one_step_ahead_of_summary_is_cut(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LDRAW_DIR", str(_make_ldraw_lib(tmp_path)))
    model_dir = _make_model_dir(tmp_path)
    out_root = tmp_path / "runs"

    orig_replace = os.replace
    replace_count = 0

    def kill_on_attempts_of_step2(src, dst) -> None:
        nonlocal replace_count
        replace_count += 1
        if replace_count == 8:
            raise RuntimeError("killed replacing attempts.json")
        orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", kill_on_attempts_of_step2)
    with pytest.raises(RuntimeError, match="killed replacing attempts.json"):
        build.run_build(model_dir, build.MockClient([STEP1, STEP2]), out_root, "mock:oracle", 1, renderer=FakeRenderer())
    monkeypatch.setattr(os, "replace", orig_replace)

    run_dir = out_root / "twobrick" / "mock-oracle" / "1"
    ahead = _read_conversation(run_dir)
    assert len(ahead["step_ends"]) == 2
    assert json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["last_step"] == 1

    client = ScriptedTurnClient([_place_and_next(STEP2, "2")])
    resumed = build.run_build(model_dir, client, out_root, "mock:oracle", 1, resume=True, renderer=FakeRenderer())
    assert resumed["stop_reason"] == "done"
    first_request = client.seen_histories[0]
    assert first_request[:-1] == ahead["messages"][: ahead["step_ends"][0]]
    final = _read_conversation(run_dir)
    assert len(final["step_ends"]) == 2
    assert final["step_ends"][0] == ahead["step_ends"][0]


def test_every_tool_call_in_final_conversation_has_one_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LDRAW_DIR", str(_make_ldraw_lib(tmp_path)))
    model_dir = _make_model_dir(tmp_path)
    replies = [
        # A reply cut off in the middle of its calls.
        build.ClientReply(
            text="too long",
            tool_calls=[
                build.ToolCall("place_bricks", {"_raw": "{"}, "c1"),
                build.ToolCall("next_step", {"_raw": None}, "c2"),
            ],
            finish_reason="length",
        ),
        # Four place_bricks in one reply: the third ends the step, the fourth is not run.
        build.ClientReply(
            text="",
            tool_calls=[build.ToolCall("place_bricks", {"placements": STEP1}, f"c{i}") for i in (3, 4, 5, 6)],
        ),
        _place_and_next(STEP2, "2"),
    ]
    summary = build.run_build(
        model_dir, ScriptedTurnClient(replies), tmp_path / "runs", "mock:oracle", 1, renderer=FakeRenderer()
    )
    assert summary["stop_reason"] == "done"

    run_dir = tmp_path / "runs" / "twobrick" / "mock-oracle" / "1"
    conversation = _read_conversation(run_dir)
    messages = conversation["messages"]
    asked = [call["id"] for msg in messages if msg["role"] == "assistant" for call in msg.get("tool_calls", [])]
    answered = [msg["tool_call_id"] for msg in messages if msg["role"] == "tool"]
    assert sorted(asked) == ["c1", "c2", "c3", "c4", "c5", "c6", "n2", "p2"]
    assert sorted(answered) == sorted(asked)
    assert conversation["step_ends"][-1] == len(messages)
    # The step message of step 2 follows the answers of step 1 directly.
    step2_start = conversation["step_ends"][0]
    assert messages[step2_start - 1]["role"] in ("tool", "user")
    assert _step_texts([messages[step2_start]])[0].startswith("Model: twobrick. Step 2 of 2.")


def test_cached_token_fields_reach_log_and_summary(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, out_root, run_dir = _stopped_after_step1(tmp_path, monkeypatch, tokens_cached=5, tokens_cache_written=2)
    reply = _place_and_next(STEP2, "2")
    reply.tokens_cached = 4
    reply.tokens_cache_written = 1
    summary = build.run_build(
        model_dir, ScriptedTurnClient([reply]), out_root, "mock:oracle", 1, max_cost=2.0, resume=True, renderer=FakeRenderer()
    )
    assert summary["tokens_cached"] == 9
    assert summary["tokens_cache_written"] == 3
    assert json.loads((run_dir / "summary.json").read_text(encoding="utf-8")) == summary
    events = [json.loads(line) for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    reply_tokens = [ev["tokens"] for ev in events if ev["tool"] == "reply"]
    assert reply_tokens == [
        {"in": 0, "out": 0, "cached": 5, "cache_written": 2},
        {"in": 0, "out": 0, "cached": 4, "cache_written": 1},
    ]


def test_mock_client_plays_right_step_with_long_conversation() -> None:
    def step_message(step: int) -> dict[str, Any]:
        text = f"Model: m. Step {step} of 3.\n\nBox of bricks left:\n[]"
        return {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {"type": "text", "text": f"Instruction picture for step {step}:"},
            ],
        }

    picture_message = {
        "role": "user",
        "content": [{"type": "text", "text": "Picture of place_bricks for step 1 (your build so far)"}],
    }
    nudge = {"role": "user", "content": [{"type": "text", "text": "Please use the tools."}]}
    stale = {"role": "assistant", "content": "Step 1 of 3 was easy."}
    tool = {"role": "tool", "tool_call_id": "x", "content": "Step 1 finished."}
    marks = [[{"brick": "a"}], [{"brick": "b"}], [{"brick": "c"}]]
    client = build.MockClient(marks)

    messages = [step_message(1), stale, tool, picture_message, step_message(2), stale, nudge]
    reply = client.next_turn(messages, build.TOOLS)
    assert reply.tool_calls[0].id == "mock_step2_place"
    assert reply.tool_calls[0].arguments == {"placements": marks[1]}

    messages += [tool, picture_message, step_message(3), picture_message]
    reply = client.next_turn(messages, build.TOOLS)
    assert reply.tool_calls[0].id == "mock_step3_place"
    assert reply.tool_calls[0].arguments == {"placements": marks[2]}
