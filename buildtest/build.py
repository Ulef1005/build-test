"""Run an LLM (or mock client) step-by-step to build an LDraw model."""

from __future__ import annotations

import argparse
import base64
import collections
import copy
import dataclasses
import hashlib
import io
import json
import math
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import time
import uuid
from typing import Any, Protocol

import numpy as np
from PIL import Image, ImageDraw

from buildtest import ldraw
from buildtest import physics
from buildtest import render
from buildtest.client import BuildError, Client, ClientReply, MockClient, ToolCall

MAX_PLACE_CALLS = 3
MAX_LOOK_CALLS = 10
MAX_TURNS_PER_STEP = 12
STEP_ENDED_TEXT = "Step already ended; this call was not run."
STEP_STAYS_OPEN_TEXT = (
    "The placements in this reply were refused, so the step stays open; this call was not run. "
    "Correct the placements, or call next_step alone to go on without them."
)
CUT_OFF_CALL_NOT_RUN_TEXT = "Reply cut off at token limit; this call was not run."
MAX_BRICK_DATA_CHARS = 20000
PICTURE_SIZE = render.DEFAULT_SIZE
BRICK_PICTURE_SIZE = (400, 300)

RULES_TEXT = (
    "Goal: build the model exactly as the instruction pictures show it, one step at a time: "
    "the right brick in the right colour, place and turn. Place every new brick of the step.\n"
    "Pictures: in the instruction picture, the new bricks of the step are pink, and "
    "their real colours, counts and part numbers are in the strip below the pictures. "
    "The left picture is from the front, the right one from behind. "
    "The picture of your build has the same two views from the same two camera directions, "
    "with +x and +z arrows. The first brick may go anywhere, but turn it so that your build looks "
    "like the instruction picture from the front; the arrows then hold for both. "
    "The picture of your build is zoomed to that build, so its scale differs from the instruction picture.\n"
    "Each placement is a JSON object: "
    '{"brick": "3622", "colour": 1, "x": 4, "z": 2, "y": 3, "yaw": 90}.\n'
    "- x, z: low corner of the turned brick's body in studs (decimals allowed). "
    "Studs on top are not part of the body. "
    "The body includes everything that sticks out sideways, so a low corner is not always on a whole stud.\n"
    "- y: height of the brick's underside in plates, counted upwards (0 is the ground; "
    "decimals allowed). A brick is 3 plates high.\n"
    "- yaw: turn about the upright axis in degrees (+x turns towards +z). "
    "Optional pitch and roll default to 0.\n"
    "Worked example: placing part 3622 (Brick 1 x 3) in colour 1 at x=4, z=2, y=3, yaw=90 "
    "turns the 3-stud length to run along +z from z=2 to z=5 and the 1-stud width along +x "
    "from x=4 to x=5, with its underside 3 plates (1 brick) above the ground.\n"
    "Only the raw text from read_brick_data uses other units: 1 stud is 20 units, 1 plate is 8 units, "
    "and -y is up.\n"
    "Use look_at_brick or read_brick_data to inspect parts (up to 10 looking calls per step), "
    "place_bricks to place all bricks of the current step (up to 3 calls per step; each call "
    "replaces this step's placements), and next_step when done. A step ends after 12 replies at the latest. "
    "Bricks you leave wrong stay in the build. "
    "'Physical problems: none' never means that the build is right: the check for overlaps covers only "
    "plain bricks, plates and tiles.\n"
    "All steps are one conversation: you keep your earlier notes and pictures, and the rules are given only once."
)

ODD_ANGLES_TEXT = (
    "Some bricks of this model are tilted, or turned by angles other than quarter turns. "
    "pitch turns a brick about the x axis in degrees (its +z side goes up); roll turns it about the z axis "
    "(its +x side goes up). Roll is applied first, then pitch, then yaw. "
    "The check for overlaps skips tilted bricks and bricks turned by other angles than quarter turns.\n"
    "For any brick you may give its centre instead of its low corner: add \"at\": \"centre\". "
    "Then x and z are the centre of the brick's body in studs and y the height of that centre in plates, "
    "measured as if the brick were not turned: the centre stays in the same place whatever yaw, pitch and roll you give. "
    "Worked example: part 3622 at x=4.5, z=3.5, y=4.5, yaw=90, \"at\": \"centre\" is the same brick as in the first worked example."
)

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "look_at_brick",
            "description": "Render a picture of one brick with +x and +z arrows and return its size.",
            "parameters": {
                "type": "object",
                "properties": {"brick": {"type": "string", "description": "Part number, e.g. '3001'."}},
                "required": ["brick"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_brick_data",
            "description": "Read the raw LDraw .dat text of a brick part (at most 20000 characters).",
            "parameters": {
                "type": "object",
                "properties": {"brick": {"type": "string", "description": "Part number, e.g. '3001'."}},
                "required": ["brick"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "place_bricks",
            "description": "Place all bricks for the current step, replacing any earlier placement in this step.",
            "parameters": {
                "type": "object",
                "properties": {
                    "placements": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "brick": {"type": "string"},
                                "colour": {"type": "integer"},
                                "x": {"type": "number"},
                                "z": {"type": "number"},
                                "y": {"type": "number"},
                                "yaw": {"type": "number"},
                                "pitch": {"type": "number"},
                                "roll": {"type": "number"},
                            },
                            "required": ["brick", "colour", "x", "z", "y", "yaw"],
                        },
                    }
                },
                "required": ["placements"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "next_step",
            "description": "Keep the current step placements and advance to the next step.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def _rules_text(odd_angles: bool = False) -> str:
    if odd_angles:
        return RULES_TEXT + "\n" + ODD_ANGLES_TEXT
    return RULES_TEXT


def _tools_for(odd_angles: bool = False) -> list[dict[str, Any]]:
    if not odd_angles:
        return TOOLS
    tools = copy.deepcopy(TOOLS)
    for tool in tools:
        if tool["function"]["name"] == "place_bricks":
            props = tool["function"]["parameters"]["properties"]["placements"]["items"]["properties"]
            props["at"] = {"type": "string", "enum": ["corner", "centre"]}
    return tools


class RendererLike(Protocol):
    """Protocol for picture renderers used by the builder."""

    def picture_build(self, placed_steps: list[list[physics.Placed]]) -> bytes:
        """Return PNG bytes of the build placed so far with +x and +z arrows."""
        ...

    def picture_brick(self, brick: str) -> bytes:
        """Return PNG bytes of a single brick with +x and +z arrows."""
        ...


def _ensure_dat(name: str) -> str:
    norm = name.strip().lower().replace("\\", "/")
    if norm and not norm.endswith(".dat"):
        norm = norm + ".dat"
    return norm


def _strip_dat(name: str) -> str:
    if name.lower().endswith(".dat"):
        return name[:-4]
    return name


def _format_num(value: float) -> str:
    rounded = round(float(value), 4)
    if rounded == 0.0:
        rounded = 0.0
    return f"{rounded:.4f}"


def _format_placed_line(item: physics.Placed) -> str:
    coords = [_format_num(v) for v in item.origin]
    mat_vals = [_format_num(v) for v in item.matrix.reshape(-1)]
    return f"1 {int(item.colour)} " + " ".join(coords + mat_vals) + f" {item.part}"


def _camera_axes(az: float, el: float) -> tuple[np.ndarray, np.ndarray]:
    a = math.radians(az)
    e = math.radians(min(max(el, -89.0), 89.0))
    direction = np.array([math.cos(e) * math.cos(a), math.sin(e), -math.cos(e) * math.sin(a)])
    right = np.cross(np.array([0.0, 1.0, 0.0]), direction)
    right = right / np.linalg.norm(right)
    up = np.cross(direction, right)
    return right, up


def _draw_axes_overlay(image: Image.Image, az: float = 40.0, el: float = 30.0) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    right, up = _camera_axes(az, el)
    flip = np.array([1.0, -1.0, -1.0])
    origin_px = (54.0, float(canvas.height - 54))
    length = 32.0
    axes = [
        ("+x", np.array([1.0, 0.0, 0.0]), (200, 30, 30)),
        ("+z", np.array([0.0, 0.0, 1.0]), (30, 70, 210)),
    ]
    for label, ldraw_vec, colour in axes:
        three_vec = ldraw_vec * flip
        dx = float(np.dot(three_vec, right))
        dy = float(-np.dot(three_vec, up))
        norm = math.hypot(dx, dy) or 1.0
        ux, uy = dx / norm, dy / norm
        x1 = origin_px[0] + ux * length
        y1 = origin_px[1] + uy * length
        draw.line([origin_px, (x1, y1)], fill=colour, width=3)
        draw.text((x1 + ux * 8 - 6, y1 + uy * 8 - 6), label, fill=colour)
    return canvas


def _image_to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


class BuildRenderer:
    """Renderer adapter providing picture_build and picture_brick via render.Renderer."""

    def __init__(self) -> None:
        self._renderer = render.Renderer()

    def __enter__(self) -> BuildRenderer:
        self._renderer.__enter__()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying render.Renderer."""
        self._renderer.close()

    def _render_two_views(
        self,
        ldr_text: str | None,
        points: np.ndarray,
        size: tuple[int, int],
    ) -> bytes:
        view = render.fit_view(points, size)
        front_view = dataclasses.replace(view, back=None)
        back_view = (
            dataclasses.replace(view.back, back=None)
            if view.back is not None
            else render.View(az=front_view.az + 180.0, el=front_view.el)
        )
        if ldr_text is None:
            front_img = Image.new("RGB", size, (255, 255, 255))
            back_img = Image.new("RGB", size, (255, 255, 255))
        else:
            front_img = self._renderer.render_image(ldr_text, front_view, size)
            back_img = self._renderer.render_image(ldr_text, back_view, size)
        front_marked = _draw_axes_overlay(front_img, front_view.az, front_view.el)
        back_marked = _draw_axes_overlay(back_img, back_view.az, back_view.el)
        return _image_to_png_bytes(render.compose_views(front_marked, back_marked))

    def picture_build(self, placed_steps: list[list[physics.Placed]]) -> bytes:
        """Render front and back views of the placed build so far as PNG bytes with +x and +z arrows."""
        chunks: list[np.ndarray] = []
        lines = ["0 build so far"]
        for step in placed_steps:
            for item in step:
                lines.append(_format_placed_line(item))
                pts = physics.world_points(item, ldraw.outline_points)
                if len(pts) == 0:
                    pts = physics.world_points(item, ldraw.contact_points)
                if len(pts) == 0:
                    pts = np.asarray(item.origin, dtype=float).reshape(1, 3)
                chunks.append(pts)
        if not chunks:
            return self._render_two_views(None, np.zeros((0, 3), dtype=float), PICTURE_SIZE)
        return self._render_two_views("\n".join(lines) + "\n", np.vstack(chunks), PICTURE_SIZE)

    def picture_brick(self, brick: str) -> bytes:
        """Render front and back views of a single brick as PNG bytes with +x and +z arrows."""
        part_file = _ensure_dat(brick)
        pts = ldraw.outline_points(part_file)
        if len(pts) == 0:
            pts = ldraw.contact_points(part_file)
        return self._render_two_views(
            render.single_brick_ldr_text(part_file, 16),
            pts,
            BRICK_PICTURE_SIZE,
        )


def _atomic_write_text(path: pathlib.Path, content: str) -> None:
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def _format_build_ldr(model_name: str, placed_steps: list[list[physics.Placed]]) -> str:
    lines = [f"0 {model_name}"]
    for step in placed_steps:
        for item in step:
            lines.append(_format_placed_line(item))
        lines.append("0 STEP")
    return "\n".join(lines) + "\n"


def _load_task(model_dir: pathlib.Path) -> dict[str, Any]:
    task_path = model_dir / "task.json"
    if not task_path.is_file():
        raise BuildError(f"missing task.json in {model_dir}")
    try:
        data = json.loads(task_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BuildError(f"cannot read task.json in {model_dir}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("steps"), int) or not isinstance(data.get("bricks"), list):
        raise BuildError(f"invalid task.json in {model_dir}")
    return data


def _read_step_image_b64(model_dir: pathlib.Path, step: int) -> str:
    step_path = model_dir / "steps" / f"{step:03d}.png"
    if not step_path.is_file():
        raise BuildError(f"missing step instruction picture: {step_path}")
    try:
        return base64.b64encode(step_path.read_bytes()).decode("ascii")
    except OSError as exc:
        raise BuildError(f"cannot read {step_path}: {exc}") from exc


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _validate_placements(
    raw_placements: Any,
    step: int,
    total_box: dict[tuple[str, int], int],
    used_counts: dict[tuple[str, int], int],
    start_index: int,
    odd_angles: bool = False,
) -> tuple[list[physics.Placed] | None, list[dict[str, Any]] | None, str | None]:
    if not isinstance(raw_placements, list):
        return None, None, "invalid placements: expected a list of placement objects"
    requested: collections.Counter[tuple[str, int]] = collections.Counter()
    placed_list: list[physics.Placed] = []
    normalized_list: list[dict[str, Any]] = []
    brick_index = start_index
    for idx, item in enumerate(raw_placements):
        if not isinstance(item, dict):
            return None, None, f"invalid placement at index {idx}: expected an object"
        for required in ("brick", "colour", "x", "z", "y", "yaw"):
            if required not in item or item[required] is None:
                return None, None, f"missing field '{required}' in placement at index {idx}"
        brick_raw = item["brick"]
        if not isinstance(brick_raw, str) or not brick_raw.strip():
            return None, None, f"invalid 'brick' at index {idx}: expected a non-empty string"
        colour = item["colour"]
        if not isinstance(colour, int) or isinstance(colour, bool):
            return None, None, f"invalid 'colour' at index {idx}: expected an integer"
        for num_field in ("x", "z", "y", "yaw"):
            if not _is_number(item[num_field]):
                return None, None, f"invalid '{num_field}' at index {idx}: expected a finite number"
        pitch = item.get("pitch", 0.0)
        roll = item.get("roll", 0.0)
        if not _is_number(pitch):
            return None, None, f"invalid 'pitch' at index {idx}: expected a finite number"
        if not _is_number(roll):
            return None, None, f"invalid 'roll' at index {idx}: expected a finite number"
        at = "corner"
        if "at" in item:
            if not odd_angles:
                return None, None, f"invalid placement at index {idx}: the field 'at' is not allowed for this model"
            at = item["at"]
            if at not in ("corner", "centre"):
                return None, None, f"invalid 'at' at index {idx}: expected \"corner\" or \"centre\""
        part_file = _ensure_dat(brick_raw)
        if ldraw.part_path(part_file) is None or not ldraw.has_shape(part_file):
            return None, None, f"unknown brick at index {idx}: {brick_raw}"
        part_id = _strip_dat(part_file)
        key = (part_id, int(colour))
        if key not in total_box:
            return None, None, f"brick {part_id} colour {colour} at index {idx} is not in the box"
        requested[key] += 1
        available = total_box[key] - used_counts.get(key, 0)
        if requested[key] > available:
            return (
                None,
                None,
                f"not enough brick {part_id} colour {colour} left in the box "
                f"(requested {requested[key]}, available {available})",
            )
        x = float(item["x"])
        z = float(item["z"])
        y = float(item["y"])
        yaw = float(item["yaw"])
        pitch_val = float(pitch)
        roll_val = float(roll)
        try:
            place_fn = ldraw.place_centre if at == "centre" else ldraw.place
            origin, matrix = place_fn(part_file, x, y, z, yaw, pitch_val, roll_val)
        except ldraw.LibraryError as exc:
            return None, None, f"cannot place brick {part_id} at index {idx}: {exc}"
        placed_list.append(
            physics.Placed(
                part=part_file,
                colour=int(colour),
                origin=origin,
                matrix=matrix,
                step=step,
                label=f"{part_id} #{brick_index}",
            )
        )
        brick_index += 1
        norm_item: dict[str, Any] = {
            "brick": part_id,
            "colour": int(colour),
            "x": x,
            "z": z,
            "y": y,
            "yaw": yaw,
        }
        if at == "centre":
            norm_item["at"] = "centre"
        if abs(pitch_val) > 1e-6:
            norm_item["pitch"] = pitch_val
        if abs(roll_val) > 1e-6:
            norm_item["roll"] = roll_val
        normalized_list.append(norm_item)
    return placed_list, normalized_list, None


def _box_remaining_list(task_bricks: list[dict[str, Any]], used_counts: dict[tuple[str, int], int]) -> list[dict[str, Any]]:
    remaining: list[dict[str, Any]] = []
    for entry in task_bricks:
        part_id = _strip_dat(str(entry["part"])).lower()
        colour = int(entry["colour"])
        left = int(entry["quantity"]) - used_counts.get((part_id, colour), 0)
        remaining.append(
            {
                "part": part_id,
                "colour": colour,
                "colour_name": entry.get("colour_name", ""),
                "title": entry.get("title", ""),
                "size": entry.get("size", {}),
                "quantity": max(0, left),
            }
        )
    return remaining


def _bricks_left_over(task_bricks: list[dict[str, Any]], used_counts: dict[tuple[str, int], int]) -> list[dict[str, Any]]:
    left_over: list[dict[str, Any]] = []
    for entry in task_bricks:
        part_id = _strip_dat(str(entry["part"])).lower()
        colour = int(entry["colour"])
        left = int(entry["quantity"]) - used_counts.get((part_id, colour), 0)
        if left > 0:
            left_over.append(
                {
                    "part": part_id,
                    "colour": colour,
                    "colour_name": entry.get("colour_name", ""),
                    "quantity": left,
                }
            )
    return left_over


def _format_placements_so_far(placements_so_far: list[dict[str, Any]]) -> str:
    if not placements_so_far:
        return "none."
    lines: list[str] = []
    for entry in placements_so_far:
        items = ", ".join(json.dumps(item) for item in entry["placements"])
        lines.append(f"Step {entry['step']}: {items}" if items else f"Step {entry['step']}: none.")
    return "\n".join(lines)


def _format_step_message(
    model_name: str,
    step: int,
    total_steps: int,
    task_bricks: list[dict[str, Any]],
    used_counts: dict[tuple[str, int], int],
    placements_so_far: list[dict[str, Any]],
    build_png_b64: str,
    step_png_b64: str,
    with_rules: bool,
    odd_angles: bool = False,
) -> dict[str, Any]:
    box_json = json.dumps(_box_remaining_list(task_bricks, used_counts), indent=2)
    placed_text = _format_placements_so_far(placements_so_far)
    rules_part = f"Rules:\n{_rules_text(odd_angles)}\n\n" if with_rules else ""
    intro = (
        f"Model: {model_name}. Step {step} of {total_steps}.\n\n"
        f"{rules_part}"
        f"Box of bricks left:\n{box_json}\n\n"
        f"Your placements so far:\n{placed_text}"
    )
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": intro},
            {"type": "text", "text": "Picture of your build so far (with +x and +z arrows):"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{build_png_b64}"}},
            {"type": "text", "text": f"Instruction picture for step {step}:"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{step_png_b64}"}},
        ],
    }


def _append_log(log_path: pathlib.Path, event: dict[str, Any]) -> None:
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")


def _reply_raw_message(reply: ClientReply) -> dict[str, Any]:
    if reply.raw_message is not None:
        return reply.raw_message
    msg: dict[str, Any] = {"role": "assistant", "content": reply.text}
    if reply.tool_calls:
        msg["tool_calls"] = [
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
    return msg


def _reply_log_event(step: int, reply: ClientReply, seconds: float) -> dict[str, Any]:
    return {
        "step": step,
        "tool": "reply",
        "id": reply.id,
        "model": reply.model,
        "provider": reply.provider,
        "finish_reason": reply.finish_reason,
        "message": _reply_raw_message(reply),
        "usage": reply.usage if reply.usage is not None else {},
        "tokens": {
            "in": int(reply.tokens_in),
            "out": int(reply.tokens_out),
            "cached": int(reply.tokens_cached),
            "cache_written": int(reply.tokens_cache_written),
        },
        "cost": float(reply.cost),
        "seconds": round(float(seconds), 4),
    }


def _unreadable_arguments(arguments: Any) -> bool:
    return not isinstance(arguments, dict) or "_raw" in arguments


def _cut_off_message(client: Client) -> str:
    max_tokens = getattr(client, "max_tokens", None)
    if isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and max_tokens > 0:
        return f"Your reply was cut off at the limit of {max_tokens} tokens. Make your next reply shorter."
    return "Your reply was cut off at the token limit. Make your next reply shorter."


def _code_version() -> str:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    try:
        head = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    commit = head.stdout.strip()
    if head.returncode != 0 or not commit:
        return "unknown"
    try:
        status = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if status.returncode != 0:
        return "unknown"
    if status.stdout.strip():
        return f"{commit}+dirty"
    return commit


def _three_version() -> str:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    pkg_path = repo_root / "node_modules" / "three" / "package.json"
    if pkg_path.is_file():
        try:
            data = json.loads(pkg_path.read_text(encoding="utf-8"))
            ver = data.get("version")
            if isinstance(ver, str) and ver.strip():
                return ver.strip()
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            pass
    try:
        res = subprocess.run(
            ["node", "-e", "console.log(require('three/package.json').version)"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    ver = res.stdout.strip()
    if res.returncode == 0 and ver:
        return ver
    return "unknown"


def _chrome_version() -> str:
    candidates: list[str] = []
    env_chrome = os.environ.get("CHROME", "").strip()
    if env_chrome:
        candidates.append(env_chrome)
    else:
        for name in ("google-chrome", "chromium", "chromium-browser", "chrome"):
            found = shutil.which(name)
            if found:
                candidates.append(found)
        for mac_path in (
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ):
            if pathlib.Path(mac_path).is_file():
                candidates.append(mac_path)
    for exe in candidates:
        try:
            res = subprocess.run(
                [exe, "--version"],
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        out = res.stdout.strip()
        if res.returncode == 0 and out:
            return out
    return "unknown"


def _ldconfig_sha256() -> str:
    ldraw_dir = os.environ.get("LDRAW_DIR", "").strip()
    if not ldraw_dir:
        return "unknown"
    cfg_path = pathlib.Path(ldraw_dir) / "LDConfig.ldr"
    if not cfg_path.is_file():
        return "unknown"
    try:
        return hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    except OSError:
        return "unknown"


def _pictures_sha256(model_dir: pathlib.Path, total_steps: int) -> str:
    h = hashlib.sha256()
    steps_dir = model_dir / "steps"
    for step in range(1, total_steps + 1):
        name = f"{step:03d}.png"
        data = (steps_dir / name).read_bytes()
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()


def _rules_sha256(odd_angles: bool = False) -> str:
    h = hashlib.sha256()
    h.update(_rules_text(odd_angles).encode("utf-8"))
    h.update(b"\0")
    h.update(json.dumps(_tools_for(odd_angles), sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()


def _make_run_info(
    model_dir: pathlib.Path,
    total_steps: int,
    llm_name: str,
    client: Client,
    max_cost: float | None,
    odd_angles: bool = False,
) -> dict[str, Any]:
    return {
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_version": _code_version(),
        "task_sha256": hashlib.sha256((model_dir / "task.json").read_bytes()).hexdigest(),
        "pictures_sha256": _pictures_sha256(model_dir, total_steps),
        "rules_sha256": _rules_sha256(odd_angles),
        "llm": llm_name,
        "memory": "whole run",
        "limits": {
            "turns": MAX_TURNS_PER_STEP,
            "looks": MAX_LOOK_CALLS,
            "placements": MAX_PLACE_CALLS,
            "max_tokens": getattr(client, "max_tokens", None),
            "timeout": getattr(client, "timeout", None),
            "max_cost": max_cost,
        },
        "versions": {
            "python": platform.python_version(),
            "three": _three_version(),
            "chrome": _chrome_version(),
        },
        "ldconfig_sha256": _ldconfig_sha256(),
    }


def _verify_run_info(run_dir: pathlib.Path, current: dict[str, Any]) -> None:
    run_json_path = run_dir / "run.json"
    if not run_json_path.is_file():
        raise BuildError(f"cannot resume {run_dir}: run.json is missing")
    saved = _read_json(run_json_path, f"run.json in {run_dir}")
    if not isinstance(saved, dict):
        raise BuildError(f"invalid run.json in {run_dir}: expected a JSON object")
    checks = (
        ("task", "task_sha256"),
        ("pictures", "pictures_sha256"),
        ("rules", "rules_sha256"),
        ("code version", "code_version"),
        ("--llm", "llm"),
        ("memory", "memory"),
    )
    diffs = [label for label, key in checks if saved.get(key) != current.get(key)]
    if diffs:
        raise BuildError(f"cannot resume {run_dir}: {', '.join(diffs)} differ(s) from run.json")


def _read_json(path: pathlib.Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BuildError(f"cannot read {label}: {exc}") from exc


def _load_conversation(run_dir: pathlib.Path, last_step: int) -> tuple[list[dict[str, Any]], list[int]]:
    """Return the saved messages cut to the end of last_step, and the step ends up to last_step."""
    if last_step == 0:
        return [], []
    path = run_dir / "conversation.json"
    if not path.is_file():
        raise BuildError(f"cannot resume {run_dir}: conversation.json is missing")
    data = _read_json(path, f"conversation.json in {run_dir}")
    damaged = f"cannot resume {run_dir}: conversation.json is damaged"
    if not isinstance(data, dict):
        raise BuildError(damaged)
    step_ends = data.get("step_ends")
    messages = data.get("messages")
    if not isinstance(step_ends, list) or not isinstance(messages, list):
        raise BuildError(damaged)
    if not all(isinstance(message, dict) for message in messages):
        raise BuildError(damaged)
    if len(step_ends) < last_step:
        raise BuildError(f"{damaged}: it has {len(step_ends)} step end(s), but {last_step} step(s) are done")
    previous = 0
    for end in step_ends:
        if isinstance(end, bool) or not isinstance(end, int) or end <= previous or end > len(messages):
            raise BuildError(damaged)
        previous = end
    return messages[: step_ends[last_step - 1]], step_ends[:last_step]


def _count_build_ldr_steps(build_path: pathlib.Path) -> int:
    count = 0
    try:
        with open(build_path, encoding="utf-8") as handle:
            next(handle, None)
            for line in handle:
                if line.strip().upper() == "0 STEP":
                    count += 1
    except (OSError, UnicodeDecodeError) as exc:
        raise BuildError(f"cannot read {build_path}: {exc}") from exc
    return count


def _summary_float(summary: dict[str, Any], key: str, default: float, run_dir: pathlib.Path) -> float:
    if key not in summary:
        return default
    val = summary[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise BuildError(f"invalid '{key}' in summary.json in {run_dir}")
    return float(val)


def _summary_int(summary: dict[str, Any], key: str, default: int, run_dir: pathlib.Path) -> int:
    if key not in summary:
        return default
    val = summary[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise BuildError(f"invalid '{key}' in summary.json in {run_dir}")
    return int(val)


def _load_resume_state(
    run_dir: pathlib.Path,
    total_steps: int,
    total_box: dict[tuple[str, int], int],
    odd_angles: bool = False,
) -> dict[str, Any]:
    summary_path = run_dir / "summary.json"
    build_path = run_dir / "build.ldr"
    attempts_path = run_dir / "attempts.json"
    log_path = run_dir / "log.jsonl"
    prev_summary: dict[str, Any] = {}
    ldr_steps = _count_build_ldr_steps(build_path) if build_path.is_file() else 0
    has_summary = summary_path.is_file()
    if has_summary:
        loaded_summary = _read_json(summary_path, f"summary.json in {run_dir}")
        if not isinstance(loaded_summary, dict):
            raise BuildError(f"invalid summary.json in {run_dir}: expected a JSON object")
        prev_summary = loaded_summary
        stop_reason_prev = prev_summary.get("stop_reason")
        if stop_reason_prev is not None and not isinstance(stop_reason_prev, str):
            raise BuildError(f"invalid 'stop_reason' in summary.json in {run_dir}")
        if stop_reason_prev == "done":
            raise BuildError(f"run in {run_dir} is already finished (stop_reason is done); not resuming")
        raw_last = prev_summary.get("last_step", prev_summary.get("steps_done", 0))
        if isinstance(raw_last, bool) or not isinstance(raw_last, int):
            raise BuildError(f"invalid last_step in summary.json in {run_dir}")
        if raw_last < 0 or raw_last > total_steps or raw_last > ldr_steps:
            raise BuildError("run folder is inconsistent, not resuming")
        last_step = raw_last
        summary_last_step: int | None = raw_last
    else:
        if ldr_steps > total_steps:
            raise BuildError("run folder is inconsistent, not resuming")
        last_step = 0
        summary_last_step = None
    placed_per_step: list[int] | None = None
    if "placed_per_step" in prev_summary:
        raw_pps = prev_summary["placed_per_step"]
        if (
            not isinstance(raw_pps, list)
            or len(raw_pps) != last_step
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in raw_pps)
        ):
            raise BuildError("run folder is inconsistent, not resuming")
        placed_per_step = list(raw_pps)
    attempts: list[dict[str, Any]] = []
    attempts_by_step: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    if attempts_path.is_file():
        loaded = _read_json(attempts_path, f"attempts.json in {run_dir}")
        if not isinstance(loaded, list):
            raise BuildError(f"invalid attempts.json in {run_dir}: expected a JSON array")
        for idx, entry in enumerate(loaded):
            if not isinstance(entry, dict):
                raise BuildError(f"invalid entry {idx} in attempts.json in {run_dir}: expected an object")
            raw_step = entry.get("step")
            if isinstance(raw_step, bool) or not isinstance(raw_step, int) or raw_step < 1:
                raise BuildError(f"invalid step in attempts.json in {run_dir}")
            if "placements" not in entry or not isinstance(entry["placements"], list):
                raise BuildError(f"invalid attempts.json entry {idx} in {run_dir}: missing 'placements' list")
            # A step that was not finished is built again, so its old attempts do not count.
            if raw_step <= last_step:
                attempts.append(entry)
                attempts_by_step[raw_step].append(entry)
    if not has_summary and ldr_steps > 0 and attempts_path.is_file() and not attempts_by_step.get(1) and not log_path.is_file():
        raise BuildError("run folder is inconsistent, not resuming")
    completed_placed_steps: list[list[physics.Placed]] = []
    completed_placements_by_step: list[dict[str, Any]] = []
    used_counts: dict[tuple[str, int], int] = collections.Counter()
    brick_index = 1
    for step_num in range(1, last_step + 1):
        entries = attempts_by_step.get(step_num, [])
        if not entries:
            if placed_per_step is None or placed_per_step[step_num - 1] != 0:
                raise BuildError("run folder is inconsistent, not resuming")
            raw_placements: Any = []
        else:
            raw_placements = entries[-1]["placements"]
            if placed_per_step is not None and len(raw_placements) != placed_per_step[step_num - 1]:
                raise BuildError(
                    f"attempts.json placement count for step {step_num} ({len(raw_placements)}) "
                    f"does not match placed_per_step ({placed_per_step[step_num - 1]}) in {run_dir}"
                )
        placed_list, norm_list, error = _validate_placements(
            raw_placements,
            step_num,
            total_box,
            used_counts,
            brick_index,
            odd_angles,
        )
        if error or placed_list is None or norm_list is None:
            raise BuildError(f"cannot resume step {step_num} from attempts.json: {error}")
        for item in norm_list:
            used_counts[(item["brick"], int(item["colour"]))] += 1
        brick_index += len(placed_list)
        completed_placed_steps.append(placed_list)
        completed_placements_by_step.append({"step": step_num, "placements": norm_list})
    bricks_opened: set[str] = set()
    log_cost = 0.0
    log_tokens_in = 0
    log_tokens_out = 0
    log_tokens_cached = 0
    log_tokens_cache_written = 0
    log_seconds = 0.0
    log_replies_cut_off = 0
    log_resumes = 0
    log_calls: dict[str, int] = {
        "look_at_brick": 0,
        "read_brick_data": 0,
        "place_bricks": 0,
        "next_step": 0,
    }
    if log_path.is_file():
        try:
            log_text = log_path.read_text(encoding="utf-8")
            log_lines = log_text.splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            raise BuildError(f"cannot read log.jsonl in {run_dir}: {exc}") from exc
        for line_no, line in enumerate(log_lines, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                event = json.loads(stripped)
            except json.JSONDecodeError as exc:
                if line_no == len(log_lines) and not log_text.endswith("\n"):
                    # The process was stopped while it wrote this line.
                    _atomic_write_text(log_path, "".join(text + "\n" for text in log_lines[:-1]))
                    break
                raise BuildError(f"corrupt JSON on line {line_no} of log.jsonl in {run_dir}: {exc}") from exc
            if not isinstance(event, dict):
                raise BuildError(f"invalid event on line {line_no} of log.jsonl in {run_dir}: expected a JSON object")
            if "step" in event:
                ev_step = event.get("step")
                if isinstance(ev_step, bool) or not isinstance(ev_step, int):
                    raise BuildError(f"invalid 'step' on line {line_no} of log.jsonl in {run_dir}")
            tool_name = event.get("tool", "")
            if not isinstance(tool_name, str):
                raise BuildError(f"invalid 'tool' on line {line_no} of log.jsonl in {run_dir}")
            if tool_name == "resume":
                log_resumes += 1
            if tool_name == "reply" and event.get("finish_reason") == "length":
                log_replies_cut_off += 1
            skipped = event.get("answer") in (STEP_ENDED_TEXT, STEP_STAYS_OPEN_TEXT, CUT_OFF_CALL_NOT_RUN_TEXT)
            if tool_name in log_calls and not skipped:
                log_calls[tool_name] += 1
            arguments = event.get("arguments", {})
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                raise BuildError(f"invalid 'arguments' on line {line_no} of log.jsonl in {run_dir}")
            if tool_name in ("look_at_brick", "read_brick_data") and not skipped:
                answer = event.get("answer", "")
                if not isinstance(answer, str):
                    raise BuildError(f"invalid 'answer' on line {line_no} of log.jsonl in {run_dir}")
                if answer != "limit reached" and not answer.startswith("Unknown brick"):
                    brick_arg = arguments.get("brick")
                    if isinstance(brick_arg, str) and brick_arg.strip():
                        bricks_opened.add(_strip_dat(_ensure_dat(brick_arg)))
            tokens = event.get("tokens", {})
            if not isinstance(tokens, dict):
                raise BuildError(f"invalid 'tokens' on line {line_no} of log.jsonl in {run_dir}")
            for tkey in ("in", "out", "cached", "cache_written"):
                tval = tokens.get(tkey, 0)
                if isinstance(tval, bool) or not isinstance(tval, int):
                    raise BuildError(f"invalid 'tokens.{tkey}' on line {line_no} of log.jsonl in {run_dir}")
            log_tokens_in += tokens.get("in", 0)
            log_tokens_out += tokens.get("out", 0)
            log_tokens_cached += tokens.get("cached", 0)
            log_tokens_cache_written += tokens.get("cache_written", 0)
            ev_cost = event.get("cost", 0.0)
            if not _is_number(ev_cost):
                raise BuildError(f"invalid 'cost' on line {line_no} of log.jsonl in {run_dir}")
            log_cost += float(ev_cost)
            ev_seconds = event.get("seconds", 0.0)
            if not _is_number(ev_seconds):
                raise BuildError(f"invalid 'seconds' on line {line_no} of log.jsonl in {run_dir}")
            log_seconds += float(ev_seconds)
    prev_calls = prev_summary.get("calls")
    summary_calls: dict[str, int] = {}
    if prev_calls is not None:
        if not isinstance(prev_calls, dict):
            raise BuildError(f"invalid 'calls' in summary.json in {run_dir}")
        for key, val in prev_calls.items():
            if not isinstance(key, str) or isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise BuildError(f"invalid 'calls' in summary.json in {run_dir}")
            summary_calls[key] = val
    calls = {name: max(log_calls.get(name, 0), summary_calls.get(name, 0)) for name in set(log_calls) | set(summary_calls)}
    return {
        "last_step": last_step,
        "summary_last_step": summary_last_step,
        "attempts": attempts,
        "completed_placed_steps": completed_placed_steps,
        "completed_placements_by_step": completed_placements_by_step,
        "used_counts": used_counts,
        "brick_index": brick_index,
        "bricks_opened": bricks_opened,
        "min_bricks_opened": _summary_int(prev_summary, "bricks_opened", 0, run_dir),
        "cost": max(log_cost, _summary_float(prev_summary, "cost", 0.0, run_dir)),
        "tokens_in": max(log_tokens_in, _summary_int(prev_summary, "tokens_in", 0, run_dir)),
        "tokens_out": max(log_tokens_out, _summary_int(prev_summary, "tokens_out", 0, run_dir)),
        "tokens_cached": max(log_tokens_cached, _summary_int(prev_summary, "tokens_cached", 0, run_dir)),
        "tokens_cache_written": max(
            log_tokens_cache_written, _summary_int(prev_summary, "tokens_cache_written", 0, run_dir)
        ),
        "seconds": max(log_seconds, _summary_float(prev_summary, "seconds", 0.0, run_dir)),
        "replies_cut_off": max(log_replies_cut_off, _summary_int(prev_summary, "replies_cut_off", 0, run_dir)),
        "resumes": max(log_resumes, _summary_int(prev_summary, "resumes", 0, run_dir)),
        "calls": calls,
    }


def _make_summary(
    stop_reason: str,
    steps_done: int,
    totals: dict[str, Any],
    bricks_opened: set[str],
    calls: dict[str, int],
    task_bricks: list[dict[str, Any]],
    used_counts: dict[tuple[str, int], int],
    completed_placed_steps: list[list[physics.Placed]],
) -> dict[str, Any]:
    if stop_reason == "in_progress":
        physics_problems: list[str] = []
    else:
        flat_placed = [item for step_placed in completed_placed_steps for item in step_placed]
        physics_problems = physics.complaints(flat_placed)
    return {
        "cost": round(float(totals["cost"]), 8),
        "tokens_in": int(totals["tokens_in"]),
        "tokens_out": int(totals["tokens_out"]),
        "tokens_cached": int(totals["tokens_cached"]),
        "tokens_cache_written": int(totals["tokens_cache_written"]),
        "seconds": round(float(totals["seconds"]), 4),
        "bricks_opened": max(len(bricks_opened), int(totals.get("min_bricks_opened", 0))),
        "replies_cut_off": int(totals.get("replies_cut_off", 0)),
        "resumes": int(totals.get("resumes", 0)),
        "calls": dict(calls),
        "stop_reason": stop_reason,
        "steps_done": int(steps_done),
        "last_step": int(steps_done),
        "placed_per_step": [len(step_placed) for step_placed in completed_placed_steps],
        "bricks_left_over": _bricks_left_over(task_bricks, used_counts),
        "physics_problems": physics_problems,
    }


def _is_upward(up: np.ndarray) -> bool:
    norm = float(np.linalg.norm(up))
    return norm > 1e-6 and float(up[1]) / norm < -0.99


def _format_studs_text(part_file: str) -> str:
    top_studs = [pos for pos, up in ldraw.studs(part_file) if _is_upward(up)]
    if not top_studs:
        return "Studs on top, from the low corner (x, z): none."
    origin, _ = ldraw.place(part_file, 0, 0, 0)
    coords = sorted(
        {
            (round(float(origin[0] + pos[0]) / 20.0, 2) + 0.0, round(float(origin[2] + pos[2]) / 20.0, 2) + 0.0)
            for pos in top_studs
        }
    )
    listed = ", ".join(f"({sx}, {sz})" for sx, sz in coords[:8])
    if len(coords) > 8:
        return f"Studs on top, from the low corner (x, z): {listed}, and {len(coords) - 8} more."
    return f"Studs on top, from the low corner (x, z): {listed}."


def _handle_look_at_brick(
    arguments: dict[str, Any],
    look_calls: int,
    bricks_opened: set[str],
    renderer: RendererLike,
) -> tuple[str, str | None, int]:
    if look_calls >= MAX_LOOK_CALLS:
        return "limit reached", None, look_calls
    look_calls += 1
    brick_raw = arguments.get("brick") if isinstance(arguments, dict) else None
    if not isinstance(brick_raw, str) or not brick_raw.strip():
        return f"Unknown brick: {brick_raw}", None, look_calls
    part_file = _ensure_dat(brick_raw)
    if ldraw.part_path(part_file) is None or not ldraw.has_shape(part_file):
        return f"Unknown brick: {brick_raw}", None, look_calls
    part_id = _strip_dat(part_file)
    bricks_opened.add(part_id)
    w, d, h = ldraw.size_studs_plates(part_file)
    title = " ".join(ldraw.title(part_file).split())
    img_bytes = renderer.picture_brick(part_file)
    img_b64 = base64.b64encode(img_bytes).decode("ascii")
    text = f"Brick {part_id} ({title}): size {w} x {d} studs, {h} plates high.\n{_format_studs_text(part_file)}"
    return text, img_b64, look_calls


def _handle_read_brick_data(
    arguments: dict[str, Any],
    look_calls: int,
    bricks_opened: set[str],
) -> tuple[str, int]:
    if look_calls >= MAX_LOOK_CALLS:
        return "limit reached", look_calls
    look_calls += 1
    brick_raw = arguments.get("brick") if isinstance(arguments, dict) else None
    if not isinstance(brick_raw, str) or not brick_raw.strip():
        return f"Unknown brick: {brick_raw}", look_calls
    part_file = _ensure_dat(brick_raw)
    path = ldraw.part_path(part_file)
    if path is None:
        return f"Unknown brick: {brick_raw}", look_calls
    bricks_opened.add(_strip_dat(part_file))
    raw_text = pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
    if len(raw_text) > MAX_BRICK_DATA_CHARS:
        suffix = "\n... [truncated at 20000 characters]"
        return raw_text[: MAX_BRICK_DATA_CHARS - len(suffix)] + suffix, look_calls
    return raw_text, look_calls


def _label_in_message(label: str, message: str) -> bool:
    return re.search(r"(?<![A-Za-z0-9_-])" + re.escape(label) + r"(?!\d)", message) is not None


def _format_physics_feedback(
    all_placed: list[physics.Placed],
    current_placed: list[physics.Placed],
) -> str:
    problems = physics.complaints(all_placed)
    if not problems:
        return "Physical problems: none."
    step_labels = [item.label for item in current_placed]
    step_problems: list[str] = []
    earlier_problems: list[str] = []
    for msg in problems:
        if any(_label_in_message(label, msg) for label in step_labels):
            step_problems.append(msg)
        else:
            earlier_problems.append(msg)
    lines = ["Problems with this step's bricks:"]
    lines.extend(step_problems if step_problems else ["none."])
    lines.append("Problems from earlier steps:")
    if not earlier_problems:
        lines.append("none.")
    elif len(earlier_problems) <= 10:
        lines.extend(earlier_problems)
    else:
        lines.extend(earlier_problems[:10])
        lines.append(f"and {len(earlier_problems) - 10} more")
    return "\n".join(lines)


def _run_step(
    model_dir: pathlib.Path,
    model_name: str,
    step: int,
    total_steps: int,
    messages: list[dict[str, Any]],
    task_bricks: list[dict[str, Any]],
    total_box: dict[tuple[str, int], int],
    used_counts: dict[tuple[str, int], int],
    completed_placed_steps: list[list[physics.Placed]],
    completed_placements_by_step: list[dict[str, Any]],
    brick_index: int,
    attempts: list[dict[str, Any]],
    bricks_opened: set[str],
    calls: dict[str, int],
    totals: dict[str, Any],
    log_path: pathlib.Path,
    client: Client,
    renderer: RendererLike,
    max_cost: float | None,
    odd_angles: bool = False,
) -> tuple[list[physics.Placed], list[dict[str, Any]], str | None]:
    build_png_b64 = base64.b64encode(renderer.picture_build(completed_placed_steps)).decode("ascii")
    step_png_b64 = _read_step_image_b64(model_dir, step)
    messages.append(
        _format_step_message(
            model_name,
            step,
            total_steps,
            task_bricks,
            used_counts,
            completed_placements_by_step,
            build_png_b64,
            step_png_b64,
            with_rules=not messages,
            odd_angles=odd_angles,
        )
    )
    tools = _tools_for(odd_angles)
    turns = 0
    look_calls = 0
    place_calls = 0
    current_placed: list[physics.Placed] = []
    current_norm: list[dict[str, Any]] = []
    step_done = False
    while not step_done and turns < MAX_TURNS_PER_STEP:
        if max_cost is not None and totals["cost"] >= max_cost:
            return current_placed, current_norm, "cost_limit"
        t0 = time.monotonic()
        reply = client.next_turn(messages, tools)
        turn_dt = reply.seconds if reply.seconds else (time.monotonic() - t0)
        turns += 1
        totals["cost"] += float(reply.cost)
        totals["tokens_in"] += int(reply.tokens_in)
        totals["tokens_out"] += int(reply.tokens_out)
        totals["tokens_cached"] += int(reply.tokens_cached)
        totals["tokens_cache_written"] += int(reply.tokens_cache_written)
        totals["seconds"] += turn_dt
        is_cut_off = reply.finish_reason == "length"
        if is_cut_off:
            totals["replies_cut_off"] += 1
        _append_log(log_path, _reply_log_event(step, reply, turn_dt))
        client.append_assistant_turn(messages, reply)
        if not reply.tool_calls:
            if turns < MAX_TURNS_PER_STEP:
                nudge_text = (
                    _cut_off_message(client)
                    if is_cut_off
                    else "Please use the tools (look_at_brick, read_brick_data, place_bricks, next_step)."
                )
                client.append_user_nudge(messages, nudge_text)
            continue
        turn_pictures: list[tuple[str, str]] = []
        placements_refused = False
        for tc in reply.tool_calls:
            if isinstance(tc.arguments, dict):
                args = tc.arguments
            elif tc.arguments is None:
                args = {"_raw": None} if is_cut_off else {}
            else:
                args = {"_raw": str(tc.arguments)}
            if step_done:
                answer_text = STEP_ENDED_TEXT
                _append_log(log_path, {"step": step, "tool": tc.name, "arguments": args, "answer": answer_text})
                client.append_tool_result(messages, tc, answer_text)
                continue
            if is_cut_off and _unreadable_arguments(tc.arguments):
                answer_text = CUT_OFF_CALL_NOT_RUN_TEXT
                placements_refused = placements_refused or tc.name == "place_bricks"
                _append_log(log_path, {"step": step, "tool": tc.name, "arguments": args, "answer": answer_text})
                client.append_tool_result(messages, tc, answer_text)
                continue
            if tc.name == "look_at_brick":
                calls["look_at_brick"] += 1
                answer_text, img_b64, look_calls = _handle_look_at_brick(
                    args, look_calls, bricks_opened, renderer
                )
                _append_log(log_path, {"step": step, "tool": tc.name, "arguments": args, "answer": answer_text})
                client.append_tool_result(messages, tc, answer_text)
                if img_b64 is not None:
                    part_id = _strip_dat(_ensure_dat(str(args["brick"])))
                    turn_pictures.append((f"Picture of look_at_brick for brick {part_id} (front and back)", img_b64))
            elif tc.name == "read_brick_data":
                calls["read_brick_data"] += 1
                answer_text, look_calls = _handle_read_brick_data(args, look_calls, bricks_opened)
                _append_log(log_path, {"step": step, "tool": tc.name, "arguments": args, "answer": answer_text})
                client.append_tool_result(messages, tc, answer_text)
            elif tc.name == "place_bricks":
                calls["place_bricks"] += 1
                if place_calls >= MAX_PLACE_CALLS:
                    answer_text = "Placement limit reached (3 place_bricks calls per step)."
                else:
                    place_calls += 1
                    placed_list, norm_list, error = _validate_placements(
                        args.get("placements"),
                        step,
                        total_box,
                        used_counts,
                        brick_index,
                        odd_angles,
                    )
                    placements_refused = error is not None or placed_list is None or norm_list is None
                    if placements_refused:
                        answer_text = error or "invalid placements"
                    else:
                        current_placed = placed_list
                        current_norm = norm_list
                        attempts.append(
                            {"step": step, "call": place_calls, "placements": current_norm}
                        )
                        all_steps_so_far = completed_placed_steps + [current_placed]
                        all_placed_so_far = [item for step_placed in all_steps_so_far for item in step_placed]
                        problem_text = _format_physics_feedback(all_placed_so_far, current_placed)
                        img_b64 = base64.b64encode(renderer.picture_build(all_steps_so_far)).decode("ascii")
                        turn_pictures.append(
                            (
                                f"Picture of place_bricks for step {step} (your build so far, front and back, with +x and +z arrows)",
                                img_b64,
                            )
                        )
                        answer_text = f"Placed {len(current_placed)} brick(s) for step {step}.\n{problem_text}"
                _append_log(log_path, {"step": step, "tool": tc.name, "arguments": args, "answer": answer_text})
                client.append_tool_result(messages, tc, answer_text)
            elif tc.name == "next_step" and placements_refused and place_calls < MAX_PLACE_CALLS:
                answer_text = STEP_STAYS_OPEN_TEXT
                _append_log(log_path, {"step": step, "tool": tc.name, "arguments": args, "answer": answer_text})
                client.append_tool_result(messages, tc, answer_text)
            elif tc.name == "next_step":
                calls["next_step"] += 1
                step_done = True
                answer_text = f"Step {step} finished."
                _append_log(log_path, {"step": step, "tool": tc.name, "arguments": args, "answer": answer_text})
                client.append_tool_result(messages, tc, answer_text)
            else:
                answer_text = f"Unknown tool: {tc.name}"
                _append_log(log_path, {"step": step, "tool": tc.name, "arguments": args, "answer": answer_text})
                client.append_tool_result(messages, tc, answer_text)
        client.append_user_pictures(messages, turn_pictures)
        if place_calls >= MAX_PLACE_CALLS:
            step_done = True
        if is_cut_off and not step_done and turns < MAX_TURNS_PER_STEP:
            client.append_user_nudge(messages, _cut_off_message(client))
    return current_placed, current_norm, None


def run_build(
    model_dir: str | os.PathLike[str],
    client: Client,
    out_root: str | os.PathLike[str],
    llm_name: str,
    run: int,
    max_cost: float | None = None,
    resume: bool = False,
    renderer: RendererLike | None = None,
) -> dict[str, Any]:
    """Run the step-by-step build loop and write outputs to the run folder."""
    model_path = pathlib.Path(model_dir)
    task = _load_task(model_path)
    model_name = str(task.get("name") or model_path.resolve().name)
    total_steps = int(task["steps"])
    steps_dir = model_path / "steps"
    if not steps_dir.is_dir() or any(
        not (steps_dir / f"{step:03d}.png").is_file() for step in range(1, total_steps + 1)
    ):
        raise BuildError(f"no steps/ pictures in {model_path}; run prep without --no-pictures")
    task_bricks: list[dict[str, Any]] = task["bricks"]
    total_box: dict[tuple[str, int], int] = {}
    for entry in task_bricks:
        key = (_strip_dat(str(entry["part"])).lower(), int(entry["colour"]))
        total_box[key] = total_box.get(key, 0) + int(entry["quantity"])

    llm_slug = llm_name.replace(":", "-").replace("/", "-")
    model_folder = model_path.resolve().name
    run_dir = pathlib.Path(out_root) / model_folder / llm_slug / str(run)
    odd_angles = task.get("odd_angles") is True
    run_info = _make_run_info(model_path, total_steps, llm_name, client, max_cost, odd_angles)
    messages: list[dict[str, Any]] = []
    step_ends: list[int] = []
    if resume:
        if not run_dir.is_dir():
            raise BuildError(f"no run to resume at {run_dir}")
        _verify_run_info(run_dir, run_info)
        state = _load_resume_state(run_dir, total_steps, total_box, odd_angles)
        messages, step_ends = _load_conversation(run_dir, state["last_step"])
    else:
        if run_dir.exists():
            raise BuildError(f"run folder already exists: {run_dir} (pass --resume to continue)")
        run_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(run_dir / "run.json", json.dumps(run_info, indent=2) + "\n")
        state = {
            "last_step": 0,
            "summary_last_step": None,
            "attempts": [],
            "completed_placed_steps": [],
            "completed_placements_by_step": [],
            "used_counts": collections.Counter(),
            "brick_index": 1,
            "bricks_opened": set(),
            "min_bricks_opened": 0,
            "cost": 0.0,
            "tokens_in": 0,
            "tokens_out": 0,
            "tokens_cached": 0,
            "tokens_cache_written": 0,
            "seconds": 0.0,
            "replies_cut_off": 0,
            "resumes": 0,
            "calls": {"look_at_brick": 0, "read_brick_data": 0, "place_bricks": 0, "next_step": 0},
        }

    last_step: int = state["last_step"]
    attempts: list[dict[str, Any]] = state["attempts"]
    completed_placed_steps: list[list[physics.Placed]] = state["completed_placed_steps"]
    completed_placements_by_step: list[dict[str, Any]] = state["completed_placements_by_step"]
    used_counts: dict[tuple[str, int], int] = state["used_counts"]
    brick_index: int = state["brick_index"]
    bricks_opened: set[str] = state["bricks_opened"]
    calls: dict[str, int] = state["calls"]
    totals: dict[str, Any] = {
        "cost": state["cost"],
        "tokens_in": state["tokens_in"],
        "tokens_out": state["tokens_out"],
        "tokens_cached": state["tokens_cached"],
        "tokens_cache_written": state["tokens_cache_written"],
        "seconds": state["seconds"],
        "replies_cut_off": state["replies_cut_off"],
        "resumes": state["resumes"] + 1 if resume else 0,
        "min_bricks_opened": state["min_bricks_opened"],
    }

    conversation_path = run_dir / "conversation.json"
    build_path = run_dir / "build.ldr"
    attempts_path = run_dir / "attempts.json"
    summary_path = run_dir / "summary.json"
    log_path = run_dir / "log.jsonl"
    if resume:
        _append_log(
            log_path,
            {
                "step": last_step + 1,
                "tool": "resume",
                "arguments": {
                    "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "last_step": state["summary_last_step"],
                },
                "answer": f"resumed at step {last_step + 1}",
            },
        )
    stop_reason = "done"
    steps_done = last_step

    def _save_progress(reason: str) -> dict[str, Any]:
        _atomic_write_text(build_path, _format_build_ldr(model_name, completed_placed_steps))
        _atomic_write_text(attempts_path, json.dumps(attempts, indent=2) + "\n")
        summary_obj = _make_summary(
            reason,
            steps_done,
            totals,
            bricks_opened,
            calls,
            task_bricks,
            used_counts,
            completed_placed_steps,
        )
        _atomic_write_text(summary_path, json.dumps(summary_obj, indent=2) + "\n")
        return summary_obj

    own_renderer = renderer is None
    active_renderer: RendererLike = BuildRenderer() if own_renderer else renderer
    saving = False
    try:
        for step in range(last_step + 1, total_steps + 1):
            placed_list, norm_list, early_stop = _run_step(
                model_path,
                model_name,
                step,
                total_steps,
                messages,
                task_bricks,
                total_box,
                used_counts,
                completed_placed_steps,
                completed_placements_by_step,
                brick_index,
                attempts,
                bricks_opened,
                calls,
                totals,
                log_path,
                client,
                active_renderer,
                max_cost,
                odd_angles,
            )
            if early_stop is not None:
                stop_reason = early_stop
                break
            for item in norm_list:
                used_counts[(item["brick"], int(item["colour"]))] += 1
            brick_index += len(placed_list)
            completed_placed_steps.append(placed_list)
            completed_placements_by_step.append({"step": step, "placements": norm_list})
            steps_done = step
            saving = True
            step_ends.append(len(messages))
            conversation = {"step_ends": step_ends, "messages": messages}
            _atomic_write_text(conversation_path, json.dumps(conversation) + "\n")
            _save_progress("in_progress" if step < total_steps else "done")
            saving = False
    except Exception:
        if not saving:
            _save_progress("error")
        raise
    finally:
        if own_renderer:
            active_renderer.close()  # type: ignore[attr-defined]

    return _save_progress(stop_reason)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an LLM builder on a prepared model.")
    parser.add_argument("model_dir", help="Model directory containing task.json and steps/*.png.")
    parser.add_argument("--llm", required=True, help="LLM backend (mock:oracle, mock:random, or openrouter:MODEL_ID).")
    parser.add_argument("--run", required=True, type=int, help="Run number.")
    parser.add_argument("--out", required=True, help="Root output directory for runs.")
    parser.add_argument("--script", default=None, help="Mock script JSON path (required for mock clients).")
    parser.add_argument("--max-cost", type=float, default=None, help="Stop if cost reaches this USD limit.")
    parser.add_argument("--resume", action="store_true", help="Resume an existing run from its last finished step.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for buildtest.build."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.llm in ("mock:oracle", "mock:random"):
        if not args.script:
            parser.error(f"--script is required for {args.llm}")
    elif args.llm.startswith("openrouter:") and args.llm.split(":", 1)[1].strip():
        if args.max_cost is None:
            parser.error("--max-cost is required for openrouter")
    else:
        parser.error(f"unknown --llm value '{args.llm}'; expected mock:oracle, mock:random, openrouter:MODEL_ID")
    if args.run < 1:
        parser.error("--run must be at least 1")
    try:
        if args.llm.startswith("openrouter:"):
            from buildtest.openrouter import OpenRouterClient

            client: Client = OpenRouterClient(args.llm.split(":", 1)[1], require_cost=args.max_cost is not None)
        else:
            client = MockClient.from_file(args.script)
        with BuildRenderer() as renderer:
            summary = run_build(
                model_dir=args.model_dir,
                client=client,
                out_root=args.out,
                llm_name=args.llm,
                run=args.run,
                max_cost=args.max_cost,
                resume=args.resume,
                renderer=renderer,
            )
    except (BuildError, render.RenderError, ldraw.LibraryError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"stop_reason={summary['stop_reason']} steps_done={summary['steps_done']} cost={summary['cost']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
