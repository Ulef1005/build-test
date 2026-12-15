"""One-answer mode: the model sees the whole booklet at once and returns every brick."""

from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import json
import pathlib
import sys
import time
from typing import Any

from buildtest import booklet as booklet_mod
from buildtest import build
from buildtest import ldraw
from buildtest import physics


class OneShotError(Exception):
    """Raised when a one-answer run cannot be made."""


_PLACEMENT_START = "Each placement is a JSON object:"
_PLACEMENT_END = "above the ground.\n"
_placement_from = build.RULES_TEXT.index(_PLACEMENT_START)
_placement_to = build.RULES_TEXT.index(_PLACEMENT_END) + len(_PLACEMENT_END)
_PLACEMENT_FORMAT = build.RULES_TEXT[_placement_from:_placement_to]

ONE_ANSWER_RULES = (
    "Goal: build the whole set as its booklet shows it: the right brick in the right colour, place and turn.\n"
    "Inputs: a picture of the finished model, the booklet pages (two pages per picture), "
    "the parts list (the box), and the list of test steps, each naming its booklet step and page. "
    "Sub-builds in the booklet (small step numbers in their own area) are listed as their own test steps; "
    "build them straight in their final place on the whole model. "
    "A test step may hold several booklet steps. "
    "Some pages show the model from below or turned around. "
    "Only bricks in the box are built: anything in the booklet that is not in the box (for example a figure) is left out.\n"
    + _PLACEMENT_FORMAT
    + "The first brick may go anywhere and face any way; only the positions of the bricks relative to each other count.\n"
    'Answer with exactly one JSON object and nothing else: {"steps": [[placements of test step 1], '
    "[placements of test step 2], ...]}, with one list for every test step, in order, even if empty."
)


def rules_text(odd_angles: bool = False) -> str:
    """Return the one-answer rules, with the odd angles text when needed."""
    if odd_angles:
        return ONE_ANSWER_RULES + "\n" + build.ODD_ANGLES_TEXT
    return ONE_ANSWER_RULES


def rules_sha256(odd_angles: bool = False) -> str:
    """Hash of the rules text."""
    return hashlib.sha256(rules_text(odd_angles).encode("utf-8")).hexdigest()


def _image_part(path: pathlib.Path) -> dict[str, Any]:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


def _check_step_count(task: dict[str, Any], info: dict[str, Any]) -> None:
    if len(info["steps"]) != int(task["steps"]):
        raise OneShotError(f"the booklet has {len(info['steps'])} steps, the build {task['steps']}")


def make_request(model_dir: str | pathlib.Path, booklet_dir: str | pathlib.Path) -> list[dict[str, Any]]:
    """Return the content parts shown to the model."""
    model_path = pathlib.Path(model_dir)
    base = pathlib.Path(booklet_dir)
    task = build._load_task(model_path)
    odd = task.get("odd_angles") is True
    info = booklet_mod.load_booklet(base)
    _check_step_count(task, info)
    parts = json.loads((base / "parts.json").read_text(encoding="utf-8"))
    content: list[dict[str, Any]] = [
        {"type": "text", "text": "Rules:\n" + rules_text(odd)},
        {"type": "text", "text": "Box of bricks (parts list):\n" + json.dumps(parts, indent=2)},
        {"type": "text", "text": "Picture of the finished model:"},
        _image_part(base / info["cover"]),
    ]
    for entry in info["images"]:
        pages = entry["pages"]
        if len(pages) == 2:
            label = f"Booklet pages {pages[0]} and {pages[1]}:"
        else:
            label = f"Booklet page {pages[0]}:"
        content.append({"type": "text", "text": label})
        content.append(_image_part(base / entry["file"]))
    steps = info["steps"]
    lines = [f"Step {s['step']}: {s['label']}, page {s['page']}" for s in steps]
    content.append({"type": "text", "text": f"Test steps ({len(steps)} in all):\n" + "\n".join(lines)})
    return content


def parse_answer(text: str) -> list[list] | None:
    """Find the first JSON object in text that holds a list of lists under 'steps'."""
    decoder = json.JSONDecoder()
    pos = text.find("{")
    while pos != -1:
        try:
            obj, _ = decoder.raw_decode(text, pos)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            steps = obj.get("steps")
            if isinstance(steps, list) and all(isinstance(item, list) for item in steps):
                return steps
        pos = text.find("{", pos + 1)
    return None


def write_run(
    model_dir: str | pathlib.Path,
    booklet_dir: str | pathlib.Path,
    answer_text: str,
    run_dir: str | pathlib.Path,
    llm_name: str,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Turn the model's answer into a run folder that score.py can score."""
    model_path = pathlib.Path(model_dir)
    run_path = pathlib.Path(run_dir)
    if run_path.exists() and any(run_path.iterdir()):
        raise OneShotError(f"run folder is not empty: {run_path}")
    task = build._load_task(model_path)
    _check_step_count(task, booklet_mod.load_booklet(booklet_dir))
    odd = task.get("odd_angles") is True
    total_steps = int(task["steps"])
    task_bricks: list[dict[str, Any]] = task["bricks"]
    model_name = str(task.get("name") or model_path.resolve().name)
    booklet_hash = booklet_mod.booklet_sha256(booklet_dir)

    run_path.mkdir(parents=True, exist_ok=True)
    (run_path / "answer.txt").write_text(answer_text, encoding="utf-8")

    total_box: dict[tuple[str, int], int] = {}
    for entry in task_bricks:
        key = (build._strip_dat(str(entry["part"])).lower(), int(entry["colour"]))
        total_box[key] = total_box.get(key, 0) + int(entry["quantity"])

    answer = parse_answer(answer_text)
    answered = answer is not None
    lists: list[Any] = answer if answer is not None else []
    extra_steps = max(0, len(lists) - total_steps)

    used_counts: dict[tuple[str, int], int] = collections.Counter()
    start_index = 1
    placed_steps: list[list[physics.Placed]] = []
    attempts: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for k in range(1, total_steps + 1):
        items = lists[k - 1] if k - 1 < len(lists) else []
        step_placed: list[physics.Placed] = []
        step_norm: list[dict[str, Any]] = []
        for i, item in enumerate(items):
            placed, norm, error = build._validate_placements(
                [item], k, total_box, used_counts, start_index, odd
            )
            if error is not None or placed is None or norm is None:
                errors.append({"step": k, "index": i, "error": error or "invalid placement"})
                continue
            step_placed.extend(placed)
            step_norm.extend(norm)
            for n in norm:
                used_counts[(n["brick"], int(n["colour"]))] += 1
            start_index += len(placed)
        placed_steps.append(step_placed)
        attempts.append({"step": k, "call": 1, "placements": step_norm})

    (run_path / "build.ldr").write_text(build._format_build_ldr(model_name, placed_steps), encoding="utf-8")
    (run_path / "attempts.json").write_text(json.dumps(attempts, indent=2) + "\n", encoding="utf-8")

    all_placed = [item for step in placed_steps for item in step]
    steps_done = total_steps if answered else 0
    meta_in = meta or {}
    summary: dict[str, Any] = {
        "stop_reason": "done" if answered else "no_answer",
        "steps_done": steps_done,
        "last_step": steps_done,
        "resumes": 0,
        "mode": "one-answer",
        "placed_per_step": [len(step) for step in placed_steps],
        "bricks_left_over": build._bricks_left_over(task_bricks, used_counts),
        "physics_problems": physics.complaints(all_placed),
        "errors": errors,
        "extra_steps": extra_steps,
        "answered_steps": min(len(lists), total_steps),
    }
    for key in ("tokens_in", "tokens_out", "tokens_cached", "tokens_cache_written", "cost", "seconds"):
        value = meta_in.get(key, 0)
        summary[key] = value if build._is_number(value) else 0
    (run_path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    run_info = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "one-answer",
        "code_version": build._code_version(),
        "task_sha256": hashlib.sha256((model_path / "task.json").read_bytes()).hexdigest(),
        "booklet_sha256": booklet_hash,
        "rules_sha256": rules_sha256(odd),
        "llm": llm_name,
        "meta": meta or {},
    }
    (run_path / "run.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for buildtest.oneshot."""
    parser = argparse.ArgumentParser(description="One-answer mode.")
    sub = parser.add_subparsers(dest="command", required=True)
    req = sub.add_parser("request", help="Write the request content as JSON.")
    req.add_argument("model_dir")
    req.add_argument("booklet_dir")
    req.add_argument("--out", required=True)
    ans = sub.add_parser("answer", help="Turn an answer file into a run folder.")
    ans.add_argument("model_dir")
    ans.add_argument("booklet_dir")
    ans.add_argument("answer_file")
    ans.add_argument("--run-dir", required=True)
    ans.add_argument("--llm", required=True)
    ans.add_argument("--meta", default=None)
    args = parser.parse_args(argv)
    try:
        if args.command == "request":
            if booklet_mod.is_inside_repo(args.out):
                raise OneShotError(f"the request holds booklet pages; write it outside the repository: {args.out}")
            content = make_request(args.model_dir, args.booklet_dir)
            pathlib.Path(args.out).write_text(json.dumps({"content": content}), encoding="utf-8")
            return 0
        meta = None
        if args.meta:
            meta = json.loads(pathlib.Path(args.meta).read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise OneShotError("meta file must hold a JSON object")
        text = pathlib.Path(args.answer_file).read_text(encoding="utf-8")
        summary = write_run(args.model_dir, args.booklet_dir, text, args.run_dir, args.llm, meta)
    except (OneShotError, booklet_mod.BookletError, build.BuildError, ldraw.LibraryError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    placed = sum(summary["placed_per_step"])
    print(
        f"stop_reason={summary['stop_reason']} steps={summary['steps_done']} "
        f"placed={placed} errors={len(summary['errors'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
