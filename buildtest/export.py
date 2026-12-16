"""Export finished one-answer runs into a drop folder for the website.

Refusal rule for incomplete runs:
    ``run.json`` has no ``status`` key, so a run is accepted only when
    ``summary.json`` has ``stop_reason == "done"``; any other run is refused.

Rule for ``left_out``:
    ``left_out`` is the sorted list of 0-based indices into ``truth.ldr`` load
    order (``cells`` order) of original bricks that have no run brick within the
    placed-anywhere sense: indices ``j`` that are unpaired at tolerance 4 AND
    not selected as the nearest same-part candidate within 40 LDU of any
    unpaired run brick (computed via ``score.missing_truth_indices``, matching
    the ``missing`` entries of ``score._classify_mistakes``).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import tomllib
from typing import Any

import numpy as np

from buildtest import booklet
from buildtest import ldraw
from buildtest import render
from buildtest import score

SCHEMA_VERSION = 1
HARNESS_VERSION = "v2-oneshot"
_BUILD_META_KEYS = (
    "designer",
    "designer_url",
    "moc_url",
    "source",
    "licence",
    "licence_checked",
    "random_baseline",
)
_TOLERANCE_KEYS = ("4", "8", "20")
_MOVED_HEADER = "0 AI-built model (as scored, after best-fit move)"


class ExportError(Exception):
    """Raised when build or run data cannot be exported safely."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_non_empty_str(mapping: dict[str, Any], key: str, context: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise ExportError(f"{context}: '{key}' must be a non-empty string")
    return value


def _require_plain_id(mapping: dict[str, Any], key: str, context: str) -> str:
    value = _require_non_empty_str(mapping, key, context)
    if "/" in value or "\\" in value or value in (".", "..") or ".." in value:
        raise ExportError(f"{context}: '{key}' contains invalid path characters: {value!r}")
    return value


def _resolve_input_path(raw: str, base_dir: pathlib.Path) -> pathlib.Path:
    candidate = pathlib.Path(raw)
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return candidate


def _scorer_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=booklet.REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ExportError(f"cannot read git HEAD commit: {exc}") from exc
    commit = result.stdout.strip()
    if not commit:
        raise ExportError("git rev-parse --short HEAD returned empty output")
    return commit


def _atomic_write_bytes(path: pathlib.Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            "wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(data)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _atomic_write_text(path: pathlib.Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _atomic_write_json(path: pathlib.Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=1) + "\n")


def _read_json_object(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        raise ExportError(f"missing required file: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ExportError(f"cannot read {path}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ExportError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ExportError(f"{path}: expected a JSON object")
    return data


def _read_toml(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        raise ExportError(f"builds file not found: {path}")
    try:
        with open(path, "rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ExportError(f"cannot read TOML {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ExportError(f"{path}: expected a TOML table")
    return data


def _extract_tolerance_counts(by_tol: Any, path: pathlib.Path) -> tuple[dict[str, int], dict[str, int]]:
    if not isinstance(by_tol, dict):
        raise ExportError(f"{path}: 'by_tolerance' must be a JSON object")
    fully_right: dict[str, int] = {}
    place_any_colour: dict[str, int] = {}
    for key in _TOLERANCE_KEYS:
        entry = by_tol.get(key)
        if not isinstance(entry, dict):
            raise ExportError(f"{path}: missing by_tolerance[{key!r}]")
        right = entry.get("right")
        right_place = entry.get("right_place")
        if not _is_int(right) or not _is_int(right_place):
            raise ExportError(f"{path}: invalid counts in by_tolerance[{key!r}]")
        fully_right[key] = right
        place_any_colour[key] = right_place
    return fully_right, place_any_colour


def _validate_score_data(
    score_data: dict[str, Any],
    score_path: pathlib.Path,
    truth_bricks: list[score.Brick],
    run_bricks: list[score.Brick],
) -> tuple[int, np.ndarray, dict[str, int], dict[str, int]]:
    turn = score_data.get("turn")
    shift = score_data.get("shift")
    if not _is_int(turn):
        raise ExportError(f"{score_path}: 'turn' must be an integer")
    if not isinstance(shift, list) or len(shift) != 3 or not all(_is_number(v) for v in shift):
        raise ExportError(f"{score_path}: 'shift' must be a 3-element numeric list")
    scored_of = score_data.get("of")
    if not _is_int(scored_of) or scored_of != len(truth_bricks):
        raise ExportError(
            f"{score_path}: truth piece count mismatch (score.json has {scored_of}, truth.ldr has {len(truth_bricks)})"
        )
    scored_placed = score_data.get("placed")
    if not _is_int(scored_placed) or scored_placed != len(run_bricks):
        raise ExportError(
            f"{score_path}: placed piece count mismatch (score.json has {scored_placed}, build.ldr has {len(run_bricks)})"
        )
    fully_right, place_any_colour = _extract_tolerance_counts(score_data.get("by_tolerance"), score_path)
    shift_arr = np.array(shift, dtype=float)
    return turn, shift_arr, fully_right, place_any_colour


def _compute_cells_and_verdict(
    truth_bricks: list[score.Brick],
    run_bricks: list[score.Brick],
    pairs: list[tuple[int, int]],
) -> tuple[str, str]:
    truth_to_run = {j: i for i, j in pairs}
    run_to_truth = {i: j for i, j in pairs}
    cell_chars: list[str] = []
    for j, truth_brick in enumerate(truth_bricks):
        i = truth_to_run.get(j)
        if i is None:
            cell_chars.append("X")
        elif run_bricks[i].colour == truth_brick.colour:
            cell_chars.append("F")
        else:
            cell_chars.append("C")
    verdict_chars: list[str] = []
    for i, run_brick in enumerate(run_bricks):
        j = run_to_truth.get(i)
        if j is None:
            verdict_chars.append("X")
        elif run_brick.colour == truth_bricks[j].colour:
            verdict_chars.append("F")
        else:
            verdict_chars.append("C")
    return "".join(cell_chars), "".join(verdict_chars)


def _format_moved_ldr(run_bricks: list[score.Brick], turn: int, shift: np.ndarray) -> str:
    rot_mat = ldraw.Ry(turn)
    lines = [_MOVED_HEADER]
    for brick in run_bricks:
        moved_origin = rot_mat @ brick.origin + shift
        moved_matrix = rot_mat @ brick.matrix
        coords = [render._format_num(val) for val in moved_origin]
        mat_vals = [render._format_num(val) for val in moved_matrix.reshape(-1)]
        lines.append(f"1 {int(brick.colour)} " + " ".join(coords + mat_vals) + f" {brick.part}")
    return "\n".join(lines) + "\n"


def _extract_run_meta(
    run_data: dict[str, Any],
    run_json_path: pathlib.Path,
) -> tuple[float | int | None, float | int, int, int]:
    meta = run_data.get("meta")
    if not isinstance(meta, dict):
        raise ExportError(f"{run_json_path}: 'meta' must be a JSON object")
    cost_usd = meta.get("cost")
    if not _is_number(cost_usd):
        raise ExportError(f"{run_json_path}: meta.cost must be a number")
    tokens_in = meta.get("tokens_in")
    if not _is_int(tokens_in):
        raise ExportError(f"{run_json_path}: meta.tokens_in must be an integer")
    tokens_out = meta.get("tokens_out")
    if not _is_int(tokens_out):
        raise ExportError(f"{run_json_path}: meta.tokens_out must be an integer")
    seconds = meta.get("seconds")
    if seconds is None:
        duration_s: float | int | None = None
    elif _is_number(seconds):
        duration_s = None if seconds == 0 else seconds
    else:
        raise ExportError(f"{run_json_path}: meta.seconds must be a number")
    return duration_s, cost_usd, tokens_in, tokens_out


def _export_single_run(
    build_id: str,
    truth_bricks: list[score.Brick],
    run_cfg: dict[str, Any],
    toml_dir: pathlib.Path,
    out_path: pathlib.Path,
    scorer_commit: str,
) -> str:
    model_id = _require_plain_id(run_cfg, "model_id", f"build {build_id} run")
    model_name = _require_non_empty_str(run_cfg, "model_name", f"build {build_id} run")
    provider = _require_non_empty_str(run_cfg, "provider", f"build {build_id} run")
    effort = _require_non_empty_str(run_cfg, "effort", f"build {build_id} run")
    n = run_cfg.get("n")
    if not _is_int(n) or n < 1:
        raise ExportError(f"build {build_id} run: 'n' must be a positive integer")
    run_date = _require_non_empty_str(run_cfg, "run_date", f"build {build_id} run")
    price_basis = run_cfg.get("price_basis", "batch")
    if not isinstance(price_basis, str) or not price_basis:
        raise ExportError(f"build {build_id} run: 'price_basis' must be a non-empty string")
    raw_dir = _require_non_empty_str(run_cfg, "dir", f"build {build_id} run")
    run_dir = _resolve_input_path(raw_dir, toml_dir)

    build_ldr_path = run_dir / "build.ldr"
    if not build_ldr_path.is_file():
        raise ExportError(f"missing required file: {build_ldr_path}")
    score_path = run_dir / "score.json"
    run_json_path = run_dir / "run.json"
    summary_path = run_dir / "summary.json"

    summary_data = _read_json_object(summary_path)
    if summary_data.get("stop_reason") != "done":
        raise ExportError(
            f"{summary_path}: run is not finished (stop_reason={summary_data.get('stop_reason')!r})"
        )
    run_data = _read_json_object(run_json_path)
    score_data = _read_json_object(score_path)

    run_bricks = score.load_ldr(build_ldr_path)
    turn, shift_arr, fully_right, place_any_colour = _validate_score_data(
        score_data, score_path, truth_bricks, run_bricks
    )
    tol4 = score.score_run(truth_bricks, run_bricks, 4.0, transform=(turn, shift_arr))
    if tol4["right"] != fully_right["4"] or tol4["right_place"] != place_any_colour["4"]:
        raise ExportError(
            f"{score_path}: recomputed tolerance-4 counts ({tol4['right']}, {tol4['right_place']}) "
            f"differ from score.json ({fully_right['4']}, {place_any_colour['4']})"
        )

    joints = score_data.get("joints")
    if not isinstance(joints, dict) or not _is_int(joints.get("right")) or not _is_int(joints.get("of")):
        raise ExportError(f"{score_path}: invalid 'joints' object")
    steps_obj = score_data.get("steps_fully_right")
    if not isinstance(steps_obj, dict) or not _is_int(steps_obj.get("right")) or not _is_int(steps_obj.get("of")):
        raise ExportError(f"{score_path}: invalid 'steps_fully_right' object")
    steps_before = score_data.get("steps_before_first_mistake")
    if not _is_int(steps_before) or steps_before < 0:
        raise ExportError(f"{score_path}: 'steps_before_first_mistake' must be a non-negative integer")

    steps_total = steps_obj["of"]
    steps_fully_right = steps_obj["right"]
    first_mistake_step = None if steps_before == steps_total else steps_before + 1
    pairs = tol4["pairs"]
    cells, verdict = _compute_cells_and_verdict(truth_bricks, run_bricks, pairs)
    left_out = score.missing_truth_indices(truth_bricks, run_bricks, pairs, turn, shift_arr)
    duration_s, cost_usd, tokens_in, tokens_out = _extract_run_meta(run_data, run_json_path)

    run_id = f"{model_id}-{build_id}-{n}"
    run_payload = {
        "schema": SCHEMA_VERSION,
        "run_id": run_id,
        "model_name": model_name,
        "provider": provider,
        "model_id": model_id,
        "effort": effort,
        "harness_version": HARNESS_VERSION,
        "scorer_commit": scorer_commit,
        "run_date": run_date,
        "build_id": build_id,
        "pieces_total": len(truth_bricks),
        "fully_right": fully_right,
        "place_any_colour": place_any_colour,
        "joints_right": joints["right"],
        "joints_total": joints["of"],
        "steps_total": steps_total,
        "steps_before_first_mistake": steps_before,
        "steps_fully_right": steps_fully_right,
        "first_mistake_step": first_mistake_step,
        "cells": cells,
        "verdict": verdict,
        "left_out": left_out,
        "duration_s": duration_s,
        "cost": {"kind": "usd", "usd": cost_usd},
        "price_basis": price_basis,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "status": "ok",
    }
    moved_ldr = _format_moved_ldr(run_bricks, turn, shift_arr)
    _atomic_write_text(out_path / "models" / f"{run_id}.ldr", moved_ldr)
    _atomic_write_json(out_path / "runs" / f"{run_id}.json", run_payload)
    return run_id


def export_builds(builds_path: str | pathlib.Path, out_dir: str | pathlib.Path) -> dict[str, Any]:
    """Export all builds and runs listed in builds_path into out_dir."""
    out_path = pathlib.Path(out_dir).resolve()
    if booklet.is_inside_repo(out_path):
        raise ExportError(f"drop folder {out_path} is inside the repository; write output outside it")
    toml_path = pathlib.Path(builds_path).resolve()
    manifest = _read_toml(toml_path)
    build_entries = manifest.get("build")
    if not isinstance(build_entries, list) or not build_entries:
        raise ExportError(f"{toml_path}: expected at least one [[build]] entry")

    scorer_commit = _scorer_commit()
    seen_builds: set[str] = set()
    seen_runs: set[str] = set()
    exported_builds: list[dict[str, Any]] = []
    for build_cfg in build_entries:
        if not isinstance(build_cfg, dict):
            raise ExportError(f"{toml_path}: each [[build]] entry must be a table")
        build_id = _require_plain_id(build_cfg, "build_id", "[[build]]")
        if build_id in seen_builds:
            raise ExportError(f"duplicate build_id: {build_id}")
        seen_builds.add(build_id)
        name = _require_non_empty_str(build_cfg, "name", f"build {build_id}")
        model_dir = _resolve_input_path(_require_non_empty_str(build_cfg, "model_dir", f"build {build_id}"), toml_path.parent)
        truth_path = model_dir / "truth.ldr"
        if not truth_path.is_file():
            raise ExportError(f"missing truth.ldr in {model_dir}")
        truth_bricks = score.load_ldr(truth_path)
        steps_count = len({brick.step for brick in truth_bricks})

        build_record: dict[str, Any] = {
            "build_id": build_id,
            "name": name,
            "pieces": len(truth_bricks),
            "steps": steps_count,
        }
        for meta_key in _BUILD_META_KEYS:
            if meta_key in build_cfg:
                build_record[meta_key] = build_cfg[meta_key]
        exported_builds.append(build_record)

        _atomic_write_bytes(out_path / "models" / f"{build_id}.ldr", truth_path.read_bytes())
        runs = build_cfg.get("run", [])
        if not isinstance(runs, list):
            raise ExportError(f"build {build_id}: 'run' must be an array of tables")
        for run_cfg in runs:
            if not isinstance(run_cfg, dict):
                raise ExportError(f"build {build_id}: each [[build.run]] entry must be a table")
            run_id = _export_single_run(build_id, truth_bricks, run_cfg, toml_path.parent, out_path, scorer_commit)
            if run_id in seen_runs:
                raise ExportError(f"duplicate run_id: {run_id}")
            seen_runs.add(run_id)

    builds_payload = {"schema": SCHEMA_VERSION, "builds": exported_builds}
    _atomic_write_json(out_path / "builds.json", builds_payload)
    return {"builds": len(exported_builds), "runs": len(seen_runs)}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export finished build-test runs into a drop folder.")
    parser.add_argument("--out", required=True, help="Output drop folder (outside the repository).")
    parser.add_argument("--builds", required=True, help="TOML manifest listing builds and runs.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for buildtest.export."""
    args = _build_parser().parse_args(argv)
    try:
        counts = export_builds(args.builds, args.out)
    except (ExportError, OSError, ValueError, ldraw.LibraryError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"exported {counts['runs']} runs across {counts['builds']} builds to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
