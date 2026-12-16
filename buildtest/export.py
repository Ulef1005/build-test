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

Order of work:
    The whole manifest and every run directory are read and validated first.
    All writes go to a hidden staging folder next to ``--out``, with
    ``builds.json`` last. ``--out`` appears only at the end, when the staging
    folder is moved onto it. On any error the staging folder is removed and
    ``--out`` is left untouched.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import shutil
import stat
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
_BUILD_CORE_KEYS = ("build_id", "name", "model_dir", "run")
_KNOWN_BUILD_KEYS = _BUILD_CORE_KEYS + _BUILD_META_KEYS
_KNOWN_RUN_KEYS = (
    "model_id",
    "model_name",
    "provider",
    "effort",
    "n",
    "dir",
    "run_date",
    "price_basis",
    "attempt",
    "repeat_reason",
    "repeat_extra_usd",
)
_TOLERANCE_KEYS =("4", "8", "20")
_PRICE_BASES = ("batch", "list")
_RUN_MODE = "one-answer"
_FILE_MODE = 0o644
_DIR_MODE = 0o755
_MOVED_HEADER = "0 AI-built model (as scored, after best-fit move)"


class ExportError(Exception):
    """Raised when build or run data cannot be exported safely."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    """True for int or finite float (NaN and inf are not accepted)."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _check_known_keys(table: dict[str, Any], known: tuple[str, ...], context: str, table_name: str) -> None:
    unknown = sorted(key for key in table if key not in known)
    if unknown:
        raise ExportError(f"{context}: unknown key(s) {', '.join(unknown)} in {table_name}")


def _check_scalar(value: Any, context: str, key: str) -> None:
    if isinstance(value, (str, int, bool)):
        return
    if isinstance(value, float):
        if math.isfinite(value):
            return
        raise ExportError(f"{context}: '{key}' must be a finite number, got {value}")
    raise ExportError(
        f"{context}: '{key}' has unsupported type {type(value).__name__}; "
        "only str, int, bool and finite float are allowed"
    )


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


def _git_output(args: list[str]) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=booklet.REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ExportError(f"git {' '.join(args)} failed: {exc}") from exc
    return result.stdout


def _scorer_commit(allow_dirty: bool = False) -> str:
    status = _git_output(["status", "--porcelain", "--untracked-files=no", "--", "buildtest"])
    is_dirty = bool(status.strip())
    if is_dirty and not allow_dirty:
        raise ExportError("buildtest has uncommitted changes; commit them or pass --allow-dirty")
    commit = _git_output(["rev-parse", "--short", "HEAD"]).strip()
    if not commit:
        raise ExportError("git rev-parse --short HEAD returned empty output")
    if is_dirty:
        commit = commit + "+dirty"
    return commit


def _make_drop_dir(path: pathlib.Path) -> None:
    """Create the folder if needed. Only a folder created here gets the drop mode."""
    already_there = path.exists()
    path.mkdir(parents=True, exist_ok=True)
    if not already_there:
        os.chmod(path, _DIR_MODE)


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
        os.chmod(tmp_path, _FILE_MODE)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _atomic_write_text(path: pathlib.Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _atomic_write_json(path: pathlib.Path, payload: Any) -> None:
    try:
        text = json.dumps(payload, indent=1, allow_nan=False)
    except ValueError as exc:
        raise ExportError(f"cannot write {path}: {exc}") from exc
    _atomic_write_text(path, text + "\n")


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
        raise ExportError(f"{score_path}: 'shift' must be a 3-element list of finite numbers")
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
    if not _is_number(cost_usd) or cost_usd < 0:
        raise ExportError(f"{run_json_path}: meta.cost must be a finite number >= 0")
    tokens_in = meta.get("tokens_in")
    if not _is_int(tokens_in) or tokens_in < 0:
        raise ExportError(f"{run_json_path}: meta.tokens_in must be an integer >= 0")
    tokens_out = meta.get("tokens_out")
    if not _is_int(tokens_out) or tokens_out < 0:
        raise ExportError(f"{run_json_path}: meta.tokens_out must be an integer >= 0")
    seconds = meta.get("seconds")
    if seconds is None:
        duration_s: float | int | None = None
    elif _is_number(seconds) and seconds >= 0:
        duration_s = None if seconds == 0 else seconds
    else:
        raise ExportError(f"{run_json_path}: meta.seconds must be a finite number >= 0")
    return duration_s, cost_usd, tokens_in, tokens_out


def _validate_run_entry(
    build_id: str,
    run_index: int,
    run_cfg: dict[str, Any],
    toml_dir: pathlib.Path,
) -> dict[str, Any]:
    context = f"build {build_id} run entry {run_index}"
    _check_known_keys(run_cfg, _KNOWN_RUN_KEYS, context, "[[build.run]]")
    for key, value in run_cfg.items():
        _check_scalar(value, context, key)
    model_id = _require_plain_id(run_cfg, "model_id", context)
    model_name = _require_non_empty_str(run_cfg, "model_name", context)
    provider = _require_non_empty_str(run_cfg, "provider", context)
    effort = _require_non_empty_str(run_cfg, "effort", context)
    n = run_cfg.get("n")
    if not _is_int(n) or n < 1:
        raise ExportError(f"{context}: 'n' must be a positive integer")
    run_date = _require_non_empty_str(run_cfg, "run_date", context)
    price_basis = run_cfg.get("price_basis")
    if price_basis not in _PRICE_BASES:
        raise ExportError(f"{context}: 'price_basis' must be \"batch\" or \"list\", got {price_basis!r}")
    raw_dir = _require_non_empty_str(run_cfg, "dir", context)
    attempt = run_cfg.get("attempt", 1)
    if not _is_int(attempt) or attempt < 1:
        raise ExportError(f"{context}: 'attempt' must be an integer >= 1")
    repeat_reason = None
    repeat_extra_usd = None
    if attempt == 1:
        if "repeat_reason" in run_cfg or "repeat_extra_usd" in run_cfg:
            raise ExportError(
                f"{context}: 'repeat_reason' and 'repeat_extra_usd' are only allowed when attempt > 1"
            )
    else:
        if "repeat_reason" not in run_cfg or "repeat_extra_usd" not in run_cfg:
            raise ExportError(
                f"{context}: attempt {attempt} needs both 'repeat_reason' and 'repeat_extra_usd'"
            )
        repeat_reason = _require_non_empty_str(run_cfg, "repeat_reason", context)
        repeat_extra_usd = run_cfg["repeat_extra_usd"]
        if not _is_number(repeat_extra_usd) or repeat_extra_usd < 0:
            raise ExportError(f"{context}: 'repeat_extra_usd' must be a finite number >= 0")
    return {
        "run_id": f"{model_id}-{build_id}-{n}",
        "model_id": model_id,
        "model_name": model_name,
        "provider": provider,
        "effort": effort,
        "run_date": run_date,
        "price_basis": price_basis,
        "attempt": attempt,
        "repeat_reason": repeat_reason,
        "repeat_extra_usd": repeat_extra_usd,
        "run_dir": _resolve_input_path(raw_dir, toml_dir),
        "place": context,
    }


def _prepare_run(
    build_id: str,
    truth_bricks: list[score.Brick],
    fields: dict[str, Any],
    scorer_commit: str,
) -> tuple[dict[str, Any], str]:
    """Read and check one run directory. Returns the run payload and the moved LDR text."""
    run_dir = fields["run_dir"]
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
    if run_data.get("mode") != _RUN_MODE:
        raise ExportError(f"{run_json_path}: mode must be {_RUN_MODE!r}, got {run_data.get('mode')!r}")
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
    if steps_before > steps_obj["of"]:
        raise ExportError(
            f"{score_path}: 'steps_before_first_mistake' ({steps_before}) is above steps total ({steps_obj['of']})"
        )

    steps_total = steps_obj["of"]
    steps_fully_right = steps_obj["right"]
    first_mistake_step = None if steps_before == steps_total else steps_before + 1
    pairs = tol4["pairs"]
    cells, verdict = _compute_cells_and_verdict(truth_bricks, run_bricks, pairs)
    left_out = score.missing_truth_indices(truth_bricks, run_bricks, pairs, turn, shift_arr)
    duration_s, cost_usd, tokens_in, tokens_out = _extract_run_meta(run_data, run_json_path)

    run_payload = {
        "schema": SCHEMA_VERSION,
        "run_id": fields["run_id"],
        "model_name": fields["model_name"],
        "provider": fields["provider"],
        "model_id": fields["model_id"],
        "effort": fields["effort"],
        "harness_version": HARNESS_VERSION,
        "scorer_commit": scorer_commit,
        "run_date": fields["run_date"],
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
        "price_basis": fields["price_basis"],
        "attempt": fields["attempt"],
    }
    if fields["attempt"] > 1:
        run_payload["repeat_reason"] = fields["repeat_reason"]
        run_payload["repeat_extra_usd"] = fields["repeat_extra_usd"]
    run_payload["tokens_in"] = tokens_in
    run_payload["tokens_out"] = tokens_out
    run_payload["status"] = "ok"
    moved_ldr = _format_moved_ldr(run_bricks, turn, shift_arr)
    return run_payload, moved_ldr


def _check_out_dir(out_path: pathlib.Path) -> None:
    if not out_path.exists():
        return
    if not out_path.is_dir():
        raise ExportError(f"drop folder {out_path} exists and is not a directory")
    entries = [entry for entry in out_path.iterdir() if entry.name != ".DS_Store"]
    if entries:
        raise ExportError(f"drop folder {out_path} is not empty; use a new or empty folder")


def _validate_manifest(
    manifest: dict[str, Any],
    toml_path: pathlib.Path,
    scorer_commit: str,
) -> list[dict[str, Any]]:
    """First pass over the whole manifest and all run directories. Writes nothing."""
    build_entries = manifest.get("build")
    if not isinstance(build_entries, list) or not build_entries:
        raise ExportError(f"{toml_path}: expected at least one [[build]] entry")

    build_places: dict[str, tuple[str, str]] = {}
    run_places: dict[str, tuple[str, str]] = {}
    prepared: list[dict[str, Any]] = []
    for build_index, build_cfg in enumerate(build_entries, start=1):
        if not isinstance(build_cfg, dict):
            raise ExportError(f"{toml_path}: each [[build]] entry must be a table")
        build_place = f"[[build]] entry {build_index}"
        build_id = _require_plain_id(build_cfg, "build_id", build_place)
        build_key = build_id.casefold()
        if build_key in build_places:
            raise ExportError(
                f"duplicate build_id {build_id}: {build_places[build_key][1]} and {build_place}"
            )
        build_places[build_key] = (build_id, build_place)
        context = f"build {build_id}"
        _check_known_keys(build_cfg, _KNOWN_BUILD_KEYS, context, "[[build]]")
        for key, value in build_cfg.items():
            if key == "run":
                continue
            _check_scalar(value, context, key)
        name = _require_non_empty_str(build_cfg, "name", context)
        model_dir_text = _require_non_empty_str(build_cfg, "model_dir", context)
        model_dir = _resolve_input_path(model_dir_text, toml_path.parent)
        truth_path = model_dir / "truth.ldr"
        if not truth_path.is_file():
            raise ExportError(f"missing truth.ldr in {model_dir}")
        truth_bytes = truth_path.read_bytes()
        truth_bricks = score.load_ldr(truth_path)
        if not truth_bricks:
            raise ExportError(f"truth.ldr in {model_dir} has zero bricks")

        runs = build_cfg.get("run", [])
        if not isinstance(runs, list):
            raise ExportError(f"{context}: 'run' must be an array of tables")
        run_fields: list[dict[str, Any]] = []
        for run_index, run_cfg in enumerate(runs, start=1):
            if not isinstance(run_cfg, dict):
                raise ExportError(f"{context}: each [[build.run]] entry must be a table")
            fields = _validate_run_entry(build_id, run_index, run_cfg, toml_path.parent)
            run_id = fields["run_id"]
            run_key = run_id.casefold()
            if run_key in run_places:
                raise ExportError(
                    f"duplicate run_id {run_id}: {run_places[run_key][1]} and {fields['place']}"
                )
            run_places[run_key] = (run_id, fields["place"])
            run_fields.append(fields)
        prepared.append(
            {
                "build_cfg": build_cfg,
                "build_id": build_id,
                "name": name,
                "truth_bytes": truth_bytes,
                "truth_bricks": truth_bricks,
                "runs": run_fields,
            }
        )

    for run_key, (run_id, run_place) in run_places.items():
        if run_key in build_places:
            build_id, build_place = build_places[run_key]
            raise ExportError(
                f"run_id {run_id} ({run_place}) equals build_id {build_id} ({build_place})"
            )

    for item in prepared:
        for fields in item["runs"]:
            payload, moved_ldr = _prepare_run(
                item["build_id"], item["truth_bricks"], fields, scorer_commit
            )
            fields["payload"] = payload
            fields["moved_ldr"] = moved_ldr
    return prepared


def export_builds(
    builds_path: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Export all builds and runs listed in builds_path into out_dir."""
    out_path = pathlib.Path(out_dir).resolve()
    if booklet.is_inside_repo(out_path):
        raise ExportError(f"drop folder {out_path} is inside the repository; write output outside it")
    _check_out_dir(out_path)
    toml_path = pathlib.Path(builds_path).resolve()
    manifest = _read_toml(toml_path)
    scorer_commit = _scorer_commit(allow_dirty)
    prepared = _validate_manifest(manifest, toml_path, scorer_commit)

    out_existed = out_path.exists()
    if out_existed:
        out_mode = stat.S_IMODE(out_path.stat().st_mode)
    else:
        out_mode = _DIR_MODE
    out_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path = out_path.parent / f".{out_path.name}.tmp-{os.getpid()}"
    staging_path.mkdir()
    try:
        os.chmod(staging_path, _DIR_MODE)
        counts = _write_drop(staging_path, prepared)
        os.chmod(staging_path, out_mode)
        if out_existed:
            ds_store = out_path / ".DS_Store"
            if ds_store.exists():
                ds_store.unlink()
        os.replace(staging_path, out_path)
    except BaseException:
        shutil.rmtree(staging_path, ignore_errors=True)
        raise
    return counts


def _write_drop(drop_path: pathlib.Path, prepared: list[dict[str, Any]]) -> dict[str, Any]:
    """Write every file of the drop into drop_path, with builds.json last."""
    _make_drop_dir(drop_path / "models")
    _make_drop_dir(drop_path / "runs")
    exported_builds: list[dict[str, Any]] = []
    run_count = 0
    for item in prepared:
        build_cfg = item["build_cfg"]
        build_id = item["build_id"]
        truth_bricks = item["truth_bricks"]
        steps_count = len({brick.step for brick in truth_bricks})
        build_record: dict[str, Any] = {
            "build_id": build_id,
            "name": item["name"],
            "pieces": len(truth_bricks),
            "steps": steps_count,
        }
        for meta_key in _BUILD_META_KEYS:
            if meta_key in build_cfg:
                build_record[meta_key] = build_cfg[meta_key]
        exported_builds.append(build_record)

        _atomic_write_bytes(drop_path / "models" / f"{build_id}.ldr", item["truth_bytes"])
        for fields in item["runs"]:
            run_id = fields["run_id"]
            _atomic_write_text(drop_path / "models" / f"{run_id}.ldr", fields["moved_ldr"])
            _atomic_write_json(drop_path / "runs" / f"{run_id}.json", fields["payload"])
            run_count += 1

    builds_payload = {"schema": SCHEMA_VERSION, "builds": exported_builds}
    _atomic_write_json(drop_path / "builds.json", builds_payload)
    return {"builds": len(exported_builds), "runs": run_count}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export finished build-test runs into a drop folder.")
    parser.add_argument("--out", required=True, help="Output drop folder (outside the repository).")
    parser.add_argument("--builds", required=True, help="TOML manifest listing builds and runs.")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Export even when buildtest has uncommitted changes (stamps +dirty).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for buildtest.export."""
    args = _build_parser().parse_args(argv)
    try:
        counts = export_builds(args.builds, args.out, allow_dirty=args.allow_dirty)
    except (ExportError, OSError, ValueError, ldraw.LibraryError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"exported {counts['runs']} runs across {counts['builds']} builds to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
