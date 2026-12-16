"""Score an LDraw build against truth.ldr and generate mock scripts."""

import argparse
import collections
import functools
import json
import math
import os
import random
import sys
import tempfile

import numpy as np
from scipy.spatial import cKDTree

from buildtest import ldraw
from buildtest import physics

QUARTER_TURNS = (0, 90, 180, 270)
TOLERANCES = (4.0, 8.0, 20.0)
MAX_SAMPLE_POINTS = 400

Brick = collections.namedtuple("Brick", ["part", "colour", "origin", "matrix", "step"])


def _normalize_part(part: str) -> str:
    norm = part.strip().lower().replace("\\", "/")
    if norm and not norm.endswith(".dat"):
        norm = norm + ".dat"
    return norm


def load_ldr(path: str | os.PathLike[str]) -> list[Brick]:
    """Load bricks and 1-based step numbers from an LDraw file."""
    bricks: list[Brick] = []
    step = 1
    with open(path, encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            tokens = raw_line.split()
            if not tokens:
                continue
            if tokens[0] == "0":
                if len(tokens) >= 2 and tokens[1].upper() == "STEP":
                    step += 1
                continue
            if tokens[0] == "1" and len(tokens) >= 15:
                colour = int(tokens[1])
                values = [float(item) for item in tokens[2:14]]
                origin = np.array(values[:3], dtype=float)
                matrix = np.array(values[3:], dtype=float).reshape(3, 3)
                part = _normalize_part(" ".join(tokens[14:]))
                bricks.append(Brick(part, colour, origin, matrix, step))
    return bricks


@functools.lru_cache(maxsize=None)
def _canonical_cached(lib_dir: str, part: str) -> str:
    return ldraw.moved_to(part)


def canonical(part: str) -> str:
    """Return the canonical part name after following '~Moved to' redirects."""
    return _canonical_cached(ldraw.library_dir(), part)


def centre(brick: Brick) -> np.ndarray:
    """Return the world-space bounding-box centre of a brick's outline points."""
    pts = ldraw.outline_points(brick.part)
    if len(pts) == 0:
        return brick.origin.copy()
    world = brick.origin + pts @ brick.matrix.T
    return (world.min(axis=0) + world.max(axis=0)) / 2.0


@functools.lru_cache(maxsize=None)
def _sampled_outline(part: str) -> np.ndarray:
    pts = ldraw.outline_points(part)
    if len(pts) <= MAX_SAMPLE_POINTS:
        return pts
    rng = np.random.default_rng(0)
    indices = rng.choice(len(pts), MAX_SAMPLE_POINTS, replace=False)
    return pts[indices]


@functools.lru_cache(maxsize=None)
def _mean_stud_up(lib_dir: str, canon_part: str) -> np.ndarray | None:
    studs = ldraw.studs(canon_part)
    if not studs:
        return None
    mean_up = np.mean([up for _, up in studs], axis=0)
    if float(np.linalg.norm(mean_up)) <= 0.5:
        return None
    return mean_up


def _same_stud_direction(part_a: str, matrix_a: np.ndarray, part_b: str, matrix_b: np.ndarray) -> bool:
    lib_dir = ldraw.library_dir()
    mean_a = _mean_stud_up(lib_dir, _canonical_cached(lib_dir, part_a))
    mean_b = _mean_stud_up(lib_dir, _canonical_cached(lib_dir, part_b))
    if mean_a is None or mean_b is None:
        return True
    dir_a = matrix_a @ mean_a
    dir_b = matrix_b @ mean_b
    norm_a = float(np.linalg.norm(dir_a))
    norm_b = float(np.linalg.norm(dir_b))
    if norm_a <= 0.5 or norm_b <= 0.5:
        return True
    return float(np.dot(dir_a / norm_a, dir_b / norm_b)) > 0.9


def _same_body(
    part_a: str,
    origin_a: np.ndarray,
    matrix_a: np.ndarray,
    part_b: str,
    origin_b: np.ndarray,
    matrix_b: np.ndarray,
    tolerance: float,
) -> bool:
    if not _same_stud_direction(part_a, matrix_a, part_b, matrix_b):
        return False
    full_a = ldraw.outline_points(part_a)
    full_b = ldraw.outline_points(part_b)
    if len(full_a) == 0 or len(full_b) == 0:
        return False
    samp_a = _sampled_outline(part_a)
    samp_b = _sampled_outline(part_b)
    world_full_a = origin_a + full_a @ matrix_a.T
    world_full_b = origin_b + full_b @ matrix_b.T
    world_samp_a = origin_a + samp_a @ matrix_a.T
    world_samp_b = origin_b + samp_b @ matrix_b.T
    dist_ab, _ = cKDTree(world_full_b).query(world_samp_a)
    dist_ba, _ = cKDTree(world_full_a).query(world_samp_b)
    max_p95 = max(float(np.percentile(dist_ab, 95)), float(np.percentile(dist_ba, 95)))
    return max_p95 <= tolerance + 1e-9


def _match_with_transform(
    truth_bricks: list[Brick],
    run_bricks: list[Brick],
    truth_centres: list[np.ndarray],
    run_centres: list[np.ndarray],
    truth_canon: list[str],
    run_canon: list[str],
    turn: int,
    shift: np.ndarray,
    tolerance: float,
) -> tuple[list[tuple[int, int]], int, int]:
    rot_mat = ldraw.Ry(turn)
    used: set[int] = set()
    pairs: list[tuple[int, int]] = []
    right_count = 0
    for i, run_brick in enumerate(run_bricks):
        moved_centre = rot_mat @ run_centres[i] + shift
        moved_origin = rot_mat @ run_brick.origin + shift
        moved_matrix = rot_mat @ run_brick.matrix
        candidates: list[tuple[float, int]] = []
        for j in range(len(truth_bricks)):
            if j in used or run_canon[i] != truth_canon[j]:
                continue
            dist = float(np.linalg.norm(truth_centres[j] - moved_centre))
            if dist <= tolerance + 2.0:
                candidates.append((dist, j))
        candidates.sort()
        for _, j in candidates:
            truth_brick = truth_bricks[j]
            if _same_body(
                run_brick.part,
                moved_origin,
                moved_matrix,
                truth_brick.part,
                truth_brick.origin,
                truth_brick.matrix,
                tolerance,
            ):
                used.add(j)
                pairs.append((i, j))
                if run_brick.colour == truth_brick.colour:
                    right_count += 1
                break
    return pairs, right_count, len(pairs)


def _neighbour_vote_sum(votes: collections.Counter[tuple[int, int, int]], key: tuple[int, int, int]) -> int:
    total = 0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                total += votes[(key[0] + dx, key[1] + dy, key[2] + dz)]
    return total


def _find_best_transform(
    truth_bricks: list[Brick],
    run_bricks: list[Brick],
    truth_centres: list[np.ndarray],
    run_centres: list[np.ndarray],
    truth_canon: list[str],
    run_canon: list[str],
) -> tuple[int, np.ndarray]:
    best_score: tuple[int, int] | None = None
    best_transform: tuple[int, np.ndarray] = (0, np.zeros(3, dtype=float))
    for angle in QUARTER_TURNS:
        rot_mat = ldraw.Ry(angle)
        rotated_centres = [rot_mat @ pt for pt in run_centres]
        votes: collections.Counter[tuple[int, int, int]] = collections.Counter()
        for i in range(len(run_bricks)):
            for j in range(len(truth_bricks)):
                if run_canon[i] != truth_canon[j]:
                    continue
                grid_key = tuple(int(v) for v in np.round((truth_centres[j] - rotated_centres[i]) / 2.0))
                votes[grid_key] += 1
        top_keys = sorted(votes, key=lambda key: (-_neighbour_vote_sum(votes, key), key))[:6]
        for grid_key in top_keys:
            coarse_shift = np.array(grid_key, dtype=float) * 2.0
            diffs = [
                truth_centres[j] - rotated_centres[i]
                for i in range(len(run_bricks))
                for j in range(len(truth_bricks))
                if run_canon[i] == truth_canon[j]
                and float(np.linalg.norm(truth_centres[j] - rotated_centres[i] - coarse_shift)) <= 5.0
            ]
            refined_shift = np.median(diffs, axis=0) if diffs else coarse_shift
            _, right_count, right_place_count = _match_with_transform(
                truth_bricks,
                run_bricks,
                truth_centres,
                run_centres,
                truth_canon,
                run_canon,
                angle,
                refined_shift,
                4.0,
            )
            candidate_score = (right_count, right_place_count)
            if best_score is None or candidate_score > best_score:
                best_score = candidate_score
                best_transform = (angle, refined_shift)
    return best_transform


def score_run(
    truth_bricks: list[Brick],
    run_bricks: list[Brick],
    tolerance: float = 4.0,
    transform: tuple[int, np.ndarray] | None = None,
) -> dict:
    """Find the best transform at tolerance 4 and match run bricks against truth."""
    truth_centres = [centre(brick) for brick in truth_bricks]
    run_centres = [centre(brick) for brick in run_bricks]
    truth_canon = [canonical(brick.part) for brick in truth_bricks]
    run_canon = [canonical(brick.part) for brick in run_bricks]
    if transform is None:
        turn, shift = _find_best_transform(
            truth_bricks,
            run_bricks,
            truth_centres,
            run_centres,
            truth_canon,
            run_canon,
        )
    else:
        turn, shift = transform
    pairs, right_count, right_place_count = _match_with_transform(
        truth_bricks,
        run_bricks,
        truth_centres,
        run_centres,
        truth_canon,
        run_canon,
        turn,
        shift,
        tolerance,
    )
    return {
        "pairs": pairs,
        "right": right_count,
        "right_place": right_place_count,
        "of": len(truth_bricks),
        "placed": len(run_bricks),
        "turn": int(turn),
        "shift": [round(float(val), 3) + 0.0 for val in shift],
    }


def _mistake_entry(kind: str, step: int, part: str, colour: int) -> dict:
    short_part = part.removesuffix(".dat")
    return {
        "type": kind,
        "step": int(step),
        "part": part,
        "colour": int(colour),
        "label": f"{short_part} c{colour} ({kind})",
    }


def _analyze_mistakes(
    truth_bricks: list[Brick],
    run_bricks: list[Brick],
    pairs_tol4: list[tuple[int, int]],
    turn: int,
    shift: np.ndarray,
) -> tuple[list[dict], list[int]]:
    truth_centres = [centre(brick) for brick in truth_bricks]
    run_centres = [centre(brick) for brick in run_bricks]
    truth_canon = [canonical(brick.part) for brick in truth_bricks]
    run_canon = [canonical(brick.part) for brick in run_bricks]
    rot_mat = ldraw.Ry(turn)
    paired_map = dict(pairs_tol4)
    used_truth: set[int] = {j for _, j in pairs_tol4}
    mistakes: list[dict] = []
    for i, run_brick in enumerate(run_bricks):
        if i in paired_map:
            j = paired_map[i]
            if run_brick.colour != truth_bricks[j].colour:
                mistakes.append(_mistake_entry("wrong colour", run_brick.step, run_brick.part, run_brick.colour))
            continue
        moved_centre = rot_mat @ run_centres[i] + shift
        same_part_matches: list[tuple[float, int]] = []
        other_part_nearby = False
        for j, truth_brick in enumerate(truth_bricks):
            if j in used_truth:
                continue
            dist = float(np.linalg.norm(truth_centres[j] - moved_centre))
            if dist > 40.0:
                continue
            if truth_canon[j] == run_canon[i]:
                same_part_matches.append((dist, j))
            else:
                other_part_nearby = True
        if not same_part_matches:
            kind = "wrong brick" if other_part_nearby else "extra"
            mistakes.append(_mistake_entry(kind, run_brick.step, run_brick.part, run_brick.colour))
            continue
        same_part_matches.sort()
        best_dist, best_j = same_part_matches[0]
        used_truth.add(best_j)
        if best_dist <= 4.0:
            kind = "wrong turn" if run_brick.colour == truth_bricks[best_j].colour else "wrong colour"
        else:
            kind = "wrong place"
        mistakes.append(_mistake_entry(kind, run_brick.step, run_brick.part, run_brick.colour))
    missing: list[int] = []
    for j, truth_brick in enumerate(truth_bricks):
        if j not in used_truth:
            missing.append(j)
            mistakes.append(_mistake_entry("missing", truth_brick.step, truth_brick.part, truth_brick.colour))
    return mistakes, missing


def _classify_mistakes(
    truth_bricks: list[Brick],
    run_bricks: list[Brick],
    pairs_tol4: list[tuple[int, int]],
    turn: int,
    shift: np.ndarray,
) -> list[dict]:
    mistakes, _ = _analyze_mistakes(truth_bricks, run_bricks, pairs_tol4, turn, shift)
    return mistakes


def missing_truth_indices(
    truth_bricks: list[Brick],
    run_bricks: list[Brick],
    pairs_tol4: list[tuple[int, int]],
    turn: int,
    shift: np.ndarray,
) -> list[int]:
    """Return 0-based truth indices of bricks missing from the run."""
    _, missing = _analyze_mistakes(truth_bricks, run_bricks, pairs_tol4, turn, shift)
    return missing


def _steps_before_first_mistake(truth_bricks: list[Brick], run_bricks: list[Brick]) -> int:
    max_step = max((brick.step for brick in truth_bricks), default=0)
    completed = 0
    for step in range(1, max_step + 1):
        sub_truth = [brick for brick in truth_bricks if brick.step <= step]
        sub_run = [brick for brick in run_bricks if brick.step <= step]
        if len(sub_run) != len(sub_truth):
            break
        result = score_run(sub_truth, sub_run, tolerance=4.0)
        if result["right"] != len(sub_truth):
            break
        completed = step
    return completed


def _steps_fully_right(
    truth_bricks: list[Brick], run_bricks: list[Brick], pairs: list[tuple[int, int]]
) -> dict[str, int]:
    """Count the steps whose bricks are all right in the whole-build comparison."""
    right = {j for i, j in pairs if run_bricks[i].colour == truth_bricks[j].colour}
    steps: dict[int, bool] = {}
    for j, brick in enumerate(truth_bricks):
        steps[brick.step] = steps.get(brick.step, True) and j in right
    return {"right": sum(steps.values()), "of": len(steps)}


def _placement_to_bricks(placements: list[dict], step: int) -> tuple[list[Brick], int]:
    bricks: list[Brick] = []
    invalid_count = 0
    for item in placements:
        try:
            part_name = str(item["brick"])
            colour = int(item["colour"])
            place_fn = ldraw.place_centre if item.get("at") == "centre" else ldraw.place
            origin, matrix = place_fn(
                part_name,
                float(item["x"]),
                float(item["y"]),
                float(item["z"]),
                float(item.get("yaw", 0.0)),
                float(item.get("pitch", 0.0)),
                float(item.get("roll", 0.0)),
            )
        except (ldraw.LibraryError, KeyError, TypeError, ValueError):
            invalid_count += 1
            continue
        bricks.append(Brick(_normalize_part(part_name), colour, origin, matrix, step))
    return bricks, invalid_count


def _attempt_errors(
    truth_up_to_step: list[Brick],
    prior_run: list[Brick],
    placements: list[dict],
    step: int,
) -> int:
    attempt_bricks, invalid_count = _placement_to_bricks(placements, step)
    build_up_to_step = prior_run + attempt_bricks
    result = score_run(truth_up_to_step, build_up_to_step, tolerance=4.0)
    right_count = result["right"]
    return (len(truth_up_to_step) - right_count) + (len(build_up_to_step) - right_count) + invalid_count


def _score_corrections(
    truth_bricks: list[Brick],
    run_bricks: list[Brick],
    attempts_path: str,
) -> dict[str, int]:
    counts = {"tried": 0, "fixed": 0, "made_worse": 0, "no_change": 0}
    if not os.path.isfile(attempts_path):
        return counts
    with open(attempts_path, encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        return counts
    raw_attempts = json.loads(text)
    if not isinstance(raw_attempts, list):
        raise ValueError(f"{attempts_path}: expected a JSON array")
    built_steps = {brick.step for brick in run_bricks}
    by_step: dict[int, list[dict]] = collections.defaultdict(list)
    for entry in raw_attempts:
        if not isinstance(entry, dict):
            raise ValueError(f"{attempts_path}: each attempt must be a JSON object")
        step = entry.get("step")
        call = entry.get("call")
        placements = entry.get("placements")
        if isinstance(step, bool) or not isinstance(step, int):
            raise ValueError(f"{attempts_path}: attempt 'step' must be an integer")
        if isinstance(call, bool) or not isinstance(call, int):
            raise ValueError(f"{attempts_path}: attempt 'call' must be an integer")
        if not isinstance(placements, list) or not all(isinstance(item, dict) for item in placements):
            raise ValueError(f"{attempts_path}: attempt 'placements' must be a list of objects")
        if step in built_steps:
            by_step[step].append(entry)
    for step_num, entries in sorted(by_step.items()):
        if len(entries) < 2:
            continue
        entries.sort(key=lambda item: item["call"])
        truth_up_to_step = [brick for brick in truth_bricks if brick.step <= step_num]
        prior_run = [brick for brick in run_bricks if brick.step < step_num]
        first_errors = _attempt_errors(truth_up_to_step, prior_run, entries[0]["placements"], step_num)
        last_errors = _attempt_errors(truth_up_to_step, prior_run, entries[-1]["placements"], step_num)
        counts["tried"] += 1
        if last_errors < first_errors:
            counts["fixed"] += 1
        elif last_errors > first_errors:
            counts["made_worse"] += 1
        else:
            counts["no_change"] += 1
    return counts


def _world_box(brick: Brick) -> tuple[np.ndarray, np.ndarray] | None:
    pts = ldraw.outline_points(brick.part)
    if len(pts) == 0:
        return None
    world = brick.origin + pts @ brick.matrix.T
    return world.min(axis=0), world.max(axis=0)


def _boxes_touch(box_a: tuple[np.ndarray, np.ndarray], box_b: tuple[np.ndarray, np.ndarray]) -> bool:
    overlap = np.minimum(box_a[1], box_b[1]) - np.maximum(box_a[0], box_b[0])
    return bool((overlap >= -1.0 - 1e-9).all() and int((overlap > 2.0).sum()) >= 2)


def _touching_pairs(boxes: list[tuple[np.ndarray, np.ndarray] | None]) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    count = len(boxes)
    for i in range(count):
        box_i = boxes[i]
        if box_i is None:
            continue
        for j in range(i + 1, count):
            box_j = boxes[j]
            if box_j is None:
                continue
            if _boxes_touch(box_i, box_j):
                pairs.append((i, j))
    return pairs


def _matrix_key(matrix: np.ndarray) -> tuple[float, ...]:
    rounded = np.round(matrix, 3) + 0.0
    return tuple(float(val) for val in rounded.ravel())


def _max_bipartite_match(adj: list[list[int]]) -> int:
    match_right: dict[int, int] = {}

    def _augment(left: int, seen: set[int]) -> bool:
        for right in adj[left]:
            if right in seen:
                continue
            seen.add(right)
            if right not in match_right or _augment(match_right[right], seen):
                match_right[right] = left
                return True
        return False

    for left in range(len(adj)):
        if adj[left]:
            _augment(left, set())
    return len(match_right)


def _score_joints(
    truth_bricks: list[Brick],
    run_bricks: list[Brick],
    truth_centres: list[np.ndarray],
    run_centres: list[np.ndarray],
    truth_canon: list[str],
    run_canon: list[str],
) -> dict[str, int]:
    truth_boxes = [_world_box(brick) for brick in truth_bricks]
    truth_pairs = _touching_pairs(truth_boxes)
    if not truth_pairs or not run_bricks:
        return {"right": 0, "of": len(truth_pairs)}
    run_boxes = [_world_box(brick) for brick in run_bricks]
    run_pairs = _touching_pairs(run_boxes)
    if not run_pairs:
        return {"right": 0, "of": len(truth_pairs)}

    by_sig: dict[tuple[tuple[str, int], tuple[str, int]], list[int]] = collections.defaultdict(list)
    for rp_idx, (a, b) in enumerate(run_pairs):
        sig_a = (run_canon[a], run_bricks[a].colour)
        sig_b = (run_canon[b], run_bricks[b].colour)
        key = (sig_a, sig_b) if sig_a <= sig_b else (sig_b, sig_a)
        by_sig[key].append(rp_idx)

    body_cache: dict[tuple[str, tuple[float, ...], str, tuple[float, ...]], bool] = {}

    def _same_centred(run_idx: int, truth_idx: int, rot_mat: np.ndarray) -> bool:
        run_brick = run_bricks[run_idx]
        truth_brick = truth_bricks[truth_idx]
        rot_matrix = rot_mat @ run_brick.matrix
        cache_key = (
            run_brick.part,
            _matrix_key(rot_matrix),
            truth_brick.part,
            _matrix_key(truth_brick.matrix),
        )
        cached = body_cache.get(cache_key)
        if cached is not None:
            return cached
        ok = _same_body(
            run_brick.part,
            rot_mat @ (run_brick.origin - run_centres[run_idx]),
            rot_matrix,
            truth_brick.part,
            truth_brick.origin - truth_centres[truth_idx],
            truth_brick.matrix,
            4.0,
        )
        body_cache[cache_key] = ok
        return ok

    best_right = 0
    for angle in QUARTER_TURNS:
        rot_mat = ldraw.Ry(angle)
        adj: list[list[int]] = [[] for _ in truth_pairs]
        for tp_idx, (i, j) in enumerate(truth_pairs):
            sig_i = (truth_canon[i], truth_bricks[i].colour)
            sig_j = (truth_canon[j], truth_bricks[j].colour)
            key = (sig_i, sig_j) if sig_i <= sig_j else (sig_j, sig_i)
            candidates = by_sig.get(key)
            if not candidates:
                continue
            truth_vec = truth_centres[j] - truth_centres[i]
            for rp_idx in candidates:
                a, b = run_pairs[rp_idx]
                build_vec = rot_mat @ (run_centres[b] - run_centres[a])
                matched = False
                if (
                    run_canon[a] == truth_canon[i]
                    and run_bricks[a].colour == truth_bricks[i].colour
                    and run_canon[b] == truth_canon[j]
                    and run_bricks[b].colour == truth_bricks[j].colour
                    and bool((np.abs(build_vec - truth_vec) <= 4.0 + 1e-9).all())
                    and _same_centred(a, i, rot_mat)
                    and _same_centred(b, j, rot_mat)
                ):
                    matched = True
                elif (
                    run_canon[b] == truth_canon[i]
                    and run_bricks[b].colour == truth_bricks[i].colour
                    and run_canon[a] == truth_canon[j]
                    and run_bricks[a].colour == truth_bricks[j].colour
                    and bool((np.abs(-build_vec - truth_vec) <= 4.0 + 1e-9).all())
                    and _same_centred(b, i, rot_mat)
                    and _same_centred(a, j, rot_mat)
                ):
                    matched = True
                if matched:
                    adj[tp_idx].append(rp_idx)
        best_right = max(best_right, _max_bipartite_match(adj))
    return {"right": best_right, "of": len(truth_pairs)}


def _read_run_summary(summary_path: str) -> dict[str, str | int | bool | None]:
    if not os.path.isfile(summary_path):
        return {
            "stop_reason": None,
            "steps_done": None,
            "resumes": None,
            "finished": None,
        }
    try:
        with open(summary_path, encoding="utf-8") as handle:
            text = handle.read().strip()
    except UnicodeDecodeError as exc:
        raise ValueError(f"{summary_path}: not UTF-8 text: {exc}") from exc
    if not text:
        raise ValueError(f"{summary_path}: expected a JSON object")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{summary_path}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{summary_path}: expected a JSON object")
    stop_reason = data.get("stop_reason")
    steps_done = data.get("steps_done")
    resumes = data.get("resumes")
    if not isinstance(stop_reason, str) or not stop_reason:
        raise ValueError(f"{summary_path}: 'stop_reason' must be a non-empty string")
    if isinstance(steps_done, bool) or not isinstance(steps_done, int) or steps_done < 0:
        raise ValueError(f"{summary_path}: 'steps_done' must be a non-negative integer")
    if isinstance(resumes, bool) or not isinstance(resumes, int) or resumes < 0:
        raise ValueError(f"{summary_path}: 'resumes' must be a non-negative integer")
    return {
        "stop_reason": stop_reason,
        "steps_done": steps_done,
        "resumes": resumes,
        "finished": stop_reason == "done",
    }


def score_build(model_dir: str | os.PathLike[str], run_dir: str | os.PathLike[str]) -> dict:
    """Score RUN/build.ldr against DIR/truth.ldr and write RUN/score.json."""
    truth_path = os.path.join(model_dir, "truth.ldr")
    build_path = os.path.join(run_dir, "build.ldr")
    attempts_path = os.path.join(run_dir, "attempts.json")
    truth_bricks = load_ldr(truth_path)
    run_bricks = load_ldr(build_path)
    truth_centres = [centre(brick) for brick in truth_bricks]
    run_centres = [centre(brick) for brick in run_bricks]
    truth_canon = [canonical(brick.part) for brick in truth_bricks]
    run_canon = [canonical(brick.part) for brick in run_bricks]
    turn, shift = _find_best_transform(
        truth_bricks,
        run_bricks,
        truth_centres,
        run_centres,
        truth_canon,
        run_canon,
    )
    by_tolerance: dict[str, dict[str, int]] = {}
    tol4_pairs: list[tuple[int, int]] = []
    for tol in TOLERANCES:
        res = score_run(truth_bricks, run_bricks, tolerance=tol, transform=(turn, shift))
        if tol == 4.0:
            tol4_pairs = res["pairs"]
        by_tolerance[str(int(tol))] = {
            "right": res["right"],
            "right_place": res["right_place"],
            "of": res["of"],
        }
    mistakes = _classify_mistakes(truth_bricks, run_bricks, tol4_pairs, turn, shift)
    run_summary = _read_run_summary(os.path.join(run_dir, "summary.json"))
    summary = {
        "of": len(truth_bricks),
        "placed": len(run_bricks),
        "turn": int(turn),
        "shift": [round(float(val), 3) + 0.0 for val in shift],
        "by_tolerance": by_tolerance,
        "joints": _score_joints(
            truth_bricks,
            run_bricks,
            truth_centres,
            run_centres,
            truth_canon,
            run_canon,
        ),
        "steps_before_first_mistake": _steps_before_first_mistake(truth_bricks, run_bricks),
        "steps_fully_right": _steps_fully_right(truth_bricks, run_bricks, tol4_pairs),
        "mistakes": mistakes,
        "corrections": _score_corrections(truth_bricks, run_bricks, attempts_path),
        **run_summary,
    }
    odd_truth = {
        j for j, brick in enumerate(truth_bricks) if not physics._is_upright_quarter_turn(brick.matrix)
    }
    if odd_truth:
        odd_right = sum(
            1
            for i, j in tol4_pairs
            if j in odd_truth and run_bricks[i].colour == truth_bricks[j].colour
        )
        summary["odd_angles"] = {"right": odd_right, "of": len(odd_truth)}
    out_path = os.path.join(run_dir, "score.json")
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            dir=run_dir,
            prefix=".score.",
            suffix=".tmp",
            encoding="utf-8",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            json.dump(summary, handle, indent=2)
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    return summary


def decompose(matrix: np.ndarray) -> tuple[float, float, float]:
    """Recover (yaw, pitch, roll) in degrees so ldraw.rot(yaw, pitch, roll) matches matrix."""
    sin_pitch = float(np.clip(-matrix[1, 2], -1.0, 1.0))
    pitch_rad = math.asin(sin_pitch)
    cos_pitch = math.cos(pitch_rad)
    if abs(cos_pitch) > 1e-6:
        yaw_rad = math.atan2(-float(matrix[0, 2]), float(matrix[2, 2]))
        roll_rad = math.atan2(-float(matrix[1, 0]), float(matrix[1, 1]))
    else:
        yaw_rad = math.atan2(float(matrix[2, 0]), float(matrix[0, 0]))
        roll_rad = 0.0
    yaw = round(math.degrees(yaw_rad) % 360.0, 6) + 0.0
    if yaw == 360.0:
        yaw = 0.0
    pitch = round(math.degrees(pitch_rad), 6) + 0.0
    roll = round(math.degrees(roll_rad), 6) + 0.0
    return yaw, pitch, roll


def _truth_stud_bounds(truth_bricks: list[Brick]) -> tuple[int, int, int, int]:
    world_chunks: list[np.ndarray] = []
    for brick in truth_bricks:
        pts = ldraw.contact_points(brick.part)
        if len(pts) > 0:
            world_chunks.append(pts @ brick.matrix.T + brick.origin)
    if not world_chunks:
        return 0, 0, 0, 0
    combined = np.concatenate(world_chunks, axis=0)
    lo = combined.min(axis=0)
    hi = combined.max(axis=0)
    min_x = math.floor(float(lo[0]) / 20.0)
    max_x = max(min_x, math.ceil(float(hi[0]) / 20.0) - 1)
    min_z = math.floor(float(lo[2]) / 20.0)
    max_z = max(min_z, math.ceil(float(hi[2]) / 20.0) - 1)
    return min_x, max_x, min_z, max_z


def _oracle_placement(brick: Brick) -> dict:
    x, y, z = ldraw.unplace(brick.part, brick.origin, brick.matrix)
    yaw, pitch, roll = decompose(brick.matrix)
    placement: dict[str, str | int | float] = {
        "brick": brick.part.removesuffix(".dat"),
        "colour": int(brick.colour),
        "x": round(float(x), 6) + 0.0,
        "y": round(float(y), 6) + 0.0,
        "z": round(float(z), 6) + 0.0,
        "yaw": yaw,
    }
    if abs(pitch) > 1e-6:
        placement["pitch"] = pitch
    if abs(roll) > 1e-6:
        placement["roll"] = roll
    return placement


def make_script(model_dir: str | os.PathLike[str], kind: str, seed: int = 0) -> dict:
    """Build an oracle or random placement script from DIR/truth.ldr."""
    if kind not in ("oracle", "random"):
        raise ValueError(f"Unknown script kind: {kind}")
    truth_path = os.path.join(model_dir, "truth.ldr")
    truth_bricks = load_ldr(truth_path)
    max_step = max((brick.step for brick in truth_bricks), default=0)
    by_step: dict[int, list[Brick]] = collections.defaultdict(list)
    for brick in truth_bricks:
        by_step[brick.step].append(brick)
    rng = random.Random(seed)
    bounds = _truth_stud_bounds(truth_bricks) if kind == "random" else (0, 0, 0, 0)
    min_x, max_x, min_z, max_z = bounds
    steps: list[list[dict]] = []
    for step in range(1, max_step + 1):
        step_placements: list[dict] = []
        for brick in by_step[step]:
            if kind == "oracle":
                step_placements.append(_oracle_placement(brick))
            else:
                step_placements.append({
                    "brick": brick.part.removesuffix(".dat"),
                    "colour": int(brick.colour),
                    "x": rng.randint(min_x, max_x),
                    "y": rng.randint(0, 20),
                    "z": rng.randint(min_z, max_z),
                    "yaw": rng.choice(QUARTER_TURNS),
                })
        steps.append(step_placements)
    return {"kind": kind, "steps": steps}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score an LDraw build or generate a mock script.")
    parser.add_argument("model_dir", help="Model directory containing truth.ldr.")
    parser.add_argument("run_dir", nargs="?", help="Run directory containing build.ldr.")
    parser.add_argument("--make-script", action="store_true", help="Generate a mock placement script.")
    parser.add_argument("--kind", type=str, default=None, help="Script kind: oracle or random.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for --kind random.")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path for --make-script.")
    return parser


def _run_make_script(args: argparse.Namespace) -> int:
    if args.kind not in ("oracle", "random"):
        print(f"error: unknown or missing --kind: {args.kind}", file=sys.stderr)
        return 2
    if not args.out:
        print("error: --out is required with --make-script", file=sys.stderr)
        return 2
    truth_path = os.path.join(args.model_dir, "truth.ldr")
    if not os.path.isfile(truth_path):
        print(f"error: missing truth.ldr in {args.model_dir}", file=sys.stderr)
        return 2
    script = make_script(args.model_dir, args.kind, args.seed)
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(script, handle, indent=2)
    return 0


def _run_score(args: argparse.Namespace) -> int:
    if not args.run_dir:
        print("error: RUN_FOLDER is required", file=sys.stderr)
        return 2
    truth_path = os.path.join(args.model_dir, "truth.ldr")
    build_path = os.path.join(args.run_dir, "build.ldr")
    if not os.path.isfile(truth_path):
        print(f"error: missing truth.ldr in {args.model_dir}", file=sys.stderr)
        return 2
    if not os.path.isfile(build_path):
        print(f"error: missing build.ldr in {args.run_dir}", file=sys.stderr)
        return 2
    summary = score_build(args.model_dir, args.run_dir)
    for tol in TOLERANCES:
        key = str(int(tol))
        counts = summary["by_tolerance"][key]
        print(f"tolerance {key}: right {counts['right']} of {counts['of']}, right place {counts['right_place']}")
    print(f"joints: right {summary['joints']['right']} of {summary['joints']['of']}")
    if "odd_angles" in summary:
        print(f"odd angles: right {summary['odd_angles']['right']} of {summary['odd_angles']['of']}")
    print(f"steps_before_first_mistake: {summary['steps_before_first_mistake']}")
    print(f"steps fully right: {summary['steps_fully_right']['right']} of {summary['steps_fully_right']['of']}")
    if summary["finished"] is False:
        print(f"UNFINISHED: stopped after {summary['steps_done']} steps ({summary['stop_reason']})")
    if summary["resumes"] is not None and summary["resumes"] > 0:
        print(f"resumed {summary['resumes']} time(s)")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for buildtest.score."""
    args = _build_parser().parse_args(argv)
    try:
        if args.make_script:
            return _run_make_script(args)
        return _run_score(args)
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError, ldraw.LibraryError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
