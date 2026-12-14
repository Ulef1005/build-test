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


def canonical(part: str) -> str:
    """Return the canonical part name after following '~Moved to' redirects."""
    return ldraw.moved_to(part)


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


def _same_body(
    part_a: str,
    origin_a: np.ndarray,
    matrix_a: np.ndarray,
    part_b: str,
    origin_b: np.ndarray,
    matrix_b: np.ndarray,
    tolerance: float,
) -> bool:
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


def _classify_mistakes(
    truth_bricks: list[Brick],
    run_bricks: list[Brick],
    pairs_tol4: list[tuple[int, int]],
    turn: int,
    shift: np.ndarray,
) -> list[dict]:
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
    for j, truth_brick in enumerate(truth_bricks):
        if j not in used_truth:
            mistakes.append(_mistake_entry("missing", truth_brick.step, truth_brick.part, truth_brick.colour))
    return mistakes


def _steps_before_first_mistake(truth_bricks: list[Brick], mistakes: list[dict]) -> int:
    max_step = max((brick.step for brick in truth_bricks), default=0)
    bad_steps = {item["step"] for item in mistakes}
    completed = 0
    for step in range(1, max_step + 1):
        if step in bad_steps:
            break
        completed = step
    return completed


def _placement_to_bricks(placements: list[dict], step: int) -> tuple[list[Brick], int]:
    bricks: list[Brick] = []
    invalid_count = 0
    for item in placements:
        try:
            part_name = str(item["brick"])
            colour = int(item["colour"])
            origin, matrix = ldraw.place(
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
    step_truth: list[Brick],
    placements: list[dict],
    step: int,
    transform: tuple[int, np.ndarray],
) -> int:
    attempt_bricks, invalid_count = _placement_to_bricks(placements, step)
    result = score_run(step_truth, attempt_bricks, tolerance=4.0, transform=transform)
    right_count = result["right"]
    return (len(step_truth) - right_count) + (len(attempt_bricks) - right_count) + invalid_count


def _score_corrections(
    truth_bricks: list[Brick],
    built_steps: set[int],
    attempts_path: str,
    transform: tuple[int, np.ndarray],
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
        step_truth = [brick for brick in truth_bricks if brick.step == step_num]
        first_errors = _attempt_errors(step_truth, entries[0]["placements"], step_num, transform)
        last_errors = _attempt_errors(step_truth, entries[-1]["placements"], step_num, transform)
        counts["tried"] += 1
        if last_errors < first_errors:
            counts["fixed"] += 1
        elif last_errors > first_errors:
            counts["made_worse"] += 1
        else:
            counts["no_change"] += 1
    return counts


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
    built_steps = {brick.step for brick in run_bricks}
    summary = {
        "of": len(truth_bricks),
        "placed": len(run_bricks),
        "turn": int(turn),
        "shift": [round(float(val), 3) + 0.0 for val in shift],
        "by_tolerance": by_tolerance,
        "steps_before_first_mistake": _steps_before_first_mistake(truth_bricks, mistakes),
        "mistakes": mistakes,
        "corrections": _score_corrections(truth_bricks, built_steps, attempts_path, (turn, shift)),
    }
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
    print(f"steps_before_first_mistake: {summary['steps_before_first_mistake']}")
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
