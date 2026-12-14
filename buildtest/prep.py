"""Prepare a Studio .io model into truth.ldr and task.json."""

import argparse
import collections
import contextlib
import json
import os
import re
import shutil
import sys
import uuid
import zipfile

import numpy as np
from PIL import Image

from buildtest import ldraw
from buildtest import physics
from buildtest import render

PICTURE_SIZE = (800, 600)
TILE_PIXELS = 128
# Drawn larger, then reduced, so the one-pixel edge lines of many studs do not cover the brick's colour.
TILE_OVERSAMPLE = 2
VISIBILITY_MIN_PIXELS = 100
# Minimum per-channel RGB difference (0..255) for a pixel to count as visible.
VISIBILITY_PIXEL_THRESHOLD = 16
VISIBILITY_ALT_COLOUR = "9998"
VISIBILITY_ALT_COLOUR_LINE = "0 !COLOUR Test_Green CODE 9998 VALUE #00FF00 EDGE #333333"
MAX_STEP_NEW_BRICKS = 15
_STEP_PNG_RE = re.compile(r"^\d{3,}\.png$")

_RawBrick = tuple[str, int, np.ndarray, np.ndarray]


class PrepError(Exception):
    """Raised when an input .io file cannot be read or parsed."""


def _norm_submodel(name: str) -> str:
    norm = name.strip().lower().replace("\\", "/")
    if norm.endswith(".dat") or norm.endswith(".ldr"):
        norm = norm[:-4]
    return norm


def _part_id(part: str) -> str:
    if part.endswith(".dat"):
        return part[:-4]
    return part


def parse_io(path: str | os.PathLike[str]) -> dict[str, list[str]]:
    """Read model.ldr from a .io zip and return sections keyed by sub-model name."""
    if not os.path.isfile(path):
        raise PrepError(f"file not found: {path}")
    try:
        with zipfile.ZipFile(path, "r") as archive:
            if "model.ldr" not in archive.namelist():
                raise PrepError(f"model.ldr not found in {path}")
            raw_bytes = archive.read("model.ldr")
    except zipfile.BadZipFile as exc:
        raise PrepError(f"not a zip file: {path}") from exc
    except OSError as exc:
        raise PrepError(f"cannot read {path}: {exc}") from exc

    text = raw_bytes.decode("utf-8", errors="replace").lstrip("\ufeff")
    sections: dict[str, list[str]] = {"": []}
    current = ""
    for line in text.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) >= 3 and parts[0] == "0" and parts[1].upper() == "FILE":
            current = _norm_submodel(parts[2])
            sections.setdefault(current, [])
        else:
            sections[current].append(line)
    return sections


def _has_type1(lines: list[str]) -> bool:
    for line in lines:
        tokens = line.strip().split()
        if tokens and tokens[0] == "1" and len(tokens) >= 15:
            return True
    return False


def _main_section(sections: dict[str, list[str]]) -> str:
    if _has_type1(sections.get("", [])):
        return ""
    for key in sections:
        if key:
            return key
    return ""


def _split_steps(lines: list[str]) -> list[list[str]]:
    steps: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        tokens = stripped.split()
        if tokens[0] == "0" and len(tokens) >= 2 and tokens[1].upper() == "STEP":
            steps.append(current)
            current = []
        elif tokens[0] == "1" and len(tokens) >= 15:
            current.append(stripped)
    if current:
        steps.append(current)
    return steps


def _parse_type1_line(line: str) -> tuple[int, np.ndarray, np.ndarray, str]:
    tokens = line.split(None, 14)
    try:
        colour = int(tokens[1])
        values = [float(item) for item in tokens[2:14]]
    except ValueError as exc:
        raise PrepError(f"invalid type-1 line: {line}") from exc
    origin = np.array(values[:3], dtype=float)
    matrix = np.array(values[3:], dtype=float).reshape(3, 3)
    name = tokens[14].strip()
    return colour, origin, matrix, name


def _flatten_section(
    section_name: str,
    sections: dict[str, list[str]],
    drop_set: set[str],
    parent_origin: np.ndarray,
    parent_matrix: np.ndarray,
    parent_colour: int,
    active: set[str],
) -> list[list[_RawBrick]]:
    if section_name in active:
        raise PrepError(f"cyclic sub-model reference: {section_name}")
    active.add(section_name)
    emitted_steps: list[list[_RawBrick]] = []
    for raw_step in _split_steps(sections[section_name]):
        own_bricks: list[_RawBrick] = []
        for line in raw_step:
            colour, origin, matrix, raw_name = _parse_type1_line(line)
            world_origin = parent_origin + parent_matrix @ origin
            world_matrix = parent_matrix @ matrix
            effective_colour = parent_colour if colour == 16 and parent_colour != 16 else colour
            sub_key = _norm_submodel(raw_name)
            if sub_key in sections:
                if sub_key in drop_set:
                    continue
                sub_steps = _flatten_section(
                    sub_key,
                    sections,
                    drop_set,
                    world_origin,
                    world_matrix,
                    effective_colour,
                    active,
                )
                emitted_steps.extend(sub_steps)
                continue
            if sub_key in drop_set:
                continue
            part = ldraw.moved_to(raw_name)
            if _norm_submodel(part) in drop_set:
                continue
            own_bricks.append((part, effective_colour, world_origin, world_matrix))
        if own_bricks:
            emitted_steps.append(own_bricks)
    active.remove(section_name)
    return emitted_steps


def _find_missing_parts(raw_steps: list[list[_RawBrick]]) -> list[str]:
    missing: list[str] = []
    seen: set[str] = set()
    for step in raw_steps:
        for part, _, _, _ in step:
            if part in seen:
                continue
            seen.add(part)
            if not ldraw.has_shape(part):
                missing.append(part)
    return missing


def _build_placed_steps(raw_steps: list[list[_RawBrick]]) -> list[list[physics.Placed]]:
    placed_steps: list[list[physics.Placed]] = []
    brick_index = 1
    for step_number, raw_step in enumerate(raw_steps, start=1):
        step_placed: list[physics.Placed] = []
        for part, colour, origin, matrix in raw_step:
            label = f"{_part_id(part)} #{brick_index}"
            brick_index += 1
            step_placed.append(
                physics.Placed(
                    part=part,
                    colour=colour,
                    origin=origin,
                    matrix=matrix,
                    step=step_number,
                    label=label,
                )
            )
        placed_steps.append(step_placed)
    return placed_steps


def _format_num(value: float) -> str:
    rounded = round(float(value), 4)
    if rounded == 0.0:
        rounded = 0.0
    return f"{rounded:.4f}"


def _placed_line(item: physics.Placed, colour: int | str) -> str:
    coords = [_format_num(v) for v in item.origin]
    mat_vals = [_format_num(v) for v in item.matrix.reshape(-1)]
    numbers = " ".join(coords + mat_vals)
    return f"1 {colour} {numbers} {item.part}"


def _write_truth(path: str, name: str, placed_steps: list[list[physics.Placed]]) -> None:
    lines = [f"0 {name}"]
    for step in placed_steps:
        for item in step:
            lines.append(_placed_line(item, item.colour))
        lines.append("0 STEP")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def _clean_title(part: str) -> str:
    return " ".join(ldraw.title(part).split())


def _build_task(name: str, placed_steps: list[list[physics.Placed]]) -> dict:
    counts: collections.Counter[tuple[str, int]] = collections.Counter()
    for step in placed_steps:
        for item in step:
            counts[(item.part, item.colour)] += 1

    bricks = []
    for part, colour in sorted(counts, key=lambda key: (_part_id(key[0]), key[1])):
        width, depth, height = ldraw.size_studs_plates(part)
        bricks.append(
            {
                "part": _part_id(part),
                "colour": int(colour),
                "colour_name": ldraw.colour_name(colour),
                "title": _clean_title(part),
                "size": {
                    "studs": [width, depth],
                    "plates": height,
                },
                "quantity": counts[(part, colour)],
            }
        )
    return {
        "name": name,
        "steps": len(placed_steps),
        "bricks": bricks,
    }


def _truth_points(placed_steps: list[list[physics.Placed]]) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for step in placed_steps:
        for item in step:
            points = physics.world_points(item, ldraw.outline_points)
            if len(points) == 0:
                points = physics.world_points(item, ldraw.contact_points)
            if len(points) == 0:
                points = np.asarray(item.origin, dtype=float).reshape(1, 3)
            chunks.append(points)
    if not chunks:
        return np.zeros((1, 3), dtype=float)
    return np.vstack(chunks)


def _write_pictures(
    out_dir: str,
    placed_steps: list[list[physics.Placed]],
    renderer: render.Renderer,
    view: render.View,
) -> list[Image.Image]:
    steps_dir = os.path.join(out_dir, "steps")
    os.makedirs(steps_dir, exist_ok=True)
    tile_view = render.View(az=view.az, el=view.el)
    tile_size = (TILE_PIXELS * TILE_OVERSAMPLE, TILE_PIXELS * TILE_OVERSAMPLE)
    step_builds: list[Image.Image] = []
    for number, step in enumerate(placed_steps, start=1):
        build = renderer.render_image(render.step_ldr_text(placed_steps, number), view, PICTURE_SIZE)
        step_builds.append(build)
        tiles = []
        for part, colour, count in render.new_parts(step):
            text = render.single_brick_ldr_text(part, colour)
            tiles.append((renderer.render_image(text, tile_view, tile_size), count, _part_id(part)))
        picture = render.compose_step_picture(build, tiles, tile_size=TILE_PIXELS)
        picture.save(os.path.join(steps_dir, f"{number:03d}.png"))
    return step_builds


def _step_ldr_with_alt_brick(
    placed_steps: list[list[physics.Placed]],
    step_number: int,
    target_index: int,
) -> str:
    lines = [
        f"0 build after step {step_number}",
        render.HIGHLIGHT_COLOUR_LINE,
        VISIBILITY_ALT_COLOUR_LINE,
    ]
    for index, step in enumerate(placed_steps[:step_number], start=1):
        for brick_pos, item in enumerate(step):
            if index == step_number:
                colour: int | str = VISIBILITY_ALT_COLOUR if brick_pos == target_index else render.HIGHLIGHT_COLOUR
            else:
                colour = item.colour
            lines.append(_placed_line(item, colour))
    return "\n".join(lines) + "\n"


def _count_diff_pixels(first: Image.Image, second: Image.Image) -> int:
    arr_a = np.asarray(first.convert("RGB"), dtype=np.int16)
    arr_b = np.asarray(second.convert("RGB"), dtype=np.int16)
    diff = np.max(np.abs(arr_a - arr_b), axis=2)
    return int(np.count_nonzero(diff >= VISIBILITY_PIXEL_THRESHOLD))


def _check_visibility(
    placed_steps: list[list[physics.Placed]],
    renderer: render.Renderer,
    view: render.View,
    step_builds: list[Image.Image],
) -> list[str]:
    """Return complaints for new bricks showing fewer than VISIBILITY_MIN_PIXELS across front and back views."""
    complaints: list[str] = []
    for step_number, (step, base_img) in enumerate(zip(placed_steps, step_builds), start=1):
        for brick_pos, item in enumerate(step):
            alt_text = _step_ldr_with_alt_brick(placed_steps, step_number, brick_pos)
            alt_img = renderer.render_image(alt_text, view, PICTURE_SIZE)
            if _count_diff_pixels(base_img, alt_img) < VISIBILITY_MIN_PIXELS:
                complaints.append(f"Step {item.step}: {item.label} cannot be seen")
    return complaints


def _swap_output(tmp_dir: str, out_dir: str, has_pictures: bool) -> None:
    """Swap staged files from tmp_dir into out_dir, moving old files aside first."""
    old_dir = os.path.join(tmp_dir, ".old")
    os.makedirs(old_dir, exist_ok=True)
    moved: list[tuple[str, str]] = []
    try:
        for name in ("truth.ldr", "task.json"):
            dst = os.path.join(out_dir, name)
            if os.path.exists(dst):
                bak = os.path.join(old_dir, name)
                os.replace(dst, bak)
                moved.append((bak, dst))
            os.replace(os.path.join(tmp_dir, name), dst)

        out_steps = os.path.join(out_dir, "steps")
        if has_pictures:
            bak_steps = ""
            if os.path.isdir(out_steps):
                bak_steps = os.path.join(old_dir, "steps")
                os.replace(out_steps, bak_steps)
                moved.append((bak_steps, out_steps))
            os.replace(os.path.join(tmp_dir, "steps"), out_steps)
            if bak_steps:
                for entry in os.listdir(bak_steps):
                    if not _STEP_PNG_RE.match(entry):
                        os.replace(os.path.join(bak_steps, entry), os.path.join(out_steps, entry))
        elif os.path.isdir(out_steps):
            bak_steps = os.path.join(old_dir, "steps")
            os.makedirs(bak_steps, exist_ok=True)
            for entry in os.listdir(out_steps):
                if _STEP_PNG_RE.match(entry):
                    src = os.path.join(out_steps, entry)
                    if os.path.isfile(src):
                        bak = os.path.join(bak_steps, entry)
                        os.replace(src, bak)
                        moved.append((bak, src))
            if not os.listdir(out_steps):
                os.rmdir(out_steps)
    except BaseException:
        for bak, dst in reversed(moved):
            if os.path.exists(bak):
                try:
                    if os.path.isdir(dst) and os.path.isdir(bak):
                        shutil.rmtree(dst, ignore_errors=True)
                    os.replace(bak, dst)
                except OSError:
                    pass
        raise


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare an .io file for buildtest.")
    parser.add_argument("io_file", help="Path to the Studio .io file.")
    parser.add_argument("--name", required=True, help="Model name.")
    parser.add_argument("--drop", action="append", default=[], help="Sub-model or part to drop.")
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--check", action="store_true", help="Run physics check.")
    parser.add_argument("--no-pictures", action="store_true", help="Do not write steps/*.png.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for buildtest.prep."""
    args = _parse_args(argv)
    try:
        sections = parse_io(args.io_file)
        drop_set = {_norm_submodel(item) for item in args.drop}
        raw_steps = _flatten_section(
            _main_section(sections),
            sections,
            drop_set,
            np.zeros(3, dtype=float),
            np.eye(3, dtype=float),
            16,
            set(),
        )
        missing = _find_missing_parts(raw_steps)
        if missing:
            for part in missing:
                print(f"no shape in the library for part {_part_id(part)}", file=sys.stderr)
            return 2
        placed_steps = _build_placed_steps(raw_steps)
        task = _build_task(args.name, placed_steps)
    except (PrepError, ldraw.LibraryError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    tmp_dir = ""
    step_builds: list[Image.Image] = []
    view: render.View | None = None
    with contextlib.ExitStack() as stack:
        renderer: render.Renderer | None = None
        try:
            os.makedirs(args.out, exist_ok=True)
            tmp_dir = os.path.join(args.out, f".prep-tmp-{uuid.uuid4().hex}")
            os.makedirs(tmp_dir, exist_ok=True)
            _write_truth(os.path.join(tmp_dir, "truth.ldr"), args.name, placed_steps)
            with open(os.path.join(tmp_dir, "task.json"), "w", encoding="utf-8") as handle:
                handle.write(json.dumps(task, indent=2) + "\n")
            if not args.no_pictures:
                renderer = stack.enter_context(render.Renderer())
                view = render.fit_view(_truth_points(placed_steps), PICTURE_SIZE)
                step_builds = _write_pictures(tmp_dir, placed_steps, renderer, view)
            _swap_output(tmp_dir, args.out, has_pictures=not args.no_pictures)
        except (render.RenderError, OSError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        finally:
            if tmp_dir and os.path.exists(tmp_dir):
                shutil.rmtree(tmp_dir, ignore_errors=True)

        total_bricks = sum(len(step) for step in placed_steps)
        quantity_sum = sum(item["quantity"] for item in task["bricks"])
        print(
            f"wrote {args.out}: {total_bricks} bricks in {len(placed_steps)} steps "
            f"(quantity sum {quantity_sum})"
        )
        for step_number, step in enumerate(placed_steps, start=1):
            if len(step) > MAX_STEP_NEW_BRICKS:
                print(
                    f"warning: step {step_number} adds {len(step)} new bricks (more than {MAX_STEP_NEW_BRICKS})",
                    file=sys.stderr,
                )
        if args.check:
            complaints = list(physics.check_build(placed_steps))
            if args.no_pictures:
                print("visibility check skipped")
            else:
                assert renderer is not None and view is not None
                try:
                    complaints.extend(_check_visibility(placed_steps, renderer, view, step_builds))
                except render.RenderError as exc:
                    print(str(exc), file=sys.stderr)
                    return 2
            for line in complaints:
                print(line)
            if complaints:
                print(f"check: {len(complaints)} complaints")
                return 1
            print("check: no complaint")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
