"""Physics checks for overlap and stud/hinge connectivity."""

import collections
import re

import numpy as np

from buildtest import ldraw

BOX = re.compile(r"^(Brick|Plate|Tile)\s+\d+ x\s+\d+( without.*| with Groove)?$")
HINGE = re.compile(r"Shutter|Window|Door|Hinge|Clip|Pin", re.IGNORECASE)
Placed = collections.namedtuple("Placed", "part colour origin matrix step label")


def world_points(placed: Placed, points_function) -> np.ndarray:
    """Return local points of placed transformed to world coordinates."""
    pts = points_function(placed.part)
    if len(pts) == 0:
        return pts
    return pts @ placed.matrix.T + placed.origin


def _box_bounds(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if len(points) == 0:
        return None
    return points.min(axis=0), points.max(axis=0)


def _is_upright_quarter_turn(matrix: np.ndarray) -> bool:
    """Return True when matrix has pitch=0, roll=0, and yaw a multiple of 90 degrees."""
    if matrix.shape != (3, 3):
        return False
    if not np.allclose(matrix[1], [0.0, 1.0, 0.0], atol=1e-3):
        return False
    if not np.allclose(matrix[:, 1], [0.0, 1.0, 0.0], atol=1e-3):
        return False
    return bool(np.allclose(matrix, np.round(matrix), atol=1e-3))


def _overlap_boxes(placed_list: list[Placed]) -> list[tuple[np.ndarray, np.ndarray] | None]:
    boxes: list[tuple[np.ndarray, np.ndarray] | None] = []
    for item in placed_list:
        if BOX.match(ldraw.title(item.part)) and _is_upright_quarter_turn(item.matrix):
            boxes.append(_box_bounds(world_points(item, ldraw.outline_points)))
        else:
            boxes.append(None)
    return boxes


def _overlap_complaints(placed_list: list[Placed]) -> list[str]:
    messages: list[str] = []
    boxes = _overlap_boxes(placed_list)
    count = len(placed_list)
    for i in range(count):
        if boxes[i] is None:
            continue
        lo_i, hi_i = boxes[i]
        for j in range(i + 1, count):
            if boxes[j] is None:
                continue
            lo_j, hi_j = boxes[j]
            overlap = np.minimum(hi_i, hi_j) - np.maximum(lo_i, lo_j)
            if (overlap > 1.5).all():
                msg = (
                    f"{placed_list[i].label} and {placed_list[j].label} "
                    f"occupy the same space (overlap {overlap[0] / 20:.1f} x "
                    f"{overlap[2] / 20:.1f} studs, {overlap[1] / 8:.1f} plates high)."
                )
                messages.append(msg)
    return messages


def _add_stud_edges(
    placed_list: list[Placed],
    local_boxes: list[tuple[np.ndarray, np.ndarray] | None],
    graph: dict[int, set[int]],
) -> None:
    count = len(placed_list)
    for i, item_i in enumerate(placed_list):
        for pos, up in ldraw.studs(item_i.part):
            world_pos = item_i.origin + item_i.matrix @ pos
            world_up = item_i.matrix @ up
            probe = world_pos + 2.5 * world_up
            for j in range(count):
                if j == i or local_boxes[j] is None:
                    continue
                item_j = placed_list[j]
                lo_j, hi_j = local_boxes[j]
                local_probe = item_j.matrix.T @ (probe - item_j.origin)
                if (local_probe > lo_j + 0.5).all() and (local_probe < hi_j - 0.5).all():
                    graph[i].add(j)
                    graph[j].add(i)


def _add_hinge_edges(
    placed_list: list[Placed],
    world_boxes: list[tuple[np.ndarray, np.ndarray] | None],
    graph: dict[int, set[int]],
) -> None:
    count = len(placed_list)
    for i, item_i in enumerate(placed_list):
        if world_boxes[i] is None:
            continue
        if not HINGE.search(ldraw.title(item_i.part)):
            continue
        lo_i, hi_i = world_boxes[i]
        for j in range(count):
            if j == i or world_boxes[j] is None:
                continue
            lo_j, hi_j = world_boxes[j]
            if (lo_i <= hi_j + 1.0).all() and (lo_j - 1.0 <= hi_i).all():
                graph[i].add(j)
                graph[j].add(i)


def _connected_groups(count: int, graph: dict[int, set[int]]) -> list[set[int]]:
    visited: set[int] = set()
    groups: list[set[int]] = []
    for start in range(count):
        if start in visited:
            continue
        group: set[int] = set()
        stack = [start]
        visited.add(start)
        while stack:
            node = stack.pop()
            group.add(node)
            for neighbor in graph[node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)
        groups.append(group)
    groups.sort(key=len, reverse=True)
    return groups


def _held_complaints(placed_list: list[Placed]) -> list[str]:
    count = len(placed_list)
    if count <= 1:
        return []
    local_boxes = [_box_bounds(ldraw.contact_points(item.part)) for item in placed_list]
    world_boxes = [_box_bounds(world_points(item, ldraw.contact_points)) for item in placed_list]
    graph: dict[int, set[int]] = collections.defaultdict(set)
    _add_stud_edges(placed_list, local_boxes, graph)
    _add_hinge_edges(placed_list, world_boxes, graph)
    groups = _connected_groups(count, graph)
    messages: list[str] = []
    prefix = "Not held by any stud of the rest (fine only for clips, pins, axles, hinges): "
    for group in groups[1:]:
        labels = ", ".join(placed_list[idx].label for idx in sorted(group, reverse=True)[:6])
        messages.append(prefix + labels)
    return messages


def complaints(placed_list: list[Placed]) -> list[str]:
    """Check placed parts for box overlaps and disconnected floating groups."""
    if not placed_list:
        return []
    return _overlap_complaints(placed_list) + _held_complaints(placed_list)


def check_build(steps: list[list[Placed]]) -> list[str]:
    """Run complaints cumulatively after each step and prefix with Step k+1."""
    all_complaints: list[str] = []
    built: list[Placed] = []
    for step_index, step_parts in enumerate(steps, start=1):
        built.extend(step_parts)
        for message in complaints(built):
            all_complaints.append(f"Step {step_index}: {message}")
    return all_complaints
