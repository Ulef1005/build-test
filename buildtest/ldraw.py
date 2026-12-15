"""LDraw library reading, geometry extraction, and placement math."""

import functools
import os
import pathlib
import re

import numpy as np

_TOP_STUD_RE = re.compile(r"stud(2|2a|a|p01|10|15|6|6a|13|17a?)?\.dat")
_EXCLUDED_STUD_RE = re.compile(r"stud[34]|stud1[268]|stu2[34]")
_MOVED_RE = re.compile(r"~Moved to (\S+)")
_COLOUR_RE = re.compile(r"0\s+!COLOUR\s+(.+?)\s+CODE\s+(-?\d+)\b")


class LibraryError(Exception):
    """Raised when the LDraw library is missing or invalid."""


def library_dir() -> str:
    """Return the LDraw library path from LDRAW_DIR."""
    path = os.environ.get("LDRAW_DIR", "")
    if not path:
        raise LibraryError("LDRAW_DIR environment variable is not set")
    if not os.path.isdir(path):
        raise LibraryError(f"LDRAW_DIR is not a directory: {path}")
    return path


def _normalize_name(name: str) -> str:
    norm = name.strip().lower().replace("\\", "/")
    if norm and not norm.endswith(".dat"):
        norm = norm + ".dat"
    return norm


def _find_part(lib_dir: str, norm_name: str) -> str | None:
    if not norm_name or "\x00" in norm_name:
        return None
    rel = pathlib.PurePosixPath(norm_name)
    if rel.is_absolute() or pathlib.Path(norm_name).is_absolute() or ".." in rel.parts:
        return None
    lib_root = pathlib.Path(lib_dir).resolve()
    for subdir in ("parts", "p"):
        candidate = pathlib.Path(lib_dir) / subdir / norm_name
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved.is_relative_to(lib_root) and resolved.is_file():
            return str(candidate)
    return None


def part_path(name: str) -> str | None:
    """Return the path to a part file in the library, or None if unknown."""
    lib_dir = library_dir()
    return _find_part(lib_dir, _normalize_name(name))


def has_shape(name: str) -> bool:
    """Return True if the part exists in the library and has geometry."""
    return len(contact_points(name)) > 0


def title(name: str) -> str:
    """Return the part's first-line title without '0 ', or '' when unknown."""
    path = part_path(name)
    if path is None:
        return ""
    with open(path, encoding="utf-8", errors="replace") as handle:
        first_line = handle.readline()
    stripped = first_line.strip()
    if stripped.startswith("0"):
        return stripped[1:].strip()
    return stripped


def moved_to(name: str) -> str:
    """Follow '~Moved to' redirects recursively and return the final part name."""
    current = _normalize_name(name)
    seen: set[str] = set()
    while current and current not in seen:
        seen.add(current)
        match = _MOVED_RE.match(title(current))
        if not match:
            return current
        current = _normalize_name(match.group(1))
    return current


@functools.lru_cache(maxsize=None)
def _read_colour_names(lib_dir: str) -> dict[int, str]:
    config_path = os.path.join(lib_dir, "LDConfig.ldr")
    if not os.path.isfile(config_path):
        raise LibraryError(f"LDConfig.ldr not found in {lib_dir}")
    colours: dict[int, str] = {}
    with open(config_path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped.startswith("0 !COLOUR"):
                continue
            match = _COLOUR_RE.match(stripped)
            if match:
                colours[int(match.group(2))] = match.group(1).strip()
    return colours


def colour_names() -> dict[int, str]:
    """Return a mapping of LDraw colour codes to colour names."""
    return dict(_read_colour_names(library_dir()))


def colour_name(code: int) -> str:
    """Return the colour name for an LDraw code, or '' when unknown."""
    return _read_colour_names(library_dir()).get(int(code), "")


def _is_stud_name(norm_name: str) -> bool:
    return norm_name.startswith("stud") or norm_name.startswith("stug")


def _parse_type1(tokens: list[str]) -> tuple[np.ndarray, np.ndarray, str]:
    values = [float(item) for item in tokens[2:14]]
    origin = np.array(values[:3], dtype=float)
    matrix = np.array(values[3:], dtype=float).reshape(3, 3)
    sub_name = _normalize_name(" ".join(tokens[14:]))
    return origin, matrix, sub_name


def _unique_rounded(chunks: list[np.ndarray]) -> np.ndarray:
    if not chunks:
        return np.zeros((0, 3), dtype=float)
    combined = np.concatenate(chunks, axis=0)
    rounded = np.round(combined, 1) + 0.0
    return np.unique(rounded, axis=0)


@functools.lru_cache(maxsize=None)
def _walk_points(lib_dir: str, norm_name: str, include_studs: bool) -> np.ndarray:
    path = _find_part(lib_dir, norm_name)
    if path is None:
        return np.zeros((0, 3), dtype=float)
    chunks: list[np.ndarray] = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            tokens = line.split()
            if not tokens:
                continue
            if tokens[0] == "1":
                origin, matrix, sub_name = _parse_type1(tokens)
                if not include_studs and _is_stud_name(sub_name):
                    continue
                sub_points = _walk_points(lib_dir, sub_name, include_studs)
                if len(sub_points):
                    chunks.append(sub_points @ matrix.T + origin)
            elif tokens[0] in ("3", "4"):
                count = int(tokens[0])
                coords = [float(item) for item in tokens[2 : 2 + 3 * count]]
                chunks.append(np.array(coords, dtype=float).reshape(-1, 3))
    return _unique_rounded(chunks)


def outline_points(name: str) -> np.ndarray:
    """Return unique rounded body vertices (excluding stud/stug sub-files)."""
    lib_dir = library_dir()
    return _walk_points(lib_dir, _normalize_name(name), False)


@functools.lru_cache(maxsize=None)
def _contact_points(lib_dir: str, norm_name: str) -> np.ndarray:
    outline = _walk_points(lib_dir, norm_name, False)
    path = _find_part(lib_dir, norm_name)
    if path is None or len(outline) == 0:
        return outline
    top_y = float(outline[:, 1].min())
    chunks: list[np.ndarray] = [outline]
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            tokens = line.split()
            if not tokens or tokens[0] != "1":
                continue
            origin, matrix, sub_name = _parse_type1(tokens)
            if not _is_stud_name(sub_name):
                continue
            if origin[1] > top_y + 0.5:
                sub_points = _walk_points(lib_dir, sub_name, True)
                if len(sub_points):
                    chunks.append(sub_points @ matrix.T + origin)
    return _unique_rounded(chunks)


def contact_points(name: str) -> np.ndarray:
    """Return outline points plus underside stud tubes."""
    lib_dir = library_dir()
    return _contact_points(lib_dir, _normalize_name(name))


@functools.lru_cache(maxsize=None)
def _studs(lib_dir: str, norm_name: str) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    path = _find_part(lib_dir, norm_name)
    if path is None:
        return ()
    found: list[tuple[np.ndarray, np.ndarray]] = []
    up_local = np.array([0.0, -1.0, 0.0], dtype=float)
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            tokens = line.split()
            if not tokens or tokens[0] != "1":
                continue
            origin, matrix, sub_name = _parse_type1(tokens)
            if _TOP_STUD_RE.fullmatch(sub_name):
                found.append((origin, matrix @ up_local))
            elif not _EXCLUDED_STUD_RE.match(sub_name):
                for sub_pos, sub_up in _studs(lib_dir, sub_name):
                    found.append((origin + matrix @ sub_pos, matrix @ sub_up))
    return tuple(found)


def studs(name: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return (position, up) pairs for all top studs of the part."""
    lib_dir = library_dir()
    return list(_studs(lib_dir, _normalize_name(name)))


def Ry(deg: float) -> np.ndarray:
    """Yaw rotation matrix about y (+x turns towards +z)."""
    rad = np.radians(deg)
    cos_a = float(np.cos(rad))
    sin_a = float(np.sin(rad))
    return np.array([[cos_a, 0.0, -sin_a], [0.0, 1.0, 0.0], [sin_a, 0.0, cos_a]], dtype=float)


def Rx(deg: float) -> np.ndarray:
    """Pitch rotation matrix about x (+z side goes up)."""
    rad = np.radians(deg)
    cos_a = float(np.cos(rad))
    sin_a = float(np.sin(rad))
    return np.array([[1.0, 0.0, 0.0], [0.0, cos_a, -sin_a], [0.0, sin_a, cos_a]], dtype=float)


def Rz(deg: float) -> np.ndarray:
    """Roll rotation matrix about z (+x side goes up)."""
    rad = np.radians(deg)
    cos_a = float(np.cos(rad))
    sin_a = float(np.sin(rad))
    return np.array([[cos_a, sin_a, 0.0], [-sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def rot(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """Combine yaw, pitch, and roll rotation matrices."""
    return Ry(yaw) @ Rx(pitch) @ Rz(roll)


def place(
    name: str,
    x: float,
    y: float,
    z: float,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert stud/plate placement to LDraw (origin, matrix)."""
    pts = contact_points(name)
    if len(pts) == 0:
        raise LibraryError(f"Part has no shape: {name}")
    matrix = rot(yaw, pitch, roll)
    turned = pts @ matrix.T
    lo = turned.min(axis=0)
    hi = turned.max(axis=0)
    origin = np.array([20.0 * x - lo[0], -8.0 * y - hi[1], 20.0 * z - lo[2]], dtype=float)
    return origin, matrix


def place_centre(
    name: str,
    x: float,
    y: float,
    z: float,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a body-centre placement (studs, plates) to LDraw (origin, matrix)."""
    pts = contact_points(name)
    if len(pts) == 0:
        raise LibraryError(f"Part has no shape: {name}")
    matrix = rot(yaw, pitch, roll)
    c0 = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
    world = np.array([20.0 * x, -8.0 * y, 20.0 * z], dtype=float)
    return world - matrix @ c0, matrix


def unplace(name: str, origin: np.ndarray, matrix: np.ndarray) -> tuple[float, float, float]:
    """Convert LDraw (origin, matrix) back to (x, y, z) in studs and plates."""
    pts = contact_points(name)
    if len(pts) == 0:
        raise LibraryError(f"Part has no shape: {name}")
    world = pts @ matrix.T + origin
    lo = world.min(axis=0)
    hi = world.max(axis=0)
    return float(lo[0] / 20.0), float(-hi[1] / 8.0), float(lo[2] / 20.0)


def size_studs_plates(name: str) -> tuple[float, float, float]:
    """Return (width_studs, depth_studs, height_plates) from contact_points extent."""
    pts = contact_points(name)
    if len(pts) == 0:
        return 0.0, 0.0, 0.0
    extent = pts.max(axis=0) - pts.min(axis=0)
    width_studs = round(float(extent[0]) / 20.0, 2)
    depth_studs = round(float(extent[2]) / 20.0, 2)
    height_plates = round(float(extent[1]) / 8.0, 2)
    return width_studs, depth_studs, height_plates
