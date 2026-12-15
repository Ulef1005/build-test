"""Turn an instruction booklet PDF and a prepared build into what a model is shown."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
from typing import Any, Callable

from PIL import Image

from buildtest import build

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class BookletError(Exception):
    """Raised when a booklet cannot be made or read."""


def _default_render_page(pdf_path: Any, page: int, dpi: int) -> Image.Image:
    """Render one 1-based PDF page with pdftoppm."""
    with tempfile.TemporaryDirectory() as tmp:
        prefix = pathlib.Path(tmp) / "page"
        try:
            subprocess.run(
                ["pdftoppm", "-r", str(dpi), "-f", str(page), "-l", str(page), "-png", str(pdf_path), str(prefix)],
                check=True,
                capture_output=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise BookletError(f"cannot render page {page}: {exc}") from exc
        files = sorted(pathlib.Path(tmp).glob("page*.png"))
        if len(files) != 1:
            raise BookletError(f"page {page} did not render to exactly one picture")
        with Image.open(files[0]) as img:
            return img.convert("RGB")


def _is_page(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _read_page_map(path: pathlib.Path, expected_steps: int) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BookletError(f"cannot read page map {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
        raise BookletError(f"invalid page map {path}")
    steps = data["steps"]
    for entry in steps:
        if not (
            isinstance(entry, list)
            and len(entry) == 2
            and isinstance(entry[0], str)
            and _is_page(entry[1])
        ):
            raise BookletError(f"invalid step entry in page map: {entry!r}")
    if len(steps) != expected_steps:
        raise BookletError(f"page map has {len(steps)} steps, the model has {expected_steps}")
    if not _is_page(data.get("cover_page")):
        raise BookletError("cover_page must be a positive integer")
    if "parts_page" in data and not _is_page(data["parts_page"]):
        raise BookletError("parts_page must be a positive integer")
    return data


def _join_side_by_side(left: Image.Image, right: Image.Image | None) -> Image.Image:
    if right is None:
        return left.convert("RGB")
    height = max(left.height, right.height)
    canvas = Image.new("RGB", (left.width + right.width, height), (255, 255, 255))
    canvas.paste(left.convert("RGB"), (0, 0))
    canvas.paste(right.convert("RGB"), (left.width, 0))
    return canvas


def make_booklet(
    pdf_path: str | pathlib.Path,
    model_dir: str | pathlib.Path,
    page_map_path: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    dpi: int = 110,
    render_page: Callable[[Any, int, int], Image.Image] | None = None,
) -> dict[str, Any]:
    """Render the booklet pages into out_dir and return the booklet.json content."""
    out_path = pathlib.Path(out_dir).resolve()
    if is_inside_repo(out_path):
        raise BookletError(f"booklet folder {out_path} is inside the repository; keep booklets outside it")
    if out_path.exists() and any(out_path.iterdir()):
        raise BookletError(f"booklet folder {out_path} is not empty")
    if isinstance(dpi, bool) or not isinstance(dpi, int) or not 30 <= dpi <= 600:
        raise BookletError(f"dpi must be a whole number from 30 to 600, not {dpi!r}")
    try:
        task = build._load_task(pathlib.Path(model_dir))
    except build.BuildError as exc:
        raise BookletError(str(exc)) from exc
    page_map = _read_page_map(pathlib.Path(page_map_path), int(task["steps"]))
    renderer = render_page if render_page is not None else _default_render_page
    try:
        pdf_bytes = pathlib.Path(pdf_path).read_bytes()
    except OSError as exc:
        raise BookletError(f"cannot read {pdf_path}: {exc}") from exc

    out_path.mkdir(parents=True, exist_ok=True)
    renderer(pdf_path, page_map["cover_page"], dpi).convert("RGB").save(out_path / "cover.png")

    step_pages = [entry[1] for entry in page_map["steps"]]
    if not step_pages:
        raise BookletError("the page map has no steps")
    first, last = min(step_pages), max(step_pages)
    pages = list(range(first, last + 1))
    images: list[dict[str, Any]] = []
    for i in range(0, len(pages), 2):
        left_page = pages[i]
        right_page = pages[i + 1] if i + 1 < len(pages) else None
        left_img = renderer(pdf_path, left_page, dpi)
        right_img = renderer(pdf_path, right_page, dpi) if right_page is not None else None
        joined = _join_side_by_side(left_img, right_img)
        if right_page is None:
            name = f"pages-{left_page:03d}.png"
            listed = [left_page]
        else:
            name = f"pages-{left_page:03d}-{right_page:03d}.png"
            listed = [left_page, right_page]
        joined.save(out_path / name)
        images.append({"file": name, "pages": listed})

    box = build._box_remaining_list(task["bricks"], {})
    (out_path / "parts.json").write_text(json.dumps(box, indent=2) + "\n", encoding="utf-8")

    booklet = {
        "version": 1,
        "cover": "cover.png",
        "images": images,
        "steps": [
            {"step": idx, "label": entry[0], "page": entry[1]}
            for idx, entry in enumerate(page_map["steps"], start=1)
        ],
        "pdf_sha256": hashlib.sha256(pdf_bytes).hexdigest(),
        "dpi": dpi,
    }
    (out_path / "booklet.json").write_text(json.dumps(booklet, indent=2) + "\n", encoding="utf-8")
    return booklet


def is_inside_repo(path: str | pathlib.Path) -> bool:
    """True when path resolves to the repository or a folder in it."""
    resolved = pathlib.Path(path).resolve()
    return resolved == REPO_ROOT or REPO_ROOT in resolved.parents


def _plain_name(name: Any) -> bool:
    return isinstance(name, str) and bool(name) and "/" not in name and "\\" not in name and name not in (".", "..")


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def load_booklet(booklet_dir: str | pathlib.Path) -> dict[str, Any]:
    """Read booklet.json and check that every listed picture exists."""
    base = pathlib.Path(booklet_dir)
    path = base / "booklet.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BookletError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("images"), list) or not isinstance(data.get("cover"), str):
        raise BookletError(f"invalid {path}")
    names = [data["cover"], "parts.json"]
    for entry in data["images"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
            raise BookletError(f"invalid image entry in {path}")
        pages = entry.get("pages")
        if not isinstance(pages, list) or not 1 <= len(pages) <= 2 or not all(_positive_int(p) for p in pages):
            raise BookletError(f"invalid pages in image entry of {path}")
        names.append(entry["file"])
    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        raise BookletError(f"invalid steps in {path}")
    for idx, entry in enumerate(steps, start=1):
        if (
            not isinstance(entry, dict)
            or entry.get("step") != idx
            or not isinstance(entry.get("label"), str)
            or not _positive_int(entry.get("page"))
        ):
            raise BookletError(f"invalid step {idx} in {path}")
    for name in names:
        if not _plain_name(name):
            raise BookletError(f"booklet file names must be plain names in the folder: {name!r}")
        if not (base / name).is_file():
            raise BookletError(f"missing booklet file: {base / name}")
    return data


def booklet_sha256(booklet_dir: str | pathlib.Path) -> str:
    """Hash booklet.json, then the cover and every listed image in order."""
    base = pathlib.Path(booklet_dir)
    data = load_booklet(base)
    h = hashlib.sha256()
    h.update((base / "booklet.json").read_bytes())
    h.update((base / "parts.json").read_bytes())
    h.update((base / data["cover"]).read_bytes())
    for entry in data["images"]:
        h.update((base / entry["file"]).read_bytes())
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for buildtest.booklet."""
    parser = argparse.ArgumentParser(description="Render an instruction booklet PDF for a prepared model.")
    parser.add_argument("pdf", help="Booklet PDF.")
    parser.add_argument("model_dir", help="Prepared model directory.")
    parser.add_argument("page_map", help="Page map JSON.")
    parser.add_argument("--out", required=True, help="Output folder (outside the repository).")
    parser.add_argument("--dpi", type=int, default=110, help="Render resolution.")
    args = parser.parse_args(argv)
    try:
        booklet = make_booklet(args.pdf, args.model_dir, args.page_map, args.out, dpi=args.dpi)
    except (BookletError, OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {args.out}: {len(booklet['images'])} images, {len(booklet['steps'])} steps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
