"""Render LDraw text to PNG with headless Chrome and three.js, and compose step pictures."""

from __future__ import annotations

import base64
import collections
import dataclasses
import hashlib
import http.server
import json
import math
import os
import pathlib
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.parse
import uuid

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from buildtest import ldraw
from buildtest import physics

DEFAULT_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DEFAULT_SIZE = (800, 600)
HIGHLIGHT_COLOUR = "9999"
HIGHLIGHT_COLOUR_LINE = "0 !COLOUR Test_Pink CODE 9999 VALUE #FF2D95 EDGE #333333"
_CACHE_VERSION = "3"
VIEW_SEPARATOR_WIDTH = 2
VIEW_LABEL_HEIGHT = 24
_PAGE_FILE = "render_page.html"
_MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".json": "application/json",
    ".ldr": "text/plain; charset=utf-8",
    ".dat": "text/plain; charset=utf-8",
}


class RenderError(Exception):
    """Raised when pictures cannot be drawn (Chrome, three or the library is missing)."""


@dataclasses.dataclass(frozen=True)
class View:
    """Camera of a picture.

    az and el are degrees. scale is LDU per pixel and centre the look-at point in
    LDraw coordinates. With scale None the picture is fitted to the model.
    """

    az: float = 40.0
    el: float = 30.0
    scale: float | None = None
    centre: tuple[float, float, float] | None = None
    back: View | None = None

    def key_text(self) -> str:
        """Return a stable text form of the view."""
        scale = "fit" if self.scale is None else f"{self.scale:.4f}"
        if self.centre is None:
            centre = "auto"
        else:
            centre = ",".join(f"{value:.4f}" for value in self.centre)
        text = f"{self.az:.4f}|{self.el:.4f}|{scale}|{centre}"
        if self.back is not None:
            text = f"{text}|back={self.back.key_text()}"
        return text


def chrome_path() -> str:
    """Return the Chrome executable path from CHROME or the default."""
    return os.environ.get("CHROME") or DEFAULT_CHROME


def three_dir() -> pathlib.Path | None:
    """Return the three package folder from node_modules, or None when it is missing."""
    roots = [pathlib.Path(__file__).resolve().parent.parent, pathlib.Path.cwd()]
    for root in roots:
        candidate = root / "node_modules" / "three"
        if (candidate / "build" / "three.module.js").is_file():
            return candidate
    return None


def cache_dir() -> pathlib.Path:
    """Return the picture cache folder from BUILDTEST_CACHE or the default."""
    value = os.environ.get("BUILDTEST_CACHE")
    if value:
        return pathlib.Path(value)
    return pathlib.Path(os.path.expanduser("~/.cache/buildtest/pictures"))


def cache_key(ldr_text: str, view: View, size: tuple[int, int]) -> str:
    """Return the content key of a picture: sha256 of text, view and size."""
    digest = hashlib.sha256()
    digest.update(_CACHE_VERSION.encode("utf-8"))
    digest.update(b"\0")
    digest.update(ldr_text.encode("utf-8"))
    digest.update(b"\0")
    digest.update(f"{view.key_text()}|{size[0]}x{size[1]}".encode("utf-8"))
    return digest.hexdigest()


def _camera_axes(az: float, el: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the camera right and up vectors in three coordinates."""
    a = math.radians(az)
    e = math.radians(min(max(el, -89.0), 89.0))
    direction = np.array([math.cos(e) * math.cos(a), math.sin(e), -math.cos(e) * math.sin(a)])
    right = np.cross(np.array([0.0, 1.0, 0.0]), direction)
    right = right / np.linalg.norm(right)
    up = np.cross(direction, right)
    return right, up


def _fit_single_view(
    points: np.ndarray,
    size: tuple[int, int],
    az: float,
    el: float,
    margin: float,
) -> View:
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(pts) == 0:
        return View(az=az, el=el)
    low = pts.min(axis=0)
    high = pts.max(axis=0)
    centre = (low + high) / 2.0
    flip = np.array([1.0, -1.0, -1.0])
    right, up = _camera_axes(az, el)
    rel = (pts - centre) * flip
    half_x = float(np.abs(rel @ right).max())
    half_y = float(np.abs(rel @ up).max())
    scale = max(2.0 * half_x / size[0], 2.0 * half_y / size[1]) * margin
    if scale <= 0.0:
        scale = 1.0
    return View(az=az, el=el, scale=scale, centre=(float(centre[0]), float(centre[1]), float(centre[2])))


def fit_view(
    points: np.ndarray,
    size: tuple[int, int] = DEFAULT_SIZE,
    az: float = 40.0,
    el: float = 30.0,
    margin: float = 1.06,
) -> View:
    """Return a view that shows all points (LDraw coordinates) in a picture of size, with its back view."""
    front = _fit_single_view(points, size, az, el, margin)
    back = _fit_single_view(points, size, az + 180.0, el, margin)
    return dataclasses.replace(front, back=back)


def _format_num(value: float) -> str:
    rounded = round(float(value), 4)
    if rounded == 0.0:
        rounded = 0.0
    return f"{rounded:.4f}"


def _placed_line(item: physics.Placed, colour: str) -> str:
    coords = [_format_num(v) for v in item.origin]
    mat_vals = [_format_num(v) for v in item.matrix.reshape(-1)]
    return f"1 {colour} " + " ".join(coords + mat_vals) + f" {item.part}"


def step_ldr_text(
    placed_steps: list[list[physics.Placed]],
    k: int,
    highlight: str = HIGHLIGHT_COLOUR,
) -> str:
    """Return LDraw text of steps 1..k, with the bricks of step k in the highlight colour."""
    lines = [f"0 build after step {k}", HIGHLIGHT_COLOUR_LINE]
    for index, step in enumerate(placed_steps[:k], start=1):
        for item in step:
            colour = highlight if index == k else str(item.colour)
            lines.append(_placed_line(item, colour))
    return "\n".join(lines) + "\n"


def single_brick_ldr_text(part: str, colour: int) -> str:
    """Return LDraw text of one brick at the origin."""
    return f"0 single brick\n1 {int(colour)} 0 0 0 1 0 0 0 1 0 0 0 1 {part}\n"


def new_parts(step: list[physics.Placed]) -> list[tuple[str, int, int]]:
    """Return (part, colour, count) of a step, in order of first appearance."""
    counts: collections.Counter[tuple[str, int]] = collections.Counter()
    for item in step:
        counts[(item.part, int(item.colour))] += 1
    return [(part, colour, count) for (part, colour), count in counts.items()]


def _load_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def compose_views(
    front: Image.Image,
    back: Image.Image,
    separator: int = VIEW_SEPARATOR_WIDTH,
    label_height: int = VIEW_LABEL_HEIGHT,
    background: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Place front and back views side by side with labels above and a thin line between."""
    view_h = max(front.height, back.height)
    width = front.width + separator + back.width
    canvas = Image.new("RGB", (width, label_height + view_h), background)
    canvas.paste(front.convert("RGB"), (0, label_height))
    canvas.paste(back.convert("RGB"), (front.width + separator, label_height))
    draw = ImageDraw.Draw(canvas)
    if separator > 0:
        x_sep = front.width
        draw.rectangle([(x_sep, 0), (x_sep + separator - 1, label_height + view_h - 1)], fill=(120, 120, 120))
    font = _load_font(max(10, label_height - 8))
    for x_offset, view_w, label in ((0, front.width, "front"), (front.width + separator, back.width, "back")):
        bounds = draw.textbbox((0, 0), label, font=font)
        text_w = bounds[2] - bounds[0]
        text_h = bounds[3] - bounds[1]
        tx = x_offset + (view_w - text_w) // 2 - bounds[0]
        ty = (label_height - text_h) // 2 - bounds[1]
        draw.text((tx, ty), label, fill=(0, 0, 0), font=font)
    return canvas


def compose_step_picture(
    build: Image.Image,
    tiles: list[tuple[Image.Image, int, str]],
    tile_size: int = 128,
    margin: int = 12,
    label_height: int = 28,
    background: tuple[int, int, int] = (255, 255, 255),
    back: Image.Image | None = None,
) -> Image.Image:
    """Put a parts box with a picture, "Nx" and the part number per tile below the build picture."""
    if back is not None:
        build = compose_views(build, back, background=background)
    if not tiles:
        return build.convert("RGB")
    width = max(build.width, tile_size + 2 * margin)
    cell_h = tile_size + 2 * label_height
    per_row = max(1, (width - margin) // (tile_size + margin))
    rows = math.ceil(len(tiles) / per_row)
    box_h = margin + rows * (cell_h + margin)
    canvas = Image.new("RGB", (width, build.height + box_h), background)
    canvas.paste(build.convert("RGB"), (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.line([(0, build.height), (width, build.height)], fill=(120, 120, 120), width=2)
    font = _load_font(max(10, label_height - 8))
    for row in range(rows):
        row_tiles = tiles[row * per_row:(row + 1) * per_row]
        row_w = len(row_tiles) * (tile_size + margin) - margin
        x0 = (width - row_w) // 2
        y0 = build.height + margin + row * (cell_h + margin)
        for col, (image, count, number) in enumerate(row_tiles):
            x = x0 + col * (tile_size + margin)
            thumb = image.convert("RGB").copy()
            thumb.thumbnail((tile_size, tile_size))
            canvas.paste(thumb, (x + (tile_size - thumb.width) // 2, y0 + (tile_size - thumb.height) // 2))
            for line, label in enumerate((f"{count}x", number)):
                bounds = draw.textbbox((0, 0), label, font=font)
                text_w = bounds[2] - bounds[0]
                text_y = y0 + tile_size + 2 + line * label_height
                draw.text((x + (tile_size - text_w) // 2 - bounds[0], text_y), label, fill=(0, 0, 0), font=font)
    return canvas


class _Result:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.png: bytes | None = None
        self.error: str | None = None


class _Server(http.server.ThreadingHTTPServer):
    """Local HTTP server with a larger listen queue and daemon worker threads."""

    request_queue_size = 128
    daemon_threads = True


class _State:
    def __init__(self, page: bytes, three: pathlib.Path, library: pathlib.Path) -> None:
        self.page = page
        self.three = three
        self.library = library
        self.jobs: queue.Queue = queue.Queue()
        self.texts: dict[str, str] = {}
        self.results: dict[str, _Result] = {}
        self.page_error: str | None = None


def _make_handler(state: _State):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

        def _send(self, code: int, body: bytes = b"", mime: str = "text/plain") -> None:
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if body:
                self.wfile.write(body)

        def _send_file(self, root: pathlib.Path, relative: str) -> None:
            root = root.resolve()
            target = (root / urllib.parse.unquote(relative)).resolve()
            if not target.is_relative_to(root) or not target.is_file():
                self._send(404)
                return
            mime = _MIME.get(target.suffix.lower(), "application/octet-stream")
            self._send(200, target.read_bytes(), mime)

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path == "/page.html":
                self._send(200, state.page, _MIME[".html"])
            elif path == "/job":
                try:
                    job = state.jobs.get(timeout=1.0)
                except queue.Empty:
                    self._send(204)
                    return
                self._send(200, json.dumps(job).encode("utf-8"), _MIME[".json"])
            elif path.startswith("/ldr/"):
                text = state.texts.get(path[len("/ldr/"):])
                if text is None:
                    self._send(404)
                else:
                    self._send(200, text.encode("utf-8"), _MIME[".ldr"])
            elif path.startswith("/three/"):
                self._send_file(state.three, path[len("/three/"):])
            elif path.startswith("/ldraw/"):
                self._send_file(state.library, path[len("/ldraw/"):])
            else:
                self._send(404)

        def do_POST(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length)
            kind, _, job_id = path.strip("/").partition("/")
            if kind == "fail" and job_id == "page":
                state.page_error = body.decode("utf-8", errors="replace")
            elif kind in ("save", "fail"):
                result = state.results.get(job_id)
                if result is not None:
                    if kind == "save":
                        try:
                            result.png = base64.b64decode(body.split(b",", 1)[1])
                        except (IndexError, ValueError):
                            result.error = "the page sent no picture data"
                    else:
                        result.error = body.decode("utf-8", errors="replace")
                    result.event.set()
            self._send(204)

    return Handler


class Renderer:
    """One Chrome and one local server that draw many pictures of a run.

    Chrome is started on the first picture that is not in the cache, and stopped,
    with the server and the temporary profile, by close() or at the end of the with block.
    """

    def __init__(
        self,
        chrome: str | None = None,
        cache: str | os.PathLike[str] | None = None,
        timeout: float = 120.0,
    ) -> None:
        self._chrome_path = chrome or chrome_path()
        self._cache = pathlib.Path(cache) if cache else cache_dir()
        self._timeout = timeout
        self._state: _State | None = None
        self._server: _Server | None = None
        self._thread: threading.Thread | None = None
        self._serving: bool = False
        self._process: subprocess.Popen | None = None
        self._profile: str | None = None

    def __enter__(self) -> Renderer:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        """Stop Chrome and the server and remove the profile. Safe to call twice."""
        process = self._process
        self._process = None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        server = self._server
        self._server = None
        serving = self._serving
        self._serving = False
        if server is not None:
            if serving:
                server.shutdown()
            server.server_close()
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=5)
        profile = self._profile
        self._profile = None
        if profile is not None:
            shutil.rmtree(profile, ignore_errors=True)
        self._state = None

    def _start(self) -> None:
        if self._process is not None:
            return
        try:
            self._start_unchecked()
        except BaseException:
            self.close()
            raise

    def _start_unchecked(self) -> None:
        if not os.path.isfile(self._chrome_path):
            raise RenderError(
                f"Chrome not found at {self._chrome_path}; install it or set the CHROME environment variable"
            )
        three = three_dir()
        if three is None:
            raise RenderError("the three package is missing: run 'npm install three' in the repository folder")
        try:
            library = pathlib.Path(ldraw.library_dir())
        except ldraw.LibraryError as exc:
            raise RenderError(f"cannot draw pictures: {exc}") from exc
        page_path = pathlib.Path(__file__).with_name(_PAGE_FILE)
        try:
            page = page_path.read_bytes()
        except OSError as exc:
            raise RenderError(f"cannot read the page file {page_path}: {exc}") from exc

        state = _State(page, three, library)
        self._state = state
        try:
            server = _Server(("127.0.0.1", 0), _make_handler(state))
        except OSError as exc:
            raise RenderError(f"cannot start the local picture server: {exc}") from exc
        self._server = server
        try:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
        except (OSError, RuntimeError) as exc:
            raise RenderError(f"cannot start the local picture server thread: {exc}") from exc
        self._thread = thread
        self._serving = True
        port = server.server_address[1]

        self._profile = tempfile.mkdtemp(prefix="buildtest-chrome-")
        flags = [
            "--headless=new",
            f"--user-data-dir={self._profile}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--enable-unsafe-swiftshader",
            "--ignore-gpu-blocklist",
            f"http://127.0.0.1:{port}/page.html",
        ]
        try:
            self._process = subprocess.Popen(
                [self._chrome_path] + flags,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            raise RenderError(f"cannot start Chrome at {self._chrome_path}: {exc}") from exc

    def _draw(self, ldr_text: str, view: View, size: tuple[int, int]) -> bytes:
        self._start()
        state = self._state
        process = self._process
        if state is None or process is None:
            raise RenderError("the renderer is not running")
        job_id = uuid.uuid4().hex
        result = _Result()
        state.results[job_id] = result
        state.texts[job_id] = ldr_text
        centre = None if view.centre is None else list(view.centre)
        state.jobs.put(
            {
                "id": job_id,
                "w": int(size[0]),
                "h": int(size[1]),
                "view": {"az": view.az, "el": view.el, "scale": view.scale, "centre": centre},
            }
        )
        deadline = time.monotonic() + self._timeout
        try:
            while not result.event.wait(0.25):
                if state.page_error:
                    raise RenderError(f"the picture page failed: {state.page_error.splitlines()[0]}")
                if process.poll() is not None:
                    raise RenderError("Chrome stopped before the picture was drawn")
                if time.monotonic() > deadline:
                    raise RenderError("timed out while waiting for Chrome to draw a picture")
        finally:
            state.results.pop(job_id, None)
            state.texts.pop(job_id, None)
        if result.error or not result.png:
            raise RenderError(f"Chrome could not draw the picture: {result.error}")
        return result.png

    def _cached_path(self, ldr_text: str, view: View, size: tuple[int, int]) -> pathlib.Path:
        path = self._cache / f"{cache_key(ldr_text, view, size)}.png"
        if path.is_file():
            return path
        png = self._draw(ldr_text, view, size)
        try:
            self._cache.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
            try:
                partial.write_bytes(png)
                os.replace(partial, path)
            except BaseException:
                partial.unlink(missing_ok=True)
                raise
        except OSError as exc:
            raise RenderError(f"cannot write the picture cache {self._cache}: {exc}") from exc
        return path

    def render(
        self,
        ldr_text: str,
        out_path: str | os.PathLike[str],
        view: View,
        size: tuple[int, int] = DEFAULT_SIZE,
    ) -> None:
        """Write a PNG of ldr_text to out_path, from the cache when it is there."""
        if view.back is not None:
            image = self.render_image(ldr_text, view, size)
            try:
                os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
                image.save(out_path)
            except OSError as exc:
                raise RenderError(f"cannot write {out_path}: {exc}") from exc
            return
        cached = self._cached_path(ldr_text, view, size)
        try:
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            shutil.copyfile(cached, out_path)
        except OSError as exc:
            raise RenderError(f"cannot write {out_path}: {exc}") from exc

    def render_image(
        self,
        ldr_text: str,
        view: View,
        size: tuple[int, int] = DEFAULT_SIZE,
    ) -> Image.Image:
        """Return the picture of ldr_text as an RGB image, from the cache when it is there."""
        if view.back is not None:
            front_view = dataclasses.replace(view, back=None)
            back_view = dataclasses.replace(view.back, back=None)
            front = self.render_image(ldr_text, front_view, size)
            back = self.render_image(ldr_text, back_view, size)
            return compose_views(front, back)
        cached = self._cached_path(ldr_text, view, size)
        try:
            with Image.open(cached) as image:
                return image.convert("RGB")
        except OSError as exc:
            raise RenderError(f"cannot read the cached picture {cached}: {exc}") from exc


def render_png(
    ldr_text: str,
    out_path: str | os.PathLike[str],
    view: View,
    size: tuple[int, int] = DEFAULT_SIZE,
) -> None:
    """Draw one picture with a short-lived Renderer."""
    with Renderer() as renderer:
        renderer.render(ldr_text, out_path, view, size)
