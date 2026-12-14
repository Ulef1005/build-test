"""Tests for buildtest.render."""

import io
import os
import pathlib
import socket
import threading
import urllib.parse

import numpy as np
import pytest
from PIL import Image, ImageChops

from buildtest import physics
from buildtest import render

REPO = pathlib.Path(__file__).resolve().parent.parent

requires_chrome = pytest.mark.skipif(
    not (
        os.path.exists(render.chrome_path())
        and (REPO / "node_modules" / "three").exists()
        and os.environ.get("LDRAW_DIR")
    ),
    reason="Chrome, node_modules/three or LDRAW_DIR is missing",
)


def _placed(part: str, colour: int, x: float, step: int) -> physics.Placed:
    return physics.Placed(
        part=part,
        colour=colour,
        origin=np.array([x, 0.0, 0.0]),
        matrix=np.eye(3),
        step=step,
        label=f"{part} #{step}",
    )


def _build() -> list[list[physics.Placed]]:
    return [
        [_placed("3001.dat", 4, 0.0, 1), _placed("3001.dat", 4, 80.0, 1)],
        [_placed("3005.dat", 1, 0.0, 2)],
        [_placed("3010.dat", 14, 40.0, 3)],
    ]


def _part_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("1 ")]


def test_cache_key_stable_and_distinct():
    view = render.View()
    key = render.cache_key("1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n", view, (100, 80))
    assert key == render.cache_key("1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n", render.View(), (100, 80))
    assert len(key) == 64
    assert key != render.cache_key("1 4 0 0 0 1 0 0 0 1 0 0 0 1 3005.dat\n", view, (100, 80))
    assert key != render.cache_key("1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n", view, (100, 81))
    assert key != render.cache_key("1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n", render.View(az=10.0), (100, 80))
    assert key != render.cache_key("1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n", render.View(az=view.az + 180.0), (100, 80))
    assert key != render.cache_key("1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n", render.View(el=view.el + 15.0), (100, 80))
    assert key != render.cache_key("1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n", render.View(back=render.View(az=220.0)), (100, 80))


def test_cache_key_changes_with_version(monkeypatch):
    assert render._CACHE_VERSION == "3"
    view = render.View()
    text = "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n"
    key = render.cache_key(text, view, (100, 80))
    monkeypatch.setattr(render, "_CACHE_VERSION", "4")
    assert render.cache_key(text, view, (100, 80)) != key


def test_cache_dir_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("BUILDTEST_CACHE", str(tmp_path / "cache"))
    assert render.cache_dir() == tmp_path / "cache"
    monkeypatch.delenv("BUILDTEST_CACHE")
    assert render.cache_dir().name == "pictures"


def test_step_text_has_steps_one_to_k_and_marks_new():
    steps = _build()
    first_text = render.step_ldr_text(steps, 1)
    assert render.HIGHLIGHT_COLOUR == "9999"
    assert "0 !COLOUR Test_Pink CODE 9999 VALUE #FF2D95 EDGE #333333" in first_text.splitlines()
    first = _part_lines(first_text)
    assert len(first) == 2
    assert all(line.split()[1] == "9999" for line in first)

    second = _part_lines(render.step_ldr_text(steps, 2))
    assert len(second) == 3
    assert [line.split()[1] for line in second] == ["4", "4", render.HIGHLIGHT_COLOUR]
    assert second[2].endswith(" 3005.dat")

    third = _part_lines(render.step_ldr_text(steps, 3))
    assert len(third) == 4
    assert [line.split()[1] for line in third] == ["4", "4", "1", render.HIGHLIGHT_COLOUR]
    assert third[3].endswith(" 3010.dat")


def test_new_parts_counts_in_order():
    step = [_placed("3005.dat", 1, 0.0, 1), _placed("3001.dat", 4, 0.0, 1), _placed("3005.dat", 1, 20.0, 1)]
    assert render.new_parts(step) == [("3005.dat", 1, 2), ("3001.dat", 4, 1)]


def test_fit_view_same_for_same_points_and_covers_points():
    points = np.array([[0.0, 0.0, 0.0], [200.0, -48.0, 100.0]])
    view = render.fit_view(points, (400, 300))
    assert view == render.fit_view(points, (400, 300))
    assert view.scale is not None and view.scale > 0
    assert view.centre == (100.0, -24.0, 50.0)
    assert view.back is not None
    assert view.back.az == view.az + 180.0
    assert view.back.el == view.el
    assert view.back.centre == view.centre
    asymmetric = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [100.0, -48.0, 100.0]])
    asym_view = render.fit_view(asymmetric, (400, 100))
    assert asym_view.back is not None and asym_view.scale != asym_view.back.scale


def test_compose_without_tiles_keeps_build():
    build = Image.new("RGB", (200, 100), (0, 0, 255))
    result = render.compose_step_picture(build, [])
    assert result.size == (200, 100)


def test_compose_adds_parts_box_below():
    build = Image.new("RGB", (200, 100), (0, 0, 255))
    red = Image.new("RGB", (64, 64), (255, 0, 0))
    tiles = [(red, 2, "3001"), (red, 1, "3002"), (red, 5, "3003")]
    result = render.compose_step_picture(build, tiles, tile_size=64, margin=8, label_height=20)
    assert result.width == 200
    assert result.height > 100 + 64
    assert result.getpixel((5, 5)) == (0, 0, 255)
    box = result.crop((0, 101, 200, result.height))
    colours = [colour for _, colour in box.getcolors(maxcolors=100000)]
    assert (255, 0, 0) in colours
    assert (0, 0, 0) in colours or any(sum(colour) < 200 for colour in colours)


def test_compose_shows_part_number():
    build = Image.new("RGB", (200, 100), (0, 0, 255))
    red = Image.new("RGB", (64, 64), (255, 0, 0))
    one = render.compose_step_picture(build, [(red, 2, "3001")], tile_size=64)
    other = render.compose_step_picture(build, [(red, 2, "3622")], tile_size=64)
    changed = ImageChops.difference(one, other).getbbox()
    assert changed is not None
    assert changed[1] >= 100 + 12 + 64 + 28


def test_compose_wraps_rows():
    build = Image.new("RGB", (100, 50), (0, 0, 255))
    tile = Image.new("RGB", (32, 32), (255, 0, 0))
    one_row = render.compose_step_picture(build, [(tile, 1, "3001")], tile_size=32, margin=4, label_height=12)
    many = render.compose_step_picture(build, [(tile, 1, "3001")] * 6, tile_size=32, margin=4, label_height=12)
    assert many.height > one_row.height
    assert many.width == one_row.width == 100


def test_compose_views_layout_and_parts_strip():
    front = Image.new("RGB", (100, 60), (20, 40, 200))
    back = Image.new("RGB", (100, 60), (20, 200, 40))
    tile = Image.new("RGB", (32, 32), (255, 0, 0))
    result = render.compose_step_picture(front, [(tile, 2, "3001")], tile_size=32, margin=4, label_height=12, back=back)
    assert result.width == 2 * 100 + render.VIEW_SEPARATOR_WIDTH
    assert result.height > 60 + render.VIEW_LABEL_HEIGHT + 32
    assert result.getpixel((10, render.VIEW_LABEL_HEIGHT + 10)) == (20, 40, 200)
    assert result.getpixel((100 + render.VIEW_SEPARATOR_WIDTH + 10, render.VIEW_LABEL_HEIGHT + 10)) == (20, 200, 40)
    assert result.getpixel((100, render.VIEW_LABEL_HEIGHT + 10)) == (120, 120, 120)
    left_labels = result.crop((0, 0, 100, render.VIEW_LABEL_HEIGHT)).getcolors(maxcolors=10000)
    right_labels = result.crop((100 + render.VIEW_SEPARATOR_WIDTH, 0, result.width, render.VIEW_LABEL_HEIGHT)).getcolors(maxcolors=10000)
    assert any(sum(colour) < 200 for _, colour in left_labels)
    assert any(sum(colour) < 200 for _, colour in right_labels)


def test_back_only_brick_not_blank_in_back_half(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    with render.Renderer(chrome=str(tmp_path / "no-such-chrome"), cache=cache) as renderer:
        def fake_draw(ldr_text: str, view: render.View, size: tuple[int, int]) -> bytes:
            img = Image.new("RGB", size, (255, 255, 255))
            if abs(view.az - 220.0) < 1e-3:
                for x in range(size[0] // 4, 3 * size[0] // 4):
                    for y in range(size[1] // 4, 3 * size[1] // 4):
                        img.putpixel((x, y), (200, 30, 30))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()

        monkeypatch.setattr(renderer, "_draw", fake_draw)
        view = render.fit_view(np.array([[0.0, 0.0, 0.0], [40.0, -24.0, 20.0]]), (120, 80))
        build_img = renderer.render_image("0 back only\n1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n", view, (120, 80))
        tile = Image.new("RGB", (32, 32), (200, 30, 30))
        step_pic = render.compose_step_picture(build_img, [(tile, 1, "3001")], tile_size=32, margin=4, label_height=12)

    assert step_pic.width == 2 * 120 + render.VIEW_SEPARATOR_WIDTH
    front_crop = step_pic.crop((0, render.VIEW_LABEL_HEIGHT, 120, render.VIEW_LABEL_HEIGHT + 80))
    back_crop = step_pic.crop((120 + render.VIEW_SEPARATOR_WIDTH, render.VIEW_LABEL_HEIGHT, step_pic.width, render.VIEW_LABEL_HEIGHT + 80))
    assert [colour for _, colour in front_crop.getcolors(maxcolors=10000)] == [(255, 255, 255)]
    assert (200, 30, 30) in [colour for _, colour in back_crop.getcolors(maxcolors=10000)]


def test_missing_chrome_raises_render_error(tmp_path, monkeypatch):
    monkeypatch.setenv("BUILDTEST_CACHE", str(tmp_path / "cache"))
    missing = str(tmp_path / "no-such-chrome")
    with render.Renderer(chrome=missing) as renderer:
        with pytest.raises(render.RenderError, match="Chrome"):
            renderer.render("0 empty\n", tmp_path / "out.png", render.View(), (32, 32))


def test_cache_hit_needs_no_chrome(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    text = "0 cached\n"
    view = render.View()
    key = render.cache_key(text, view, (16, 16))
    Image.new("RGB", (16, 16), (1, 2, 3)).save(cache / f"{key}.png")
    with render.Renderer(chrome=str(tmp_path / "no-such-chrome"), cache=cache) as renderer:
        out = tmp_path / "copy.png"
        renderer.render(text, out, view, (16, 16))
        assert out.read_bytes() == (cache / f"{key}.png").read_bytes()


@requires_chrome
def test_real_chrome_draws_one_brick(tmp_path, monkeypatch):
    monkeypatch.setenv("BUILDTEST_CACHE", str(tmp_path / "cache"))
    text = render.single_brick_ldr_text("3001.dat", 4)
    out = tmp_path / "brick.png"
    render.render_png(text, out, render.View(), (96, 96))
    data = out.read_bytes()
    assert len(data) > 0
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_thread_start_failure_closes_socket_without_shutdown(tmp_path, monkeypatch):
    chrome = tmp_path / "fake-chrome"
    chrome.write_text("", encoding="utf-8")
    three_dir = tmp_path / "three"
    (three_dir / "build").mkdir(parents=True)
    (three_dir / "build" / "three.module.js").write_text("", encoding="utf-8")
    ldraw_dir = tmp_path / "ldraw"
    ldraw_dir.mkdir()

    monkeypatch.setenv("BUILDTEST_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("LDRAW_DIR", str(ldraw_dir))
    monkeypatch.setattr(render, "three_dir", lambda: three_dir)

    calls: list[str] = []
    real_close = render.http.server.ThreadingHTTPServer.server_close
    monkeypatch.setattr(
        render.http.server.ThreadingHTTPServer,
        "shutdown",
        lambda self: calls.append("shutdown"),
    )
    monkeypatch.setattr(
        render.http.server.ThreadingHTTPServer,
        "server_close",
        lambda self: (calls.append("server_close"), real_close(self))[1],
    )
    monkeypatch.setattr(threading.Thread, "start", lambda self: (_ for _ in ()).throw(RuntimeError("cannot start thread")))

    with render.Renderer(chrome=str(chrome)) as renderer:
        with pytest.raises(render.RenderError, match="server thread"):
            renderer.render("0 empty\n", tmp_path / "out.png", render.View(), (32, 32))
    assert calls == ["server_close"]


def test_server_queue_size_at_least_128(tmp_path, monkeypatch):
    chrome = tmp_path / "fake-chrome"
    chrome.write_text("", encoding="utf-8")
    three_dir = tmp_path / "three"
    (three_dir / "build").mkdir(parents=True)
    (three_dir / "build" / "three.module.js").write_text("", encoding="utf-8")
    ldraw_dir = tmp_path / "ldraw"
    ldraw_dir.mkdir()

    monkeypatch.setenv("LDRAW_DIR", str(ldraw_dir))
    monkeypatch.setattr(render, "three_dir", lambda: three_dir)

    class _DummyProcess:
        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(render.subprocess, "Popen", lambda *args, **kwargs: _DummyProcess())

    with render.Renderer(chrome=str(chrome), cache=tmp_path / "cache") as renderer:
        renderer._start()
        assert renderer._server is not None
        assert renderer._server.request_queue_size >= 128
        assert renderer._server.daemon_threads is True


@requires_chrome
def test_dropped_subfile_fails_without_caching_and_next_render_matches_fresh(tmp_path, monkeypatch):
    real_make_handler = render._make_handler
    drop_fault: dict[str, object] = {"active": True, "dropped": None}

    def faulty_make_handler(state):
        base_handler = real_make_handler(state)

        class FaultyHandler(base_handler):
            def do_GET(self):
                req_path = urllib.parse.urlsplit(self.path).path
                if drop_fault["active"] and req_path.startswith("/ldraw/"):
                    rel = urllib.parse.unquote(req_path[len("/ldraw/"):])
                    root = state.library.resolve()
                    target = (root / rel).resolve()
                    if (
                        target.is_relative_to(root)
                        and target.is_file()
                        and target.name.lower() not in ("ldconfig.ldr", "3001.dat")
                    ):
                        if drop_fault["dropped"] is None:
                            drop_fault["dropped"] = target.name.lower()
                        if target.name.lower() == drop_fault["dropped"]:
                            self.close_connection = True
                            try:
                                self.connection.shutdown(socket.SHUT_RDWR)
                            except OSError:
                                pass
                            self.connection.close()
                            return
                super().do_GET()

        return FaultyHandler

    monkeypatch.setattr(render, "_make_handler", faulty_make_handler)

    cache1 = tmp_path / "cache1"
    cache2 = tmp_path / "cache2"
    text = render.single_brick_ldr_text("3001.dat", 4)
    view = render.View()
    size = (96, 96)
    fail_out = tmp_path / "fail.png"
    reused_out = tmp_path / "reused.png"
    fresh_out = tmp_path / "fresh.png"

    with render.Renderer(cache=cache1) as renderer:
        with pytest.raises(render.RenderError) as exc_info:
            renderer.render(text, fail_out, view, size)
        assert isinstance(drop_fault["dropped"], str)
        assert drop_fault["dropped"] in str(exc_info.value).lower()
        assert not fail_out.exists()
        assert not cache1.exists() or list(cache1.iterdir()) == []

        drop_fault["active"] = False
        renderer.render(text, reused_out, view, size)

    with render.Renderer(cache=cache2) as fresh_renderer:
        fresh_renderer.render(text, fresh_out, view, size)

    assert reused_out.read_bytes() == fresh_out.read_bytes()


@requires_chrome
def test_missing_subfile_raises_render_error(tmp_path, monkeypatch):
    real_make_handler = render._make_handler
    part_body = (
        b"0 Part with missing subfile\n"
        b"0 Name: missing_sub_part.dat\n"
        b"0 !LDRAW_ORG Part\n"
        b"1 16 0 0 0 1 0 0 0 1 0 0 0 1 no_such_subfile_xyz.dat\n"
    )

    def custom_make_handler(state):
        base_handler = real_make_handler(state)

        class CustomHandler(base_handler):
            def do_GET(self):
                req_path = urllib.parse.urlsplit(self.path).path
                if req_path == "/ldraw/parts/missing_sub_part.dat":
                    self._send(200, part_body, "text/plain; charset=utf-8")
                    return
                super().do_GET()

        return CustomHandler

    monkeypatch.setattr(render, "_make_handler", custom_make_handler)
    cache = tmp_path / "cache"
    text = (
        "0 missing subfile\n"
        "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n"
        "1 4 80 0 0 1 0 0 0 1 0 0 0 1 missing_sub_part.dat\n"
    )
    with render.Renderer(cache=cache) as renderer:
        with pytest.raises(render.RenderError) as exc_info:
            renderer.render(text, tmp_path / "out.png", render.View(), (96, 96))
    assert "no_such_subfile_xyz.dat" in str(exc_info.value).lower()
    assert not cache.exists() or list(cache.iterdir()) == []


@requires_chrome
def test_lost_colour_file_at_start_fails_one_picture_only(tmp_path, monkeypatch):
    real_make_handler = render._make_handler
    lose = {"active": True}

    def faulty_make_handler(state):
        base_handler = real_make_handler(state)

        class FaultyHandler(base_handler):
            def do_GET(self):
                if lose["active"] and urllib.parse.urlsplit(self.path).path == "/ldraw/LDConfig.ldr":
                    self._send(404)
                    return
                super().do_GET()

        return FaultyHandler

    monkeypatch.setattr(render, "_make_handler", faulty_make_handler)
    text = render.single_brick_ldr_text("3001.dat", 4)
    cache = tmp_path / "cache"
    with render.Renderer(cache=cache) as renderer:
        with pytest.raises(render.RenderError):
            renderer.render(text, tmp_path / "lost.png", render.View(), (96, 96))
        assert not cache.exists() or list(cache.iterdir()) == []
        lose["active"] = False
        renderer.render(text, tmp_path / "good.png", render.View(), (96, 96))
    assert (tmp_path / "good.png").is_file()
