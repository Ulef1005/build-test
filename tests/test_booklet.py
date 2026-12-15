"""Tests for buildtest.booklet with a fake page renderer."""

from __future__ import annotations

import json
import pathlib

from PIL import Image
import pytest

from buildtest import booklet
from buildtest import build

try:
    from tests.test_build import _make_model_dir
except ImportError:  # tests folder is not a package
    from test_build import _make_model_dir  # type: ignore[no-redef]


def fake_render(pdf_path, page: int, dpi: int) -> Image.Image:
    return Image.new("RGB", (40 + page, 30), (page * 10 % 256, 100, 150))


def _setup(tmp_path: pathlib.Path, pages: list[int], cover: int = 1) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    model_dir = _make_model_dir(tmp_path)
    pdf = tmp_path / "input.dat"
    pdf.write_bytes(b"fake pdf bytes")
    page_map = tmp_path / "pages.json"
    page_map.write_text(
        json.dumps({"steps": [[str(i + 1), p] for i, p in enumerate(pages)], "cover_page": cover}),
        encoding="utf-8",
    )
    return model_dir, pdf, page_map


def test_wrong_step_count_raises(tmp_path: pathlib.Path) -> None:
    model_dir, pdf, page_map = _setup(tmp_path, [4, 5, 6])
    with pytest.raises(booklet.BookletError):
        booklet.make_booklet(pdf, model_dir, page_map, tmp_path / "out", render_page=fake_render)


def test_out_dir_inside_repo_raises(tmp_path: pathlib.Path) -> None:
    model_dir, pdf, page_map = _setup(tmp_path, [4, 5])
    inside = booklet.REPO_ROOT / "some_booklet_output"
    with pytest.raises(booklet.BookletError):
        booklet.make_booklet(pdf, model_dir, page_map, inside, render_page=fake_render)
    assert not inside.exists()


def test_bad_page_raises(tmp_path: pathlib.Path) -> None:
    model_dir, pdf, page_map = _setup(tmp_path, [4, 0])
    with pytest.raises(booklet.BookletError):
        booklet.make_booklet(pdf, model_dir, page_map, tmp_path / "out", render_page=fake_render)


def test_even_pages_pair_up(tmp_path: pathlib.Path) -> None:
    model_dir, pdf, page_map = _setup(tmp_path, [4, 7])
    out = tmp_path / "out"
    result = booklet.make_booklet(pdf, model_dir, page_map, out, render_page=fake_render)
    assert [e["file"] for e in result["images"]] == ["pages-004-005.png", "pages-006-007.png"]
    assert [e["pages"] for e in result["images"]] == [[4, 5], [6, 7]]
    assert (out / "cover.png").is_file()
    with Image.open(out / "pages-004-005.png") as img:
        assert img.size == (44 + 45, 30)
    assert result["steps"] == [
        {"step": 1, "label": "1", "page": 4},
        {"step": 2, "label": "2", "page": 7},
    ]
    assert result["version"] == 1 and result["dpi"] == 110
    assert json.loads((out / "booklet.json").read_text(encoding="utf-8")) == result


def test_odd_last_page_alone(tmp_path: pathlib.Path) -> None:
    model_dir, pdf, page_map = _setup(tmp_path, [4, 6])
    out = tmp_path / "out"
    result = booklet.make_booklet(pdf, model_dir, page_map, out, render_page=fake_render)
    assert [e["file"] for e in result["images"]] == ["pages-004-005.png", "pages-006.png"]
    assert (out / "pages-006.png").is_file()


def test_parts_json_matches_box(tmp_path: pathlib.Path) -> None:
    model_dir, pdf, page_map = _setup(tmp_path, [4, 5])
    out = tmp_path / "out"
    booklet.make_booklet(pdf, model_dir, page_map, out, render_page=fake_render)
    task = build._load_task(model_dir)
    expected = build._box_remaining_list(task["bricks"], {})
    assert json.loads((out / "parts.json").read_text(encoding="utf-8")) == expected


def test_sha_changes_with_image_and_load_checks_files(tmp_path: pathlib.Path) -> None:
    model_dir, pdf, page_map = _setup(tmp_path, [4, 5])
    out = tmp_path / "out"
    booklet.make_booklet(pdf, model_dir, page_map, out, render_page=fake_render)
    first = booklet.booklet_sha256(out)
    assert booklet.booklet_sha256(out) == first
    Image.new("RGB", (10, 10), (1, 2, 3)).save(out / "pages-004-005.png")
    assert booklet.booklet_sha256(out) != first
    (out / "cover.png").unlink()
    with pytest.raises(booklet.BookletError):
        booklet.load_booklet(out)


def test_cli(tmp_path: pathlib.Path, monkeypatch, capsys) -> None:
    model_dir, pdf, page_map = _setup(tmp_path, [4, 5])
    monkeypatch.setattr(booklet, "_default_render_page", fake_render)
    out = tmp_path / "out"
    assert booklet.main([str(pdf), str(model_dir), str(page_map), "--out", str(out)]) == 0
    assert f"wrote {out}: 1 images, 2 steps" in capsys.readouterr().out
    page_map.write_text(json.dumps({"steps": [["1", 4]], "cover_page": 1}), encoding="utf-8")
    assert booklet.main([str(pdf), str(model_dir), str(page_map), "--out", str(tmp_path / "o2")]) == 2
    assert "error:" in capsys.readouterr().err


def test_review_guards(tmp_path: pathlib.Path) -> None:
    model_dir, pdf, page_map = _setup(tmp_path, [4, 5])
    out = tmp_path / "out"
    booklet.make_booklet(pdf, model_dir, page_map, out, render_page=fake_render)
    # a second run into the same folder is refused
    with pytest.raises(booklet.BookletError):
        booklet.make_booklet(pdf, model_dir, page_map, out, render_page=fake_render)
    with pytest.raises(booklet.BookletError):
        booklet.make_booklet(pdf, model_dir, page_map, tmp_path / "other", dpi=0, render_page=fake_render)
    # the parts list is part of the hash
    before = booklet.booklet_sha256(out)
    (out / "parts.json").write_text("[]\n", encoding="utf-8")
    assert booklet.booklet_sha256(out) != before
    # a file name that leaves the folder is refused
    data = json.loads((out / "booklet.json").read_text(encoding="utf-8"))
    secret = tmp_path / "secret.txt"
    secret.write_text("x", encoding="utf-8")
    data["cover"] = "../secret.txt"
    (out / "booklet.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(booklet.BookletError):
        booklet.load_booklet(out)
    data["cover"] = "cover.png"
    del data["steps"]
    (out / "booklet.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(booklet.BookletError):
        booklet.load_booklet(out)
