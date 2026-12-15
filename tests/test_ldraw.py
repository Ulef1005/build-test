"""Tests for buildtest.ldraw."""

import os

import numpy as np
import pytest

from buildtest import ldraw


def _require_library() -> None:
    if not os.environ.get("LDRAW_DIR"):
        pytest.skip("LDRAW_DIR is not set")


def test_library_dir_errors(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.delenv("LDRAW_DIR", raising=False)
    with pytest.raises(ldraw.LibraryError):
        ldraw.library_dir()
    missing = tmp_path / "does_not_exist"
    monkeypatch.setenv("LDRAW_DIR", str(missing))
    with pytest.raises(ldraw.LibraryError):
        ldraw.library_dir()


def test_colour_names() -> None:
    _require_library()
    assert ldraw.colour_name(0) == "Black"
    assert ldraw.colour_name(1) == "Blue"
    assert ldraw.colour_name(15) == "White"
    assert ldraw.colour_name(999999) == ""


def test_moved_to() -> None:
    _require_library()
    assert ldraw.moved_to("10.dat") == "10a.dat"


def test_title() -> None:
    _require_library()
    normalized = " ".join(ldraw.title("3001.dat").split())
    assert normalized == "Brick 2 x 4"


def test_point_ranges() -> None:
    _require_library()
    contact_3062a = ldraw.contact_points("3062a.dat")
    outline_3062a = ldraw.outline_points("3062a.dat")
    assert contact_3062a[:, 1].min() == pytest.approx(0.0, abs=0.1)
    assert contact_3062a[:, 1].max() == pytest.approx(24.0, abs=0.1)
    assert outline_3062a[:, 1].min() == pytest.approx(0.0, abs=0.1)
    assert outline_3062a[:, 1].max() == pytest.approx(20.0, abs=0.1)

    contact_3031 = ldraw.contact_points("3031.dat")
    assert contact_3031[:, 1].min() == pytest.approx(0.0, abs=0.1)
    assert contact_3031[:, 1].max() == pytest.approx(8.0, abs=0.1)

    contact_3001 = ldraw.contact_points("3001.dat")
    assert contact_3001[:, 0].min() == pytest.approx(-40.0, abs=0.1)
    assert contact_3001[:, 0].max() == pytest.approx(40.0, abs=0.1)
    assert contact_3001[:, 1].min() == pytest.approx(0.0, abs=0.1)
    assert contact_3001[:, 1].max() == pytest.approx(24.0, abs=0.1)
    assert contact_3001[:, 2].min() == pytest.approx(-20.0, abs=0.1)
    assert contact_3001[:, 2].max() == pytest.approx(20.0, abs=0.1)


def test_place_unplace_round_trip() -> None:
    _require_library()
    parts = ("3001.dat", "3062a.dat", "3031.dat", "3582.dat")
    for part in parts:
        for yaw in range(0, 360, 15):
            origin, matrix = ldraw.place(part, 1.5, 2.0, -3.5, yaw=yaw)
            x, y, z = ldraw.unplace(part, origin, matrix)
            origin2, _ = ldraw.place(part, x, y, z, yaw=yaw)
            assert np.all(np.abs(origin2 - origin) < 0.05)
    for pitch, roll in ((90.0, 0.0), (0.0, 90.0)):
        for yaw in range(0, 360, 15):
            origin, matrix = ldraw.place("3001.dat", 1.5, 2.0, -3.5, yaw=yaw, pitch=pitch, roll=roll)
            x, y, z = ldraw.unplace("3001.dat", origin, matrix)
            origin2, _ = ldraw.place("3001.dat", x, y, z, yaw=yaw, pitch=pitch, roll=roll)
            assert np.all(np.abs(origin2 - origin) < 0.05)


def test_place_3001_origin() -> None:
    _require_library()
    origin, _ = ldraw.place("3001.dat", 0, 0, 0)
    assert origin[0] == pytest.approx(40.0, abs=0.1)
    assert origin[1] == pytest.approx(-24.0, abs=0.1)
    assert origin[2] == pytest.approx(20.0, abs=0.1)


def test_place_centre_worked_example() -> None:
    _require_library()
    origin_a, matrix_a = ldraw.place("3622", 4, 3, 2, yaw=90)
    origin_b, matrix_b = ldraw.place_centre("3622", 4.5, 4.5, 3.5, yaw=90)
    assert np.allclose(origin_a, origin_b, atol=1e-6)
    assert np.allclose(matrix_a, matrix_b, atol=1e-9)


def test_place_centre_fixed_when_pitch_changes() -> None:
    _require_library()
    pts = ldraw.contact_points("3001")
    c0 = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
    for pitch in (0.0, 20.0, 45.0, 90.0):
        origin, matrix = ldraw.place_centre("3001", 3.0, 5.0, 2.0, yaw=30, pitch=pitch, roll=10)
        assert np.allclose(origin + matrix @ c0, [60.0, -40.0, 40.0], atol=1e-6)


def test_place_centre_without_shape(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    lib_dir = tmp_path / "ldraw"
    (lib_dir / "parts").mkdir(parents=True)
    (lib_dir / "p").mkdir(parents=True)
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))
    with pytest.raises(ldraw.LibraryError):
        ldraw.place_centre("nothing", 0, 0, 0)


def test_size_studs_plates() -> None:
    _require_library()
    assert ldraw.size_studs_plates("3001.dat") == pytest.approx((4.0, 2.0, 3.0))
    assert ldraw.size_studs_plates("3062a.dat") == pytest.approx((1.0, 1.0, 3.0))


def test_studs_count() -> None:
    _require_library()
    assert len(ldraw.studs("3001.dat")) == 8
    assert len(ldraw.studs("3062a.dat")) == 1


def test_part_path_rejects_traversal_and_absolute_names(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    lib_dir = tmp_path / "ldraw"
    (lib_dir / "parts").mkdir(parents=True)
    (lib_dir / "p").mkdir(parents=True)
    (lib_dir / "LDConfig.ldr").write_text("0 LDConfig\n", encoding="utf-8")
    (lib_dir / "parts" / "3001.dat").write_text("0 Brick\n", encoding="utf-8")
    outside = tmp_path / "outside.dat"
    outside.write_text("0 Outside\n", encoding="utf-8")
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))

    assert ldraw.part_path("3001") is not None
    assert ldraw.part_path("../LDConfig.ldr") is None
    assert ldraw.part_path("../outside.dat") is None
    assert ldraw.part_path("sub/../../outside.dat") is None
    assert ldraw.part_path(str(outside)) is None
