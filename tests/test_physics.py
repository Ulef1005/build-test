"""Tests for buildtest.physics."""

import os
import pathlib

import numpy as np
import pytest

from buildtest import ldraw
from buildtest import physics


def _require_library() -> None:
    if not os.environ.get("LDRAW_DIR"):
        pytest.skip("LDRAW_DIR is not set")


def _make_placed(
    part: str,
    colour: int,
    x: float,
    y: float,
    z: float,
    step: int,
    label: str,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
) -> physics.Placed:
    origin, matrix = ldraw.place(part, x, y, z, yaw, pitch, roll)
    return physics.Placed(part, colour, origin, matrix, step, label)


def test_round_brick_on_plate_is_held() -> None:
    _require_library()
    plate = _make_placed("3031.dat", 15, 0, 0, 0, 1, "plate")
    round_brick = _make_placed("3062a.dat", 1, 2, 1, 2, 2, "round")
    assert plate.origin == pytest.approx(np.array([40.0, -8.0, 40.0]), abs=0.1)
    assert round_brick.origin == pytest.approx(np.array([50.0, -32.0, 50.0]), abs=0.1)
    assert physics.complaints([plate, round_brick]) == []


def test_overlap_reported_once() -> None:
    _require_library()
    first = _make_placed("3001.dat", 4, 0, 0, 0, 1, "brick_a")
    second = _make_placed("3001.dat", 1, 0, 0, 0, 1, "brick_b")
    result = physics.complaints([first, second])
    overlap_msgs = [msg for msg in result if "occupy the same space" in msg]
    assert len(overlap_msgs) == 1


def test_side_by_side_bricks_no_complaints() -> None:
    _require_library()
    plate = _make_placed("3031.dat", 15, 0, 0, 0, 1, "plate")
    left_brick = _make_placed("3005.dat", 4, 0, 1, 0, 2, "left")
    right_brick = _make_placed("3005.dat", 1, 1, 1, 0, 2, "right")
    assert physics.complaints([plate, left_brick, right_brick]) == []


def test_floating_brick_not_held() -> None:
    _require_library()
    plate = _make_placed("3031.dat", 15, 0, 0, 0, 1, "plate")
    floating = _make_placed("3005.dat", 4, 20, 10, 0, 2, "floating")
    result = physics.complaints([plate, floating])
    not_held = [msg for msg in result if "Not held" in msg]
    assert len(not_held) == 1


def test_hinge_contact_and_separation() -> None:
    _require_library()
    holder = _make_placed("3581.dat", 15, 0, 0, 0, 1, "holder")
    attached = physics.Placed("3582.dat", 4, holder.origin.copy(), holder.matrix.copy(), 1, "shutter")
    result_attached = physics.complaints([holder, attached])
    assert not any("Not held" in msg for msg in result_attached)

    far_origin = holder.origin + np.array([200.0, 0.0, 0.0])
    detached = physics.Placed("3582.dat", 4, far_origin, holder.matrix.copy(), 1, "shutter")
    result_detached = physics.complaints([holder, detached])
    assert any("Not held" in msg for msg in result_detached)


def test_check_build_steps() -> None:
    _require_library()
    plate = _make_placed("3031.dat", 15, 0, 0, 0, 1, "plate")
    round_brick = _make_placed("3062a.dat", 1, 2, 1, 2, 2, "round")
    assert physics.check_build([[plate], [round_brick]]) == []

    high_brick = _make_placed("3062a.dat", 1, 2, 4, 2, 2, "round_high")
    result = physics.check_build([[plate], [high_brick]])
    assert len(result) == 1
    assert result[0].startswith("Step 2: Not held")


def test_tilted_and_non_quarter_turn_overlap_skipped(tmp_path: pathlib.Path, monkeypatch) -> None:
    lib_dir = tmp_path / "ldraw"
    (lib_dir / "parts").mkdir(parents=True)
    (lib_dir / "p").mkdir(parents=True)
    (lib_dir / "LDConfig.ldr").write_text("0 !COLOUR Red CODE 4 VALUE #C91A09 EDGE #333333\n", encoding="utf-8")
    (lib_dir / "p" / "stud.dat").write_text(
        "0 Stud\n4 16 -6 0 -6 6 0 -6 6 0 6 -6 0 6\n",
        encoding="utf-8",
    )
    (lib_dir / "parts" / "3001.dat").write_text(
        "0 Brick  2 x  4\n"
        "4 16 -40 0 -20 40 0 -20 40 0 20 -40 0 20\n"
        "4 16 -40 -24 -20 40 -24 -20 40 -24 20 -40 -24 20\n"
        "1 16 0 -24 0 1 0 0 0 1 0 0 0 1 stud.dat\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LDRAW_DIR", str(lib_dir))

    base = _make_placed("3001.dat", 4, 0, 0, 0, 1, "base")
    tilted = _make_placed("3001.dat", 4, 0, 0, 0, 2, "tilted", pitch=30)
    rolled = _make_placed("3001.dat", 4, 0, 0, 0, 2, "rolled", roll=30)
    angled = _make_placed("3001.dat", 4, 0, 0, 0, 2, "angled", yaw=45)
    quarter = _make_placed("3001.dat", 4, 0, 0, 0, 2, "quarter", yaw=90)

    for other in (tilted, rolled, angled):
        assert not any("occupy the same space" in msg for msg in physics.complaints([base, other]))
        assert not any("occupy the same space" in msg for msg in physics.check_build([[base], [other]]))

    assert any("occupy the same space" in msg for msg in physics.complaints([base, quarter]))
    step_msgs = physics.check_build([[base], [quarter]])
    assert any(msg.startswith("Step 2:") and "occupy the same space" in msg for msg in step_msgs)
