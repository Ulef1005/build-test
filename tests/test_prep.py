"""Tests for buildtest.prep."""

import json
import os
import zipfile

import numpy as np
from PIL import Image
import pytest

from buildtest import physics
from buildtest import prep
from buildtest import render

requires_ldraw = pytest.mark.skipif(
    not os.environ.get("LDRAW_DIR"),
    reason="LDRAW_DIR is not set",
)


def _write_io(path, model_text: str) -> str:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("model.ldr", model_text)
    return str(path)


def _truth_steps(truth_path) -> list[list[str]]:
    lines = truth_path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("0 ")
    steps: list[list[str]] = []
    current: list[str] = []
    for line in lines[1:]:
        if line == "0 STEP":
            steps.append(current)
            current = []
        else:
            current.append(line)
    assert not current
    return steps


def test_parse_io(tmp_path):
    io_path = _write_io(
        tmp_path / "model.io",
        "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n0 FILE Sub.ldr\n1 1 0 0 0 1 0 0 0 1 0 0 0 1 3005.dat\n",
    )
    sections = prep.parse_io(io_path)
    assert "" in sections
    assert "sub" in sections
    assert len(sections[""]) == 1
    assert len(sections["sub"]) == 1


def test_bad_files(tmp_path, capsys):
    out_dir = tmp_path / "out"
    code = prep.main([str(tmp_path / "missing.io"), "--name", "m", "--out", str(out_dir)])
    assert code == 2
    assert capsys.readouterr().err.strip()

    bad_zip = tmp_path / "bad.io"
    bad_zip.write_text("not a zip", encoding="utf-8")
    code = prep.main([str(bad_zip), "--name", "m", "--out", str(out_dir)])
    assert code == 2
    assert capsys.readouterr().err.strip()

    no_model = tmp_path / "empty.io"
    with zipfile.ZipFile(no_model, "w") as archive:
        archive.writestr("other.txt", "hello")
    code = prep.main([str(no_model), "--name", "m", "--out", str(out_dir)])
    assert code == 2
    assert capsys.readouterr().err.strip()


@requires_ldraw
def test_flatten_order_and_drop(tmp_path, capsys):
    model_text = "\n".join(
        [
            "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat",
            "1 0 100 -24 40 0 0 -1 0 1 0 1 0 0 tray",
            "0 STEP",
            "1 1 0 0 0 1 0 0 0 1 0 0 0 1 3010.dat",
            "0 FILE tray",
            "1 14 20 0 0 1 0 0 0 1 0 0 0 1 3005.dat",
            "0 STEP",
            "1 14 0 0 0 1 0 0 0 1 0 0 0 1 3005.dat",
        ]
    )
    io_path = _write_io(tmp_path / "tray.io", model_text)
    out_dir = tmp_path / "full"
    code = prep.main([io_path, "--name", "demo", "--out", str(out_dir), "--no-pictures"])
    assert code == 0
    stdout = capsys.readouterr().out
    assert "4 bricks in 4 steps (quantity sum 4)" in stdout
    assert not (out_dir / "steps").exists()

    steps = _truth_steps(out_dir / "truth.ldr")
    assert len(steps) == 4
    assert steps[0][0].endswith(" 3005.dat")
    assert "100.0000 -24.0000 60.0000" in steps[0][0]
    assert steps[1][0].endswith(" 3005.dat")
    assert steps[2][0].endswith(" 3001.dat")
    assert steps[3][0].endswith(" 3010.dat")
    truth_text = (out_dir / "truth.ldr").read_text(encoding="utf-8")
    assert "0 FILE" not in truth_text

    drop_dir = tmp_path / "dropped"
    code = prep.main(
        [io_path, "--name", "demo", "--drop", "tray", "--drop", "unused", "--out", str(drop_dir), "--no-pictures"]
    )
    assert code == 0
    drop_steps = _truth_steps(drop_dir / "truth.ldr")
    assert len(drop_steps) == 2
    assert drop_steps[0][0].endswith(" 3001.dat")
    assert drop_steps[1][0].endswith(" 3010.dat")


@requires_ldraw
def test_odd_angles_key_only_when_needed(tmp_path):
    upright = _write_io(
        tmp_path / "upright.io",
        "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n1 4 0 -24 0 0 0 -1 0 1 0 1 0 0 3001.dat\n",
    )
    out_upright = tmp_path / "upright"
    assert prep.main([upright, "--name", "u", "--out", str(out_upright), "--no-pictures"]) == 0
    task = json.loads((out_upright / "task.json").read_text(encoding="utf-8"))
    assert "odd_angles" not in task

    tilted = _write_io(
        tmp_path / "tilted.io",
        "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n"
        "1 4 0 -24 0 0.9397 0.3420 0 -0.3420 0.9397 0 0 0 1 3001.dat\n",
    )
    out_tilted = tmp_path / "tilted"
    assert prep.main([tilted, "--name", "t", "--out", str(out_tilted), "--no-pictures"]) == 0
    task = json.loads((out_tilted / "task.json").read_text(encoding="utf-8"))
    assert task["odd_angles"] is True
    assert list(task)[-1] == "odd_angles"


@requires_ldraw
def test_moved_part(tmp_path):
    io_path = _write_io(
        tmp_path / "moved.io",
        "1 4 0 0 0 1 0 0 0 1 0 0 0 1 10.dat\n",
    )
    out_dir = tmp_path / "moved"
    code = prep.main([io_path, "--name", "moved", "--out", str(out_dir), "--no-pictures"])
    assert code == 0
    truth_text = (out_dir / "truth.ldr").read_text(encoding="utf-8")
    assert "10a.dat" in truth_text
    assert " 10.dat" not in truth_text
    task = json.loads((out_dir / "task.json").read_text(encoding="utf-8"))
    assert task["bricks"][0]["part"] == "10a"


@requires_ldraw
def test_task_json_fields(tmp_path):
    model_text = "\n".join(
        [
            "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat",
            "1 4 40 0 0 1 0 0 0 1 0 0 0 1 3001.dat",
            "1 1 0 -24 0 1 0 0 0 1 0 0 0 1 3005.dat",
        ]
    )
    io_path = _write_io(tmp_path / "task.io", model_text)
    out_dir = tmp_path / "task_out"
    code = prep.main([io_path, "--name", "sample", "--out", str(out_dir), "--no-pictures"])
    assert code == 0
    task = json.loads((out_dir / "task.json").read_text(encoding="utf-8"))
    assert task["name"] == "sample"
    assert task["steps"] == 1
    bricks = task["bricks"]
    assert sum(item["quantity"] for item in bricks) == 3
    assert [item["part"] for item in bricks] == ["3001", "3005"]
    for item in bricks:
        assert "step" not in item
        assert "origin" not in item
        assert "  " not in item["title"]
    assert bricks[0]["size"] == {"studs": [4.0, 2.0], "plates": 3.0}
    assert bricks[0]["quantity"] == 2


@requires_ldraw
def test_unknown_part_exits_without_writing(tmp_path, capsys):
    io_path = _write_io(
        tmp_path / "unknown.io",
        "1 4 0 0 0 1 0 0 0 1 0 0 0 1 9999.dat\n",
    )
    out_dir = tmp_path / "unknown_out"
    code = prep.main([io_path, "--name", "bad", "--out", str(out_dir)])
    assert code == 2
    assert "9999" in capsys.readouterr().err
    assert not (out_dir / "truth.ldr").exists()
    assert not (out_dir / "task.json").exists()


@requires_ldraw
def test_check_held_and_floating(tmp_path, capsys):
    good_text = "\n".join(
        [
            "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3031.dat",
            "1 1 10 -24 10 1 0 0 0 1 0 0 0 1 3005.dat",
        ]
    )
    good_io = _write_io(tmp_path / "good.io", good_text)
    code = prep.main([good_io, "--name", "good", "--out", str(tmp_path / "good"), "--check", "--no-pictures"])
    assert code == 0
    assert "no complaint" in capsys.readouterr().out

    bad_text = "\n".join(
        [
            "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3031.dat",
            "0 STEP",
            "1 1 10 -264 10 1 0 0 0 1 0 0 0 1 3005.dat",
        ]
    )
    bad_io = _write_io(tmp_path / "bad.io", bad_text)
    code = prep.main([bad_io, "--name", "bad", "--out", str(tmp_path / "bad"), "--check", "--no-pictures"])
    assert code == 1
    assert "Step 2" in capsys.readouterr().out


@requires_ldraw
def test_empty_step_removed(tmp_path):
    model_text = "\n".join(
        [
            "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat",
            "0 STEP",
            "1 0 0 0 0 1 0 0 0 1 0 0 0 1 tray",
            "0 STEP",
            "1 1 0 0 0 1 0 0 0 1 0 0 0 1 3010.dat",
            "0 FILE tray",
            "1 14 0 0 0 1 0 0 0 1 0 0 0 1 3005.dat",
        ]
    )
    io_path = _write_io(tmp_path / "empty_step.io", model_text)
    out_dir = tmp_path / "out"
    code = prep.main(
        [io_path, "--name", "empty_step", "--drop", "tray", "--out", str(out_dir), "--no-pictures"]
    )
    assert code == 0
    steps = _truth_steps(out_dir / "truth.ldr")
    assert len(steps) == 2
    assert steps[0][0].endswith(" 3001.dat")
    assert steps[1][0].endswith(" 3010.dat")


@requires_ldraw
def test_no_pictures_flag(tmp_path):
    model_text = "\n".join(
        [
            "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat",
            "0 STEP",
            "1 1 0 -24 0 1 0 0 0 1 0 0 0 1 3005.dat",
        ]
    )
    io_path = _write_io(tmp_path / "plain.io", model_text)
    out_dir = tmp_path / "plain_out"
    code = prep.main([io_path, "--name", "plain", "--out", str(out_dir), "--no-pictures"])
    assert code == 0
    assert (out_dir / "truth.ldr").is_file()
    assert (out_dir / "task.json").is_file()
    assert not (out_dir / "steps").exists()


@requires_ldraw
def test_rerun_cleans_stale_pictures_and_keeps_other_files(tmp_path, monkeypatch):
    two_step_io = _write_io(
        tmp_path / "two.io",
        "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n0 STEP\n1 1 0 -24 0 1 0 0 0 1 0 0 0 1 3005.dat\n",
    )
    one_step_io = _write_io(
        tmp_path / "one.io",
        "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n",
    )
    out_dir = tmp_path / "rerun_out"
    steps_dir = out_dir / "steps"
    steps_dir.mkdir(parents=True)
    Image.new("RGB", (8, 8), (1, 2, 3)).save(steps_dir / "001.png")
    Image.new("RGB", (8, 8), (1, 2, 3)).save(steps_dir / "002.png")
    Image.new("RGB", (8, 8), (1, 2, 3)).save(steps_dir / "extra.png")
    (steps_dir / "notes.txt").write_text("keep", encoding="utf-8")

    class FakeRenderer:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return None

        def render_image(self, ldr_text, view, size):
            return Image.new("RGB", size, (255, 255, 255))

    monkeypatch.setattr(prep.render, "Renderer", FakeRenderer)
    assert prep.main([one_step_io, "--name", "one", "--out", str(out_dir)]) == 0
    assert (steps_dir / "001.png").is_file()
    assert not (steps_dir / "002.png").exists()
    assert (steps_dir / "extra.png").is_file()
    assert (steps_dir / "notes.txt").is_file()
    assert json.loads((out_dir / "task.json").read_text(encoding="utf-8"))["steps"] == 1

    # If picture rendering fails, truth.ldr, task.json and steps/ are not replaced.
    class FailingRenderer(FakeRenderer):
        def render_image(self, ldr_text, view, size):
            raise prep.render.RenderError("boom")

    monkeypatch.setattr(prep.render, "Renderer", FailingRenderer)
    assert prep.main([two_step_io, "--name", "two", "--out", str(out_dir)]) == 2
    assert json.loads((out_dir / "task.json").read_text(encoding="utf-8"))["name"] == "one"
    assert not any(p.name.startswith(".prep-tmp-") for p in out_dir.iterdir())
    assert (steps_dir / "001.png").is_file()
    assert (steps_dir / "extra.png").is_file()

    # Re-running with --no-pictures also clears stale step PNGs.
    Image.new("RGB", (8, 8), (1, 2, 3)).save(steps_dir / "001.png")
    assert prep.main([two_step_io, "--name", "two", "--out", str(out_dir), "--no-pictures"]) == 0
    assert not (steps_dir / "001.png").exists()
    assert (steps_dir / "extra.png").is_file()
    assert json.loads((out_dir / "task.json").read_text(encoding="utf-8"))["steps"] == 2


@requires_ldraw
def test_check_visibility_complaint(tmp_path, capsys, monkeypatch):
    model_text = "\n".join(
        [
            "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3031.dat",
            "0 STEP",
            "1 1 10 -24 10 1 0 0 0 1 0 0 0 1 3005.dat",
            "1 2 30 -24 10 1 0 0 0 1 0 0 0 1 3005.dat",
        ]
    )
    io_path = _write_io(tmp_path / "vis.io", model_text)
    out_dir = tmp_path / "vis_out"
    renderer_starts = 0

    class FakeRenderer:
        def __enter__(self):
            nonlocal renderer_starts
            renderer_starts += 1
            return self

        def __exit__(self, exc_type, exc, traceback):
            return None

        def render_image(self, ldr_text, view, size):
            img = Image.new("RGB", size, (255, 255, 255))
            for line in ldr_text.splitlines():
                if f"1 {prep.VISIBILITY_ALT_COLOUR} " in line and "30.0000 -24.0000 10.0000" not in line:
                    img.paste(Image.new("RGB", (20, 20), (0, 0, 0)), (0, 0))
            return img

    monkeypatch.setattr(prep.render, "Renderer", FakeRenderer)
    code = prep.main([io_path, "--name", "vis", "--out", str(out_dir), "--check"])
    assert code == 1
    assert renderer_starts == 1
    stdout = capsys.readouterr().out
    assert "Step 2: 3005 #3 cannot be seen" in stdout
    assert "3031 #1 cannot be seen" not in stdout
    assert "3005 #2 cannot be seen" not in stdout
    assert "check: 1 complaints" in stdout


@requires_ldraw
def test_failure_on_second_picture_keeps_old_model(tmp_path, monkeypatch):
    one_step_io = _write_io(
        tmp_path / "one.io",
        "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n",
    )
    two_step_io = _write_io(
        tmp_path / "two.io",
        "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n0 STEP\n1 1 0 -24 0 1 0 0 0 1 0 0 0 1 3005.dat\n",
    )
    out_dir = tmp_path / "atomic_out"

    class OkRenderer:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return None

        def render_image(self, ldr_text, view, size):
            return Image.new("RGB", size, (255, 255, 255))

    monkeypatch.setattr(prep.render, "Renderer", OkRenderer)
    assert prep.main([one_step_io, "--name", "one", "--out", str(out_dir)]) == 0

    old_truth = (out_dir / "truth.ldr").read_bytes()
    old_task = (out_dir / "task.json").read_bytes()
    old_steps = {p.name: p.read_bytes() for p in (out_dir / "steps").iterdir()}

    class FailSecondPictureRenderer(OkRenderer):
        def render_image(self, ldr_text, view, size):
            if "0 build after step 2" in ldr_text:
                raise prep.render.RenderError("failed on second picture")
            return super().render_image(ldr_text, view, size)

    monkeypatch.setattr(prep.render, "Renderer", FailSecondPictureRenderer)
    assert prep.main([two_step_io, "--name", "two", "--out", str(out_dir)]) == 2
    assert (out_dir / "truth.ldr").read_bytes() == old_truth
    assert (out_dir / "task.json").read_bytes() == old_task
    assert {p.name: p.read_bytes() for p in (out_dir / "steps").iterdir()} == old_steps
    assert not any(p.name.startswith(".prep-tmp-") for p in out_dir.iterdir())


@requires_ldraw
def test_check_no_pictures_skips_visibility(tmp_path, capsys, monkeypatch):
    model_text = "\n".join(
        [
            "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3031.dat",
            "1 1 10 -24 10 1 0 0 0 1 0 0 0 1 3005.dat",
        ]
    )
    io_path = _write_io(tmp_path / "skip.io", model_text)
    out_dir = tmp_path / "skip_out"

    class ExplodingRenderer:
        def __enter__(self):
            raise AssertionError("Renderer should not run with --no-pictures")

        def __exit__(self, exc_type, exc, traceback):
            return None

    monkeypatch.setattr(prep.render, "Renderer", ExplodingRenderer)
    code = prep.main([io_path, "--name", "skip", "--out", str(out_dir), "--check", "--no-pictures"])
    assert code == 0
    stdout = capsys.readouterr().out
    assert "visibility check skipped" in stdout
    assert "no complaint" in stdout


def test_alt_colour_text_has_colour_headers():
    steps = [
        [physics.Placed(part="3001.dat", colour=4, origin=np.zeros(3), matrix=np.eye(3), step=1, label="3001 #1")],
        [
            physics.Placed(part="3005.dat", colour=1, origin=np.zeros(3), matrix=np.eye(3), step=2, label="3005 #2"),
            physics.Placed(part="3005.dat", colour=2, origin=np.array([20.0, 0.0, 0.0]), matrix=np.eye(3), step=2, label="3005 #3"),
        ],
    ]
    text = prep._step_ldr_with_alt_brick(steps, 2, 0)
    lines = text.splitlines()
    assert prep.VISIBILITY_ALT_COLOUR == "9998"
    assert "0 !COLOUR Test_Pink CODE 9999 VALUE #FF2D95 EDGE #333333" in lines
    assert "0 !COLOUR Test_Green CODE 9998 VALUE #00FF00 EDGE #333333" in lines
    part_lines = [line for line in lines if line.startswith("1 ")]
    assert [line.split()[1] for line in part_lines] == ["4", "9998", "9999"]


@requires_ldraw
def test_step_brick_count_warning(tmp_path, capsys):
    model_15 = "\n".join(f"1 4 {i * 20} 0 0 1 0 0 0 1 0 0 0 1 3005.dat" for i in range(15))
    io_15 = _write_io(tmp_path / "fifteen.io", model_15)
    code = prep.main([io_15, "--name", "fifteen", "--out", str(tmp_path / "out15"), "--no-pictures"])
    assert code == 0
    assert capsys.readouterr().err == ""

    model_16 = "\n".join(f"1 4 {i * 20} 0 0 1 0 0 0 1 0 0 0 1 3005.dat" for i in range(16))
    io_16 = _write_io(tmp_path / "sixteen.io", model_16)
    code = prep.main([io_16, "--name", "sixteen", "--out", str(tmp_path / "out16"), "--no-pictures"])
    assert code == 0
    assert capsys.readouterr().err.strip() == "warning: step 1 adds 16 new bricks (more than 15)"


@requires_ldraw
def test_plan_replace(tmp_path, capsys):
    model_text = "\n".join(
        [
            "1 4 10 20 30 0 0 -1 0 1 0 1 0 0 9999B.DAT",
            "1 1 0 0 0 1 0 0 0 1 0 0 0 1 3005.dat",
        ]
    )
    io_path = _write_io(tmp_path / "replace.io", model_text)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps({"replace": {"9999b": "3001", "3005": "3010"}}),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    code = prep.main([io_path, "--name", "rep", "--plan", str(plan_path), "--out", str(out_dir), "--no-pictures"])
    assert code == 0

    steps = _truth_steps(out_dir / "truth.ldr")
    assert len(steps) == 1
    assert len(steps[0]) == 2
    assert steps[0][0].startswith("1 4 10.0000 20.0000 30.0000 0.0000 0.0000 -1.0000 0.0000 1.0000 0.0000 1.0000 0.0000 0.0000 ")
    assert steps[0][0].endswith(" 3001.dat")
    assert steps[0][1].startswith("1 1 0.0000 0.0000 0.0000 ")
    assert steps[0][1].endswith(" 3010.dat")

    task = json.loads((out_dir / "task.json").read_text(encoding="utf-8"))
    assert [item["part"] for item in task["bricks"]] == ["3001", "3010"]

    bad_plan = tmp_path / "bad_plan.json"
    bad_plan.write_text(json.dumps({"replace": {"9999b": "8888"}}), encoding="utf-8")
    bad_out = tmp_path / "bad_out"
    code = prep.main([io_path, "--name", "badrep", "--plan", str(bad_plan), "--out", str(bad_out), "--no-pictures"])
    assert code == 2
    assert "no shape in the library for part 8888" in capsys.readouterr().err
    assert not (bad_out / "truth.ldr").exists()


@requires_ldraw
def test_plan_steps_regrouping_and_labels(tmp_path):
    model_text = "\n".join(
        [
            "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat",
            "1 1 20 0 0 1 0 0 0 1 0 0 0 1 3005.dat",
            "0 STEP",
            "1 14 0 -24 0 1 0 0 0 1 0 0 0 1 3010.dat",
        ]
    )
    io_path = _write_io(tmp_path / "regroup.io", model_text)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"steps": [[3, 1], [2]]}), encoding="utf-8")
    out_dir = tmp_path / "out"
    code = prep.main([io_path, "--name", "regroup", "--plan", str(plan_path), "--out", str(out_dir), "--no-pictures"])
    assert code == 0

    steps = _truth_steps(out_dir / "truth.ldr")
    assert len(steps) == 2
    assert steps[0][0].endswith(" 3010.dat")
    assert steps[0][1].endswith(" 3001.dat")
    assert steps[1][0].endswith(" 3005.dat")
    task = json.loads((out_dir / "task.json").read_text(encoding="utf-8"))
    assert task["steps"] == 2

    raw_steps = [
        [
            ("3001.dat", 4, np.zeros(3), np.eye(3)),
            ("3005.dat", 1, np.array([20.0, 0.0, 0.0]), np.eye(3)),
        ],
        [("3010.dat", 14, np.array([0.0, -24.0, 0.0]), np.eye(3))],
    ]
    placed = prep._build_placed_steps(prep._regroup_steps(raw_steps, [[3, 1], [2]]))
    assert [(item.step, item.label) for item in placed[0]] == [(1, "3010 #1"), (1, "3001 #2")]
    assert [(item.step, item.label) for item in placed[1]] == [(2, "3005 #3")]


@requires_ldraw
def test_plan_steps_errors(tmp_path, capsys):
    raw_steps = [
        [
            ("3001.dat", 4, np.zeros(3), np.eye(3)),
            ("3005.dat", 1, np.array([20.0, 0.0, 0.0]), np.eye(3)),
        ]
    ]
    with pytest.raises(prep.PrepError, match="missing.*2"):
        prep._regroup_steps(raw_steps, [[1]])
    with pytest.raises(prep.PrepError, match="repeated.*1"):
        prep._regroup_steps(raw_steps, [[1, 1], [2]])
    with pytest.raises(prep.PrepError, match="unknown.*3"):
        prep._regroup_steps(raw_steps, [[1, 2, 3]])
    with pytest.raises(prep.PrepError, match="unknown.*0"):
        prep._regroup_steps(raw_steps, [[0, 1, 2]])
    with pytest.raises(prep.PrepError, match="empty.*2"):
        prep._regroup_steps(raw_steps, [[1], [], [2]])

    io_path = _write_io(
        tmp_path / "err.io",
        "1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n1 1 20 0 0 1 0 0 0 1 0 0 0 1 3005.dat\n",
    )
    plan_path = tmp_path / "bad_steps.json"
    out_dir = tmp_path / "out"
    for bad_steps, expected in (
        ([[1]], "2"),
        ([[1, 1], [2]], "1"),
        ([[1, 2, 9]], "9"),
        ([[1], [], [2]], "empty"),
    ):
        plan_path.write_text(json.dumps({"steps": bad_steps}), encoding="utf-8")
        code = prep.main([io_path, "--name", "err", "--plan", str(plan_path), "--out", str(out_dir), "--no-pictures"])
        assert code == 2
        assert expected in capsys.readouterr().err
        assert not (out_dir / "truth.ldr").exists()


@requires_ldraw
def test_list_output(tmp_path, capsys):
    model_text = "\n".join(
        [
            "1 4 10.34 -24 -0.01 1 0 0 0 1 0 0 0 1 9999.dat",
            "1 0 0 0 0 1 0 0 0 1 0 0 0 1 tray",
            "0 STEP",
            "1 1 20 0 -5.67 1 0 0 0 1 0 0 0 1 3005.dat",
            "0 FILE tray",
            "1 14 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat",
        ]
    )
    io_path = _write_io(tmp_path / "list.io", model_text)
    code = prep.main([io_path, "--drop", "tray", "--list"])
    assert code == 0
    assert capsys.readouterr().out.splitlines() == [
        "1 9999 c4 step 1 10.3 -24.0 0.0",
        "2 3005 c1 step 2 20.0 0.0 -5.7",
    ]

    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps({"replace": {"9999": "3001"}, "steps": [[2], [1]]}),
        encoding="utf-8",
    )
    out_dir = tmp_path / "unused_out"
    code = prep.main([io_path, "--drop", "tray", "--plan", str(plan_path), "--out", str(out_dir), "--list"])
    assert code == 0
    assert capsys.readouterr().out.splitlines() == [
        "1 3001 c4 step 1 10.3 -24.0 0.0",
        "2 3005 c1 step 2 20.0 0.0 -5.7",
    ]
    assert not out_dir.exists()


def test_plan_unknown_key_rejected(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text('{"replaces": {"3005": "3004"}}', encoding="utf-8")
    with pytest.raises(prep.PrepError, match="unknown keys"):
        prep._load_plan(plan)


def test_plan_not_utf8_rejected(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_bytes(b'{"replace": {"\xff": "3004"}}')
    with pytest.raises(prep.PrepError, match="invalid JSON"):
        prep._load_plan(plan)
