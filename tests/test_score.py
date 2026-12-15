"""Tests for buildtest.score."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from buildtest import ldraw
from buildtest import score

pytestmark = pytest.mark.skipif(not os.environ.get("LDRAW_DIR"), reason="LDRAW_DIR is not set")


def _truth_bricks() -> list[score.Brick]:
    o0, m0 = ldraw.place("3031.dat", x=0, y=0, z=0)
    o1, m1 = ldraw.place("3001.dat", x=0, y=1, z=0)
    o2, m2 = ldraw.place("3005.dat", x=0, y=4, z=0)
    o3, m3 = ldraw.place("3005.dat", x=1, y=4, z=0)
    o4, m4 = ldraw.place("3020.dat", x=0, y=7, z=0)
    return [
        score.Brick("3031.dat", 4, o0, m0, 1),
        score.Brick("3001.dat", 1, o1, m1, 1),
        score.Brick("3005.dat", 14, o2, m2, 2),
        score.Brick("3005.dat", 14, o3, m3, 2),
        score.Brick("3020.dat", 2, o4, m4, 3),
    ]


def _write_ldr(path, bricks: list[score.Brick]) -> None:
    lines: list[str] = []
    max_step = max((brick.step for brick in bricks), default=0)
    for step in range(1, max_step + 1):
        for brick in bricks:
            if brick.step != step:
                continue
            coords = [repr(float(v)) for v in brick.origin]
            mat = [repr(float(v)) for v in brick.matrix.ravel()]
            lines.append("1 " + str(brick.colour) + " " + " ".join(coords + mat) + " " + brick.part)
        lines.append("0 STEP")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _setup_dirs(tmp_path, run_bricks: list[score.Brick]):
    model_dir = tmp_path / "model"
    run_dir = tmp_path / "run"
    model_dir.mkdir()
    run_dir.mkdir()
    _write_ldr(model_dir / "truth.ldr", _truth_bricks())
    _write_ldr(run_dir / "build.ldr", run_bricks)
    return model_dir, run_dir


def test_identical_copy(tmp_path):
    model_dir, run_dir = _setup_dirs(tmp_path, _truth_bricks())
    result = score.score_build(model_dir, run_dir)
    for tol in ("4", "8", "20"):
        assert result["by_tolerance"][tol]["right"] == 5
        assert result["by_tolerance"][tol]["of"] == 5
    assert result["mistakes"] == []
    assert result["steps_before_first_mistake"] == 3
    assert result["steps_fully_right"] == {"right": 3, "of": 3}


def test_no_odd_angles_key_for_upright_truth(tmp_path, capsys):
    model_dir, run_dir = _setup_dirs(tmp_path, _truth_bricks())
    result = score.score_build(model_dir, run_dir)
    assert "odd_angles" not in result
    assert score.main([str(model_dir), str(run_dir)]) == 0
    assert "odd angles" not in capsys.readouterr().out


def test_odd_angles_counts(tmp_path, capsys):
    truth = _truth_bricks()
    origin, matrix = ldraw.place("3001.dat", x=6, y=0, z=0, yaw=0, pitch=30)
    truth.append(score.Brick("3001.dat", 1, origin, matrix, 3))
    origin2, matrix2 = ldraw.place("3001.dat", x=12, y=0, z=0, yaw=0, roll=30)
    truth.append(score.Brick("3001.dat", 1, origin2, matrix2, 3))
    model_dir = tmp_path / "model"
    run_dir = tmp_path / "run"
    model_dir.mkdir()
    run_dir.mkdir()
    _write_ldr(model_dir / "truth.ldr", truth)
    run = truth[:-1]
    _write_ldr(run_dir / "build.ldr", run)
    result = score.score_build(model_dir, run_dir)
    assert result["odd_angles"] == {"right": 1, "of": 2}
    assert score.main([str(model_dir), str(run_dir)]) == 0
    assert "odd angles: right 1 of 2" in capsys.readouterr().out


def test_moved_and_turned_90(tmp_path):
    rot_mat = ldraw.Ry(90)
    shift = np.array([40.0, 0.0, 20.0])
    moved = [
        score.Brick(b.part, b.colour, rot_mat @ b.origin + shift, rot_mat @ b.matrix, b.step)
        for b in _truth_bricks()
    ]
    model_dir, run_dir = _setup_dirs(tmp_path, moved)
    result = score.score_build(model_dir, run_dir)
    for tol in ("4", "8", "20"):
        assert result["by_tolerance"][tol]["right"] == 5
    assert result["mistakes"] == []
    assert result["turn"] == 270


def test_one_brick_moved_one_stud(tmp_path):
    bricks = _truth_bricks()
    b = bricks[1]
    bricks[1] = score.Brick(b.part, b.colour, b.origin + np.array([20.0, 0.0, 0.0]), b.matrix, b.step)
    model_dir, run_dir = _setup_dirs(tmp_path, bricks)
    result = score.score_build(model_dir, run_dir)
    assert result["by_tolerance"]["4"]["right"] == 4
    assert len(result["mistakes"]) == 1
    assert result["mistakes"][0]["type"] == "wrong place"
    assert "3001" in result["mistakes"][0]["part"]
    assert result["steps_before_first_mistake"] == 0
    assert result["steps_fully_right"] == {"right": 2, "of": 3}


def test_plate_moved_8_ldu_higher(tmp_path):
    bricks = _truth_bricks()
    b = bricks[0]
    bricks[0] = score.Brick(b.part, b.colour, b.origin - np.array([0.0, 8.0, 0.0]), b.matrix, b.step)
    model_dir, run_dir = _setup_dirs(tmp_path, bricks)
    result = score.score_build(model_dir, run_dir)
    assert result["by_tolerance"]["4"]["right"] == 4
    assert len(result["mistakes"]) == 1
    assert result["mistakes"][0]["type"] == "wrong place"
    assert result["by_tolerance"]["8"]["right"] == 5


def test_wrong_colour(tmp_path):
    bricks = _truth_bricks()
    b = bricks[2]
    bricks[2] = score.Brick(b.part, 4, b.origin, b.matrix, b.step)
    model_dir, run_dir = _setup_dirs(tmp_path, bricks)
    result = score.score_build(model_dir, run_dir)
    assert result["by_tolerance"]["4"]["right_place"] == 5
    assert result["by_tolerance"]["4"]["right"] == 4
    assert len(result["mistakes"]) == 1
    assert result["mistakes"][0]["type"] == "wrong colour"


def test_symmetric_plate_turned_180(tmp_path):
    bricks = _truth_bricks()
    b = bricks[4]
    c = score.centre(b)
    rot_mat = ldraw.Ry(180)
    bricks[4] = score.Brick(b.part, b.colour, rot_mat @ (b.origin - c) + c, rot_mat @ b.matrix, b.step)
    model_dir, run_dir = _setup_dirs(tmp_path, bricks)
    result = score.score_build(model_dir, run_dir)
    assert result["mistakes"] == []
    assert result["by_tolerance"]["4"]["right"] == 5


def test_nonsymmetric_brick_turned_90(tmp_path):
    # 3001 turned 90 degrees is not symmetric (it is 2 by 4).
    bricks = _truth_bricks()
    b = bricks[1]
    c = score.centre(b)
    rot_mat = ldraw.Ry(90)
    bricks[1] = score.Brick(b.part, b.colour, rot_mat @ (b.origin - c) + c, rot_mat @ b.matrix, b.step)
    model_dir, run_dir = _setup_dirs(tmp_path, bricks)
    result = score.score_build(model_dir, run_dir)
    assert len(result["mistakes"]) == 1
    assert result["mistakes"][0]["type"] == "wrong turn"
    assert result["by_tolerance"]["4"]["right"] == 4


def test_only_first_two_steps_built(tmp_path):
    bricks = [b for b in _truth_bricks() if b.step <= 2]
    model_dir, run_dir = _setup_dirs(tmp_path, bricks)
    result = score.score_build(model_dir, run_dir)
    assert len(result["mistakes"]) == 1
    mistake = result["mistakes"][0]
    assert mistake["type"] == "missing"
    assert "3020" in mistake["part"]
    assert mistake["step"] == 3
    assert result["steps_before_first_mistake"] == 2


def test_corrections(tmp_path):
    model_dir, run_dir = _setup_dirs(tmp_path, _truth_bricks())
    attempts = [
        {
            "step": 2,
            "call": 1,
            "placements": [
                {"brick": "3005", "colour": 14, "x": 0, "y": 4, "z": 0, "yaw": 0},
                {"brick": "3005", "colour": 14, "x": 3, "y": 4, "z": 0, "yaw": 0},
            ],
        },
        {
            "step": 2,
            "call": 2,
            "placements": [
                {"brick": "3005", "colour": 14, "x": 0, "y": 4, "z": 0, "yaw": 0},
                {"brick": "3005", "colour": 14, "x": 1, "y": 4, "z": 0, "yaw": 0},
            ],
        },
    ]
    (run_dir / "attempts.json").write_text(json.dumps(attempts), encoding="utf-8")
    result = score.score_build(model_dir, run_dir)
    assert result["corrections"] == {"tried": 1, "fixed": 1, "made_worse": 0, "no_change": 0}


def test_make_script_oracle(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    truth = _truth_bricks()
    _write_ldr(model_dir / "truth.ldr", truth)
    out_file = tmp_path / "oracle.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "buildtest.score",
            str(model_dir),
            "--make-script",
            "--kind",
            "oracle",
            "--seed",
            "1",
            "--out",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["kind"] == "oracle"
    assert [len(step) for step in data["steps"]] == [2, 2, 1]
    flat_placements = [item for step in data["steps"] for item in step]
    for placement, truth_brick in zip(flat_placements, truth):
        origin, matrix = ldraw.place(
            placement["brick"],
            placement["x"],
            placement["y"],
            placement["z"],
            placement["yaw"],
            placement.get("pitch", 0.0),
            placement.get("roll", 0.0),
        )
        assert np.allclose(origin, truth_brick.origin, atol=0.05)
        assert np.allclose(matrix, truth_brick.matrix, atol=1e-5)


def test_make_script_random_seeds(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _write_ldr(model_dir / "truth.ldr", _truth_bricks())
    script_1a = score.make_script(model_dir, "random", seed=1)
    script_1b = score.make_script(model_dir, "random", seed=1)
    script_2 = score.make_script(model_dir, "random", seed=2)
    assert script_1a == script_1b
    assert script_1a != script_2


def test_decompose_round_trip():
    for yaw in range(0, 360, 15):
        for pitch, roll in [(0, 0), (90, 0), (0, 90), (30, 20)]:
            matrix = ldraw.rot(yaw, pitch, roll)
            recovered = ldraw.rot(*score.decompose(matrix))
            assert np.allclose(recovered, matrix, atol=1e-6)


def test_cli_score_and_errors(tmp_path):
    model_dir, run_dir = _setup_dirs(tmp_path, _truth_bricks())
    proc = subprocess.run(
        [sys.executable, "-m", "buildtest.score", str(model_dir), str(run_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert (run_dir / "score.json").is_file()
    assert "tolerance 4: right 5 of 5, right place 5" in proc.stdout

    bad_kind = subprocess.run(
        [sys.executable, "-m", "buildtest.score", str(model_dir), "--make-script", "--kind", "bad", "--out", "x.json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_kind.returncode == 2
    assert len(bad_kind.stderr.strip().splitlines()) == 1

    missing_out = subprocess.run(
        [sys.executable, "-m", "buildtest.score", str(model_dir), "--make-script", "--kind", "oracle"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_out.returncode == 2
    assert len(missing_out.stderr.strip().splitlines()) == 1

    missing_dir = subprocess.run(
        [sys.executable, "-m", "buildtest.score", str(tmp_path / "nope"), str(run_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_dir.returncode == 2
    assert len(missing_dir.stderr.strip().splitlines()) == 1


def test_load_empty_step(tmp_path):
    ldr = tmp_path / "empty_step.ldr"
    o0, m0 = ldraw.place("3005.dat", x=0, y=0, z=0)
    coords = [repr(float(v)) for v in o0]
    mat = [repr(float(v)) for v in m0.ravel()]
    line = "1 14 " + " ".join(coords + mat) + " 3005.dat"
    ldr.write_text("0 comment\n0 STEP\n0 STEP\n" + line + "\n0 STEP\n", encoding="utf-8")
    loaded = score.load_ldr(ldr)
    assert len(loaded) == 1
    assert loaded[0].step == 3


def test_corrections_shifted_and_turned_90(tmp_path):
    rot_mat = ldraw.Ry(90)
    shift = np.array([140.0, 0.0, 0.0])
    moved = [
        score.Brick(b.part, b.colour, rot_mat @ b.origin + shift, rot_mat @ b.matrix, b.step)
        for b in _truth_bricks()
    ]
    moved_dir = tmp_path / "moved_model"
    moved_dir.mkdir()
    _write_ldr(moved_dir / "truth.ldr", moved)
    oracle = score.make_script(moved_dir, "oracle")
    step2_right = oracle["steps"][1]
    step2_wrong = [dict(step2_right[0], colour=4), dict(step2_right[1])]
    model_dir, run_dir = _setup_dirs(tmp_path, moved)
    attempts = [
        {"step": 2, "call": 1, "placements": step2_wrong},
        {"step": 2, "call": 2, "placements": step2_right},
    ]
    (run_dir / "attempts.json").write_text(json.dumps(attempts), encoding="utf-8")
    result = score.score_build(model_dir, run_dir)
    assert result["corrections"] == {"tried": 1, "fixed": 1, "made_worse": 0, "no_change": 0}


def test_corrections_ignores_unbuilt_steps(tmp_path):
    built = [b for b in _truth_bricks() if b.step <= 2]
    model_dir, run_dir = _setup_dirs(tmp_path, built)
    attempts = [
        {
            "step": 2,
            "call": 1,
            "placements": [
                {"brick": "3005", "colour": 14, "x": 0, "y": 4, "z": 0, "yaw": 0},
                {"brick": "3005", "colour": 14, "x": 3, "y": 4, "z": 0, "yaw": 0},
            ],
        },
        {
            "step": 2,
            "call": 2,
            "placements": [
                {"brick": "3005", "colour": 14, "x": 0, "y": 4, "z": 0, "yaw": 0},
                {"brick": "3005", "colour": 14, "x": 1, "y": 4, "z": 0, "yaw": 0},
            ],
        },
        {
            "step": 3,
            "call": 1,
            "placements": [{"brick": "3020", "colour": 4, "x": 0, "y": 7, "z": 0, "yaw": 0}],
        },
        {
            "step": 3,
            "call": 2,
            "placements": [{"brick": "3020", "colour": 2, "x": 0, "y": 7, "z": 0, "yaw": 0}],
        },
    ]
    (run_dir / "attempts.json").write_text(json.dumps(attempts), encoding="utf-8")
    result = score.score_build(model_dir, run_dir)
    assert result["corrections"] == {"tried": 1, "fixed": 1, "made_worse": 0, "no_change": 0}


@pytest.mark.parametrize(
    "payload",
    [
        {"not": "a list"},
        [123],
        [{"step": 1, "call": 1}],
        [{"step": "one", "call": 1, "placements": []}],
        [{"step": True, "call": 1, "placements": []}],
        [{"step": 1, "call": 1, "placements": "bad"}],
        [{"step": 1, "call": 1, "placements": [123]}],
    ],
)
def test_bad_attempts_json_exits_2(tmp_path, payload):
    model_dir, run_dir = _setup_dirs(tmp_path, _truth_bricks())
    (run_dir / "attempts.json").write_text(json.dumps(payload), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "buildtest.score", str(model_dir), str(run_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert proc.stderr.startswith("error: ")
    assert "Traceback" not in proc.stderr
    assert len(proc.stderr.strip().splitlines()) == 1


def test_score_json_written_atomically(tmp_path, monkeypatch):
    model_dir, run_dir = _setup_dirs(tmp_path, _truth_bricks())
    score_file = run_dir / "score.json"
    score_file.write_text('{"old": true}', encoding="utf-8")

    def fail_dump(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(score.json, "dump", fail_dump)
    with pytest.raises(OSError, match="disk full"):
        score.score_build(model_dir, run_dir)
    assert score_file.read_text(encoding="utf-8") == '{"old": true}'
    assert not [p for p in run_dir.iterdir() if p.name.startswith(".score.")]

    monkeypatch.undo()
    score.score_build(model_dir, run_dir)
    assert json.loads(score_file.read_text(encoding="utf-8"))["of"] == 5
    assert not [p for p in run_dir.iterdir() if p.name.startswith(".score.")]


def test_steps_before_first_mistake_later_steps_shifted(tmp_path):
    o5, m5 = ldraw.place("3005.dat", x=0, y=8, z=0)
    truth = _truth_bricks() + [score.Brick("3005.dat", 4, o5, m5, 4)]
    shift = np.array([20.0, 0.0, 0.0])
    shifted = [
        score.Brick(b.part, b.colour, b.origin + shift, b.matrix, b.step) if b.step >= 3 else b
        for b in truth
    ]
    model_dir = tmp_path / "model"
    run_dir = tmp_path / "run"
    model_dir.mkdir()
    run_dir.mkdir()
    _write_ldr(model_dir / "truth.ldr", truth)
    _write_ldr(run_dir / "build.ldr", shifted)
    result = score.score_build(model_dir, run_dir)
    assert result["steps_before_first_mistake"] == 2


def test_corrections_later_steps_shifted(tmp_path):
    truth = [b for b in _truth_bricks() if b.step <= 2]
    for idx in range(5):
        o, m = ldraw.place("3005.dat", x=idx, y=7, z=0)
        truth.append(score.Brick("3005.dat", 2, o, m, 3))
    shift = np.array([100.0, 0.0, 0.0])
    built = [
        score.Brick(b.part, b.colour, b.origin + shift, b.matrix, b.step) if b.step >= 3 else b
        for b in truth
    ]
    model_dir = tmp_path / "model"
    run_dir = tmp_path / "run"
    model_dir.mkdir()
    run_dir.mkdir()
    _write_ldr(model_dir / "truth.ldr", truth)
    _write_ldr(run_dir / "build.ldr", built)
    attempts = [
        {
            "step": 2,
            "call": 1,
            "placements": [
                {"brick": "3005", "colour": 14, "x": 0, "y": 4, "z": 0, "yaw": 0},
                {"brick": "3005", "colour": 14, "x": 3, "y": 4, "z": 0, "yaw": 0},
            ],
        },
        {
            "step": 2,
            "call": 2,
            "placements": [
                {"brick": "3005", "colour": 14, "x": 0, "y": 4, "z": 0, "yaw": 0},
                {"brick": "3005", "colour": 14, "x": 1, "y": 4, "z": 0, "yaw": 0},
            ],
        },
    ]
    (run_dir / "attempts.json").write_text(json.dumps(attempts), encoding="utf-8")
    result = score.score_build(model_dir, run_dir)
    assert result["corrections"] == {"tried": 1, "fixed": 1, "made_worse": 0, "no_change": 0}


def test_joints(tmp_path):
    for name in ("same", "moved", "split", "empty"):
        (tmp_path / name).mkdir()
    model_dir, run_dir = _setup_dirs(tmp_path / "same", _truth_bricks())
    same_res = score.score_build(model_dir, run_dir)
    assert same_res["joints"] == {"right": 6, "of": 6}

    rot_mat = ldraw.Ry(90)
    shift = np.array([40.0, 0.0, 20.0])
    moved = [
        score.Brick(b.part, b.colour, rot_mat @ b.origin + shift, rot_mat @ b.matrix, b.step)
        for b in _truth_bricks()
    ]
    model_dir, run_dir = _setup_dirs(tmp_path / "moved", moved)
    moved_res = score.score_build(model_dir, run_dir)
    assert moved_res["joints"] == {"right": 6, "of": 6}

    seam_shift = np.array([100.0, 0.0, 0.0])
    split = [
        score.Brick(b.part, b.colour, b.origin + seam_shift, b.matrix, b.step) if b.step >= 2 else b
        for b in _truth_bricks()
    ]
    model_dir, run_dir = _setup_dirs(tmp_path / "split", split)
    split_res = score.score_build(model_dir, run_dir)
    assert split_res["joints"] == {"right": 4, "of": 6}

    model_dir, run_dir = _setup_dirs(tmp_path / "empty", [])
    empty_res = score.score_build(model_dir, run_dir)
    assert empty_res["joints"] == {"right": 0, "of": 6}


def test_upside_down_brick_is_not_right(tmp_path):
    bricks = _truth_bricks()
    b = bricks[1]
    c = score.centre(b)
    rot_mat = ldraw.Rx(180)
    bricks[1] = score.Brick(b.part, b.colour, rot_mat @ (b.origin - c) + c, rot_mat @ b.matrix, b.step)
    model_dir, run_dir = _setup_dirs(tmp_path, bricks)
    result = score.score_build(model_dir, run_dir)
    assert result["by_tolerance"]["4"]["right"] == 4
    assert len(result["mistakes"]) == 1
    assert result["mistakes"][0]["type"] == "wrong turn"


def test_tile_without_studs_judged_as_before(tmp_path):
    o0, m0 = ldraw.place("3069b.dat", x=0, y=0, z=0)
    truth = [score.Brick("3069b.dat", 14, o0, m0, 1)]
    c = score.centre(truth[0])
    rot_mat = ldraw.Rx(180)
    flipped = [score.Brick("3069b.dat", 14, rot_mat @ (o0 - c) + c, rot_mat @ m0, 1)]
    model_dir = tmp_path / "model"
    run_dir = tmp_path / "run"
    model_dir.mkdir()
    run_dir.mkdir()
    _write_ldr(model_dir / "truth.ldr", truth)
    _write_ldr(run_dir / "build.ldr", flipped)
    result = score.score_build(model_dir, run_dir)
    assert result["by_tolerance"]["4"]["right"] == 1
    assert result["mistakes"] == []


def test_sideways_brick_in_solution_and_build(tmp_path):
    o0, m0 = ldraw.place("3001.dat", x=0, y=0, z=0, pitch=90)
    truth = [score.Brick("3001.dat", 1, o0, m0, 1)]
    model_dir = tmp_path / "model"
    run_dir = tmp_path / "run"
    model_dir.mkdir()
    run_dir.mkdir()
    _write_ldr(model_dir / "truth.ldr", truth)
    _write_ldr(run_dir / "build.ldr", truth)
    result = score.score_build(model_dir, run_dir)
    assert result["by_tolerance"]["4"]["right"] == 1
    assert result["mistakes"] == []


def test_summary_json_states_and_cli(tmp_path):
    for name in ("missing", "done", "unfinished", "resumed"):
        (tmp_path / name).mkdir()
    model_dir, run_dir = _setup_dirs(tmp_path / "missing", _truth_bricks())
    proc = subprocess.run(
        [sys.executable, "-m", "buildtest.score", str(model_dir), str(run_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    missing_res = json.loads((run_dir / "score.json").read_text(encoding="utf-8"))
    assert missing_res["stop_reason"] is None
    assert missing_res["steps_done"] is None
    assert missing_res["resumes"] is None
    assert missing_res["finished"] is None
    assert "joints: right 6 of 6" in proc.stdout
    assert "UNFINISHED" not in proc.stdout
    assert "resumed" not in proc.stdout

    model_dir, run_dir = _setup_dirs(tmp_path / "done", _truth_bricks())
    (run_dir / "summary.json").write_text(
        json.dumps({"stop_reason": "done", "steps_done": 3, "resumes": 0}),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-m", "buildtest.score", str(model_dir), str(run_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    done_res = json.loads((run_dir / "score.json").read_text(encoding="utf-8"))
    assert done_res["finished"] is True
    assert done_res["stop_reason"] == "done"
    assert done_res["steps_done"] == 3
    assert done_res["resumes"] == 0
    assert "UNFINISHED" not in proc.stdout
    assert "resumed" not in proc.stdout

    model_dir, run_dir = _setup_dirs(tmp_path / "unfinished", _truth_bricks())
    (run_dir / "summary.json").write_text(
        json.dumps({"stop_reason": "max_steps", "steps_done": 2, "resumes": 0}),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-m", "buildtest.score", str(model_dir), str(run_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    unfinished_res = json.loads((run_dir / "score.json").read_text(encoding="utf-8"))
    assert unfinished_res["finished"] is False
    assert "UNFINISHED: stopped after 2 steps (max_steps)" in proc.stdout
    assert "resumed" not in proc.stdout

    model_dir, run_dir = _setup_dirs(tmp_path / "resumed", _truth_bricks())
    (run_dir / "summary.json").write_text(
        json.dumps({"stop_reason": "done", "steps_done": 3, "resumes": 2}),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-m", "buildtest.score", str(model_dir), str(run_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    resumed_res = json.loads((run_dir / "score.json").read_text(encoding="utf-8"))
    assert resumed_res["resumes"] == 2
    assert resumed_res["finished"] is True
    assert "resumed 2 time(s)" in proc.stdout


@pytest.mark.parametrize(
    "raw_text",
    [
        "",
        "{not json",
        "[]",
        json.dumps({"stop_reason": "done"}),
        json.dumps({"stop_reason": "", "steps_done": 1, "resumes": 0}),
        json.dumps({"stop_reason": "done", "steps_done": True, "resumes": 0}),
        json.dumps({"stop_reason": "done", "steps_done": 1, "resumes": -1}),
    ],
)
def test_bad_summary_json_raises_and_exits_2(tmp_path, raw_text):
    model_dir, run_dir = _setup_dirs(tmp_path, _truth_bricks())
    (run_dir / "summary.json").write_text(raw_text, encoding="utf-8")
    with pytest.raises(ValueError, match="summary.json"):
        score.score_build(model_dir, run_dir)
    proc = subprocess.run(
        [sys.executable, "-m", "buildtest.score", str(model_dir), str(run_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert proc.stderr.startswith("error: ")
    assert "summary.json" in proc.stderr
    assert len(proc.stderr.strip().splitlines()) == 1


def test_summary_json_that_is_not_text_names_the_file(tmp_path):
    model_dir, run_dir = _setup_dirs(tmp_path, _truth_bricks())
    (run_dir / "summary.json").write_bytes(b"\xff\xfe{")
    with pytest.raises(ValueError, match="summary.json"):
        score.score_build(model_dir, run_dir)


def test_placement_to_bricks_centre_matches_corner():
    corner, _ = score._placement_to_bricks(
        [{"brick": "3622", "colour": 1, "x": 4, "y": 3, "z": 2, "yaw": 90}], 1
    )
    centre, _ = score._placement_to_bricks(
        [{"brick": "3622", "colour": 1, "x": 4.5, "y": 4.5, "z": 3.5, "yaw": 90, "at": "centre"}], 1
    )
    assert np.allclose(corner[0].origin, centre[0].origin)
    assert np.allclose(corner[0].matrix, centre[0].matrix)
