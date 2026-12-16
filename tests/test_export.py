import json
import os
import pathlib
import re
import stat
import subprocess
import sys

import numpy as np
import pytest

from buildtest import booklet
from buildtest import export
from buildtest import ldraw
from buildtest import render
from buildtest import score

EXPECTED_RUN_KEY_ORDER = [
    "schema",
    "run_id",
    "model_name",
    "provider",
    "model_id",
    "effort",
    "harness_version",
    "scorer_commit",
    "run_date",
    "build_id",
    "pieces_total",
    "fully_right",
    "place_any_colour",
    "joints_right",
    "joints_total",
    "steps_total",
    "steps_before_first_mistake",
    "steps_fully_right",
    "first_mistake_step",
    "cells",
    "verdict",
    "left_out",
    "duration_s",
    "cost",
    "price_basis",
    "attempt",
    "tokens_in",
    "tokens_out",
    "status",
]


_REAL_GIT_OUTPUT = export._git_output


def _fake_git(dirty: bool):
    def fake(args: list[str]) -> str:
        if args[0] == "status":
            return " M buildtest/score.py\n" if dirty else ""
        return "abc1234\n"

    return fake


@pytest.fixture(autouse=True)
def _clean_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(export, "_git_output", _fake_git(False))


def _box_dat(title: str, hx: float, hy: float, hz: float) -> str:
    lines = [
        f"0 {title}",
        f"4 16 {-hx} 0 {-hz} {hx} 0 {-hz} {hx} {hy} {-hz} {-hx} {hy} {-hz}",
        f"4 16 {-hx} 0 {hz} {hx} 0 {hz} {hx} {hy} {hz} {-hx} {hy} {hz}",
        f"4 16 {-hx} 0 {-hz} {-hx} 0 {hz} {-hx} {hy} {hz} {-hx} {hy} {-hz}",
        f"4 16 {hx} 0 {-hz} {hx} 0 {hz} {hx} {hy} {hz} {hx} {hy} {-hz}",
        f"4 16 {-hx} 0 {-hz} {hx} 0 {-hz} {hx} 0 {hz} {-hx} 0 {hz}",
        f"4 16 {-hx} {hy} {-hz} {hx} {hy} {-hz} {hx} {hy} {hz} {-hx} {hy} {hz}",
    ]
    return "\n".join(lines) + "\n"


def _make_ldraw_lib(root: pathlib.Path) -> pathlib.Path:
    lib = root / "ldraw"
    (lib / "parts").mkdir(parents=True)
    (lib / "p").mkdir(parents=True)
    (lib / "LDConfig.ldr").write_text("0 !COLOUR Red CODE 4 VALUE #C91A09 EDGE #333333\n", encoding="utf-8")
    (lib / "parts" / "testbox2x4.dat").write_text(_box_dat("Test Brick 2x4", 40.0, 24.0, 20.0), encoding="utf-8")
    (lib / "parts" / "testbox1x1.dat").write_text(_box_dat("Test Brick 1x1", 10.0, 24.0, 10.0), encoding="utf-8")
    return lib


def _ldr_line(colour: int, origin: np.ndarray, matrix: np.ndarray, part: str) -> str:
    coords = [render._format_num(v) for v in origin]
    mat_vals = [render._format_num(v) for v in matrix.reshape(-1)]
    return f"1 {colour} " + " ".join(coords + mat_vals) + f" {part}"


def _build_synthetic_truth(model_dir: pathlib.Path) -> pathlib.Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    ident = np.eye(3, dtype=float)
    truth_text = "\n".join(
        [
            "0 synthetic truth",
            _ldr_line(4, np.array([0.0, 0.0, 0.0]), ident, "testbox2x4.dat"),
            _ldr_line(1, np.array([60.0, 0.0, 0.0]), ident, "testbox1x1.dat"),
            "0 STEP",
            _ldr_line(14, np.array([0.0, -24.0, 0.0]), ident, "testbox2x4.dat"),
            _ldr_line(2, np.array([0.0, 0.0, 60.0]), ident, "testbox1x1.dat"),
            "",
        ]
    )
    (model_dir / "truth.ldr").write_text(truth_text, encoding="utf-8")
    (model_dir / "task.json").write_text(json.dumps({"name": "Tiny Build", "steps": 2, "bricks": []}), encoding="utf-8")
    return model_dir


def _write_run_dir(
    model_dir: pathlib.Path,
    run_dir: pathlib.Path,
    build_ldr_text: str,
    stop_reason: str = "done",
    seconds: float | int = 0,
    cost: float = 0.25,
    tokens_in: int = 1000,
    tokens_out: int = 200,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "build.ldr").write_text(build_ldr_text, encoding="utf-8")
    summary = {
        "stop_reason": stop_reason,
        "steps_done": 2 if stop_reason == "done" else 1,
        "resumes": 0,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    run_info = {
        "date": "2026-12-16T12:00:00Z",
        "mode": "one-answer",
        "llm": "openrouter:fable-5-2",
        "meta": {
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "tokens_cached": 0,
            "tokens_cache_written": 0,
            "cost": cost,
            "seconds": seconds,
        },
    }
    (run_dir / "run.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    score.score_build(model_dir, run_dir)


def _mixed_run_ldr(turn_deg: float = 0.0, offset: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> str:
    rot = ldraw.Ry(turn_deg)
    shift = np.array(offset, dtype=float)
    specs = [
        (4, np.array([0.0, 0.0, 0.0]), "testbox2x4.dat"),
        (7, np.array([60.0, 0.0, 0.0]), "testbox1x1.dat"),
        (20, np.array([20.0, -24.0, 0.0]), "testbox2x4.dat"),
    ]
    lines = ["0 synthetic build"]
    lines.append(_ldr_line(specs[0][0], rot @ specs[0][1] + shift, rot, specs[0][2]))
    lines.append(_ldr_line(specs[1][0], rot @ specs[1][1] + shift, rot, specs[1][2]))
    lines.append("0 STEP")
    lines.append(_ldr_line(specs[2][0], rot @ specs[2][1] + shift, rot, specs[2][2]))
    return "\n".join(lines) + "\n"


def _perfect_run_ldr() -> str:
    ident = np.eye(3, dtype=float)
    return "\n".join(
        [
            "0 perfect build",
            _ldr_line(4, np.array([0.0, 0.0, 0.0]), ident, "testbox2x4.dat"),
            _ldr_line(1, np.array([60.0, 0.0, 0.0]), ident, "testbox1x1.dat"),
            "0 STEP",
            _ldr_line(14, np.array([0.0, -24.0, 0.0]), ident, "testbox2x4.dat"),
            _ldr_line(2, np.array([0.0, 0.0, 60.0]), ident, "testbox1x1.dat"),
            "",
        ]
    )


def test_export_synthetic_runs_and_moved_ldr(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lib = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib))
    model_dir = _build_synthetic_truth(tmp_path / "prepared" / "tiny-1")

    run1_dir = tmp_path / "runs" / "fable" / "1"
    run2_dir = tmp_path / "runs" / "fable" / "2"
    run3_dir = tmp_path / "runs" / "oracle" / "1"
    _write_run_dir(model_dir, run1_dir, _mixed_run_ldr(), seconds=0, cost=0.12)
    _write_run_dir(
        model_dir,
        run2_dir,
        _mixed_run_ldr(turn_deg=90.0, offset=(100.0, -40.0, 200.0)),
        seconds=14.5,
        cost=0.34,
    )
    _write_run_dir(model_dir, run3_dir, _perfect_run_ldr(), seconds=0, cost=0.50)

    builds_toml = tmp_path / "builds.toml"
    builds_toml.write_text(
        f'''[[build]]
build_id = "tiny-1"
name = "Tiny Build"
model_dir = "{model_dir}"
designer = "Tester"
licence = "CC BY 4.0"
licence_checked = true

[[build.run]]
model_id = "fable-5-2"
model_name = "Fable 5.2"
provider = "Anthropic"
effort = "high"
n = 1
dir = "{run1_dir}"
run_date = "2026-12-16"
price_basis = "batch"

[[build.run]]
model_id = "fable-5-2"
model_name = "Fable 5.2"
provider = "Anthropic"
effort = "high"
n = 2
dir = "{run2_dir}"
run_date = "2026-12-16"
price_basis = "list"

[[build.run]]
model_id = "oracle-1"
model_name = "Oracle 1"
provider = "Mock"
effort = "low"
n = 1
dir = "{run3_dir}"
run_date = "2026-12-16"
price_basis = "batch"
''',
        encoding="utf-8",
    )

    drop_dir = tmp_path / "drop"
    assert export.main(["--out", str(drop_dir), "--builds", str(builds_toml)]) == 0

    builds_json = json.loads((drop_dir / "builds.json").read_text(encoding="utf-8"))
    assert builds_json["schema"] == 1
    assert len(builds_json["builds"]) == 1
    b0 = builds_json["builds"][0]
    assert b0["build_id"] == "tiny-1"
    assert b0["pieces"] == 4
    assert b0["steps"] == 2
    assert b0["designer"] == "Tester"
    assert "picture" not in b0
    assert "sample" not in b0
    assert (drop_dir / "models" / "tiny-1.ldr").read_bytes() == (model_dir / "truth.ldr").read_bytes()

    truth_bricks = score.load_ldr(model_dir / "truth.ldr")
    for suffix, expected_basis, expected_duration in (("1", "batch", None), ("2", "list", 14.5)):
        run_id = f"fable-5-2-tiny-1-{suffix}"
        run_json = json.loads((drop_dir / "runs" / f"{run_id}.json").read_text(encoding="utf-8"))
        assert list(run_json.keys()) == EXPECTED_RUN_KEY_ORDER
        assert run_json["cells"] == "FCXX"
        assert run_json["verdict"] == "FCX"
        assert run_json["left_out"] == [3]
        assert run_json["first_mistake_step"] == 1
        assert run_json["duration_s"] == expected_duration
        assert run_json["cost"] == {"kind": "usd", "usd": 0.12 if suffix == "1" else 0.34}
        assert run_json["price_basis"] == expected_basis
        assert run_json["status"] == "ok"
        assert "processing" not in run_json

        moved_text = (drop_dir / "models" / f"{run_id}.ldr").read_text(encoding="utf-8")
        lines = moved_text.splitlines()
        assert lines[0] == "0 AI-built model (as scored, after best-fit move)"
        assert all("STEP" not in line for line in lines)
        assert len(lines) == 4
        reloaded = score.load_ldr(drop_dir / "models" / f"{run_id}.ldr")
        assert len(reloaded) == 3
        res = score.score_run(truth_bricks, reloaded, 4.0, transform=(0, np.zeros(3, dtype=float)))
        assert res["right"] == run_json["fully_right"]["4"]
        assert res["right_place"] == run_json["place_any_colour"]["4"]

    perfect_json = json.loads((drop_dir / "runs" / "oracle-1-tiny-1-1.json").read_text(encoding="utf-8"))
    assert list(perfect_json.keys()) == EXPECTED_RUN_KEY_ORDER
    assert perfect_json["steps_before_first_mistake"] == perfect_json["steps_total"] == 2
    assert perfect_json["first_mistake_step"] is None
    assert perfect_json["cells"] == "FFFF"
    assert perfect_json["verdict"] == "FFFF"
    assert perfect_json["left_out"] == []


def test_export_refusals(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lib = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib))
    model_dir = _build_synthetic_truth(tmp_path / "prepared" / "tiny-1")

    def _make_manifest(run_dir: pathlib.Path) -> pathlib.Path:
        manifest = tmp_path / f"builds-{run_dir.name}.toml"
        manifest.write_text(
            f'''[[build]]
build_id = "tiny-1"
name = "Tiny Build"
model_dir = "{model_dir}"

[[build.run]]
model_id = "fable-5-2"
model_name = "Fable 5.2"
provider = "Anthropic"
effort = "high"
n = 1
dir = "{run_dir}"
run_date = "2026-12-16"
price_basis = "batch"
''',
            encoding="utf-8",
        )
        return manifest

    good_run = tmp_path / "runs" / "good"
    _write_run_dir(model_dir, good_run, _mixed_run_ldr())
    good_manifest = _make_manifest(good_run)
    inside_repo = booklet.REPO_ROOT / "drop-inside-repo-test"
    with pytest.raises(export.ExportError):
        export.export_builds(good_manifest, inside_repo)
    assert export.main(["--out", str(inside_repo), "--builds", str(good_manifest)]) == 2

    missing_score_run = tmp_path / "runs" / "missing_score"
    _write_run_dir(model_dir, missing_score_run, _mixed_run_ldr())
    (missing_score_run / "score.json").unlink()
    with pytest.raises(export.ExportError):
        export.export_builds(_make_manifest(missing_score_run), tmp_path / "drop-missing-score")

    missing_build_run = tmp_path / "runs" / "missing_build"
    _write_run_dir(model_dir, missing_build_run, _mixed_run_ldr())
    (missing_build_run / "build.ldr").unlink()
    with pytest.raises(export.ExportError):
        export.export_builds(_make_manifest(missing_build_run), tmp_path / "drop-missing-build")

    unfinished_run = tmp_path / "runs" / "unfinished"
    _write_run_dir(model_dir, unfinished_run, _mixed_run_ldr(), stop_reason="no_answer")
    with pytest.raises(export.ExportError):
        export.export_builds(_make_manifest(unfinished_run), tmp_path / "drop-unfinished")

    mismatch_score_run = tmp_path / "runs" / "mismatch_score"
    _write_run_dir(model_dir, mismatch_score_run, _mixed_run_ldr())
    score_data = json.loads((mismatch_score_run / "score.json").read_text(encoding="utf-8"))
    score_data["by_tolerance"]["4"]["right"] = 99
    (mismatch_score_run / "score.json").write_text(json.dumps(score_data, indent=2), encoding="utf-8")
    with pytest.raises(export.ExportError):
        export.export_builds(_make_manifest(mismatch_score_run), tmp_path / "drop-mismatch-score")

    mismatch_placed_run = tmp_path / "runs" / "mismatch_placed"
    _write_run_dir(model_dir, mismatch_placed_run, _mixed_run_ldr())
    placed_data = json.loads((mismatch_placed_run / "score.json").read_text(encoding="utf-8"))
    placed_data["placed"] = 99
    (mismatch_placed_run / "score.json").write_text(json.dumps(placed_data, indent=2), encoding="utf-8")
    with pytest.raises(export.ExportError):
        export.export_builds(_make_manifest(mismatch_placed_run), tmp_path / "drop-mismatch-placed")


def _setup_good_run(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> tuple[pathlib.Path, pathlib.Path]:
    lib = _make_ldraw_lib(tmp_path)
    monkeypatch.setenv("LDRAW_DIR", str(lib))
    model_dir = _build_synthetic_truth(tmp_path / "prepared" / "tiny-1")
    run_dir = tmp_path / "runs" / "good"
    _write_run_dir(model_dir, run_dir, _mixed_run_ldr())
    return model_dir, run_dir


def _run_block(model_id: str, n: int, run_dir: pathlib.Path, extra: str = 'price_basis = "batch"') -> str:
    return f'''
[[build.run]]
model_id = "{model_id}"
model_name = "Some Model"
provider = "Mock"
effort = "high"
n = {n}
dir = "{run_dir}"
run_date = "2026-12-16"
{extra}
'''


def _build_block(build_id: str, model_dir: pathlib.Path, run_blocks: list[str], extra: str = "") -> str:
    head = f'''
[[build]]
build_id = "{build_id}"
name = "Tiny Build"
model_dir = "{model_dir}"
{extra}
'''
    return head + "".join(run_blocks)


def _write_manifest(tmp_path: pathlib.Path, text: str) -> pathlib.Path:
    manifest = tmp_path / "manifest.toml"
    manifest.write_text(text, encoding="utf-8")
    return manifest


def test_duplicate_ids_refused_before_any_write(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, run_dir = _setup_good_run(tmp_path, monkeypatch)
    drop = tmp_path / "drop"

    same_run = _write_manifest(
        tmp_path,
        _build_block("tiny-1", model_dir, [_run_block("m-a", 1, run_dir), _run_block("m-a", 1, run_dir)]),
    )
    with pytest.raises(export.ExportError, match="m-a-tiny-1-1"):
        export.export_builds(same_run, drop)
    assert not drop.exists()

    same_build = _write_manifest(
        tmp_path,
        _build_block("tiny-1", model_dir, []) + _build_block("tiny-1", model_dir, []),
    )
    with pytest.raises(export.ExportError, match="duplicate build_id tiny-1"):
        export.export_builds(same_build, drop)
    assert not drop.exists()

    run_equals_build = _write_manifest(
        tmp_path,
        _build_block("tiny-1", model_dir, [_run_block("m-a", 1, run_dir)]) + _build_block("m-a-tiny-1-1", model_dir, []),
    )
    with pytest.raises(export.ExportError, match="m-a-tiny-1-1"):
        export.export_builds(run_equals_build, drop)
    assert not drop.exists()


def test_out_must_be_empty_or_missing(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, run_dir = _setup_good_run(tmp_path, monkeypatch)
    manifest = _write_manifest(tmp_path, _build_block("tiny-1", model_dir, [_run_block("m-a", 1, run_dir)]))

    full = tmp_path / "full-drop"
    full.mkdir()
    (full / "old.txt").write_text("old", encoding="utf-8")
    with pytest.raises(export.ExportError, match="full-drop"):
        export.export_builds(manifest, full)
    assert [p.name for p in full.iterdir()] == ["old.txt"]

    empty = tmp_path / "empty-drop"
    empty.mkdir()
    export.export_builds(manifest, empty)
    assert (empty / "builds.json").is_file()

    missing = tmp_path / "missing-drop"
    export.export_builds(manifest, missing)
    assert (missing / "builds.json").is_file()

    only_ds_store = tmp_path / "ds-store-drop"
    only_ds_store.mkdir()
    (only_ds_store / ".DS_Store").write_text("junk", encoding="utf-8")
    export.export_builds(manifest, only_ds_store)
    assert (only_ds_store / "builds.json").is_file()

    other_dot_file = tmp_path / "dot-file-drop"
    other_dot_file.mkdir()
    (other_dot_file / ".hidden").write_text("x", encoding="utf-8")
    with pytest.raises(export.ExportError, match="dot-file-drop"):
        export.export_builds(manifest, other_dot_file)
    assert not (other_dot_file / "builds.json").exists()


def test_case_insensitive_id_collisions_refused(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, run_dir = _setup_good_run(tmp_path, monkeypatch)
    drop = tmp_path / "drop"

    same_build = _write_manifest(
        tmp_path,
        _build_block("House-1", model_dir, []) + _build_block("house-1", model_dir, []),
    )
    with pytest.raises(export.ExportError, match="duplicate build_id"):
        export.export_builds(same_build, drop)
    assert not drop.exists()

    same_run = _write_manifest(
        tmp_path,
        _build_block("tiny-1", model_dir, [_run_block("m-a", 1, run_dir), _run_block("M-A", 1, run_dir)]),
    )
    with pytest.raises(export.ExportError, match="duplicate run_id"):
        export.export_builds(same_run, drop)
    assert not drop.exists()

    run_equals_build = _write_manifest(
        tmp_path,
        _build_block("tiny-1", model_dir, [_run_block("m-a", 1, run_dir)]) + _build_block("M-A-Tiny-1-1", model_dir, []),
    )
    with pytest.raises(export.ExportError, match="equals build_id"):
        export.export_builds(run_equals_build, drop)
    assert not drop.exists()


def test_ranges_refused(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, _ = _setup_good_run(tmp_path, monkeypatch)
    drop = tmp_path / "drop"

    steps_run = tmp_path / "runs" / "steps-high"
    _write_run_dir(model_dir, steps_run, _mixed_run_ldr())
    score_path = steps_run / "score.json"
    score_data = json.loads(score_path.read_text(encoding="utf-8"))
    score_data["steps_before_first_mistake"] = score_data["steps_fully_right"]["of"] + 1
    score_path.write_text(json.dumps(score_data), encoding="utf-8")
    manifest = _write_manifest(tmp_path, _build_block("tiny-1", model_dir, [_run_block("m-a", 1, steps_run)]))
    with pytest.raises(export.ExportError, match="score.json.*steps_before_first_mistake"):
        export.export_builds(manifest, drop)
    assert not drop.exists()

    bad_meta = {
        "cost": {"cost": -0.5},
        "tokens_in": {"tokens_in": -1},
        "tokens_out": {"tokens_out": -1},
        "seconds": {"seconds": -2.0},
    }
    for name, kwargs in bad_meta.items():
        bad_run = tmp_path / "runs" / f"negative-{name}"
        _write_run_dir(model_dir, bad_run, _mixed_run_ldr(), **kwargs)
        manifest = _write_manifest(tmp_path, _build_block("tiny-1", model_dir, [_run_block("m-a", 1, bad_run)]))
        with pytest.raises(export.ExportError, match=f"meta.{name}"):
            export.export_builds(manifest, drop)
        assert not drop.exists()


def _export_with_extra(tmp_path: pathlib.Path, model_dir: pathlib.Path, run_dir: pathlib.Path, extra: str) -> pathlib.Path:
    manifest = _write_manifest(
        tmp_path,
        _build_block("tiny-1", model_dir, [_run_block("m-a", 1, run_dir, 'price_basis = "batch"\n' + extra)]),
    )
    drop = tmp_path / "drop"
    export.export_builds(manifest, drop)
    return drop / "runs" / "m-a-tiny-1-1.json"


def test_attempt_defaults_to_one(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, run_dir = _setup_good_run(tmp_path, monkeypatch)
    run_path = _export_with_extra(tmp_path, model_dir, run_dir, "")
    run_json = json.loads(run_path.read_text(encoding="utf-8"))
    assert run_json["attempt"] == 1
    assert "repeat_reason" not in run_json
    assert "repeat_extra_usd" not in run_json
    assert list(run_json.keys()) == EXPECTED_RUN_KEY_ORDER


def test_attempt_two_with_repeat_fields(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, run_dir = _setup_good_run(tmp_path, monkeypatch)
    extra = 'attempt = 2\nrepeat_reason = "provider timeout"\nrepeat_extra_usd = 0.75'
    run_path = _export_with_extra(tmp_path, model_dir, run_dir, extra)
    run_json = json.loads(run_path.read_text(encoding="utf-8"))
    keys = list(run_json.keys())
    after_basis = keys[keys.index("price_basis") + 1 : keys.index("price_basis") + 4]
    assert after_basis == ["attempt", "repeat_reason", "repeat_extra_usd"]
    assert run_json["attempt"] == 2
    assert run_json["repeat_reason"] == "provider timeout"
    assert run_json["repeat_extra_usd"] == 0.75
    assert run_json["cost"] == {"kind": "usd", "usd": 0.25}


def test_attempt_repeat_fields_refused(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, run_dir = _setup_good_run(tmp_path, monkeypatch)
    drop = tmp_path / "drop"
    bad_extras = {
        "missing extra usd": 'attempt = 2\nrepeat_reason = "timeout"',
        "missing reason": "attempt = 2\nrepeat_extra_usd = 0.5",
        "reason on attempt 1": 'repeat_reason = "timeout"',
        "extra usd on attempt 1": "repeat_extra_usd = 0.5",
        "negative extra usd": 'attempt = 2\nrepeat_reason = "timeout"\nrepeat_extra_usd = -0.5',
        "nan extra usd": 'attempt = 2\nrepeat_reason = "timeout"\nrepeat_extra_usd = nan',
        "attempt zero": "attempt = 0",
    }
    for label, extra in bad_extras.items():
        manifest = _write_manifest(
            tmp_path,
            _build_block("tiny-1", model_dir, [_run_block("m-a", 1, run_dir, 'price_basis = "batch"\n' + extra)]),
        )
        with pytest.raises(export.ExportError, match="tiny-1 run entry 1"):
            export.export_builds(manifest, drop)
        assert not drop.exists(), label


def test_metadata_types_refused(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, run_dir = _setup_good_run(tmp_path, monkeypatch)
    drop = tmp_path / "drop"
    run_block = _run_block("m-a", 1, run_dir)

    bad_builds = {
        "licence_checked": "licence_checked = 2026-12-16",
        "designer": "designer = [1, 2]",
        "source": "source = { a = 1 }",
    }
    for key, line in bad_builds.items():
        manifest = _write_manifest(tmp_path, _build_block("tiny-1", model_dir, [run_block], line))
        with pytest.raises(export.ExportError, match=f"tiny-1.*{key}"):
            export.export_builds(manifest, drop)
        assert not drop.exists()

    bad_run = _write_manifest(
        tmp_path,
        _build_block("tiny-1", model_dir, [_run_block("m-a", 1, run_dir, 'price_basis = "batch"\nstamp = 2026-12-16T10:00:00')]),
    )
    with pytest.raises(export.ExportError, match="stamp"):
        export.export_builds(bad_run, drop)
    assert not drop.exists()


def test_non_finite_numbers_refused(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, run_dir = _setup_good_run(tmp_path, monkeypatch)
    drop = tmp_path / "drop"

    shift_run = tmp_path / "runs" / "nan-shift"
    _write_run_dir(model_dir, shift_run, _mixed_run_ldr())
    score_path = shift_run / "score.json"
    score_data = json.loads(score_path.read_text(encoding="utf-8"))
    score_data["shift"] = [float("nan"), 0.0, 0.0]
    score_path.write_text(json.dumps(score_data), encoding="utf-8")
    manifest = _write_manifest(tmp_path, _build_block("tiny-1", model_dir, [_run_block("m-a", 1, shift_run)]))
    shift_message = re.escape("'shift' must be a 3-element list of finite numbers")
    with pytest.raises(export.ExportError, match=shift_message):
        export.export_builds(manifest, drop)
    assert not drop.exists()

    cost_run = tmp_path / "runs" / "nan-cost"
    _write_run_dir(model_dir, cost_run, _mixed_run_ldr(), cost=float("nan"))
    manifest = _write_manifest(tmp_path, _build_block("tiny-1", model_dir, [_run_block("m-a", 1, cost_run)]))
    with pytest.raises(export.ExportError, match="cost"):
        export.export_builds(manifest, drop)
    assert not drop.exists()

    manifest = _write_manifest(
        tmp_path,
        _build_block("tiny-1", model_dir, [_run_block("m-a", 1, run_dir)], "random_baseline = nan"),
    )
    with pytest.raises(export.ExportError, match="random_baseline"):
        export.export_builds(manifest, drop)
    assert not drop.exists()

    target = tmp_path / "guard.json"
    with pytest.raises(export.ExportError):
        export._atomic_write_json(target, {"value": float("nan")})
    assert not target.exists()


def test_price_basis_has_no_default(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, run_dir = _setup_good_run(tmp_path, monkeypatch)
    drop = tmp_path / "drop"
    for extra in ("", 'price_basis = "standard"'):
        manifest = _write_manifest(tmp_path, _build_block("tiny-1", model_dir, [_run_block("m-a", 1, run_dir, extra)]))
        with pytest.raises(export.ExportError, match="tiny-1 run entry 1"):
            export.export_builds(manifest, drop)
        assert not drop.exists()


def test_dirty_tree_refused_unless_allowed(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, run_dir = _setup_good_run(tmp_path, monkeypatch)
    manifest = _write_manifest(tmp_path, _build_block("tiny-1", model_dir, [_run_block("m-a", 1, run_dir)]))
    monkeypatch.setattr(export, "_git_output", _fake_git(True))

    drop = tmp_path / "drop"
    with pytest.raises(export.ExportError, match="uncommitted"):
        export.export_builds(manifest, drop)
    assert not drop.exists()

    assert export.main(["--out", str(drop), "--builds", str(manifest), "--allow-dirty"]) == 0
    run_json = json.loads((drop / "runs" / "m-a-tiny-1-1.json").read_text(encoding="utf-8"))
    assert run_json["scorer_commit"] == "abc1234+dirty"


def test_run_mode_must_be_one_answer(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, run_dir = _setup_good_run(tmp_path, monkeypatch)
    run_json_path = run_dir / "run.json"
    run_info = json.loads(run_json_path.read_text(encoding="utf-8"))
    run_info["mode"] = "build"
    run_json_path.write_text(json.dumps(run_info), encoding="utf-8")
    manifest = _write_manifest(tmp_path, _build_block("tiny-1", model_dir, [_run_block("m-a", 1, run_dir)]))
    drop = tmp_path / "drop"
    with pytest.raises(export.ExportError, match="run.json"):
        export.export_builds(manifest, drop)
    assert not drop.exists()


def test_truth_with_zero_bricks_refused(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, run_dir = _setup_good_run(tmp_path, monkeypatch)
    (model_dir / "truth.ldr").write_text("0 nothing here\n", encoding="utf-8")
    manifest = _write_manifest(tmp_path, _build_block("tiny-1", model_dir, []))
    drop = tmp_path / "drop"
    with pytest.raises(export.ExportError, match="tiny-1"):
        export.export_builds(manifest, drop)
    assert not drop.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits are not meaningful on Windows")
def test_existing_drop_folder_keeps_its_mode(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, run_dir = _setup_good_run(tmp_path, monkeypatch)
    manifest = _write_manifest(tmp_path, _build_block("tiny-1", model_dir, [_run_block("m-a", 1, run_dir)]))
    drop = tmp_path / "drop"
    drop.mkdir()
    os.chmod(drop, 0o700)
    export.export_builds(manifest, drop)
    assert stat.S_IMODE(drop.stat().st_mode) == 0o700
    assert (drop / "builds.json").is_file()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits are not meaningful on Windows")
def test_drop_permissions(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, run_dir = _setup_good_run(tmp_path, monkeypatch)
    manifest = _write_manifest(tmp_path, _build_block("tiny-1", model_dir, [_run_block("m-a", 1, run_dir)]))
    drop = tmp_path / "drop"
    old_umask = os.umask(0o077)
    try:
        export.export_builds(manifest, drop)
    finally:
        os.umask(old_umask)
    assert stat.S_IMODE(drop.stat().st_mode) == 0o755
    file_count = 0
    for path in drop.rglob("*"):
        mode = stat.S_IMODE(path.stat().st_mode)
        if path.is_dir():
            assert mode == 0o755, path
        else:
            assert mode == 0o644, path
            file_count += 1
    assert file_count == 4


def test_interrupted_write_leaves_out_untouched(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, run_dir = _setup_good_run(tmp_path, monkeypatch)
    manifest = _write_manifest(tmp_path, _build_block("tiny-1", model_dir, [_run_block("m-a", 1, run_dir)]))
    drop = tmp_path / "drop"
    real_write = export._atomic_write_bytes
    calls: list[pathlib.Path] = []

    def failing_write(path: pathlib.Path, data: bytes) -> None:
        if calls:
            raise OSError("simulated disk failure")
        calls.append(path)
        real_write(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(export, "_atomic_write_bytes", failing_write)
        with pytest.raises(OSError, match="simulated"):
            export.export_builds(manifest, drop)
    assert len(calls) == 1
    assert not drop.exists() or list(drop.iterdir()) == []
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []

    export.export_builds(manifest, drop)
    assert (drop / "builds.json").is_file()
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_unknown_keys_refused(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir, run_dir = _setup_good_run(tmp_path, monkeypatch)
    drop = tmp_path / "drop"

    build_typo = _write_manifest(
        tmp_path,
        _build_block("tiny-1", model_dir, [_run_block("m-a", 1, run_dir)], "licence_chekced = true"),
    )
    with pytest.raises(export.ExportError, match=r"licence_chekced.*\[\[build\]\]"):
        export.export_builds(build_typo, drop)
    assert not drop.exists()

    run_typo = _write_manifest(
        tmp_path,
        _build_block("tiny-1", model_dir, [_run_block("m-a", 1, run_dir, 'price_basis = "batch"\nefort = "low"')]),
    )
    with pytest.raises(export.ExportError, match=r"efort.*\[\[build\.run\]\]"):
        export.export_builds(run_typo, drop)
    assert not drop.exists()


def _run_git(repo: pathlib.Path, args: list[str]) -> None:
    env = dict(os.environ)
    env["GIT_AUTHOR_NAME"] = "Test Author"
    env["GIT_AUTHOR_EMAIL"] = "author@example.invalid"
    env["GIT_COMMITTER_NAME"] = "Test Committer"
    env["GIT_COMMITTER_EMAIL"] = "committer@example.invalid"
    subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)


def test_scorer_commit_with_real_git(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "throwaway-repo"
    (repo / "buildtest").mkdir(parents=True)
    tracked = repo / "buildtest" / "tracked.py"
    tracked.write_text("VALUE = 1\n", encoding="utf-8")
    _run_git(repo, ["init", "-q"])
    _run_git(repo, ["add", "buildtest/tracked.py"])
    _run_git(repo, ["-c", "commit.gpgsign=false", "commit", "-q", "-m", "first"])
    monkeypatch.setattr(booklet, "REPO_ROOT", repo)
    monkeypatch.setattr(export, "_git_output", _REAL_GIT_OUTPUT)
    short_hash = _REAL_GIT_OUTPUT(["rev-parse", "--short", "HEAD"]).strip()
    assert short_hash

    assert export._scorer_commit() == short_hash

    tracked.write_text("VALUE = 2\n", encoding="utf-8")
    with pytest.raises(export.ExportError, match="uncommitted"):
        export._scorer_commit()
    assert export._scorer_commit(allow_dirty=True) == short_hash + "+dirty"
    assert export._scorer_commit(allow_dirty=True).endswith("+dirty")

    _run_git(repo, ["checkout", "--", "buildtest/tracked.py"])
    (repo / "buildtest" / "untracked.py").write_text("VALUE = 3\n", encoding="utf-8")
    assert export._scorer_commit() == short_hash
