"""Tests for buildtest.oneshot using the synthetic two-brick model."""

from __future__ import annotations

import hashlib
import json
import pathlib

from PIL import Image
import pytest

from buildtest import booklet
from buildtest import build
from buildtest import oneshot
from buildtest import score

try:
    from tests.test_build import _make_ldraw_lib, _make_model_dir
except ImportError:  # tests folder is not a package
    from test_build import _make_ldraw_lib, _make_model_dir  # type: ignore[no-redef]

STEP1 = [{"brick": "3001", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}]
STEP2 = [{"brick": "3003", "colour": 1, "x": 1, "z": 0, "y": 3, "yaw": 0}]
TRUTH = (
    "0 truth\n"
    "1 4 40 0 20 1 0 0 0 1 0 0 0 1 3001.dat\n"
    "0 STEP\n"
    "1 1 40 -24 20 1 0 0 0 1 0 0 0 1 3003.dat\n"
    "0 STEP\n"
)


def _fake_render(pdf_path, page: int, dpi: int) -> Image.Image:
    return Image.new("RGB", (40 + page, 30), (page * 10 % 256, 100, 150))


@pytest.fixture
def setup(tmp_path: pathlib.Path, monkeypatch) -> tuple[pathlib.Path, pathlib.Path]:
    monkeypatch.setenv("LDRAW_DIR", str(_make_ldraw_lib(tmp_path)))
    score._sampled_outline.cache_clear()
    model_dir = _make_model_dir(tmp_path)
    (model_dir / "truth.ldr").write_text(TRUTH, encoding="utf-8")
    pdf = tmp_path / "input.dat"
    pdf.write_bytes(b"fake")
    page_map = tmp_path / "pages.json"
    page_map.write_text(json.dumps({"steps": [["1", 4], ["2", 5]], "cover_page": 1}), encoding="utf-8")
    book = tmp_path / "book"
    booklet.make_booklet(pdf, model_dir, page_map, book, render_page=_fake_render)
    yield model_dir, book
    score._sampled_outline.cache_clear()


def test_rules_hash_and_rules_text_unchanged() -> None:
    assert oneshot.rules_sha256(True) != oneshot.rules_sha256(False)
    assert oneshot.rules_text(False) != build.RULES_TEXT
    assert oneshot.rules_text(True) == oneshot.ONE_ANSWER_RULES + "\n" + build.ODD_ANGLES_TEXT
    assert "Each placement is a JSON object:" in oneshot.ONE_ANSWER_RULES
    assert "above the ground.\nThe first brick may go anywhere" in oneshot.ONE_ANSWER_RULES
    assert '"steps"' in oneshot.ONE_ANSWER_RULES
    assert oneshot.rules_sha256(False) == hashlib.sha256(oneshot.ONE_ANSWER_RULES.encode("utf-8")).hexdigest()


def test_make_request(setup) -> None:
    model_dir, book = setup
    content = oneshot.make_request(model_dir, book)
    texts = [p["text"] for p in content if p["type"] == "text"]
    images = [p for p in content if p["type"] == "image_url"]
    assert texts[0].startswith("Rules:\n")
    assert texts[1].startswith("Box of bricks (parts list):\n")
    assert "Picture of the finished model:" in texts
    assert "Booklet pages 4 and 5:" in texts
    assert len(images) == 2  # cover and one booklet image
    assert all(p["image_url"]["url"].startswith("data:image/png;base64,") for p in images)
    assert texts[-1] == "Test steps (2 in all):\nStep 1: 1, page 4\nStep 2: 2, page 5"


def test_parse_answer() -> None:
    assert oneshot.parse_answer('Here you go: {"x": 1} then {"steps": [[], [{"a": 1}]]} done') == [[], [{"a": 1}]]
    assert oneshot.parse_answer("no json at all {") is None
    assert oneshot.parse_answer('{"steps": [1, 2]}') is None
    assert oneshot.parse_answer('{"steps": "x"}') is None


def test_oracle_answer_scores_fully(setup, tmp_path: pathlib.Path) -> None:
    model_dir, book = setup
    answer = json.dumps(score.make_script(model_dir, "oracle"))
    run_dir = tmp_path / "run1"
    summary = oneshot.write_run(model_dir, book, "Sure!\n" + answer, run_dir, "test:llm", {"cost": 0.5})
    assert summary["stop_reason"] == "done"
    assert summary["steps_done"] == 2
    assert summary["errors"] == []
    assert summary["mode"] == "one-answer"
    assert summary["cost"] == 0.5 and summary["tokens_in"] == 0
    assert summary["placed_per_step"] == [1, 1]
    scored = score.score_build(model_dir, run_dir)
    for tol in ("4", "8", "20"):
        assert scored["by_tolerance"][tol]["right"] == scored["by_tolerance"][tol]["of"] == 2
    assert scored["steps_fully_right"] == {"right": 2, "of": 2}
    run_info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run_info["mode"] == "one-answer"
    assert run_info["booklet_sha256"] == booklet.booklet_sha256(book)
    assert run_info["rules_sha256"] == oneshot.rules_sha256(False)
    attempts = json.loads((run_dir / "attempts.json").read_text(encoding="utf-8"))
    assert [(a["step"], a["call"]) for a in attempts] == [(1, 1), (2, 1)]


def test_unknown_brick_keeps_others(setup, tmp_path: pathlib.Path) -> None:
    model_dir, book = setup
    bad = {"brick": "999999", "colour": 4, "x": 0, "z": 0, "y": 0, "yaw": 0}
    answer = json.dumps({"steps": [[bad] + STEP1, STEP2, [STEP1[0]]]})
    summary = oneshot.write_run(model_dir, book, answer, tmp_path / "run", "test:llm")
    assert summary["placed_per_step"] == [1, 1]
    assert len(summary["errors"]) == 1
    assert summary["errors"][0]["step"] == 1 and summary["errors"][0]["index"] == 0
    assert summary["extra_steps"] == 1


def test_no_answer(setup, tmp_path: pathlib.Path) -> None:
    model_dir, book = setup
    summary = oneshot.write_run(model_dir, book, "I cannot do this.", tmp_path / "run", "test:llm")
    assert summary["stop_reason"] == "no_answer"
    assert summary["steps_done"] == 0
    assert summary["placed_per_step"] == [0, 0]


def test_replay_and_refusal(setup, tmp_path: pathlib.Path) -> None:
    model_dir, book = setup
    answer = json.dumps({"steps": [STEP1, STEP2]})
    run_a = tmp_path / "a"
    oneshot.write_run(model_dir, book, answer, run_a, "test:llm")
    with pytest.raises(oneshot.OneShotError):
        oneshot.write_run(model_dir, book, answer, run_a, "test:llm")
    run_b = tmp_path / "b"
    oneshot.write_run(model_dir, book, (run_a / "answer.txt").read_text(encoding="utf-8"), run_b, "test:llm")
    assert (run_a / "build.ldr").read_bytes() == (run_b / "build.ldr").read_bytes()


def test_cli(setup, tmp_path: pathlib.Path, capsys) -> None:
    model_dir, book = setup
    req = tmp_path / "req.json"
    assert oneshot.main(["request", str(model_dir), str(book), "--out", str(req)]) == 0
    assert "content" in json.loads(req.read_text(encoding="utf-8"))
    answer_file = tmp_path / "answer.txt"
    answer_file.write_text(json.dumps({"steps": [STEP1, STEP2]}), encoding="utf-8")
    run_dir = tmp_path / "run"
    rc = oneshot.main(["answer", str(model_dir), str(book), str(answer_file), "--run-dir", str(run_dir), "--llm", "x"])
    assert rc == 0
    assert "stop_reason=done steps=2 placed=2 errors=0" in capsys.readouterr().out
    rc = oneshot.main(["answer", str(model_dir), str(book), str(answer_file), "--run-dir", str(run_dir), "--llm", "x"])
    assert rc == 2


def test_review_guards(setup, tmp_path: pathlib.Path) -> None:
    model_dir, book = setup
    answer = json.dumps({"steps": [STEP1]})
    # a folder with any file in it is refused, not only one with build.ldr
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "run.json").write_text("{}", encoding="utf-8")
    with pytest.raises(oneshot.OneShotError):
        oneshot.write_run(model_dir, book, answer, busy, "test:llm")
    # a short answer says how many steps it answered; bad meta values become 0
    summary = oneshot.write_run(model_dir, book, answer, tmp_path / "short", "test:llm", {"cost": "0.5"})
    assert summary["answered_steps"] == 1
    assert summary["cost"] == 0
    # a booklet with another step count is refused
    data = json.loads((book / "booklet.json").read_text(encoding="utf-8"))
    data["steps"] = data["steps"][:1]
    (book / "booklet.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(oneshot.OneShotError):
        oneshot.make_request(model_dir, book)
    # the request file must stay outside the repository
    assert oneshot.main(["request", str(model_dir), str(book), "--out", str(booklet.REPO_ROOT / "req.json")]) == 2
    assert not (booklet.REPO_ROOT / "req.json").exists()
