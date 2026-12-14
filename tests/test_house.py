"""House model integration test for buildtest.prep."""

import json
import os

import pytest

from buildtest import prep


@pytest.mark.skipif(
    not os.environ.get("BUILDTEST_MODELS") or not os.environ.get("LDRAW_DIR"),
    reason="BUILDTEST_MODELS and LDRAW_DIR must be set",
)
def test_house(tmp_path):
    models_dir = os.environ["BUILDTEST_MODELS"]
    io_path = os.path.join(models_dir, "io", "550-2-back-b.io")
    out_dir = tmp_path / "house"
    code = prep.main(
        [
            io_path,
            "--name",
            "house",
            "--drop",
            "wheelbarrow",
            "--out",
            str(out_dir),
            "--check",
        ]
    )
    assert code == 0
    task = json.loads((out_dir / "task.json").read_text(encoding="utf-8"))
    assert task["steps"] == 16
    assert sum(item["quantity"] for item in task["bricks"]) == 106
