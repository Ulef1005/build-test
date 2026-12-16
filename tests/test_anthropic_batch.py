"""Tests for buildtest.anthropic_batch using a fake Anthropic client."""

from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace

from PIL import Image
import pytest

from buildtest import anthropic_batch
from buildtest import booklet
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


class _FakeBatches:
    def __init__(self, parent: _FakeClient) -> None:
        self._parent = parent

    def create(self, *, requests):
        self._parent.create_calls.append(requests)
        return SimpleNamespace(id=self._parent.batch_id)

    def retrieve(self, batch_id: str):
        self._parent.retrieve_calls.append(batch_id)
        return SimpleNamespace(
            id=batch_id,
            processing_status=self._parent.processing_status,
            request_counts=SimpleNamespace(**self._parent.request_counts),
        )

    def results(self, batch_id: str):
        self._parent.results_calls.append(batch_id)
        return iter(self._parent.results_list)


class _FakeMessages:
    def __init__(self, parent: _FakeClient) -> None:
        self._parent = parent
        self.batches = _FakeBatches(parent)

    def count_tokens(self, **kwargs):
        self._parent.count_calls.append(kwargs)
        return SimpleNamespace(input_tokens=self._parent.input_tokens)


class _FakeClient:
    def __init__(
        self,
        *,
        input_tokens: int = 1000,
        batch_id: str = "msgbatch_123",
        processing_status: str = "ended",
        request_counts: dict[str, int] | None = None,
        results_list: list | None = None,
    ) -> None:
        self.input_tokens = input_tokens
        self.batch_id = batch_id
        self.processing_status = processing_status
        self.request_counts = request_counts or {
            "processing": 0,
            "succeeded": 0,
            "errored": 0,
            "canceled": 0,
            "expired": 0,
        }
        self.results_list = results_list or []
        self.count_calls: list[dict] = []
        self.create_calls: list[list[dict]] = []
        self.retrieve_calls: list[str] = []
        self.results_calls: list[str] = []
        self.messages = _FakeMessages(self)


def test_convert_content_parts_and_refusals() -> None:
    parts = [
        {"type": "text", "text": "hello"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
    ]
    blocks = anthropic_batch.convert_content_parts(parts)
    assert blocks == [
        {"type": "text", "text": "hello"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}},
    ]
    with pytest.raises(anthropic_batch.AnthropicBatchError):
        anthropic_batch.convert_content_parts(
            [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}]
        )
    with pytest.raises(anthropic_batch.AnthropicBatchError):
        anthropic_batch.convert_content_parts([{"type": "audio", "data": "x"}])


def test_request_params_keys_and_effort(setup, tmp_path: pathlib.Path, monkeypatch) -> None:
    model_dir, book = setup
    fake = _FakeClient(input_tokens=500)
    monkeypatch.setattr(anthropic_batch, "make_client", lambda: fake)
    state_dir = tmp_path / "state"
    anthropic_batch.submit_batch(
        model_dir,
        book,
        model="claude-sonnet-5-5",
        effort="xhigh",
        runs=2,
        max_cost=5.0,
        state_dir=state_dir,
        max_tokens=16000,
    )
    assert len(fake.create_calls) == 1
    reqs = fake.create_calls[0]
    assert len(reqs) == 2
    for req in reqs:
        params = req["params"]
        assert set(params.keys()) == {"model", "max_tokens", "messages", "output_config"}
        assert params["output_config"] == {"effort": "xhigh"}
        assert params["max_tokens"] == 16000
        assert params["model"] == "claude-sonnet-5-5"
        assert params["messages"][0]["role"] == "user"
    with pytest.raises(anthropic_batch.AnthropicBatchError):
        anthropic_batch.build_requests("claude-sonnet-5-5", "bad/build", [], "low", 100, 1)


def test_cost_refusal_and_estimate_formula(setup, tmp_path: pathlib.Path, monkeypatch) -> None:
    model_dir, book = setup
    # claude-sonnet-5-5: 2.00 / 10.00 per M; 2 * (100000*2 + 64000*10) / 1e6 * 0.5 = 0.84
    assert anthropic_batch.estimate_worst_case("claude-sonnet-5-5", 2, 100_000, 64_000) == pytest.approx(0.84)
    fake = _FakeClient(input_tokens=100_000)
    monkeypatch.setattr(anthropic_batch, "make_client", lambda: fake)
    state_dir = tmp_path / "state_over"
    with pytest.raises(anthropic_batch.AnthropicBatchError):
        anthropic_batch.submit_batch(
            model_dir,
            book,
            model="claude-sonnet-5-5",
            effort="medium",
            runs=2,
            max_cost=0.80,
            state_dir=state_dir,
            max_tokens=64_000,
        )
    assert fake.create_calls == []
    assert not state_dir.exists()


def test_unknown_model_refused_before_any_call(setup, tmp_path: pathlib.Path, monkeypatch) -> None:
    model_dir, book = setup
    fake = _FakeClient()
    monkeypatch.setattr(anthropic_batch, "make_client", lambda: fake)
    with pytest.raises(anthropic_batch.AnthropicBatchError):
        anthropic_batch.submit_batch(
            model_dir,
            book,
            model="claude-unknown-9",
            effort="low",
            runs=1,
            max_cost=10.0,
            state_dir=tmp_path / "state_bad_model",
        )
    assert fake.count_calls == []
    assert fake.create_calls == []


def _succeeded_item(custom_id: str, text: str, in_tok: int = 100, out_tok: int = 50):
    return SimpleNamespace(
        custom_id=custom_id,
        result=SimpleNamespace(
            type="succeeded",
            message=SimpleNamespace(
                stop_reason="end_turn",
                content=[SimpleNamespace(type="text", text=text)],
                usage=SimpleNamespace(
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cache_read_input_tokens=10,
                    cache_creation_input_tokens=20,
                ),
            ),
        ),
    )


def test_collect_out_of_order_keyed_by_custom_id(setup, tmp_path: pathlib.Path, monkeypatch) -> None:
    model_dir, book = setup
    state_dir = tmp_path / "state"
    out_dir = tmp_path / "runs"
    fake = _FakeClient(input_tokens=1000)
    monkeypatch.setattr(anthropic_batch, "make_client", lambda: fake)
    state = anthropic_batch.submit_batch(
        model_dir,
        book,
        model="claude-haiku-5-5",
        effort="low",
        runs=2,
        max_cost=5.0,
        state_dir=state_dir,
    )
    cid1 = state["custom_ids"][0]["custom_id"]
    cid2 = state["custom_ids"][1]["custom_id"]
    ans1 = json.dumps({"steps": [STEP1, STEP2]})
    ans2 = json.dumps({"steps": [[], []]})
    # Return run 2 before run 1 to verify custom_id keying.
    fake.results_list = [_succeeded_item(cid2, ans2), _succeeded_item(cid1, ans1)]
    rc = anthropic_batch.collect_batch(model_dir, book, state_dir, out_dir=out_dir)
    assert rc == 0
    base = out_dir / model_dir.resolve().name / "anthropic-batch_claude-haiku-5-5_low"
    assert (base / "1" / "answer.txt").read_text(encoding="utf-8") == ans1
    assert (base / "2" / "answer.txt").read_text(encoding="utf-8") == ans2
    summary1 = json.loads((base / "1" / "summary.json").read_text(encoding="utf-8"))
    assert summary1["tokens_in"] == 100 and summary1["tokens_out"] == 50
    assert summary1["tokens_cached"] == 10 and summary1["tokens_cache_written"] == 20
    report = json.loads((state_dir / "collect-report.json").read_text(encoding="utf-8"))
    assert report == {"written": [cid2, cid1], "failed": [], "missing": [], "unknown": []}


def test_collect_failures_refusal_errored_expired_return_1(setup, tmp_path: pathlib.Path, monkeypatch) -> None:
    model_dir, book = setup
    state_dir = tmp_path / "state"
    out_dir = tmp_path / "runs"
    fake = _FakeClient(input_tokens=1000)
    monkeypatch.setattr(anthropic_batch, "make_client", lambda: fake)
    state = anthropic_batch.submit_batch(
        model_dir,
        book,
        model="claude-haiku-5-5",
        effort="high",
        runs=3,
        max_cost=5.0,
        state_dir=state_dir,
    )
    cid1, cid2, cid3 = [entry["custom_id"] for entry in state["custom_ids"]]
    fake.results_list = [
        SimpleNamespace(
            custom_id=cid1,
            result=SimpleNamespace(
                type="succeeded",
                message=SimpleNamespace(stop_reason="refusal", content=[], usage=None),
            ),
        ),
        SimpleNamespace(
            custom_id=cid2,
            result=SimpleNamespace(
                type="errored",
                error=SimpleNamespace(
                    type="error",
                    error=SimpleNamespace(type="server_error", message="overloaded"),
                ),
            ),
        ),
        SimpleNamespace(custom_id=cid3, result=SimpleNamespace(type="expired")),
    ]
    rc = anthropic_batch.collect_batch(model_dir, book, state_dir, out_dir=out_dir)
    assert rc == 1
    assert not out_dir.exists()
    report = json.loads((state_dir / "collect-report.json").read_text(encoding="utf-8"))
    assert report["written"] == []
    assert report["missing"] == []
    assert report["unknown"] == []
    assert [f["custom_id"] for f in report["failed"]] == [cid1, cid2, cid3]
    assert [f["type"] for f in report["failed"]] == ["refusal", "errored", "expired"]
    assert "overloaded" in report["failed"][1]["reason"]


def test_collect_while_in_progress_returns_3(setup, tmp_path: pathlib.Path, monkeypatch) -> None:
    model_dir, book = setup
    state_dir = tmp_path / "state"
    out_dir = tmp_path / "runs"
    fake = _FakeClient(input_tokens=1000, processing_status="in_progress")
    monkeypatch.setattr(anthropic_batch, "make_client", lambda: fake)
    anthropic_batch.submit_batch(
        model_dir,
        book,
        model="claude-haiku-5-5",
        effort="low",
        runs=1,
        max_cost=5.0,
        state_dir=state_dir,
    )
    rc = anthropic_batch.collect_batch(model_dir, book, state_dir, out_dir=out_dir)
    assert rc == 3
    assert not out_dir.exists()
    assert not (state_dir / "collect-report.json").exists()
    assert fake.results_calls == []


def test_state_dir_inside_repo_refused(setup, monkeypatch) -> None:
    model_dir, book = setup
    fake = _FakeClient()
    monkeypatch.setattr(anthropic_batch, "make_client", lambda: fake)
    bad_state = booklet.REPO_ROOT / "tests" / "tmp_batch_state_unused"
    with pytest.raises(anthropic_batch.AnthropicBatchError):
        anthropic_batch.submit_batch(
            model_dir,
            book,
            model="claude-haiku-5-5",
            effort="low",
            runs=1,
            max_cost=5.0,
            state_dir=bad_state,
        )
    assert not bad_state.exists()


def test_state_file_has_no_key_and_status_cli_smoke(setup, tmp_path: pathlib.Path, monkeypatch, capsys) -> None:
    model_dir, book = setup
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-secret-value")
    fake = _FakeClient(
        input_tokens=1000,
        processing_status="in_progress",
        request_counts={"processing": 1, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0},
    )
    monkeypatch.setattr(anthropic_batch, "make_client", lambda: fake)
    state_dir = tmp_path / "state"
    anthropic_batch.submit_batch(
        model_dir,
        book,
        model="claude-haiku-5-5",
        effort="low",
        runs=1,
        max_cost=5.0,
        state_dir=state_dir,
    )
    state_text = (state_dir / "state.json").read_text(encoding="utf-8")
    assert "sk-ant" not in state_text
    capsys.readouterr()
    rc = anthropic_batch.main(["status", str(state_dir)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "processing_status: in_progress" in out
    assert "processing: 1" in out
