"""Anthropic Message Batches caller for one-answer runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import sys
import time
from typing import Any

from buildtest import booklet as booklet_mod
from buildtest import build
from buildtest import ldraw
from buildtest import oneshot

# USD per million tokens, list prices (checked 2026-12-16): (input, output).
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
BATCH_DISCOUNT = 0.5
CACHE_READ_MULTIPLIER = 0.10
CACHE_WRITE_MULTIPLIER = 1.25
VALID_EFFORTS = ("low", "medium", "high", "xhigh", "max")
CUSTOM_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}\Z")
_PNG_DATA_URL_PREFIX = "data:image/png;base64,"


class AnthropicBatchError(Exception):
    """Raised when an Anthropic batch operation cannot be completed."""


def make_client() -> Any:
    """Create and return an Anthropic SDK client using ANTHROPIC_API_KEY."""
    try:
        import anthropic
    except ImportError as exc:
        raise AnthropicBatchError(
            "anthropic package is missing; install the extra with: pip install -e .[batch]"
        ) from exc
    return anthropic.Anthropic()


def _model_prices(model: str) -> tuple[float, float]:
    prices = MODEL_PRICES.get(model)
    if prices is None:
        known = ", ".join(sorted(MODEL_PRICES))
        raise AnthropicBatchError(f"unknown Anthropic model {model!r}; expected one of: {known}")
    return prices


def convert_content_parts(parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI-style content parts into Anthropic content blocks."""
    blocks: list[dict[str, Any]] = []
    for part in parts:
        if not isinstance(part, dict):
            raise AnthropicBatchError(f"content part must be a mapping, got {type(part).__name__}")
        part_type = part.get("type")
        if part_type == "text":
            text = part.get("text")
            if not isinstance(text, str):
                raise AnthropicBatchError("text content part must include string 'text'")
            blocks.append({"type": "text", "text": text})
        elif part_type == "image_url":
            image_url = part.get("image_url")
            url = image_url.get("url") if isinstance(image_url, dict) else None
            if not isinstance(url, str) or not url.startswith(_PNG_DATA_URL_PREFIX):
                raise AnthropicBatchError("only PNG base64 data URLs are supported for image_url parts")
            data = url[len(_PNG_DATA_URL_PREFIX) :]
            if not data:
                raise AnthropicBatchError("PNG data URL has empty image payload")
            blocks.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": data},
                }
            )
        else:
            raise AnthropicBatchError(f"unsupported content part type: {part_type!r}")
    return blocks


def estimate_worst_case(model: str, runs: int, input_tokens: int, max_tokens: int) -> float:
    """Compute worst-case USD batch cost for identical runs."""
    input_price, output_price = _model_prices(model)
    per_run = input_tokens * input_price + max_tokens * output_price
    return runs * per_run / 1_000_000.0 * BATCH_DISCOUNT


def compute_cost(
    model: str,
    tokens_in: int,
    tokens_out: int,
    tokens_cached: int = 0,
    tokens_cache_written: int = 0,
) -> float:
    """Compute batch USD cost from response usage token counts."""
    input_price, output_price = _model_prices(model)
    total = (
        tokens_in * input_price
        + tokens_out * output_price
        + tokens_cached * input_price * CACHE_READ_MULTIPLIER
        + tokens_cache_written * input_price * CACHE_WRITE_MULTIPLIER
    )
    return total / 1_000_000.0 * BATCH_DISCOUNT


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _usage_int(usage: Any, key: str) -> int:
    if usage is None:
        return 0
    value = _field(usage, key, 0)
    if value is None or isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _validate_custom_id(custom_id: str) -> str:
    if not CUSTOM_ID_RE.fullmatch(custom_id):
        raise AnthropicBatchError(
            f"invalid custom_id {custom_id!r}: must match ^[a-zA-Z0-9_-]{{1,64}}$"
        )
    return custom_id


def build_requests(
    model: str,
    build_name: str,
    blocks: list[dict[str, Any]],
    effort: str,
    max_tokens: int,
    runs: int,
) -> list[dict[str, Any]]:
    """Build the Anthropic batch request list for runs 1..N."""
    _model_prices(model)
    if effort not in VALID_EFFORTS:
        raise AnthropicBatchError(f"invalid effort {effort!r}; expected one of: {', '.join(VALID_EFFORTS)}")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise AnthropicBatchError(f"max_tokens must be a positive integer, got {max_tokens!r}")
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise AnthropicBatchError(f"runs must be a positive integer, got {runs!r}")
    requests: list[dict[str, Any]] = []
    for run_num in range(1, runs + 1):
        custom_id = _validate_custom_id(f"{model}-{build_name}-run{run_num}")
        params = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": blocks}],
            "output_config": {"effort": effort},
        }
        requests.append({"custom_id": custom_id, "params": params})
    return requests


def _load_state(state_dir: str | pathlib.Path) -> dict[str, Any]:
    path = pathlib.Path(state_dir) / "state.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AnthropicBatchError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("batch_id"), str):
        raise AnthropicBatchError(f"invalid state file: {path}")
    return data


def _extract_error_reason(result: Any) -> str:
    err = _field(result, "error")
    if err is None:
        return "errored"
    inner = _field(err, "error")
    target = inner if inner is not None else err
    err_type = _field(target, "type")
    err_msg = _field(target, "message")
    parts = [str(part) for part in (err_type, err_msg) if part]
    if parts:
        return ": ".join(parts)
    return str(err)


def _extract_text(message: Any) -> str:
    content = _field(message, "content")
    if not isinstance(content, list):
        return ""
    chunks: list[str] = []
    for block in content:
        if _field(block, "type") == "text":
            text = _field(block, "text")
            if isinstance(text, str):
                chunks.append(text)
    return "".join(chunks)


def submit_batch(
    model_dir: str | pathlib.Path,
    booklet_dir: str | pathlib.Path,
    *,
    model: str,
    effort: str,
    runs: int,
    max_cost: float,
    state_dir: str | pathlib.Path,
    max_tokens: int = 64000,
    client: Any = None,
) -> dict[str, Any]:
    """Validate inputs, estimate worst-case cost, submit a batch, and save state.json."""
    _model_prices(model)
    if isinstance(max_cost, bool) or not isinstance(max_cost, (int, float)) or not math.isfinite(float(max_cost)):
        raise AnthropicBatchError(f"max_cost must be a finite number, got {max_cost!r}")
    if float(max_cost) < 0.0:
        raise AnthropicBatchError(f"max_cost must be non-negative, got {max_cost!r}")
    state_path = pathlib.Path(state_dir)
    if booklet_mod.is_inside_repo(state_path):
        raise AnthropicBatchError(f"state folder {state_path} is inside the repository; keep it outside")
    state_file = state_path / "state.json"
    if state_file.exists():
        raise AnthropicBatchError(f"state file already exists: {state_file}")
    if state_path.exists() and not state_path.is_dir():
        raise AnthropicBatchError(f"state path is not a directory: {state_path}")

    build_name = pathlib.Path(model_dir).resolve().name
    parts = oneshot.make_request(model_dir, booklet_dir)
    blocks = convert_content_parts(parts)
    requests = build_requests(model, build_name, blocks, effort, max_tokens, runs)

    active_client = client if client is not None else make_client()
    count_resp = active_client.messages.count_tokens(
        model=model,
        messages=[{"role": "user", "content": blocks}],
        output_config={"effort": effort},
    )
    input_tokens = _field(count_resp, "input_tokens")
    if isinstance(input_tokens, bool) or not isinstance(input_tokens, int) or input_tokens < 0:
        raise AnthropicBatchError(f"invalid input_tokens from count_tokens: {input_tokens!r}")

    estimated_usd = estimate_worst_case(model, runs, input_tokens, max_tokens)
    print(f"estimated_worst_case_usd={estimated_usd:.4f} input_tokens={input_tokens} runs={runs}")
    if estimated_usd > float(max_cost):
        raise AnthropicBatchError(
            f"estimated worst-case cost ${estimated_usd:.4f} exceeds max_cost ${float(max_cost):.4f}"
        )

    batch = active_client.messages.batches.create(requests=requests)
    batch_id = _field(batch, "id")
    if not isinstance(batch_id, str) or not batch_id:
        raise AnthropicBatchError("batches.create response did not return a batch id")

    canonical = json.dumps(requests, sort_keys=True, separators=(",", ":")).encode("utf-8")
    request_sha256 = hashlib.sha256(canonical).hexdigest()
    state = {
        "batch_id": batch_id,
        "model": model,
        "effort": effort,
        "max_tokens": max_tokens,
        "build": build_name,
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "request_sha256": request_sha256,
        "custom_ids": [
            {"custom_id": item["custom_id"], "run": run_num}
            for run_num, item in enumerate(requests, start=1)
        ],
        "max_cost": float(max_cost),
        "estimated_worst_case": estimated_usd,
    }
    state_path.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print(f"batch_id={batch_id} state={state_file}")
    return state


def batch_status(state_dir: str | pathlib.Path, *, client: Any = None) -> Any:
    """Retrieve a batch and print its processing_status and request_counts."""
    state = _load_state(state_dir)
    active_client = client if client is not None else make_client()
    batch = active_client.messages.batches.retrieve(state["batch_id"])
    processing_status = _field(batch, "processing_status")
    counts = _field(batch, "request_counts")
    print(f"processing_status: {processing_status}")
    for key in ("processing", "succeeded", "errored", "canceled", "expired"):
        print(f"{key}: {_field(counts, key, 0)}")
    return batch


def collect_batch(
    model_dir: str | pathlib.Path,
    booklet_dir: str | pathlib.Path,
    state_dir: str | pathlib.Path,
    *,
    out_dir: str | pathlib.Path,
    client: Any = None,
) -> int:
    """Collect ended batch results into run folders and write collect-report.json."""
    state = _load_state(state_dir)
    model = str(state["model"])
    effort = str(state["effort"])
    _model_prices(model)
    custom_id_entries = state.get("custom_ids")
    if not isinstance(custom_id_entries, list):
        raise AnthropicBatchError("state.json is missing custom_ids list")
    id_to_run: dict[str, int] = {}
    expected_ids: list[str] = []
    for entry in custom_id_entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("custom_id"), str):
            raise AnthropicBatchError("invalid custom_ids entry in state.json")
        cid = entry["custom_id"]
        run_num = entry.get("run")
        if isinstance(run_num, bool) or not isinstance(run_num, int) or run_num < 1:
            raise AnthropicBatchError(f"invalid run number for {cid!r} in state.json")
        id_to_run[cid] = run_num
        expected_ids.append(cid)

    active_client = client if client is not None else make_client()
    batch = active_client.messages.batches.retrieve(state["batch_id"])
    processing_status = _field(batch, "processing_status")
    if processing_status != "ended":
        print(f"processing_status: {processing_status}")
        return 3

    llm_name = f"anthropic-batch:{model}:{effort}"
    safe_llm = llm_name.replace(":", "_").replace("/", "_")
    build_name = pathlib.Path(model_dir).resolve().name
    out_base = pathlib.Path(out_dir)

    written: list[str] = []
    failed: list[dict[str, str]] = []
    unknown: list[str] = []
    seen_ids: set[str] = set()

    for item in active_client.messages.batches.results(state["batch_id"]):
        custom_id = str(_field(item, "custom_id", ""))
        run_num = id_to_run.get(custom_id)
        if run_num is None:
            unknown.append(custom_id)
            continue
        seen_ids.add(custom_id)
        result = _field(item, "result")
        result_type = str(_field(result, "type", ""))
        if result_type == "succeeded":
            message = _field(result, "message")
            stop_reason = _field(message, "stop_reason")
            if stop_reason == "refusal":
                failed.append({"custom_id": custom_id, "type": "refusal", "reason": "stop_reason=refusal"})
                continue
            answer_text = _extract_text(message)
            usage = _field(message, "usage")
            tokens_in = _usage_int(usage, "input_tokens")
            tokens_out = _usage_int(usage, "output_tokens")
            tokens_cached = _usage_int(usage, "cache_read_input_tokens")
            tokens_cache_written = _usage_int(usage, "cache_creation_input_tokens")
            cost = compute_cost(model, tokens_in, tokens_out, tokens_cached, tokens_cache_written)
            meta = {
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "tokens_cached": tokens_cached,
                "tokens_cache_written": tokens_cache_written,
                "cost": cost,
                "seconds": 0,
            }
            run_dir = out_base / build_name / safe_llm / str(run_num)
            oneshot.write_run(model_dir, booklet_dir, answer_text, run_dir, llm_name, meta)
            written.append(custom_id)
        else:
            reason = _extract_error_reason(result) if result_type == "errored" else (result_type or "failed")
            failed.append({"custom_id": custom_id, "type": result_type, "reason": reason})

    missing = [cid for cid in expected_ids if cid not in seen_ids]
    report = {"written": written, "failed": failed, "missing": missing, "unknown": unknown}
    report_path = pathlib.Path(state_dir) / "collect-report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"written {len(written)}, failed {len(failed)}, missing {len(missing)}")
    return 1 if (failed or missing) else 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for buildtest.anthropic_batch."""
    parser = argparse.ArgumentParser(description="Anthropic Message Batches caller.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub_p = sub.add_parser("submit", help="Submit a batch of one-answer runs.")
    sub_p.add_argument("model_dir")
    sub_p.add_argument("booklet_dir")
    sub_p.add_argument("--model", required=True)
    sub_p.add_argument("--effort", required=True, choices=VALID_EFFORTS)
    sub_p.add_argument("--runs", required=True, type=int)
    sub_p.add_argument("--max-cost", required=True, type=float)
    sub_p.add_argument("--state-dir", required=True)
    sub_p.add_argument("--max-tokens", type=int, default=64000)
    st_p = sub.add_parser("status", help="Show batch status.")
    st_p.add_argument("state_dir")
    col_p = sub.add_parser("collect", help="Collect finished batch results.")
    col_p.add_argument("model_dir")
    col_p.add_argument("booklet_dir")
    col_p.add_argument("state_dir")
    col_p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "submit":
            submit_batch(
                args.model_dir,
                args.booklet_dir,
                model=args.model,
                effort=args.effort,
                runs=args.runs,
                max_cost=args.max_cost,
                state_dir=args.state_dir,
                max_tokens=args.max_tokens,
            )
            return 0
        if args.command == "status":
            batch_status(args.state_dir)
            return 0
        return collect_batch(args.model_dir, args.booklet_dir, args.state_dir, out_dir=args.out)
    except (
        AnthropicBatchError,
        oneshot.OneShotError,
        booklet_mod.BookletError,
        build.BuildError,
        ldraw.LibraryError,
        OSError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
