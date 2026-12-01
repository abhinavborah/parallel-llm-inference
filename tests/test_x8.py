"""X8 runner: the grid, the agreement with B = 1, setting the batch through the control
file, the pipeline sweep with a fake gateway, and single-process mode on the real model."""

import json
import threading
import time
from types import SimpleNamespace

import pytest

from pllm import batching, faults, x2, x8
from pllm.models import MODELS_DIR, PINNED, verify


def test_grid_runs_b1_once_and_first():
    assert x8.grid((8, 2, 1, 4), (5, 0, 2)) == [
        (1, 0.0),
        *((b, w) for b in (2, 4, 8) for w in (0.0, 2.0, 5.0)),
    ]
    assert x8.grid((4,), (2,))[0] == (1, 0.0)  # the baseline runs even when not asked


def test_agreement_counts_positions_and_missing_ones():
    assert x8.agreement([1, 2, 3], [1, 2, 3]) == 1.0
    assert x8.agreement([1, 9, 3], [1, 2, 3]) == pytest.approx(2 / 3)
    assert x8.agreement([1, 2], [1, 2, 3, 4]) == 0.5  # ended early
    assert x8.agreement([], []) == 1.0


def test_agreement_vs_b1_matches_jobs_by_prompt():
    cell = x2.jobs([[1], [2]], 4)
    for job, tokens in zip(cell, ([5, 6], [7, 8], [5, 6], [7, 0]), strict=True):
        job.tokens = tokens
    result = x8.agreement_vs_b1(cell, {0: [5, 6], 1: [7, 8]})
    assert result == {"jobs": 4, "mean": pytest.approx(0.875), "all_equal_jobs": 3}
    assert x8.agreement_vs_b1(cell, {})["mean"] is None


def fake_gateway_ack(path, stop, delay=0.05):
    """Acks whatever the control file holds, a little later, as the gateway would."""

    def run():
        while not stop.wait(0.01):
            value = batching.read(path)
            if value is not None:
                time.sleep(delay)
                faults.write_atomic(faults.ack_path(path, "gateway"), f"{value[0]} {value[1]!r}\n")

    threading.Thread(target=run, daemon=True).start()


def test_set_batch_waits_for_the_gateway_ack(tmp_path):
    path = tmp_path / "batch"
    stop = threading.Event()
    fake_gateway_ack(path, stop)
    try:
        x8.set_batch(path, 4, 2, timeout=2)
        assert path.read_text(encoding="utf-8") == "4 2.0\n"
        assert x8.read_ack(faults.ack_path(path, "gateway")) == (4, 2.0)
    finally:
        stop.set()


def test_set_batch_times_out_without_an_ack(tmp_path):
    with pytest.raises(TimeoutError, match="--batch-control"):
        x8.set_batch(tmp_path / "batch", 2, 0, timeout=0.3)


def test_set_batch_refuses_a_bad_setting(tmp_path):
    with pytest.raises(ValueError):
        x8.set_batch(tmp_path / "batch", 0, 0, timeout=0.1)


def test_the_sweep_sets_each_cell_and_reports_agreement(tmp_path):
    """A fake gateway: tokens 0, 1, 2 per request, except that at B = 4 the last token
    differs, so agreement there is 2/3 and every other cell agrees fully."""
    control, metrics_path = tmp_path / "batch", tmp_path / "gw.metrics.jsonl"
    metrics_path.write_text(json.dumps({"type": "run", "model": "m"}) + "\n", encoding="utf-8")
    lock, counter = threading.Lock(), [0]

    def call(job):
        setting = batching.read(control)
        with lock:
            counter[0] += 1
            rid = f"r{counter[0]}"
        for step in range(3):
            token = 99 if setting[0] == 4 and step == 2 else step
            yield SimpleNamespace(rid=rid, token=token, step=step)
        row = {
            "type": "request",
            "rid": rid,
            "outcome": "max_tokens",
            "output_tokens": 3,
            "arrived_ns": 0,
            "first_token_ns": 10_000_000,
            "last_token_ns": 30_000_000,
        }
        with lock, metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    args = SimpleNamespace(repeats=1, batch=[1, 4], window=[0, 2], requests=4, settle=0)
    lines = []
    stop = threading.Event()
    fake_gateway_ack(control, stop, delay=0)
    try:
        cells = x8.sweep(call, metrics_path, args, [[1], [2]], lines.append, control)
    finally:
        stop.set()
    assert [(c["b"], c["w_ms"]) for c in cells] == [(1, 0.0), (4, 0.0), (4, 2.0)]
    first = cells[0]
    for key in (
        "throughput_tok_s",
        "ttft_p50_ms",
        "tpot_mean_ms",
        "tpot_p50_ms",
        "tpot_p95_ms",
        "tpot_p99_ms",
        "failed_requests",
        "hop_order_violations",
        "stream_step_violations",
    ):
        assert key in first
    assert first["concurrency"] == 4 and first["missing_in_metrics"] == 0
    assert first["agreement_vs_b1"] == {"jobs": 4, "mean": 1.0, "all_equal_jobs": 4}
    assert cells[1]["agreement_vs_b1"]["mean"] == pytest.approx(2 / 3)
    assert cells[1]["agreement_vs_b1"]["all_equal_jobs"] == 0
    assert lines[-1]["type"] == "summary" and lines[-1]["passed"]
    assert control.read_text(encoding="utf-8") == "1 0\n"
    json.dumps(lines, allow_nan=False)


def test_bad_arguments_are_refused():
    with pytest.raises(SystemExit):
        x8.main(["smollm2-135m", "--single-process", "--batch", "0"])
    with pytest.raises(SystemExit):
        x8.main(["smollm2-135m"])  # pipeline needs --metrics


def test_single_process_agrees_with_b1_on_the_real_model():
    model_dir = MODELS_DIR / "smollm2-135m"
    if not (model_dir / "model.safetensors").exists():
        pytest.skip("smollm2-135m weights not downloaded")
    for filename, expected in PINNED["smollm2-135m"].files.items():
        verify(model_dir / filename, expected)
    from pllm.gateway import eos_ids
    from pllm.model import Model
    from pllm.prompts import prompts

    model = Model.load(model_dir)
    lines = []
    x8.single_sweep(
        model, prompts("smollm2-135m", 128), [2], 2, 3, eos_ids(model_dir), lines.append
    )
    assert [line["b"] for line in lines] == [1, 2]
    for line in lines:
        assert line["output_tokens"] > 0 and line["throughput_tok_s"] > 0
        assert line["agreement_vs_b1"]["jobs"] == 2
        assert line["agreement_vs_b1"]["mean"] >= 0.6
    assert lines[0]["agreement_vs_b1"]["mean"] == 1.0


def test_the_aggregate_gives_the_spread_of_each_setting_over_the_repeats():
    def line(b, w, throughput, agree):
        return {
            "b": b,
            "w_ms": w,
            "throughput_tok_s": throughput,
            "agreement_vs_b1": {"mean": agree},
            "failed_requests": 0,
        }

    cells = [line(1, 0.0, 10.0, 1.0), line(4, 2.0, 20.0, 1.0), line(4, 2.0, 30.0, 0.5)]
    rows = {(r["b"], r["w_ms"]): r for r in x8.aggregate(cells)}
    assert rows[(4, 2.0)]["repeats"] == 2
    assert rows[(4, 2.0)]["throughput_tok_s"]["mean"] == 25.0
    assert rows[(4, 2.0)]["agreement_vs_b1_mean"]["min"] == 0.5
    assert rows[(1, 0.0)]["throughput_tok_s"]["stdev"] is None
