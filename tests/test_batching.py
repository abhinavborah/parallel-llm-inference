"""Decode micro-batching (R5.7, R5.8, decisions #41, #57).

A batched call is compared with batch 1 as agreement (close logits, same greedy token),
never as bit-for-bit equality: batched kernels may sum in another order.
"""

import queue
import threading
import types

import pytest
import torch
from test_concurrency import JOBS, LAYERS, K, reference, run_together
from test_gateway import System
from test_model import tiny_reference

from pllm import batching, faults
from pllm.model import Model
from pllm.split import Stage

ATOL = 1e-4


def item(rid, length=1, replay=False, release=None, step=1):
    request = types.SimpleNamespace(rid=rid, length=length, replay=replay, step=step)
    return (request, None, None, 0.0, release)


def rids(items):
    return [one[0].rid for one in items]


def inbox_of(*items):
    box = queue.Queue()
    for one in items:
        box.put(one)
    return box


# -------------------------------------------------------------- the batched forward


@pytest.mark.parametrize("qwen3", [False, True])
def test_a_batched_decode_agrees_with_each_request_alone(tmp_path, qwen3):
    tiny_reference(tmp_path, qwen3=qwen3, layers=LAYERS)
    model = Model.load(tmp_path)
    prompts = [[5, 9, 100, 3, 42, 7], [11], [60, 61, 62]]  # different lengths: padding
    alone = [model.new_cache() for _ in prompts]
    batched = [model.new_cache() for _ in prompts]
    nxt = []
    for ids, a, b in zip(prompts, alone, batched, strict=True):
        nxt.append(int(model.forward(torch.tensor(ids), 0, a)[-1].argmax()))
        model.forward(torch.tensor(ids), 0, b)
    positions = [len(ids) for ids in prompts]
    for _ in range(4):
        rows = model.forward_batch(torch.tensor(nxt), positions, batched)
        each = torch.stack(
            [
                model.forward(torch.tensor([t]), p, c)[-1]
                for t, p, c in zip(nxt, positions, alone, strict=True)
            ]
        )
        assert torch.allclose(rows, each, atol=ATOL)
        assert rows.argmax(-1).tolist() == each.argmax(-1).tolist()
        nxt = rows.argmax(-1).tolist()
        positions = [p + 1 for p in positions]
    for a, b in zip(alone, batched, strict=True):  # each request's cache is its own
        assert len(a) == len(b)
        assert all(torch.allclose(x, y, atol=ATOL) for x, y in zip(a.keys, b.keys, strict=True))


def test_a_stage_batch_takes_one_position_per_request(tmp_path):
    tiny_reference(tmp_path, layers=LAYERS)
    stage = Stage.load(tmp_path, 0, K)
    caches = [stage.new_cache() for _ in range(2)]
    for cache in caches:
        stage.forward(torch.tensor([1, 2, 3]), 0, cache)
    out = stage.forward_batch([torch.tensor([4]), torch.tensor([5])], [3, 3], caches)
    assert out.shape == (2, stage.config.hidden_size)
    with pytest.raises(ValueError, match="one position per request"):
        stage.forward_batch([torch.tensor([4, 5])], [3], caches[:1])


# -------------------------------------------------------------- the collector


def test_batch_one_takes_nothing_more_from_the_inbox():
    box = inbox_of(item("b"), item("c"))
    assert rids(batching.collect(item("a"), box, 1, 0.0)[0]) == ["a"]
    assert box.qsize() == 2


def test_decode_steps_are_taken_up_to_the_max_batch():
    box = inbox_of(item("b"), item("c"), item("d"))
    batch, pending = batching.collect(item("a"), box, 2, 0.0)
    assert rids(batch) == ["a", "b"] and pending is None and box.qsize() == 2


def test_a_zero_window_takes_only_what_is_waiting():
    box = inbox_of(item("b"))
    batch, pending = batching.collect(item("a"), box, 8, 0.0)
    assert rids(batch) == ["a", "b"] and pending is None


def test_the_window_waits_for_steps_that_arrive_within_it():
    box = queue.Queue()
    threading.Timer(0.02, lambda: box.put(item("b"))).start()
    batch, _ = batching.collect(item("a"), box, 8, 200.0)
    assert rids(batch) == ["a", "b"]


def test_a_prefill_mid_batch_runs_alone_then_batching_resumes():
    box = inbox_of(item("b"), item("p", length=6), item("c"), item("d"))
    first, pending = batching.collect(item("a"), box, 8, 0.0)
    assert rids(first) == ["a", "b"] and rids([pending]) == ["p"]
    alone, pending = batching.collect(pending, box, 8, 0.0)
    assert rids(alone) == ["p"] and pending is None  # nothing taken with it
    resumed, _ = batching.collect(box.get(), box, 8, 0.0)
    assert rids(resumed) == ["c", "d"]


@pytest.mark.parametrize(
    "other",
    [item("r", replay=True), item("h", release=1.0), object()],
    ids=["replay", "held", "end"],
)
def test_replays_held_messages_and_the_stream_end_are_never_batched(other):
    box = inbox_of(other, item("c"))
    batch, pending = batching.collect(item("a"), box, 8, 0.0)
    assert rids(batch) == ["a"] and pending is other
    assert batching.collect(other, box, 8, 0.0) == ([other], None)


def test_a_second_step_of_a_request_in_the_batch_ends_it():
    box = inbox_of(item("a", step=2))
    batch, pending = batching.collect(item("a"), box, 8, 0.0)
    assert rids(batch) == ["a"] and pending[0].step == 2


# -------------------------------------------------------------- settings


def test_batch_one_sends_no_metadata_and_none_reads_as_batch_one():
    assert batching.to_metadata(1, 0.0) == ()
    assert batching.from_metadata(()) == (1, 0.0)
    assert batching.from_metadata(None) == (1, 0.0)


def test_the_setting_round_trips_and_a_bad_one_reads_as_batch_one():
    assert batching.from_metadata(batching.to_metadata(4, 2.0)) == (4, 2.0)
    assert batching.from_metadata(((batching.METADATA_KEY, "lots"),)) == (1, 0.0)
    assert batching.from_metadata(((batching.METADATA_KEY, "1000 0"),)) == (1, 0.0)


@pytest.mark.parametrize("text", ["", "4", "0 2", "4 -1", "4 nan", "x 2", "4 2 1"])
def test_a_bad_setting_is_refused(text):
    with pytest.raises(ValueError):
        batching.parse(text)


def test_the_control_applies_a_change_once_and_acks_it(tmp_path):
    path, seen = tmp_path / "batch", []
    control = batching.BatchControl(lambda b, w: seen.append((b, w)), path)
    control.poll()  # no file: batch 1
    path.write_text("4 2\n", encoding="utf-8")
    control.poll()
    control.poll()
    path.write_text("junk", encoding="utf-8")
    control.poll()  # kept as it was
    assert seen == [(1, 0.0), (4, 2.0)]
    assert faults.ack_path(path, "gateway").read_text(encoding="utf-8") == "4 2.0\n"


# -------------------------------------------------------------- through the chain


def spy_batches(servicer):
    """Each model call of a stage: the start positions of a batch, or the length alone."""
    calls = []
    worker = servicer.worker
    step, step_batch = worker.step, worker.step_batch

    def one(inputs, start_pos, cache):
        calls.append(("alone", len(inputs)))
        return step(inputs, start_pos, cache)

    def many(inputs, positions, caches):
        calls.append(("batch", len(inputs)))
        return step_batch(inputs, positions, caches)

    worker.step, worker.step_batch = one, many
    return calls


@pytest.fixture
def chain(tmp_path):
    tiny_reference(tmp_path, layers=LAYERS)
    run = System(tmp_path, K, delay1=0.03)  # slow enough for steps to queue at Stage 1
    yield run
    run.close()


def test_with_batch_one_every_step_runs_alone_and_equals_the_reference(chain, tmp_path):
    calls0, calls1 = spy_batches(chain.servicer0), spy_batches(chain.servicer1)
    outs = run_together(chain, JOBS)
    for (ids, n), out in zip(JOBS, outs, strict=True):
        assert [(t.token, t.top_logit) for t in out] == reference(tmp_path, ids, n)
    assert {kind for kind, _ in calls0 + calls1} == {"alone"}


def test_batched_requests_agree_with_batch_one_and_prefills_run_alone(chain, tmp_path):
    chain.gateway.batch = (4, 2.0)
    calls0, calls1 = spy_batches(chain.servicer0), spy_batches(chain.servicer1)
    outs = run_together(chain, JOBS)
    for (ids, n), out in zip(JOBS, outs, strict=True):
        want = reference(tmp_path, ids, n)
        assert [t.token for t in out] == [token for token, _ in want]
        assert [t.top_logit for t in out] == pytest.approx([top for _, top in want], abs=ATOL)
        assert [t.step for t in out] == list(range(n))
    calls = calls0 + calls1
    assert any(kind == "batch" and size > 1 for kind, size in calls)
    assert all(size <= 4 for kind, size in calls if kind == "batch")
    prompts = sorted(len(ids) for ids, _ in JOBS if len(ids) > 1)
    assert sorted(n for kind, n in calls0 if kind == "alone" and n > 1) == prompts
    assert chain.servicer0.order_violations == chain.servicer1.order_violations == 0
    assert not chain.gateway.requests
