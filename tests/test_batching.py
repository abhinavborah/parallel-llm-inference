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
from test_detection import start_replacement
from test_gateway import IDS, System
from test_heartbeat import Beating
from test_model import tiny_reference
from test_replay import replace, take

from pllm import batching, faults
from pllm.model import Model
from pllm.proto import protocol_pb2
from pllm.split import Stage
from pllm.stage_service import StageServicer
from pllm.worker import StageWorker, WorkerConfig

ATOL = 1e-4


def item(rid, length=1, replay=False, release=None, step=1, start_pos=10):
    request = types.SimpleNamespace(
        rid=rid, length=length, replay=replay, step=step, start_pos=start_pos
    )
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


def test_a_step_that_would_pad_the_batch_past_the_cell_cap_starts_the_next_one():
    """Rows pad to the longest, so one long request would make every row that long."""
    wide = batching.MAX_BATCH_CELLS // 2  # two rows at this width fill the cap exactly
    box = inbox_of(item("b", start_pos=wide - 1), item("c", start_pos=5), item("d", start_pos=5))
    batch, pending = batching.collect(item("a", start_pos=5), box, 8, 0.0)
    assert rids(batch) == ["a", "b"] and rids([pending]) == ["c"]
    box = inbox_of(item("b", start_pos=wide))  # one more position: over the cap
    batch, pending = batching.collect(item("a", start_pos=5), box, 8, 0.0)
    assert rids(batch) == ["a"] and rids([pending]) == ["b"]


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


# -------------------------------------------------------------- faults inside a batch


class Aborted(Exception):
    pass


class Context:
    def abort(self, code, details):
        raise Aborted(code)


def step(rid, start_pos, token, attempt=1, target_epoch=0, length=1, ids=None):
    return protocol_pb2.StepRequest(
        rid=rid,
        attempt=attempt,
        step=1 if length == 1 else 0,
        start_pos=start_pos,
        length=length,
        target_epoch=target_epoch,
        tokens=protocol_pb2.TokenIds(ids=ids or [token]),
    )


@pytest.fixture
def stage0(tmp_path):
    """A first stage's servicer with three prompts cached, handled directly."""
    tiny_reference(tmp_path, layers=LAYERS)
    worker = StageWorker(WorkerConfig(tmp_path, 0, K))
    servicer = StageServicer(worker, next_address="127.0.0.1:9")
    for rid in ("a", "b", "c", "d"):
        servicer._handle(step(rid, 0, 0, length=3, ids=[5, 9, 100]), Context(), 0)
    yield servicer
    servicer.close()


def test_a_refused_step_in_a_batch_is_nacked_and_the_others_run_in_order(stage0, tmp_path):
    """One wrong epoch, one GAP and one freed attempt in the same call as a good step: each
    is refused on its own, and the good one gives what it gives alone."""
    stage0.free(protocol_pb2.Free(rid="d", attempt=1))
    items = [
        (step("a", 3, 7), None),
        (step("b", 3, 7, target_epoch=5), None),  # WRONG_EPOCH
        (step("c", 9, 7), None),  # GAP: the cache ends at 3
        (step("d", 3, 7), None),  # STALE_ATTEMPT: attempt 1 was freed
    ]
    outs = stage0._handle_batch(items, Context(), 0)
    assert outs[1:] == [None, None, None]
    reasons = []
    while not stage0.nacks.empty():
        reasons.append(stage0.nacks.get().reason)
    assert reasons == ["WRONG_EPOCH", "GAP", "STALE_ATTEMPT"]
    alone = StageServicer(StageWorker(WorkerConfig(tmp_path, 0, K)), next_address="127.0.0.1:9")
    alone._handle(step("a", 0, 0, length=3, ids=[5, 9, 100]), Context(), 0)
    want = alone._handle(step("a", 3, 7), Context(), 0)
    alone.close()
    assert outs[0].rid == "a" and outs[0].start_pos == 3
    got = torch.frombuffer(bytearray(outs[0].activations.data), dtype=torch.float32)
    ref = torch.frombuffer(bytearray(want.activations.data), dtype=torch.float32)
    assert torch.allclose(got, ref, atol=ATOL)


@pytest.mark.parametrize(
    "error, code", [(ValueError("bad"), "INVALID_ARGUMENT"), (RuntimeError("boom"), "INTERNAL")]
)
def test_a_failed_batch_call_frees_every_cache_in_it_and_ends_the_stream(stage0, error, code):
    def fail(*_):
        raise error

    stage0.worker.step_batch = fail
    with pytest.raises(Aborted) as aborted:
        stage0._handle_batch([(step("a", 3, 7), None), (step("b", 3, 7), None)], Context(), 0)
    assert aborted.value.args[0].name == code
    assert "a" not in stage0.store and "b" not in stage0.store
    assert "c" in stage0.store  # not in the call, kept


@pytest.mark.fault
def test_with_batching_on_a_stage_kill_replays_alone_and_tokens_match(tmp_path):
    """Stage 1 dies while three requests decode in batches; the replay's messages never
    share a model call, and every request finishes with the batch 1 tokens."""
    tiny_reference(tmp_path, layers=LAYERS)
    run = Beating(tmp_path, K, interval=0.05, delay1=0.05)
    try:
        run.gateway.batch = (4, 2.0)
        expected = reference(tmp_path, IDS, 8)
        batched = []
        real = run.servicer0._handle_batch

        def spy(items, context, next_epoch):
            if len(items) > 1:
                batched.extend((r.replay, r.length) for r, _ in items)
            return real(items, context, next_epoch)

        run.servicer0._handle_batch = spy  # Stage 0 survives and sees the replay
        streams = [run.call(max_tokens=8) for _ in range(3)]
        got = [take(stream, 3) for stream in streams]
        replace(run, 1)
        servicer, _ = start_replacement(run, 1)
        run.wait_routes(servicer1=servicer)
        for stream, tokens in zip(streams, got, strict=True):
            tokens += list(stream)
            assert [t.token for t in tokens] == [token for token, _ in expected]
            tops = [top for _, top in expected]
            assert [t.top_logit for t in tokens] == pytest.approx(tops, abs=ATOL)
            assert [t.step for t in tokens] == list(range(8))
        assert batched and all(not replay and length == 1 for replay, length in batched)
        assert run.gateway.replays >= 1 and run.gateway.divergences == 0
    finally:
        run.close()
