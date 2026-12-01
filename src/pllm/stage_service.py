"""The network service that hosts a stage worker (R3.4).

Each stage serves Stage.Steps: an ordered stream of StepRequest messages from the
previous hop, handled one at a time in arrival order within a stream, unless the stream
carries a micro-batch setting (pllm.batching): then up to B decode steps of different
requests that wait together run in one model call, and their outputs go on in arrival
order. Each message of a batch still passes every check below on its own. A stream that fails
at the next hop is ended with UNAVAILABLE even while the previous hop holds it open.

- Stage 0 receives token ids, runs its layers and forwards the hidden states to stage 1
  as a StepRequest carrying a float32 Tensor.
- The last stage receives hidden states, runs its layers and the LM head, takes the
  greedy token and its logit, and pushes a StepResult to the gateway's Results.Push.

Each request id has its own KV cache in a KVStore, with the position rules of R3.6: equal
appends, lower truncates then appends, higher is refused. A refused message is skipped,
not forwarded, and a Nack goes on the nacks queue: GAP for a position past the cache,
STALE_ATTEMPT for an attempt of a request that was already freed. The stream and the other
requests on it carry on. STALE_ATTEMPT thus covers two cases: the fencing of an older attempt
(R3.11, the fencing story) and a late step of an attempt that was freed, which is normal after
a deadline or a cancel. A reader of these Nacks treats one for a request that has already
ended as harmless; only one for a running request calls for recovery.
pllm.heartbeat sends the nacks queue to the gateway on the heartbeat stream (R3.10,
R3.12), hands each Free it receives to free(), and each route update to route() (R3.13).

route() points the first stage at a restarted second stage: a new channel to its address
and its epoch as the target epoch. A stream already open keeps the channel and target
epoch it started with, so it is ended with UNAVAILABLE as soon as a route update replaces
them (within POLL_SECONDS); the previous hop's next stream uses the new route. Without
this, a stream opened before the route update arrived would go on sending a stale target
epoch, and every request on it would be refused. The channel is new even at the same
address, because a channel that failed to connect while the stage was down waits out
gRPC's reconnect backoff (up to 120 s); each channel keeps its own connections, since gRPC
otherwise shares them between channels to one address and the new channel would inherit
the backoff.

Fencing (R3.11), checked on every message before anything is cached, in this order:

1. target_epoch is not this stage's epoch: refused with WRONG_EPOCH (aimed at a dead
   incarnation of this stage).
2. sender_epoch is not the live upstream epoch: refused with BAD_SENDER. For the first stage
   the upstream is the gateway, epoch 0; for the second it is the first stage's epoch, from
   the latest route update that names stage 0. This fences a resumed old first stage.
3. attempt older than the newest attempt that has used the request's cache, or an attempt
   already freed: refused with STALE_ATTEMPT. A newer attempt is adopted.

A refused message is not cached or forwarded and its Nack goes on the nacks queue. Until
registration and the first route update, the epochs are 0, which is what an unregistered
chain (as in tests) sends; so a stage that has not registered yet accepts any message with
both epochs at 0. A step that fails frees its cache without remembering the attempt
(free_cache), so a late step of an older attempt can start that request again from
position 0; the gateway has already failed the request by then. Two streams that carry
the same request id at once are not guarded against each other.

Bounded queues (R5.2): each stream's inbox (messages read and not yet handled) and outbox
(messages handled and not yet sent on) hold at most inbox_size messages. A full inbox stops
the reader taking messages off the stream, so gRPC's flow control slows the previous hop
down; a full outbox stops the handler, which then lets the inbox fill. On a healthy stream
nothing is dropped: backpressure travels back to the gateway, whose credits keep the
pipeline below these bounds in normal running (inbox_size is at least the credits,
config.flow_limits).
inbox_peak is the deepest any inbox has been. None leaves both queues unbounded. A stream
that ends discards what its queues hold, as an unbounded one did; if its route changed
while the outbox was full, the computed message is not sent and the outbound call is
cancelled, so its end does not wait for the old channel to be released. Its requests fail
with UNAVAILABLE as for any route change.

Deadlines (R5.4, decision #32): each StepRequest carries budget_ms, the time left on the
request's deadline when it was sent. A stage turns it into a deadline on its own monotonic
clock when the message arrives, so no clock is compared across machines and a stepped wall
clock changes nothing. A message still waiting when that deadline passes is dropped before
anything is cached or computed: no Nack, nothing forwarded, counted in expired. This is
safe because the budget is measured at send, so a stage's deadline falls after the
gateway's by the time the message spent in transit; by then the gateway has failed the
request (with DEADLINE_EXCEEDED, on its own clock) and its Free follows. A stage that
stalls thus skips the steps it had already read that expired meanwhile instead of computing
them. A message still in transit (including in a suspended stage's socket buffer) gets its
deadline only when read, so it can still run late; its result is dropped at the gateway and
the Free makes the stage refuse the request's later steps. The first
stage forwards the time left on its deadline as the next hop's budget_ms, at least 1. A
budget of 0 means no deadline (a hand-built message, as in tests). Only the gateway decides
that a request has failed.

Step ordering (R3.7, pllm.ordering): every message is checked when it is taken from the
inbox, before the deadline, fencing and cache rules. A step at or below the highest step
already seen for its (rid, attempt) is counted in order_violations and logged; nothing else
changes for it. Each stage checks what it receives, so both hops into the stages are
checked; the gateway checks the hop out of the last stage with its result filter.

Hop delay (R7.7, decision #48): hop_delay, None unless set, delays every message this
stage receives. It is set on Stage 1 only, for the X4 sweep, and models the Stage 0 to
Stage 1 hop. The reader stamps each message with its release time on arrival, and its
deadline is set from that release, so the delay counts as transit (#32). The handler waits
for the release before the usual checks, and lets the message go if the stream is cancelled
meanwhile. Messages in delay wait in the bounded inbox, so backpressure still holds; a
Beat's inbox depth counts them, except the one the handler is holding. Each stream is first
in, first out, as on one TCP stream: a message waits for the ones ahead of it. A message
whose release is faults.DROP is lost (R6.11): it never enters the inbox.

Chain over a single host or two: every address comes from the caller, which reads it from
the hosts file. Nothing here depends on the operating system (R3.15).
"""

import logging
import math
import queue
import threading
import time
from concurrent import futures

import grpc
import torch

from pllm import batching, metrics, wire
from pllm.faults import DROP, HopDelay, sleep_until
from pllm.kvstore import Gap, KVStore, Stale
from pllm.ordering import StepOrder
from pllm.proto import protocol_pb2, protocol_pb2_grpc
from pllm.worker import StageWorker

log = logging.getLogger("pllm.stage_service")

_DONE = object()  # ends an outbound stream
POLL_SECONDS = 0.05  # how often an idle handler checks that the next hop is still up
MAX_BUDGET_MS = 2**32 - 1  # budget_ms is a uint32


def due(budget_ms: int, now: float) -> float | None:
    """The local monotonic deadline for a message that arrived at now, or None for none."""
    return now + budget_ms / 1000 if budget_ms else None


def budget_ms(deadline: float | None, now: float) -> int:
    """The budget_ms to send for a deadline on this process's monotonic clock: the time
    left, rounded up, and at least 1 so that it never reads as no deadline; 0 for none."""
    if deadline is None:
        return 0
    return min(MAX_BUDGET_MS, max(1, math.ceil((deadline - now) * 1000)))


def _offer(box: queue.Queue, item, give_up) -> bool:
    """Put item on a bounded queue, waiting while it is full; False if give_up() turned
    true first. Waiting in short steps lets a full queue never block a stream for good."""
    while True:
        try:
            box.put(item, timeout=POLL_SECONDS)
            return True
        except queue.Full:
            if give_up():
                return False


def _drain(outbox: queue.Queue):
    """Messages for an outbound stream, in the order they were put."""
    while (item := outbox.get()) is not _DONE:
        yield item


class StageServicer(protocol_pb2_grpc.StageServicer):
    """Serves Stage.Steps for one worker.

    next_address is the next stage's Stage service, or None for the last stage, which
    pushes to results_address instead. own_epoch and next_epoch go into the sender and
    target epoch fields of the forwarded message; they are 0 until registration and the
    first route update supply them. upstream_epoch is the sender epoch this stage accepts:
    always 0 (the gateway) for the first stage, and the first stage's epoch for the second.
    """

    def __init__(
        self,
        worker: StageWorker,
        *,
        next_address: str | None = None,
        results_address: str | None = None,
        own_epoch: int = 0,
        next_epoch: int = 0,
        inbox_size: int | None = None,
    ):
        last = worker.stage.last
        if last and results_address is None:
            raise ValueError("the last stage needs the gateway's results address")
        if not last and next_address is None:
            raise ValueError("a stage that is not last needs the next stage's address")
        self.worker = worker
        self.last = last
        self.own_epoch, self.next_epoch = own_epoch, next_epoch
        self.upstream_epoch = 0
        # Its own connections: by default gRPC shares them between channels to the same
        # address, so a new channel would inherit one still in reconnect backoff.
        self.options = [
            *wire.channel_options(worker.stage.config.hidden_size),
            ("grpc.use_local_subchannel_pool", 1),
        ]
        self.next_address = results_address if last else next_address
        self.channel = grpc.insecure_channel(self.next_address, self.options)
        self._route_lock = threading.Lock()
        self._inboxes: set[queue.Queue] = set()  # one per open Steps stream
        layers = worker.stage.layer_end - worker.stage.layer_start
        self.store = KVStore(worker.stage.config, layers, worker.new_cache)
        self.stage_index = 0 if worker.stage.first else 1
        self.nacks: queue.Queue = queue.Queue()  # Nacks waiting for the heartbeat stream
        self.inbox_size = inbox_size or 0  # 0: unbounded
        self.inbox_peak = 0  # the deepest any stream's inbox has been
        self._peak_lock = threading.Lock()
        self.expired = 0  # messages dropped because their deadline passed before they ran
        self._expired_lock = threading.Lock()  # streams run on several threads
        self._busy_ns = 0  # time spent on finished steps, on this process's clock (R7.6)
        self._steps = 0  # steps handled, not counting those refused with a Nack
        self._working: dict[int, int] = {}  # per stream thread, when its current step began
        self._busy_lock = threading.Lock()
        self.order = StepOrder(f"stage {self.stage_index}")  # R3.7, on every message
        self.hop_delay: HopDelay | None = None  # read per message, so it can change while running

    @property
    def order_violations(self) -> int:
        """Messages whose step did not go up for their (rid, attempt) (R3.7)."""
        return self.order.violations

    def close(self) -> None:
        with self._route_lock:
            self.channel.close()

    @property
    def cached_requests(self) -> int:
        """The count a Beat reports."""
        return len(self.store)

    @property
    def busy(self) -> tuple[int, int]:
        """Nanoseconds spent handling steps since this process started, including the part
        of any step still running, and the steps handled; a Beat reports both. With the
        running part the total grows smoothly, so a step longer than a beat does not show
        up all at once when it ends. Two streams working at once both count, so the total
        can grow faster than the clock."""
        now = time.perf_counter_ns()
        with self._busy_lock:
            running = sum(now - began for began in self._working.values())
            return self._busy_ns + running, self._steps

    @property
    def inbox_depth(self) -> int:
        """Messages received and not yet handled, over every open stream; a Beat reports it."""
        with self._route_lock:
            return sum(inbox.qsize() for inbox in self._inboxes)

    def free(self, message: protocol_pb2.Free) -> bool:
        """Release a request's cache (R3.9) and refuse later messages of that attempt or an
        older one. Attempts start at 1, so attempt 0 (the field left unset) frees whatever is
        cached and remembers nothing. Freeing one that is not here does nothing."""
        return self.store.free(message.rid, message.attempt or None)

    def route(self, update: protocol_pb2.RouteUpdate) -> bool:
        """Apply a route update; True if it changed anything.

        An update that names the next stage sends to update.addr with target epoch
        update.epoch (R3.13). An update that names the previous stage sets the sender
        epoch this stage accepts (R3.11); the gateway, upstream of the first stage, sends
        none. An update for any other stage, or one that changes nothing or names an older
        epoch than the current one, is ignored.

        For the next stage, streams opened from now on use the new route, on a new channel
        (see the module notes). If the address changed, the old channel is closed, which
        ends any stream still open on it; at the same address the old channel is left to
        the streams still using it, and is closed once they end and release it.
        """
        if self.stage_index > 0 and update.next_stage == self.stage_index - 1:
            with self._route_lock:
                if update.epoch <= self.upstream_epoch:
                    return False
                self.upstream_epoch = update.epoch
            log.info("stage %d is now upstream with epoch %d", update.next_stage, update.epoch)
            return True
        if self.last or update.next_stage != self.stage_index + 1 or not update.addr:
            log.warning("ignored route update for stage %d", update.next_stage)
            return False
        with self._route_lock:
            if update.epoch < self.next_epoch or (update.addr, update.epoch) == (
                self.next_address,
                self.next_epoch,
            ):
                return False
            old = self.channel if update.addr != self.next_address else None
            self.channel = grpc.insecure_channel(update.addr, self.options)
            self.next_address, self.next_epoch = update.addr, update.epoch
        if old is not None:
            old.close()
        log.info("next stage is now %s with epoch %d", update.addr, update.epoch)
        return True

    # ------------------------------------------------------------------ one hop

    def Steps(self, request_iterator, context):
        outbox: queue.Queue = queue.Queue(self.inbox_size)
        inbox: queue.Queue = queue.Queue(self.inbox_size)
        ended = threading.Event()  # set when this handler stops taking from the inbox
        moved = False
        # Per stream, so a reopened stream cannot report the same message twice. Only the
        # first stage counts: its outbound hop is the one the gateway cannot see.
        counters = None if self.last else metrics.Counters()
        max_batch, window_ms = batching.from_metadata(context.invocation_metadata())
        with self._route_lock:  # the route this stream keeps for its life
            channel, next_epoch = self.channel, self.next_epoch
            self._inboxes.add(inbox)
        try:
            if self.last:
                call = protocol_pb2_grpc.ResultsStub(channel).Push.future(_drain(outbox))
            else:
                call = protocol_pb2_grpc.StageStub(channel).Steps.future(
                    _drain(outbox), metadata=batching.to_metadata(max_batch, window_ms)
                )
        except ValueError:  # the channel was closed by a route update a moment ago
            with self._route_lock:
                self._inboxes.discard(inbox)
            if counters is not None:
                metrics.send_counters(context, counters)
            context.abort(grpc.StatusCode.UNAVAILABLE, "the next hop moved; send again")
        # A reader thread feeds the inbox, so this loop can notice a failed next hop while
        # the previous hop holds its stream open and waits (it would otherwise block in
        # the iterator until its own timeout).

        def pump():
            try:
                for request in request_iterator:  # the deadline is set on arrival
                    now, hold = time.monotonic(), self.hop_delay
                    release = None if hold is None else hold.release(request, now)
                    if release == DROP:  # lost on the hop: never queued, never seen
                        continue
                    arrived = now if release is None else release
                    item = (request, due(request.budget_ms, arrived), hold, now, release)
                    if not _offer(inbox, item, ended.is_set):
                        return
                    depth = inbox.qsize()
                    with self._peak_lock:
                        self.inbox_peak = max(self.inbox_peak, depth)
            except grpc.RpcError:
                pass  # the previous hop cancelled or dropped; this handler is ending too
            finally:
                _offer(inbox, _DONE, ended.is_set)

        def stuck() -> bool:  # stop waiting on a full outbox: the stream is ending
            return call.done() or self.channel is not channel

        def gone() -> bool:  # stop holding a delayed message: no one will take its result
            return stuck() or not context.is_active()

        threading.Thread(target=pump, daemon=True).start()

        def run(group: list) -> None:
            """Check each message of a group from collect(), then handle those left."""
            ready = []
            for request, deadline, hold, entered, release in group:
                if release is not None:  # only ever alone: a held message is not batchable
                    if not sleep_until(release, gone, POLL_SECONDS):
                        return  # the stream is ending; the loop's checks say how
                    hold.held(request, entered, time.monotonic())
                self.order.check(request.rid, request.attempt, request.step)
                if deadline is not None and time.monotonic() >= deadline:
                    self._expire(request)
                    continue
                ready.append((request, deadline))
            if not ready:
                return
            me, outs = threading.get_ident(), []
            with self._busy_lock:
                self._working[me] = time.perf_counter_ns()
            try:
                outs = self._handle_batch(ready, context, next_epoch)
            finally:
                with self._busy_lock:
                    self._busy_ns += time.perf_counter_ns() - self._working.pop(me)
                    self._steps += sum(out is not None for out in outs)
            for out in outs:
                if out is not None:  # None: refused with a Nack, nothing to pass on
                    if counters is not None:
                        counters.count(out)
                    _offer(outbox, out, stuck)

        pending = None  # a message collect() handed back, to run before the inbox's next
        try:
            while not call.done():
                if self.channel is not channel:  # a route update replaced this stream's
                    moved = True  # route; its target epoch is stale from now on
                    break
                if pending is not None:
                    request, pending = pending, None
                else:
                    try:
                        request = inbox.get(timeout=POLL_SECONDS)
                    except queue.Empty:
                        continue
                if request is _DONE:
                    break
                group, pending = batching.collect(request, inbox, max_batch, window_ms)
                run(group)
        finally:
            ended.set()
            if not _offer(outbox, _DONE, stuck):
                call.cancel()  # the outbound stream must end even with its queue full
            if counters is not None:  # here so that every way out of the loop reports
                metrics.send_counters(context, counters)
            with self._route_lock:
                self._inboxes.discard(inbox)
        if moved:
            context.abort(
                grpc.StatusCode.UNAVAILABLE,
                "the route to the next stage changed; open a new stream",
            )
        try:
            call.result()
        except grpc.RpcError as err:
            context.abort(
                grpc.StatusCode.UNAVAILABLE,
                f"next hop failed: {err.code().name}: {err.details()}",
            )
        return protocol_pb2.Empty()

    def _expire(self, request: protocol_pb2.StepRequest) -> None:
        with self._expired_lock:
            self.expired += 1
        log.warning(
            "dropped %r attempt %d step %d: its deadline passed before it ran",
            request.rid,
            request.attempt,
            request.step,
        )

    def _nack(self, request: protocol_pb2.StepRequest, reason: str) -> None:
        self.nacks.put(
            protocol_pb2.Nack(
                stage=self.stage_index,
                epoch=self.own_epoch,
                rid=request.rid,
                attempt=request.attempt,
                step=request.step,
                reason=reason,
            )
        )

    def _fenced(self, request: protocol_pb2.StepRequest) -> str | None:
        """The Nack reason that refuses request by epoch, or None (R3.11 rules 1 and 2).

        own_epoch and upstream_epoch are read without the lock: each is one int, so a read
        is never torn, and a message checked just before an update is judged by the epoch
        a moment earlier, which the gateway learns of at once from the Nack.
        """
        if request.target_epoch != self.own_epoch:
            return "WRONG_EPOCH"
        if request.sender_epoch != self.upstream_epoch:
            return "BAD_SENDER"
        return None

    def _handle(
        self,
        request: protocol_pb2.StepRequest,
        context,
        next_epoch: int,
        deadline: float | None = None,
    ):
        admitted = self._admit(request, context)
        if admitted is None:
            return None
        inputs, cache = admitted
        try:
            out = self.worker.step(inputs, request.start_pos, cache)
        except (ValueError, IndexError) as err:
            self.store.free_cache(request.rid, cache)  # the cache may be half written
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(err))
        except Exception as err:
            self.store.free_cache(request.rid, cache)
            log.exception("step %d of %r failed", request.step, request.rid)
            context.abort(grpc.StatusCode.INTERNAL, f"stage failed: {type(err).__name__}")
        return self._output(request, out, next_epoch, deadline)

    def _handle_batch(self, items: list, context, next_epoch: int) -> list:
        """Handle decode steps of different requests in one model call (pllm.batching).
        Each is fenced and checked against its cache as in _handle; the ones admitted share
        the call. The outputs, None for a refused one, are in the order of items."""
        if len(items) == 1:
            return [self._handle(items[0][0], context, next_epoch, items[0][1])]
        admitted = [self._admit(request, context) for request, _ in items]
        run = [(i, *one) for i, one in enumerate(admitted) if one is not None]
        outs: list = [None] * len(items)
        if not run:
            return outs
        caches = [cache for _, _, cache in run]
        try:
            rows = self.worker.step_batch(
                [inputs for _, inputs, _ in run], [items[i][0].start_pos for i, _, _ in run], caches
            )
        except Exception as err:
            for i, _, cache in run:  # every cache in the call may be half written
                self.store.free_cache(items[i][0].rid, cache)
            if isinstance(err, (ValueError, IndexError)):  # a bad input, as in _handle
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(err))
            log.exception("a batch of %d steps failed", len(run))
            context.abort(grpc.StatusCode.INTERNAL, f"stage failed: {type(err).__name__}")
        for row, (i, _, _) in enumerate(run):
            request, deadline = items[i]
            outs[i] = self._output(request, rows[row : row + 1], next_epoch, deadline)
        return outs

    def _admit(self, request: protocol_pb2.StepRequest, context):
        """The inputs and cache for a step, or None if it is refused with a Nack."""
        reason = self._fenced(request)
        if reason is not None:
            log.warning(
                "%s: %r step %d target %d sender %d, this stage %d upstream %d",
                reason,
                request.rid,
                request.step,
                request.target_epoch,
                request.sender_epoch,
                self.own_epoch,
                self.upstream_epoch,
            )
            self._nack(request, reason)
            return None
        inputs = self._inputs(request, context)
        if len(inputs) != request.length:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"length {request.length} but the payload carries {len(inputs)} positions",
            )
        try:
            return inputs, self.store.acquire(request.rid, request.start_pos, request.attempt)
        except Stale as stale:
            log.warning("STALE_ATTEMPT: %s", stale)
            self._nack(request, "STALE_ATTEMPT")
        except Gap as gap:
            log.warning("GAP: %s", gap)
            self._nack(request, "GAP")
        return None

    def _output(self, request, out: torch.Tensor, next_epoch: int, deadline: float | None):
        """The message a computed step passes on: a result from the last stage, else the
        hidden states for the next one."""
        if self.last:
            top, best = out[-1].max(dim=-1)  # same greedy choice as the reference runner
            chosen, logit = int(best.item()), float(top.item())
            return protocol_pb2.StepResult(
                rid=request.rid,
                attempt=request.attempt,
                step=request.step,
                epoch=request.target_epoch,
                token=chosen,
                top_logit=logit,
            )
        return protocol_pb2.StepRequest(
            rid=request.rid,
            attempt=request.attempt,
            step=request.step,
            start_pos=request.start_pos,
            length=request.length,
            target_epoch=next_epoch,
            sender_epoch=self.own_epoch,
            replay=request.replay,
            activations=wire.tensor_to_proto(out),
            budget_ms=budget_ms(deadline, time.monotonic()),
        )

    def _inputs(self, request, context) -> torch.Tensor:
        kind = request.WhichOneof("payload")
        first = self.worker.stage.first
        if kind != ("tokens" if first else "activations"):
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"stage {'0' if first else '1'} takes {'tokens' if first else 'activations'}, "
                f"got {kind or 'no payload'}",
            )
        if first:
            return torch.tensor(list(request.tokens.ids), dtype=torch.int64)
        try:
            return wire.tensor_from_proto(request.activations)
        except wire.BadTensor as err:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(err))


def serve(
    worker: StageWorker,
    bind: str,
    *,
    next_address: str | None = None,
    results_address: str | None = None,
    own_epoch: int = 0,
    next_epoch: int = 0,
    max_workers: int = 8,
    inbox_size: int | None = None,
) -> tuple[grpc.Server, StageServicer, int]:
    """Start serving a worker on bind (for example '0.0.0.0:50051'; port 0 picks a free
    one). Returns the running server, its servicer and the port it listens on."""
    servicer = StageServicer(
        worker,
        next_address=next_address,
        results_address=results_address,
        own_epoch=own_epoch,
        next_epoch=next_epoch,
        inbox_size=inbox_size,
    )
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers),
        options=wire.channel_options(worker.stage.config.hidden_size),
    )
    protocol_pb2_grpc.add_StageServicer_to_server(servicer, server)
    port = server.add_insecure_port(bind)
    if port == 0:
        raise OSError(f"could not listen on {bind}")
    server.start()
    log.info("stage %s listening on port %d", "last" if worker.stage.last else "first", port)
    return server, servicer, port
