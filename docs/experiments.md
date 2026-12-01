# Experiments

How to run each experiment and what it reports. Start the system first as in
[running.md](running.md); the components are described in [design.md](design.md).

## X5 and X6: crash recovery and stale outputs

`pllm.x5` kills a stage with requests in flight (R7.12). `pllm.x6` suspends a stage past
the heartbeat timeout, lets a replacement serve, then resumes the old process (R7.13,
R6.8). Each does it to Stage 1 and to Stage 0 in every repeat (`--stages`, default `1 0`),
5 repeats. Both are clients of a running system, run on the gateway's laptop, read the
gateway's metrics file, and send faults to the supervisor of the stage's laptop.

One repeat sends 4 requests of 64 tokens together (`--length` 128 prompts) and injects the
fault once every one has 20 tokens and none has ended.

Reference: before any fault, prompts of the prompt set run one at a time, in order, and the
first 4 that give all 64 tokens are kept. This is the fault-free output of the same running
system. When every address in the hosts file is the runner's laptop (one host, fp32, batch
1), tokens and top logits must match it bit for bit. Across two laptops the tokens must
match, and no bit-exact claim is made.

### Setup on two laptops

Set `PLLM_CONFIG` on both to a hosts file with this session's addresses (see
[Hosts and ports](#hosts-and-ports)). In both files `[supervisor0]` must hold the Windows
laptop's address and `[supervisor1]` the Mac's, or delete both tables to use the stages'
addresses. A copy of `config/hosts.toml` keeps `127.0.0.1` there, and then no fault from
the other laptop arrives. Use the same commit on both laptops.

Each run records the round trip. Measure it before starting the system, since the probe's
echo server uses the stage's port. Stop the echo server afterwards.

```
# Windows, then stop it with Ctrl-C once the probe is done
uv run python -m pllm.netcheck serve --roles stage0
# macOS
uv run python -m pllm.netcheck probe --roles stage0
```

Then start the system. For X6, name each stage's thread count here, since the standby needs
the same one (the launcher writes it to its run record only when it stops):

```
# Windows (Stage 0)
uv run python -m pllm.launch smollm2-135m --roles stage0 --threads <Windows n>
# macOS terminal 1 (gateway and Stage 1)
uv run python -m pllm.launch smollm2-135m --roles gateway stage1 --threads <Mac n>
```

X5 needs nothing more:

```
# macOS terminal 2
uv run python -m pllm.x5 smollm2-135m --metrics runs/<gateway>.metrics.jsonl --rtt-ms <ms>
```

X6 also needs a standby on each laptop whose stage it suspends. A supervisor never restarts
a suspended worker, which is still running and still holds its port, so `pllm.standby`
starts the replacement when the runner asks: a second supervised worker of that stage on
the stage's port plus 100 (50151 or 50152), asked for on the supervisor's port plus 100
(50161 or 50162). It loads no weights while idle. Its `--threads` must be the number given
to that laptop's launcher.

```
# Windows, second terminal
uv run python -m pllm.standby smollm2-135m --stage 0 --threads <Windows n>
# macOS terminal 3
uv run python -m pllm.standby smollm2-135m --stage 1 --threads <Mac n>
# macOS terminal 2
uv run python -m pllm.x6 smollm2-135m --metrics runs/<gateway>.metrics.jsonl --rtt-ms <ms>
```

With the Windows firewall on, the Stage 0 rule under [Windows setup](#windows-setup) must
also allow the replacement's two ports: `-LocalPort 50051,50061,50151,50161`. The standby,
like the supervisor, has no authentication.

**Host B memory.** From the suspend until the repeat is restored, X6 on Stage 0 holds two
Stage 0 workers on the Windows laptop, the suspended one and its replacement. Each is held
to the 0.7 GiB worker budget (R1.7), so the budget for these repeats is 1.4 GiB, plus the
standby process (36 MiB for its Python process, measured on Windows 11 with
`uv run python -c "import psutil, pllm.standby; print(psutil.Process().memory_info().rss)"`).
That is more than the 0.7 GiB budget and more than the lowest available memory in the first
R1.7 measurement, 1.28 GiB, so close other programs first. Each X6 line has the stage
laptop's available memory before the fault and with both workers loaded
(`stage_free_ram_bytes`). X5 and X6 on Stage 1 keep Host B at one worker.

### One laptop

```
uv run python -m pllm.launch smollm2-135m --threads <n>
uv run python -m pllm.x5 smollm2-135m --metrics runs/<gateway>.metrics.jsonl
# for X6, one more terminal each, with the same thread count
uv run python -m pllm.standby smollm2-135m --stage 0 --threads <n>
uv run python -m pllm.standby smollm2-135m --stage 1 --threads <n>
uv run python -m pllm.x6 smollm2-135m --metrics runs/<gateway>.metrics.jsonl
```

### What is reported

Output: one JSON line per reference request, one per repeat, one aggregate per stage with n,
mean, stdev, min and max over its passed repeats, and a summary, in a `.jsonl` file next to
the run record in `runs/` (named in the record as `results_file`) and on stdout. The record
has the network, `--rtt-ms` (required across two laptops), the gateway's commit and its
heartbeat timeout.

- **Recovery times** are the gateway's recovery parts (see [Recovery time](#recovery-time)):
  `detection_ms`, `respawn_ms`, `weight_load_ms`, and per request `replay_prefill_ms` and
  `total_ms` (a repeat's value is their mean, with `total_ms_max`). Detection runs from the
  dead epoch's last beat, so it is an upper bound on fault to detection. The weight load is
  the new worker's own duration; no times of two clocks are subtracted. X5 also gives
  `supervisor_respawn_s`, the supervisor's own time from noticing the exit to the new
  worker listening, weight load included; it overlaps the parts. In X6, `respawn_ms` runs
  to the replacement's registration, so it includes the runner's reaction and the
  standby's start.
- **Stale outputs.** `discards_by_reason` counts every drop in the repeat's lines.
  `late_by_reason` (X6) counts the resumed process's outputs among those written after
  the resume was sent: for Stage 1, results carrying its old epoch; for Stage 0, Stage 1's
  refusals (`stale_nack:BAD_SENDER`) of steps from before the fault. Per request,
  `stale_discarded` is the report's count, which sees dropped results only, not Nacks.
- **Duplicate tokens at the client** are counted per request and summed.
- `held_s` (X6) is the time from sending the suspend to sending the resume, on the
  runner's clock.

A repeat fails, and lists why, when a check fails or cannot be made: the fault did not take
effect (a request ended before it, no declared death, no new epoch, a request that did not
replay from at least token 20), another death or request in the repeat, a missing recovery
line or time, a divergence, a duplicate or missing token, output unlike the reference, or a
dropped result with no `discard` line. X6 also fails a repeat when the death was not found
by the heartbeat timeout, the replacement did not serve, the old process was gone, no late
output arrived, one was accepted (or Stage 1 ran a late step of the old Stage 0), the
stage was suspended for 8 s or more (see "Limits" under
[Failure detection](#failure-detection)), or the system could not be restored. The exit
code is 0 only when every planned repeat of every stage ran and passed. Fewer than 5
repeats, or another load (`--requests`, `--new-tokens`, `--fault-at`), needs `--trial`,
which the record keeps.

**A late output is not certain.** A suspended Stage 0 holds the steps the gateway goes on
sending it, and sends them on when resumed. A suspended Stage 1 loses what it has not yet
read once Stage 0 moves its route to the replacement and closes the old connection, so it
sends a late result only if it was suspended with a step in hand. A repeat in which it held
none shows nothing about rejection and fails. `--extra-attempts N` (default 0) runs such a
repeat again, at most N times per stage, only when that is its one failure. The earlier
attempt stays in the output marked `replaced` and is listed in the summary. Report how many
there were.

The replacement must load and serve before the 8 s are up, of which the heartbeat timeout
takes the first 5 s by default, leaving about 3 s. If repeats fail on that, free memory on the stage's laptop. Detection
also needs the gateway's `--heartbeat-timeout` to stay well below 8 s.

**Restoring.** After each X6 repeat the runner kills the old worker through its supervisor,
which starts a new one that takes over from the replacement, and then stops the
replacement. The suspended worker is resumed on every way out of the runner, errors and
Ctrl-C included. A runner that is killed outright cannot do that: resume the stage by hand
(`curl -X POST -H "Content-Type: application/json" http://<laptop>:50062/resume`, 50061
for Stage 0), kill it the same way with `/kill`, and restart its standby.

`uv run pytest tests/test_x5.py tests/test_x6.py` runs both experiments against real
supervised worker processes of a small random model, with no downloaded weights.

## X1a: the split against the single process

`pllm.x1a` runs the 50 prompts of one length through the single-process model and through
the two-stage split at the split points 1, n/4, n/2, 3n/4 and n-1. It writes one JSON line
per prompt and split with the exact token match and the maximum logit difference over the
full vocabulary, then a summary line, to a `.jsonl` file next to the run record in `runs/`
(named in the record as `results_file`) and to stdout. It exits with 0 only at 100 percent
token match with finite differences; a non-finite difference is written as `null` with
`non_finite` true, so every line is strict JSON.

```
uv run python -m pllm.x1a smollm2-135m --threads 6 --length 128
```

`--threads` is required and is the same for the reference and the split, because equality
holds only at one thread count. Use the same value on a later run you compare with. The
run record in `runs/` keeps each prompt's reference tokens and top logits with a sha256
that also covers the model, prompt set, length, token count and thread count. The checksum
detects a changed reference on the same host. It differs across hosts, because the top
logits differ in their low bits there, so across hosts compare the stored tokens per prompt
and report agreement. The summary line also gives the inter-op
thread count. The stored logit summary is the top logit per step, not the full logits. `--length` is 16, 128 (the default)
or 512; `--count` limits the run to the first prompts.

## X2: throughput against concurrency

`pllm.x2` serves the same requests at concurrency 1, 2, 4, 8 and 16, either through the
pipeline or in one process round-robin without batching. Both modes run a closed loop: c
requests are outstanding, and a finished one is replaced by the next at once. Each cell has
`--requests` requests (default 32, at least twice the concurrency) over the prompt set's
passages of `--length` tokens (default 128), with `--new-tokens` (default 64), after one
untimed warm-up request. Cells run repeat by repeat (`--repeats`, default 5).

Pipeline mode is a client of a running system. Start it with `pllm.launch`, then pass the
gateway's metrics file (the newest `runs/*.metrics.jsonl`):

```
uv run python -m pllm.launch smollm2-135m
uv run python -m pllm.x2 pipeline smollm2-135m --metrics runs/<gateway>.metrics.jsonl
```

Single mode loads the whole model in its own process, serves at most 14 requests at a time
like the gateway (the rest wait in arrival order), and writes its own metrics file:

```
uv run python -m pllm.x2 single smollm2-135m
```

`--threads` sets its torch threads (default: the physical cores). The run record keeps the
process's lifetime peak RSS after load and at the end, its RSS just after load, and the
largest RSS sampled while serving, so a load peak and the settled size are told apart.
`--budget-mib` names the budget they are read against; the record states it and makes no
claim about a breach.

Throughput, TTFT, TPOT and stage utilisation are computed by `pllm.report` from the metrics
file, so they use the gateway's clock and the definitions given there. In pipeline mode the
runner also counts ordering violations: steps that do not rise per request and attempt on the
gateway's two hops, and client streams whose steps are not 0 to n - 1. The stages' own
ordering counters are not exported, so they are not part of this count.

Output: one JSON line per cell, one line per mode and concurrency with n, mean, stdev, min
and max over the repeats, and a summary, in a `.jsonl` file next to the run record in
`runs/` (named in the record as `results_file`) and on stdout. Each cell line also has a
sha256 of every prompt's tokens, so on one host the two modes can be compared. The exit
code is 0 only with zero ordering violations and no failed request.

## X1b: agreement across the laptops

`pllm.x1b` sends each prompt of an X1a run through the two-laptop pipeline once, one request
at a time, and compares the tokens with each host's single-process reference (the X1a run
records). Across hosts the result is agreement, never exact equality.

First run X1a on each laptop with the same length and token count. Host B's record comes from
issue #17's run; copy its `runs/<utc>-x1a.json` into `runs/` on Host A. Then start the system
(see "Starting the system" in [running.md](running.md): Stage 0 on Host B, the gateway and Stage 1 on Host A) and run, on
Host A:

```
uv run python -m pllm.x1b smollm2-135m --metrics runs/<gateway>.metrics.jsonl --reference runs/<host A>-x1a.json runs/<host B>-x1a.json
```

Each record is checked before any request is sent: an x1a record with status ok, its
reference checksum recomputed over its settings, the prompt set and its entries, the same
model, revision, length and token count in every record, and each stored prompt equal to the
prompt set's. The records must come from two different hosts; `--trial` allows records from
one host for a trial run, and the run record then has `trial: true`. The length, token count
and prompts come from the records. `--metrics` is the running gateway's file; it is read to
refuse a gateway serving another model or revision and for the split point, and the first request waits until both stages beat in it (up to `--wait`
seconds, default 120), since a request sent earlier is refused. `--rtt-ms` puts a round-trip
time from `pllm.netcheck` into the run record.

Per prompt and reference:

- `first_divergence`: the first step whose token differs, `null` if none.
- `agreed_tokens`: the steps before it (all if none), out of `compared_tokens`, the tokens
  streamed.
- `max_logit_diff`: the largest difference of the chosen token's logit over the steps up to
  and including the first divergence. The wire and the X1a record carry only that logit, so
  this is not the full-vocabulary difference of X1a.

The gateway stops at end of sequence and the reference does not. A stop on the token the
reference also chose agrees; a stop on another token diverges there. Per reference, the
summary gives sequence agreement (the percent of prompts whose tokens all agree), token
agreement (agreed over compared tokens), the smallest and median first divergence, and the
largest logit difference.

Output: one JSON line per prompt and reference, then one summary per reference, in a `.jsonl`
file next to the run record in `runs/` (named in the record as `results_file`) and on stdout.
The record keeps the command (`argv`), each reference's file, host and checksum, and the
pipeline's tokens and top logits per prompt, so a later comparison needs no rerun. The exit
code is 0 when every request completed; agreement is reported, not asserted.

## X3: bytes per hop

`pllm.x3` measures the serialized bytes per message on each hop for one prompt length. It
sends `--count` prompts (default 5) of `--length` tokens (16, 128 or 512) one at a time with
`--new-tokens` (default 128; decoding stops earlier at end of sequence), then waits for the
gateway to stop and reads its metrics file.

Stage 0 to Stage 1 never passes the gateway: Stage 0 returns its byte counts when its stream
ends, and the gateway writes the totals for the whole run when it stops. So one gateway run
gives one length, and its file must hold this run's requests only. A restarted gateway is not
rejoined by the stages, so start both laptops again for each length. Run the gateway in its
own terminal and stop it first, while the stages are up: the launcher stops Stage 1 before the
gateway when both run under one launcher, which can lose Stage 0's counts.

For each length (16, 128, 512), on a freshly started system:

```
# Windows (Stage 0)
uv run python -m pllm.launch smollm2-135m --roles stage0
# macOS terminal 1 (gateway)
uv run python -m pllm.launch smollm2-135m --roles gateway
# macOS terminal 2 (Stage 1)
uv run python -m pllm.launch smollm2-135m --roles stage1
# macOS terminal 3
uv run python -m pllm.x3 smollm2-135m --length 16 --metrics runs/<gateway>.metrics.jsonl
```

X3 sends its first request once both stages beat in the gateway's file, since a request sent
earlier is refused and its line would fail the run. When X3 prints "stop the gateway now",
press Ctrl-C in terminal 1. X3 waits up to `--wait` seconds (default 600, also the limit for
the stages) for the file's `run_end` line, writes its results, and exits. Then stop
Stage 1 and Stage 0. `--rtt-ms` puts a round-trip time from `pllm.netcheck` into the run record.

Per hop and phase it gives messages, bytes, payload bytes, positions, bytes per position and
bytes per message, and the overhead per message (bytes minus payload over messages): the mean,
and for the gateway's two hops, which have one line per message, also the largest. Bytes are
the protobuf serialized size; gRPC's 5 bytes per message and HTTP/2 framing are not included.

Only Stage 0 to Stage 1 carries activations: the gateway sends token ids to Stage 0 and gets
one token and its logit per step from Stage 1. So the check is on that hop, per phase:

- payload bytes equal positions x hidden size x 4 B exactly (hidden size from the model's
  `config.json`, 576 for smollm2-135m);
- the mean overhead per message is at most 128 B (45 to 49 B measured on loopback with the
  test model; only the shape and position fields grow with the length, by a few bytes);
- its positions equal those the gateway sent to Stage 0, so no step was lost or added.

X3 refuses a metrics file that is for another model or already has requests, an end or an
unreadable line. The run fails, with the reasons in the summary, when the file has no
`run_end` in time, Stage 0's totals are incomplete, a line is unreadable, a request in the
file is not this run's, a request failed, or a request decoded fewer than `--new-tokens`
tokens (it stopped at end of sequence). Output: one JSON line per hop and phase, then a
summary with the measured overhead, each request's decoded token count and the check, in a `.jsonl` file next to the run record
in `runs/` (named in the record as `results_file`) and on stdout. The record keeps the
command (`argv`), the settings, the hidden size and each request's output tokens. The exit
code is 0 only when the check passes.

## X4: latency against injected hop delay

X4 adds a delay d to every message of the two hops that cross the LAN: gateway to Stage 0
(held at the gateway's send) and Stage 0 to Stage 1 (held at Stage 1's receive). Both are on
Host A, so one machine and one clock inject it. The Stage 1 to gateway hop stays on Host A
and is not delayed. The delay is pipelined: each message is released d after it entered the
hop, so messages that enter together leave together. It counts as transit: no budget is
reduced by it, and Stage 1 sets a step's deadline from its release.

Expectation, stated before any result: about 2 x d is added per token (2, 10, 40 and 100 ms
for d = 1, 5, 20 and 50 ms) at concurrency 1, so the slope of per-token latency (TPOT)
against d is 2.0 there. At concurrency 4, queueing at small d hides part of the delay, so a
lower slope is expected; it is reported, not checked. The runner writes this as the first
line of its output. Throughput is about
min(c / T, 1 / slowest stage time) with T = compute + base + 2 x d per token, so X4 runs at
concurrency 1 and 4.

The delay is set while the system runs, so Host B starts once. `--hop-delay-control` makes
the gateway and Stage 1 read d in ms from `runs/hop_delay_ms` every 0.2 s; each writes the
value it applied to `runs/hop_delay_ms.gateway` or `runs/hop_delay_ms.stage1`, and the
gateway writes a `hop_delay` line to its metrics file for each change. Without the flag
nothing reads the file, and the launcher removes it at start, so it starts at 0 ms.

Two laptops, Host B first:

```
uv run python -m pllm.launch smollm2-135m --roles stage0
```

Host A:

```
uv run python -m pllm.launch smollm2-135m --roles gateway stage1 --hop-delay-control
uv run python -m pllm.x4 smollm2-135m --metrics runs/<gateway>.metrics.jsonl
```

On one host, `uv run python -m pllm.launch smollm2-135m --hop-delay-control` and the same
`pllm.x4` command. The flag needs both the gateway and Stage 1 on the laptop.

Before each cell the runner writes d and waits for both acks, so each cell's delay is
confirmed. Defaults: delays 0, 1, 5, 20 and 50 ms (`--delays`), concurrency 1 and 4, 5
repeats, 16 requests per cell, 32 new tokens, prompts of 128 tokens. Delays are interleaved
inside each repeat in an order rotated per repeat, so slow drift of the network spreads over
every delay. Each cell is an X2 pipeline cell with its `delay_ms`. Then one aggregate per
delay and concurrency (throughput, TPOT and TTFT mean and p50, each with n, mean, stdev, min
and max over the repeats), one fit per concurrency (least-squares slope of the per-cell TPOT
mean against d with a 95% confidence interval, whether it holds 2.0, and whether that
concurrency is the checked one) and the X2 summary.

A sleep can wake late, so a message can be held longer than d. The gateway and Stage 1 each
note every message's real hold on their own clock and append it to
`runs/hop_delay_ms.gateway.held.jsonl` or `runs/hop_delay_ms.stage1.held.jsonl`. Each cell
line has, per hop, n, p50, p99 and min of the hold and how many holds were below d (should be
0), and `achieved_delay_ms`, the mean hold over both hops. A second fit per concurrency, of
TPOT mean against `achieved_delay_ms`, sits beside the checked one and is never checked. If
the two slopes differ, late wake-ups account for the difference, not the pipeline.
The fits state; they assert nothing. The file goes to `runs/` next to the run record. At the
end the delay is set back to 0.

Timeouts: `--timeout` (per request, default 300 s) must be at least twice the network time of
one request at the largest delay, and the runner refuses less. The gateway's step timeout
(default 10 s) is far above the 2 x (d + 4.5) ms plus compute a step needs at d = 50.

Not done here: the optional toxiproxy cross-check.

## X7: overload with bounds on and off

`pllm.x7` offers requests to a running gateway faster than it can serve them, to show what
the bounds do (R7.14). It is open loop: requests arrive on a Poisson schedule whether or not
earlier ones have been answered, so a gateway that falls behind builds a queue instead of
slowing the load. The schedule comes from a seed, and every setting is offered the same one.

The setting under test is the gateway's, set when it starts. Start a fresh system for each
one. A restarted gateway does not take back the old stages, so restart both laptops. For
example, on the laptop with the gateway and Stage 1, then on the Windows laptop:

```
uv run python -m pllm.launch smollm2-135m --roles gateway stage1 --admission-queue 8 --credits 8
uv run python -m pllm.launch smollm2-135m --roles stage0
```

On both laptops the hosts file named by `PLLM_CONFIG` needs `[supervisor0]` set to the
Windows laptop's address on the network in use. A copy of `config/hosts.toml` keeps
`127.0.0.1` there: Stage 0's supervisor then listens only on its own laptop, every memory
sample from the other one fails, and the run does not pass. Delete the table to use Stage
0's address, or set it. The supervisor's port (50061) must be reachable.

The settings are the bound on and off, `--admission-queue 8` and `--admission-queue off`,
both with `--credits 8`, then the bound on with `--credits` 1, 2 and 4.

Start the bound-off setting with `--no-kv-admission` as well. KV admission (R5.3) also
reserves for waiting requests, so with it on the queue is still bounded: at the committed
budget, 72 requests of 128 prompt and 32 new tokens. Only running requests hold a cache on
Stage 0, at most the running slots, so turning it off does not let waiting requests use
Host B memory. A bound-off run with any refusal does not pass. At 22 requests of that size
(8 waiting and 14 running), KV admission does not bind in the bound-on settings.

With the first setting running, measure the capacity once and choose a rate well above it.
Use that rate for every setting:

```
uv run python -m pllm.x7 capacity smollm2-135m --metrics runs/<gateway>.metrics.jsonl
uv run python -m pllm.x7 run smollm2-135m --metrics runs/<gateway>.metrics.jsonl --rate <requests per second>
uv run python -m pllm.x7 report runs/<first>-x7.jsonl runs/<second>-x7.jsonl --out runs/x7-report
```

- `run` sends `--requests` requests (default 120) of the prompt set's passages of
  `--length` tokens (default 128) with `--new-tokens` (default 32) and a `--timeout` of
  120 s each. The runner runs on the gateway's laptop, since it reads the metrics file.
- It reads Stage 0's memory every 0.5 s from `[supervisor0]` in the hosts file, so that
  table, if there is one, must name an address of the Windows laptop that this laptop can
  reach. The peak is compared with `--budget-mib` (default 716.8, the 0.7 GiB worker budget
  of R1.7): the worker's lifetime peak, which includes loading the model, or the largest
  sample where there is no lifetime peak (`peak_source` says which; samples can miss a
  spike between two of them). A reading over the budget is over it. Otherwise memory is
  unknown when nothing could be read, when the reading taken after the load failed, or
  when the worker was restarted during the load.
- Each run writes a `.jsonl` file next to its run record in `runs/`: the setting, the
  admission queue's depth over time, and one result with the counts of completed, refused
  (RESOURCE_EXHAUSTED), late (DEADLINE_EXCEEDED) and otherwise failed requests, p50, p95
  and p99 of TTFT, TPOT and end-to-end latency, and the queue and in-flight peaks. The
  percentiles are those of `pllm.report`, over completed requests only: with the bound on,
  read them beside the refused count.
- A run passes (exit code 0) when every offered request has its line, the load was above
  capacity (the offered rate was more than 1.1 times the completion rate, and at least one
  request of this run had to wait or was refused), the admission queue and the steps in
  flight stayed within their bounds, no beat showed a stage inbox over `stage_inbox`, and
  the worker was read as within the budget. Unknown memory does not pass. `failures` in
  the result says why a run did not. A beat adds up the inboxes of a stage's open streams,
  one in a run with no fault, and samples them every 0.5 s.
- `report` writes `table.md`, one row per setting, and `queue_depth.png`. For each run
  with the bound on it says whether the end-to-end p99 is below that of the bound-off run
  with the same credits, with the refused count beside it; a setting with no bound-off run
  is not compared. It refuses runs that were offered different loads.

## X9: capacity-aware layer split

`pllm.capacity.choose_split` picks the split point k from two straight lines per host (memory,
and time of one decode step, against the number of layers) and each host's free memory
(requirement R8.6). It allows a k only if Host B gets fewer layers than an even split
(k below half) and both stages fit their free memory, and takes the one whose slower stage is
fastest (on a tie, the smaller k). If no k is allowed it says why and returns none. It is a
pure function with no defaults: every number comes from `pllm.hostmem` and `pllm.x9 probe`.
When speed and memory alone would give Host B half the layers or more, the result says
`forced_below_even`: then the rule chose k, not the measurements.

`pllm.x9` has four steps: `probe` (each laptop measures its own stage), `choose` (macOS),
`run` (macOS, once per split point) and `summary` (macOS). The definitions are at the top of
`src/pllm/x9.py`.

The split point of a sweep is set with `--split-point K` on `pllm.launch` (also on
`pllm.supervisor` and, with `--stage`, on `pllm.worker`), so no file changes and the committed
`[split]` stays as it is. Give both laptops the same K. The gateway accepts a stage only with
the layer range of its own K: a laptop started with another one is rejected and restarted
every few seconds, no request runs, and `run` gives up after `--wait`. The override is for
this sweep: the run records of other experiments name the committed split point.

Use the same commit on both laptops with no uncommitted changes, set `PLLM_CONFIG` on both,
keep the chargers in and close other programs. In the commands, `TB` and `TA` are the torch
thread counts of Host B (Windows) and Host A (macOS); use the same ones in `probe` and
`pllm.launch`.

1. Measure each laptop, with no pllm process running:

```
# Windows
uv run python -m pllm.hostmem
uv run python -m pllm.x9 probe smollm2-135m --stage 0 --threads TB
# macOS
uv run python -m pllm.hostmem
uv run python -m pllm.x9 probe smollm2-135m --stage 1 --threads TA
```

2. Copy the two Windows records (`runs/<utc>-host-memory.json` and `runs/<utc>-x9-probe.json`)
   into `runs/` on the Mac and choose k there. 716.8 MiB is the stated Host B budget of
   0.7 GiB (R1.7); the smaller of it and the budget `hostmem` measured is used. Each layer
   also reserves KV cache for `--requests` (4) requests of `--positions` (160). The command
   prints k and the sweep: up to four split points from the even one (15) down to k. It
   exits 1 if there is no split.

```
uv run python -m pllm.x9 choose smollm2-135m --budget-b-mib 716.8 --hostmem-b runs/<B>-host-memory.json --probe-b runs/<B>-x9-probe.json --hostmem-a runs/<A>-host-memory.json --probe-a runs/<A>-x9-probe.json
```

3. Measure the round trip once (see "Host checks" in [running.md](running.md)), with no launcher running:

```
# Windows
uv run python -m pllm.netcheck serve --roles stage0
# macOS; note the median
uv run python -m pllm.netcheck probe --roles stage0
```

4. Start the monitor on Windows in its own terminal and leave it running for the whole sweep.
   It listens on stage 0's address, port 50071. With the Windows firewall on, add 50071 to
   the `-LocalPort` list of the rule under "Windows setup" in [running.md](running.md). It only reads, and has no
   authentication.

```
# Windows
uv run python -m pllm.x9monitor
```

5. For each K of the sweep, start both laptops afresh, run, and stop both launchers with
   Ctrl-C before the next K. Send no other request in between: the load peak counts only if
   the worker has served nothing yet. `run` refuses before the first request if
   that or anything else it can already see (the commits, the worker's arguments, the
   counters) would spoil the record.

```
# Windows
uv run python -m pllm.launch smollm2-135m --roles stage0 --threads TB --split-point K
# macOS, terminal 1
uv run python -m pllm.launch smollm2-135m --roles gateway stage1 --threads TA --split-point K
# macOS, terminal 2; <gateway> is the metrics file that this launch made in runs/
uv run python -m pllm.x9 run smollm2-135m --metrics runs/<gateway>.metrics.jsonl --budget-mib 716.8 --rtt-ms <median from step 3>
```

   Each run has 5 repeats at concurrency 1 and 4, with 16 requests of 128 prompt and 32 new
   tokens per cell. It exits 0 when the record is a complete measurement, whatever the
   result for Host B.

6. Compare the run records on the Mac, naming one for each K:

```
uv run python -m pllm.x9 summary --choice runs/<A>-x9-choice.json runs/<run 1>-x9.json runs/<run 2>-x9.json
```

It writes a markdown table next to its record: per split, tokens per second and each stage's
busy time (mean, spread and n over the repeats) from the gateway's clock; per deployment,
Host B's load peak, lifetime peak, sampled decode maximum and fault counts. It exits 0 only
if the chosen k is below the even split, every split of the sweep has a valid record, and
every record of the chosen k is within budget with no disk fault in its cells. A split may
be run again in a new deployment; give all its records and each value is shown. The weights
load once per deployment, so one deployment gives one load peak.

`--trial` on `choose` and `run` allows a rehearsal on one machine; a trial never passes.

What the memory numbers mean:

- Host B's numbers cover the whole worker process tree (on Windows the venv `python.exe` is a
  launcher with the interpreter as its child). A tree peak is the sum of each process's own
  lifetime peak, so it can only overstate the largest size at one moment.
- The load peak is the lifetime peak before any request. If the lifetime peak grows later,
  decoding set it. If it does not, decoding stayed at or below the load peak, and the largest
  sample taken during decoding (every 50 ms) is a lower bound for the decode peak.
- The ordinary page fault count on Windows (`num_page_faults` in psutil) includes soft
  faults, which need no disk, so it cannot show paging. It is reported and not judged. The
  judged counter is the per-process `HardFaultCount` that `NtQuerySystemInformation`
  returns, which counts faults that read from disk. Microsoft does not document that field,
  so it is used only when the documented fields after it match psutil; otherwise it is
  unknown.
- No disk fault in the cells means that this counter saw the worker read no page from disk
  while they ran. It does not show pages that were written out and never read back, or
  paging by other processes. A count above 0 does not say whether the page file or a mapped
  file (a program library or the weights) was read, so the criterion is then not shown.
  Faults during the load and the warm-ups are reported and not judged.
- An unknown value stays unknown and never passes. macOS gives no peak RSS for another
  process, so a budget verdict needs Host B to run Windows (or Linux).
- The monitor is a second process on Host B during X9, outside the worker's budget; its
  resident set is in each record (`monitor_rss_bytes`). X9 adds nothing to what the worker
  holds in memory, so the worker budget stays 0.7 GiB.


## Report

One command builds every table and plot from the metrics files (`pllm.report`). Reported
numbers come from it, never from the dashboard.

```
uv run python -m pllm.report                  # every runs/*.metrics.jsonl
uv run python -m pllm.report LOG_OR_DIR ...   # given files, or those in each folder
uv run python -m pllm.report --out DIR        # default runs/report
```

It writes `runs.csv` and `index.md` with one row per run, and a folder per run with
`summary.md`, `latency.csv`, `stages.csv`, `bytes.csv`, `recovery.csv`, `latency_cdf.png` and, when the
stages sent beats, `utilisation.png`. The report is built beside the output folder and
then replaces it whole, so a failed build leaves the old one. The command refuses a folder
it did not make, a file, and a folder that holds a log; anything added to a folder it made
is replaced with it. `runs/` is not committed.

Definitions, as in vLLM's serving benchmark, all on the gateway's one clock:

- Completed requests ended at end of sequence or at `max_tokens`; only they give latencies
  and throughput. The others are counted per outcome.
- TTFT is the first token minus arrival at the gateway, so time in the admission queue
  counts. TPOT is (last token minus first token) / (output tokens - 1), for requests with
  at least two tokens. End-to-end is the last token minus arrival.
- p50, p95 and p99 interpolate linearly between the nearest ranks (numpy's default). Each
  table gives n: a p99 of fewer than 100 requests is an interpolation.
- Throughput is the output tokens of completed requests over the window, from the first
  arrival of any request to the last token of a completed one.
- Busy time per stage is read off the beat totals at the two ends of the window, by
  straight-line interpolation between beats, separately per epoch. Since the totals count
  a step still running, the error at each end is at most the time between the two beats
  around it (0.5 s when beats are steady). `max_beat_gap_s` in `stages.csv` is the longest
  stretch of the window with no beat from that stage, for example a late first beat, a
  heartbeat that reconnected or beats that stopped, and `summary.md` warns when it is over
  1 s. Utilisation is busy time over the window; two streams working at once on one stage
  can push it above 1.
- Recoveries: one row per `recovery` line (see [Recovery time](#recovery-time)), times in
  ms. `stale_discarded` is counted here only: the request's results the gateway dropped
  (`hop` lines with `accepted` false) at an attempt from the previous recovery's attempt of
  that request (1 for the first) up to, not including, this recovery's, over the whole run.
  So a late result of a resumed old stage counts even when it arrives after the recovery
  line, and a request that recovers twice counts each result once. Nacks have no `hop` line
  and are not counted (the gateway's `stale_nack` count has them), nor is a result accepted
  on arrival and dropped only when its request took it, after a bump (`Gateway.discards`
  has it).

Plots for each experiment (X2 to X9) are added here by that experiment.

The final report, with the evidence table for every requirement, is [docs/report.md](report.md).
