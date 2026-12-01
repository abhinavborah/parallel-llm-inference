# Pipeline-parallel LLM inference with fault recovery: final report

Status: final, 2026-12-01. Results come from the two-laptop session of 2026-12-01 at commit 73ddae9, for every experiment of the session: X1a, X1b, X2, X3, X4, X5, X6, X7 and X9. X8 (micro-batching) ran later the same day from draft PR #155 (section 9.9). The only later change to `src/` is the heartbeat timeout default in `detection.py` (7ee765c); the X2, X4, X5, X6, X7 and X9 runs set the timeout by flag (`--heartbeat-timeout 5`). The IEEE version of this report is `docs/final-report/final-report.pdf`.

Rules for every number in this report:

- Numbers come from the scripts and their run records (`pllm.report`, the experiment runners in `pllm.x1a` to `pllm.x7`), never from the dashboard.
- Bit-exact equality is claimed only on one host, fp32, batch 1. Across the two laptops the result is agreement: agreement rate, first divergence position, largest logit difference.
- Latencies are measured at the gateway on one clock (`time.perf_counter_ns`). No time from one machine is subtracted from a time on the other.
- Host B (Stage 0) has a worker budget of 0.7 GiB peak RSS for the whole worker process.
- Two-laptop runs use the college Wi-Fi, with a phone hotspot as the fallback. The measured round-trip spread is stated with the results (section 8.3).
- A figure that was a check and not a recorded run is labelled as such.

## Contents

1. Introduction
2. Limitations
3. System description and architecture
4. Protocol
5. Guarantees and failure model
6. What was built
7. Contribution
8. Evaluation setup
9. Results
10. Evidence for Spec R1 to Spec R16
11. Evidence per claim and experiment
12. How to run
13. Conclusion

## 1. Introduction

Author: joint.

Large language models are often too big or too slow for one device. Pipeline model parallelism splits the layers across machines and passes activations between them. This project runs a small Llama-family model, SmolLM2-135M-Instruct, in CPU fp32 across two worker processes on two laptops, with a gateway that admits requests and drives greedy decoding.

The model would fit on one machine. It is split to show the distributed mechanisms, and the smaller laptop (Host B) forces a memory-aware split. The mechanisms are ordered per-request state, bounded queues, timeouts, restart of the failed worker with prompt replay, and rejection of stale outputs.

The central claims are:

- the pipeline's tokens equal single-process inference: bit-exact on one host, measured agreement across the two hosts;
- every token reaches the client exactly once, although computation is at-least-once;
- stale outputs from a dead or paused worker incarnation are fenced out by request, attempt, step and epoch;
- backpressure keeps queues and memory bounded.

## 2. Limitations

Author: joint.

These are stated before the results, because they shape how the results read.

- **Single-request latency is higher than single process.** Each token crosses two network hops (gateway to Stage 0, Stage 0 to Stage 1) and the hop back to the gateway. The pipeline is expected to gain throughput with concurrency, up to about 2x over the pipeline at concurrency 1, and that gain is not promised.
- **The gateway is a single point of failure.** It holds the authoritative token history, the request table and the epochs. There is no durable request log, so gateway failure is outside the fault model. Only workers are restarted.
- **Computation is at-least-once; delivery is exactly-once.** A replay recomputes the prompt and every token already sent. The gateway compares each recomputed token with the history and does not send it again, so the client sees each step once.
- **Agreement, not equality, across architectures.** Host A is macOS arm64 and Host B is Windows x86-64. The low bits of the logits differ across them, so two-laptop runs report agreement, never bit-exact equality.
- **A batched single process wins.** X2 compares the pipeline with single-process round-robin serving without batching. The batched single process on Host A, measured in X8 (section 9.9), reaches 202.6 tok/s at B = 8, above the batched pipeline's 55.1 tok/s.

Also:

- **Host B memory is tight.** The worker budget is 0.7 GiB peak RSS. The clean measurement of available memory gave a minimum of 1.28 GiB (2026-11-03, 60 samples); a reading with other programs open gave a minimum of 0.73 GiB (2026-11-07). Memory pressure and paging on Host B were reported during the first runs on the college Wi-Fi (#60, #124), so runs need other programs closed.
- **The network is shared Wi-Fi.** The first college Wi-Fi probes on 2026-11-26 had p95 round trips from 16 to 120 ms, with both laptops on battery (section 8.3). Later probes the same day were higher (p95 up to 179 ms, not recorded). #123 required a plugged-in rerun before timed runs; on 2026-12-01 both laptops were plugged in, one Host A probe gave a median of 17.36 ms (p95 69.44 ms) and Host B's launcher probes gave medians of 10.56 to 62.29 ms (section 8.3).
- **Failure detection is tuned for one network.** The heartbeat timeout default of 5.0 s was set from beat gaps measured across both laptops on the college Wi-Fi (largest 2406 ms, #124, one session); the same session had one stall of 8 s or more on the Stage 0 to Stage 1 stream, so a stall that long can happen, and another network needs its own measurement. A stage whose heartbeat stream breaks is treated as dead even if the process is fine, so a network blip costs a respawn and a weight reload.
- **No authentication.** No port has authentication. The Windows firewall rule limits the Stage 0 and supervisor ports to the other laptop's address; the ports on the Mac are open to the Wi-Fi.
- **One model presented.** All presented runs use SmolLM2-135M (#61). Qwen3-0.6B is pinned and its forward pass is tested, but its Stage 0 weights alone (840.1 MiB, computed from the checkpoint's tensor shapes) exceed the Host B budget.
- **A data-stream break is not a stage death.** If the Stage 0 to Stage 1 stream (or the gateway to Stage 0 stream) breaks while the heartbeats stay fresh, the requests in flight on it fail with UNAVAILABLE and are not replayed. This happened once, in X2 at concurrency 16, repeat 3: 14 of 32 requests failed, and no stage was declared dead (section 9.3).
- **The KV budget is computed, and Host B paged in its tuning run.** #42 recomputed the KV budget from measured use as 256.8 MiB against the committed 254.2 MiB, so the committed value is unchanged. In an overload run on 2026-12-01, with the editor open, Host B paged: 306 disk faults in the window, the worker trimmed from 442 to 329 MiB, and swap up 273 MB, while the bounds held and the peak was 517.5 MiB. X7 reports peak RSS, which does not rule out paging.
- **Not built:** partial replay (X10, decided against in #51), gateway durability, discovery and pairing, the toxiproxy cross-check for X4.

## 3. System description and architecture

Author: Member A for the gateway, metrics and launcher; Member B for the model, the stage worker, the supervisor and the fault injector.

### 3.1 Processes and placement

| Process | Laptop | Holds |
|---|---|---|
| Gateway (`pllm.gateway`) | Host A, macOS arm64, 24 GB | Tokenizer and `config.json` only; request table, epochs, admission, decode loop, result filter, metrics |
| Stage 1 (`pllm.worker --stage 1 --serve`) | Host A | Layers k to n-1, final norm, LM head, greedy argmax |
| Stage 0 (`pllm.worker --stage 0 --serve`) | Host B, Windows 11 x86-64 | Embedding (memory mapped) and layers 0 to k-1 |
| Supervisor (`pllm.supervisor`), one per laptop | Both | Starts its worker, restarts it after any exit, applies kill, suspend and resume |

```
client --Generate--> gateway --Steps--> Stage 0 --Steps--> Stage 1 --Push--> gateway --Token--> client
                       ^  ^                |                   |
                       |  +---Heartbeat----+                   |
                       +--------------Heartbeat----------------+
           (Beats and Nacks up; route updates and Frees down)
```

SmolLM2-135M has 30 layers and a hidden size of 576. The committed split point is k = 15 (`[split]` in `config/hosts.toml`). This is the even split, not the capacity-aware one: the function that chooses k from each host's free memory and speed, and the X9 sweep runner, are on `main` since PR #140; the sweep ran on 2026-12-01 and chose k = 4 (section 9.10, #64).

### 3.2 Model and reference

The forward pass (`pllm.model`) is written in PyTorch: RMSNorm, RoPE, grouped-query attention, SwiGLU, tied embeddings, explicit position-indexed KV tensors, and QK-norm for Qwen3. It loads safetensors weights directly. Hugging Face transformers is used only in tests, as the oracle. `pllm.reference` is the single-process runner on the same forward code. `pllm.split.InProcessSplit` cuts the model in one process; its logits are bitwise equal to the single process on one host.

Each model is pinned to a Hugging Face commit and every file is checked against its sha256 (`pllm.models`). The prompt set (`data/prompt_set.json`) holds 50 passages of The Adventures of Sherlock Holmes (Project Gutenberg ebook 1661), each cut to 16, 128 and 512 tokens, checksummed on load.

### 3.3 Stage worker

A worker loads only its layer range. Stage 0 reads embedding rows through the checkpoint's memory map, so only the rows of the tokens it sees enter memory, and the result stays bitwise equal to a full load. Each request id has its own KV cache (`pllm.kvstore`). For SmolLM2-135M a request costs 23,040 bytes per position per stage (layers x 2 x kv heads x head dim x 4, computed).

### 3.4 Gateway

The gateway tokenises the prompt, assigns a request id and attempt 1, sends the prompt to Stage 0 as one message at `start_pos` 0, and then sends one token per step. It owns the authoritative history, applies admission control, judges every deadline on its own clock and filters results before anything reaches the client.

### 3.5 Supervision, configuration and launch

The supervisor restarts its worker after any exit with no manual step, with a growing pause (0, 0.5, 1, 2, then 5 s) for crash loops, and never gives up. Every address comes from `config/hosts.toml` (or the copy named by `PLLM_CONFIG`). `pllm.launch` starts a laptop's share the same way on macOS and Windows and writes a run record.

### 3.6 Measurement

The gateway writes one JSON-lines metrics file per run. `pllm.report` builds every table and plot from those files. Each experiment runner writes its own results file next to a run record holding the commit, model, revision, split, thread count, host, OS, network, round-trip time, available memory and power state.

## 4. Protocol

Author: joint.

gRPC, package `pllm.v1`, schema version 3 (`pllm.proto.SCHEMA_VERSION`). The schema is in `src/pllm/proto/protocol.proto`; `tests/test_protocol.py` checks that the services match the agreed RPCs and that a schema change bumps the version.

| Service | RPC | Direction | Carries |
|---|---|---|---|
| Control | `Register(RegisterReq) returns (RegisterResp)` | stage to gateway | stage index, layer range, model id, weights sha256, address; returns the epoch |
| Control | `Heartbeat(stream StageMsg) returns (stream ControlMsg)` | both ways | up: `Beat` (stage, epoch, inbox depth, cached requests, busy ns, steps) and `Nack`; down: `RouteUpdate` and `Free` |
| Stage | `Steps(stream StepRequest) returns (Empty)` | gateway to Stage 0, Stage 0 to Stage 1 | rid, attempt, step, `start_pos`, length, target and sender epochs, replay flag, token ids or activations, `budget_ms` |
| Results | `Push(stream StepResult) returns (Empty)` | Stage 1 to gateway | rid, attempt, step, epoch, token, top logit |
| Frontend | `Generate(GenerateReq) returns (stream Token)` | client to gateway | prompt, `max_tokens`, `timeout_ms` (relative); a stream of tokens with step, text and top logit |

- Activations are a `Tensor`: dtype name, shape and raw little-endian fp32 bytes, never JSON, bitwise equal on arrival.
- The receive limit of every server and channel is `max_batch x max_prompt_tokens x hidden size x 4` bytes plus 64 KiB, from `[limits]` in the hosts file, in place of gRPC's 4 MiB default. A prompt above it is refused with INVALID_ARGUMENT before Stage 0.
- Deadlines: each step carries `budget_ms`, the time left when it was sent. A stage turns it into a deadline on its own clock. The absolute wall-clock deadline field (9) was retired, so no clock is compared across machines.
- Nack reasons: `WRONG_EPOCH`, `BAD_SENDER`, `STALE_ATTEMPT`, `GAP`. Every Nack travels on the heartbeat stream, so the gateway learns of a refusal at once.
- Optional gRPC metadata `pllm-load-ns` on Register carries the new stage's weight load time, used only as a duration to split recovery time. It is outside the protobuf schema and backward compatible.
- Every channel among the gateway and the stages (registration, heartbeat, the gateway's stream to Stage 0, the stream between the stages) sets keepalive: a ping after 2 s without traffic, and the connection closes when the ack is 8 s late. The client's and the dashboard's channels to the gateway do not set keepalive.

## 5. Guarantees and failure model

Author: Member A for the gateway side (5.4 to 5.8); Member B for the stage side (5.1 to 5.3).

### 5.1 Per-request ordering

Each request is strictly sequential; requests interleave freely and no order between them is promised. Each stage checks that the step rises per (request, attempt) and counts a violation. The gateway's result filter checks the hop out of Stage 1. Tests: `tests/test_ordering.py` (seeded random interleavings through both stages), `tests/test_concurrency.py`.

### 5.2 KV state

A message whose `start_pos` equals the cached length appends; a lower one truncates and then appends; a higher one is refused with a GAP Nack, which makes the gateway replay. Truncating at a message boundary and appending is bitwise equal to a fresh run. A Free releases a request's cache on both stages. Tests: `tests/test_kvstore.py`, `tests/test_kv_replay.py`, `tests/test_cross_worker.py`, `tests/test_heartbeat.py`.

### 5.3 Stage fencing

Checked in this order before anything is cached or forwarded: a target epoch that is not this stage's (`WRONG_EPOCH`); a sender epoch that is not the live upstream epoch (`BAD_SENDER`, which fences a resumed old Stage 0); an attempt older than the newest one that used the cache (`STALE_ATTEMPT`). A newer attempt is adopted. Tests: `tests/test_fencing.py`, `tests/test_cross_worker.py`.

### 5.4 Result filter and exactly-once delivery

A result is accepted only when its request is running and its attempt, step and epoch match the request's attempt, the step it waits on and the live epoch of Stage 1. Anything else is dropped and counted by reason: `unknown_request`, `stale_attempt`, `stale_epoch`, `duplicate`, `ahead`, `stale_nack`. Only accepted results reach the client. Tests: `tests/test_results.py`, `tests/test_cross_result_filter.py`.

### 5.5 Failure detection

| Path | Fires when | Effect |
|---|---|---|
| `stream_break` | the heartbeat stream of the latest registration ends | epoch declared dead |
| `heartbeat_timeout` | no Beat for the heartbeat timeout (default 5.0 s), checked every 0.05 s | epoch declared dead |
| `replaced` | a new registration arrives first | epoch declared dead |
| `step_deadline` | a step has no result after the step timeout (default 10 s) | record only |

A declared epoch is never revived. The new registration gets a higher epoch from one counter, and the neighbour gets a route update. Tests: `tests/test_detection.py`, `tests/test_detection_cross.py`.

### 5.6 Replay

A declared death bumps the attempt of every request in the table, including idle requests that hold KV. Each request then resends its original messages under the new attempt, with the replay flag, through both stages: the prompt at `start_pos` 0, then one single-token message per token already sent. Replayed tokens are compared with the history and not sent again; a mismatch is logged as a divergence. A refused replay waits 0.05 s, doubled up to 1 s, times a random 1 to 1.5, never past the deadline. A request that lives through 3 stage deaths fails with UNAVAILABLE (`MAX_DEATHS`). Tests: `tests/test_replay.py`, `tests/test_replay_cross.py`, `tests/test_fail_cleanly.py`.

### 5.7 Deadlines

Only the gateway judges a request's deadline, on its own monotonic clock. A waiting request checks it at least every 0.05 s, so no request hangs, even with a stage suspended; the stated tolerance is 0.5 s after the deadline on loopback. Tests: `tests/test_deadlines.py`.

### 5.8 Backpressure

At most 14 running requests (the constant `MAX_RUNNING` in `gateway.py`). From `[limits]` in the hosts file: an admission queue of 8 (a full queue refuses at once with RESOURCE_EXHAUSTED); 8 credits for steps in flight; a stage inbox of 16 messages per stream, so a full inbox slows the sender through gRPC flow control. KV admission reserves each request's maximum KV on Stage 0 against Host B's KV budget: 0.7 GiB less the runtime (196 MiB, a check on Host B, not a recorded run), a margin (64 MiB, proposed, not measured) and Stage 0's weights (202.6 MiB for SmolLM2-135M at k = 15, computed), leaving 254.2 MiB. The tuning run (#42) recomputed it from measured use as 256.8 MiB, so the committed 254.2 MiB is unchanged; that run also saw Host B page (section 2). Tests: `tests/test_backpressure.py`, `tests/test_kv_admission.py`.

### 5.9 Fault model

In the model: a worker that crashes or is killed, a worker that is suspended and later resumed, a slow worker, a hop message that is lost or delayed, a link that goes silent (keepalive breaks it within 10 s). A silent heartbeat link counts as a stage death and is recovered; a break of a data stream between the stages fails the requests in flight on it with UNAVAILABLE and does not replay them (section 2). Out of the model: gateway failure, Byzantine workers, security beyond limiting who can reach the ports. Every failure-handling claim has a test that injects the fault, marked `fault` (section 11).

## 6. What was built

Author: joint.

| Component | Modules | Requirements |
|---|---|---|
| Model, weights, reference, prompt set | `model`, `models`, `reference`, `split`, `prompts` | R2.1 to R2.10, R1.9 |
| Stage worker and KV store | `worker`, `stage_service`, `kvstore`, `wire`, `ordering`, `heartbeat` | R3.1 to R3.13 |
| Registration and epochs | `control` | R3.3, R4.4 |
| Gateway: admission, decode loop, result filter, replay | `gateway`, `client` | R4.1 to R4.8, R5.1 to R5.6, R6.4 to R6.12 |
| Failure detection | `detection`, `beatgaps` | R6.3 |
| Supervisor, fault injector, standby | `supervisor`, `faults`, `standby` | R6.1, R6.2, R7.13 |
| Configuration, run records, launcher, host checks | `config`, `runrecord`, `launch`, `hostmem`, `netcheck` | R1.6 to R1.8, R1.10, R8.2, R8.10 |
| Metrics and report | `metrics`, `report` | R7.1 to R7.6 |
| Capacity-aware split and process memory | `capacity`, `procmem` | R8.6, R8.7 |
| Experiment runners | `x1a`, `x1b`, `x2`, `x3`, `x4`, `x5`, `x6`, `x7`, `x9`, `x9probe`, `x9monitor` | R7.8 to R7.14, R7.16 |
| Dashboard (stretch) | `dashboard` | R9.2 to R9.5 |

## 7. Contribution

Author: joint. Member A is GitHub `abhinavborah` (Host A, macOS). Member B is GitHub `murthymetta2002` (Host B, Windows).

The table puts the owner named in `docs/brd.md` beside the git authors of each module, so it can be checked against history. Commit counts are at commit 7ee765c, the last change to `src/` before submission (2026-12-01), without merge commits. Regenerate them with:

```
git log --no-merges --format=%an -- src/pllm/<module>.py | sort | uniq -c
```

A row marked "differs" is one where the BRD owner and the git authors disagree. The rule for every such row (proposed by Member A on 2026-12-01): the BRD owner stays as planned, and the git authors beside it record who wrote the module. `gateway.py` stays shared.

| Module | BRD owner | Commits by A | Commits by B | Match |
|---|---|---|---|---|
| `model.py` | B (R2.1) | 1 | 2 | matches |
| `reference.py` | B (R2.4) | 1 | 2 | matches |
| `split.py` | B (R2.5) | 3 | 3 | shared |
| `prompts.py` | B (R2.6) | 3 | 0 | differs |
| `models.py` | B (R1.9) | 0 | 1 | matches |
| `worker.py` | B (R3.1, R3.2) | 4 | 7 | matches |
| `stage_service.py` | B (R3.4, R3.6, R3.11) | 4 | 10 | matches |
| `kvstore.py` | B (R3.5) | 1 | 4 | matches |
| `wire.py` | B (R3.4) | 1 | 1 | shared |
| `ordering.py` | B (R3.7) | 0 | 1 | matches |
| `heartbeat.py` | B (R3.10) | 1 | 2 | matches |
| `control.py` | A (R4.4), B (R3.3) | 3 | 2 | shared |
| `gateway.py` | A (R4.1 to R4.8, R6.4 to R6.12) | 17 | 15 | shared, differs in balance |
| `client.py` | A (R4.1) | 0 | 1 | differs |
| `detection.py` | A (R6.3) | 4 | 0 | matches |
| `beatgaps.py` | A (R6.3) | 1 | 0 | matches |
| `supervisor.py` | B (R6.2) | 1 | 4 | matches |
| `faults.py` | B (R6.1) | 4 | 3 | shared |
| `standby.py` | A (R7.13) | 0 | 1 | differs |
| `config.py` | A (R1.6) | 4 | 5 | shared |
| `runrecord.py` | A (R1.10) | 1 | 3 | differs |
| `launch.py` | A and B (R8.2) | 7 | 3 | shared |
| `hostmem.py` | B (R1.7) | 0 | 1 | matches |
| `netcheck.py` | A and B (R1.8) | 2 | 3 | shared |
| `metrics.py` | A (R7.1, R7.2) | 2 | 2 | shared |
| `report.py` | A (R7.3) | 1 | 1 | shared |
| `x1a.py` | B (R7.8) | 0 | 2 | matches |
| `x1b.py` | B (R7.8) | 2 | 0 | differs |
| `x2.py` | A (R7.9) | 1 | 0 | matches |
| `x3.py` | B (R7.10) | 2 | 0 | differs |
| `x4.py` | A (R7.11) | 2 | 0 | matches |
| `x5.py` | A (R7.12) | 0 | 1 | differs |
| `x6.py` | A (R7.13) | 0 | 1 | differs |
| `x7.py` | A (R7.14) | 0 | 3 | differs |
| `x9.py` | B (R7.16) | 0 | 1 | matches |
| `x9probe.py` | B (R7.16) | 0 | 1 | matches |
| `x9monitor.py` | B (R8.7) | 0 | 1 | matches |
| `capacity.py` | A (R8.6) | 0 | 1 | differs |
| `procmem.py` | B (R8.7) | 0 | 1 | matches |
| `dashboard.py` | unassigned (R9.2) | 0 | 1 | stretch |
| `proto/protocol.proto` | A and B (R1.4) | 1 | 3 | shared |

Cross-tests, each written by the member who did not build the component (R3.14, R4.9):

| Test file | Component tested | Written by |
|---|---|---|
| `tests/test_cross_worker.py` | stage worker KV truncate and fencing (R3.14) | A |
| `tests/test_cross_result_filter.py` | gateway result filter (R4.9, split agreed in #31) | A |
| `tests/test_replay_cross.py` | gateway replay (R4.9) | B (first commit), later changes by B and A |
| `tests/test_detection_cross.py` | gateway failure detection | B (first commit), later changes by A |

Experiments and report sections: each member runs the experiments they own in the BRD, makes those plots and writes those results subsections (section 9). Owners per the BRD: A owns X2, X4, X5, X6, X7; B owns X1a, X1b, X3, X8, X9.

## 8. Evaluation setup

Author: joint.

### 8.1 Hosts

| | Host A | Host B |
|---|---|---|
| OS and architecture | macOS, arm64 | Windows 11, x86-64 |
| Memory | 24 GB | 5.85 GiB total; available minimum 1.28 GiB, median 1.55 GiB with other programs closed (2026-11-03, 60 samples, `pllm.hostmem`) |
| Cores | 12 physical (#17) | 6 physical (#17) |
| Roles | gateway, Stage 1 | Stage 0 |
| Worker budget | none set | 0.7 GiB peak RSS for the whole worker process |

### 8.2 Model and settings

SmolLM2-135M-Instruct at revision 12fd25f, CPU, fp32, greedy decoding, split k = 15 unless a sweep says otherwise. Thread counts are fixed per process and recorded in each run record; equality runs use the same count for the reference and the pipeline. The PyTorch version is the same on both hosts (one `uv.lock`).

### 8.3 Network

Both laptops on the college Wi-Fi; a phone hotspot is the fallback. No Ethernet or cable. Before any timed run the network probe is repeated three times in each direction with both laptops plugged in.

| Network | Date | Round trip | Notes |
|---|---|---|---|
| Phone hotspot | 2026-11-07 | median 8.67 to 9.26 ms, p95 10.35 to 13.04 ms | `pllm.netcheck probe`, run records on #7 |
| College Wi-Fi | 2026-11-26 | median 8 to 13 ms, p95 16 to 120 ms | First probes of the day: `pllm.netcheck probe`, three runs each way, both laptops on battery, cause of the spread unknown (BRD K5; no run records named). The amendment on #123 gave the p95 low end as 24 ms; PR #132 corrected it to 16 ms, since 24 ms is the lowest Mac to Windows run and one Windows to Mac run read 16.01 ms. Later probes the same day were higher (p95 up to 179 ms, not recorded) |
| College Wi-Fi, plugged in | Host A side: 2026-11-26; Host B side: 2026-12-01 | Host A side: run, not recorded; Host B side: launcher probes, see the next row | required before timed runs by #123 |
| College Wi-Fi, plugged in, timed session | 2026-12-01 | Host A to Stage 0: median 17.36 ms, p95 69.44 ms (one probe). Host B launcher probes, 16 launches from 14:38 to 17:54 IST: median 10.56 to 46.81 ms to the gateway, 12.16 to 62.29 ms to Stage 1 | Host A: `pllm.netcheck probe`, stated with the X2 results (#58); the X1b, X3, X5, X6 and X9 runs pass `--rtt-ms 17.36`. Host B: the short round trip each launcher measures at start, kept in each launch record on Host B; rough |

Each timed result states the round-trip spread of its session.

### 8.4 Run discipline

Other programs closed, both laptops on the charger, the same power state for every run, Windows on the best performance power mode, available memory logged at the start of each run. "Session checklist" in `docs/running.md` lists the steps.

On 2026-12-01 the rule was not fully kept on Host B. Both laptops were on the charger, but on Host B the editor was open for the whole session, Edge was open when sampled at 14:42 IST (about 263 MiB) and Chrome when sampled at 17:29 IST (about 680 MiB). Host B's available memory was 0.57 GiB at the start of the X2 pipeline launch (14:38 IST), about 304 MiB at the start of the X1a rerun and 664 MiB at the start of the Host B single-process X2 run. Chrome and Edge were closed before the second X9 `hostmem` record (17:31 IST); the editor stayed open. Paging and other programs change timings (section 2), so the X2, X4, X7 and X9 timings carry this condition.

## 9. Results

The experiments carry short labels that match the code (`pllm.x1a` to `pllm.x9`) and the issues:

| ID | Experiment | Measures | Main setting |
|---|---|---|---|
| X1a | Split against one process | token and logit equality on one host | splits 1, 7, 15, 22, 29 |
| X1b | Agreement across the laptops | tokens against each host's reference | split 15, 50 prompts |
| X2 | Throughput against concurrency | tokens/s, TTFT | concurrency 1 to 16 |
| X3 | Bytes per hop | bytes per position and per message | prompts of 16, 128, 512 tokens |
| X4 | Latency against injected delay | TPOT slope against delay | delay 0 to 50 ms per hop |
| X5 | Crash recovery | recovery time, output correctness | kill at token 20 of 64 |
| X6 | Stale outputs after a pause | late outputs dropped | Stage 1 suspended |
| X7 | Overload with bounds on and off | queue depth, p99, refusals | 120 requests at 2x capacity |
| X8 | Micro-batching | tokens/s, TPOT | batch size 1 to 8 |
| X9 | Capacity-aware split | tokens/s, Host B memory | k = 15, 11, 8, 4 |

Each subsection gives the expectation stated before the run, the command and the result. Plots of X2, X4 and X9 are in the IEEE version (`docs/final-report/final-report.pdf`, Figs. 4 to 6), drawn from the tables below.

### 9.1 X1a: the split against the single process (Member B)

Expectation: 100 percent exact token match on each host at every split, batch 1, fp32, one thread count.

Result: on both hosts, 250 of 250 exact token match (50 prompts of 128 tokens x splits 1, 7, 15, 22, 29, 16 new tokens) and a maximum logit difference of 0.0 over the full vocabulary (#17). Host A: commit cb385cd, 6 threads, 2026-11-09. Host B: commit 86b3436, 3 threads, 2026-11-26, other programs not all closed.

Host B rerun for X1b on 2026-12-01: `uv run python -m pllm.x1a smollm2-135m --threads 6 --length 128`, record `20261201T085427584263Z-x1a.json` (commit 73ddae9). 250 of 250 comparisons matched, maximum logit difference 0.0, splits 1, 7, 15, 22, 29. Host A's reference for X1b is `20261109T130459888557Z-x1a.json` (6 threads, length 128, commit cb385cd). Host A rerun on 2026-12-01 at 73ddae9: record `20261201T134615801035Z-x1a.json`, 250 of 250 matched, maximum logit difference 0.0; its 50 reference sequences equal those of the 2026-11-09 record (same reference checksum) and agree with Host B's on 50 of 50 prompts. Results: #55 and #17.

### 9.2 X1b: agreement across the laptops (Member B)

Expectation: agreement reported against each host's single-process reference; no equality claim.

Result: session of 2026-12-01 (college Wi-Fi, `main` 73ddae9, 6 threads per stage, split 15). Command: `uv run python -m pllm.x1b smollm2-135m --metrics runs/20261201T101740232237Z-gateway.metrics.jsonl --reference runs/20261109T130459888557Z-x1a.json runs/20261201T085427584263Z-x1a.json --rtt-ms 17.36`, record `20261201T102442112218Z-x1b.json`. 50 prompts, 800 tokens.

| reference | prompts agreeing | tokens agreeing | max logit difference | failed requests |
|---|---|---|---|---|
| Host A | 50 of 50 | 800 of 800 | 6.29e-05 | 0 |
| Host B | 50 of 50 | 800 of 800 | 3.05e-05 | 0 |

These are cross-host results, so they are agreement, not bit-exact equality. Results: #55.

Before X1b, one request across the laptops (#54) agreed on 16 of 16 tokens with the Host A reference, compared by decoded text since the gateway does not log token ids; that was a first check, not X1b.

### 9.3 X2: throughput against concurrency (Member A)

Expectation: throughput rises with concurrency up to about 2x the pipeline at concurrency 1; single-request latency is higher than single process; zero ordering violations.

Plot: Fig. 4 of the IEEE version (throughput against concurrency).

Result: session of 2026-12-01 (college Wi-Fi, `main` 73ddae9, 6 threads per stage, split 15, gateway `--heartbeat-timeout 5`, both laptops plugged in; round trip Host A to Stage 0 median 17.36 ms, p95 69.44 ms). Commands and records:

- Pipeline: `uv run python -m pllm.x2 pipeline smollm2-135m --metrics runs/20261201T090253023041Z-gateway.metrics.jsonl` (concurrency 1, 2, 4, 8, 16; 32 requests per cell; 64 new tokens; length 128; 5 repeats), record `20261201T091913322753Z-x2.json`.
- Host A single process: `uv run python -m pllm.x2 single smollm2-135m`, record `20261201T100638962293Z-x2.json`.
- Host B single process: `uv run python -m pllm.x2 single smollm2-135m --concurrency 1 --budget-mib 716.8`, record `20261201T101212661888Z-x2.json`.

| concurrency | pipeline tokens/s (mean, stdev, n) | pipeline TTFT p95 ms, mean of the repeats | single process on Host A, tokens/s (mean, stdev, n) | single process on Host B, tokens/s (mean, stdev, n) |
|---|---|---|---|---|
| 1 | 11.6, 1.2, 5 | 1446 | 79.7, 3.3, 5 | 15.0, 0.9, 5 |
| 2 | 20.0, 3.6, 5 | 1742 | 81.3, 2.2, 5 | not run (#57: concurrency 1 only) |
| 4 | 25.6, 4.7, 5 | 4118 | 81.1, 1.4, 5 | not run (#57: concurrency 1 only) |
| 8 | 28.9, 3.3, 5 | 4539 | 81.4, 1.6, 5 | not run (#57: concurrency 1 only) |
| 16 | 27.6, 6.4, 5 | 31111 | 81.0, 1.4, 5 | not run (#57: concurrency 1 only) |

- Ordering: 0 violations in every run.
- Pipeline failures: one cell (repeat 3, concurrency 16) lost 14 of 32 requests at 15:22:53 IST with `UNAVAILABLE: stage 0 stream failed: UNAVAILABLE: next hop failed: UNAVAILABLE: ping timeout`. The Stage 0 to Stage 1 stream stalled past the 8 s keepalive, seen from both ends (Host B logged `GOAWAY ... ping_timeout` at 15:22:47 IST). No stage was declared dead and no worker restarted. The concurrency 16 row includes that cell. A rerun of that cell (`--concurrency 16 --repeats 1`, record `20261201T100440468195Z-x2.json`) completed 32 of 32 at 29.3 tokens/s.
- Two requests at 15:30:43 IST passed the 10 s step deadline at step 0, were resent and completed (attempt 1); they raise that cell's TTFT tail.
- Host B single process at concurrency 1 (one run, as decided on #57): 13.54, 15.29, 15.87, 14.97 and 15.38 tokens/s over 5 repeats, all requests completed. Peak RSS 985.2 MiB (load peak), 797.4 MiB maximum while serving: above the 716.8 MiB worker budget. The split Stage 0 worker on Host B served at about 417 MiB RSS.
- The pipeline is slower than one process on Host A at every concurrency (11.6 against 79.7 tokens/s at 1, 28.9 against 81.4 at 8). Each token crosses the Wi-Fi twice, at a round trip of about 10 to 60 ms (17.36 ms median in one Host A probe, section 8.3), against a few milliseconds of compute per token for a 135M model. Throughput rises 2.5 times from concurrency 1 to 8. The whole model does not fit Host B's worker budget; the split does.
- Upper bound row (batched single process): measured in X8, section 9.9 (93.7 tok/s at B = 1 to 202.6 at B = 8).

Run conditions on Host B (editor and other programs open, available memory 0.57 GiB at launch): section 8.4. Results: #58.

### 9.4 X3: bytes per hop (Member B)

Expectation: on Stage 0 to Stage 1, payload bytes equal positions x 576 x 4 B exactly, and the mean overhead per message is at most 128 B.

Result: session of 2026-12-01 (`main` 73ddae9). Command, once per length on a freshly started system with the gateway stopped first: `uv run python -m pllm.x3 smollm2-135m --length <L> --metrics runs/<gateway>.metrics.jsonl --rtt-ms 17.36`. 5 requests of 128 new tokens per length.

| length | X3 record | Stage 0 to Stage 1 prefill bytes per position | overhead per message, Stage 0 to Stage 1 (prefill, decode) | passed |
|---|---|---|---|---|
| 16 | `20261201T102826813789Z-x3.json` | 2307.00 | 48.0 B, 50.1 B | True |
| 128 | `20261201T103141092586Z-x3.json` | 2304.39 | 50.0 B, 51.0 B | True |
| 512 | `20261201T103436080900Z-x3.json` | 2304.10 | 50.0 B, 51.0 B | True |

The expected activation payload is 576 x 4 = 2304 B per position, and the overhead bound is 128 B per message. The gateway to Stage 0 prefill message grows with the prompt, since it carries the token ids (59.4 B at 16, 283.2 B at 128, 1037.0 B at 512). Every other hop stays at 26 to 51 B per message. Results: #55.

### 9.5 X4: latency against injected hop delay (Member A)

Expectation: about 2 x d added per token at concurrency 1, so the slope of TPOT against d is 2.0; a lower slope at concurrency 4, reported and not checked.

Plot: Fig. 5 of the IEEE version; the runner writes the fits.

Result: session of 2026-12-01 (college Wi-Fi, `main` 73ddae9, 6 threads per stage, split 15, gateway `--heartbeat-timeout 5`). Host A: `uv run python -m pllm.launch smollm2-135m --roles gateway stage1 --heartbeat-timeout 5 --threads 6 --hop-delay-control`; Host B: `uv run python -m pllm.launch smollm2-135m --roles stage0 --threads 6`; then on Host A `uv run python -m pllm.x4 smollm2-135m --metrics runs/20261201T111138521141Z-gateway.metrics.jsonl` (delays 0, 1, 5, 20, 50 ms; concurrency 1 and 4; 5 repeats; 16 requests per cell; 32 new tokens; prompts of 128 tokens). Record `20261201T111303187549Z-x4.json`. 50 cells, 0 failed requests, 0 ordering violations.

| delay d ms | concurrency | TPOT mean ms (mean, stdev, n) | TTFT mean ms | throughput tokens/s | achieved hold ms |
|---|---|---|---|---|---|
| 0 | 1 | 69.1, 3.2, 5 | 419 | 12.5 | 0.04 |
| 1 | 1 | 75.0, 8.1, 5 | 422 | 11.7 | 1.35 |
| 5 | 1 | 89.6, 5.8, 5 | 454 | 9.9 | 6.48 |
| 20 | 1 | 128.2, 10.6, 5 | 487 | 7.2 | 23.95 |
| 50 | 1 | 184.8, 10.8, 5 | 518 | 5.1 | 54.67 |
| 0 | 4 | 134.8, 12.4, 5 | 728 | 26.2 | 1.37 |
| 1 | 4 | 136.7, 22.1, 5 | 717 | 26.2 | 2.68 |
| 5 | 4 | 144.7, 16.5, 5 | 757 | 24.6 | 7.83 |
| 20 | 4 | 148.1, 6.1, 5 | 798 | 23.8 | 24.08 |
| 50 | 4 | 212.5, 11.8, 5 | 727 | 17.5 | 54.75 |

Fits, OLS of the per-cell TPOT mean, n = 25 cells each:

| concurrency | x | slope | 95% CI | intercept ms | checked | holds 2.0 |
|---|---|---|---|---|---|---|
| 1 | delay d | 2.268 | 2.064 to 2.472 | 74.9 | yes | no |
| 1 | achieved hold | 2.086 | 1.920 to 2.252 | 73.3 | no | yes |
| 4 | delay d | 1.492 | 1.147 to 1.838 | 132.7 | no | no (below 2.0 expected from queueing) |
| 4 | achieved hold | 1.393 | 1.061 to 1.726 | 130.1 | no | no |

At concurrency 1 each millisecond of injected delay adds about 2 ms per token, as two hops are delayed. The checked fit against the nominal d does not hold 2.0: its CI is just above it (2.064 to 2.472), because the real hold per message was longer than d (for example 54.7 ms at d = 50). The same fit against the achieved hold, 2.086 (CI 1.920 to 2.252), holds 2.0. At concurrency 4 part of the delay is hidden by pipelining, so the slope is lower, as the expectation says. Results: #49.

### 9.6 X5: crash recovery (Member A)

Expectation: after a kill of each stage at token 20 of 64 with 4 requests in flight, every request completes with output equal to the fault-free reference, zero duplicate tokens, and each recovery raises the attempt by one.

Result: session of 2026-12-01 (`main` 73ddae9, gateway `--heartbeat-timeout 5`). Command: `uv run python -m pllm.x5 smollm2-135m --metrics runs/20261201T103624273557Z-gateway.metrics.jsonl --rtt-ms 17.36`, record `20261201T103752714171Z-x5.json`. 4 requests in flight, 64 new tokens, kill at token 20, 5 repeats per stage.

Recovery time in four parts, means of 5 with the range in brackets, in ms:

| stage killed | repeats passed | path | detection | respawn | weight load | replay prefill | total |
|---|---|---|---|---|---|---|---|
| 1 (Host A) | 5 of 5 | stream_break | 328 (127 to 495) | 674 (570 to 774) | 80 | 1252 | 5587 (5255 to 5848) |
| 0 (Host B) | 5 of 5 | stream_break | 323 (60 to 471) | 4059 (3848 to 4497) | 122 | 1204 | 9186 (8936 to 9498) |

The four parts do not add up to the total: the total runs from the dead epoch's last beat to the first new token, so it also includes recomputing the tokens already sent (one message per token) and any pause before a refused replay. The rest, total minus the four parts, is 3253 ms for Stage 1 and 3478 ms for Stage 0 (computed from the means).

Every request finished with the fault-free tokens, with 0 duplicate tokens and 0 divergences. The Stage 0 runs discarded 3 stale-attempt results. Stage 0's respawn is longer because Host B's supervisor takes about 3.9 s to start a new worker. Results: #60.

### 9.7 X6: stale outputs after a suspend (Member A)

Expectation: every late output of the resumed old process is rejected, and the client sees zero duplicate tokens. Run on Stage 1 only, as decided by Member A on #60 (2026-11-27): on Stage 0 it holds two Stage 0 workers on Host B, about 1.4 GiB.

Result: session of 2026-12-01 (`main` 73ddae9, gateway `--heartbeat-timeout 5`), Stage 1 only. Command: `uv run python -m pllm.x6 smollm2-135m --stages 1 --extra-attempts 10 --metrics runs/20261201T103624273557Z-gateway.metrics.jsonl --rtt-ms 17.36`, with `pllm.standby --stage 1 --threads 6` on Host A. Record `20261201T104558618974Z-x6.json`.

- Second run: 4 of 5 repeats passed after 15 attempts: 10 attempts were replaced, and repeat 4 still failed when the extra attempts ran out. Every failed attempt has the same failure: no late output of the resumed stage reached the gateway, so its rejection was not shown. Stage 1 was suspended with no step in hand, so it had nothing late to send. Recovery was correct in all 15 attempts.
- In each passing repeat the resumed old Stage 1 sent 1 late output, and the gateway discarded it as `stale_attempt`; the client got each step once.
- Detection by `heartbeat_timeout`: 5034 ms mean (the 5 s timeout); held 6.74 s mean; total recovery 10851 ms mean.
- A first X6 run without extra attempts (record `20261201T104209675808Z-x6.json`) passed 0 of 5, for the same reason.
- Criterion 3 is shown on Stage 1 (4 repeats) and not measured on Stage 0, for the memory reason above.

Results: #60.

### 9.8 X7: overload with bounds on and off (Member A)

Expectation: with bounds on, queue depth stays capped and end-to-end p99 is bounded, with the refused count beside it; with bounds off, the queue grows.

Result: session of 2026-12-01 (`main` 73ddae9, gateway `--heartbeat-timeout 5`), with the load and settings decided on #59: 120 requests, 32 new tokens, prompt length 128, seed 7, client timeout 120 s. Each setting ran on a freshly started system.

- Capacity: `uv run python -m pllm.x7 capacity smollm2-135m --metrics runs/20261201T105406268747Z-gateway.metrics.jsonl` gave 0.807 requests/s (queue 8, credits 8, 28 requests); the rate chosen was 1.61 requests/s (2 times capacity).
- Each setting: `uv run python -m pllm.x7 run smollm2-135m --metrics runs/<gateway>.metrics.jsonl --rate 1.61`, with the launcher flags `--admission-queue 8 --credits 8`; `--admission-queue off --credits 8 --no-kv-admission`; and `--admission-queue 8 --credits 1`, `2` and `4`. The bound-off setting ran with `--no-kv-admission`.
- Report: `uv run python -m pllm.x7 report runs/20261201T105618036562Z-x7.jsonl runs/20261201T105934069212Z-x7.jsonl runs/20261201T110343675409Z-x7.jsonl runs/20261201T110648404678Z-x7.jsonl runs/20261201T110957895685Z-x7.jsonl --out runs/x7-report`.

Latencies are of completed requests only, on the gateway's clock.

| admission queue | credits | offered req/s | completed req/s | completed | rejected | e2e p50 ms | e2e p99 ms | past client timeout | TTFT p99 ms | queue peak | in flight peak | Stage 0 peak MiB | passed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 1 | 1.78 | 0.40 | 37 | 83 | 33989.85 | 62783.62 | 0 | 31038.45 | 8 | 1 | 518.54 | yes |
| 8 | 2 | 1.78 | 0.64 | 52 | 68 | 23988.51 | 40498.60 | 0 | 20788.90 | 8 | 2 | 518.52 | yes |
| 8 | 4 | 1.78 | 0.70 | 59 | 61 | 20616.59 | 35677.14 | 0 | 17620.09 | 8 | 4 | 518.20 | yes |
| 8 | 8 | 1.78 | 0.81 | 64 | 56 | 22105.57 | 32126.76 | 0 | 16004.85 | 8 | 8 | 518.84 | yes |
| off | 8 | 1.78 | 0.90 | 120 | 0 | 47043.18 | 71115.61 | 0 | 62033.61 | 58 | 8 | 518.58 | yes |

Deadline and other failures were 0 in every row, and in every row Stage 0's peak RSS was within the Host B budget; X7 reports peak RSS only, which does not rule out paging (section 2). With the bound on, the queue never passed 8 and the steps in flight never passed the credits. Requests beyond that were refused at once with RESOURCE_EXHAUSTED instead of waiting. At credits 8 the completed requests had about half the bound-off p99 (32.1 s against 71.1 s, with 56 of 120 refused). With the bound off every request was accepted, the queue grew to 58, and the latency grew with it. Fewer credits lower throughput (0.40 req/s at 1 credit, 0.81 at 8). Stage 0's worker stayed at about 518 MiB against the 716.8 MiB budget in every setting.

One run per setting, not 5 repeats: each setting needs both laptops restarted, so 5 repeats would take about 2.5 hours on the day of submission (recorded on #62). Results: #59.

### 9.9 X8: micro-batching (Member B)

Decode micro-batching: a stage runs up to B waiting decode steps of different requests in one model call, waiting at most W ms for more. It is off by default; B = 1, W = 0 is the unbatched path. Prompt and replay steps stay at batch 1 (decision on #41).

Expectation: batching raises pipeline throughput over its own B = 1, and every batched request gives the same greedy tokens as its B = 1 run.

Result: run on 2026-12-01 from draft PR #155 (branch `e5-s5-microbatch`, commit 14af5f4 on Host A; Host B ran Stage 0 at ac05378, whose stage code is the same). Host A ran the gateway and Stage 1, Host B ran Stage 0, on the college Wi-Fi, 6 threads each, SmolLM2-135M, fp32. 16 requests at once per cell (closed loop, one untimed warm-up request first), 128-token prompts, 32 new tokens, three repeats per setting, B = 1 first in each repeat. Gateway credits were 16 on every cell, B = 1 included (the default 8 would cap the steps in flight below B = 8 at both stages together).

Commands (Host A):

```
PLLM_CONFIG=config/hosts.local.toml uv run python -m pllm.launch smollm2-135m --roles gateway stage1 --heartbeat-timeout 5 --threads 6 --credits 16 --batch-control
PLLM_CONFIG=config/hosts.local.toml uv run python -m pllm.x8 smollm2-135m --metrics runs/20261201T140035671431Z-gateway.metrics.jsonl --repeats 3
uv run python -m pllm.x8 smollm2-135m --single-process --threads 6
```

Host B: `uv run python -m pllm.launch smollm2-135m --roles stage0 --threads 6`. Records (Host A `runs/`): launch `20261201T140035074889Z-launch.json`, X8 `20261201T140203864394Z-x8.json`, upper bound `20261201T141104849641Z-x8.json`.

Pipeline, two laptops (mean over 3 repeats, throughput with stdev and range; TTFT and TPOT in ms, the mean of each repeat's percentile):

| B | W (ms) | throughput tok/s | TTFT p50 | TPOT p50 | TPOT p95 | TPOT p99 | token agreement vs B = 1 |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 30.0 (sd 1.8, 28.5 to 32.0) | 1388 | 417 | 440 | 442 | baseline |
| 2 | 0 | 47.3 (sd 3.3, 43.5 to 49.5) | 1098 | 232 | 253 | 255 | 48 of 48 requests, every token |
| 2 | 2 | 41.2 (sd 12.8, 27.2 to 52.2) | 1264 | 298 | 323 | 325 | 48 of 48 |
| 2 | 5 | 46.6 (sd 3.1, 43.8 to 49.9) | 1240 | 224 | 250 | 252 | 48 of 48 |
| 4 | 0 | 54.4 (sd 4.5, 51.6 to 59.6) | 1364 | 177 | 208 | 210 | 48 of 48 |
| 4 | 2 | 50.7 (sd 0.6, 50.1 to 51.2) | 1113 | 181 | 205 | 206 | 48 of 48 |
| 4 | 5 | 50.4 (sd 1.2, 49.4 to 51.7) | 1267 | 174 | 198 | 201 | 48 of 48 |
| 8 | 0 | 55.1 (sd 2.0, 53.6 to 57.4) | 1181 | 174 | 199 | 201 | 48 of 48 |
| 8 | 2 | 51.4 (sd 1.0, 50.8 to 52.6) | 1117 | 177 | 199 | 201 | 48 of 48 |
| 8 | 5 | 48.1 (sd 2.8, 46.1 to 51.3) | 1088 | 188 | 210 | 212 | 48 of 48 |

30 cells, 480 requests: 0 failed, 0 ordering violations on any hop, summary passed.

Upper bound, single process on Host A (the X2 upper bound, #57; one run per B, so no spread):

| B | throughput tok/s | TPOT mean | TPOT p95 | TPOT p99 | token agreement vs B = 1 |
|---|---|---|---|---|---|
| 1 | 93.7 | 9.5 | 10.0 | 10.6 | baseline |
| 2 | 78.7 | 23.8 | 26.1 | 28.2 | 16 of 16 |
| 4 | 132.3 | 27.4 | 30.2 | 31.0 | 16 of 16 |
| 8 | 202.6 | 34.2 | 39.0 | 39.7 | 16 of 16 |

- Batching raises pipeline throughput from 30.0 to about 47 tok/s at B = 2 and about 51 to 55 tok/s at B = 4 and 8, and cuts TPOT p50 from 417 ms to about 175 ms. B = 4 and B = 8 are within each other's spread, so the gain stops near B = 4 with 16 requests split over two stages.
- A window above 0 gave no gain here: with 16 requests waiting, the inbox already holds enough steps, so W = 0 batches as well and does not wait.
- The B = 2, W = 2 cell has one slow repeat (27.2 tok/s); the other two are 44.3 and 52.2. It is reported as measured.
- In one process, B = 2 is slower than B = 1: the batched path pads and copies each request's keys and values per layer, which costs more than two rows save at this model size. B = 4 and 8 gain (132 and 203 tok/s).
- Agreement: every batched request gave the same greedy tokens as its B = 1 run. This is agreement, not exact equality: a batched call may sum in another order, and logits were not compared bit for bit (the unit tests allow 1e-4).

Limits: the batch size each model call actually got is not recorded, only the setting. Stage 0's peak RSS on Host B during the run was not measured; the design note estimates about 6 MiB extra at B = 8 (estimate). These runs use 16 credits against 8 in X2, so their rows are compared with this table's own B = 1, not with X2. Results: #40.

### 9.10 X9: capacity-aware split (Member B)

Expectation: on SmolLM2-135M an even split fits Host B, so the splits separate on speed and busy time, not memory; Host B peak RSS within budget with no paging.

Result: session of 2026-12-01 (college Wi-Fi, `main` 73ddae9, 6 threads per stage, gateway `--heartbeat-timeout 5`, round trip median 17.36 ms).

- Probes, with no pllm process running: on Host B `uv run python -m pllm.hostmem` (record `20261201T120134958059Z-host-memory.json`, taken after Chrome and Edge were closed, with the editor still open, available minimum 873.5 MiB) and `uv run python -m pllm.x9 probe smollm2-135m --stage 0 --threads 6` (`20261201T115533652308Z-x9-probe.json`); on Host A the same with `--stage 1` (`20261201T115313387035Z-host-memory.json`, `20261201T115413384342Z-x9-probe.json`). A first Host B `hostmem` record with Chrome, Edge and the editor open (`20261201T115427428842Z-host-memory.json`, available minimum 545 MiB) gave a budget of 0, and `choose` found no split.
- Choice: `uv run python -m pllm.x9 choose smollm2-135m --budget-b-mib 716.8 --hostmem-b runs/20261201T120134958059Z-host-memory.json --probe-b runs/20261201T115533652308Z-x9-probe.json --hostmem-a runs/20261201T115313387035Z-host-memory.json --probe-a runs/20261201T115413384342Z-x9-probe.json` gave `chosen k = 4 (even split 15); sweep [15, 11, 8, 4]`, `forced_below_even` false, with the warning that the chosen split is outside a probed range (extrapolated on both hosts). Record `20261201T120349578870Z-x9-choice.json`.
- Sweep: `pllm.x9monitor` on Host B for the whole sweep; per K a fresh deployment of both laptops with `--split-point K`, then `uv run python -m pllm.x9 run smollm2-135m --metrics runs/<gateway>.metrics.jsonl --budget-mib 716.8 --rtt-ms 17.36`. Records: K = 15 `20261201T120526913598Z-x9.json`, K = 11 `20261201T121221590502Z-x9.json`, K = 8 `20261201T121832940392Z-x9.json`, K = 4 `20261201T122441784565Z-x9.json`. Then `uv run python -m pllm.x9 summary --choice runs/20261201T120349578870Z-x9-choice.json` with the four records: exit 0.

Means of 5 repeats, standard deviation after "sd":

| k | concurrency | tokens/s | stage 0 ms/step | stage 1 ms/step |
|---|---|---|---|---|
| 15 | 1 | 14.78 sd 0.61 | 29.74 sd 1.29 | 11.04 sd 0.29 |
| 15 | 4 | 28.61 sd 1.45 | 32.08 sd 2.24 | 8.04 sd 0.16 |
| 11 | 1 | 16.86 sd 1.09 | 22.14 sd 2.26 | 12.60 sd 2.11 |
| 11 | 4 | 37.78 sd 2.00 | 22.89 sd 2.03 | 8.88 sd 0.13 |
| 8 | 1 | 18.00 sd 0.66 | 16.17 sd 0.78 | 11.97 sd 1.34 |
| 8 | 4 | 45.60 sd 3.85 | 16.52 sd 1.53 | 8.83 sd 0.20 |
| 4 | 1 | 16.28 sd 1.19 | 8.96 sd 1.28 | 13.49 sd 0.49 |
| 4 | 4 | 45.09 sd 11.43 (min 25.90, max 55.05) | 8.55 sd 0.36 | 10.08 sd 0.17 |

Host B worker peaks per K, in MiB:

| k | load peak | lifetime peak | decode raised the peak | decode sampled max | disk faults in cells | within budget |
|---|---|---|---|---|---|---|
| 15 | 518.7 | 518.7 | no | 460.0 | 0 | yes |
| 11 | 436.6 | 436.6 | no | 397.2 | 0 | yes |
| 8 | 375.4 | 375.4 | no | 353.5 | 0 | yes |
| 4 | 294.1 | 294.5 | yes | 294.4 | 0 | yes |

Verdict: chosen_k 4, even_k 15, forced_below_even false, criterion_1_fewer_layers_than_even true, criterion_2_sweep_reported true, criterion_3_chosen_within_budget_no_disk_faults true, missing_splits none, passed true.

Host B's stage is the slower one at the even split (29.7 ms per step for 15 layers against 11.0 ms on Host A), so moving layers to Host A raises throughput. At concurrency 4 it is 28.6 tokens/s at K = 15, 37.8 at K = 11, 45.6 at K = 8 and 45.1 at K = 4 (the K = 4 cells spread from 25.9 to 55.1). At K = 4 the two stages are close (8.6 and 10.1 ms per step), so the gain stops. Host B's peak falls from 518.7 MiB to 294.5 MiB, within the 716.8 MiB budget at every K, with 0 disk faults in the measured cells. `choose` allowed only k = 1 to 4 under the budget it derived from Host B's `hostmem` record (available minimum 873.5 MiB less 512 MiB headroom, below the 716.8 MiB stated budget), and the speed rule alone also picks k = 4 (`unconstrained_k` 4), so `forced_below_even` is false, as decided on #64. The measured peaks at K = 15, 11 and 8 were still within the 716.8 MiB budget. The chosen k was extrapolated from the probed layer counts. Run conditions on Host B (the editor open for every K): section 8.4. Results: #64.

## 10. Evidence for Spec R1 to Spec R16

Author: joint. Test paths are under `tests/`; every test named here carries the claim it proves in its name. "Run" cites a posted result.

| Clause | Summary | Requirements | Tests | Run or plot |
|---|---|---|---|---|
| Spec R1 | Small model, two worker processes | R1.11, R1.13, R2.1, R3.1, R8.1 | `test_worker.py::test_a_worker_holds_and_caches_only_its_layers`, `test_split.py::test_each_stage_reads_and_holds_only_its_parts` | #54: one request across both laptops |
| Spec R2 | CPUs or GPUs | R2.10, R3.15, R8.1, R8.2 | CI on macOS, Windows and Linux; `test_launch.py` | X1a on macOS arm64 and Windows x86-64 CPUs (#17) |
| Spec R3 | Split layers between workers | R2.5, R2.9, R3.1, R4.2, R8.6 | `test_split.py::test_every_split_point_equals_the_single_process_model` | X1a at splits 1, 7, 15, 22, 29 (#17); X9 chose k = 4 from the sweep 15, 11, 8, 4, 5 repeats per K, within Host B's budget at every K (#64) |
| Spec R4 | Transfer activations over RPC | R1.4, R3.4 | `test_chain.py::test_the_bytes_are_raw_little_endian_fp32_with_dtype_and_shape`, `test_protocol.py::test_services_match_the_agreed_rpcs` | X3: Stage 0 to Stage 1 prefill 2304.10 to 2307.00 B per position against 2304 expected, overhead at most 51.0 B per message, lengths 16, 128 and 512, 5 requests each (#55) |
| Spec R5 | Per-request ordering | R3.7, R3.16, R4.2, R4.5 | `test_ordering.py::test_random_interleavings_through_both_stages_leave_no_violation_uncounted`, `test_concurrency.py::test_requests_interleave_and_each_stays_strictly_sequential` | X2: 0 ordering violations in every run (5 concurrencies x 5 repeats x 32 requests, plus one rerun cell) (#58) |
| Spec R6 | KV-cache state | R2.7, R3.5, R3.6, R3.8, R3.9, R4.6 | `test_kvstore.py`, `test_kv_replay.py::test_truncate_at_a_message_boundary_then_append_equals_a_fresh_run`, `test_concurrency.py::test_eight_requests_together_each_produce_what_they_produce_alone`, `test_heartbeat.py::test_frees_travel_on_the_heartbeat_and_empty_both_caches` | X5: after a kill of each stage, 5 of 5 repeats per stage with 4 requests in flight finished with the fault-free tokens (#60) |
| Spec R7 | Bounded request queues | R5.1, R5.2, R5.3, R7.14 | `test_backpressure.py::test_under_overload_the_excess_is_refused_at_once_and_every_bound_holds`, `test_kv_admission.py` | X7, one run per setting, 120 requests: with the bound on the queue peak was 8 and steps in flight never passed the credits; at credits 8 end-to-end p99 32126.76 ms against 71115.61 ms with the bound off (#59) |
| Spec R8 | Timeouts | R3.10, R5.4, R5.5, R5.6, R6.3, R6.9 | `test_deadlines.py::test_with_a_suspended_worker_every_request_ends_by_its_deadline`, `test_detection.py::test_a_suspended_stage_is_detected_by_its_heartbeat_timeout`, `test_fail_cleanly.py::test_a_worker_slower_than_the_step_timeout_fails_requests_at_their_deadline_within_bounds` | fault suite on both laptops (#46) |
| Spec R9 | Optional micro-batching | R5.7, R5.8, R5.9, R7.15 | `test_batching.py`, `test_x8.py` | built and measured: X8, pipeline 30.0 tok/s at B = 1 to 55.1 at B = 8, 48 of 48 requests agree with B = 1 per setting, 0 failed over 480 requests (#40) |
| Spec R10 | Restart the affected worker | R3.3, R3.10, R3.13, R4.4, R6.2, R6.3, R6.4, R7.12 | `test_supervisor.py::test_a_worker_killed_by_the_fault_injector_is_respawned`, `test_detection.py::test_a_dead_epoch_waits_for_a_new_registration_and_a_route_update`, `test_control.py::test_a_stage_that_registers_again_gets_a_higher_epoch` | fault suite (#46); X5: each stage killed and respawned, 5 of 5 repeats per stage passed (#60) |
| Spec R11 | Replay the prompt to rebuild state | R6.5, R6.6, R6.7, R6.18, R7.12 | `test_replay.py::test_the_replay_resends_the_original_messages_with_the_replay_flag`, `test_replay.py::test_a_killed_stage_process_is_replaced_and_the_request_finishes_unchanged`, `test_replay_cross.py` | fault suite (#46); X5: replay gave the fault-free tokens with 0 duplicate tokens, 5 repeats per stage, 4 requests in flight (#60) |
| Spec R12 | Discard stale outputs by request and step ids | R3.11, R3.12, R4.7, R4.8, R6.4, R6.8, R7.13 | `test_fencing.py`, `test_results.py::test_each_kind_of_mismatch_is_dropped_and_counted_by_its_reason`, `test_cross_result_filter.py`, `test_stale_after_suspend.py::test_a_resumed_old_stage_has_every_late_output_rejected` | fault suite (#46); X6 on Stage 1 only: 4 of 5 repeats passed after 15 attempts in the second run, 0 of 5 in the first run without extra attempts; each passing repeat had its 1 late output discarded as `stale_attempt` (#60) |
| Spec R13 | Compare with single-process inference | R1.14, R2.3, R2.4, R2.9, R7.8 | `test_model_weights.py::test_twenty_prompts`, `test_split.py::test_generation_through_the_split_equals_the_single_process_run`, `test_gateway.py::test_generate_gives_the_single_process_result_in_order` | X1a on both hosts (#17, #55); X1b: 50 of 50 prompts and 800 of 800 tokens agree with each host's reference, max logit difference 6.29e-05 (Host A) and 3.05e-05 (Host B) (#55) |
| Spec R14 | Report token latency | R7.4, R7.11 | `test_report.py::test_ttft_tpot_and_end_to_end_are_measured_from_arrival_at_the_gateway` | X2: pipeline TTFT p95, mean of 5 repeats, 1446 ms at concurrency 1 to 31111 ms at 16 (#58); X4: TPOT slope at concurrency 1 of 2.268 against nominal delay (95% CI 2.064 to 2.472, does not hold 2.0) and 2.086 against the achieved hold (CI 1.920 to 2.252, holds 2.0), 25 cells per fit (#49) |
| Spec R15 | Report throughput | R7.5, R7.9 | `test_report.py::test_only_completed_requests_give_latencies_and_throughput` | X2: pipeline 11.6 tokens/s at concurrency 1 and 28.9 at 8 against 79.7 to 81.4 for one process on Host A, 5 repeats per cell (#58) |
| Spec R16 | Report transferred bytes | R7.2, R7.10 | `test_metrics.py::test_sizes_are_the_serialized_sizes`, `test_x3.py::test_activation_bytes_are_hidden_size_x_4_per_position_within_the_overhead` | X3: 2304.10 to 2307.00 B per position on Stage 0 to Stage 1 prefill, all three lengths passed (#55) |

Spec R9 is an optional clause. It was built in draft PR #155 and measured in X8 (section 9.9), which also gives the X2 upper bound (R7.19).

## 11. Evidence per claim and experiment

Author: joint. Each result comes from the script and command named beside it.

| Claim | Requirement | Test or script | Command | Result |
|---|---|---|---|---|
| Own forward pass equals the reference library | R2.3 | `tests/test_model_weights.py` | `uv run pytest tests/test_model_weights.py` | Maximum logit difference 0 and equal greedy tokens on 20 prompts, on macOS and Windows (#13) |
| X1a: the split equals the single process on each host | R2.9, R7.8 | `pllm.x1a` | `uv run python -m pllm.x1a smollm2-135m --threads <n> --length 128` | 250 of 250 exact token match, maximum logit difference 0.0, on each host: Host A commit cb385cd, 6 threads; Host B commit 86b3436, 3 threads (#17); Host B rerun at commit 73ddae9, 6 threads, 250 of 250, record `20261201T085427584263Z-x1a.json` (#55) |
| One request completes across both laptops | R8.1 | `pllm.launch`, `pllm.client` | `uv run python -m pllm.client "The capital of France is" --max-tokens 16 --timeout 30` | Ended at `max_tokens` after 16 tokens on the college Wi-Fi, 2026-11-26; 16 of 16 tokens agree with the Host A reference by decoded text (#54) |
| X1b: agreement across the laptops | R7.8 | `pllm.x1b` | `uv run python -m pllm.x1b smollm2-135m --metrics runs/<gateway>.metrics.jsonl --reference runs/<host A>-x1a.json runs/<host B>-x1a.json --rtt-ms <ms>` | Record `20261201T102442112218Z-x1b.json`: 50 of 50 prompts and 800 of 800 tokens agree with each host's reference, max logit difference 6.29e-05 (Host A) and 3.05e-05 (Host B), 0 failed; agreement, not equality (#55) |
| X2: throughput and TTFT against concurrency | R7.9 | `pllm.x2`, `pllm.report` | `uv run python -m pllm.x2 pipeline smollm2-135m --metrics runs/<gateway>.metrics.jsonl` and `uv run python -m pllm.x2 single smollm2-135m` | Record `20261201T091913322753Z-x2.json`: pipeline 11.6 tokens/s at concurrency 1, 28.9 at 8, 27.6 at 16, against 79.7 to 81.4 for one process on Host A; 5 repeats of 32 requests per cell; 0 ordering violations. One concurrency 16 cell lost 14 of 32 requests at 15:22:53 IST (Stage 0 to Stage 1 stream stalled past the 8 s keepalive); its rerun completed 32 of 32 (#58) |
| X3: bytes per hop | R7.10 | `pllm.x3` | `uv run python -m pllm.x3 smollm2-135m --length <16, 128 or 512> --metrics runs/<gateway>.metrics.jsonl` | Stage 0 to Stage 1 prefill 2307.00, 2304.39 and 2304.10 B per position at lengths 16, 128 and 512 against 2304 expected; overhead at most 51.0 B per message against the 128 B bound; 5 requests per length, all passed (#55) |
| X4: latency against injected delay | R7.7, R7.11 | `pllm.x4` | `uv run python -m pllm.x4 smollm2-135m --metrics runs/<gateway>.metrics.jsonl` (gateway started with `--hop-delay-control`) | Record `20261201T111303187549Z-x4.json`, 50 cells of 16 requests, 0 failed: at concurrency 1 the slope against nominal delay is 2.268, 95% CI 2.064 to 2.472, so it does not hold 2.0, since the real hold per message was longer than d; against the achieved hold it is 2.086, CI 1.920 to 2.252, which holds 2.0. At concurrency 4 the slope is 1.492 (#49) |
| X5: crash recovery of each stage | R7.12 | `pllm.x5` | `uv run python -m pllm.x5 smollm2-135m --metrics runs/<gateway>.metrics.jsonl --rtt-ms <ms>` | Record `20261201T103752714171Z-x5.json`: 5 of 5 repeats passed for each stage, 4 requests in flight, every request with the fault-free tokens, 0 duplicate tokens (#60) |
| X6: stale outputs after a suspend | R7.13, R6.8 | `pllm.x6`, `pllm.standby` | `uv run python -m pllm.x6 smollm2-135m --stages 1 --metrics runs/<gateway>.metrics.jsonl --rtt-ms <ms>` | Run with `--extra-attempts 10`, record `20261201T104558618974Z-x6.json`: Stage 1 only, 4 of 5 repeats passed after 15 attempts (10 replaced, repeat 4 failed when the extra attempts ran out); each passing repeat had 1 late output discarded as `stale_attempt`. The first run without extra attempts, `20261201T104209675808Z-x6.json`, passed 0 of 5, for the same reason (#60) |
| X7: overload with bounds on and off | R7.14 | `pllm.x7` | `uv run python -m pllm.x7 run smollm2-135m --metrics runs/<gateway>.metrics.jsonl --rate <requests per second>` | One run per setting, 120 requests at 1.61 requests/s: at credits 8, end-to-end p99 32126.76 ms with the bound on (56 of 120 refused, queue peak 8) against 71115.61 ms with the bound off (`--no-kv-admission`, 0 refused, queue peak 58); 0 past the 120 s client timeout (#59) |
| X8: micro-batching | R7.15 | `pllm.x8` | `uv run python -m pllm.x8 smollm2-135m --metrics runs/<gateway>.metrics.jsonl --repeats 3` (gateway started with `--credits 16 --batch-control`), and `--single-process --threads 6` | Record `20261201T140203864394Z-x8.json`: throughput 30.0 tok/s at B = 1, 47.3 at B = 2, 54.4 at B = 4, 55.1 at B = 8 (W = 0); TPOT p50 417 ms to 174 ms; W above 0 gave no gain; 48 of 48 requests agree with B = 1 per setting (agreement, not exact equality); 0 failed, 0 ordering violations over 480 requests. Upper bound in one process on Host A: 93.7, 78.7, 132.3 and 202.6 tok/s at B = 1, 2, 4 and 8 (#40) |
| X9: capacity-aware split | R7.16, R8.6, R8.7 | `pllm.x9`, `pllm.capacity` | `uv run python -m pllm.x9 run smollm2-135m --metrics runs/<gateway>.metrics.jsonl --budget-mib 716.8 --rtt-ms <ms>` (after `probe` and `choose`, "X9" in `docs/experiments.md`) | Choice record `20261201T120349578870Z-x9-choice.json`: chosen k = 4, even split 15, sweep 15, 11, 8, 4, chosen split extrapolated. At concurrency 4, 28.61 tokens/s at K = 15 and 45.09 at K = 4; Host B peak 518.7 MiB to 294.5 MiB, within 716.8 MiB with 0 disk faults in the cells at every K; verdict passed (#64) |
| Fault suite: every failure-handling claim has a test that injects the fault | R6.13 | tests marked `fault` | `uv run pytest -m fault -rs` | Host B: 129 passed, 1 skipped (needs 1.5 GiB of free memory), 0 failed, commit 86b3436. Host A: 102 passed, 0 skipped, commit not stated; PR #135 says this run came before the cross-tests were marked, and on #46 Member B noted it may be from an earlier commit. The two laptops ran different test sets; a Host A run at 86b3436 would give one set (#46) |
| Recovery time in four parts (detection, respawn, weight load, replay prefill) | R6.12 | `recovery` lines in the metrics file, `pllm.report` | from the X5 runs | Record `20261201T103752714171Z-x5.json`, means of 5 in ms: Stage 1 detection 328, respawn 674, weight load 80, replay prefill 1252, total 5587; Stage 0 detection 323, respawn 4059, weight load 122, replay prefill 1204, total 9186 (#60) |

Fault suite claims and their tests:

| Claim | Fault injected | Tests |
|---|---|---|
| R6.1 kill, suspend, resume, per-step sleep | kill and suspend of real process trees; a step delay | `test_faults.py`, `test_supervisor.py` |
| R6.2 supervisor respawns, respawn time logged | kill; a worker that exits or crashes | `test_supervisor.py` |
| R6.3 detection by stream break, heartbeat timeout, step deadline | kill, suspend, a slow step | `test_detection.py`, `test_detection_cross.py` |
| R6.4 dead epoch, new registration, route update | a stopped or resumed stage | `test_detection.py`, `test_detection_cross.py` |
| R6.5 idle requests holding KV are bumped | a stopped stage while a request waits for a credit | `test_replay.py`, `test_replay_cross.py` |
| R6.6 chunked replay through both stages | a stopped stage; a GAP Nack | `test_replay.py`, `test_replay_cross.py` |
| R6.7 replay verified, output equals a fault-free run | kill of a real stage process; a forced mismatch | `test_replay.py`, `test_replay_cross.py` |
| R6.8 late outputs of a resumed stage rejected | suspend past the timeout, resume after the replacement | `test_stale_after_suspend.py` |
| R6.9 attempts, MAX_DEATHS, growing pause, deadline | repeated deaths; a refused replay; no replacement | `test_fail_cleanly.py`, `test_replay.py`, `test_replay_cross.py` |
| R6.10 a slow worker fails cleanly at the deadline | a step delay; a suspended worker | `test_fail_cleanly.py`, `test_deadlines.py` |
| R6.11 a delayed or lost hop | one message lost, or held past the step timeout or past the deadline, on each hop | `test_hop_faults.py::test_a_lost_hop_message_fails_its_request_at_the_deadline_and_holds_up_no_other`, `::test_a_hop_message_late_past_the_step_timeout_still_completes_its_request`, `::test_a_hop_message_late_past_the_deadline_fails_its_request_and_its_result_is_dropped` |
| R6.12 recovery time in four parts | kill of a real stage process; suspend and resume | `test_recovery.py`, `test_stale_after_suspend.py` |
| R6.14 both stages at once | kill of both real stage processes together | `test_both_stages.py::test_both_stages_killed_together_recover_and_the_request_finishes_unchanged` |

## 12. How to run

The README and the files under `docs/` are the reference; this section only points to them.

- Install and test: README "Quick start" and "Development" (`uv sync`, `uv run pytest`).
- Weights: README "Model weights" (`uv run python -m pllm.models smollm2-135m`).
- Two-laptop session: `docs/running.md`, "Session checklist", then "Host checks" for the network probe, then "Starting the system".
- Each experiment: the section of that name in `docs/experiments.md` (X1a, X1b, X2, X3, X4, X5 and X6, X7, X9).
- Tables and plots: "Report" in `docs/experiments.md` (`uv run python -m pllm.report`).

## 13. Conclusion

Author: joint.

On each host the split equals the single process: 250 of 250 comparisons matched with a maximum logit difference of 0.0 (X1a). Across the two laptops 800 of 800 tokens over 50 prompts agreed with each host's reference, with a maximum logit difference of 6.29e-05 (X1b); this is agreement, not bit-exact equality. The pipeline was slower than one process on Host A at every concurrency (11.6 against 79.7 tokens/s at concurrency 1, 28.9 against 81.4 at 8), since each token crosses the Wi-Fi twice (one Host A probe gave a 17.36 ms median round trip; Host B's launcher probes that day gave medians of 10.56 to 62.29 ms); pipelining raised its throughput 2.5 times from concurrency 1 to 8 (X2). The Stage 0 to Stage 1 hop carried 2304 B of activations per position plus at most 51.0 B per message (X3), and at concurrency 1 each millisecond of hop delay added about 2 ms per token: the checked fit against the nominal delay gave 2.268 (95% CI 2.064 to 2.472) and did not hold 2.0, since the real hold was longer than d, while the fit against the achieved hold gave 2.086 (CI 1.920 to 2.252) (X4). After a kill at token 20, every request finished with the fault-free tokens and 0 duplicate tokens, with a mean recovery of 5587 ms for Stage 1 and 9186 ms for Stage 0 over 5 repeats each (X5). On Stage 1, the late output of the resumed old process was discarded as `stale_attempt` in each passing repeat: 4 of 5 repeats passed after 15 attempts in the second run (10 attempts replaced because the suspended stage held no step), 0 of 5 in the first run without extra attempts; and the client got each step once; Stage 0 was not measured (X6). With the admission bound on, the queue never passed 8 and the end-to-end p99 at credits 8 was 32.1 s against 71.1 s with the bound off, while 56 of 120 requests were refused, in one run per setting (X7). The capacity-aware split moved layers to Host A and raised throughput at concurrency 4 from 28.6 tokens/s at the even split to 45.6 at k = 8 and 45.1 at the chosen k = 4 (whose cells spread from 25.9 to 55.1; at concurrency 1, k = 4 gave 16.28 against 18.00 at k = 8), while Host B's peak fell from 518.7 MiB to 294.5 MiB; the chosen k was extrapolated beyond the probed layer counts (X9).
