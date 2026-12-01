"""X8: decode micro-batching, throughput and per-token latency against max batch B and window W.

Pipeline mode (default) is a client of a gateway started with --batch-control. The gateway
reads "B W" from runs/batch (pllm.batching) and acks the value it applied; Stage 1 gets the
setting through the stream. Before each cell this runner writes the setting and waits for
the gateway's ack, so every cell's setting is confirmed, not assumed. The grid is B in
(1, 2, 4, 8) and W in (0, 2, 5) ms; B = 1 runs once, with W = 0, and first in each repeat,
since it is the baseline. Each cell is an x2 pipeline cell (closed loop, all of its
requests outstanding at once, one untimed warm-up request first). Its line carries b, w_ms
and the x2 fields: throughput, TTFT p50, TPOT mean, p50, p95 and p99, failed requests and
ordering violations. It also carries agreement_vs_b1: per job, matched by prompt, the
fraction of generated token positions equal to the tokens of the B = 1 cell of the same
repeat, as a mean over the jobs and a count of jobs with every token equal. A batched
model call is not bit for bit the unbatched one, so this is agreement, not exact equality.
After the cells, one aggregate line per setting gives the spread (n, mean, stdev, min, max)
of each metric and of the agreement over the repeats (default 3). The exit code is 0 only
with zero ordering violations and no failed request. The control file is set back to "1 0"
at the end.

Single-process mode is the upper bound on Host A with no network: the whole model in this
process serves the same requests in groups of B. Each prompt's prefill runs alone
(Model.forward), then the group's decode steps run together (Model.forward_batch) until
every request of the group has its new tokens or has ended; one request left alone runs
through Model.forward. One line per B with throughput (output tokens over wall time), TPOT
mean and percentiles on this process's clock, and agreement_vs_b1.

Lines go to a .jsonl file next to the run record in runs/ and to stdout.

Usage (Host A, gateway started with pllm.launch and --batch-control):
uv run python -m pllm.x8 smollm2-135m --metrics runs/<gateway>.metrics.jsonl
uv run python -m pllm.x8 smollm2-135m --single-process --threads 6
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

from pllm import batching, client, config, faults, launch, prompts, report, runrecord, x2
from pllm.gateway import eos_ids
from pllm.models import MODELS_DIR, PINNED, verify

BATCHES = (1, 2, 4, 8)
WINDOWS_MS = (0, 2, 5)
REPEATS = 3
REQUESTS = 16
NEW_TOKENS = 32
LENGTH = 128
ACK_SECONDS = 10.0  # how long a setting change may take to be acked by the gateway


def grid(batches, windows) -> list[tuple[int, float]]:
    """The cells of one repeat: B = 1 with W = 0 first, then every other B with every W."""
    others = sorted(set(batches) - {1})
    return [(1, 0.0), *((b, float(w)) for b in others for w in sorted(set(windows)))]


def agreement(tokens: list[int], reference: list[int]) -> float:
    """Fraction of positions with the same token; a missing position counts as different."""
    n = max(len(tokens), len(reference))
    return 1.0 if n == 0 else sum(a == b for a, b in zip(tokens, reference, strict=False)) / n


def agreement_vs_b1(cell: list[x2.Job], reference: dict[int, list[int]]) -> dict:
    """Agreement of each job with the B = 1 tokens of its prompt, over the cell."""
    scores = [agreement(j.tokens, reference[j.prompt]) for j in cell if j.prompt in reference]
    return {
        "jobs": len(scores),
        "mean": statistics.fmean(scores) if scores else None,
        "all_equal_jobs": sum(s == 1.0 for s in scores),
    }


def read_ack(path: Path) -> tuple[int, float] | None:
    """The setting the gateway acked, None if it has acked nothing readable yet."""
    try:
        return batching.parse(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def set_batch(path: Path, b: int, w: float, timeout: float = ACK_SECONDS) -> None:
    """Write "B W" to the control file and wait until the gateway acks that setting."""
    want = batching.check(b, w)
    faults.write_atomic(path, f"{want[0]} {want[1]!r}\n")
    ack = faults.ack_path(path, "gateway")
    end = time.monotonic() + timeout
    while read_ack(ack) != want:
        if time.monotonic() > end:
            raise TimeoutError(
                f"no ack of B {b}, W {w} ms from the gateway in {timeout} s: "
                "was it started with --batch-control?"
            )
        time.sleep(faults.CONTROL_SECONDS / 2)


# ------------------------------------------------------------------ pipeline


def cell_line(b, w, repeat, cell, run, missing, reference) -> dict:
    """The x2 cell line with the setting and the agreement with the B = 1 cell."""
    return {
        "type": "cell",
        "b": b,
        "w_ms": w,
        **x2.cell_line("pipeline", len(cell), repeat, cell, run, missing),
        "agreement_vs_b1": agreement_vs_b1(cell, reference),
    }


METRICS = ("throughput_tok_s", "tpot_mean_ms", *x2.METRICS[1:])


def aggregate(cells: list[dict]) -> list[dict]:
    """One line per setting with the spread of each metric and of the agreement over the
    repeats."""
    groups: dict[tuple[int, float], list[dict]] = {}
    for line in cells:
        groups.setdefault((line["b"], line["w_ms"]), []).append(line)
    return [
        {
            "type": "aggregate",
            "b": b,
            "w_ms": w,
            "repeats": len(lines),
            **{name: x2.spread([line.get(name) for line in lines]) for name in METRICS},
            "agreement_vs_b1_mean": x2.spread([line["agreement_vs_b1"]["mean"] for line in lines]),
            "failed_requests": sum(line["failed_requests"] for line in lines),
        }
        for (b, w), lines in sorted(groups.items())
    ]


def sweep(call, metrics_path: Path, args, prompt_ids, emit, control: Path) -> list[dict]:
    """Every cell, repeat by repeat, B = 1 first in each, then the summary."""
    cells = []
    try:
        for repeat in range(args.repeats):
            reference: dict[int, list[int]] = {}
            for b, w in grid(args.batch, args.window):
                set_batch(control, b, w)
                x2.serve_pipeline(call, x2.jobs(prompt_ids, 1), 1)  # warm-up
                cell = x2.jobs(prompt_ids, args.requests)
                x2.serve_pipeline(call, cell, args.requests)
                time.sleep(args.settle)
                run, missing = x2.cell_run(metrics_path, {j.rid for j in cell if j.rid})
                if b == 1:
                    reference = {j.prompt: j.tokens for j in cell}
                cells.append(cell_line(b, w, repeat, cell, run, missing, reference))
                emit(cells[-1])
    finally:
        faults.write_atomic(control, "1 0\n")  # back to no batching; the ack follows
    for line in aggregate(cells):
        emit(line)
    emit(x2.summary_line(cells))
    return cells


# ------------------------------------------------------------------ single process


def serve_groups(model, cell: list[x2.Job], b: int, new_tokens: int, eos) -> None:
    """Serve cell in groups of b: prefill alone, then the group's decode steps together."""
    eos = frozenset(eos)

    def take(job: x2.Job, logits) -> None:
        job.tokens.append(int(logits.max(dim=-1).indices))  # greedy, as x2
        job.last_token_ns = time.perf_counter_ns()
        if job.first_token_ns is None:
            job.first_token_ns = job.last_token_ns

    def running(group):
        return [j for j in group if len(j.tokens) < new_tokens and j.tokens[-1] not in eos]

    for start in range(0, len(cell), b):
        group = cell[start : start + b]
        for job in group:
            job.cache = model.new_cache()
            take(job, model.forward(torch.tensor(job.ids), 0, job.cache)[-1])
        while live := running(group):
            if len(live) == 1:
                job = live[0]
                position = len(job.ids) + len(job.tokens) - 1
                take(job, model.forward(torch.tensor([job.tokens[-1]]), position, job.cache)[-1])
                continue
            logits = model.forward_batch(
                torch.tensor([j.tokens[-1] for j in live]),
                [len(j.ids) + len(j.tokens) - 1 for j in live],
                [j.cache for j in live],
            )
            for job, row in zip(live, logits, strict=True):
                take(job, row)
        for job in group:
            job.cache = None  # frees its KV cache


def single_line(b: int, cell: list[x2.Job], wall_ns: int, reference) -> dict:
    tokens = sum(len(j.tokens) for j in cell)
    tpots = [
        (j.last_token_ns - j.first_token_ns) / (len(j.tokens) - 1) / 1e6
        for j in cell
        if len(j.tokens) > 1
    ]
    line = {
        "type": "single",
        "b": b,
        "requests": len(cell),
        "output_tokens": tokens,
        "wall_s": wall_ns / 1e9,
        "throughput_tok_s": tokens / (wall_ns / 1e9) if wall_ns else None,
        "tpot_n": len(tpots),
        "tpot_mean_ms": statistics.fmean(tpots) if tpots else None,
    }
    for p in report.PERCENTILES:
        line[f"tpot_p{p}_ms"] = report.percentile(tpots, p) if tpots else None
    line["agreement_vs_b1"] = agreement_vs_b1(cell, reference)
    return line


def single_sweep(model, prompt_ids, batches, requests, new_tokens, eos, emit) -> list[dict]:
    """One line per B, B = 1 first, each after one untimed warm-up request."""
    lines, reference = [], {}
    for b in [1, *sorted(set(batches) - {1})]:
        serve_groups(model, x2.jobs(prompt_ids, 1), 1, new_tokens, eos)  # warm-up
        cell = x2.jobs(prompt_ids, requests)
        began = time.perf_counter_ns()
        serve_groups(model, cell, b, new_tokens, eos)
        wall_ns = time.perf_counter_ns() - began
        if b == 1:
            reference = {j.prompt: j.tokens for j in cell}
        lines.append(single_line(b, cell, wall_ns, reference))
        emit(lines[-1])
    return lines


# ------------------------------------------------------------------ command line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="X8: decode micro-batching.")
    parser.add_argument("model", choices=sorted(PINNED))
    parser.add_argument("--single-process", action="store_true", help="no network, Host A")
    parser.add_argument("--metrics", type=Path, help="pipeline: the gateway's metrics file")
    parser.add_argument("--batch", type=int, nargs="+", default=list(BATCHES), help="max B")
    parser.add_argument("--window", type=float, nargs="+", default=list(WINDOWS_MS), help="ms")
    parser.add_argument("--repeats", type=int, default=REPEATS, help="pipeline")
    parser.add_argument("--requests", type=int, default=REQUESTS, help="per cell, all at once")
    parser.add_argument("--new-tokens", type=int, default=NEW_TOKENS)
    parser.add_argument("--length", type=int, choices=prompts.LENGTHS, default=LENGTH)
    parser.add_argument("--settle", type=float, default=x2.SETTLE_S, help="pipeline: seconds")
    parser.add_argument("--timeout", type=float, default=300.0, help="pipeline: per request")
    parser.add_argument("--control-file", type=Path, default=batching.BATCH_FILE)
    parser.add_argument("--threads", type=int, help="single: torch threads (default: cores)")
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.requests < 1 or args.new_tokens < 1:
        parser.error("--repeats, --requests and --new-tokens must be positive")
    try:
        for b in args.batch:
            for w in args.window:
                batching.check(b, w)
    except ValueError as err:
        parser.error(str(err))
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be at least 1")
    if not args.single_process:
        if args.metrics is None or not args.metrics.is_file():
            parser.error("pipeline needs --metrics, the running gateway's metrics file")
        served = report.load(args.metrics).info.get("model")
        if served != args.model:
            parser.error(f"the gateway serves {served}, not {args.model}")

    spec = PINNED[args.model]
    prompt_ids = prompts.prompts(args.model, args.length)
    settings = {
        "mode": "single" if args.single_process else "pipeline",
        "batches": args.batch,
        "windows_ms": args.window,
        "requests": args.requests,
        "new_tokens": args.new_tokens,
        "length": args.length,
    }
    if args.single_process:
        threads = args.threads or launch.default_threads(["stage0"])
        torch.set_num_threads(threads)
        record = runrecord.record("x8", model=args.model, revision=spec.revision, threads=threads)
    else:
        settings.update(repeats=args.repeats, settle_s=args.settle, timeout_s=args.timeout)
        settings["metrics_file"] = args.metrics.name
        record = runrecord.record(
            "x8", model=args.model, revision=spec.revision, split=config.split_point(args.model)
        )

    with record as rec:
        rec.update(settings)
        lines_path = runrecord.output_path(rec, ".jsonl")
        rec["results_file"] = lines_path.name
        with lines_path.open("w", encoding="utf-8") as out:

            def emit(line: dict) -> None:
                text = json.dumps(line, allow_nan=False)
                out.write(text + "\n")
                print(text, flush=True)

            if args.single_process:
                model_dir = MODELS_DIR / args.model
                for filename, expected in spec.files.items():
                    verify(model_dir / filename, expected)
                from pllm.model import Model

                model = Model.load(model_dir)
                eos = eos_ids(model_dir)
                rec["lines"] = single_sweep(
                    model, prompt_ids, args.batch, args.requests, args.new_tokens, eos, emit
                )
                passed = True
            else:
                tokenizer = prompts.load_tokenizer(args.model)
                address = config.load().gateway.address

                def call(job):
                    text = tokenizer.decode(job.ids, skip_special_tokens=False)
                    return client.generate(address, text, args.new_tokens, args.timeout)

                cells = sweep(call, args.metrics, args, prompt_ids, emit, args.control_file)
                rec["summary"] = x2.summary_line(cells)
                passed = rec["summary"]["passed"]
        print(lines_path, flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
