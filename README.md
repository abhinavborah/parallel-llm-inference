# parallel-llm-inference

Pipeline-parallel inference for a small language model, split across two machines.

- Stage 0 and Stage 1 each hold part of the model's layers and exchange activations over gRPC.
- A gateway admits requests, orders decode steps, and streams tokens to clients.
- Workers that crash are restarted and rebuild their state by replay; late outputs from old worker incarnations are rejected.
- Output is checked against single-process inference.

Status: course submission, December 2026. Design choices and measured results are in `docs/report.md`.

## Quick start

On one laptop (macOS or Windows), with Python 3.12+ and uv installed:

```
git clone https://github.com/abhinavborah/parallel-llm-inference.git
cd parallel-llm-inference
uv sync
uv run python -m pllm.models smollm2-135m
uv run python -m pllm.launch smollm2-135m --dashboard
```

The last command starts the gateway and both stages on this laptop. In a second terminal,
send a prompt and read the tokens as they stream back:

```
uv run python -m pllm.client "The capital of France is" --max-tokens 16 --timeout 30
```

Or open `http://127.0.0.1:50080/`, type a prompt and press Send; the answer streams into the
page. Ctrl-C in the first terminal stops every process. Tests: `uv run pytest`.

For two laptops, follow "Session checklist" in [docs/running.md](docs/running.md): one hosts file on both laptops, the
Windows firewall rules, the network probe, then each laptop's launcher.
`uv run python -m pllm.setup --role a` (or `--role b`) does the per-laptop part: see "Quick
setup" in the same file.

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) 0.13.0 or newer
- macOS or Windows (Linux should work)

## Model weights

Each model is pinned to a Hugging Face commit, and every file is checked against its sha256.
Files go to `models/<name>/`, which git ignores.

```
uv run python -m pllm.models smollm2-135m
uv run python -m pllm.models qwen3-0.6b
```

## Documentation

- [docs/running.md](docs/running.md): starting the system on one or two laptops, Windows and
  macOS setup, the network, hosts and ports, run records, the session checklist and host checks.
- [docs/design.md](docs/design.md): each component (worker, gateway, supervisor, heartbeat,
  replay, failure detection, metrics, dashboard) and its limits.
- [docs/experiments.md](docs/experiments.md): how to run X1a to X9 and what each reports, and
  how to build the report tables.
- [docs/report.md](docs/report.md): the final report and its evidence table.
- [docs/final-report/final-report.pdf](docs/final-report/final-report.pdf): the final report as an IEEE two-column paper (LaTeX source beside it).
- [docs/slides/slides.pdf](docs/slides/slides.pdf): the presentation slides (Beamer source beside it).
- [docs/figures/](docs/figures/): PlantUML sources of the architecture, decode and recovery diagrams.
- [docs/demo.md](docs/demo.md): the live demo script.
- [docs/brd.md](docs/brd.md): requirements and their status.

## Development

```
uv sync
uv run pytest
uv run ruff check
uv run ruff format
```

`tests/test_model_weights.py` checks the forward pass against the reference library on the
real weights of each model. Each model is skipped until it is downloaded, as in CI. Free
memory needed: about 1.5 GB for SmolLM2-135M and about 5 GB for Qwen3-0.6B.
