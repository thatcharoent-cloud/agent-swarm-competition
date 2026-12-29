# Contributing to `agent-swarm-competition`

Thanks for contributing! Please keep changes minimal, typed (Pydantic v2), and covered by `$0` deterministic tests.

## Development Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
# Optional: install LiteLLM for live LLM providers
.venv/bin/pip install -e ".[dev,live]"
```

## Running Tests

```bash
.venv/bin/pytest -v
```

- All unit and regression tests run at `$0` using `MockLLMProvider`.
- Live Docker isolation tests auto-skip if the Docker daemon is not running.

## Guardrails

- Never commit `.env`, API keys, or `demo-runs/` artifacts.
- Never relax `Constitution` immutability, parent-side oracle anti-cheat scoring, `BudgetLedger` pre-call reservation caps, or `DockerSandbox` isolation (`--network=none`, `--read-only`, `--cap-drop=ALL`).
- Do not execute untrusted agent code in-process inside the dashboard server; always use a sandbox.

## Adding a New Benchmark

See `src/agent_swarm_competition/benchmarks.py`:
1. Add a `CodingBenchmarkSpec` with `visible_cases` and hidden `holdout_cases`.
2. Add the worker input handler inside `WORKER_SOURCE` (inputs only — never expected answers).
3. Add the parent-side `_reference_output` and `_case_passed` scorer.
4. Add unit tests covering both optimal and reward-hacking/shortcut solutions.
