# agent-swarm-competition (MVP v0.1)

Evolutionary multi-agent swarm competition orchestrator in Python (`asyncio`, Pydantic v2, SQLite + JSONL, LiteLLM-ready provider interface, isolated local subprocess + Docker sandbox adapters).

> Architecture specification: see [`research-and-design.md`](./research-and-design.md).

## Quickstart

```bash
# 1. Install in editable mode inside .venv
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Optional: install LiteLLM for live LLM runs
# uv pip install --python .venv/bin/python -e ".[live]"

# 2. List built-in coding benchmarks (visible + holdout tests)
.venv/bin/python -m agent_swarm_competition --list-tasks

# 3. Run an end-to-end $0 deterministic mock competition
.venv/bin/python -m agent_swarm_competition --mock --task lru_cache --out demo-runs/lru_demo

# 4. Run the test suite
.venv/bin/pytest -v
```

## Package Layout

- `src/agent_swarm_competition/schemas.py` — Typed Pydantic v2 models (`Agent`, `Genome`, `Lineage`, `EvalResult`, `SwarmConfig`, `SwarmRunSummary`, etc.).
- `src/agent_swarm_competition/constitution.py` — Immutable `Constitution` kept outside `Genome`, `ALLOWED_SKILLS` registry, and `GenomeValidator`.
- `src/agent_swarm_competition/budget.py` — Pre-call `BudgetLedger` enforcing `max_tokens`, `max_usd`, `max_ticks`, `max_steps`, wall-clock timeout, and `max_concurrency`.
- `src/agent_swarm_competition/sandbox.py` — `Sandbox` interface with `LocalSubprocessSandbox` and `DockerSandbox` (`--network=none`) adapter.
- `src/agent_swarm_competition/benchmarks.py` — 3 algorithmic coding challenges (`lru_cache`, `interval_scheduler`, `expr_evaluator`) with visible + holdout tests and static policy violation scanning.
- `src/agent_swarm_competition/judge.py` — Evidence-only `BlindRubricJudge` fallback (strips identity, lineage, and self-claims).
- `src/agent_swarm_competition/selection.py` — Progress-rate killing (`W=4`, `ε=0.02`, grace `G=4`, `P=2` tightened to `P=1` past 80% budget, `N_min=2`) and softmax parent sampling (`0.5r + 0.3s + 0.2n`, 40% lineage cap, archive fallback).
- `src/agent_swarm_competition/mutation.py` — Single-operator `MutationEngine` with `GenomeValidator` enforcement and structured `MutationDiff`.
- `src/agent_swarm_competition/providers.py` — `LLMProvider` interface, `LiteLLMProvider`, and deterministic $0 `MockLLMProvider`.
- `src/agent_swarm_competition/storage.py` — SQLite (`swarm.db`) + append-only `events.jsonl` persistence.
- `src/agent_swarm_competition/reporting.py` — Static Mermaid lineage tree (`lineage.mmd` + `lineage_report.md`).
- `src/agent_swarm_competition/orchestrator.py` — Async `SwarmOrchestrator` tick loop.
- `src/agent_swarm_competition/cli.py` — CLI entry point (`python -m agent_swarm_competition`).

## Sandbox Isolation Notes

- `LocalSubprocessSandbox` enforces a wall-clock timeout, a sanitized minimal environment, a fresh private temp directory, and POSIX resource limits via `resource.setrlimit` in the child: `RLIMIT_CPU` = ceil(timeout) + 1 s, `RLIMIT_AS` = `memory_limit_mb` (default 1024 MiB, configurable), `RLIMIT_FSIZE`, and `RLIMIT_CORE=0`. If the platform refuses a limit, the child logs a warning and continues.
- **`LocalSubprocessSandbox` does NOT isolate network or filesystem access** (the child runs as the same OS user). **Network and filesystem isolation require `DockerSandbox`** (`--network=none`, `--read-only` rootfs, read-only bind mount, CPU/memory/pids limits).
- Parent-side oracle: the sandboxed worker (worker.py) receives ONLY the test inputs as JSON on stdin, runs the untrusted solution.py, and writes ONLY raw per-case outputs (__SWARM_OUTPUTS__:<json>) to stdout. It holds no expected answers, assertions, secrets, or scoring logic. The parent parses the raw outputs and compares each returned value with its own reference implementation. Missing, malformed, duplicate, or multiple output payloads score 0; forged pass counts or legacy __SWARM_TEST_JSON__ markers are ignored because they are not outputs. This applies identically to LocalSubprocessSandbox and DockerSandbox.
- Budget: every LLM call atomically reserves its worst-case tokens/USD/steps before the concurrency slot is acquired, then reconciles actual usage (refunding the unused reservation).
