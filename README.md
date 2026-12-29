# agent-swarm-competition

Evolutionary multi-agent swarm competition orchestrator in Python (`asyncio`, Pydantic v2, SQLite + JSONL, LiteLLM multi-provider support, isolated local subprocess & hardened Docker sandboxes, and a read-only live web dashboard).

> Architecture specification: see [`research-and-design.md`](./research-and-design.md).

## Key Features

- **Evolutionary Competition Loop:** Agents compete in parallel rounds (`Act → Observe → Memory / Skill Update → Score → Kill → Clone / Crossover → Migrate`).
- **Anti-Cheat Parent-Side Oracle:** Untrusted `solution.py` executes inside a sandbox receiving **inputs only**; the parent process scores raw outputs against visible tests and **hidden holdout tests** to catch reward hacking and overfitting.
- **Diversity & v0.2 Evolution:** Island/niche populations with ring migration, softmax parent selection (`0.5·progress + 0.3·score + 0.2·novelty`), lineage cap (`40%`), **crossover (A × B)**, adaptive mutation rates, optional evolvable mutation prompts, and bounded skill self-modification with automatic regression rollback.
- **Immutable Constitution & Hard Budget Caps:** Goal and safety rules live outside mutable `Genome`. `BudgetLedger` atomically reserves worst-case tokens/USD/steps before every LLM call.
- **Multi-Model Swarms:** Mix models (e.g., Gemini + DeepSeek via OpenRouter/LiteLLM) inside the same swarm with `--models`.
- **Live Read-Only Dashboard:** Local dark-theme web UI (`http://127.0.0.1:8765`) with Challenge Brief, Competition Race Track, Interactive Lineage Tree, Agent Inspector (`solution.py` viewer), Model Badges, and a **sandboxed Trading Timeline** (daily BUY / HOLD / SELL markers + `$10,000` equity curve vs. Buy & Hold).
- **Equal-Budget Evaluation Runner:** Compare `single_agent` vs. `best_of_n` vs. `evolutionary_swarm` under identical token/USD caps.

## Quickstart

```bash
# 1. Create virtualenv and install
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Optional: install LiteLLM for live LLM runs
.venv/bin/pip install -e ".[dev,live]"

# 2. List built-in benchmarks
.venv/bin/python -m agent_swarm_competition --list-tasks

# 3. Run a $0 deterministic mock competition
.venv/bin/python -m agent_swarm_competition --mock --task lru_cache --out demo-runs/lru_demo

# 4. Run equal-budget baseline comparison (single_agent vs best_of_n vs evolutionary_swarm)
.venv/bin/python -m agent_swarm_competition.eval_report --mock --task lru_cache --out demo-runs/eval_lru

# 5. Launch the read-only live dashboard
.venv/bin/python -m agent_swarm_competition.dashboard --run-dir demo-runs --port 8765

# 6. Run the $0 test suite
.venv/bin/pytest -v
```

### Live Multi-Model Run Example (Docker + OpenRouter)

Copy `.env.example` to `.env`, add your `OPENROUTER_API_KEY` (or `GEMINI_API_KEY`), and run with strict budget caps:

```bash
.venv/bin/python -m agent_swarm_competition \
  --task strategy_backtest_v2 \
  --models openrouter/google/gemini-3.5-flash-lite,openrouter/deepseek/deepseek-v4.1-flash-1214 \
  --sandbox docker \
  --population 4 --max-population 6 \
  --max-tokens 40000 --max-usd 0.05 \
  --out demo-runs/mixed_live_demo
```

## Built-In Benchmarks

| Task | Description |
|---|---|
| `lru_cache` | `O(1)` LRU cache with `delete()`, `stats()`, and holdout edge cases |
| `interval_scheduler` | Interval merging, max non-overlapping count, and min concurrent rooms |
| `expr_evaluator` | Recursive-descent arithmetic evaluator without `eval` |
| `strategy_backtest` | Point-in-time quantitative trading strategy (`5 bps` fees, hidden bear/whipsaw regimes) |
| `strategy_backtest_v2` | Harder noisy multi-regime trading strategy (`10 bps` fees, continuous Sharpe/drawdown/turnover score) |

> **Disclaimer:** The built-in trading benchmarks use **anonymized synthetic daily price data** for evaluating multi-agent evolution and anti-overfitting mechanics. Results are **not** real trading performance and **not** financial advice.

## Package Layout

- `src/agent_swarm_competition/schemas.py` — Typed Pydantic v2 models (`Agent`, `Genome`, `Lineage`, `EvalResult`, `SwarmConfig`, etc.).
- `src/agent_swarm_competition/constitution.py` — Immutable `Constitution`, `ALLOWED_SKILLS`, and `GenomeValidator`.
- `src/agent_swarm_competition/budget.py` — Atomic pre-call `BudgetLedger`.
- `src/agent_swarm_competition/sandbox.py` — `LocalSubprocessSandbox` and hardened `DockerSandbox` (`--network=none`, `--read-only`, `--cap-drop=ALL`).
- `src/agent_swarm_competition/benchmarks.py` — 5 verifiable benchmarks with visible + hidden holdout tests.
- `src/agent_swarm_competition/judge.py` — `BlindRubricJudge` and `TieredAuditJudge`.
- `src/agent_swarm_competition/selection.py` — Progress-rate killing, islands/migration, novelty, and softmax parent selection.
- `src/agent_swarm_competition/mutation.py` — Single-operator mutations, crossover, adaptive weights, and evolvable mutation prompts.
- `src/agent_swarm_competition/providers.py` — `LiteLLMProvider`, `MultiModelProvider`, and `$0` `MockLLMProvider`.
- `src/agent_swarm_competition/storage.py` — SQLite (`swarm.db`) + append-only `events.jsonl`.
- `src/agent_swarm_competition/reporting.py` — Static Mermaid lineage tree (`lineage.mmd` + `lineage_report.md`).
- `src/agent_swarm_competition/dashboard.py` — Read-only local web dashboard + sandboxed trading timeline API.
- `src/agent_swarm_competition/eval_report.py` — Equal-budget baseline comparison runner.
- `src/agent_swarm_competition/orchestrator.py` — Async `SwarmOrchestrator` tick loop.
- `src/agent_swarm_competition/cli.py` — CLI entry point (`python -m agent_swarm_competition`).

## Sandbox Isolation Notes

- `LocalSubprocessSandbox` enforces a wall-clock timeout, sanitized environment, private temp dir, and POSIX resource limits (`RLIMIT_CPU`, `RLIMIT_AS` where supported by OS, `RLIMIT_FSIZE`, `RLIMIT_CORE=0`). It does **not** isolate network or filesystem access.
- **Network and filesystem isolation require `DockerSandbox`** (`--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, read-only `/work:ro`, CPU/memory/pids limits).
- The dashboard executes saved `solution.py` files for the trading timeline **strictly inside `LocalSubprocessSandbox`**, never in-process.

## License

MIT — see [`LICENSE`](./LICENSE).
