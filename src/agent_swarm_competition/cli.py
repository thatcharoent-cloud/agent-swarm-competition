"""CLI entry point for agent-swarm-competition."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Optional

from .benchmarks import build_benchmark_task, list_benchmarks
from .orchestrator import SwarmOrchestrator
from .providers import LiteLLMProvider, MockLLMProvider, MultiModelProvider
from .sandbox import DockerSandbox, LocalSubprocessSandbox
from .schemas import SwarmConfig


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m agent_swarm_competition",
        description="Run an evolutionary multi-agent swarm coding competition.",
    )
    p.add_argument("--list-tasks", action="store_true", help="List available coding benchmark tasks and exit.")
    p.add_argument("--task", default="lru_cache", help="Benchmark task name (default: lru_cache).")
    p.add_argument("--mock", action="store_true", help="Use deterministic $0 MockLLMProvider (recommended for demos/tests).")
    p.add_argument("--model", default="gpt-4o-mini", help="LiteLLM model name when not using --mock.")
    p.add_argument(
        "--models",
        default=None,
        help="Comma-separated list of LiteLLM models for a heterogeneous multi-model swarm (overrides --model).",
    )
    p.add_argument("--sandbox", choices=["local", "docker"], default="local", help="Execution sandbox backend.")
    p.add_argument("--out", default=None, help="Output directory for SQLite DB, JSONL log, and Mermaid lineage report.")
    p.add_argument("--ticks", type=int, default=15, help="Max ticks (default: 15).")
    p.add_argument("--population", type=int, default=4, help="Initial population N0 (default: 4).")
    p.add_argument("--max-population", type=int, default=8, help="Max population N_max (default: 8).")
    p.add_argument("--baseline", action="store_true", help="Run a single-agent baseline (N0=N_max=N_min=1, no cloning).")
    p.add_argument("--timeout", type=float, default=60.0, help="Per-LLM-call timeout in seconds (default: 60).")
    p.add_argument("--retries", type=int, default=2, help="Per-LLM-call retry count (default: 2).")
    p.add_argument("--max-tokens", type=int, default=200_000, help="Global max token budget.")
    p.add_argument("--max-usd", type=float, default=5.0, help="Global max USD budget.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    return p


def _print_summary(summary) -> None:
    print("=" * 72)
    print(f"SWARM COMPETITION SUMMARY  |  run_id={summary.run_id}")
    print("=" * 72)
    print(f"  Task                 : {summary.task_name}")
    print(f"  Termination          : {summary.termination_reason}")
    print(f"  Ticks Completed      : {summary.ticks_completed}")
    print(f"  Agents Created       : {summary.total_agents_created} (alive={summary.alive_at_end}, dead={summary.dead_at_end})")
    print(f"  Kills / Clones       : {summary.total_kills} kills / {summary.total_clones} clones")
    print(f"  Reward Hacks Caught  : {summary.reward_hacking_caught}")
    print(f"  Winner               : {summary.winner_id or 'none'} (holdout_verified={summary.holdout_verified})")
    print(f"  Best Agent           : {summary.best_agent_id} (visible={summary.best_visible_score:.4f}, holdout={summary.best_holdout_score})")
    print(
        f"  Budget Used          : tokens={summary.budget.tokens_used}/{summary.budget.max_tokens}, "
        f"usd=${summary.budget.usd_used:.4f}/${summary.budget.max_usd:.2f}, "
        f"steps={summary.budget.steps_used}/{summary.budget.max_steps}"
    )
    print("-" * 72)
    print(f"  SQLite DB            : {summary.sqlite_path}")
    print(f"  JSONL Event Log      : {summary.jsonl_path}")
    print(f"  Mermaid Report       : {summary.mermaid_path}")
    print("=" * 72)


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_tasks:
        print("Available coding benchmark tasks:")
        for name in list_benchmarks():
            print(f"  - {name}")
        return 0

    sandbox = DockerSandbox() if args.sandbox == "docker" else LocalSubprocessSandbox()
    task = build_benchmark_task(args.task, sandbox=sandbox)

    if args.baseline:
        cfg = SwarmConfig(
            initial_population=1,
            max_population=1,
            min_population=1,
            max_concurrency=1,
            max_clones_per_tick=0,
            max_ticks=args.ticks,
            max_tokens=args.max_tokens,
            max_usd=args.max_usd,
            seed=args.seed,
        )
    else:
        max_pop = max(args.max_population, args.population)
        cfg = SwarmConfig(
            initial_population=args.population,
            max_population=max_pop,
            min_population=min(2, max_pop),
            max_ticks=args.ticks,
            max_tokens=args.max_tokens,
            max_usd=args.max_usd,
            seed=args.seed,
        )

    if not args.mock:
        try:
            from dotenv import load_dotenv  # type: ignore

            load_dotenv(override=False)
        except ImportError:
            pass

    if args.mock:
        provider = MockLLMProvider(seed=args.seed)
    elif args.models:
        model_list = [m.strip() for m in args.models.split(",") if m.strip()]
        provider = MultiModelProvider(
            models=model_list,
            timeout_sec=args.timeout,
            num_retries=args.retries,
        )
    else:
        provider = LiteLLMProvider(
            model=args.model,
            timeout_sec=args.timeout,
            num_retries=args.retries,
        )
    run_dir = Path(args.out) if args.out else Path("demo-runs") / f"{args.task}_seed{args.seed}"

    orchestrator = SwarmOrchestrator(
        task=task,
        provider=provider,
        cfg=cfg,
        run_dir=run_dir,
    )
    summary = asyncio.run(orchestrator.run())
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
