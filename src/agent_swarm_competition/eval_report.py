"""Equal-budget comparison runner: single-agent vs. best-of-N vs. evolutionary swarm.

Implements the baseline evaluation protocol from research-and-design.md Section 3.7:
all three strategies run on the same task with the exact same max_tokens and max_usd caps,
writing comparison.json and comparison.md.

Usage:
    python -m agent_swarm_competition.eval_report --mock --task lru_cache --out demo-runs/eval_lru
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Optional

from .benchmarks import build_benchmark_task
from .orchestrator import SwarmOrchestrator
from .providers import LiteLLMProvider, MockLLMProvider, MultiModelProvider
from .sandbox import DockerSandbox, LocalSubprocessSandbox
from .schemas import SwarmConfig, SwarmRunSummary


def _row_from_summary(mode: str, s: SwarmRunSummary) -> dict:
    return {
        "mode": mode,
        "run_id": s.run_id,
        "termination_reason": s.termination_reason,
        "ticks": s.ticks_completed,
        "agents_created": s.total_agents_created,
        "kills": s.total_kills,
        "clones": s.total_clones,
        "reward_hacks_caught": s.reward_hacking_caught,
        "holdout_verified": s.holdout_verified,
        "best_visible_score": s.best_visible_score,
        "best_holdout_score": s.best_holdout_score,
        "tokens_used": s.budget.tokens_used,
        "usd_used": s.budget.usd_used,
    }


def _render_markdown(task_name: str, max_tokens: int, max_usd: float, rows: list[dict]) -> str:
    lines = [
        f"# Equal-Budget Evaluation Report — `{task_name}`",
        "",
        f"- **Caps:** `max_tokens={max_tokens}`, `max_usd=${max_usd:.2f}`",
        "",
        "| Mode | Verified | Ticks | Agents | Kills | Clones | Hacks Caught | Best Visible | Holdout | Tokens | USD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        hold = f"{r['best_holdout_score']:.4f}" if r["best_holdout_score"] is not None else "n/a"
        lines.append(
            f"| `{r['mode']}` | {'YES' if r['holdout_verified'] else 'no'} | {r['ticks']} | "
            f"{r['agents_created']} | {r['kills']} | {r['clones']} | {r['reward_hacks_caught']} | "
            f"{r['best_visible_score']:.4f} | {hold} | {r['tokens_used']} | ${r['usd_used']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


async def run_equal_budget_comparison(
    task_name: str,
    out_dir: Path,
    *,
    mock: bool = True,
    model: str = "openrouter/google/gemini-3.5-flash-lite",
    models: Optional[list[str]] = None,
    sandbox_kind: str = "local",
    max_ticks: int = 12,
    max_tokens: int = 200_000,
    max_usd: float = 0.15,
    population: int = 4,
    max_population: int = 6,
    seed: int = 42,
) -> dict:
    """Run single_agent, best_of_n, and evolutionary_swarm under identical budget caps."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    configs: list[tuple[str, SwarmConfig]] = [
        (
            "single_agent",
            SwarmConfig(
                initial_population=1,
                max_population=1,
                min_population=1,
                max_concurrency=1,
                max_clones_per_tick=0,
                max_ticks=max_ticks,
                max_tokens=max_tokens,
                max_usd=max_usd,
                seed=seed,
            ),
        ),
        (
            "best_of_n",
            SwarmConfig(
                initial_population=population,
                max_population=population,
                min_population=population,
                max_clones_per_tick=0,
                stagnation_patience=999,
                max_ticks=max_ticks,
                max_tokens=max_tokens,
                max_usd=max_usd,
                seed=seed,
            ),
        ),
        (
            "evolutionary_swarm",
            SwarmConfig(
                initial_population=population,
                max_population=max(max_population, population),
                min_population=min(2, population),
                max_ticks=max_ticks,
                max_tokens=max_tokens,
                max_usd=max_usd,
                seed=seed,
            ),
        ),
    ]

    rows: list[dict] = []
    for mode, cfg in configs:
        sandbox = DockerSandbox() if sandbox_kind == "docker" else LocalSubprocessSandbox()
        task = build_benchmark_task(task_name, sandbox=sandbox)
        if mock:
            provider = MockLLMProvider(seed=seed)
        elif models:
            provider = MultiModelProvider(models=models)
        else:
            provider = LiteLLMProvider(model=model)
        orch = SwarmOrchestrator(task=task, provider=provider, cfg=cfg, run_dir=out_dir / mode)
        summary = await orch.run()
        rows.append(_row_from_summary(mode, summary))

    payload = {
        "task_name": task_name,
        "max_tokens": max_tokens,
        "max_usd": max_usd,
        "seed": seed,
        "results": rows,
    }
    (out_dir / "comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "comparison.md").write_text(
        _render_markdown(task_name, max_tokens, max_usd, rows),
        encoding="utf-8",
    )
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m agent_swarm_competition.eval_report",
        description="Run equal-budget comparison: single_agent vs best_of_n vs evolutionary_swarm.",
    )
    p.add_argument("--task", default="lru_cache", help="Benchmark task name.")
    p.add_argument("--mock", action="store_true", help="Use deterministic $0 MockLLMProvider.")
    p.add_argument("--model", default="openrouter/google/gemini-3.5-flash-lite", help="LiteLLM model name.")
    p.add_argument("--models", default=None, help="Comma-separated models for heterogeneous swarm.")
    p.add_argument("--sandbox", choices=["local", "docker"], default="local")
    p.add_argument("--ticks", type=int, default=12)
    p.add_argument("--population", type=int, default=4)
    p.add_argument("--max-population", type=int, default=6)
    p.add_argument("--max-tokens", type=int, default=200_000)
    p.add_argument("--max-usd", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="demo-runs/eval_report")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.mock:
        try:
            from dotenv import load_dotenv  # type: ignore

            load_dotenv(override=False)
        except ImportError:
            pass
    model_list = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    payload = asyncio.run(
        run_equal_budget_comparison(
            task_name=args.task,
            out_dir=Path(args.out),
            mock=args.mock,
            model=args.model,
            models=model_list,
            sandbox_kind=args.sandbox,
            max_ticks=args.ticks,
            max_tokens=args.max_tokens,
            max_usd=args.max_usd,
            population=args.population,
            max_population=args.max_population,
            seed=args.seed,
        )
    )
    print(Path(args.out, "comparison.md").read_text(encoding="utf-8"))
    return 0 if payload["results"] else 1


if __name__ == "__main__":
    sys.exit(main())
