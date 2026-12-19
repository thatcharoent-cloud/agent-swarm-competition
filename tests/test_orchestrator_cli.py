"""End-to-end tests for SwarmOrchestrator tick loop, budget stop, reward-hacking catch, and CLI --mock run."""

import json
import subprocess
import sys

import pytest

from agent_swarm_competition.benchmarks import build_benchmark_task
from agent_swarm_competition.orchestrator import SwarmOrchestrator
from agent_swarm_competition.providers import MockLLMProvider
from agent_swarm_competition.sandbox import LocalSubprocessSandbox
from agent_swarm_competition.schemas import SwarmConfig


@pytest.mark.asyncio
async def test_orchestrator_end_to_end_verifies_winner_and_catches_reward_hack(tmp_path):
    sbx = LocalSubprocessSandbox()
    task = build_benchmark_task("lru_cache", sandbox=sbx)
    cfg = SwarmConfig(
        initial_population=4,
        max_population=6,
        max_ticks=12,
        max_tokens=100_000,
        max_usd=5.0,
        seed=42,
    )
    provider = MockLLMProvider(seed=42)
    orch = SwarmOrchestrator(task=task, provider=provider, cfg=cfg, run_dir=tmp_path / "run1")
    summary = await orch.run()

    assert summary.termination_reason == "winner_verified"
    assert summary.winner_id is not None
    assert summary.holdout_verified is True
    assert summary.best_visible_score == 1.0
    assert summary.best_holdout_score == 1.0
    assert summary.total_clones >= 1
    assert (tmp_path / "run1" / "swarm.db").exists()
    assert (tmp_path / "run1" / "events.jsonl").exists()
    assert (tmp_path / "run1" / "lineage_report.md").exists()


@pytest.mark.asyncio
async def test_orchestrator_stops_cleanly_on_tight_token_budget(tmp_path):
    sbx = LocalSubprocessSandbox()
    task = build_benchmark_task("interval_scheduler", sandbox=sbx)
    cfg = SwarmConfig(
        initial_population=4,
        max_population=6,
        max_ticks=20,
        max_tokens=600,  # allows only ~2 calls of 250 tokens before pre-call gate halts
        max_usd=5.0,
        seed=42,
    )
    provider = MockLLMProvider(seed=42, tokens_per_call=250, force_stage="partial")
    orch = SwarmOrchestrator(task=task, provider=provider, cfg=cfg, run_dir=tmp_path / "budget_run")
    summary = await orch.run()

    assert summary.termination_reason == "budget_exhausted"
    assert summary.budget.tokens_used <= cfg.max_tokens


def test_cli_mock_end_to_end_run(tmp_path):
    out_dir = tmp_path / "cli_demo"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "agent_swarm_competition",
            "--mock",
            "--task",
            "expr_evaluator",
            "--ticks",
            "12",
            "--population",
            "4",
            "--max-population",
            "6",
            "--seed",
            "7",
            "--out",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert "SWARM COMPETITION SUMMARY" in proc.stdout
    assert "winner_verified" in proc.stdout
    assert (out_dir / "swarm.db").exists()
    assert (out_dir / "events.jsonl").exists()
    assert (out_dir / "lineage_report.md").exists()
    assert (out_dir / "lineage.mmd").exists()

    events = [json.loads(line) for line in (out_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    event_types = {e["event_type"] for e in events}
    assert "run_started" in event_types
    assert "agent_evaluated" in event_types
    assert "holdout_verified" in event_types
    assert "run_finished" in event_types
