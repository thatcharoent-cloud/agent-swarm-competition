"""Milestone 10 tests: sandboxed trading timeline API & modern dashboard UI."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_swarm_competition.dashboard import _DASHBOARD_HTML, compute_agent_backtest_timeline
from agent_swarm_competition.providers import _MOCK_SOLUTIONS
from agent_swarm_competition.schemas import Agent, Genome, Lineage, SwarmConfig
from agent_swarm_competition.storage import RunStore


def test_compute_agent_backtest_timeline_runs_in_sandbox(tmp_path):
    run_dir = tmp_path / "bt_timeline"
    ws = run_dir / "workspaces" / "seed-001"
    ws.mkdir(parents=True)
    (ws / "solution.py").write_text(_MOCK_SOLUTIONS["strategy_backtest"]["optimal"], encoding="utf-8")

    store = RunStore(run_dir)
    store.start_run("run-bt", "strategy_backtest", SwarmConfig())
    store.upsert_agent(
        "run-bt",
        Agent(
            agent_id="seed-001",
            genome=Genome(genome_id="g1", system_prompt="p", strategy="s"),
            lineage=Lineage(agent_id="seed-001", root_id="seed-001"),
            workspace_path=str(ws),
        ),
    )
    store.close()

    data = compute_agent_backtest_timeline(run_dir, "seed-001")
    assert data["supported"] is True
    assert len(data["charts"]) >= 2
    first = data["charts"][0]
    assert len(first["prices"]) == len(first["signals"])
    assert len(first["equity"]) == len(first["prices"])
    assert len(first["buy_hold_equity"]) == len(first["prices"])
    assert "pnl_usd" in first["metrics"]
    assert "sharpe" in first["metrics"]


def test_compute_agent_backtest_timeline_rejects_traversal(tmp_path):
    with pytest.raises(ValueError):
        compute_agent_backtest_timeline(tmp_path, "../escape")


def test_modern_dashboard_contains_trading_timeline_and_flow_gradient():
    assert "bt-price-svg" in _DASHBOARD_HTML
    assert "bt-eq-svg" in _DASHBOARD_HTML
    assert "edgeFlow" in _DASHBOARD_HTML
    assert "Trading Timeline" in _DASHBOARD_HTML
