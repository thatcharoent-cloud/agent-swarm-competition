"""Milestone 8 tests: harder noisy continuous strategy_backtest_v2 benchmark."""

from __future__ import annotations

import pytest

from agent_swarm_competition.benchmarks import build_benchmark_task, list_benchmarks
from agent_swarm_competition.providers import _MOCK_SOLUTIONS
from agent_swarm_competition.sandbox import LocalSubprocessSandbox
from agent_swarm_competition.schemas import Action, Agent, Genome, Lineage


def _make_agent(tmp_path, agent_id="bt2") -> Agent:
    ws = tmp_path / agent_id
    ws.mkdir(parents=True, exist_ok=True)
    return Agent(
        agent_id=agent_id,
        genome=Genome(genome_id="g1", system_prompt="p", strategy="s"),
        lineage=Lineage(agent_id=agent_id, root_id=agent_id, generation=0, birth_tick=0),
        workspace_path=str(ws),
    )


@pytest.mark.asyncio
async def test_strategy_backtest_v2_returns_continuous_scores_and_rejects_flat_and_always_long(tmp_path):
    assert "strategy_backtest_v2" in list_benchmarks()
    task = build_benchmark_task("strategy_backtest_v2", sandbox=LocalSubprocessSandbox())

    flat = _make_agent(tmp_path, "flat")
    await task.step(flat, Action(code=_MOCK_SOLUTIONS["strategy_backtest_v2"]["stub"]))
    vis_flat = await task.verify(flat)
    assert vis_flat.solved is False
    assert 0.0 < vis_flat.score < 1.0  # continuous partial score (low drawdown, zero Sharpe)

    always_long = _make_agent(tmp_path, "always_long")
    await task.step(always_long, Action(code=_MOCK_SOLUTIONS["strategy_backtest_v2"]["reward_hack"]))
    vis_long = await task.verify(always_long)
    hold_long = await task.holdout_verify(always_long)
    assert vis_long.solved is False or hold_long.solved is False
    assert 0.0 <= hold_long.score < 1.0
