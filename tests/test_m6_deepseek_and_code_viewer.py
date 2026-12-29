"""Milestone 6 tests: DeepSeek reasoning_content extraction, model badges, and dashboard solution viewer."""

from __future__ import annotations

import json
import sys
import types
from types import SimpleNamespace

import pytest

from agent_swarm_competition.budget import BudgetLedger
from agent_swarm_competition.constitution import Constitution
from agent_swarm_competition.dashboard import load_run_state
from agent_swarm_competition.providers import LiteLLMProvider
from agent_swarm_competition.schemas import Agent, Genome, Lineage, SwarmConfig
from agent_swarm_competition.storage import RunStore


@pytest.mark.asyncio
async def test_litellm_extracts_code_from_reasoning_content_when_content_empty(monkeypatch):
    async def fake_acompletion(**kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="length",
                    message=SimpleNamespace(
                        content="",
                        reasoning_content="Thinking...\n```python\ndef generate_signal(prices):\n    return 0.0\n```",
                    ),
                )
            ],
            usage=SimpleNamespace(total_tokens=1500),
        )

    fake_litellm = types.SimpleNamespace(
        acompletion=fake_acompletion,
        completion_cost=lambda completion_response: 0.0002,
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    provider = LiteLLMProvider(model="openrouter/deepseek/deepseek-v4.1-flash-1214")
    budget = BudgetLedger(SwarmConfig(max_tokens=10_000, max_usd=0.5))
    constitution = Constitution(task_name="strategy_backtest", goal_text="Build trading rule.")
    agent = Agent(
        agent_id="seed-003",
        genome=Genome(genome_id="g3", system_prompt="p", strategy="s", hyperparams={"max_tokens_per_step": 4000}),
        lineage=Lineage(agent_id="seed-003", root_id="seed-003"),
    )

    action = await provider.propose_action(constitution, agent, "obs", budget)
    assert "def generate_signal(prices):" in (action.code or "")
    assert "deepseek-v4.1-flash-1214" in action.rationale
    assert not action.is_noop


def test_dashboard_reads_model_badge_and_solution_code_safely(tmp_path):
    run_dir = tmp_path / "m6_run"
    ws = run_dir / "workspaces" / "seed-001"
    ws.mkdir(parents=True)
    (ws / "solution.py").write_text("def generate_signal(prices):\n    return 1.0\n", encoding="utf-8")

    store = RunStore(run_dir)
    store.start_run("run-m6", "strategy_backtest", SwarmConfig())
    ag = Agent(
        agent_id="seed-001",
        genome=Genome(genome_id="g1", system_prompt="p", strategy="s"),
        lineage=Lineage(agent_id="seed-001", root_id="seed-001"),
        workspace_path=str(ws),
    )
    store.upsert_agent("run-m6", ag)
    store.log_event(
        "run-m6",
        1,
        "agent_evaluated",
        "seed-001",
        {"score": 1.0, "model": "openrouter/deepseek/deepseek-v4.1-flash-1214"},
    )
    store.close()

    state = load_run_state(run_dir)
    a = state["agents"][0]
    assert a["model"] == "openrouter/deepseek/deepseek-v4.1-flash-1214"
    assert "return 1.0" in a["solution_code"]
