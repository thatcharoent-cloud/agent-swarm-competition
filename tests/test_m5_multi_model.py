"""Tests for MultiModelProvider heterogeneous swarms."""

from __future__ import annotations

import pytest

from agent_swarm_competition.budget import BudgetLedger
from agent_swarm_competition.constitution import Constitution
from agent_swarm_competition.providers import MultiModelProvider
from agent_swarm_competition.schemas import Action, Agent, Genome, Lineage, SwarmConfig


def _agent(agent_id: str, model: str | None = None) -> Agent:
    hp = {"temperature": 0.5, "max_tokens_per_step": 1000}
    if model:
        hp["model"] = model
    return Agent(
        agent_id=agent_id,
        genome=Genome(genome_id=f"g-{agent_id}", system_prompt="p", strategy="s", hyperparams=hp),
        lineage=Lineage(agent_id=agent_id, root_id=agent_id, generation=0, birth_tick=0),
    )


def test_multi_model_provider_requires_models_and_assigns_deterministically():
    with pytest.raises(ValueError):
        MultiModelProvider([])

    models = [
        "openrouter/google/gemini-3.5-flash-lite",
        "openrouter/deepseek/deepseek-v4.1-flash-1214",
    ]
    mp = MultiModelProvider(models)
    assigned = {mp.model_for_agent(_agent(f"seed-{i:03d}")) for i in range(1, 12)}
    assert assigned == set(models)
    # Explicit genome model override respected when in pool.
    assert mp.model_for_agent(_agent("custom-1", model=models[1])) == models[1]


@pytest.mark.asyncio
async def test_multi_model_provider_routes_and_labels_action(monkeypatch):
    calls: list[str] = []
    models = ["openrouter/google/gemini-3.5-flash-lite", "openrouter/deepseek/deepseek-v4.1-flash-1214"]
    mp = MultiModelProvider(models)

    for m in models:
        sub = mp._providers[m]

        async def _fake_propose(constitution, agent, observation, budget, _m=m):
            calls.append(_m)
            return Action(code="x = 1", rationale="LiteLLM proposal", tokens_used=100, usd_cost=0.0001)

        monkeypatch.setattr(sub, "propose_action", _fake_propose)

    budget = BudgetLedger(SwarmConfig(max_tokens=10_000, max_usd=0.5))
    c = Constitution(task_name="lru_cache", goal_text="Build LRU cache.")
    a1 = _agent("a1", model=models[0])
    a2 = _agent("a2", model=models[1])

    r1 = await mp.propose_action(c, a1, "obs", budget)
    r2 = await mp.propose_action(c, a2, "obs", budget)
    assert calls == models
    assert "gemini-3.5-flash-lite" in r1.rationale
    assert "deepseek-v4.1-flash-1214" in r2.rationale
