"""Milestone 9 tests: DeepSeek default reasoning effort and equal-budget eval_report."""

from __future__ import annotations

import json
import sys
import types
from types import SimpleNamespace

import pytest

from agent_swarm_competition.budget import BudgetLedger
from agent_swarm_competition.constitution import Constitution
from agent_swarm_competition.eval_report import run_equal_budget_comparison
from agent_swarm_competition.providers import LiteLLMProvider
from agent_swarm_competition.schemas import Agent, Genome, Lineage, SwarmConfig


@pytest.mark.asyncio
async def test_litellm_provider_sets_low_reasoning_effort_for_deepseek(monkeypatch):
    captured: dict = {}

    async def fake_acompletion(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="```python\nx = 1\n```"))],
            usage=SimpleNamespace(total_tokens=100),
        )

    fake_litellm = types.SimpleNamespace(
        acompletion=fake_acompletion,
        completion_cost=lambda completion_response: 0.0001,
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    p_ds = LiteLLMProvider(model="openrouter/deepseek/deepseek-v4.1-flash-1214")
    assert p_ds.reasoning_effort == "low"

    p_gem = LiteLLMProvider(model="openrouter/google/gemini-3.5-flash-lite")
    assert p_gem.reasoning_effort is None

    budget = BudgetLedger(SwarmConfig(max_tokens=10_000, max_usd=0.5))
    c = Constitution(task_name="lru_cache", goal_text="Build LRU cache.")
    a = Agent(agent_id="s3", genome=Genome(genome_id="g3", system_prompt="p", strategy="s"), lineage=Lineage(agent_id="s3", root_id="s3"))
    await p_ds.propose_action(c, a, "obs", budget)
    assert captured["extra_body"] == {"reasoning": {"effort": "low"}}


@pytest.mark.asyncio
async def test_equal_budget_eval_report_writes_json_and_markdown(tmp_path):
    out = tmp_path / "eval_lru"
    payload = await run_equal_budget_comparison(
        task_name="lru_cache",
        out_dir=out,
        mock=True,
        max_ticks=8,
        max_tokens=50_000,
        max_usd=0.10,
        seed=42,
    )
    assert [r["mode"] for r in payload["results"]] == [
        "single_agent",
        "best_of_n",
        "evolutionary_swarm",
    ]
    assert (out / "comparison.json").is_file()
    assert (out / "comparison.md").is_file()
    parsed = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert parsed["max_usd"] == 0.10
