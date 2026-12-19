"""Tests for pre-call BudgetLedger enforcement (tokens, USD, steps, ticks, concurrency)."""

import asyncio

import pytest

from agent_swarm_competition.budget import BudgetExceededError, BudgetLedger
from agent_swarm_competition.schemas import SwarmConfig


@pytest.mark.asyncio
async def test_budget_ledger_blocks_before_overspend():
    cfg = SwarmConfig(max_tokens=500, max_usd=0.10, max_total_steps=3, max_ticks=2, max_concurrency=2)
    ledger = BudgetLedger(cfg)

    # Pre-tick check
    ledger.check_pre_tick(1)
    with pytest.raises(BudgetExceededError) as exc_tick:
        ledger.check_pre_tick(3)
    assert exc_tick.value.reason == "max_ticks"

    # Token cap pre-call check
    await ledger.check_pre_call(estimated_tokens=300, estimated_usd=0.05, consume_step=True)
    await ledger.record_usage(tokens=300, usd=0.05, steps=1)
    with pytest.raises(BudgetExceededError) as exc_tok:
        await ledger.check_pre_call(estimated_tokens=250, estimated_usd=0.01, consume_step=True)
    assert exc_tok.value.reason == "max_tokens"

    # USD cap pre-call check
    with pytest.raises(BudgetExceededError) as exc_usd:
        await ledger.check_pre_call(estimated_tokens=50, estimated_usd=0.06, consume_step=True)
    assert exc_usd.value.reason == "max_usd"

    # Steps cap pre-call check
    await ledger.record_usage(tokens=100, usd=0.02, steps=2)
    with pytest.raises(BudgetExceededError) as exc_step:
        await ledger.check_pre_call(estimated_tokens=10, estimated_usd=0.001, consume_step=True)
    assert exc_step.value.reason == "max_steps"


@pytest.mark.asyncio
async def test_budget_semaphore_bounds_concurrency():
    cfg = SwarmConfig(max_concurrency=2)
    ledger = BudgetLedger(cfg)
    active = 0
    peak = 0

    async def worker():
        nonlocal active, peak
        async with ledger.acquire_slot():
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.03)
            active -= 1

    await asyncio.gather(*(worker() for _ in range(6)))
    assert peak <= 2
