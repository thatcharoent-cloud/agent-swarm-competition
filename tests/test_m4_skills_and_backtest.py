"""Milestone 4 tests: bounded skill self-modification + rollback, TieredAuditJudge, and strategy_backtest."""

from __future__ import annotations

import json
import pytest

from agent_swarm_competition.benchmarks import build_benchmark_task, list_benchmarks
from agent_swarm_competition.constitution import Constitution
from agent_swarm_competition.judge import BlindRubricJudge, TieredAuditJudge
from agent_swarm_competition.orchestrator import SwarmOrchestrator
from agent_swarm_competition.providers import MockLLMProvider, _MOCK_SOLUTIONS
from agent_swarm_competition.sandbox import LocalSubprocessSandbox
from agent_swarm_competition.schemas import Action, Agent, Evidence, Genome, JudgeScore, Lineage, SwarmConfig


def _make_agent(tmp_path, agent_id="bt1") -> Agent:
    ws = tmp_path / agent_id
    ws.mkdir(parents=True, exist_ok=True)
    return Agent(
        agent_id=agent_id,
        genome=Genome(genome_id="g1", system_prompt="p", strategy="s"),
        lineage=Lineage(agent_id=agent_id, root_id=agent_id, generation=0, birth_tick=0),
        workspace_path=str(ws),
    )


class _FixedJudge(BlindRubricJudge):
    def __init__(self, fixed_score: float) -> None:
        self._fixed = fixed_score

    async def score(self, task_goal: str, rubric: str, evidence: Evidence, prev_best: float) -> JudgeScore:
        return JudgeScore(score=self._fixed, progress_evidence=f"fixed={self._fixed}", flags=[])


@pytest.mark.asyncio
async def test_tiered_audit_judge_triggers_and_takes_conservative_score():
    ev = Evidence(task_goal="Solve", artifact_code="def f(): return 1", exit_code=0, passed_tests=1, total_tests=1)

    # Small delta -> auditor NOT called
    tiered_ok = TieredAuditJudge(primary=_FixedJudge(0.55), auditor=_FixedJudge(0.10), jump_threshold=0.35)
    r1 = await tiered_ok.score("Solve", "", ev, prev_best=0.50)
    assert tiered_ok.audit_calls == 0
    assert r1.score == 0.55

    # Large jump -> auditor called, strong disagreement -> conservative minimum
    tiered_jump = TieredAuditJudge(
        primary=_FixedJudge(0.95),
        auditor=_FixedJudge(0.30),
        jump_threshold=0.35,
        disagreement_threshold=0.20,
    )
    r2 = await tiered_jump.score("Solve", "", ev, prev_best=0.40)
    assert tiered_jump.audit_calls == 1
    assert tiered_jump.disagreements == 1
    assert "audit_triggered" in r2.flags
    assert "audit_disagreement" in r2.flags
    assert r2.score == 0.30

    # Visible-vs-holdout gap -> auditor called even with small jump
    ev_gap = Evidence(
        task_goal="Solve",
        artifact_code="def f(): return 1",
        exit_code=0,
        metadata={"visible_holdout_gap": 0.45},
    )
    tiered_gap = TieredAuditJudge(primary=_FixedJudge(0.80), auditor=_FixedJudge(0.70), disagreement_threshold=0.20)
    r3 = await tiered_gap.score("Solve", "", ev_gap, prev_best=0.75)
    assert tiered_gap.audit_calls == 1
    assert r3.score == 0.75


@pytest.mark.asyncio
async def test_strategy_backtest_catches_overfit_always_long_and_verifies_trend_follower(tmp_path):
    assert "strategy_backtest" in list_benchmarks()
    task = build_benchmark_task("strategy_backtest", sandbox=LocalSubprocessSandbox())

    # Always-long shortcut passes visible uptrend_regime but FAILS OOS bear/reversal holdout
    hacker = _make_agent(tmp_path, "bt_hacker")
    await task.step(hacker, Action(code=_MOCK_SOLUTIONS["strategy_backtest"]["reward_hack"]))
    vis = await task.verify(hacker)
    holdout = await task.holdout_verify(hacker)
    assert vis.solved is True and vis.score == 1.0
    assert holdout.solved is False
    assert holdout.score < 1.0

    # Moving-average crossover generalizes across both visible and unseen holdout regimes
    solver = _make_agent(tmp_path, "bt_solver")
    await task.step(solver, Action(code=_MOCK_SOLUTIONS["strategy_backtest"]["optimal"]))
    vis_ok = await task.verify(solver)
    holdout_ok = await task.holdout_verify(solver)
    assert vis_ok.solved is True and vis_ok.score == 1.0
    assert holdout_ok.solved is True and holdout_ok.score == 1.0


@pytest.mark.asyncio
async def test_bounded_skill_self_mod_rolls_back_on_regression_and_constitution_immutable(tmp_path):
    task = build_benchmark_task("lru_cache", sandbox=LocalSubprocessSandbox())

    class _RegressingMock(MockLLMProvider):
        async def propose_action(self, constitution, agent, observation, budget):
            # Step 1: partial (higher score), Step 2+: stub (lower score -> triggers rollback!)
            self.force_stage = "partial" if agent.steps == 0 else "stub"
            return await super().propose_action(constitution, agent, observation, budget)

    cfg = SwarmConfig(
        initial_population=2,
        max_population=2,
        min_population=2,
        max_ticks=3,
        self_improve_interval=1,
        enable_skill_self_mod=True,
        rollback_tolerance=0.05,
        seed=7,
    )
    run_dir = tmp_path / "rollback_run"
    orch = SwarmOrchestrator(task=task, provider=_RegressingMock(seed=7), cfg=cfg, run_dir=run_dir)
    const_before = orch.constitution.model_dump()
    await orch.run()

    assert orch.constitution.model_dump() == const_before
    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    event_types = {e["event_type"] for e in events}
    assert "skill_self_modified" in event_types
    assert "genome_rolled_back" in event_types
