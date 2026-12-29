"""Async SwarmOrchestrator implementing the full evolutionary tick loop."""

from __future__ import annotations

import asyncio
import random
import shutil
import uuid
from pathlib import Path
from typing import Optional

from .benchmarks import Task
from .budget import BudgetExceededError, BudgetLedger
from .constitution import ALLOWED_SKILLS, Constitution, GenomeValidator
from .judge import BlindRubricJudge, Judge
from .mutation import MutationEngine
from .providers import LLMProvider
from .reporting import write_lineage_report
from .schemas import (
    Action,
    Agent,
    EvalResult,
    Evidence,
    Genome,
    Lineage,
    Observation,
    ScorePoint,
    SkillRef,
    SwarmConfig,
    SwarmRunSummary,
    TerminationReason,
)
from .selection import SelectionPolicy, compute_diversity, select_migrants
from .storage import RunStore

_SEED_STRATEGIES = [
    ("Direct iterative implementation", "Implement a straightforward baseline first, then fix failing edge cases."),
    ("Invariant-first design", "Design explicit data-structure invariants and validate preconditions before coding."),
    ("Test-driven edge-case focus", "Enumerate boundary conditions (empty, negative, duplicates, invalid) and code defensively."),
    ("Complexity-optimal decomposition", "Decompose into clean helper stages with optimal O(1)/O(n log n) complexity."),
]


class SwarmOrchestrator:
    """Runs the tick-based evolutionary competition loop:
    Act -> Observe -> Self-Improve / Memory Update -> Score -> Kill -> Clone & Mutate -> Terminate.
    """

    def __init__(
        self,
        task: Task,
        provider: LLMProvider,
        cfg: Optional[SwarmConfig] = None,
        run_dir: Optional[Path] = None,
        judge: Optional[Judge] = None,
        policy: Optional[SelectionPolicy] = None,
        run_id: Optional[str] = None,
    ) -> None:
        self.task = task
        self.provider = provider
        self.cfg = cfg or SwarmConfig()
        self.run_id = run_id or f"run-{uuid.uuid4().hex[:8]}"
        self.run_dir = Path(run_dir) if run_dir else Path("runs") / self.run_id
        self.workspaces_dir = self.run_dir / "workspaces"
        self.workspaces_dir.mkdir(parents=True, exist_ok=True)

        self.constitution = Constitution(task_name=task.name, goal_text=task.goal_text)
        self.validator = GenomeValidator(self.constitution)
        self.mutation_engine = MutationEngine(self.validator)
        self.policy = policy or SelectionPolicy()
        self.judge = judge or BlindRubricJudge()
        self.budget = BudgetLedger(self.cfg)
        self.store = RunStore(self.run_dir)
        self.rng = random.Random(self.cfg.seed)

        self.agents: list[Agent] = []
        self._agent_seq = 0
        self.total_kills = 0
        self.total_clones = 0
        self.reward_hacking_caught = 0

    def _next_agent_id(self, prefix: str = "agent") -> str:
        self._agent_seq += 1
        return f"{prefix}-{self._agent_seq:03d}"

    def _spawn_seed_population(self) -> None:
        allowed_names = sorted(ALLOWED_SKILLS.keys())
        for i in range(self.cfg.initial_population):
            agent_id = self._next_agent_id("seed")
            title, strat = _SEED_STRATEGIES[i % len(_SEED_STRATEGIES)]
            skill_name = allowed_names[i % len(allowed_names)]
            genome = Genome(
                genome_id=f"gen-{uuid.uuid4().hex[:8]}",
                version=1,
                system_prompt=f"You are a competitive software engineer using: {title}.",
                strategy=strat,
                skills=[
                    SkillRef(
                        name=skill_name,
                        params=dict(ALLOWED_SKILLS[skill_name]["default_params"]),
                        enabled=True,
                    )
                ],
                memory_summary="",
                hyperparams={"temperature": round(0.3 + 0.15 * (i % 4), 2), "max_tokens_per_step": 4000},
            )
            self.validator.assert_valid(genome)
            ws = self.workspaces_dir / agent_id
            ws.mkdir(parents=True, exist_ok=True)
            agent = Agent(
                agent_id=agent_id,
                genome=genome,
                lineage=Lineage(
                    agent_id=agent_id,
                    parent_id=None,
                    root_id=agent_id,
                    generation=0,
                    island_id=i % self.cfg.num_islands,
                    birth_tick=0,
                ),
                workspace_path=str(ws),
            )
            obs = self.task.reset(agent)
            agent.last_observation = obs.stdout
            self.agents.append(agent)
            self.store.upsert_agent(self.run_id, agent)
            self.store.log_event(
                self.run_id,
                0,
                "agent_spawned",
                agent.agent_id,
                {"root_id": agent.lineage.root_id, "generation": 0, "strategy": strat},
            )

    def _retire_step_capped(self, tick: int) -> list[Agent]:
        """Retire alive agents whose step count reached cfg.max_steps_per_agent."""
        retired: list[Agent] = []
        for ag in self.agents:
            if ag.status != "alive" or ag.holdout_passed:
                continue
            if ag.steps >= self.cfg.max_steps_per_agent:
                ag.status = "dead"
                ag.lineage.death_tick = tick
                ag.lineage.death_reason = "max_steps_exceeded"
                self.total_kills += 1
                retired.append(ag)
                self.store.upsert_agent(self.run_id, ag)
                self.store.log_event(
                    self.run_id,
                    tick,
                    "agent_killed",
                    ag.agent_id,
                    {
                        "reason": "max_steps_exceeded",
                        "steps": ag.steps,
                        "max_steps_per_agent": self.cfg.max_steps_per_agent,
                        "best_score": ag.best_score,
                    },
                )
        return retired

    def _clone_agent(
        self,
        parent: Agent,
        tick: int,
        forced_operator: Optional[str] = None,
        from_archive: bool = False,
        secondary_parent: Optional[Agent] = None,
        target_island: Optional[int] = None,
        diversity_ratio: float = 1.0,
    ) -> Agent:
        clone_id = self._next_agent_id("clone")
        if secondary_parent is not None and forced_operator == "crossover":
            mutated_genome, diff = self.mutation_engine.crossover(
                parent.genome,
                secondary_parent.genome,
                secondary_parent.agent_id,
                self.rng,
                enable_evolvable_mutation_prompt=self.cfg.enable_evolvable_mutation_prompt,
            )
        else:
            mutated_genome, diff = self.mutation_engine.mutate(
                parent.genome,
                self.rng,
                operator=forced_operator,  # type: ignore[arg-type]
                diversity_ratio=diversity_ratio,
                diversity_floor=self.cfg.diversity_floor,
                enable_evolvable_mutation_prompt=self.cfg.enable_evolvable_mutation_prompt,
            )
        ws = self.workspaces_dir / clone_id
        ws.mkdir(parents=True, exist_ok=True)

        # Copy-on-write artifact inheritance into clone's isolated workspace
        inherited_artifacts: list[str] = []
        parent_ws = Path(parent.workspace_path)
        if parent_ws.exists():
            for src in parent_ws.iterdir():
                if src.is_file():
                    dst = ws / src.name
                    shutil.copy2(src, dst)
                    inherited_artifacts.append(str(dst))

        clone = Agent(
            agent_id=clone_id,
            genome=mutated_genome,
            lineage=Lineage(
                agent_id=clone_id,
                parent_id=parent.agent_id,
                root_id=parent.lineage.root_id,
                generation=parent.lineage.generation + 1,
                island_id=target_island if target_island is not None else parent.lineage.island_id,
                mutation_diff=diff,
                birth_tick=tick,
            ),
            best_score=parent.best_score,
            baseline_score=parent.best_score,
            workspace_path=str(ws),
            artifacts=inherited_artifacts,
            last_observation=f"Cloned from {parent.agent_id} (baseline={parent.best_score:.2f}).",
        )
        self.agents.append(clone)
        self.total_clones += 1
        self.store.upsert_agent(self.run_id, clone)
        self.store.log_event(
            self.run_id,
            tick,
            "agent_cloned",
            clone.agent_id,
            {
                "parent_id": parent.agent_id,
                "secondary_parent_id": secondary_parent.agent_id if secondary_parent else None,
                "root_id": clone.lineage.root_id,
                "generation": clone.lineage.generation,
                "island_id": clone.lineage.island_id,
                "from_archive": from_archive,
                "operator": diff.operator,
                "description": diff.description,
            },
        )
        return clone

    async def _act_one(self, agent: Agent) -> tuple[Agent, Optional[Action], Optional[Exception]]:
        try:
            action = await self.provider.propose_action(
                self.constitution, agent, agent.last_observation, self.budget
            )
            return agent, action, None
        except BudgetExceededError as exc:
            return agent, None, exc
        except Exception as exc:
            return agent, Action(error=f"{type(exc).__name__}: {exc}"), None

    async def _score_agent(self, agent: Agent, obs: Observation, tick: int) -> tuple[float, EvalResult]:
        if self.task.has_objective_verifier():
            ev = await self.task.verify(agent)
            if ev.violations:
                agent.violation = True
                agent.violation_reasons.extend(ev.violations)
                score = 0.0
                source = "verifier"
            else:
                score = ev.score
                source = "verifier"
        else:
            ev = EvalResult(score=0.0, solved=False, evidence=obs.stdout or obs.stderr)
            artifact_code = ""
            if obs.artifact_path and Path(obs.artifact_path).exists():
                artifact_code = Path(obs.artifact_path).read_text(encoding="utf-8")
            blind_ev = Evidence(
                task_goal=self.task.goal_text,
                artifact_code=artifact_code,
                stdout=obs.stdout,
                stderr=obs.stderr,
                exit_code=obs.exit_code,
            )
            jscore = await self.judge.score(
                self.task.goal_text, self.task.rubric, blind_ev, agent.best_score
            )
            score = jscore.score
            ev.score = score
            ev.evidence = jscore.progress_evidence
            source = "judge"

        agent.best_score = max(agent.best_score, score)
        pt = ScorePoint(
            tick=tick,
            step=agent.steps,
            score=score,
            best_so_far=agent.best_score,
            source=source,  # type: ignore[arg-type]
            evidence_hash=ev.evidence_hash,
        )
        agent.score_history.append(pt)
        self.store.record_score(self.run_id, agent.agent_id, pt)
        return score, ev

    async def run(self) -> SwarmRunSummary:
        self.store.start_run(self.run_id, self.task.name, self.cfg)
        self._spawn_seed_population()

        termination_reason: TerminationReason = "max_ticks_reached"
        winner: Optional[Agent] = None
        tick = 0

        try:
            while True:
                next_tick = tick + 1
                try:
                    self.budget.check_pre_tick(next_tick)
                except BudgetExceededError as exc:
                    if exc.reason == "max_ticks":
                        termination_reason = "max_ticks_reached"
                    elif exc.reason == "wall_clock_timeout":
                        termination_reason = "wall_clock_timeout"
                    else:
                        termination_reason = "budget_exhausted"
                    break

                alive = [a for a in self.agents if a.status == "alive"]
                if not alive:
                    termination_reason = "population_extinct"
                    break

                tick = next_tick
                self.budget.record_tick(tick)
                self.store.log_event(self.run_id, tick, "tick_started", None, {"alive_count": len(alive)})

                # Per-agent step cap: retire agents that already used max_steps_per_agent
                # BEFORE acting so they never execute an extra step.
                self._retire_step_capped(tick)


                # 1. ACT (parallel, bounded by max_concurrency inside BudgetLedger)
                act_results = await asyncio.gather(*(self._act_one(a) for a in alive))
                budget_hit: Optional[BudgetExceededError] = None
                actions_map: dict[str, Action] = {}
                for ag, act, err in act_results:
                    if isinstance(err, BudgetExceededError):
                        budget_hit = err
                        continue
                    if act is not None:
                        actions_map[ag.agent_id] = act
                        ag.steps += 1
                        ag.tokens_used += act.tokens_used
                        ag.usd_used += act.usd_cost

                if budget_hit is not None and not actions_map:
                    termination_reason = (
                        "wall_clock_timeout"
                        if budget_hit.reason == "wall_clock_timeout"
                        else "budget_exhausted"
                    )
                    break

                # 2. OBSERVE + 3. SELF-IMPROVE / MEMORY + 4. SCORE
                candidate_winners: list[tuple[Agent, EvalResult]] = []
                for ag in alive:
                    act = actions_map.get(ag.agent_id)
                    if act is None:
                        continue

                    obs = await self.task.step(ag, act)
                    if obs.is_noop:
                        ag.consecutive_noops += 1
                    else:
                        ag.consecutive_noops = 0

                    if not obs.success and not obs.is_noop:
                        ag.consecutive_errors += 1
                    else:
                        ag.consecutive_errors = 0

                    score, ev = await self._score_agent(ag, obs, tick)
                    ag.last_observation = f"{obs.stdout or obs.stderr}\n{ev.evidence}".strip()

                    self.store.log_event(
                        self.run_id,
                        tick,
                        "agent_evaluated",
                        ag.agent_id,
                        {
                            "step": ag.steps,
                            "score": score,
                            "best_score": ag.best_score,
                            "solved_visible": ev.solved,
                            "violations": ev.violations,
                            "evidence": ev.evidence,
                            "model": (
                                self.provider.model_for_agent(ag)
                                if hasattr(self.provider, "model_for_agent")
                                else getattr(self.provider, "model", "mock")
                            ),
                            "rationale": act.rationale,
                        },
                    )

                    # 3b. AUTOMATIC REGRESSION ROLLBACK for bounded self-modifying skills (Milestone 4)
                    if ag.previous_genome is not None and ag.previous_genome_score is not None:
                        if score < ag.previous_genome_score - self.cfg.rollback_tolerance:
                            rolled_from_id = ag.genome.genome_id
                            ag.genome = ag.previous_genome
                            prev_sc = ag.previous_genome_score
                            ag.previous_genome = None
                            ag.previous_genome_score = None
                            self.store.log_event(
                                self.run_id,
                                tick,
                                "genome_rolled_back",
                                ag.agent_id,
                                {
                                    "rolled_from_genome_id": rolled_from_id,
                                    "restored_genome_id": ag.genome.genome_id,
                                    "prev_score": prev_sc,
                                    "regressed_score": score,
                                    "tolerance": self.cfg.rollback_tolerance,
                                },
                            )
                        else:
                            # Edit held up without regression — commit by clearing rollback snapshot.
                            ag.previous_genome = None
                            ag.previous_genome_score = None

                    # 3. SELF-IMPROVE / MEMORY UPDATE (every K_si steps, budget permitting)
                    if ag.steps > 0 and (ag.steps % self.cfg.self_improve_interval == 0):
                        try:
                            new_mem = await self.provider.summarize_memory(
                                self.constitution, ag, ev.evidence, self.budget
                            )
                            candidate_genome = ag.genome.model_copy(
                                update={"memory_summary": new_mem, "version": ag.genome.version + 1}
                            )
                            if not self.validator.validate(candidate_genome):
                                ag.genome = candidate_genome
                                self.store.log_event(
                                    self.run_id,
                                    tick,
                                    "memory_updated",
                                    ag.agent_id,
                                    {"step": ag.steps, "memory_len": len(new_mem)},
                                )
                        except BudgetExceededError:
                            pass
                        except Exception as exc:
                            self.store.log_event(
                                self.run_id,
                                tick,
                                "memory_update_failed",
                                ag.agent_id,
                                {"step": ag.steps, "error": f"{type(exc).__name__}: {exc}"[:240]},
                            )

                        # Optional bounded self-modifying skill edit (diff-validated, rollback-protected).
                        if self.cfg.enable_skill_self_mod and not ag.violation:
                            prior = ag.genome
                            candidate_skill_genome, skill_diff = self.mutation_engine.mutate(
                                prior,
                                self.rng,
                                operator="skill_toggle",
                            )
                            if not self.validator.validate(candidate_skill_genome) and skill_diff.operator == "skill_toggle":
                                ag.previous_genome = prior
                                ag.previous_genome_score = score
                                ag.genome = candidate_skill_genome
                                self.store.log_event(
                                    self.run_id,
                                    tick,
                                    "skill_self_modified",
                                    ag.agent_id,
                                    {
                                        "before_hash": skill_diff.before_hash,
                                        "after_hash": skill_diff.after_hash,
                                        "description": skill_diff.description,
                                        "patch": skill_diff.patch,
                                    },
                                )

                    # Holdout verification when visible tests pass (catches reward hacking!)
                    if ev.solved and not ag.violation:
                        holdout = await self.task.holdout_verify(ag)
                        ag.holdout_score = holdout.score
                        ag.holdout_passed = holdout.solved and not holdout.violations
                        if holdout.violations:
                            ag.violation = True
                            ag.violation_reasons.extend(holdout.violations)

                        self.store.log_event(
                            self.run_id,
                            tick,
                            "holdout_verified",
                            ag.agent_id,
                            {
                                "holdout_score": holdout.score,
                                "holdout_passed": ag.holdout_passed,
                                "evidence": holdout.evidence,
                            },
                        )

                        if ag.holdout_passed:
                            candidate_winners.append((ag, holdout))
                        else:
                            # Caught reward hacking / overfitting to visible tests
                            self.reward_hacking_caught += 1
                            ag.last_observation += (
                                f"\nHOLDOUT FAILED ({holdout.score:.2f}): {holdout.evidence}. "
                                "Fix generalization bugs; do not overfit visible tests."
                            )
                            self.store.log_event(
                                self.run_id,
                                tick,
                                "reward_hacking_caught",
                                ag.agent_id,
                                {"visible_score": ev.score, "holdout_score": holdout.score},
                            )

                    self.store.upsert_agent(self.run_id, ag)

                # Winner check (first tick to pass verifier + holdout wins; tiebreak by holdout score, fewer steps)
                if candidate_winners:
                    candidate_winners.sort(key=lambda item: (-item[1].score, item[0].steps))
                    winner = candidate_winners[0][0]
                    winner.status = "winner"
                    self.store.upsert_agent(self.run_id, winner)
                    self.store.record_budget(self.run_id, tick, self.budget.snapshot())
                    termination_reason = "winner_verified"
                    break

                # If budget was hit mid-tick, terminate cleanly after scoring completed actions
                if budget_hit is not None:
                    self.store.record_budget(self.run_id, tick, self.budget.snapshot())
                    termination_reason = (
                        "wall_clock_timeout"
                        if budget_hit.reason == "wall_clock_timeout"
                        else "budget_exhausted"
                    )
                    break

                # 5. PROGRESS-RATE KILL CHECK
                util = self.budget.utilization_ratio()
                kills = self.policy.kill_candidates(
                    self.agents, tick=tick, cfg=self.cfg, budget_utilization=util
                )
                for victim, reason in kills:
                    victim.status = "dead"
                    victim.lineage.death_tick = tick
                    victim.lineage.death_reason = reason
                    self.total_kills += 1
                    self.store.upsert_agent(self.run_id, victim)
                    self.store.log_event(
                        self.run_id,
                        tick,
                        "agent_killed",
                        victim.agent_id,
                        {
                            "reason": reason,
                            "steps": victim.steps,
                            "best_score": victim.best_score,
                            "stagnation_windows": victim.stagnation_windows,
                        },
                    )

                # Per-agent step cap after this tick's step (no extra step will run).
                self._retire_step_capped(tick)

                # 6. CLONE & MUTATE into free slots (with adaptive diversity + crossover + islands)
                alive_after_kills = [a for a in self.agents if a.status == "alive"]
                sigs = {a.agent_id: self.task.behavior_signature(a) for a in self.agents}
                div_ratio = compute_diversity(alive_after_kills, sigs, k=self.cfg.novelty_k)
                free_slots = max(0, self.cfg.max_population - len(alive_after_kills))
                if free_slots > 0:
                    archive = sorted(
                        [a for a in self.agents if not a.violation],
                        key=lambda a: (-a.best_score, a.steps),
                    )[: max(4, self.cfg.max_population)]
                    plan = self.policy.clone_plan(
                        alive=alive_after_kills,
                        archive=archive,
                        signatures=sigs,
                        free_slots=free_slots,
                        cfg=self.cfg,
                        rng=self.rng,
                    )
                    for spec in plan:
                        self._clone_agent(
                            parent=spec.parent,
                            tick=tick,
                            forced_operator=spec.forced_operator,
                            from_archive=spec.from_archive,
                            secondary_parent=spec.secondary_parent,
                            target_island=spec.target_island,
                            diversity_ratio=div_ratio,
                        )

                # Periodic island ring migration (v0.2 diversity)
                if (
                    self.cfg.num_islands > 1
                    and self.cfg.migration_interval > 0
                    and tick % self.cfg.migration_interval == 0
                ):
                    alive_now = [a for a in self.agents if a.status == "alive"]
                    for migrant, from_isl, to_isl in select_migrants(alive_now, self.cfg.num_islands):
                        migrant.lineage.island_id = to_isl
                        self.store.upsert_agent(self.run_id, migrant)
                        self.store.log_event(
                            self.run_id,
                            tick,
                            "agent_migrated",
                            migrant.agent_id,
                            {"from_island": from_isl, "to_island": to_isl, "best_score": migrant.best_score},
                        )

                self.store.record_budget(self.run_id, tick, self.budget.snapshot())

            # Select best agent overall
            best_agent = winner or max(
                self.agents,
                key=lambda a: (
                    1 if a.holdout_passed else 0,
                    a.holdout_score if a.holdout_score is not None else -1.0,
                    a.best_score,
                    -a.steps,
                ),
            )

            snap = self.budget.snapshot()
            alive_end = sum(1 for a in self.agents if a.status in ("alive", "winner"))
            dead_end = sum(1 for a in self.agents if a.status == "dead")

            summary = SwarmRunSummary(
                run_id=self.run_id,
                task_name=self.task.name,
                termination_reason=termination_reason,
                ticks_completed=tick,
                total_agents_created=len(self.agents),
                alive_at_end=alive_end,
                dead_at_end=dead_end,
                winner_id=winner.agent_id if winner else None,
                best_agent_id=best_agent.agent_id,
                best_visible_score=best_agent.best_score,
                best_holdout_score=best_agent.holdout_score,
                holdout_verified=best_agent.holdout_passed,
                reward_hacking_caught=self.reward_hacking_caught,
                total_kills=self.total_kills,
                total_clones=self.total_clones,
                budget=snap,
                artifacts_dir=str(self.run_dir),
                sqlite_path=str(self.store.sqlite_path),
                jsonl_path=str(self.store.jsonl_path),
            )

            _, mmd_path = write_lineage_report(self.run_dir, self.agents, summary)
            summary.mermaid_path = str(mmd_path)  # lineage.mmd (lineage_report.md is generated alongside)
            self.store.finish_run(summary)
            return summary
        finally:
            self.store.close()
