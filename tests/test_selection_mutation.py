"""Tests for progress-rate killing, grace, 80% tightening, N_min floor, cloning, lineage cap, archive fallback, and mutation."""

import random

from agent_swarm_competition.constitution import ALLOWED_SKILLS, Constitution, GenomeValidator
from agent_swarm_competition.mutation import MutationEngine
from agent_swarm_competition.schemas import Agent, Genome, Lineage, ScorePoint, SkillRef, SwarmConfig
from agent_swarm_competition.selection import SelectionPolicy


def _mk_agent(
    agent_id: str,
    root_id: str | None = None,
    steps: int = 0,
    scores: list[float] | None = None,
    status: str = "alive",
    consecutive_errors: int = 0,
    consecutive_noops: int = 0,
    violation: bool = False,
    holdout_passed: bool = False,
) -> Agent:
    rid = root_id or agent_id
    history = []
    best = 0.0
    if scores:
        for idx, s in enumerate(scores, start=1):
            best = max(best, s)
            history.append(
                ScorePoint(
                    tick=idx,
                    step=idx,
                    score=s,
                    best_so_far=best,
                    source="verifier",
                    evidence_hash=f"h{idx}",
                )
            )
        steps = max(steps, len(scores))
    return Agent(
        agent_id=agent_id,
        genome=Genome(
            genome_id=f"gen-{agent_id}",
            system_prompt="Solve cleanly.",
            strategy="Baseline strategy.",
            skills=[SkillRef(name=next(iter(ALLOWED_SKILLS)), enabled=True)],
            memory_summary="Line 1\nLine 2\nLine 3",
        ),
        lineage=Lineage(agent_id=agent_id, root_id=rid, generation=0, birth_tick=0),
        status=status,  # type: ignore[arg-type]
        steps=steps,
        score_history=history,
        best_score=best,
        consecutive_errors=consecutive_errors,
        consecutive_noops=consecutive_noops,
        violation=violation,
        holdout_passed=holdout_passed,
    )


def test_newborn_grace_protects_from_stagnation_but_not_hard_kills():
    cfg = SwarmConfig(progress_window=4, newborn_grace=4, stagnation_patience=2, min_population=1)
    policy = SelectionPolicy()

    newborn = _mk_agent("a1", scores=[0.1, 0.1, 0.1])  # age 3 < G=4
    assert policy.evaluate_kill_reason(newborn, cfg) is None

    # Hard kills still apply during grace
    err_agent = _mk_agent("a2", scores=[0.1, 0.1], consecutive_errors=3)
    assert policy.evaluate_kill_reason(err_agent, cfg) == "error_limit"

    noop_agent = _mk_agent("a3", scores=[0.1], consecutive_noops=3)
    assert policy.evaluate_kill_reason(noop_agent, cfg) == "stall_timeout"

    viol_agent = _mk_agent("a4", scores=[0.1], violation=True)
    assert policy.evaluate_kill_reason(viol_agent, cfg) == "violation"


def test_stagnation_patience_p2_and_budget_80pct_tightening_p1():
    cfg = SwarmConfig(progress_window=4, min_improvement=0.02, newborn_grace=4, stagnation_patience=2)
    policy = SelectionPolicy()

    # After 1 stagnant window (steps 1..4 flat at 0.2 -> wait: baseline=0.0 so step 4 delta=0.2 >= 0.02)
    # Build an agent that improved at step 1 to 0.2, then stayed flat through step 8 and step 12.
    a = _mk_agent("stag", scores=[0.2, 0.2, 0.2, 0.2])
    assert policy.evaluate_kill_reason(a, cfg, budget_utilization=0.3) is None  # delta=0.2 >= 0.02
    assert a.stagnation_windows == 0

    # Window 2 (steps 5..8 flat at 0.2 -> delta = 0.0 < 0.02 -> stagnation_windows = 1 < P=2)
    for st in range(5, 9):
        a.score_history.append(ScorePoint(tick=st, step=st, score=0.2, best_so_far=0.2, source="verifier", evidence_hash="h"))
    a.steps = 8
    assert policy.evaluate_kill_reason(a, cfg, budget_utilization=0.3) is None
    assert a.stagnation_windows == 1

    # Under >80% budget utilization, P tightens to 1!
    b = _mk_agent("tight", scores=[0.2] * 8)
    assert policy.evaluate_kill_reason(b, cfg, budget_utilization=0.85) == "stagnation"

    # Window 3 (steps 9..12 flat -> stagnation_windows = 2 >= P=2 -> killed)
    for st in range(9, 13):
        a.score_history.append(ScorePoint(tick=st, step=st, score=0.2, best_so_far=0.2, source="verifier", evidence_hash="h"))
    a.steps = 12
    assert policy.evaluate_kill_reason(a, cfg, budget_utilization=0.3) == "stagnation"


def test_population_floor_n_min_and_winner_immunity():
    cfg = SwarmConfig(min_population=2, error_limit=3)
    policy = SelectionPolicy()

    agents = [
        _mk_agent("w1", scores=[1.0], consecutive_errors=3, holdout_passed=True),  # winner immune
        _mk_agent("e1", scores=[0.1], consecutive_errors=3),
        _mk_agent("e2", scores=[0.2], consecutive_errors=3),
        _mk_agent("e3", scores=[0.3], consecutive_errors=3),
    ]
    kills = policy.kill_candidates(agents, tick=5, cfg=cfg, budget_utilization=0.2)
    # Alive=4, N_min=2 -> at most 2 kills; worst scores die first; winner never killed
    killed_ids = [ag.agent_id for ag, _ in kills]
    assert len(kills) == 2
    assert "w1" not in killed_ids
    assert killed_ids == ["e1", "e2"]


def test_clone_plan_respects_lineage_cap_per_tick_caps_and_archive_fallback():
    cfg = SwarmConfig(
        max_population=5,
        newborn_grace=4,
        max_lineage_share=0.40,  # floor(0.40 * 5) = 2 per lineage
        max_clones_per_tick=2,
        max_clones_per_parent_per_tick=1,
    )
    policy = SelectionPolicy()
    rng = random.Random(7)

    # Lineage rootA already has 2 alive agents (=40% cap!)
    a1 = _mk_agent("a1", root_id="rootA", scores=[0.2, 0.4, 0.6, 0.8])
    a2 = _mk_agent("a2", root_id="rootA", scores=[0.2, 0.3, 0.5, 0.7])
    # Archive has a distinct lineage rootB
    b_arch = _mk_agent("b1", root_id="rootB", scores=[0.1, 0.3, 0.5, 0.6], status="dead")
    c_arch = _mk_agent("c1", root_id="rootC", scores=[0.1, 0.2, 0.4, 0.5], status="dead")

    sigs = {
        "a1": [0.8, 0.2],
        "a2": [0.7, 0.2],
        "b1": [0.6, 0.9],
        "c1": [0.5, 0.4],
    }

    plan = policy.clone_plan(
        alive=[a1, a2],
        archive=[b_arch, c_arch],
        signatures=sigs,
        free_slots=3,
        cfg=cfg,
        rng=rng,
    )
    assert len(plan) == 2  # capped at max_clones_per_tick=2
    assert len({spec.parent.agent_id for spec in plan}) == 2  # <=1 clone/parent/tick
    assert all(spec.from_archive for spec in plan)  # rootA was at 40% cap -> fell back to archive
    assert all(spec.parent.lineage.root_id != "rootA" for spec in plan)


def test_mutation_engine_applies_exactly_one_valid_mutation_per_operator():
    c = Constitution(task_name="lru_cache", goal_text="Build LRU cache")
    v = GenomeValidator(c)
    eng = MutationEngine(v)
    rng = random.Random(123)

    parent = Genome(
        genome_id="gen-parent",
        system_prompt="Write clean Python.",
        strategy="Baseline OrderedDict strategy.",
        skills=[SkillRef(name="edge_case_audit", enabled=True)],
        memory_summary="Lesson 1\nLesson 2\nLesson 3",
        hyperparams={"temperature": 0.6, "max_tokens_per_step": 2000},
    )

    for op in ("prompt_tweak", "strategy_branch", "skill_toggle", "hyperparam_perturb", "memory_prune"):
        mutated, diff = eng.mutate(parent, rng, operator=op)
        assert v.validate(mutated) == []
        assert diff.operator == op
        assert diff.before_hash == parent.content_hash()
        assert diff.after_hash == mutated.content_hash()
        assert mutated.parent_genome_id == parent.genome_id
        assert mutated.version == parent.version + 1
        # Verify exactly one field changed
        changed = []
        if mutated.system_prompt != parent.system_prompt:
            changed.append("system_prompt")
        if mutated.strategy != parent.strategy:
            changed.append("strategy")
        if mutated.skills != parent.skills:
            changed.append("skills")
        if mutated.hyperparams != parent.hyperparams:
            changed.append("hyperparams")
        if mutated.memory_summary != parent.memory_summary:
            changed.append("memory_summary")
        assert len(changed) == 1, f"Operator {op} changed {changed}"
