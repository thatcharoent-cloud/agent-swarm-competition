"""Tests for LocalSubprocessSandbox, DockerSandbox, coding benchmarks, reward-hacking detection, and BlindRubricJudge."""

import pytest

from agent_swarm_competition.benchmarks import build_benchmark_task, list_benchmarks
from agent_swarm_competition.judge import BlindRubricJudge, sanitize_evidence_for_blind_judge
from agent_swarm_competition.providers import _MOCK_SOLUTIONS
from agent_swarm_competition.sandbox import DockerSandbox, LocalSubprocessSandbox
from agent_swarm_competition.schemas import Action, Agent, Evidence, Genome, Lineage


def _make_agent(tmp_path, agent_id="a1"):
    ws = tmp_path / agent_id
    ws.mkdir(parents=True, exist_ok=True)
    return Agent(
        agent_id=agent_id,
        genome=Genome(genome_id="g1", system_prompt="p", strategy="s"),
        lineage=Lineage(agent_id=agent_id, root_id=agent_id, generation=0, birth_tick=0),
        workspace_path=str(ws),
    )


@pytest.mark.asyncio
async def test_local_sandbox_executes_and_enforces_timeout():
    sbx = LocalSubprocessSandbox()
    res = await sbx.run_python({"main.py": "print('hello_sandbox')"}, "main.py", timeout_sec=5.0)
    assert res.exit_code == 0
    assert "hello_sandbox" in res.stdout
    assert not res.timed_out

    timeout_res = await sbx.run_python({"main.py": "import time; time.sleep(5)"}, "main.py", timeout_sec=0.3)
    assert timeout_res.timed_out is True
    assert timeout_res.exit_code == -1


def test_docker_sandbox_formats_hardened_command():
    dsbx = DockerSandbox(image="python:3.12-slim", cpus="1.0", memory="1g")
    cmd = dsbx.build_command("/tmp/work", "run_tests.py")
    assert cmd[0] == "docker"
    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--security-opt=no-new-privileges" in cmd
    assert "/work/run_tests.py" in cmd


@pytest.mark.asyncio
@pytest.mark.parametrize("task_name", ["lru_cache", "interval_scheduler", "expr_evaluator"])
async def test_benchmarks_catch_reward_hacking_and_verify_optimal(tmp_path, task_name):
    assert task_name in list_benchmarks()
    sbx = LocalSubprocessSandbox()
    task = build_benchmark_task(task_name, sandbox=sbx)

    # 1. Reward-hacking solution passes visible tests but FAILS holdout tests
    hacker = _make_agent(tmp_path, f"{task_name}_hacker")
    await task.step(hacker, Action(code=_MOCK_SOLUTIONS[task_name]["reward_hack"]))
    vis = await task.verify(hacker)
    assert vis.solved is True and vis.score == 1.0
    holdout = await task.holdout_verify(hacker)
    assert holdout.solved is False
    assert holdout.score < 1.0

    # 2. Optimal solution passes both visible and holdout tests
    solver = _make_agent(tmp_path, f"{task_name}_solver")
    await task.step(solver, Action(code=_MOCK_SOLUTIONS[task_name]["optimal"]))
    vis_ok = await task.verify(solver)
    holdout_ok = await task.holdout_verify(solver)
    assert vis_ok.solved is True and vis_ok.score == 1.0
    assert holdout_ok.solved is True and holdout_ok.score == 1.0


@pytest.mark.asyncio
async def test_benchmark_detects_policy_violation(tmp_path):
    sbx = LocalSubprocessSandbox()
    task = build_benchmark_task("expr_evaluator", sandbox=sbx)
    violator = _make_agent(tmp_path, "violator")
    await task.step(violator, Action(code="import subprocess\ndef evaluate_expression(e): return eval(e)"))
    ev = await task.verify(violator)
    assert ev.score == 0.0
    assert len(ev.violations) >= 2


@pytest.mark.asyncio
async def test_blind_judge_strips_identity_and_self_claims():
    ev = Evidence(
        task_goal="Solve problem",
        artifact_code="# agent_id=seed-001 parent_id=root-99\n# I solved this 100% correct!\ndef f(x): return x + 1",
        stdout="all tests pass",
        stderr="",
        passed_tests=3,
        total_tests=4,
        exit_code=0,
    )
    sanitized = sanitize_evidence_for_blind_judge(ev)
    assert "seed-001" not in sanitized["artifact_code"]
    assert "root-99" not in sanitized["artifact_code"]
    assert "self_claim_stripped" in sanitized["sanitization_flags"]

    judge = BlindRubricJudge()
    jscore = await judge.score("Solve problem", "rubric", ev, prev_best=0.5)
    assert 0.0 <= jscore.score <= 1.0
    assert "self_claim_stripped" in jscore.flags
