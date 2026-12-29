"""Milestone 1 tests: LiteLLMProvider hardening, DockerSandbox flags, CLI --baseline, and optional live Docker."""

from __future__ import annotations

import os
import subprocess
import sys
import types
from types import SimpleNamespace

import pytest

from agent_swarm_competition.benchmarks import build_benchmark_task
from agent_swarm_competition.budget import BudgetLedger
from agent_swarm_competition.cli import main as cli_main
from agent_swarm_competition.constitution import Constitution
from agent_swarm_competition.providers import LiteLLMProvider, _MOCK_SOLUTIONS
from agent_swarm_competition.sandbox import DockerSandbox
from agent_swarm_competition.schemas import Action, Agent, Genome, Lineage, SwarmConfig


def _docker_daemon_ready() -> bool:
    try:
        proc = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.returncode == 0 and bool(proc.stdout.strip())
    except Exception:
        return False


def _make_agent(tmp_path, agent_id="a1") -> Agent:
    ws = tmp_path / agent_id
    ws.mkdir(parents=True, exist_ok=True)
    return Agent(
        agent_id=agent_id,
        genome=Genome(genome_id="g1", system_prompt="Write clean Python.", strategy="Direct."),
        lineage=Lineage(agent_id=agent_id, root_id=agent_id, generation=0, birth_tick=0),
        workspace_path=str(ws),
    )


def test_litellm_provider_default_gemini_pricing_and_estimates():
    p = LiteLLMProvider(model="gemini/gemini-2.5-flash")
    assert p.usd_per_1k_tokens > 0.0
    assert p.timeout_sec == 60.0
    assert p.num_retries == 2
    est = p.estimate_call_tokens([{"role": "user", "content": "hello world"}], max_tokens=1000)
    assert est > 1000
    assert p.estimate_call_usd(est) >= p.estimated_usd_per_call


@pytest.mark.asyncio
async def test_litellm_provider_passes_timeout_retries_and_cost_fallback(monkeypatch, tmp_path):
    captured: dict = {}

    async def fake_acompletion(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="```python\nx = 1\n```"))],
            usage=SimpleNamespace(total_tokens=200),
        )

    fake_litellm = types.SimpleNamespace(
        acompletion=fake_acompletion,
        completion_cost=lambda completion_response: 0.0,  # simulate missing/zero price table
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    cfg = SwarmConfig(max_tokens=10_000, max_usd=0.50, max_total_steps=5)
    budget = BudgetLedger(cfg)
    provider = LiteLLMProvider(model="gemini/gemini-2.5-flash", timeout_sec=15.0, num_retries=1)
    constitution = Constitution(task_name="lru_cache", goal_text="Build LRU cache.")
    agent = _make_agent(tmp_path)

    action = await provider.propose_action(constitution, agent, "obs", budget)
    assert action.code == "x = 1"
    assert captured["timeout"] == 15.0
    assert captured["num_retries"] == 1
    assert budget.open_reservations == 0
    assert budget.tokens_used == 200
    assert budget.steps_used == 1
    assert budget.usd_used > 0.0


@pytest.mark.asyncio
async def test_litellm_provider_releases_reservation_on_error(monkeypatch, tmp_path):
    async def failing_acompletion(**kwargs):
        raise RuntimeError("transient provider error")

    fake_litellm = types.SimpleNamespace(
        acompletion=failing_acompletion,
        completion_cost=lambda completion_response: 0.0,
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    cfg = SwarmConfig(max_tokens=10_000, max_usd=0.50, max_total_steps=5)
    budget = BudgetLedger(cfg)
    provider = LiteLLMProvider(model="gemini/gemini-2.5-flash")
    constitution = Constitution(task_name="lru_cache", goal_text="Build LRU cache.")
    agent = _make_agent(tmp_path)

    with pytest.raises(RuntimeError, match="transient provider error"):
        await provider.propose_action(constitution, agent, "obs", budget)

    assert budget.open_reservations == 0
    assert budget.tokens_used == 0
    assert budget.usd_used == 0.0
    assert budget.steps_used == 0


def test_docker_sandbox_includes_cap_drop_all():
    dsbx = DockerSandbox(image="python:3.12-slim", cpus="1.0", memory="1g")
    cmd = dsbx.build_command("/tmp/work", "run_tests.py")
    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges" in cmd


def test_cli_baseline_runs_single_agent_mock(tmp_path, capsys):
    out_dir = tmp_path / "baseline_run"
    rc = cli_main(
        [
            "--mock",
            "--baseline",
            "--task",
            "lru_cache",
            "--ticks",
            "4",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Agents Created       : 1" in out
    assert "0 kills / 0 clones" in out


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.environ.get("RUN_DOCKER_TESTS") != "1" or not _docker_daemon_ready(),
    reason="Opt-in live Docker test (set RUN_DOCKER_TESTS=1 with Docker daemon running)",
)
async def test_docker_sandbox_live_isolation_and_benchmarks(tmp_path):
    dsbx = DockerSandbox()
    # 1. Verify --network=none blocks outbound socket connect and --read-only blocks writes
    probe = (
        "import json, socket\n"
        "net_blocked = False\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 443), timeout=2)\n"
        "except OSError:\n"
        "    net_blocked = True\n"
        "ro_work_blocked = False\n"
        "try:\n"
        "    open('/work/escape.txt', 'w').write('x')\n"
        "except OSError:\n"
        "    ro_work_blocked = True\n"
        "print(json.dumps({'net_blocked': net_blocked, 'ro_work_blocked': ro_work_blocked}))\n"
    )
    res = await dsbx.run_python({"probe.py": probe}, "probe.py", timeout_sec=15.0)
    assert res.exit_code == 0, res.stderr
    assert '"net_blocked": true' in res.stdout
    assert '"ro_work_blocked": true' in res.stdout

    # 2. Verify all 3 benchmarks against DockerSandbox
    for task_name in ("lru_cache", "interval_scheduler", "expr_evaluator"):
        task = build_benchmark_task(task_name, sandbox=dsbx)
        solver = _make_agent(tmp_path, f"docker_{task_name}")
        await task.step(solver, Action(code=_MOCK_SOLUTIONS[task_name]["optimal"]))
        vis = await task.verify(solver)
        holdout = await task.holdout_verify(solver)
        assert vis.solved is True and vis.score == 1.0
        assert holdout.solved is True and holdout.score == 1.0
