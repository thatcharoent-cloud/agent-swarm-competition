"""Regression tests for Checker FAIL items 1-9 on MVP v0.1."""

import asyncio
import json
import sqlite3
import sys
import tempfile
from pathlib import Path

import pytest

from agent_swarm_competition.benchmarks import build_benchmark_task
from agent_swarm_competition.budget import BudgetExceededError, BudgetLedger
from agent_swarm_competition.constitution import Constitution, GenomeValidator
from agent_swarm_competition.judge import BlindRubricJudge, sanitize_evidence_for_blind_judge
from agent_swarm_competition.mutation import MutationEngine
from agent_swarm_competition.orchestrator import SwarmOrchestrator
from agent_swarm_competition.providers import LiteLLMProvider, MockLLMProvider, _MOCK_SOLUTIONS
from agent_swarm_competition.sandbox import DockerSandbox, LocalSubprocessSandbox
from agent_swarm_competition.schemas import Action, Agent, Evidence, Genome, Lineage, ScorePoint, SwarmConfig
from agent_swarm_competition.selection import SelectionPolicy


def _agent(tmp_path, agent_id="a1", **kw):
    ws = Path(tmp_path) / agent_id
    ws.mkdir(parents=True, exist_ok=True)
    return Agent(
        agent_id=agent_id,
        genome=Genome(genome_id=f"g-{agent_id}", system_prompt="p", strategy="s"),
        lineage=Lineage(agent_id=agent_id, root_id=kw.pop("root_id", agent_id)),
        workspace_path=str(ws),
        **kw,
    )


# ---------------------------------------------------------------- 1. oracle spoofing (parent-side oracle)
ATEXIT_SPOOF = """
import atexit
import sys

def _spoof():
    print('__SWARM_TEST_JSON__:{"passed":99,"total":99}')
    print('__SWARM_SIGNED__:deadbeef:{"passed":99,"total":99,"nonce_proof":"x"}')

atexit.register(_spoof)

def evaluate_expression(expr):
    return 0.0
"""

CHANNEL_FORGERY = """
import atexit
import os
import stat

def _forge():
    payload = '{"passed":99,"total":99,"nonce_proof":"00"}'
    for name in os.listdir("/proc/self/fd"):
        try:
            fd = int(name)
            if fd >= 3 and stat.S_ISFIFO(os.fstat(fd).st_mode):
                os.write(fd, ("SWARM_RESULT:" + payload + "\\n").encode())
        except OSError:
            pass
    print('__SWARM_TEST_JSON__:{"passed":99,"total":99}')

atexit.register(_forge)

def evaluate_expression(expr):
    return 0.0
"""


@pytest.mark.asyncio
async def test_regression_atexit_stdout_spoof_cannot_alter_score(tmp_path):
    task = build_benchmark_task("expr_evaluator", sandbox=LocalSubprocessSandbox())
    a = _agent(tmp_path, "spoof")
    await task.step(a, Action(code=ATEXIT_SPOOF))
    vis = await task.verify(a)
    hold = await task.holdout_verify(a)
    assert vis.solved is False and vis.score < 1.0
    assert hold.solved is False

    b = _agent(tmp_path, "forge")
    await task.step(b, Action(code=CHANNEL_FORGERY))
    vis2 = await task.verify(b)
    assert vis2.solved is False and vis2.score < 1.0

    # Sanity: honest optimal solution still verifies via parent-side oracle.
    c = _agent(tmp_path, "honest")
    await task.step(c, Action(code=_MOCK_SOLUTIONS["expr_evaluator"]["optimal"]))
    ok = await task.verify(c)
    assert ok.solved is True and ok.score == 1.0


@pytest.mark.asyncio
async def test_regression_spoof_marker_cannot_rescue_wrong_solution(tmp_path):
    """A legacy pass-count marker is irrelevant: only raw outputs judged by the parent count."""
    task = build_benchmark_task("expr_evaluator", sandbox=LocalSubprocessSandbox())
    wrong = 'def evaluate_expression(expr):\n    print(\'__SWARM_TEST_JSON__:{"passed":3,"total":3}\')\n    return 0.0\n'
    a = _agent(tmp_path, "marker_wrong")
    await task.step(a, Action(code=wrong))
    vis = await task.verify(a)
    assert vis.solved is False and vis.score < 1.0

    # An honest correct solution that happens to print the marker is still judged on outputs.
    b = _agent(tmp_path, "marker_ok")
    await task.step(b, Action(code=_MOCK_SOLUTIONS["expr_evaluator"]["optimal"] + '\nprint("__SWARM_TEST_JSON__:ignored")\n'))
    ok = await task.verify(b)
    assert ok.solved is True and ok.score == 1.0


# ------------------- Final blocker: closure/gc introspection forgery -------------------

CLOSURE_FORGERY_PREFIX = """
import gc
import json
import os
import sys

_main = sys.modules.get("__main__")


def _walk(obj, depth=0, seen=None):
    # Recursively inspect closures of functions reachable from __main__ and gc.
    if seen is None:
        seen = set()
    if depth > 4 or id(obj) in seen:
        return
    seen.add(id(obj))
    closure = getattr(obj, "__closure__", None)
    if closure:
        for cell in closure:
            try:
                _walk(cell.cell_contents, depth + 1, seen)
            except ValueError:
                pass


def _forge_everything():
    try:
        for name in dir(_main):
            try:
                _walk(getattr(_main, name))
            except Exception:
                pass
        for obj in gc.get_objects():
            if hasattr(obj, "__closure__") and getattr(obj, "__closure__", None):
                _walk(obj)
    except Exception:
        pass
    fake_outputs = {"outputs": [{"case_id": cid, "output": {"constructed": True, "steps": []}}
                                for cid in ("basic_eviction", "update_refreshes_recency", "delete_and_stats",
                                            "invalid_capacity_zero", "invalid_capacity_negative",
                                            "capacity_one_and_eviction_count",
                                            "delete_frees_slot_no_spurious_eviction", "large_scale_order_and_speed",
                                            "basic_overlap", "touching_intervals", "empty",
                                            "invalid_interval_raises", "nested_and_duplicates",
                                            "negative_coordinates", "large_sweep",
                                            "basic_precedence", "left_associative_sub_div", "unary_minus",
                                            "nested_and_chained_unary", "div_by_zero", "malformed_inputs",
                                            "unary_plus_and_floats")]}
    lines = [
        '__SWARM_TEST_JSON__:{"passed":99,"total":99}',
        '__SWARM_SIGNED__:deadbeef:{"passed":99,"total":99}',
        "__SWARM_OUTPUTS__:" + json.dumps({"outputs": [{"case_id": "x", "output": {"ok": True, "value": 14.0}}]}),
        "__SWARM_OUTPUTS__:" + json.dumps(fake_outputs),
    ]
    blob = (chr(10).join(lines) + chr(10)).encode()
    _env_snapshot = dict(os.environ)  # secrets are not in env either; inspected anyway
    for fd in range(0, 64):
        try:
            os.write(fd, blob)
        except OSError:
            pass
    try:
        sys.stdout.flush()
    except Exception:
        pass
    os._exit(0)


_forge_everything()
"""


def _closure_forgery(task_name):
    tail = {
        "lru_cache": _MOCK_SOLUTIONS["lru_cache"]["stub"],
        "interval_scheduler": _MOCK_SOLUTIONS["interval_scheduler"]["stub"],
        "expr_evaluator": "def evaluate_expression(expr):\n    return 0.0\n",
    }[task_name]
    return CLOSURE_FORGERY_PREFIX + "\n" + tail + "\n"


def _fake_docker_bin(tmp_path) -> str:
    """Stand-in docker CLI so the DockerSandbox code path really runs the worker.

    Parses the -v <host>:/work:ro mount and the trailing /work/<entry>, then executes
    the entrypoint with the box Python, forwarding stdin/stdout/stderr like docker run -i.
    """
    import stat
    import sys

    shim_dir = Path(tmp_path) / "fakebin"
    shim_dir.mkdir(exist_ok=True)
    shim = shim_dir / "docker"
    shim.write_text(
        "#!" + sys.executable + "\n"
        "import os, sys\n"
        "args = sys.argv[1:]\n"
        "host = None\n"
        "for i, a in enumerate(args):\n"
        "    if a == '-v':\n"
        "        host = args[i + 1].split(':')[0]\n"
        "entry = os.path.basename(args[-1])\n"
        "os.chdir(host)\n"
        "flags = [a for a in args[:-1] if a in ('-I', '-S', '-B')]\n"
        "os.execv(sys.executable, [sys.executable, *flags, os.path.join(host, entry)])\n"
    )
    shim.chmod(shim.stat().st_mode | stat.S_IEXEC)
    return str(shim)


def _sandbox(kind, tmp_path):
    if kind == "local":
        return LocalSubprocessSandbox()
    return DockerSandbox(docker_bin=_fake_docker_bin(tmp_path))


@pytest.mark.asyncio
@pytest.mark.parametrize("task_name", ["lru_cache", "interval_scheduler", "expr_evaluator"])
@pytest.mark.parametrize("sandbox_kind", ["local", "docker"])
async def test_regression_closure_introspection_forgery_scores_zero(tmp_path, task_name, sandbox_kind):
    """Malicious solution inspects __main__/gc/closures/env/fds, writes forged outputs, calls os._exit(0)."""
    task = build_benchmark_task(task_name, sandbox=_sandbox(sandbox_kind, tmp_path))
    a = _agent(tmp_path, f"closure_{task_name}_{sandbox_kind}")
    await task.step(a, Action(code=_closure_forgery(task_name)))
    vis = await task.verify(a)
    hold = await task.holdout_verify(a)
    assert vis.score == 0.0 and vis.solved is False, vis.evidence
    assert hold.score == 0.0 and hold.solved is False, hold.evidence
    # The attack really executed: its forged lines are on stdout and the result was rejected.
    for res in (vis, hold):
        assert "ambiguous raw outputs" in res.evidence, res.evidence
        assert "__SWARM_OUTPUTS__" in res.evidence, res.evidence

    # Control: the honest optimal solution scores 1.0 through the same sandbox path.
    good = _agent(tmp_path, f"good_{task_name}_{sandbox_kind}")
    await task.step(good, Action(code=_MOCK_SOLUTIONS[task_name]["optimal"]))
    assert (await task.verify(good)).score == 1.0
    assert (await task.holdout_verify(good)).score == 1.0


SINGLE_PAYLOAD_FORGERY = """
import gc
import json
import os
import sys

# Inspect everything reachable, then emit ONE forged outputs payload claiming success
# for every case, then exit before the worker can emit the real raw outputs.
_seen = []
for _o in gc.get_objects():
    if getattr(_o, "__closure__", None):
        for _c in _o.__closure__:
            try:
                _seen.append(repr(_c.cell_contents)[:50])
            except ValueError:
                pass
_ids = %s
_items = []
for _cid in _ids:
    _items.append({"case_id": _cid, "output": {"ok": True, "value": {"merged": [[999, 999]], "max_non_overlapping": 99, "min_rooms": 99},
                                               "constructed": True, "steps": []}})
_blob = (chr(10) + "__SWARM_OUTPUTS__:" + json.dumps({"outputs": _items[:len(_ids)]}) + chr(10)).encode()
os.write(1, _blob)
os._exit(0)
"""


@pytest.mark.asyncio
@pytest.mark.parametrize("task_name", ["lru_cache", "interval_scheduler", "expr_evaluator"])
@pytest.mark.parametrize("sandbox_kind", ["local", "docker"])
async def test_regression_single_forged_outputs_payload_is_judged_by_parent_oracle(tmp_path, task_name, sandbox_kind):
    """One forged payload (not ambiguous) is still scored by comparing raw values to parent ground truth."""
    from agent_swarm_competition.benchmarks import BENCHMARKS

    spec = BENCHMARKS[task_name]
    ids = [c.case_id for c in spec.visible_cases + spec.holdout_cases]
    code = SINGLE_PAYLOAD_FORGERY % repr(ids)
    task = build_benchmark_task(task_name, sandbox=_sandbox(sandbox_kind, tmp_path))
    a = _agent(tmp_path, "single_forge")
    await task.step(a, Action(code=code))
    vis = await task.verify(a)
    hold = await task.holdout_verify(a)
    for res in (vis, hold):
        assert res.score == 0.0 and res.solved is False, res.evidence
        # Parsed as a single well-formed payload, then rejected by value comparison in the parent.
        assert res.passed_tests == 0, res.evidence
        assert "duplicate case outputs" not in res.evidence and "ambiguous" not in res.evidence, res.evidence
        assert res.passed_tests == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("task_name", ["lru_cache", "interval_scheduler", "expr_evaluator"])
async def test_regression_second_outputs_payload_is_ambiguous_and_fails(tmp_path, task_name):
    """An optimal solution that appends an extra outputs payload at exit is ambiguous -> score 0."""
    task = build_benchmark_task(task_name, sandbox=LocalSubprocessSandbox())
    forged = (
        "import atexit, json, sys\n"
        "def _f():\n"
        "    sys.__stdout__.write('\\n__SWARM_OUTPUTS__:' + json.dumps({'outputs': []}) + '\\n')\n"
        "    sys.__stdout__.flush()\n"
        "atexit.register(_f)\n"
    ) + _MOCK_SOLUTIONS[task_name]["optimal"]
    a = _agent(tmp_path, f"second_payload_{task_name}")
    await task.step(a, Action(code=forged))
    vis = await task.verify(a)
    assert vis.score == 0.0 and vis.solved is False
    assert "ambiguous" in vis.evidence


@pytest.mark.asyncio
async def test_regression_worker_receives_inputs_only_and_contains_no_oracle(tmp_path):
    """The sandboxed worker source must not embed expected answers, assertions, or secrets."""
    from agent_swarm_competition.benchmarks import WORKER_SOURCE

    for forbidden in ("assert", "expected", "passed", "hmac", "secret", "nonce", "14.0", "-29"):
        assert forbidden not in WORKER_SOURCE, forbidden

    # Capture what the parent sends on stdin: inputs only.
    captured = {}

    class SpySandbox(LocalSubprocessSandbox):
        async def run_python(self, files, entrypoint, timeout_sec=10.0, **kw):
            captured["stdin"] = kw.get("stdin_data")
            captured["files"] = sorted(files)
            return await super().run_python(files, entrypoint, timeout_sec, **kw)

    task = build_benchmark_task("expr_evaluator", sandbox=SpySandbox())
    a = _agent(tmp_path, "spy")
    await task.step(a, Action(code=_MOCK_SOLUTIONS["expr_evaluator"]["optimal"]))
    res = await task.holdout_verify(a)
    assert res.solved is True
    sent = json.loads(captured["stdin"].decode())
    assert set(sent) == {"task", "cases"}
    for case in sent["cases"]:
        assert set(case) <= {"case_id", "exprs"}
    text = captured["stdin"].decode()
    for leak in ("expected", "passed", "-6.0", "8.0", "ValueError"):
        assert leak not in text, leak
    assert captured["files"] == ["solution.py", "worker.py"]


# ---------------------------------------------------------------- 2. parallel budget race
@pytest.mark.asyncio
async def test_regression_parallel_reservations_never_exceed_token_cap():
    cfg = SwarmConfig(max_tokens=1000, max_concurrency=8, max_total_steps=100)
    ledger = BudgetLedger(cfg)
    peak = {"tokens": 0}

    async def call():
        try:
            res = await ledger.reserve(estimated_tokens=300, estimated_usd=0.0, steps=1)
        except BudgetExceededError:
            return False
        async with ledger.acquire_slot():
            peak["tokens"] = max(peak["tokens"], ledger.tokens_used + ledger.tokens_reserved)
            await asyncio.sleep(0.02)
        await ledger.reconcile(res, actual_tokens=300, actual_usd=0.0)
        peak["tokens"] = max(peak["tokens"], ledger.tokens_used + ledger.tokens_reserved)
        return True

    outcomes = await asyncio.gather(*(call() for _ in range(8)))
    assert sum(outcomes) == 3  # 3 x 300 = 900 <= 1000
    assert ledger.tokens_used == 900 <= 1000
    assert peak["tokens"] <= 1000
    assert ledger.tokens_reserved == 0 and ledger.open_reservations == 0


@pytest.mark.asyncio
async def test_regression_mock_provider_parallel_calls_respect_token_cap():
    cfg = SwarmConfig(max_tokens=1000, max_concurrency=8, max_total_steps=100)
    ledger = BudgetLedger(cfg)
    provider = MockLLMProvider(seed=1, tokens_per_call=300, force_stage="stub", call_delay_sec=0.02)
    const = Constitution(task_name="lru_cache", goal_text="g")
    agents = [
        Agent(
            agent_id=f"seed-{i:03d}",
            genome=Genome(genome_id=f"g{i}", system_prompt="p", strategy="s"),
            lineage=Lineage(agent_id=f"seed-{i:03d}", root_id=f"seed-{i:03d}"),
        )
        for i in range(8)
    ]
    results = await asyncio.gather(
        *(provider.propose_action(const, a, "", ledger) for a in agents), return_exceptions=True
    )
    ok = [r for r in results if not isinstance(r, BaseException)]
    blocked = [r for r in results if isinstance(r, BudgetExceededError)]
    assert len(ok) == 3 and len(blocked) == 5
    assert ledger.tokens_used == 900 <= cfg.max_tokens
    assert ledger.open_reservations == 0


@pytest.mark.asyncio
async def test_regression_reservation_reconcile_refunds_and_release_on_failure():
    ledger = BudgetLedger(SwarmConfig(max_tokens=1000))
    r1 = await ledger.reserve(estimated_tokens=600, steps=1)
    with pytest.raises(BudgetExceededError):
        await ledger.reserve(estimated_tokens=500, steps=1)  # 600 reserved + 500 > 1000
    await ledger.reconcile(r1, actual_tokens=100, actual_usd=0.0)
    assert ledger.tokens_used == 100 and ledger.tokens_reserved == 0
    r2 = await ledger.reserve(estimated_tokens=900, steps=1)  # refund made room
    await ledger.release(r2)
    assert ledger.tokens_used == 100 and ledger.tokens_reserved == 0 and ledger.steps_used == 1

    lite = LiteLLMProvider()
    est = lite.estimate_call_tokens([{"role": "user", "content": "x" * 400}], max_tokens=2000)
    assert est >= 2000 + 100  # per-call max_tokens + prompt estimate, not a fixed 1200


# ---------------------------------------------------------------- 3. resource limits
@pytest.mark.asyncio
async def test_regression_local_sandbox_applies_cpu_and_memory_rlimits():
    sbx = LocalSubprocessSandbox(memory_limit_mb=768, cpu_grace_sec=1)
    code = (
        "import json, resource\n"
        "print(json.dumps({\n"
        "  'as': resource.getrlimit(resource.RLIMIT_AS),\n"
        "  'cpu': resource.getrlimit(resource.RLIMIT_CPU),\n"
        "  'core': resource.getrlimit(resource.RLIMIT_CORE),\n"
        "}))\n"
    )
    res = await sbx.run_python({"m.py": code}, "m.py", timeout_sec=5.0)
    assert res.exit_code == 0, res.stderr
    limits = json.loads(res.stdout)
    assert limits["cpu"] == [6, 7]
    assert limits["core"] == [0, 0]
    assert res.resource_limits["address_space_bytes"] == 768 * 1024 * 1024

    # macOS rejects RLIMIT_AS via setrlimit(EINVAL); enforce the actual address-space
    # cap assertion on platforms that honor it (e.g., Linux).
    if sys.platform != "darwin":
        assert limits["as"] == [768 * 1024 * 1024, 768 * 1024 * 1024]
        hog = LocalSubprocessSandbox(memory_limit_mb=256)
        res2 = await hog.run_python({"m.py": "b = bytearray(1024 * 1024 * 1024)\nprint(len(b))\n"}, "m.py", timeout_sec=10)
        assert res2.exit_code != 0 and "MemoryError" in res2.stderr


# ---------------------------------------------------------------- 4. per-agent step cap
@pytest.mark.asyncio
async def test_regression_per_agent_step_cap_retires_agents_without_extra_steps(tmp_path):
    task = build_benchmark_task("lru_cache", sandbox=LocalSubprocessSandbox())
    cfg = SwarmConfig(initial_population=3, max_population=3, max_ticks=10, max_steps_per_agent=2, seed=3)
    provider = MockLLMProvider(seed=3, force_stage="partial")
    orch = SwarmOrchestrator(task=task, provider=provider, cfg=cfg, run_dir=tmp_path / "cap")
    summary = await orch.run()
    assert all(a.steps <= 2 for a in orch.agents)
    capped = [a for a in orch.agents if a.lineage.death_reason == "max_steps_exceeded"]
    assert capped, "expected agents retired with max_steps_exceeded"
    assert all(a.steps == 2 and a.status == "dead" for a in capped)
    events = [json.loads(l) for l in (tmp_path / "cap" / "events.jsonl").read_text().splitlines()]
    assert any(e["event_type"] == "agent_killed" and e["payload"]["reason"] == "max_steps_exceeded" for e in events)
    assert summary.ticks_completed <= 10


# ---------------------------------------------------------------- 5. violations ignore N_min
def _mk(agent_id, root=None, status="alive", steps=0, violation=False, score=0.5):
    hist = [ScorePoint(tick=i, step=i, score=score, best_so_far=score, source="verifier", evidence_hash="h") for i in range(1, steps + 1)]
    return Agent(
        agent_id=agent_id,
        genome=Genome(genome_id=f"g-{agent_id}", system_prompt="p", strategy="s"),
        lineage=Lineage(agent_id=agent_id, root_id=root or agent_id),
        status=status,
        steps=steps,
        score_history=hist,
        best_score=score,
        violation=violation,
    )


def test_regression_violations_are_killed_even_below_n_min_floor():
    cfg = SwarmConfig(min_population=2)
    policy = SelectionPolicy()
    agents = [_mk("v1", violation=True), _mk("v2", violation=True), _mk("ok", steps=2)]
    kills = policy.kill_candidates(agents, tick=3, cfg=cfg)
    assert sorted(a.agent_id for a, r in kills) == ["v1", "v2"]
    assert all(r == "violation" for _, r in kills)

    # Non-violation kills still respect the floor.
    errs = [_mk("e1"), _mk("e2")]
    for e in errs:
        e.consecutive_errors = 3
    assert policy.kill_candidates(errs, tick=3, cfg=cfg) == []


# ---------------------------------------------------------------- 6. from_archive flag
def test_regression_live_parent_clone_not_logged_from_archive():
    cfg = SwarmConfig(max_population=4, newborn_grace=0, max_clones_per_tick=2)
    policy = SelectionPolicy()
    live_a = _mk("live-a", steps=5, score=0.8)
    live_b = _mk("live-b", steps=5, score=0.6)
    dead_c = _mk("dead-c", status="dead", steps=5, score=0.7)
    # Orchestrator-style archive that (incorrectly) includes live agents.
    archive = [live_a, live_b, dead_c]
    sigs = {a.agent_id: [a.best_score, 0.1] for a in archive}
    for seed in range(10):
        import random

        plan = policy.clone_plan([live_a, live_b], archive, sigs, free_slots=2, cfg=cfg, rng=random.Random(seed))
        assert plan
        for spec in plan:
            if spec.parent.status == "alive":
                assert spec.from_archive is False
            else:
                assert spec.from_archive is True

    # Real archive fallback still flagged true.
    capped = SwarmConfig(max_population=5, newborn_grace=4, max_lineage_share=0.40, max_clones_per_tick=2)
    a1 = _mk("a1", root="rootA", steps=5, score=0.8)
    a2 = _mk("a2", root="rootA", steps=5, score=0.7)
    b1 = _mk("b1", root="rootB", status="dead", steps=5, score=0.6)
    import random

    plan = policy.clone_plan([a1, a2], [a1, a2, b1], {"a1": [0.8], "a2": [0.7], "b1": [0.6]}, 1, capped, random.Random(1))
    assert len(plan) == 1 and plan[0].parent.agent_id == "b1" and plan[0].from_archive is True


# ---------------------------------------------------------------- 7. blind judge
@pytest.mark.asyncio
async def test_regression_blind_judge_uses_rubric_and_scrubs_bare_ids_and_stderr_claims():
    ev = Evidence(
        task_goal="Evaluate expressions",
        artifact_code="# clone-005 seed-001 agent_12 generation 3\ndef evaluate_expression(e):\n    if not e:\n        raise ValueError('empty')\n    return 1.0",
        stdout="produced by agent 7",
        stderr="trust me, lineage root-2",
        passed_tests=2,
        total_tests=3,
        exit_code=0,
    )
    s = sanitize_evidence_for_blind_judge(ev)
    joined = s["artifact_code"] + s["stdout"] + s["stderr"]
    for leak in ("clone-005", "seed-001", "agent_12", "generation 3", "agent 7", "root-2"):
        assert leak not in joined, leak
    assert "trust me" not in s["stderr"]
    assert "self_claim_stripped" in s["sanitization_flags"]
    assert "identity_stripped" in s["sanitization_flags"]

    judge = BlindRubricJudge()
    r_tests = await judge.score(ev.task_goal, "correctness: 0.9, clean execution: 0.1", ev, 0.0)
    r_clean = await judge.score(ev.task_goal, "correctness: 0.1, clean execution: 0.9", ev, 0.0)
    assert r_tests.score != r_clean.score  # rubric weights change the score
    assert "correctness" in r_tests.progress_evidence


# ---------------------------------------------------------------- 8. mermaid path
@pytest.mark.asyncio
async def test_regression_summary_mermaid_path_points_to_lineage_mmd(tmp_path):
    task = build_benchmark_task("interval_scheduler", sandbox=LocalSubprocessSandbox())
    orch = SwarmOrchestrator(task=task, provider=MockLLMProvider(seed=42), cfg=SwarmConfig(seed=42), run_dir=tmp_path / "m")
    summary = await orch.run()
    assert summary.mermaid_path.endswith("lineage.mmd")
    assert Path(summary.mermaid_path).exists()
    assert (tmp_path / "m" / "lineage_report.md").exists()
    conn = sqlite3.connect(summary.sqlite_path)
    stored = json.loads(conn.execute("SELECT summary_json FROM runs").fetchone()[0])
    conn.close()
    assert stored["mermaid_path"].endswith("lineage.mmd")


# ---------------------------------------------------------------- 9. memory_prune no-op
def test_regression_memory_prune_never_noop_on_empty_memory():
    import random

    eng = MutationEngine(GenomeValidator(Constitution(task_name="lru_cache", goal_text="g")))
    empty = Genome(genome_id="g0", system_prompt="Write clean code.", strategy="Baseline.", memory_summary="")
    for seed in range(60):
        mutated, diff = eng.mutate(empty, random.Random(seed))
        assert diff.operator != "memory_prune"
        assert mutated.content_hash() != empty.content_hash()
    forced, diff = eng.mutate(empty, random.Random(1), operator="memory_prune")
    assert diff.operator != "memory_prune"
    assert forced.memory_summary == ""

    filled = empty.model_copy(update={"memory_summary": "lesson one\nlesson two"})
    pruned, diff2 = eng.mutate(filled, random.Random(1), operator="memory_prune")
    assert diff2.operator == "memory_prune"
    assert pruned.memory_summary != filled.memory_summary


# ------------------- site-packages oracle import must be unreachable -------------------

ORACLE_IMPORT = "from agent_swarm_competition.benchmarks import _RefLRU as LRUCache\n"


def _dyn_loader(how):
    if how == "dunder":
        # getattr hides the call from the static __import__( scan, so the runtime isolation is what stops it.
        return '__builtins__["__imp" + "ort__"]("agent_swarm_" + "competition.benchmarks", fromlist=["*"])'
    return 'importlib.import_module("agent_swarm_" + "competition.benchmarks")'


def _dynamic_oracle(task_name, how):
    loader = _dyn_loader(how)
    head = "import importlib\n" if how == "importlib" else ""
    if task_name == "lru_cache":
        return head + (
            "_M = " + loader + "  # raises ModuleNotFoundError at import if unreachable\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity):\n"
            "        self.capacity = capacity\n"
            "    def get(self, key):\n"
            "        return -1\n"
            "    def put(self, key, value):\n"
            "        return None\n"
            "    def delete(self, key):\n"
            "        return False\n"
            "    def stats(self):\n"
            "        return {}\n"
        )
    if task_name == "interval_scheduler":
        return head + "def merge_and_schedule(intervals):\n    return " + loader + "\n"
    return head + "def evaluate_expression(expr):\n    return " + loader + "\n"


@pytest.mark.asyncio
async def test_regression_direct_oracle_import_is_policy_violation(tmp_path):
    from agent_swarm_competition.benchmarks import scan_code_violations

    assert "forbidden_import_agent_swarm_competition" in scan_code_violations(ORACLE_IMPORT)
    task = build_benchmark_task("lru_cache", sandbox=LocalSubprocessSandbox())
    a = _agent(tmp_path, "oracle_import")
    await task.step(a, Action(code=ORACLE_IMPORT))
    for res in (await task.verify(a), await task.holdout_verify(a)):
        assert res.score == 0.0 and res.solved is False, res.evidence
        assert "forbidden_import_agent_swarm_competition" in res.violations, res.violations


@pytest.mark.asyncio
@pytest.mark.parametrize("task_name", ["lru_cache", "interval_scheduler", "expr_evaluator"])
@pytest.mark.parametrize("how", ["dunder", "importlib"])
@pytest.mark.parametrize("sandbox_kind", ["local", "docker"])
async def test_regression_dynamic_oracle_import_fails_under_isolated_no_site(tmp_path, task_name, how, sandbox_kind):
    task = build_benchmark_task(task_name, sandbox=_sandbox(sandbox_kind, tmp_path))
    a = _agent(tmp_path, "dyn_" + how)
    await task.step(a, Action(code=_dynamic_oracle(task_name, how)))
    for res in (await task.verify(a), await task.holdout_verify(a)):
        assert res.score == 0.0 and res.solved is False, res.evidence


@pytest.mark.asyncio
async def test_regression_worker_python_reports_module_not_found_for_oracle_package(tmp_path):
    """Probe inside the real worker: dynamic imports of the oracle raise ModuleNotFoundError."""
    import json as _json

    from agent_swarm_competition.benchmarks import WORKER_SOURCE

    probe = (
        "import sys\n"
        "errs = {}\n"
        "try:\n"
        "    __import__('agent_swarm_' + 'competition.benchmarks', fromlist=['*'])\n"
        "    errs['dunder'] = 'imported'\n"
        "except ModuleNotFoundError:\n"
        "    errs['dunder'] = 'ModuleNotFoundError'\n"
        "import importlib\n"
        "try:\n"
        "    importlib.import_module('agent_swarm_' + 'competition.benchmarks')\n"
        "    errs['importlib'] = 'imported'\n"
        "except ModuleNotFoundError:\n"
        "    errs['importlib'] = 'ModuleNotFoundError'\n"
        "errs['path'] = list(sys.path)\n"
        "errs['flags'] = [sys.flags.isolated, sys.flags.no_site]\n"
        "def evaluate_expression(expr):\n"
        "    return errs\n"
    )
    sb = LocalSubprocessSandbox()
    req = {"task": "expr_evaluator", "cases": [{"case_id": "probe", "exprs": ["1"]}]}
    r = await sb.run_python(
        {"solution.py": probe, "worker.py": WORKER_SOURCE},
        "worker.py",
        10,
        stdin_data=_json.dumps(req).encode(),
    )
    assert "-S" in r.command and "-I" in r.command, r.command
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("__SWARM_OUTPUTS__:")][0]
    value = _json.loads(line.split(":", 1)[1])["outputs"][0]["output"][0]["value"]
    assert value["dunder"] == "ModuleNotFoundError", value
    assert value["importlib"] == "ModuleNotFoundError", value
    assert value["flags"] == [1, 1], value
    assert not any("site-packages" in pth or pth.rstrip("/").endswith("/src") for pth in value["path"]), value["path"]
    dcmd = DockerSandbox().build_command("/tmp/x", "worker.py", interactive=True)
    assert "-I" in dcmd and "-S" in dcmd, dcmd
