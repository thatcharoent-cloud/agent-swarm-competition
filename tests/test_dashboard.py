"""Tests for the read-only live run & lineage dashboard."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from agent_swarm_competition.benchmarks import build_benchmark_task
from agent_swarm_competition.dashboard import (
    create_dashboard_server,
    discover_runs,
    load_events_after,
    load_run_state,
)
from agent_swarm_competition.orchestrator import SwarmOrchestrator
from agent_swarm_competition.providers import MockLLMProvider
from agent_swarm_competition.sandbox import LocalSubprocessSandbox
from agent_swarm_competition.schemas import SwarmConfig
from agent_swarm_competition.storage import RunStore


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_load_run_state_missing_and_empty_dirs(tmp_path):
    missing = load_run_state(tmp_path / "does_not_exist")
    assert missing["status"] == "missing"
    assert missing["agents"] == []

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    waiting = load_run_state(empty_dir)
    assert waiting["status"] == "waiting"
    assert waiting["agents"] == []


def test_load_run_state_jsonl_fallback(tmp_path):
    run_dir = tmp_path / "jsonl_only"
    run_dir.mkdir()
    events = [
        {"ts": "2026-01-01T00:00:00Z", "tick": 1, "event_type": "agent_cloned", "agent_id": "clone-001", "payload": {}},
        {"ts": "2026-01-01T00:00:01Z", "tick": 2, "event_type": "agent_killed", "agent_id": "seed-001", "payload": {}},
    ]
    (run_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    state = load_run_state(run_dir)
    assert state["status"] == "running"
    assert state["metrics"]["total_clones"] == 1
    assert state["metrics"]["total_kills"] == 1
    assert state["metrics"]["ticks_completed"] == 2
    assert len(load_events_after(run_dir, after_id=1)) == 1


def test_load_run_state_in_progress_run(tmp_path):
    run_dir = tmp_path / "in_progress"
    store = RunStore(run_dir)
    cfg = SwarmConfig(max_tokens=50_000, max_usd=1.0)
    store.start_run("run-live", "lru_cache", cfg)
    store.log_event("run-live", 1, "tick_started", None, {"alive_count": 4})
    store.close()

    state = load_run_state(run_dir)
    assert state["status"] == "running"
    assert state["run"]["run_id"] == "run-live"
    assert state["run"]["task_name"] == "lru_cache"
    assert state["budget"]["max_tokens"] == 50_000
    assert state["budget"]["max_usd"] == 1.0


@pytest.mark.asyncio
async def test_dashboard_server_end_to_end_and_readonly_safety(tmp_path):
    runs_root = tmp_path / "runs"
    run_dir = runs_root / "lru_demo"
    task = build_benchmark_task("lru_cache", sandbox=LocalSubprocessSandbox())
    cfg = SwarmConfig(initial_population=4, max_population=6, max_ticks=12, seed=42)
    orch = SwarmOrchestrator(task=task, provider=MockLLMProvider(seed=42), cfg=cfg, run_dir=run_dir)
    summary = await orch.run()

    db_file = run_dir / "swarm.db"
    before_bytes = db_file.read_bytes()

    discovered = discover_runs(runs_root)
    assert len(discovered) == 1
    assert discovered[0]["name"] == "lru_demo"
    assert discovered[0]["status"] == "finished"

    server = create_dashboard_server(runs_root, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        assert _get_json(f"{base}/api/health") == {"ok": True}

        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert "Swarm Lineage Dashboard" in html
            assert "lineage-svg" in html

        runs_resp = _get_json(f"{base}/api/runs")
        assert len(runs_resp["runs"]) == 1

        state = _get_json(f"{base}/api/state?run=lru_demo")
        assert state["status"] == "finished"
        assert state["run"]["run_id"] == summary.run_id
        assert state["metrics"]["total_agents"] == summary.total_agents_created
        assert len(state["agents"]) == summary.total_agents_created
        assert len(state["events"]) >= 2

        first_id = state["events"][0]["id"]
        inc = _get_json(f"{base}/api/events?run=lru_demo&after_id={first_id}")
        assert all(e["id"] > first_id for e in inc["events"])

        # Path traversal attempt must be rejected with HTTP 400.
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/api/state?run=../outside", timeout=5)
        assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    # Read-only guarantee: swarm.db bytes are completely unchanged.
    assert db_file.read_bytes() == before_bytes
