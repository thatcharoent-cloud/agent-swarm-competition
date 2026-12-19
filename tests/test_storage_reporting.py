"""Tests for SQLite + JSONL persistence and static Mermaid lineage report generation."""

import json
import sqlite3

from agent_swarm_competition.reporting import build_mermaid_diagram, write_lineage_report
from agent_swarm_competition.schemas import (
    Agent,
    BudgetSnapshot,
    Genome,
    Lineage,
    MutationDiff,
    ScorePoint,
    SwarmConfig,
    SwarmRunSummary,
)
from agent_swarm_competition.storage import RunStore


def test_sqlite_jsonl_and_mermaid_generation(tmp_path):
    store = RunStore(tmp_path)
    cfg = SwarmConfig()
    store.start_run("run-test", "lru_cache", cfg)

    root = Agent(
        agent_id="seed-001",
        genome=Genome(genome_id="g1", system_prompt="p", strategy="s"),
        lineage=Lineage(agent_id="seed-001", root_id="seed-001", generation=0, birth_tick=0, death_tick=8, death_reason="stagnation"),
        status="dead",
        steps=8,
        best_score=0.33,
        workspace_path=str(tmp_path / "ws1"),
    )
    clone = Agent(
        agent_id="clone-002",
        genome=Genome(genome_id="g2", version=2, parent_genome_id="g1", system_prompt="p2", strategy="s"),
        lineage=Lineage(
            agent_id="clone-002",
            parent_id="seed-001",
            root_id="seed-001",
            generation=1,
            birth_tick=4,
            mutation_diff=MutationDiff(
                operator="prompt_tweak",
                description="prompt_tweak: test",
                before_hash="aaa",
                after_hash="bbb",
                patch="+line",
            ),
        ),
        status="winner",
        steps=2,
        best_score=1.0,
        holdout_score=1.0,
        holdout_passed=True,
        workspace_path=str(tmp_path / "ws2"),
    )

    store.upsert_agent("run-test", root)
    store.upsert_agent("run-test", clone)
    store.record_score(
        "run-test",
        "clone-002",
        ScorePoint(tick=6, step=2, score=1.0, best_so_far=1.0, source="verifier", evidence_hash="ev1"),
    )
    snap = BudgetSnapshot(tokens_used=500, max_tokens=10000, usd_used=0.0, max_usd=5.0, ticks_used=6, max_ticks=20, steps_used=10, max_steps=200)
    store.record_budget("run-test", 6, snap)

    summary = SwarmRunSummary(
        run_id="run-test",
        task_name="lru_cache",
        termination_reason="winner_verified",
        ticks_completed=6,
        total_agents_created=2,
        alive_at_end=1,
        dead_at_end=1,
        winner_id="clone-002",
        best_agent_id="clone-002",
        best_visible_score=1.0,
        best_holdout_score=1.0,
        holdout_verified=True,
        total_kills=1,
        total_clones=1,
        budget=snap,
        artifacts_dir=str(tmp_path),
        sqlite_path=str(store.sqlite_path),
        jsonl_path=str(store.jsonl_path),
    )

    md_path, mmd_path = write_lineage_report(tmp_path, [root, clone], summary)
    summary.mermaid_path = str(md_path)
    store.finish_run(summary)

    counts = store.fetch_counts()
    store.close()

    assert counts["runs"] == 1
    assert counts["agents"] == 2
    assert counts["genomes"] == 2
    assert counts["lineage"] == 2
    assert counts["scores"] == 1
    assert counts["budget_snapshots"] == 1
    assert counts["events"] >= 2

    # Check JSONL valid lines
    jsonl_lines = [json.loads(ln) for ln in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(r["event_type"] == "run_started" for r in jsonl_lines)
    assert any(r["event_type"] == "run_finished" for r in jsonl_lines)

    # Check Mermaid output
    mmd = build_mermaid_diagram([root, clone])
    assert "graph TD" in mmd
    assert "seed_001 -->|prompt_tweak| clone_002" in mmd
    assert "DEAD:stagnation@t8" in mmd
    assert "WINNER" in mmd
    assert mmd_path.exists() and md_path.exists()

    # Check SQLite directly
    conn = sqlite3.connect(str(tmp_path / "swarm.db"))
    row = conn.execute("SELECT winner_id, holdout_verified FROM runs WHERE run_id='run-test'").fetchone()
    conn.close()
    assert row == ("clone-002", 1)
