"""SQLite + append-only JSONL persistence for runs, agents, lineage, scores, events, and budget."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .schemas import Agent, BudgetSnapshot, ScorePoint, SwarmConfig, SwarmRunSummary


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunStore:
    """Persists full swarm competition history to SQLite + append-only events.jsonl."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_path = self.run_dir / "swarm.db"
        self.jsonl_path = self.run_dir / "events.jsonl"
        self._conn = sqlite3.connect(str(self.sqlite_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                task_name TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                termination_reason TEXT,
                winner_id TEXT,
                best_agent_id TEXT,
                best_visible_score REAL,
                best_holdout_score REAL,
                holdout_verified INTEGER,
                config_json TEXT NOT NULL,
                summary_json TEXT
            );

            CREATE TABLE IF NOT EXISTS genomes (
                genome_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                parent_genome_id TEXT,
                version INTEGER NOT NULL,
                content_hash TEXT NOT NULL,
                genome_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS agents (
                agent_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                genome_id TEXT NOT NULL,
                status TEXT NOT NULL,
                steps INTEGER NOT NULL,
                tokens_used INTEGER NOT NULL,
                usd_used REAL NOT NULL,
                best_score REAL NOT NULL,
                holdout_score REAL,
                holdout_passed INTEGER NOT NULL DEFAULT 0,
                stagnation_windows INTEGER NOT NULL DEFAULT 0,
                consecutive_errors INTEGER NOT NULL DEFAULT 0,
                consecutive_noops INTEGER NOT NULL DEFAULT 0,
                violation INTEGER NOT NULL DEFAULT 0,
                workspace_path TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS lineage (
                agent_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                parent_id TEXT,
                root_id TEXT NOT NULL,
                generation INTEGER NOT NULL,
                island_id INTEGER NOT NULL,
                birth_tick INTEGER NOT NULL,
                death_tick INTEGER,
                death_reason TEXT,
                mutation_operator TEXT,
                mutation_diff_json TEXT
            );

            CREATE TABLE IF NOT EXISTS scores (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                tick INTEGER NOT NULL,
                step INTEGER NOT NULL,
                score REAL NOT NULL,
                best_so_far REAL NOT NULL,
                source TEXT NOT NULL,
                evidence_hash TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS budget_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                tick INTEGER NOT NULL,
                ts TEXT NOT NULL,
                tokens_used INTEGER NOT NULL,
                usd_used REAL NOT NULL,
                steps_used INTEGER NOT NULL,
                utilization_ratio REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                tick INTEGER NOT NULL,
                ts TEXT NOT NULL,
                event_type TEXT NOT NULL,
                agent_id TEXT,
                payload_json TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def start_run(self, run_id: str, task_name: str, cfg: SwarmConfig) -> None:
        self._conn.execute(
            """
            INSERT INTO runs (run_id, task_name, started_at, config_json)
            VALUES (?, ?, ?, ?)
            """,
            (run_id, task_name, _utc_now(), cfg.model_dump_json()),
        )
        self._conn.commit()
        self.log_event(run_id, 0, "run_started", None, {"task_name": task_name, "config": cfg.model_dump()})

    def upsert_agent(self, run_id: str, agent: Agent) -> None:
        g = agent.genome
        self._conn.execute(
            """
            INSERT OR REPLACE INTO genomes (genome_id, run_id, parent_genome_id, version, content_hash, genome_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (g.genome_id, run_id, g.parent_genome_id, g.version, g.content_hash(), g.model_dump_json()),
        )
        self._conn.execute(
            """
            INSERT OR REPLACE INTO agents (
                agent_id, run_id, genome_id, status, steps, tokens_used, usd_used,
                best_score, holdout_score, holdout_passed, stagnation_windows,
                consecutive_errors, consecutive_noops, violation, workspace_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                agent.agent_id,
                run_id,
                g.genome_id,
                agent.status,
                agent.steps,
                agent.tokens_used,
                agent.usd_used,
                agent.best_score,
                agent.holdout_score,
                1 if agent.holdout_passed else 0,
                agent.stagnation_windows,
                agent.consecutive_errors,
                agent.consecutive_noops,
                1 if agent.violation else 0,
                agent.workspace_path,
            ),
        )
        lin = agent.lineage
        mut_op = lin.mutation_diff.operator if lin.mutation_diff else None
        mut_json = lin.mutation_diff.model_dump_json() if lin.mutation_diff else None
        self._conn.execute(
            """
            INSERT OR REPLACE INTO lineage (
                agent_id, run_id, parent_id, root_id, generation, island_id,
                birth_tick, death_tick, death_reason, mutation_operator, mutation_diff_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                lin.agent_id,
                run_id,
                lin.parent_id,
                lin.root_id,
                lin.generation,
                lin.island_id,
                lin.birth_tick,
                lin.death_tick,
                lin.death_reason,
                mut_op,
                mut_json,
            ),
        )
        self._conn.commit()

    def record_score(self, run_id: str, agent_id: str, point: ScorePoint) -> None:
        self._conn.execute(
            """
            INSERT INTO scores (run_id, agent_id, tick, step, score, best_so_far, source, evidence_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                agent_id,
                point.tick,
                point.step,
                point.score,
                point.best_so_far,
                point.source,
                point.evidence_hash,
            ),
        )
        self._conn.commit()

    def record_budget(self, run_id: str, tick: int, snap: BudgetSnapshot) -> None:
        self._conn.execute(
            """
            INSERT INTO budget_snapshots (run_id, tick, ts, tokens_used, usd_used, steps_used, utilization_ratio)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, tick, _utc_now(), snap.tokens_used, snap.usd_used, snap.steps_used, snap.utilization_ratio),
        )
        self._conn.commit()

    def log_event(
        self,
        run_id: str,
        tick: int,
        event_type: str,
        agent_id: Optional[str],
        payload: dict[str, Any],
    ) -> None:
        ts = _utc_now()
        payload_json = json.dumps(payload, sort_keys=True, default=str)
        self._conn.execute(
            """
            INSERT INTO events (run_id, tick, ts, event_type, agent_id, payload_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (run_id, tick, ts, event_type, agent_id, payload_json),
        )
        self._conn.commit()

        record = {
            "ts": ts,
            "run_id": run_id,
            "tick": tick,
            "event_type": event_type,
            "agent_id": agent_id,
            "payload": payload,
        }
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True, default=str) + "\n")

    def finish_run(self, summary: SwarmRunSummary) -> None:
        self._conn.execute(
            """
            UPDATE runs
            SET finished_at = ?,
                termination_reason = ?,
                winner_id = ?,
                best_agent_id = ?,
                best_visible_score = ?,
                best_holdout_score = ?,
                holdout_verified = ?,
                summary_json = ?
            WHERE run_id = ?
            """,
            (
                _utc_now(),
                summary.termination_reason,
                summary.winner_id,
                summary.best_agent_id,
                summary.best_visible_score,
                summary.best_holdout_score,
                1 if summary.holdout_verified else 0,
                summary.model_dump_json(),
                summary.run_id,
            ),
        )
        self._conn.commit()
        self.log_event(
            summary.run_id,
            summary.ticks_completed,
            "run_finished",
            summary.winner_id or summary.best_agent_id,
            summary.model_dump(),
        )

    def fetch_counts(self) -> dict[str, int]:
        tables = ["runs", "genomes", "agents", "lineage", "scores", "budget_snapshots", "events"]
        counts: dict[str, int] = {}
        for tbl in tables:
            row = self._conn.execute(f"SELECT COUNT(*) AS c FROM {tbl}").fetchone()
            counts[tbl] = int(row["c"]) if row else 0
        return counts

    def close(self) -> None:
        self._conn.close()
