"""Lightweight read-only local web dashboard for live runs and interactive lineage trees.

Serves a self-contained HTML/CSS/SVG/JS UI over Python stdlib ``http.server`` (zero
extra runtime dependencies) and opens ``swarm.db`` strictly in read-only mode so it
cannot lock or mutate an active ``SwarmOrchestrator`` run.

Usage:
    python -m agent_swarm_competition.dashboard --run-dir demo-runs --port 8765
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse


def _open_readonly_sqlite(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def _safe_json_loads(raw: Optional[str], default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def _read_jsonl_events(jsonl_path: Path, after_index: int = 0, limit: int = 500) -> list[dict[str, Any]]:
    if not jsonl_path.exists():
        return []
    events: list[dict[str, Any]] = []
    try:
        lines = jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for idx, line in enumerate(lines, start=1):
        if idx <= after_index or not line.strip():
            continue
        parsed = _safe_json_loads(line, None)
        if isinstance(parsed, dict):
            events.append(
                {
                    "id": idx,
                    "tick": int(parsed.get("tick", 0) or 0),
                    "ts": str(parsed.get("ts", "")),
                    "event_type": str(parsed.get("event_type", "unknown")),
                    "agent_id": parsed.get("agent_id"),
                    "payload": parsed.get("payload", {}),
                }
            )
        if len(events) >= limit:
            break
    return events


def _is_run_dir(path: Path) -> bool:
    return path.is_dir() and ((path / "swarm.db").exists() or (path / "events.jsonl").exists())


def discover_runs(base_dir: Path) -> list[dict[str, Any]]:
    """Return discovered run directories under base_dir (or base_dir itself if it is a run)."""
    if not base_dir.exists():
        return []
    candidates: list[Path] = []
    if _is_run_dir(base_dir):
        candidates.append(base_dir)
    else:
        for child in sorted(base_dir.iterdir()):
            if _is_run_dir(child):
                candidates.append(child)

    runs: list[dict[str, Any]] = []
    for run_path in candidates:
        name = "." if run_path.resolve() == base_dir.resolve() else run_path.name
        info: dict[str, Any] = {
            "name": name,
            "path": str(run_path),
            "task_name": None,
            "termination_reason": None,
            "status": "waiting",
        }
        db_path = run_path / "swarm.db"
        if db_path.exists():
            try:
                conn = _open_readonly_sqlite(db_path)
                try:
                    row = conn.execute(
                        "SELECT run_id, task_name, termination_reason, finished_at FROM runs ORDER BY rowid DESC LIMIT 1"
                    ).fetchone()
                    if row:
                        info["run_id"] = row["run_id"]
                        info["task_name"] = row["task_name"]
                        info["termination_reason"] = row["termination_reason"]
                        info["status"] = "finished" if row["finished_at"] else "running"
                finally:
                    conn.close()
            except sqlite3.Error:
                info["status"] = "error"
        elif (run_path / "events.jsonl").exists():
            info["status"] = "running"
        runs.append(info)
    return runs


def _resolve_target_run_dir(base_dir: Path, run_name: Optional[str]) -> Optional[Path]:
    if not base_dir.exists():
        return None
    if not run_name or run_name == ".":
        if _is_run_dir(base_dir):
            return base_dir
        discovered = discover_runs(base_dir)
        if not discovered:
            return base_dir
        return Path(discovered[-1]["path"])

    # Reject path traversal outside base_dir.
    if "/" in run_name or "\\" in run_name or run_name in ("..",):
        raise ValueError("Invalid run name")
    candidate = (base_dir / run_name).resolve()
    base_resolved = base_dir.resolve()
    if candidate.parent != base_resolved:
        raise ValueError("Run name escapes base directory")
    return candidate


def load_run_state(run_dir: Path, event_limit: int = 300) -> dict[str, Any]:
    """Load a complete read-only snapshot of a swarm run for dashboard rendering."""
    run_path = Path(run_dir)
    if not run_path.exists():
        return {
            "status": "missing",
            "run_dir": str(run_path),
            "run": None,
            "config": {},
            "summary": None,
            "metrics": {},
            "budget": {},
            "budget_history": [],
            "agents": [],
            "scores_by_agent": {},
            "events": [],
        }

    db_path = run_path / "swarm.db"
    jsonl_path = run_path / "events.jsonl"
    if not db_path.exists():
        events = _read_jsonl_events(jsonl_path, after_index=0, limit=event_limit)
        return {
            "status": "running" if events else "waiting",
            "run_dir": str(run_path),
            "run": None,
            "config": {},
            "summary": None,
            "metrics": {
                "ticks_completed": max((e["tick"] for e in events), default=0),
                "total_agents": 0,
                "alive_count": 0,
                "dead_count": 0,
                "winner_count": 0,
                "total_kills": sum(1 for e in events if e["event_type"] == "agent_killed"),
                "total_clones": sum(1 for e in events if e["event_type"] == "agent_cloned"),
                "reward_hacking_caught": sum(1 for e in events if e["event_type"] == "reward_hacking_caught"),
                "best_visible_score": 0.0,
                "best_holdout_score": None,
            },
            "budget": {},
            "budget_history": [],
            "agents": [],
            "scores_by_agent": {},
            "events": events,
        }

    conn = _open_readonly_sqlite(db_path)
    try:
        run_row = conn.execute("SELECT * FROM runs ORDER BY rowid DESC LIMIT 1").fetchone()
        run_data = dict(run_row) if run_row else None
        config = _safe_json_loads(run_data.get("config_json") if run_data else None, {})
        summary = _safe_json_loads(run_data.get("summary_json") if run_data else None, None)

        status = "waiting"
        if run_data:
            status = "finished" if run_data.get("finished_at") else "running"

        genome_rows = conn.execute("SELECT genome_id, content_hash, genome_json FROM genomes").fetchall()
        genomes = {
            row["genome_id"]: {
                "content_hash": row["content_hash"],
                "data": _safe_json_loads(row["genome_json"], {}),
            }
            for row in genome_rows
        }

        agent_rows = conn.execute(
            """
            SELECT
                a.agent_id, a.genome_id, a.status, a.steps, a.tokens_used, a.usd_used,
                a.best_score, a.holdout_score, a.holdout_passed, a.stagnation_windows,
                a.consecutive_errors, a.consecutive_noops, a.violation, a.workspace_path,
                l.parent_id, l.root_id, l.generation, l.island_id,
                l.birth_tick, l.death_tick, l.death_reason,
                l.mutation_operator, l.mutation_diff_json
            FROM agents a
            LEFT JOIN lineage l ON a.agent_id = l.agent_id
            ORDER BY COALESCE(l.generation, 0), COALESCE(l.birth_tick, 0), a.agent_id
            """
        ).fetchall()

        model_rows = conn.execute(
            "SELECT agent_id, payload_json FROM events WHERE event_type = 'agent_evaluated' ORDER BY id ASC"
        ).fetchall()
        models_by_agent: dict[str, str] = {}
        for mr in model_rows:
            pl = _safe_json_loads(mr["payload_json"], {})
            if isinstance(pl, dict) and pl.get("model"):
                models_by_agent[str(mr["agent_id"])] = str(pl["model"])

        run_resolved = run_path.resolve()
        agents: list[dict[str, Any]] = []
        for row in agent_rows:
            g_entry = genomes.get(row["genome_id"], {})
            g_data = g_entry.get("data", {})
            hp_model = (g_data.get("hyperparams") or {}).get("model") if isinstance(g_data, dict) else None
            model_name = models_by_agent.get(row["agent_id"]) or hp_model

            sol_code = ""
            ws_raw = row["workspace_path"]
            if ws_raw:
                try:
                    sol_path = (Path(ws_raw) / "solution.py").resolve()
                    if str(sol_path).startswith(str(run_resolved)) and sol_path.is_file():
                        sol_code = sol_path.read_text(encoding="utf-8", errors="replace")[:6000]
                except OSError:
                    sol_code = ""

            agents.append(
                {
                    "agent_id": row["agent_id"],
                    "genome_id": row["genome_id"],
                    "genome_hash": g_entry.get("content_hash"),
                    "genome": g_data,
                    "model": model_name,
                    "solution_code": sol_code,
                    "status": row["status"],
                    "steps": int(row["steps"]),
                    "tokens_used": int(row["tokens_used"]),
                    "usd_used": float(row["usd_used"]),
                    "best_score": float(row["best_score"]),
                    "holdout_score": float(row["holdout_score"]) if row["holdout_score"] is not None else None,
                    "holdout_passed": bool(row["holdout_passed"]),
                    "stagnation_windows": int(row["stagnation_windows"]),
                    "consecutive_errors": int(row["consecutive_errors"]),
                    "consecutive_noops": int(row["consecutive_noops"]),
                    "violation": bool(row["violation"]),
                    "workspace_path": row["workspace_path"],
                    "parent_id": row["parent_id"],
                    "root_id": row["root_id"] or row["agent_id"],
                    "generation": int(row["generation"] or 0),
                    "island_id": int(row["island_id"] or 0),
                    "birth_tick": int(row["birth_tick"] or 0),
                    "death_tick": int(row["death_tick"]) if row["death_tick"] is not None else None,
                    "death_reason": row["death_reason"],
                    "mutation_operator": row["mutation_operator"],
                    "mutation_diff": _safe_json_loads(row["mutation_diff_json"], None),
                }
            )

        score_rows = conn.execute(
            "SELECT agent_id, tick, step, score, best_so_far, source, evidence_hash FROM scores ORDER BY tick, step, id"
        ).fetchall()
        scores_by_agent: dict[str, list[dict[str, Any]]] = {}
        for row in score_rows:
            scores_by_agent.setdefault(row["agent_id"], []).append(
                {
                    "tick": int(row["tick"]),
                    "step": int(row["step"]),
                    "score": float(row["score"]),
                    "best_so_far": float(row["best_so_far"]),
                    "source": row["source"],
                    "evidence_hash": row["evidence_hash"],
                }
            )

        budget_rows = conn.execute(
            "SELECT tick, ts, tokens_used, usd_used, steps_used, utilization_ratio FROM budget_snapshots ORDER BY tick, id"
        ).fetchall()
        budget_history = [
            {
                "tick": int(row["tick"]),
                "ts": row["ts"],
                "tokens_used": int(row["tokens_used"]),
                "usd_used": float(row["usd_used"]),
                "steps_used": int(row["steps_used"]),
                "utilization_ratio": float(row["utilization_ratio"]),
            }
            for row in budget_rows
        ]
        latest_budget = budget_history[-1] if budget_history else {}
        budget = {
            "tokens_used": latest_budget.get("tokens_used", sum(a["tokens_used"] for a in agents)),
            "max_tokens": config.get("max_tokens", 0),
            "usd_used": latest_budget.get("usd_used", sum(a["usd_used"] for a in agents)),
            "max_usd": config.get("max_usd", 0.0),
            "steps_used": latest_budget.get("steps_used", sum(a["steps"] for a in agents)),
            "max_steps": config.get("max_total_steps", 0),
            "ticks_used": latest_budget.get("tick", 0),
            "max_ticks": config.get("max_ticks", 0),
            "utilization_ratio": latest_budget.get("utilization_ratio", 0.0),
        }

        event_rows = conn.execute(
            "SELECT id, tick, ts, event_type, agent_id, payload_json FROM events ORDER BY id DESC LIMIT ?",
            (max(1, min(event_limit, 2000)),),
        ).fetchall()
        events = [
            {
                "id": int(row["id"]),
                "tick": int(row["tick"]),
                "ts": row["ts"],
                "event_type": row["event_type"],
                "agent_id": row["agent_id"],
                "payload": _safe_json_loads(row["payload_json"], {}),
            }
            for row in reversed(event_rows)
        ]

        counts_row = conn.execute(
            """
            SELECT
                SUM(CASE WHEN event_type = 'agent_killed' THEN 1 ELSE 0 END) AS kills,
                SUM(CASE WHEN event_type = 'agent_cloned' THEN 1 ELSE 0 END) AS clones,
                SUM(CASE WHEN event_type = 'reward_hacking_caught' THEN 1 ELSE 0 END) AS hacks,
                MAX(tick) AS max_tick
            FROM events
            """
        ).fetchone()

        ticks_completed = int((summary or {}).get("ticks_completed", counts_row["max_tick"] or 0))
        best_visible = max((a["best_score"] for a in agents), default=0.0)
        holdouts = [a["holdout_score"] for a in agents if a["holdout_score"] is not None]
        best_holdout = max(holdouts) if holdouts else None

        task_name = run_data.get("task_name") if run_data else None
        task_info: dict[str, Any] = {"name": task_name, "title": task_name or "Unknown Task", "goal": "", "rubric": ""}
        if task_name:
            try:
                from .benchmarks import BENCHMARKS

                spec = BENCHMARKS.get(task_name)
                if spec is not None:
                    task_info = {
                        "name": spec.name,
                        "title": spec.title,
                        "goal": spec.goal_text,
                        "rubric": spec.rubric,
                        "visible_cases": len(spec.visible_cases),
                        "holdout_cases": len(spec.holdout_cases),
                    }
            except Exception:
                pass

        metrics = {
            "ticks_completed": ticks_completed,
            "total_agents": len(agents),
            "alive_count": sum(1 for a in agents if a["status"] == "alive"),
            "dead_count": sum(1 for a in agents if a["status"] == "dead"),
            "winner_count": sum(1 for a in agents if a["status"] == "winner"),
            "total_kills": int(counts_row["kills"] or 0),
            "total_clones": int(counts_row["clones"] or 0),
            "reward_hacking_caught": int(counts_row["hacks"] or 0),
            "best_visible_score": best_visible,
            "best_holdout_score": best_holdout,
        }

        return {
            "status": status,
            "run_dir": str(run_path),
            "run": {
                "run_id": run_data.get("run_id") if run_data else None,
                "task_name": run_data.get("task_name") if run_data else None,
                "started_at": run_data.get("started_at") if run_data else None,
                "finished_at": run_data.get("finished_at") if run_data else None,
                "termination_reason": run_data.get("termination_reason") if run_data else None,
                "winner_id": run_data.get("winner_id") if run_data else None,
                "best_agent_id": run_data.get("best_agent_id") if run_data else None,
                "holdout_verified": bool(run_data.get("holdout_verified")) if run_data else False,
            },
            "config": config,
            "task": task_info,
            "summary": summary,
            "metrics": metrics,
            "budget": budget,
            "budget_history": budget_history,
            "agents": agents,
            "scores_by_agent": scores_by_agent,
            "events": events,
        }
    finally:
        conn.close()


def _backtest_cases_for_run(run_dir: Path, task_name: str) -> list[dict[str, Any]]:
    """Return the visible + hidden backtest price series for a trading run."""
    from .benchmarks import CASES, _gen_noisy_series

    if "hard_live_quant_demo" in str(run_dir.name):
        return [
            {"case_id": "noisy_chop_bull", "is_holdout": False, "fee_bps": 15.0,
             "prices": _gen_noisy_series(140, [(0, 0.002, 0.010), (50, -0.001, 0.013), (95, 0.005, 0.009)], seed=101)},
            {"case_id": "vol_spike_flip", "is_holdout": False, "fee_bps": 15.0,
             "prices": _gen_noisy_series(150, [(0, 0.004, 0.009), (60, -0.006, 0.016), (110, 0.003, 0.012)], seed=202)},
            {"case_id": "oos_whipsaw_crash", "is_holdout": True, "fee_bps": 15.0,
             "prices": _gen_noisy_series(160, [(0, -0.004, 0.011), (45, 0.006, 0.011), (90, -0.007, 0.015), (130, 0.004, 0.010)], seed=303)},
            {"case_id": "oos_bear_rally", "is_holdout": True, "fee_bps": 15.0,
             "prices": _gen_noisy_series(160, [(0, -0.005, 0.012), (70, 0.005, 0.012), (120, -0.003, 0.013)], seed=404)},
        ]

    spec_cases = CASES.get(task_name)
    if not spec_cases:
        return []
    out: list[dict[str, Any]] = []
    for is_holdout, key in ((False, "visible"), (True, "holdout")):
        for c in spec_cases.get(key, ()):
            prices = list(c.inputs.get("prices", []))
            if len(prices) >= 2:
                out.append(
                    {
                        "case_id": c.case_id,
                        "is_holdout": is_holdout,
                        "fee_bps": float(c.inputs.get("fee_bps", 5.0)),
                        "prices": prices,
                    }
                )
    return out


def compute_agent_backtest_timeline(run_dir: Path, agent_id: str) -> dict[str, Any]:
    """Run an agent's saved solution.py inside LocalSubprocessSandbox (never exec in-process)
    to extract daily BUY/HOLD/SELL signals, $10,000 equity curve, Buy & Hold baseline, and trade log.
    """
    import asyncio
    from .benchmarks import WORKER_SOURCE, _eval_backtest_metrics, _parse_worker_outputs
    from .sandbox import LocalSubprocessSandbox

    if not agent_id or "/" in agent_id or "\\" in agent_id or ".." in agent_id:
        raise ValueError("Invalid agent_id")

    state = load_run_state(run_dir)
    task_name = str((state.get("run") or {}).get("task_name") or "")
    if task_name not in ("strategy_backtest", "strategy_backtest_v2"):
        return {"supported": False, "reason": "Not a trading strategy benchmark.", "charts": []}

    agent = next((a for a in state.get("agents", []) if a["agent_id"] == agent_id), None)
    if agent is None:
        return {"supported": True, "agent_id": agent_id, "error": "Agent not found", "charts": []}

    sol_code = agent.get("solution_code") or ""
    if not sol_code.strip():
        return {"supported": True, "agent_id": agent_id, "error": "No solution.py submitted", "charts": []}

    cases = _backtest_cases_for_run(Path(run_dir), task_name)
    if not cases:
        return {"supported": True, "agent_id": agent_id, "error": "No price series available", "charts": []}

    # Run inside isolated subprocess sandbox (never exec untrusted code inside dashboard server).
    request = {
        "task": task_name,
        "cases": [{"case_id": c["case_id"], "prices": c["prices"]} for c in cases],
    }
    sbx = LocalSubprocessSandbox()
    res = asyncio.run(
        sbx.run_python(
            {"solution.py": sol_code, "worker.py": WORKER_SOURCE},
            "worker.py",
            timeout_sec=5.0,
            stdin_data=json.dumps(request).encode("utf-8"),
        )
    )
    outputs, problem = _parse_worker_outputs(res.stdout)
    if outputs is None:
        return {
            "supported": True,
            "agent_id": agent_id,
            "error": problem or f"Execution failed (exit={res.exit_code})",
            "charts": [],
        }

    charts: list[dict[str, Any]] = []
    for c in cases:
        raw = outputs.get(c["case_id"]) or {}
        out = raw.get("output") if isinstance(raw, dict) else None
        if not isinstance(out, dict) or not out.get("ok"):
            charts.append(
                {
                    "case_id": c["case_id"],
                    "is_holdout": c["is_holdout"],
                    "fee_bps": c["fee_bps"],
                    "error": str(out.get("error") if isinstance(out, dict) else raw.get("import_error") or "failed"),
                }
            )
            continue

        prices = c["prices"]
        signals = [max(-1.0, min(1.0, float(s))) for s in out.get("signals", [])]
        metrics = _eval_backtest_metrics(prices, signals, fee_bps=c["fee_bps"])
        fee = c["fee_bps"] / 10000.0
        eq = [10000.0]
        bh = [10000.0]
        prev_pos = 0.0
        trades: list[dict[str, Any]] = []

        def _regime(pos: float) -> str:
            if pos > 0.05:
                return "BUY"
            if pos < -0.05:
                return "SELL"
            return "HOLD"

        prev_regime = "HOLD"
        for t in range(len(prices) - 1):
            pos = signals[t] if t < len(signals) else 0.0
            turn = abs(pos - prev_pos)
            bar_ret = (prices[t + 1] - prices[t]) / max(1e-9, prices[t])
            net = pos * bar_ret - fee * turn
            eq.append(round(eq[-1] * max(1e-9, 1.0 + net), 2))
            bh.append(round(bh[-1] * max(1e-9, 1.0 + bar_ret), 2))
            reg = _regime(pos)
            if reg != prev_regime:
                trades.append(
                    {
                        "day": t,
                        "price": round(prices[t], 2),
                        "action": reg,
                        "from_pos": round(prev_pos, 2),
                        "to_pos": round(pos, 2),
                    }
                )
                prev_regime = reg
            prev_pos = pos

        charts.append(
            {
                "case_id": c["case_id"],
                "is_holdout": c["is_holdout"],
                "fee_bps": c["fee_bps"],
                "prices": [round(p, 2) for p in prices],
                "signals": [round(s, 3) for s in signals],
                "equity": eq,
                "buy_hold_equity": bh,
                "trades": trades[:60],
                "trade_count": len(trades),
                "metrics": {
                    "total_return": round(metrics["total_return"], 5),
                    "pnl_usd": round(10000.0 * metrics["total_return"], 2),
                    "sharpe": round(metrics["sharpe"], 2),
                    "max_drawdown": round(metrics["max_drawdown"], 5),
                    "turnover": round(metrics["turnover"], 2),
                },
            }
        )

    return {"supported": True, "agent_id": agent_id, "task_name": task_name, "charts": charts}


def load_events_after(run_dir: Path, after_id: int = 0, limit: int = 200) -> list[dict[str, Any]]:
    """Return events with id > after_id from swarm.db (read-only) or events.jsonl fallback."""
    db_path = Path(run_dir) / "swarm.db"
    if not db_path.exists():
        return _read_jsonl_events(Path(run_dir) / "events.jsonl", after_index=after_id, limit=limit)
    conn = _open_readonly_sqlite(db_path)
    try:
        rows = conn.execute(
            "SELECT id, tick, ts, event_type, agent_id, payload_json FROM events WHERE id > ? ORDER BY id ASC LIMIT ?",
            (max(0, int(after_id)), max(1, min(int(limit), 1000))),
        ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "tick": int(row["tick"]),
                "ts": row["ts"],
                "event_type": row["event_type"],
                "agent_id": row["agent_id"],
                "payload": _safe_json_loads(row["payload_json"], {}),
            }
            for row in rows
        ]
    finally:
        conn.close()


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Swarm Competition — Live Lineage Dashboard</title>
<style>
  :root {
    --bg: #080b12; --panel: #0f1420; --panel2: #131929; --border: rgba(148, 163, 184, 0.14); --text: #edf2f7;
    --muted: #8b9bb4; --accent: #38bdf8; --green: #34d399; --red: #fb7185;
    --amber: #fbbf24; --cyan: #2dd4bf; --violet: #a78bfa;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: radial-gradient(circle at 12% 0%, #102033 0%, #080b12 42%); color: var(--text); font-size: 13px; }
  header { display: flex; align-items: center; justify-content: space-between; padding: 11px 20px; border-bottom: 1px solid var(--border); background: rgba(15, 20, 32, 0.88); backdrop-filter: blur(10px); gap: 12px; flex-wrap: wrap; position: sticky; top: 0; z-index: 20; }
  header h1 { margin: 0; font-size: 15px; font-weight: 600; display: flex; align-items: center; gap: 8px; letter-spacing: -0.01em; }
  .badge { font-size: 11px; padding: 2px 9px; border-radius: 999px; border: 1px solid var(--border); background: rgba(30, 41, 59, 0.8); }
  .badge.running { border-color: var(--cyan); color: var(--cyan); }
  .badge.finished { border-color: var(--green); color: var(--green); }
  .badge.waiting, .badge.missing { border-color: var(--amber); color: var(--amber); }
  .controls { display: flex; align-items: center; gap: 8px; }
  select, button { background: #161d2e; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 11px; font-size: 12px; cursor: pointer; transition: border-color 0.15s; }
  button:hover, select:hover { border-color: var(--cyan); }
  main { padding: 16px 20px; display: grid; gap: 14px; max-width: 1520px; margin: 0 auto; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; }
  .card { background: linear-gradient(180deg, rgba(19,25,41,0.92), rgba(13,18,29,0.95)); border: 1px solid var(--border); border-radius: 12px; padding: 14px; box-shadow: 0 8px 24px rgba(0,0,0,0.28); }
  .kpi-label { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; }
  .kpi-value { font-size: 26px; font-weight: 600; margin-top: 6px; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }
  .bt-grid { display: grid; grid-template-columns: 1.5fr 1fr; gap: 14px; }
  @media (max-width: 1024px) { .bt-grid { grid-template-columns: 1fr; } }
  .bt-stats { display: flex; flex-wrap: wrap; gap: 8px; margin: 8px 0 10px; }
  .bt-stat { background: #0a0f1a; border: 1px solid var(--border); border-radius: 8px; padding: 5px 10px; font-size: 11px; font-variant-numeric: tabular-nums; }
  .bt-stat strong { font-size: 13px; margin-left: 4px; }
  .trades-box { max-height: 145px; overflow: auto; font-size: 11px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #0a0f1a; border: 1px solid var(--border); border-radius: 8px; padding: 4px 8px; }
  .trade-row { display: flex; justify-content: space-between; padding: 3px 0; border-bottom: 1px solid rgba(148,163,184,0.08); }
  .act-BUY { color: var(--green); font-weight: 600; }
  .act-SELL { color: var(--red); font-weight: 600; }
  .act-HOLD { color: var(--muted); }
  .bars { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }
  .bar-track { height: 8px; background: #21262d; border-radius: 999px; overflow: hidden; margin-top: 6px; }
  .bar-fill { height: 100%; background: var(--accent); transition: width 0.25s ease; }
  .bar-fill.warn { background: var(--amber); }
  .bar-fill.crit { background: var(--red); }
  .grid-2 { display: grid; grid-template-columns: 2fr 1fr; gap: 14px; }
  @media (max-width: 1024px) { .grid-2 { grid-template-columns: 1fr; } }
  .panel-title { font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); margin: 0 0 10px; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  #lineage-wrap { overflow: auto; min-height: 260px; max-height: 440px; background: #0b0f14; border: 1px solid var(--border); border-radius: 6px; }
  .node rect { cursor: pointer; stroke-width: 1.5; }
  .node.selected rect { stroke: var(--accent) !important; stroke-width: 3; }
  .node text { pointer-events: none; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 500; }
  tr.clickable:hover { background: #1f2630; cursor: pointer; }
  pre { background: #0b0f14; border: 1px solid var(--border); border-radius: 6px; padding: 8px; overflow: auto; max-height: 180px; margin: 6px 0; font-size: 11px; white-space: pre-wrap; }
  .legend { display: flex; gap: 12px; flex-wrap: wrap; font-size: 11px; color: var(--muted); margin-bottom: 8px; align-items: center; }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 4px; vertical-align: -1px; }
  .story { background: #131d2b; border: 1px solid #2b4162; border-radius: 8px; padding: 10px 14px; font-size: 13px; line-height: 1.5; }
  .story strong { color: #fff; }
  .challenge-grid { display: grid; grid-template-columns: 1.2fr 1.8fr; gap: 14px; }
  @media (max-width: 1024px) { .challenge-grid { grid-template-columns: 1fr; } }
  .loop-strip { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
  .loop-step { font-size: 11px; padding: 3px 8px; border-radius: 6px; background: #0b0f14; border: 1px solid var(--border); color: var(--muted); }
  .loop-step strong { color: var(--text); }
  .race-lane { display: grid; grid-template-columns: 118px 1fr 110px; align-items: center; gap: 10px; padding: 4px 0; cursor: pointer; }
  .race-lane:hover { background: #1f2630; border-radius: 6px; }
  .race-track { position: relative; height: 20px; background: #0b0f14; border: 1px solid var(--border); border-radius: 999px; overflow: hidden; }
  .race-fill { height: 100%; border-radius: 999px; transition: width 0.3s ease; }
  .race-fill.winner { background: linear-gradient(90deg, #1f6feb, #3fb950); }
  .race-fill.alive { background: linear-gradient(90deg, #1f6feb, #39c5cf); }
  .race-fill.dead { background: #6e2f33; }
  .race-fill.hack { background: linear-gradient(90deg, #9e6a03, #d29922); }
  .race-gate { position: absolute; right: 0; top: 0; bottom: 0; width: 22px; background: rgba(255,255,255,0.06); border-left: 2px dashed #484f58; display: flex; align-items: center; justify-content: center; font-size: 11px; }
  .race-note { font-size: 11px; text-align: right; color: var(--muted); white-space: nowrap; }
  .pill { display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 10px; border: 1px solid var(--border); background: #21262d; color: var(--muted); margin-left: 4px; }
  .events { max-height: 260px; overflow: auto; font-size: 12px; }
  .evt { padding: 5px 6px; border-bottom: 1px solid #21262d; display: flex; gap: 8px; align-items: baseline; }
  .evt-type { min-width: 115px; font-weight: 600; font-size: 11px; }
  .t-agent_killed { color: var(--red); }
  .t-agent_cloned { color: var(--cyan); }
  .t-agent_migrated { color: #a371f7; }
  .t-reward_hacking_caught { color: var(--amber); }
  .t-holdout_verified, .t-run_finished { color: var(--green); }
  .chips { display: flex; gap: 6px; flex-wrap: wrap; }
  .chip { padding: 2px 8px; border-radius: 999px; font-size: 11px; background: #21262d; border: 1px solid var(--border); cursor: pointer; }
  .chip.active { border-color: var(--accent); color: var(--accent); }
  .muted { color: var(--muted); }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
</style>
</head>
<body>
<header>
  <h1>Swarm Lineage Dashboard <span id="status-badge" class="badge waiting">loading</span> <span id="run-meta" class="muted mono"></span></h1>
  <div class="controls">
    <select id="run-select" title="Select run"></select>
    <button id="toggle-live">Pause</button>
    <button id="refresh-now">Refresh</button>
  </div>
</header>
<main>
  <section id="story" class="story">Loading run summary...</section>
  <section class="challenge-grid">
    <div class="card">
      <div class="panel-title"><span>What They Are Competing On</span><span id="task-badge" class="pill mono">task</span></div>
      <div id="challenge-body" class="muted">Select a run to see the challenge goal and anti-cheat test gates.</div>
      <div class="loop-strip">
        <span class="loop-step"><strong>1.</strong> Write Python</span>
        <span class="loop-step"><strong>2.</strong> Visible tests</span>
        <span class="loop-step"><strong>3.</strong> Hidden gate</span>
        <span class="loop-step"><strong>4.</strong> Cut &amp; clone</span>
      </div>
    </div>
    <div class="card">
      <div class="panel-title"><span>Competition Race Track</span><span class="muted">0% → 100% visible + 🔒 hidden test gate</span></div>
      <div id="race-board"><div class="muted">No agents yet.</div></div>
    </div>
  </section>
  <section class="kpis" id="kpis"></section>
  <section class="bars" id="bars"></section>
  <section id="trading-card" class="card" style="display:none">
    <div class="panel-title">
      <span>Trading Timeline — Buy / Hold / Sell Decisions (<span id="bt-agent-label" class="mono" style="color:var(--cyan)">-</span>)</span>
      <div class="chips" id="bt-chart-tabs"></div>
    </div>
    <div id="bt-status" class="muted">Select an agent to load its day-by-day trading timeline.</div>
    <div id="bt-content" style="display:none">
      <div class="bt-stats" id="bt-stats"></div>
      <div class="bt-grid">
        <div>
          <div class="kpi-label" style="margin-bottom:4px">Price &amp; Signals (<span style="color:var(--green)">▲ BUY</span> · <span style="color:var(--muted)">• HOLD</span> · <span style="color:var(--red)">▼ SELL</span>)</div>
          <svg id="bt-price-svg" width="100%" height="230" viewBox="0 0 760 230" style="background:#0a0f1a;border:1px solid var(--border);border-radius:8px"></svg>
        </div>
        <div>
          <div class="kpi-label" style="margin-bottom:4px">$10,000 Account Growth (<span style="color:var(--cyan)">AI Strategy</span> vs <span style="color:var(--muted)">Buy &amp; Hold</span>)</div>
          <svg id="bt-eq-svg" width="100%" height="150" viewBox="0 0 480 150" style="background:#0a0f1a;border:1px solid var(--border);border-radius:8px"></svg>
          <div class="kpi-label" style="margin:6px 0 3px">Position Changes (<span id="bt-trade-count">0</span>)</div>
          <div class="trades-box" id="bt-trades"></div>
        </div>
      </div>
    </div>
  </section>
  <section class="grid-2">
    <div class="card">
      <div class="panel-title"><span>Interactive Lineage Tree</span><span class="muted">Click any box to see details</span></div>
      <div class="legend">
        <span><span class="dot" style="background:#12261e;border:1px solid #3fb950"></span>Winner (passed hidden tests)</span>
        <span><span class="dot" style="background:#12232c;border:1px solid #39c5cf"></span>Still competing</span>
        <span><span class="dot" style="background:#2d1619;border:1px solid #f85149"></span>Eliminated</span>
        <span><span class="dot" style="background:#2e2212;border:1px solid #d29922"></span>Rule violation</span>
        <span><span class="pill">I0 / I1</span>Island niche</span>
      </div>
      <div id="lineage-wrap"><svg id="lineage-svg" width="800" height="280"></svg></div>
    </div>
    <div class="card">
      <div class="panel-title"><span>Agent Inspector</span><span id="inspector-id" class="mono muted">none selected</span></div>
      <div id="inspector"><div class="muted">Click a node in the lineage tree or a row in the table.</div></div>
    </div>
  </section>
  <section class="grid-2">
    <div class="card">
      <div class="panel-title"><span>Score Progression</span><span class="muted">Best-so-far per tick</span></div>
      <svg id="score-svg" width="100%" height="200" viewBox="0 0 700 200"></svg>
    </div>
    <div class="card">
      <div class="panel-title"><span>Events</span><div class="chips" id="event-chips"></div></div>
      <div class="events" id="events-list"></div>
    </div>
  </section>
  <section class="card">
    <div class="panel-title"><span>Agents</span><span class="muted" id="agent-count"></span></div>
    <div style="overflow:auto">
      <table>
        <thead><tr><th>Agent</th><th>Root</th><th>Island</th><th>Gen</th><th>How Created</th><th>Steps</th><th>Best Score</th><th>Hidden Tests</th><th>Tokens</th><th>Status</th><th>Eliminated Reason</th></tr></thead>
        <tbody id="agents-tbody"></tbody>
      </table>
    </div>
  </section>
</main>
<script>
let live = true;
let selectedRun = "";
let selectedAgentId = null;
let eventFilter = "all";
let lastState = null;
let btCacheKey = "";
let btData = null;
let btCaseIdx = 0;

const EVENT_FILTERS = ["all", "agent_killed", "agent_cloned", "agent_migrated", "reward_hacking_caught", "holdout_verified"];
const OP_LABELS = {
  seed: "Initial seed",
  prompt_tweak: "Prompt tweak",
  strategy_branch: "New strategy",
  skill_toggle: "Skill change",
  hyperparam_perturb: "Tuning",
  memory_prune: "Memory trim",
  crossover: "Crossover (A×B)",
  self_improve: "Self-improve",
};
const DEATH_LABELS = {
  stagnation: "No progress",
  stall_timeout: "Stalled",
  error_limit: "Too many errors",
  violation: "Rule violation",
  max_steps_exceeded: "Step cap",
  budget: "Budget hit",
  run_end: "Run ended",
  replaced: "Replaced",
};
const EVT_LABELS = {
  all: "All",
  agent_killed: "Eliminated",
  agent_cloned: "Cloned",
  agent_migrated: "Migrated",
  reward_hacking_caught: "Shortcut caught",
  holdout_verified: "Hidden check",
  agent_evaluated: "Scored",
  agent_spawned: "Spawned",
  tick_started: "Round started",
  run_started: "Run started",
  run_finished: "Finished",
};
function shortModel(m) {
  if (!m) return "";
  const s = String(m).split("/").pop();
  if (s.includes("gemini")) return "gemini";
  if (s.includes("deepseek")) return "deepseek";
  return s.slice(0, 12);
}
function opLabel(op) { return OP_LABELS[op] || op || "Seed"; }
function deathLabel(r) { return DEATH_LABELS[r] || r || "-"; }
function evtLabel(t) { return EVT_LABELS[t] || t; }
function evtSentence(e) {
  const p = e.payload || {};
  const who = e.agent_id ? `<strong class="mono">${esc(e.agent_id)}</strong>` : "Swarm";
  if (e.event_type === "agent_killed") return `${who} removed — ${esc(deathLabel(p.reason))} (best ${Number(p.best_score || 0).toFixed(2)})`;
  if (e.event_type === "agent_cloned") {
    const mate = p.secondary_parent_id ? ` × <span class="mono">${esc(p.secondary_parent_id)}</span>` : "";
    return `${who} branched from <span class="mono">${esc(p.parent_id || "?")}</span>${mate} via <em>${esc(opLabel(p.operator))}</em>`;
  }
  if (e.event_type === "agent_migrated") return `${who} moved Island ${p.from_island} → Island ${p.to_island}`;
  if (e.event_type === "reward_hacking_caught") return `${who} passed visible tests but failed hidden tests (${Number(p.holdout_score || 0).toFixed(2)})`;
  if (e.event_type === "holdout_verified") return `${who} hidden test check: ${p.holdout_passed ? "PASSED" : "FAILED"} (${Number(p.holdout_score || 0).toFixed(2)})`;
  if (e.event_type === "agent_evaluated") return `${who} scored ${Number(p.score || 0).toFixed(2)} (best ${Number(p.best_score || 0).toFixed(2)})`;
  if (e.event_type === "agent_spawned") return `${who} joined Island ${p.island_id ?? 0}`;
  if (e.event_type === "tick_started") return `${p.alive_count ?? "?"} agents competing this round`;
  if (e.event_type === "run_finished") return `Run ended: ${esc(p.termination_reason || "done")}`;
  return `${who} ${esc(JSON.stringify(p).slice(0, 90))}`;
}

function esc(s) {
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function fmtUsd(v) { return "$" + Number(v || 0).toFixed(4); }

async function fetchRuns() {
  const res = await fetch("/api/runs");
  const data = await res.json();
  const sel = document.getElementById("run-select");
  const runs = data.runs || [];
  if (!selectedRun && runs.length) selectedRun = runs[runs.length - 1].name;
  sel.innerHTML = runs.length
    ? runs.map(r => `<option value="${esc(r.name)}" ${r.name === selectedRun ? "selected" : ""}>${esc(r.name)} (${esc(r.task_name || r.status)})</option>`).join("")
    : `<option value="">no runs found</option>`;
}

async function fetchState() {
  const q = selectedRun ? "?run=" + encodeURIComponent(selectedRun) : "";
  const res = await fetch("/api/state" + q);
  if (!res.ok) return;
  lastState = await res.json();
  render(lastState);
}

function barHtml(label, used, max, fmt) {
  const ratio = max > 0 ? Math.min(1, used / max) : 0;
  const pct = (ratio * 100).toFixed(1);
  const cls = ratio >= 0.8 ? "crit" : ratio >= 0.6 ? "warn" : "";
  return `<div class="card"><div class="kpi-label">${esc(label)} <span class="mono" style="float:right">${fmt(used)} / ${fmt(max)} (${pct}%)</span></div><div class="bar-track"><div class="bar-fill ${cls}" style="width:${pct}%"></div></div></div>`;
}

function render(s) {
  const badge = document.getElementById("status-badge");
  badge.textContent = s.status;
  badge.className = "badge " + s.status;
  const run = s.run || {};
  document.getElementById("run-meta").textContent = run.run_id ? `${run.run_id} | ${run.task_name || ""} | ${run.termination_reason || "in progress"}` : s.run_dir;

  const m = s.metrics || {};
  const b = s.budget || {};
  const islands = new Set((s.agents || []).map(a => a.island_id)).size;
  const storyEl = document.getElementById("story");
  if (!run.run_id) {
    storyEl.innerHTML = "Waiting for run data. Start a competition with <code>--out demo-runs/my_run</code> and this page will update automatically every 2 seconds.";
  } else {
    const winTxt = run.winner_id
      ? `<strong>${esc(run.winner_id)}</strong> solved <strong>${esc(run.task_name)}</strong> and passed all hidden tests in <strong>${m.ticks_completed} round${m.ticks_completed === 1 ? "" : "s"}</strong>.`
      : `Task <strong>${esc(run.task_name)}</strong> is <strong>${esc(s.status)}</strong> (${m.ticks_completed} round${m.ticks_completed === 1 ? "" : "s"}, best score <strong>${Number(m.best_visible_score || 0).toFixed(2)}</strong>).`;
    const hackTxt = m.reward_hacking_caught ? ` Caught <strong>${m.reward_hacking_caught}</strong> shortcut attempt${m.reward_hacking_caught === 1 ? "" : "s"} with hidden tests.` : "";
    storyEl.innerHTML = `${winTxt} ${m.total_agents ?? 0} agents competed across ${islands || 1} island${islands === 1 ? "" : "s"} (${m.total_kills ?? 0} eliminated, ${m.total_clones ?? 0} cloned).${hackTxt} Spent <strong>${fmtUsd(b.usd_used || 0)}</strong> (${Number(b.tokens_used || 0).toLocaleString()} tokens).`;
  }
  document.getElementById("kpis").innerHTML = [
    ["Rounds", m.ticks_completed ?? 0],
    ["Alive / Out", `${m.alive_count ?? 0} / ${m.dead_count ?? 0}`],
    ["Eliminated / Cloned", `${m.total_kills ?? 0} / ${m.total_clones ?? 0}`],
    ["Shortcuts Caught", m.reward_hacking_caught ?? 0],
    ["Best Score", Number(m.best_visible_score || 0).toFixed(4)],
    ["Hidden Tests", m.best_holdout_score != null ? Number(m.best_holdout_score).toFixed(4) : "n/a"],
  ].map(([l, v]) => `<div class="card"><div class="kpi-label">${esc(l)}</div><div class="kpi-value">${esc(v)}</div></div>`).join("");

  document.getElementById("bars").innerHTML =
    barHtml("Tokens", b.tokens_used || 0, b.max_tokens || 0, v => Number(v).toLocaleString()) +
    barHtml("USD", b.usd_used || 0, b.max_usd || 0, fmtUsd) +
    barHtml("Steps", b.steps_used || 0, b.max_steps || 0, v => String(v)) +
    barHtml("Utilization", Math.round((b.utilization_ratio || 0) * 100), 100, v => v + "%");

  const agents = s.agents || [];
  if (!selectedAgentId && agents.length) {
    const winner = agents.find(a => a.status === "winner");
    selectedAgentId = (winner || agents[0]).agent_id;
  }
  renderChallenge(s.task || {}, agents);
  renderLineage(agents);
  renderInspector(agents.find(a => a.agent_id === selectedAgentId), s.scores_by_agent || {});
  renderScores(agents, s.scores_by_agent || {});
  renderEvents(s.events || []);
  renderAgentsTable(agents);
  maybeLoadBacktest(s);
}

async function maybeLoadBacktest(s) {
  const card = document.getElementById("trading-card");
  const taskName = (s.run || {}).task_name || "";
  if (taskName !== "strategy_backtest" && taskName !== "strategy_backtest_v2") {
    card.style.display = "none";
    return;
  }
  card.style.display = "block";
  const agentId = selectedAgentId;
  document.getElementById("bt-agent-label").textContent = agentId || "none";
  if (!agentId) return;
  const key = (selectedRun || ".") + "::" + agentId;
  if (btCacheKey === key && btData) {
    renderBacktest(btData);
    return;
  }
  btCacheKey = key;
  document.getElementById("bt-status").style.display = "block";
  document.getElementById("bt-status").textContent = "Running sandboxed backtest timeline for " + agentId + "...";
  document.getElementById("bt-content").style.display = "none";
  const q = "?run=" + encodeURIComponent(selectedRun || ".") + "&agent=" + encodeURIComponent(agentId);
  const res = await fetch("/api/backtest" + q);
  if (!res.ok || btCacheKey !== key) return;
  btData = await res.json();
  btCaseIdx = 0;
  renderBacktest(btData);
}

function renderBacktest(data) {
  const statusEl = document.getElementById("bt-status");
  const contentEl = document.getElementById("bt-content");
  if (!data || data.error || !(data.charts || []).length) {
    statusEl.style.display = "block";
    statusEl.textContent = (data && data.error) ? ("Timeline unavailable: " + data.error) : "No backtest charts available.";
    contentEl.style.display = "none";
    return;
  }
  statusEl.style.display = "none";
  contentEl.style.display = "block";
  const tabsEl = document.getElementById("bt-chart-tabs");
  tabsEl.innerHTML = data.charts.map((c, idx) =>
    `<span class="chip ${idx === btCaseIdx ? "active" : ""}" data-idx="${idx}">${c.is_holdout ? "🔒 " : ""}${esc(c.case_id)}</span>`
  ).join("");
  tabsEl.querySelectorAll(".chip").forEach(el => {
    el.addEventListener("click", () => { btCaseIdx = Number(el.getAttribute("data-idx")); renderBacktest(data); });
  });
  const c = data.charts[btCaseIdx] || data.charts[0];
  if (c.error) {
    document.getElementById("bt-stats").innerHTML = `<div class="bt-stat" style="color:var(--red)">Chart error: ${esc(c.error)}</div>`;
    document.getElementById("bt-price-svg").innerHTML = "";
    document.getElementById("bt-eq-svg").innerHTML = "";
    document.getElementById("bt-trades").innerHTML = "";
    return;
  }
  const m = c.metrics || {};
  const pnlCol = (m.pnl_usd || 0) >= 0 ? "var(--green)" : "var(--red)";
  document.getElementById("bt-stats").innerHTML =
    `<div class="bt-stat">Return <strong style="color:${pnlCol}">${((m.total_return || 0)*100).toFixed(2)}%</strong></div>` +
    `<div class="bt-stat">P&amp;L ($10k) <strong style="color:${pnlCol}">${(m.pnl_usd >= 0 ? "+" : "")}$${Number(m.pnl_usd || 0).toFixed(2)}</strong></div>` +
    `<div class="bt-stat">Sharpe <strong>${Number(m.sharpe || 0).toFixed(2)}</strong></div>` +
    `<div class="bt-stat">Max Drop <strong>${((m.max_drawdown || 0)*100).toFixed(2)}%</strong></div>` +
    `<div class="bt-stat">Turnover <strong>${Number(m.turnover || 0).toFixed(1)}</strong></div>` +
    `<div class="bt-stat">Fees <strong>${c.fee_bps} bps</strong></div>`;

  // Price + BUY/HOLD/SELL Timeline SVG
  const ps = c.prices || [], sigs = c.signals || [];
  const W = 760, H = 230, padL = 44, padR = 14, padT = 18, padB = 34;
  const minP = Math.min(...ps), maxP = Math.max(...ps), spanP = Math.max(1e-6, maxP - minP);
  const px = i => padL + (i / Math.max(1, ps.length - 1)) * (W - padL - padR);
  const py = p => (H - padB - 14) - ((p - minP) / spanP) * (H - padT - padB - 14);
  const linePts = ps.map((p, i) => `${px(i).toFixed(1)},${py(p).toFixed(1)}`).join(" ");
  const areaPts = `${px(0).toFixed(1)},${H-padB-14} ${linePts} ${px(ps.length-1).toFixed(1)},${H-padB-14}`;
  const ribbonW = Math.max(1.5, (W - padL - padR) / Math.max(1, sigs.length));
  const ribbon = sigs.map((s, i) => {
    const col = s > 0.05 ? "#34d399" : s < -0.05 ? "#fb7185" : "#334155";
    return `<rect x="${px(i).toFixed(1)}" y="${H-22}" width="${(ribbonW+0.5).toFixed(1)}" height="8" fill="${col}" opacity="0.85"/>`;
  }).join("");
  const markers = (c.trades || []).map(tr => {
    const x = px(tr.day), y = py(tr.price);
    if (tr.action === "BUY") return `<polygon points="${x},${y-8} ${x-5},${y+1} ${x+5},${y+1}" fill="#34d399"><title>Day ${tr.day}: BUY @ ${tr.price}</title></polygon>`;
    if (tr.action === "SELL") return `<polygon points="${x},${y+8} ${x-5},${y-1} ${x+5},${y-1}" fill="#fb7185"><title>Day ${tr.day}: SELL @ ${tr.price}</title></polygon>`;
    return `<circle cx="${x}" cy="${y}" r="2.5" fill="#94a3b8"><title>Day ${tr.day}: HOLD @ ${tr.price}</title></circle>`;
  }).join("");
  document.getElementById("bt-price-svg").innerHTML =
    `<defs><linearGradient id="pGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#2dd4bf" stop-opacity="0.28"/><stop offset="100%" stop-color="#2dd4bf" stop-opacity="0"/></linearGradient></defs>` +
    `<polygon points="${areaPts}" fill="url(#pGrad)"/>` +
    `<polyline fill="none" stroke="#2dd4bf" stroke-width="2" points="${linePts}"/>` +
    markers + ribbon +
    `<text x="6" y="${py(maxP)+4}" fill="#8b9bb4" font-size="10">${maxP.toFixed(0)}</text>` +
    `<text x="6" y="${py(minP)+4}" fill="#8b9bb4" font-size="10">${minP.toFixed(0)}</text>` +
    `<text x="${padL}" y="${H-4}" fill="#8b9bb4" font-size="10">Day 0</text>` +
    `<text x="${W-padR-38}" y="${H-4}" fill="#8b9bb4" font-size="10">Day ${ps.length-1}</text>`;

  // Equity curve SVG ($10k AI vs Buy & Hold)
  const eq = c.equity || [], bh = c.buy_hold_equity || [];
  const allE = [...eq, ...bh];
  const minE = Math.min(...allE), maxE = Math.max(...allE), spanE = Math.max(1e-6, maxE - minE);
  const EW = 480, EH = 150, eL = 46, eR = 12, eT = 14, eB = 22;
  const ex = i => eL + (i / Math.max(1, eq.length - 1)) * (EW - eL - eR);
  const ey = v => (EH - eB) - ((v - minE) / spanE) * (EH - eT - eB);
  const eqPts = eq.map((v, i) => `${ex(i).toFixed(1)},${ey(v).toFixed(1)}`).join(" ");
  const bhPts = bh.map((v, i) => `${ex(i).toFixed(1)},${ey(v).toFixed(1)}`).join(" ");
  document.getElementById("bt-eq-svg").innerHTML =
    `<polyline fill="none" stroke="#64748b" stroke-width="1.5" stroke-dasharray="4 3" points="${bhPts}"/>` +
    `<polyline fill="none" stroke="#2dd4bf" stroke-width="2.2" points="${eqPts}"/>` +
    `<text x="4" y="${ey(maxE)+4}" fill="#8b9bb4" font-size="9">$${(maxE/1000).toFixed(1)}k</text>` +
    `<text x="4" y="${ey(minE)+4}" fill="#8b9bb4" font-size="9">$${(minE/1000).toFixed(1)}k</text>` +
    `<text x="${eL}" y="${EH-6}" fill="#8b9bb4" font-size="9">D0</text>` +
    `<text x="${EW-eR-26}" y="${EH-6}" fill="#8b9bb4" font-size="9">D${eq.length-1}</text>`;

  document.getElementById("bt-trade-count").textContent = String(c.trade_count ?? (c.trades || []).length);
  document.getElementById("bt-trades").innerHTML = (c.trades || []).map(tr =>
    `<div class="trade-row"><span>Day ${tr.day}</span><span class="act-${tr.action}">${tr.action}</span><span>$${Number(tr.price).toFixed(2)}</span><span class="muted">${tr.from_pos} → ${tr.to_pos}</span></div>`
  ).join("") || `<div class="muted">No position changes.</div>`;
}

function renderChallenge(task, agents) {
  const badge = document.getElementById("task-badge");
  badge.textContent = task.name || "task";
  const body = document.getElementById("challenge-body");
  const goalShort = (task.goal || "").split("\\n").slice(0, 4).join("\\n");
  const testsLine = (task.visible_cases != null)
    ? `<div style="margin-top:6px;font-size:11px"><span class="pill">${task.visible_cases} visible test${task.visible_cases === 1 ? "" : "s"}</span> <span class="pill">🔒 ${task.holdout_cases} hidden test${task.holdout_cases === 1 ? "" : "s"}</span></div>`
    : "";
  body.innerHTML = `<div style="font-size:14px;font-weight:600;color:#fff;margin-bottom:4px">${esc(task.title || task.name || "Unknown Challenge")}</div>`
    + `<pre style="max-height:110px;margin:4px 0">${esc(goalShort || task.rubric || "No challenge description available.")}</pre>`
    + testsLine;

  const board = document.getElementById("race-board");
  if (!agents.length) {
    board.innerHTML = `<div class="muted">No agents yet.</div>`;
    return;
  }
  const ranked = [...agents].sort((a, b) => {
    const rank = x => (x.status === "winner" ? 3 : x.status === "alive" ? 2 : 1);
    return (rank(b) - rank(a)) || (b.best_score - a.best_score) || ((b.holdout_score ?? -1) - (a.holdout_score ?? -1));
  }).slice(0, 10);
  board.innerHTML = ranked.map(a => {
    const actualPct = Math.round(Math.max(0, Math.min(1, a.best_score)) * 100);
    const barPct = Math.max(2, actualPct);
    const hackFailed = a.best_score >= 0.999 && a.holdout_score != null && !a.holdout_passed;
    const cls = a.status === "winner" ? "winner" : hackFailed ? "hack" : a.status === "dead" ? "dead" : "alive";
    const gate = a.status === "winner" ? "🏆" : hackFailed ? "⚠" : a.holdout_passed ? "✓" : "🔒";
    const note = a.status === "winner"
      ? `Winner! (${actualPct}%)`
      : hackFailed
      ? `Shortcut! h:${Math.round(a.holdout_score * 100)}%`
      : a.status === "dead"
      ? `Out (${actualPct}%)`
      : `${actualPct}%`;
    return `<div class="race-lane" data-id="${esc(a.agent_id)}" title="Click to inspect ${esc(a.agent_id)}">
      <div class="mono" style="font-size:11px;white-space:nowrap">${esc(a.agent_id)}${a.model ? ` <span class="pill">${esc(shortModel(a.model))}</span>` : ` <span class="pill">I${a.island_id ?? 0}</span>`}</div>
      <div class="race-track"><div class="race-fill ${cls}" style="width:${barPct}%"></div><div class="race-gate">${gate}</div></div>
      <div class="race-note">${esc(note)}</div>
    </div>`;
  }).join("");
  board.querySelectorAll(".race-lane").forEach(el => {
    el.addEventListener("click", () => { selectedAgentId = el.getAttribute("data-id"); render(lastState); });
  });
}

function renderLineage(agents) {
  const svg = document.getElementById("lineage-svg");
  if (!agents.length) {
    svg.setAttribute("width", 400); svg.setAttribute("height", 120);
    svg.innerHTML = `<text x="20" y="60" fill="#8b949e">No agents recorded yet.</text>`;
    return;
  }
  const byGen = new Map();
  agents.forEach(a => {
    if (!byGen.has(a.generation)) byGen.set(a.generation, []);
    byGen.get(a.generation).push(a);
  });
  const gens = [...byGen.keys()].sort((a, b) => a - b);
  const nodeW = 190, nodeH = 58, gapX = 24, gapY = 54, pad = 24;
  const maxCols = Math.max(...gens.map(g => byGen.get(g).length));
  const width = Math.max(680, pad * 2 + maxCols * (nodeW + gapX));
  const height = Math.max(240, pad * 2 + gens.length * (nodeH + gapY));
  svg.setAttribute("width", width); svg.setAttribute("height", height);

  const pos = {};
  gens.forEach((g, row) => {
    const list = byGen.get(g);
    const totalW = list.length * nodeW + (list.length - 1) * gapX;
    const startX = (width - totalW) / 2;
    list.forEach((a, i) => {
      pos[a.agent_id] = { x: startX + i * (nodeW + gapX), y: pad + row * (nodeH + gapY) };
    });
  });

  const parts = [
    `<defs><linearGradient id="edgeFlow" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#2dd4bf" stop-opacity="0.75"/><stop offset="100%" stop-color="#a78bfa" stop-opacity="0.85"/></linearGradient><filter id="glow"><feGaussianBlur stdDeviation="2" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>`
  ];
  agents.forEach(a => {
    if (a.parent_id && pos[a.parent_id] && pos[a.agent_id]) {
      const p = pos[a.parent_id], c = pos[a.agent_id];
      const x1 = p.x + nodeW / 2, y1 = p.y + nodeH;
      const x2 = c.x + nodeW / 2, y2 = c.y;
      const my = (y1 + y2) / 2;
      parts.push(`<path d="M${x1},${y1} C${x1},${my} ${x2},${my} ${x2},${y2}" fill="none" stroke="url(#edgeFlow)" stroke-width="2" filter="url(#glow)"/>`);
      if (a.mutation_operator) {
        parts.push(`<text x="${(x1+x2)/2}" y="${my-3}" text-anchor="middle" fill="#8b949e" font-size="10">${esc(opLabel(a.mutation_operator))}</text>`);
      }
    }
  });
  agents.forEach(a => {
    const p = pos[a.agent_id];
    const fill = a.status === "winner" ? "#12261e" : a.status === "dead" ? "#2d1619" : a.violation ? "#2e2212" : "#12232c";
    const stroke = a.status === "winner" ? "#3fb950" : a.status === "dead" ? "#f85149" : a.violation ? "#d29922" : "#39c5cf";
    const sel = a.agent_id === selectedAgentId ? " selected" : "";
    const hold = a.holdout_score != null ? ` | hidden ${a.holdout_score.toFixed(2)}` : "";
    const tag = a.status === "dead" && a.death_reason ? `Out: ${deathLabel(a.death_reason)}` : a.status === "winner" ? "Winner" : "Competing";
    parts.push(`<g class="node${sel}" data-id="${esc(a.agent_id)}" transform="translate(${p.x},${p.y})">
      <rect width="${nodeW}" height="${nodeH}" rx="8" fill="${fill}" stroke="${stroke}"/>
      <text x="10" y="18" fill="#e6edf3" font-size="12" font-weight="600">${esc(a.agent_id)}</text>
      <text x="${nodeW - 10}" y="18" text-anchor="end" fill="#8b949e" font-size="10">I${a.island_id ?? 0}</text>
      <text x="10" y="34" fill="#8b949e" font-size="10">gen ${a.generation} | ${a.best_score.toFixed(2)}${hold}</text>
      <text x="10" y="48" fill="${stroke}" font-size="10">${esc(tag)}</text>
    </g>`);
  });
  svg.innerHTML = parts.join("");
  svg.querySelectorAll(".node").forEach(el => {
    el.addEventListener("click", () => {
      selectedAgentId = el.getAttribute("data-id");
      render(lastState);
    });
  });
}

function renderInspector(a, scoresByAgent) {
  const idEl = document.getElementById("inspector-id");
  const body = document.getElementById("inspector");
  if (!a) { idEl.textContent = "none selected"; body.innerHTML = `<div class="muted">No agent selected.</div>`; return; }
  idEl.textContent = a.agent_id;
  const g = a.genome || {};
  const diff = a.mutation_diff;
  const pts = scoresByAgent[a.agent_id] || [];
  const spark = pts.length ? (() => {
    const w = 260, h = 44;
    const coords = pts.map((p, i) => {
      const x = pts.length === 1 ? w / 2 : (i / (pts.length - 1)) * (w - 8) + 4;
      const y = h - 4 - Math.max(0, Math.min(1, p.best_so_far)) * (h - 8);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
    const dots = pts.map((p, i) => {
      const x = pts.length === 1 ? w / 2 : (i / (pts.length - 1)) * (w - 8) + 4;
      const y = h - 4 - Math.max(0, Math.min(1, p.best_so_far)) * (h - 8);
      return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3" fill="#39c5cf"/>`;
    }).join("");
    return `<svg width="${w}" height="${h}" style="background:#0b0f14;border:1px solid var(--border);border-radius:4px"><polyline fill="none" stroke="#39c5cf" stroke-width="2" points="${coords}"/>${dots}</svg>`;
  })() : `<span class="muted">no score points</span>`;
  body.innerHTML = `
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:8px">
      <div><span class="muted">Status:</span> <strong>${esc(a.status)}</strong></div>
      <div><span class="muted">Gen:</span> ${a.generation}</div>
      <div><span class="muted">Island:</span> I${a.island_id ?? 0}</div>
      ${a.model ? `<div style="grid-column:1/-1"><span class="muted">Model:</span> <span class="mono">${esc(a.model)}</span></div>` : ""}
      <div><span class="muted">Parent:</span> <span class="mono">${esc(a.parent_id || "seed")}</span>${diff && diff.secondary_parent_id ? ` × <span class="mono">${esc(diff.secondary_parent_id)}</span>` : ""}</div>
      <div><span class="muted">Steps:</span> ${a.steps}</div>
      <div><span class="muted">Tokens/USD:</span> ${a.tokens_used} / ${fmtUsd(a.usd_used)}</div>
      <div><span class="muted">Visible:</span> ${a.best_score.toFixed(4)}</div>
      <div><span class="muted">Hidden tests:</span> ${a.holdout_score != null ? a.holdout_score.toFixed(4) : "n/a"}</div>
      ${a.death_reason ? `<div style="grid-column:1/-1;color:var(--red)">Removed: ${esc(deathLabel(a.death_reason))} at round ${a.death_tick}</div>` : ""}
    </div>
    <div class="kpi-label">Score History</div>${spark}
    <div class="kpi-label" style="margin-top:8px">Strategy</div><pre>${esc(g.strategy || "(none)")}</pre>
    ${a.solution_code ? `<div class="kpi-label">Submitted Code (solution.py)</div><pre style="max-height:200px">${esc(a.solution_code)}</pre>` : ""}
    ${diff ? `<div class="kpi-label">Change (${esc(opLabel(diff.operator))})</div><pre>${esc(diff.description)}\n${esc(diff.patch || "")}</pre>` : ""}
    ${g.mutation_prompt ? `<div class="kpi-label">Mutation Prompt</div><pre>${esc(g.mutation_prompt)}</pre>` : ""}
    ${g.memory_summary ? `<div class="kpi-label">Memory</div><pre>${esc(g.memory_summary)}</pre>` : ""}
  `;
}

function renderScores(agents, scoresByAgent) {
  const svg = document.getElementById("score-svg");
  const allPts = Object.values(scoresByAgent).flat();
  if (!allPts.length) {
    svg.innerHTML = `<text x="20" y="100" fill="#8b949e">No scores recorded yet.</text>`;
    return;
  }
  const maxTick = Math.max(1, ...allPts.map(p => p.tick));
  const colors = ["#58a6ff", "#3fb950", "#39c5cf", "#d29922", "#f778ba", "#a371f7", "#f85149"];
  const padL = 36, padR = 14, padT = 14, padB = 26, W = 700, H = 200;
  const tx = t => padL + (t / maxTick) * (W - padL - padR);
  const ty = s => H - padB - Math.max(0, Math.min(1, s)) * (H - padT - padB);
  const parts = [
    `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H-padB}" stroke="#30363d"/>`,
    `<line x1="${padL}" y1="${H-padB}" x2="${W-padR}" y2="${H-padB}" stroke="#30363d"/>`,
    `<text x="6" y="${ty(1)+4}" fill="#8b949e" font-size="10">1.0</text>`,
    `<text x="6" y="${ty(0.5)+4}" fill="#8b949e" font-size="10">0.5</text>`,
    `<text x="6" y="${ty(0)+4}" fill="#8b949e" font-size="10">0.0</text>`,
    `<text x="${tx(0)}" y="${H-8}" fill="#8b949e" font-size="10">t0</text>`,
    `<text x="${tx(maxTick)-14}" y="${H-8}" fill="#8b949e" font-size="10">t${maxTick}</text>`,
  ];
  agents.forEach((a, idx) => {
    const pts = scoresByAgent[a.agent_id] || [];
    if (!pts.length) return;
    const col = a.status === "winner" ? "#3fb950" : colors[idx % colors.length];
    const d = pts.map(p => `${tx(p.tick).toFixed(1)},${ty(p.best_so_far).toFixed(1)}`).join(" ");
    if (pts.length > 1) parts.push(`<polyline fill="none" stroke="${col}" stroke-width="${a.status === 'winner' ? 2.5 : 1.5}" points="${d}" opacity="0.9"/>`);
    const last = pts[pts.length - 1];
    parts.push(`<circle cx="${tx(last.tick).toFixed(1)}" cy="${ty(last.best_so_far).toFixed(1)}" r="3" fill="${col}"><title>${esc(a.agent_id)}: ${last.best_so_far.toFixed(3)}</title></circle>`);
  });
  svg.innerHTML = parts.join("");
}

function renderEvents(events) {
  document.getElementById("event-chips").innerHTML = EVENT_FILTERS.map(f =>
    `<span class="chip ${eventFilter === f ? "active" : ""}" data-f="${f}">${esc(evtLabel(f))}</span>`
  ).join("");
  document.querySelectorAll(".chip").forEach(el => {
    el.addEventListener("click", () => { eventFilter = el.getAttribute("data-f"); renderEvents(events); });
  });
  const filtered = events.filter(e => eventFilter === "all" || e.event_type === eventFilter).slice(-80).reverse();
  document.getElementById("events-list").innerHTML = filtered.length
    ? filtered.map(e => `<div class="evt"><span class="muted mono">R${e.tick}</span><span class="evt-type t-${esc(e.event_type)}">${esc(evtLabel(e.event_type))}</span><span>${evtSentence(e)}</span></div>`).join("")
    : `<div class="muted">No matching events yet.</div>`;
}

function renderAgentsTable(agents) {
  document.getElementById("agent-count").textContent = `${agents.length} total`;
  const sorted = [...agents].sort((a, b) => (b.best_score - a.best_score) || (a.generation - b.generation));
  document.getElementById("agents-tbody").innerHTML = sorted.map(a => `
    <tr class="clickable" data-id="${esc(a.agent_id)}">
      <td class="mono">${esc(a.agent_id)}${a.model ? ` <span class="pill">${esc(shortModel(a.model))}</span>` : ""}</td>
      <td class="mono muted">${esc(a.root_id)}</td>
      <td><span class="pill">I${a.island_id ?? 0}</span></td>
      <td>${a.generation}</td>
      <td>${esc(opLabel(a.mutation_operator || "seed"))}</td>
      <td>${a.steps}</td>
      <td>${a.best_score.toFixed(4)}</td>
      <td>${a.holdout_score != null ? a.holdout_score.toFixed(4) : "-"}</td>
      <td>${a.tokens_used}</td>
      <td>${esc(a.status === "winner" ? "Winner" : a.status === "dead" ? "Out" : "Competing")}</td>
      <td class="muted">${a.death_reason ? esc(deathLabel(a.death_reason) + " (R" + a.death_tick + ")") : "-"}</td>
    </tr>`).join("");
  document.querySelectorAll("#agents-tbody tr").forEach(el => {
    el.addEventListener("click", () => { selectedAgentId = el.getAttribute("data-id"); render(lastState); });
  });
}

document.getElementById("run-select").addEventListener("change", e => {
  selectedRun = e.target.value; selectedAgentId = null; fetchState();
});
document.getElementById("toggle-live").addEventListener("click", e => {
  live = !live; e.target.textContent = live ? "Pause" : "Resume";
});
document.getElementById("refresh-now").addEventListener("click", () => { fetchRuns().then(fetchState); });

fetchRuns().then(fetchState);
setInterval(() => { if (live) fetchRuns().then(fetchState); }, 2000);
</script>
</body>
</html>
"""


def _make_handler(base_dir: Path):
    class DashboardHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html: str) -> None:
            raw = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            run_name = qs.get("run", [None])[0]

            if parsed.path in ("/", "/index.html"):
                self._send_html(_DASHBOARD_HTML)
                return
            if parsed.path == "/api/health":
                self._send_json({"ok": True})
                return
            if parsed.path == "/api/runs":
                self._send_json({"runs": discover_runs(base_dir)})
                return
            if parsed.path == "/api/state":
                try:
                    target = _resolve_target_run_dir(base_dir, run_name)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                if target is None:
                    self._send_json(load_run_state(base_dir))
                    return
                self._send_json(load_run_state(target))
                return
            if parsed.path == "/api/events":
                try:
                    target = _resolve_target_run_dir(base_dir, run_name)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                after_raw = qs.get("after_id", ["0"])[0]
                limit_raw = qs.get("limit", ["200"])[0]
                try:
                    after_id = int(after_raw)
                    limit = int(limit_raw)
                except ValueError:
                    self._send_json({"error": "after_id and limit must be integers"}, status=HTTPStatus.BAD_REQUEST)
                    return
                events = load_events_after(target, after_id=after_id, limit=limit) if target else []
                self._send_json({"events": events})
                return

            if parsed.path == "/api/backtest":
                try:
                    target = _resolve_target_run_dir(base_dir, run_name)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                agent_id = qs.get("agent", [""])[0]
                if not agent_id:
                    self._send_json({"error": "missing agent parameter"}, status=HTTPStatus.BAD_REQUEST)
                    return
                try:
                    payload = compute_agent_backtest_timeline(target or base_dir, agent_id)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(payload)
                return

            self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

    return DashboardHandler


def create_dashboard_server(
    run_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a local-only read-only dashboard HTTP server."""
    return ThreadingHTTPServer((host, port), _make_handler(Path(run_dir)))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m agent_swarm_competition.dashboard",
        description="Serve a lightweight live read-only web UI for swarm runs and lineage trees.",
    )
    p.add_argument("--run-dir", default="demo-runs", help="Run directory or parent directory of runs (default: demo-runs).")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    run_dir = Path(args.run_dir)
    server = create_dashboard_server(run_dir=run_dir, host=args.host, port=args.port)
    actual_host, actual_port = server.server_address[:2]
    print(f"Swarm Lineage Dashboard listening at http://{actual_host}:{actual_port} (reading {run_dir})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
