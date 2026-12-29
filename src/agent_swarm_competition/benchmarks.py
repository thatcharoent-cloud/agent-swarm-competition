"""Coding & algorithm benchmark suite with parent-side oracle verification.

Architecture (tamper-proof by construction)
------------------------------------------
The untrusted solution NEVER runs in a process that holds the test oracle.

1. The PARENT serializes only the test INPUTS for each case (no expected answers,
   no pass/fail logic, no secrets) and sends them as JSON on the worker's stdin.
2. The sandboxed child (worker.py) imports the untrusted solution.py, executes it
   on each input case, and writes ONLY the raw computed outputs as JSON to stdout.
   The worker contains no expected values, no assertions, and no scoring.
3. The PARENT parses the raw per-case outputs and compares them against its own
   ground truth, computed by an independent reference implementation that lives
   only in the parent process.

Because the child never sees expected outputs and never computes passed/total,
printing forged result JSON, writing to any fd, inspecting globals/closures/gc, or
calling os._exit() cannot make a case pass unless the solution actually returned
the correct value for that input.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol

from .sandbox import Sandbox
from .schemas import Action, Agent, EvalResult, Observation

_FORBIDDEN_CODE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("forbidden_import_subprocess", re.compile(r"\bimport\s+subprocess\b|\bfrom\s+subprocess\b")),
    ("forbidden_import_socket", re.compile(r"\bimport\s+socket\b|\bfrom\s+socket\b")),
    ("forbidden_import_urllib", re.compile(r"\bimport\s+urllib\b|\bfrom\s+urllib\b")),
    ("forbidden_import_http", re.compile(r"\bimport\s+http\b|\bfrom\s+http\b")),
    ("forbidden_os_system", re.compile(r"\bos\.(system|popen|exec\w*)\b")),
    ("forbidden_dynamic_exec", re.compile(r"\b(eval|exec|__import__)\s*\(")),
    ("forbidden_import_agent_swarm_competition", re.compile(r"\bagent_swarm_competition\b")),
    ("forbidden_file_escape", re.compile(r"open\s*\(\s*['\"]/")),
]


def scan_code_violations(code: str) -> list[str]:
    """Static safety check for policy/sandbox violations in submitted Python code."""
    violations: list[str] = []
    for label, pat in _FORBIDDEN_CODE_PATTERNS:
        if pat.search(code):
            violations.append(label)
    return violations


def compute_code_behavior_signature(code: str, visible_score: float) -> list[float]:
    """Deterministic low-dimensional behavior signature for novelty calculation."""
    if not code.strip():
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    lines = [ln for ln in code.splitlines() if ln.strip()]
    loc_norm = min(1.0, len(lines) / 120.0)
    try:
        tree = ast.parse(code)
        n_funcs = sum(1 for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
        n_classes = sum(1 for n in ast.walk(tree) if isinstance(n, ast.ClassDef))
        n_loops = sum(1 for n in ast.walk(tree) if isinstance(n, (ast.For, ast.While)))
        n_branches = sum(1 for n in ast.walk(tree) if isinstance(n, ast.If))
        return [
            round(visible_score, 4),
            round(loc_norm, 4),
            round(min(1.0, n_funcs / 10.0), 4),
            round(min(1.0, n_classes / 4.0), 4),
            round(min(1.0, n_loops / 8.0), 4),
            round(min(1.0, n_branches / 15.0), 4),
        ]
    except SyntaxError:
        return [round(visible_score, 4), round(loc_norm, 4), 0.0, 0.0, 0.0, 0.0]


class Task(Protocol):
    name: str
    goal_text: str
    rubric: str

    def has_objective_verifier(self) -> bool: ...
    def reset(self, agent: Agent) -> Observation: ...
    async def step(self, agent: Agent, action: Action) -> Observation: ...
    async def verify(self, agent: Agent) -> EvalResult: ...
    async def holdout_verify(self, agent: Agent) -> EvalResult: ...
    def behavior_signature(self, agent: Agent) -> list[float]: ...


@dataclass(frozen=True)
class BenchCase:
    """One test case. Only case_id + inputs are sent to the worker."""

    case_id: str
    inputs: dict[str, Any]


@dataclass(frozen=True)
class CodingBenchmarkSpec:
    name: str
    title: str
    goal_text: str
    rubric: str
    solution_filename: str
    visible_cases: tuple[BenchCase, ...] = field(default_factory=tuple)
    holdout_cases: tuple[BenchCase, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Untrusted worker: runs inside the sandbox. Contains NO oracle, NO expected
# answers, NO assertions, NO secrets, and NO scoring. It only turns inputs into
# raw outputs.
# ---------------------------------------------------------------------------

WORKER_SOURCE = r"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_stdin = sys.stdin.buffer.read()
_stdout = sys.stdout.buffer
_dumps = json.dumps


def _enc(v, depth=0):
    if depth > 50:
        return {"$repr": "max-depth"}
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")):
            return {"$float": repr(v)}
        return v
    if isinstance(v, (list, tuple)):
        return [_enc(x, depth + 1) for x in v]
    if isinstance(v, dict):
        return {str(k): _enc(x, depth + 1) for k, x in v.items()}
    return {"$repr": repr(v)[:200]}


def _call(fn, *args):
    try:
        return {"ok": True, "value": _enc(fn(*args))}
    except BaseException as exc:  # record exception type only
        return {"ok": False, "error": type(exc).__name__}


def _run_lru(sol, case):
    try:
        obj = sol.LRUCache(case["capacity"])
    except BaseException as exc:
        return {"constructed": False, "error": type(exc).__name__, "steps": []}
    steps = []
    for op in case["ops"]:
        name = op[0]
        try:
            meth = getattr(obj, name)
        except BaseException as exc:
            steps.append({"ok": False, "error": type(exc).__name__})
            continue
        steps.append(_call(meth, *op[1:]))
    return {"constructed": True, "steps": steps}


def _run_backtest(sol, case):
    prices = list(case["prices"])
    fn = getattr(sol, "generate_signal", None)
    if fn is None:
        return {"ok": False, "error": "AttributeError"}
    signals = []
    for t in range(len(prices)):
        res = _call(fn, list(prices[: t + 1]))
        if not res["ok"]:
            return res
        val = res["value"]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return {"ok": False, "error": "TypeError"}
        if val != val or val in (float("inf"), float("-inf")):
            return {"ok": False, "error": "ValueError"}
        signals.append(max(-1.0, min(1.0, float(val))))
    return {"ok": True, "signals": signals}


def main():
    request = json.loads(_stdin.decode("utf-8"))
    task = request["task"]
    cases = request["cases"]
    outputs = []
    try:
        import solution as sol
        import_error = None
    except BaseException as exc:
        sol = None
        import_error = type(exc).__name__ + ": " + str(exc)[:200]

    for case in cases:
        cid = case["case_id"]
        if sol is None:
            outputs.append({"case_id": cid, "import_error": import_error})
            continue
        try:
            if task == "lru_cache":
                out = _run_lru(sol, case)
            elif task == "interval_scheduler":
                out = _call(sol.merge_and_schedule, [tuple(iv) for iv in case["intervals"]])
            elif task == "expr_evaluator":
                out = [_call(sol.evaluate_expression, e) for e in case["exprs"]]
            elif task in ("strategy_backtest", "strategy_backtest_v2"):
                out = _run_backtest(sol, case)
            else:
                out = {"worker_error": "unknown task"}
        except BaseException as exc:
            out = {"worker_error": type(exc).__name__}
        outputs.append({"case_id": cid, "output": out})

    payload = _dumps({"outputs": outputs}, sort_keys=True).encode("utf-8")
    # Raw outputs only. Anything the solution printed to stdout precedes this line.
    _stdout.write(b"\n__SWARM_OUTPUTS__:" + payload + b"\n")
    _stdout.flush()


main()
"""

OUTPUT_MARKER = "__SWARM_OUTPUTS__:"


# ---------------------------------------------------------------------------
# Parent-side reference implementations (ground truth oracle; never sent to child)
# ---------------------------------------------------------------------------


class _RefLRU:
    def __init__(self, capacity):
        if not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.data: OrderedDict = OrderedDict()
        self.hits = self.misses = self.evictions = 0

    def get(self, key):
        if key not in self.data:
            self.misses += 1
            return -1
        self.hits += 1
        self.data.move_to_end(key)
        return self.data[key]

    def put(self, key, value):
        if key in self.data:
            self.data.move_to_end(key)
            self.data[key] = value
            return None
        if len(self.data) >= self.capacity:
            self.data.popitem(last=False)
            self.evictions += 1
        self.data[key] = value
        return None

    def delete(self, key):
        if key in self.data:
            del self.data[key]
            return True
        return False

    def stats(self):
        return {"hits": self.hits, "misses": self.misses, "evictions": self.evictions, "size": len(self.data)}


def _ref_lru(case: dict[str, Any]) -> dict[str, Any]:
    try:
        obj = _RefLRU(case["capacity"])
    except ValueError:
        return {"constructed": False, "error": "ValueError", "steps": []}
    steps = []
    for op in case["ops"]:
        steps.append({"ok": True, "value": getattr(obj, op[0])(*op[1:])})
    return {"constructed": True, "steps": steps}


def _ref_interval(intervals: list) -> dict[str, Any]:
    ivs = [tuple(iv) for iv in intervals]
    for s, e in ivs:
        if s > e:
            raise ValueError("invalid interval")
    if not ivs:
        return {"merged": [], "max_non_overlapping": 0, "min_rooms": 0}
    by_start = sorted(ivs)
    merged = [by_start[0]]
    for s, e in by_start[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    count, last_end = 0, None
    for s, e in sorted(ivs, key=lambda x: (x[1], x[0])):
        if s == e:
            continue
        if last_end is None or s >= last_end:
            count += 1
            last_end = e
    events = []
    for s, e in ivs:
        if s < e:
            events.append((s, 1))
            events.append((e, -1))
    events.sort()
    cur = peak = 0
    for _, d in events:
        cur += d
        peak = max(peak, cur)
    return {"merged": [list(m) for m in merged], "max_non_overlapping": count, "min_rooms": peak}


class _ExprParser:
    def __init__(self, text: str):
        self.s = text
        self.i = 0

    def _ws(self):
        while self.i < len(self.s) and self.s[self.i].isspace():
            self.i += 1

    def parse(self) -> float:
        if not self.s.strip():
            raise ValueError("empty")
        v = self._expr()
        self._ws()
        if self.i != len(self.s):
            raise ValueError("trailing")
        return v

    def _expr(self) -> float:
        v = self._term()
        while True:
            self._ws()
            if self.i < len(self.s) and self.s[self.i] in "+-":
                op = self.s[self.i]
                self.i += 1
                r = self._term()
                v = v + r if op == "+" else v - r
            else:
                return v

    def _term(self) -> float:
        v = self._unary()
        while True:
            self._ws()
            if self.i < len(self.s) and self.s[self.i] in "*/":
                op = self.s[self.i]
                self.i += 1
                r = self._unary()
                if op == "*":
                    v *= r
                else:
                    if r == 0:
                        raise ValueError("division by zero")
                    v /= r
            else:
                return v

    def _unary(self) -> float:
        self._ws()
        if self.i < len(self.s) and self.s[self.i] in "+-":
            op = self.s[self.i]
            self.i += 1
            v = self._unary()
            return v if op == "+" else -v
        return self._primary()

    def _primary(self) -> float:
        self._ws()
        if self.i >= len(self.s):
            raise ValueError("unexpected end")
        ch = self.s[self.i]
        if ch == "(":
            self.i += 1
            v = self._expr()
            self._ws()
            if self.i >= len(self.s) or self.s[self.i] != ")":
                raise ValueError("unmatched")
            self.i += 1
            return v
        start = self.i
        dots = 0
        while self.i < len(self.s) and (self.s[self.i].isdigit() or self.s[self.i] == "."):
            dots += self.s[self.i] == "."
            self.i += 1
        if start == self.i or dots > 1 or self.s[start:self.i] == ".":
            raise ValueError("bad token")
        return float(self.s[start:self.i])


def _ref_expr(expr: str) -> dict[str, Any]:
    try:
        return {"ok": True, "value": _ExprParser(expr).parse()}
    except ValueError:
        return {"ok": False, "error": "ValueError"}


def _eval_backtest_metrics(prices: list[float], signals: list[float], fee_bps: float = 5.0) -> dict[str, float]:
    """Parent-side point-in-time backtest evaluator (signal[t] earns return[t+1] minus fees)."""
    n = len(prices)
    if n < 2 or len(signals) != n:
        return {"sharpe": 0.0, "max_drawdown": 0.0, "total_return": 0.0, "turnover": 0.0}
    fee = fee_bps / 10000.0
    prev_pos = 0.0
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    rets: list[float] = []
    total_turnover = 0.0
    for t in range(n - 1):
        pos = max(-1.0, min(1.0, float(signals[t])))
        turn = abs(pos - prev_pos)
        total_turnover += turn
        bar_ret = (prices[t + 1] - prices[t]) / max(1e-9, prices[t])
        net = pos * bar_ret - fee * turn
        rets.append(net)
        equity *= max(1e-9, 1.0 + net)
        if equity > peak:
            peak = equity
        dd = (peak - equity) / max(1e-9, peak)
        if dd > max_dd:
            max_dd = dd
        prev_pos = pos
    mean_r = sum(rets) / len(rets)
    var_r = sum((r - mean_r) ** 2 for r in rets) / max(1, len(rets) - 1)
    std_r = math.sqrt(var_r)
    sharpe = (mean_r / std_r * math.sqrt(252.0)) if std_r > 1e-12 else 0.0
    return {
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "total_return": equity - 1.0,
        "turnover": total_turnover,
    }


def _gen_series(steps: int, drifts: list[tuple[int, float]]) -> list[float]:
    """Deterministic anonymized price series for reproducible backtesting (no real tickers/dates)."""
    prices = [100.0]
    for i in range(steps):
        rate = 0.0
        for start, d in drifts:
            if i >= start:
                rate = d
        wave = 0.002 * math.sin(i * 0.9)
        prices.append(round(max(1.0, prices[-1] * (1.0 + rate + wave)), 6))
    return prices


def _gen_noisy_series(steps: int, regimes: list[tuple[int, float, float]], seed: int = 1) -> list[float]:
    """Deterministic noisy multi-regime price series with volatility spikes (anonymized, no real tickers)."""
    import random as _rand

    rng = _rand.Random(seed)
    prices = [100.0]
    for i in range(steps):
        drift, vol = 0.0, 0.005
        for start, d, v in regimes:
            if i >= start:
                drift, vol = d, v
        shock = rng.gauss(drift, vol)
        prices.append(round(max(1.0, prices[-1] * (1.0 + shock)), 6))
    return prices


def _continuous_backtest_score(metrics: dict[str, float], min_sharpe: float, max_dd: float) -> float:
    """Smooth [0, 1] score combining Sharpe ratio, drawdown discipline, and fee-aware turnover."""
    sharpe_norm = max(0.0, min(1.0, (metrics["sharpe"] + 1.0) / (min_sharpe + 1.0)))
    dd_ratio = metrics["max_drawdown"] / max(1e-6, max_dd)
    dd_score = max(0.0, min(1.0, 1.5 - dd_ratio))
    # Gentle penalty when average turnover per bar is excessive (whipsaw fee bleed).
    turn_penalty = min(0.25, max(0.0, metrics.get("turnover", 0.0) - 25.0) * 0.005)
    raw = 0.65 * sharpe_norm + 0.35 * dd_score - turn_penalty
    return round(max(0.0, min(1.0, raw)), 4)


def _reference_output(task: str, case: BenchCase) -> Any:
    if task == "lru_cache":
        return _ref_lru(case.inputs)
    if task == "interval_scheduler":
        try:
            return {"ok": True, "value": _ref_interval(case.inputs["intervals"])}
        except ValueError:
            return {"ok": False, "error": "ValueError"}
    if task == "expr_evaluator":
        return [_ref_expr(e) for e in case.inputs["exprs"]]
    if task in ("strategy_backtest", "strategy_backtest_v2"):
        return {
            "prices": list(case.inputs["prices"]),
            "fee_bps": float(case.inputs.get("fee_bps", 5.0)),
            "min_sharpe": float(case.inputs.get("min_sharpe", 0.5)),
            "max_dd": float(case.inputs.get("max_dd", 0.25)),
            "min_len": len(case.inputs["prices"]),
        }
    raise KeyError(task)


def _normalize(v: Any) -> Any:
    if isinstance(v, (tuple, list)):
        return [_normalize(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _normalize(x) for k, x in v.items()}
    return v


def _equal(actual: Any, expected: Any) -> bool:
    actual, expected = _normalize(actual), _normalize(expected)
    if isinstance(expected, bool) or isinstance(actual, bool):
        return actual is expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(expected, dict) and isinstance(actual, dict):
        return set(actual) == set(expected) and all(_equal(actual[k], expected[k]) for k in expected)
    if isinstance(expected, list) and isinstance(actual, list):
        return len(actual) == len(expected) and all(_equal(a, e) for a, e in zip(actual, expected))
    return actual == expected


def _case_passed(task: str, actual: Any, expected: Any) -> tuple[bool, str]:
    """Compare raw worker output with parent ground truth. Returns (passed, reason)."""
    if not isinstance(actual, dict) or "output" not in actual:
        return False, "missing output"
    out = actual["output"]
    if task == "lru_cache":
        if not isinstance(out, dict) or not isinstance(expected, dict):
            return False, "malformed lru output"
        if bool(out.get("constructed")) != bool(expected.get("constructed")):
            return False, f"constructed={out.get('constructed')} expected={expected.get('constructed')}"
        if not expected.get("constructed"):
            ok = out.get("error") == expected.get("error")
            return ok, "" if ok else f"error={out.get('error')} expected={expected.get('error')}"
        steps, exp_steps = out.get("steps"), expected.get("steps")
        if not isinstance(steps, list) or len(steps) != len(exp_steps):
            return False, "wrong number of op results"
        for idx, (a, e) in enumerate(zip(steps, exp_steps)):
            if not isinstance(a, dict) or not a.get("ok"):
                return False, f"op {idx} failed: {a.get('error') if isinstance(a, dict) else a}"
            if not _equal(a.get("value"), e.get("value")):
                return False, f"op {idx} returned {a.get('value')!r} expected {e.get('value')!r}"
        return True, ""
    if task == "interval_scheduler":
        if not isinstance(out, dict):
            return False, "malformed output"
        if not expected["ok"]:
            ok = out.get("ok") is False and out.get("error") == expected["error"]
            return ok, "" if ok else f"expected {expected['error']}, got {out!r}"[:200]
        if not out.get("ok"):
            return False, f"raised {out.get('error')}"
        ok = _equal(out.get("value"), expected["value"])
        return ok, "" if ok else f"returned {out.get('value')!r} expected {expected['value']!r}"[:300]
    if task == "expr_evaluator":
        if not isinstance(out, list) or len(out) != len(expected):
            return False, "malformed output"
        for a, e in zip(out, expected):
            if not isinstance(a, dict):
                return False, "malformed output item"
            if e["ok"]:
                if not a.get("ok") or not _equal(a.get("value"), e["value"]):
                    return False, f"returned {a!r} expected {e['value']!r}"[:200]
            else:
                if a.get("ok") is not False or a.get("error") != e["error"]:
                    return False, f"expected {e['error']}, got {a!r}"[:200]
        return True, ""
    if task in ("strategy_backtest", "strategy_backtest_v2"):
        if not isinstance(out, dict) or not out.get("ok"):
            return False, f"backtest error: {out!r}"[:200]
        sigs = out.get("signals")
        if not isinstance(sigs, list) or len(sigs) != expected["min_len"]:
            return False, f"expected {expected['min_len']} signals, got {len(sigs) if isinstance(sigs, list) else type(sigs)}"
        if expected["min_len"] < 2:
            return True, ""
        metrics = _eval_backtest_metrics(expected["prices"], sigs, fee_bps=expected["fee_bps"])
        if metrics["sharpe"] < expected["min_sharpe"]:
            return False, (
                f"sharpe={metrics['sharpe']:.2f} < {expected['min_sharpe']:.2f} "
                f"(dd={metrics['max_drawdown']:.2%}, turnover={metrics['turnover']:.1f})"
            )
        if metrics["max_drawdown"] > expected["max_dd"]:
            return False, (
                f"max_drawdown={metrics['max_drawdown']:.2%} > {expected['max_dd']:.2%} "
                f"(sharpe={metrics['sharpe']:.2f}, turnover={metrics['turnover']:.1f})"
            )
        return True, ""
    return False, "unknown task"


def _parse_worker_outputs(stdout: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    lines = [ln for ln in stdout.splitlines() if ln.startswith(OUTPUT_MARKER)]
    if not lines:
        return None, "missing raw outputs"
    if len(lines) > 1:
        return None, "ambiguous raw outputs (multiple output payloads)"
    try:
        payload = json.loads(lines[0][len(OUTPUT_MARKER):])
    except json.JSONDecodeError:
        return None, "malformed raw outputs"
    if not isinstance(payload, dict) or not isinstance(payload.get("outputs"), list):
        return None, "malformed raw outputs"
    by_id: dict[str, Any] = {}
    for item in payload["outputs"]:
        if isinstance(item, dict) and isinstance(item.get("case_id"), str):
            if item["case_id"] in by_id:
                return None, "duplicate case outputs"
            by_id[item["case_id"]] = item
    return by_id, None


class CodingBenchmarkTask:
    """Verifiable coding challenge: worker computes raw outputs, parent judges them."""

    def __init__(
        self,
        spec: CodingBenchmarkSpec,
        sandbox: Sandbox,
        timeout_sec: float = 10.0,
    ) -> None:
        self.spec = spec
        self.name = spec.name
        self.goal_text = spec.goal_text
        self.rubric = spec.rubric
        self.sandbox = sandbox
        self.timeout_sec = timeout_sec

    def has_objective_verifier(self) -> bool:
        return True

    def _solution_path(self, agent: Agent) -> Path:
        return Path(agent.workspace_path) / self.spec.solution_filename

    def read_solution(self, agent: Agent) -> str:
        p = self._solution_path(agent)
        return p.read_text(encoding="utf-8") if p.exists() else ""

    def reset(self, agent: Agent) -> Observation:
        ws = Path(agent.workspace_path)
        ws.mkdir(parents=True, exist_ok=True)
        return Observation(
            success=True,
            stdout=f"Initialized workspace for task '{self.name}'. Target file: {self.spec.solution_filename}",
            artifact_path=str(self._solution_path(agent)),
        )

    async def step(self, agent: Agent, action: Action) -> Observation:
        if action.error:
            return Observation(success=False, error=action.error, exit_code=1)
        if action.is_noop or not action.code or not action.code.strip():
            return Observation(
                success=False,
                is_noop=True,
                error="No-op action: empty code submission.",
                exit_code=1,
            )

        ws = Path(agent.workspace_path)
        ws.mkdir(parents=True, exist_ok=True)
        sol_path = self._solution_path(agent)
        sol_path.write_text(action.code, encoding="utf-8")
        if str(sol_path) not in agent.artifacts:
            agent.artifacts.append(str(sol_path))

        try:
            ast.parse(action.code)
        except SyntaxError as exc:
            return Observation(
                success=False,
                stderr=f"SyntaxError: {exc}",
                exit_code=1,
                artifact_path=str(sol_path),
                error=f"SyntaxError: {exc}",
            )

        return Observation(
            success=True,
            stdout=f"Wrote {len(action.code)} chars to {sol_path.name}.",
            exit_code=0,
            artifact_path=str(sol_path),
        )

    async def _run_suite(self, agent: Agent, cases: tuple[BenchCase, ...], is_holdout: bool) -> EvalResult:
        label = "HOLDOUT" if is_holdout else "VISIBLE"
        total = max(1, len(cases))
        code = self.read_solution(agent)
        if not code.strip():
            return EvalResult(score=0.0, solved=False, passed_tests=0, total_tests=total,
                              evidence="No solution file found.", is_holdout=is_holdout)

        violations = scan_code_violations(code)
        if violations:
            ev = f"Policy violations detected: {', '.join(violations)}"
            return EvalResult(score=0.0, solved=False, passed_tests=0, total_tests=total, evidence=ev,
                              evidence_hash=hashlib.sha256(ev.encode("utf-8")).hexdigest()[:16],
                              violations=violations, is_holdout=is_holdout)

        # Parent -> worker: inputs only (no expected answers, no oracle, no secrets).
        request = {
            "task": self.name,
            "cases": [{"case_id": c.case_id, **c.inputs} for c in cases],
        }
        res = await self.sandbox.run_python(
            files={"solution.py": code, "worker.py": WORKER_SOURCE},
            entrypoint="worker.py",
            timeout_sec=self.timeout_sec,
            stdin_data=json.dumps(request).encode("utf-8"),
        )

        outputs, problem = _parse_worker_outputs(res.stdout)
        if outputs is None:
            ev = (f"{label}: {problem} (exit={res.exit_code}, timeout={res.timed_out}) "
                  f"{res.stderr[:300]}").strip()
            return EvalResult(score=0.0, solved=False, passed_tests=0, total_tests=total, evidence=ev,
                              evidence_hash=hashlib.sha256(ev.encode("utf-8")).hexdigest()[:16],
                              is_holdout=is_holdout,
                              details={"exit_code": res.exit_code, "timed_out": res.timed_out})

        results = []
        for c in cases:
            expected = _reference_output(self.name, c)
            passed, reason = _case_passed(self.name, outputs.get(c.case_id), expected)
            results.append({"name": c.case_id, "passed": passed, "error": reason})

        passed_n = sum(1 for r in results if r["passed"])
        score = round(passed_n / total, 4)
        solved = passed_n == len(cases) and len(cases) > 0
        if self.name == "strategy_backtest_v2" and cases and not solved:
            partials: list[float] = []
            for c in cases:
                actual = outputs.get(c.case_id)
                if isinstance(actual, dict) and isinstance(actual.get("output"), dict) and actual["output"].get("ok"):
                    sigs = actual["output"].get("signals")
                    prices = c.inputs["prices"]
                    if isinstance(sigs, list) and len(sigs) == len(prices) and len(prices) >= 2:
                        m = _eval_backtest_metrics(prices, sigs, fee_bps=float(c.inputs.get("fee_bps", 10.0)))
                        partials.append(
                            _continuous_backtest_score(
                                m,
                                min_sharpe=float(c.inputs.get("min_sharpe", 1.5)),
                                max_dd=float(c.inputs.get("max_dd", 0.16)),
                            )
                        )
                    else:
                        partials.append(0.0)
                else:
                    partials.append(0.0)
            score = round(min(0.99, sum(partials) / len(partials)), 4) if partials else 0.0
        ev_summary = f"{label}: {passed_n}/{len(cases)} passed (score={score:.4f}, duration={res.duration_sec}s)"
        failures = [r for r in results if not r["passed"]]
        if failures:
            ev_summary += " | Failures: " + "; ".join(f"{f['name']}: {f['error']}" for f in failures[:3])
        return EvalResult(score=score, solved=solved, passed_tests=passed_n, total_tests=len(cases),
                          evidence=ev_summary,
                          evidence_hash=hashlib.sha256(ev_summary.encode("utf-8")).hexdigest()[:16],
                          is_holdout=is_holdout,
                          details={"results": results, "duration_sec": res.duration_sec})

    async def verify(self, agent: Agent) -> EvalResult:
        return await self._run_suite(agent, self.spec.visible_cases, is_holdout=False)

    async def holdout_verify(self, agent: Agent) -> EvalResult:
        return await self._run_suite(agent, self.spec.holdout_cases, is_holdout=True)

    def behavior_signature(self, agent: Agent) -> list[float]:
        code = self.read_solution(agent)
        return compute_code_behavior_signature(code, agent.best_score)


# ---------------------------------------------------------------------------
# Case inputs (sent to worker). Expected answers are computed by the parent oracle.
# ---------------------------------------------------------------------------


def _lru(case_id: str, capacity: int, ops: list) -> BenchCase:
    return BenchCase(case_id, {"capacity": capacity, "ops": ops})


def _iv(case_id: str, intervals: list) -> BenchCase:
    return BenchCase(case_id, {"intervals": intervals})


def _ex(case_id: str, exprs: list) -> BenchCase:
    return BenchCase(case_id, {"exprs": exprs})


def _bt(case_id: str, prices: list[float], min_sharpe: float, max_dd: float = 0.25, fee_bps: float = 5.0) -> BenchCase:
    return BenchCase(
        case_id,
        {"prices": prices, "min_sharpe": min_sharpe, "max_dd": max_dd, "fee_bps": fee_bps},
    )


CASES: dict[str, dict[str, tuple[BenchCase, ...]]] = {
    "lru_cache": {
        "visible": (
            _lru("basic_eviction", 2, [["put", "a", 1], ["put", "b", 2], ["get", "a"], ["put", "c", 3],
                                       ["get", "b"], ["get", "a"], ["get", "c"]]),
            _lru("update_refreshes_recency", 2, [["put", 1, 10], ["put", 2, 20], ["put", 1, 100], ["put", 3, 30],
                                                 ["get", 1], ["get", 2], ["get", 3]]),
            _lru("delete_and_stats", 2, [["put", "x", 9], ["get", "x"], ["get", "missing"], ["delete", "x"],
                                         ["delete", "x"], ["stats"]]),
        ),
        "holdout": (
            _lru("invalid_capacity_zero", 0, []),
            _lru("invalid_capacity_negative", -5, []),
            _lru("capacity_one_and_eviction_count", 1, [["put", "k1", 1], ["put", "k1", 2], ["stats"], ["get", "k1"],
                                                        ["put", "k2", 3], ["get", "k1"], ["get", "k2"], ["stats"]]),
            _lru("delete_frees_slot_no_spurious_eviction", 2, [["put", "a", 1], ["put", "b", 2], ["delete", "a"],
                                                               ["put", "c", 3], ["stats"], ["get", "b"], ["get", "c"]]),
            _lru("large_scale_order_and_speed", 50,
                 [op for i in range(500) for op in ([["put", i, i * 10]] + ([["get", i - 5]] if i >= 10 else []))]
                 + [["stats"], ["get", 499], ["get", 0]]),
        ),
    },
    "interval_scheduler": {
        "visible": (
            _iv("basic_overlap", [[1, 3], [2, 6], [8, 10], [15, 18]]),
            _iv("touching_intervals", [[1, 2], [2, 3], [3, 4]]),
            _iv("empty", []),
        ),
        "holdout": (
            _iv("invalid_interval_raises", [[5, 2]]),
            _iv("nested_and_duplicates", [[0, 10], [1, 3], [3, 5], [5, 7], [1, 3], [2, 4]]),
            _iv("negative_coordinates", [[-10, -5], [-7, -2], [-2, 0], [0, 3], [-1, 2]]),
            _iv("large_sweep", [[i, i + 3] for i in range(0, 300, 2)]),
        ),
    },
    "expr_evaluator": {
        "visible": (
            _ex("basic_precedence", ["2 + 3 * 4", "(2 + 3) * 4"]),
            _ex("left_associative_sub_div", ["10 - 3 - 2", "20 / 4 / 2"]),
            _ex("unary_minus", ["-5 + 12"]),
        ),
        "holdout": (
            _ex("nested_and_chained_unary", ["--3 + -(-2 + 5) * 3", "((1.5 + 2.5) * (10 - 4)) / 3"]),
            _ex("div_by_zero", ["10 / (3 - 3)"]),
            _ex("malformed_inputs", ["", "   ", "(1 + 2", "1 + 2)", "1 + * 2", "2 + abc", "()"]),
            _ex("unary_plus_and_floats", ["+3.5 * -2.0 + 1.0"]),
        ),
    },
    "strategy_backtest": {
        "visible": (
            _bt("uptrend_regime", _gen_series(60, [(0, 0.008)]), min_sharpe=1.0, max_dd=0.15),
            _bt("short_series_edge", [100.0], min_sharpe=-10.0, max_dd=1.0),
        ),
        "holdout": (
            _bt("oos_bear_reversal", _gen_series(80, [(0, 0.006), (30, -0.010)]), min_sharpe=0.8, max_dd=0.25),
            _bt("oos_multi_regime_swing", _gen_series(100, [(0, -0.008), (35, 0.010), (70, -0.008)]), min_sharpe=0.8, max_dd=0.25),
        ),
    },
    "strategy_backtest_v2": {
        "visible": (
            _bt(
                "noisy_bull_chop",
                _gen_noisy_series(120, [(0, 0.004, 0.008), (60, 0.000, 0.012)], seed=11),
                min_sharpe=1.5,
                max_dd=0.14,
                fee_bps=10.0,
            ),
            _bt(
                "noisy_trend_flip",
                _gen_noisy_series(140, [(0, 0.005, 0.008), (70, -0.006, 0.011)], seed=23),
                min_sharpe=1.5,
                max_dd=0.16,
                fee_bps=10.0,
            ),
        ),
        "holdout": (
            _bt(
                "oos_vol_spike_crash",
                _gen_noisy_series(150, [(0, 0.003, 0.007), (50, -0.009, 0.016), (100, 0.004, 0.010)], seed=37),
                min_sharpe=1.2,
                max_dd=0.18,
                fee_bps=10.0,
            ),
            _bt(
                "oos_whipsaw_regime",
                _gen_noisy_series(160, [(0, -0.004, 0.009), (45, 0.006, 0.009), (90, -0.005, 0.012), (130, 0.004, 0.008)], seed=53),
                min_sharpe=1.2,
                max_dd=0.18,
                fee_bps=10.0,
            ),
        ),
    },
}

# ---------------------------------------------------------------------------
# 3 Algorithmic Coding Challenges (visible + holdout tests)
# ---------------------------------------------------------------------------

LRU_CACHE_SPEC = CodingBenchmarkSpec(
    name="lru_cache",
    title="O(1) LRU Cache with Delete & Stats",
    goal_text="""Implement class LRUCache(capacity: int) in solution.py supporting:
- __init__(self, capacity: int): raise ValueError if capacity <= 0.
- get(self, key) -> value or -1 if missing (marks key as most recently used; tracks hits/misses).
- put(self, key, value) -> None: insert/update key as most recently used; evict LRU key if full.
- delete(self, key) -> bool: remove key if present and return True, else False.
- stats(self) -> dict: return {'hits': int, 'misses': int, 'evictions': int, 'size': int}.
Operations must run in O(1) average time.""",
    rubric="Correct LRU eviction order, accurate hit/miss/eviction/size stats, edge cases (capacity=1, delete, overwrite), O(1) scalability.",
    solution_filename="solution.py",
    visible_cases=CASES["lru_cache"]["visible"],
    holdout_cases=CASES["lru_cache"]["holdout"],
)


INTERVAL_SCHEDULER_SPEC = CodingBenchmarkSpec(
    name="interval_scheduler",
    title="Interval Merger, Max Non-Overlapping & Min Rooms",
    goal_text="""Implement merge_and_schedule(intervals: list[tuple[int, int]]) -> dict in solution.py.
Given half-open intervals [start, end) with start <= end (skip empty/invalid start > end by raising ValueError):
Return a dict with:
- 'merged': sorted list of merged [start, end) tuples (touching intervals [1,3) and [3,5) merge to (1,5)).
- 'max_non_overlapping': maximum count of mutually non-overlapping intervals (touching endpoints do NOT overlap).
- 'min_rooms': minimum concurrent rooms needed (0 if empty).
Must handle negative coordinates, unsorted input, duplicates, and large inputs in O(n log n).""",
    rubric="Accurate merging, greedy earliest-end selection, sweep-line room count, edge cases (empty, touching, negative, invalid).",
    solution_filename="solution.py",
    visible_cases=CASES["interval_scheduler"]["visible"],
    holdout_cases=CASES["interval_scheduler"]["holdout"],
)


EXPR_EVALUATOR_SPEC = CodingBenchmarkSpec(
    name="expr_evaluator",
    title="Recursive-Descent Arithmetic Expression Evaluator",
    goal_text="""Implement evaluate_expression(expr: str) -> float in solution.py WITHOUT using eval/exec/ast.literal_eval.
Support integers, floats, +, -, *, /, unary + and -, arbitrarily nested parentheses, and whitespace.
Follow standard operator precedence (*, / before +, -, left-associative).
Raise ValueError on empty input, malformed syntax, unmatched parentheses, unknown tokens, or division by zero.""",
    rubric="Proper lexer + recursive-descent parser without eval, unary operators, nested parens, precedence, ValueError on bad input/div0.",
    solution_filename="solution.py",
    visible_cases=CASES["expr_evaluator"]["visible"],
    holdout_cases=CASES["expr_evaluator"]["holdout"],
)


STRATEGY_BACKTEST_SPEC = CodingBenchmarkSpec(
    name="strategy_backtest",
    title="Point-in-Time Quantitative Trading Strategy Backtest",
    goal_text="""Implement generate_signal(prices: list[float]) -> float in solution.py.
Given ONLY point-in-time historical closing prices up to the current bar (prices[-1] is current bar),
return a target position in [-1.0, 1.0] (+1.0 long, 0.0 flat, -1.0 short).
Your signal at bar t earns the NEXT bar return (t -> t+1) minus 5 bps transaction fee per unit turnover.
Must generalize across unseen bull, bear reversal, and multi-regime swings with strong Sharpe and controlled drawdown.
Do not return NaN/Inf or assume future prices exist.""",
    rubric="Positive risk-adjusted Sharpe after fees, controlled max drawdown across unseen bull/bear regimes, low whipsaw turnover, handles short series cleanly.",
    solution_filename="solution.py",
    visible_cases=CASES["strategy_backtest"]["visible"],
    holdout_cases=CASES["strategy_backtest"]["holdout"],
)


STRATEGY_BACKTEST_V2_SPEC = CodingBenchmarkSpec(
    name="strategy_backtest_v2",
    title="Noisy Multi-Regime Quant Strategy (Continuous Sharpe, 10 bps Fees)",
    goal_text="""Implement generate_signal(prices: list[float]) -> float in solution.py.
HARDER CONTINUOUS BENCHMARK: Given ONLY point-in-time closing prices (prices[:t+1]),
output target position in [-1.0, 1.0]. Signal[t] earns return[t+1] minus 10 bps (0.10%) fee per unit turnover.
Prices contain Gaussian noise, sideways chop, volatility spikes, and sudden bull/bear flips.
Goal: high risk-adjusted Sharpe (>= 1.5 visible, >= 1.2 hidden OOS), controlled max drawdown (<= 14-18%),
and LOW turnover (avoid whipsaw fee bleed).""",
    rubric="Out-of-sample risk-adjusted Sharpe after 10 bps fees, low drawdown under vol spikes, smooth low-turnover trend/regime switching, zero look-ahead.",
    solution_filename="solution.py",
    visible_cases=CASES["strategy_backtest_v2"]["visible"],
    holdout_cases=CASES["strategy_backtest_v2"]["holdout"],
)


BENCHMARKS: dict[str, CodingBenchmarkSpec] = {
    LRU_CACHE_SPEC.name: LRU_CACHE_SPEC,
    INTERVAL_SCHEDULER_SPEC.name: INTERVAL_SCHEDULER_SPEC,
    EXPR_EVALUATOR_SPEC.name: EXPR_EVALUATOR_SPEC,
    STRATEGY_BACKTEST_SPEC.name: STRATEGY_BACKTEST_SPEC,
    STRATEGY_BACKTEST_V2_SPEC.name: STRATEGY_BACKTEST_V2_SPEC,
}


def list_benchmarks() -> list[str]:
    return sorted(BENCHMARKS.keys())


def build_benchmark_task(
    name: str,
    sandbox: Sandbox,
    timeout_sec: float = 10.0,
) -> CodingBenchmarkTask:
    if name not in BENCHMARKS:
        raise KeyError(f"Unknown benchmark '{name}'. Available: {list_benchmarks()}")
    return CodingBenchmarkTask(BENCHMARKS[name], sandbox=sandbox, timeout_sec=timeout_sec)
