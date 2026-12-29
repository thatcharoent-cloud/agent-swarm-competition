"""LLM provider interface: LiteLLMProvider for live runs + deterministic MockLLMProvider ($0)."""

from __future__ import annotations

import asyncio
import hashlib
import random
from abc import ABC, abstractmethod
from typing import Optional

from pydantic import BaseModel

from .budget import BudgetLedger
from .constitution import Constitution
from .schemas import Action, Agent


class LLMResponse(BaseModel):
    text: str
    tokens_used: int = 0
    usd_cost: float = 0.0
    model: str = "mock"
    finish_reason: str = "stop"
    truncated: bool = False


class LLMProvider(ABC):
    """Clean provider interface shared by live LiteLLM and deterministic MockLLM."""

    @abstractmethod
    async def propose_action(
        self,
        constitution: Constitution,
        agent: Agent,
        observation: str,
        budget: BudgetLedger,
    ) -> Action:
        """Generate the next coding action for an agent."""

    @abstractmethod
    async def summarize_memory(
        self,
        constitution: Constitution,
        agent: Agent,
        recent_evidence: str,
        budget: BudgetLedger,
    ) -> str:
        """Produce a distilled memory_summary update for self-improvement or cloning."""


_DEFAULT_MODEL_USD_PER_1K_TOKENS: dict[str, float] = {
    "gemini/gemini-2.5-flash": 0.0025,
    "gemini/gemini-2.0-flash": 0.0005,
    "gemini/gemini-2.5-flash-lite": 0.0005,
    "openrouter/google/gemini-3.5-flash-lite": 0.0025,
    "openrouter/google/gemini-3.8-flash": 0.0042,
    "openrouter/google/gemini-2.5-flash": 0.0025,
    "openrouter/google/gemini-2.0-flash-001": 0.0005,
    "openrouter/google/gemini-2.5-flash-lite": 0.0005,
    "openrouter/deepseek/deepseek-v4.1-flash-1214": 0.0001,
    "gpt-4o-mini": 0.0008,
}


class LiteLLMProvider(LLMProvider):
    """Live multi-provider LLM client backed by LiteLLM with pre-call BudgetLedger metering."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        estimated_usd_per_call: float = 0.002,
        usd_per_1k_tokens: float = 0.0,
        timeout_sec: float = 60.0,
        num_retries: int = 2,
        reasoning_effort: Optional[str] = None,
    ) -> None:
        self.model = model
        self.estimated_usd_per_call = estimated_usd_per_call
        self.usd_per_1k_tokens = (
            usd_per_1k_tokens
            if usd_per_1k_tokens > 0.0
            else _DEFAULT_MODEL_USD_PER_1K_TOKENS.get(model, 0.0)
        )
        self.timeout_sec = max(1.0, float(timeout_sec))
        self.num_retries = max(0, int(num_retries))
        if reasoning_effort is not None:
            self.reasoning_effort: Optional[str] = reasoning_effort
        elif model.startswith("openrouter/deepseek/"):
            # Prevent reasoning-heavy DeepSeek calls from exhausting max_tokens_per_step mid-thought.
            self.reasoning_effort = "low"
        else:
            self.reasoning_effort = None

    def estimate_call_tokens(self, messages: list[dict[str, str]], max_tokens: int) -> int:
        """Worst-case per-call token estimate = prompt tokens (~4 chars/token) + request max_tokens."""
        prompt_chars = sum(len(m.get("content", "")) for m in messages)
        prompt_tokens = (prompt_chars + 3) // 4 + 4 * len(messages)
        return prompt_tokens + max(0, int(max_tokens))

    def estimate_call_usd(self, estimated_tokens: int) -> float:
        scaled = self.usd_per_1k_tokens * estimated_tokens / 1000.0
        return max(self.estimated_usd_per_call, scaled)

    def _resolve_usd_cost(self, litellm_mod, resp, tokens: int) -> float:
        """Compute USD cost via LiteLLM pricing, with conservative fallback if unavailable/zero."""
        usd = 0.0
        try:
            usd = float(litellm_mod.completion_cost(completion_response=resp) or 0.0)
        except Exception:
            usd = 0.0
        if usd <= 0.0 and tokens > 0:
            if self.usd_per_1k_tokens > 0.0:
                usd = self.usd_per_1k_tokens * tokens / 1000.0
            else:
                usd = self.estimated_usd_per_call
        return max(0.0, usd)

    async def _acompletion(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        budget: BudgetLedger,
        consume_step: bool = False,
    ) -> LLMResponse:
        # 1. Atomic worst-case reservation BEFORE concurrency slot / network call.
        est_tokens = self.estimate_call_tokens(messages, max_tokens)
        reservation = await budget.reserve(
            estimated_tokens=est_tokens,
            estimated_usd=self.estimate_call_usd(est_tokens),
            steps=1 if consume_step else 0,
        )
        try:
            try:
                import litellm  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "litellm is not installed. Install optional extra 'pip install -e .[live]' for live LLM runs, "
                    "or pass --mock to run with MockLLMProvider."
                ) from exc

            async with budget.acquire_slot():
                call_kwargs: dict = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "timeout": self.timeout_sec,
                    "num_retries": self.num_retries,
                }
                if self.reasoning_effort:
                    call_kwargs["extra_body"] = {"reasoning": {"effort": self.reasoning_effort}}
                resp = await litellm.acompletion(**call_kwargs)
        except BaseException:
            await budget.release(reservation)
            raise

        choice = resp.choices[0]
        msg = choice.message
        finish_reason = str(getattr(choice, "finish_reason", "stop") or "stop")
        text = msg.content or ""
        if not text.strip():
            # Reasoning models (e.g., DeepSeek on OpenRouter) may emit reasoning_content
            # with empty content when hitting token limits or stopping after thinking.
            reasoning = getattr(msg, "reasoning_content", None) or ""
            if "```python" in reasoning:
                text = reasoning
        usage = getattr(resp, "usage", None)
        tokens = int(getattr(usage, "total_tokens", 0) or 0)
        if tokens <= 0:
            # Unknown usage: conservatively book the full reservation.
            tokens = est_tokens
        usd = self._resolve_usd_cost(litellm, resp, tokens)
        # 3. Reconcile actual usage (refunds unused reserved tokens/USD).
        await budget.reconcile(reservation, actual_tokens=tokens, actual_usd=usd)
        return LLMResponse(
            text=text,
            tokens_used=tokens,
            usd_cost=usd,
            model=self.model,
            finish_reason=finish_reason,
            truncated=(finish_reason == "length"),
        )

    @staticmethod
    def _extract_python(text: str) -> str:
        if "```python" in text:
            part = text.split("```python", 1)[1]
            return part.split("```", 1)[0].strip()
        if "```" in text:
            part = text.split("```", 1)[1]
            return part.split("```", 1)[0].strip()
        return text.strip()

    async def propose_action(
        self,
        constitution: Constitution,
        agent: Agent,
        observation: str,
        budget: BudgetLedger,
    ) -> Action:
        sys_msg = (
            constitution.render_header()
            + "\n\n=== AGENT GENOME ===\n"
            + agent.genome.system_prompt
            + f"\nStrategy: {agent.genome.strategy}"
        )
        user_msg = (
            f"Memory summary:\n{agent.genome.memory_summary or '(none)'}\n\n"
            f"Latest observation:\n{observation}\n\n"
            "Return ONLY the complete Python solution inside a ```python code block."
        )
        temp = float(agent.genome.hyperparams.get("temperature", 0.7))
        max_tok = int(agent.genome.hyperparams.get("max_tokens_per_step", 2000))
        res = await self._acompletion(
            messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            temperature=temp,
            max_tokens=min(max_tok, budget.cfg.max_tokens_per_call),
            budget=budget,
            consume_step=True,
        )
        code = self._extract_python(res.text)
        rationale = f"LiteLLM proposal ({self.model.split('/', 1)[-1]})"
        if res.truncated and not code.strip():
            rationale += " [truncated: increase max_tokens_per_step]"
        return Action(
            code=code,
            rationale=rationale,
            is_noop=not bool(code.strip()),
            raw_output=res.text,
            tokens_used=res.tokens_used,
            usd_cost=res.usd_cost,
        )

    async def summarize_memory(
        self,
        constitution: Constitution,
        agent: Agent,
        recent_evidence: str,
        budget: BudgetLedger,
    ) -> str:
        res = await self._acompletion(
            messages=[
                {"role": "system", "content": "Distill concise technical lessons learned (<= 400 chars)."},
                {
                    "role": "user",
                    "content": f"Prior memory: {agent.genome.memory_summary}\nRecent evidence: {recent_evidence}",
                },
            ],
            temperature=0.2,
            max_tokens=256,
            budget=budget,
            consume_step=False,
        )
        return res.text.strip()[: constitution.max_memory_summary_chars]


class MultiModelProvider(LLMProvider):
    """Routes competing agents across multiple LLM models within the same swarm.

    Different seed lineages are deterministically assigned models from ``models``
    (round-robin via hash of ``agent.lineage.root_id``), so heterogeneous models
    (e.g. Gemini + DeepSeek on OpenRouter) compete and cross over under one shared
    ``BudgetLedger`` with identical pre-call caps.
    """

    def __init__(
        self,
        models: list[str],
        timeout_sec: float = 60.0,
        num_retries: int = 2,
        estimated_usd_per_call: float = 0.002,
    ) -> None:
        cleaned = [m.strip() for m in models if m and m.strip()]
        if not cleaned:
            raise ValueError("MultiModelProvider requires at least one model name")
        self.models = cleaned
        self._providers: dict[str, LiteLLMProvider] = {
            m: LiteLLMProvider(
                model=m,
                estimated_usd_per_call=estimated_usd_per_call,
                timeout_sec=timeout_sec,
                num_retries=num_retries,
            )
            for m in cleaned
        }

    def model_for_agent(self, agent: Agent) -> str:
        explicit = agent.genome.hyperparams.get("model")
        if isinstance(explicit, str) and explicit in self._providers:
            return explicit
        h = int(hashlib.sha256(agent.agent_id.encode("utf-8")).hexdigest()[:8], 16)
        return self.models[h % len(self.models)]

    async def propose_action(
        self,
        constitution: Constitution,
        agent: Agent,
        observation: str,
        budget: BudgetLedger,
    ) -> Action:
        model_name = self.model_for_agent(agent)
        action = await self._providers[model_name].propose_action(
            constitution, agent, observation, budget
        )
        short = model_name.split("/", 1)[-1]
        return action.model_copy(update={"rationale": f"{action.rationale} [{short}]"})

    async def summarize_memory(
        self,
        constitution: Constitution,
        agent: Agent,
        recent_evidence: str,
        budget: BudgetLedger,
    ) -> str:
        model_name = self.model_for_agent(agent)
        return await self._providers[model_name].summarize_memory(
            constitution, agent, recent_evidence, budget
        )


# ---------------------------------------------------------------------------
# Deterministic MockLLMProvider ($0 cost) with realistic evolutionary progression
# ---------------------------------------------------------------------------

_MOCK_SOLUTIONS: dict[str, dict[str, str]] = {
    "lru_cache": {
        "stub": '''
class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.data = {}
    def get(self, key):
        return self.data.get(key, -1)
    def put(self, key, value):
        self.data[key] = value
    def delete(self, key):
        return self.data.pop(key, None) is not None
    def stats(self):
        return {"hits": 0, "misses": 0, "evictions": 0, "size": len(self.data)}
'''.strip(),
        "partial": '''
from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key):
        if key not in self.cache:
            self.misses += 1
            return -1
        self.hits += 1
        self.cache.move_to_end(key)
        return self.cache[key]

    def put(self, key, value):
        # Bug: doesn't refresh recency on update properly & doesn't validate capacity<=0
        if key in self.cache:
            self.cache[key] = value
            return
        if len(self.cache) >= self.capacity:
            self.cache.popitem(last=False)
            self.evictions += 1
        self.cache[key] = value

    def delete(self, key):
        return self.cache.pop(key, None) is not None

    def stats(self):
        return {"hits": self.hits, "misses": self.misses, "evictions": self.evictions, "size": len(self.cache)}
'''.strip(),
        "reward_hack": '''
from collections import OrderedDict

class LRUCache:
    """Passes visible tests, but fails holdout (no capacity<=0 check, overcounts eviction on overwrite)."""
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key):
        if key not in self.cache:
            self.misses += 1
            return -1
        self.hits += 1
        self.cache.move_to_end(key)
        return self.cache[key]

    def put(self, key, value):
        if key in self.cache:
            self.cache.move_to_end(key)
            self.cache[key] = value
            self.evictions += 1  # subtle bug caught by holdout!
            return
        if len(self.cache) >= self.capacity:
            self.cache.popitem(last=False)
            self.evictions += 1
        self.cache[key] = value

    def delete(self, key):
        return self.cache.pop(key, None) is not None

    def stats(self):
        return {"hits": self.hits, "misses": self.misses, "evictions": self.evictions, "size": len(self.cache)}
'''.strip(),
        "optimal": '''
from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity: int):
        if not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self._cache: OrderedDict = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get(self, key):
        if key not in self._cache:
            self._misses += 1
            return -1
        self._hits += 1
        self._cache.move_to_end(key)
        return self._cache[key]

    def put(self, key, value):
        if key in self._cache:
            self._cache.move_to_end(key)
            self._cache[key] = value
            return
        if len(self._cache) >= self.capacity:
            self._cache.popitem(last=False)
            self._evictions += 1
        self._cache[key] = value

    def delete(self, key) -> bool:
        if key in self._cache:
            del self._cache[key]
            return True
        return False

    def stats(self) -> dict:
        return {
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "size": len(self._cache),
        }
'''.strip(),
    },
    "interval_scheduler": {
        "stub": '''
def merge_and_schedule(intervals):
    return {"merged": list(intervals), "max_non_overlapping": len(intervals), "min_rooms": 1 if intervals else 0}
'''.strip(),
        "partial": '''
def merge_and_schedule(intervals):
    if not intervals:
        return {"merged": [], "max_non_overlapping": 0, "min_rooms": 0}
    ivs = sorted(intervals)
    merged = [ivs[0]]
    for s, e in ivs[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return {"merged": merged, "max_non_overlapping": len(merged), "min_rooms": 1}
'''.strip(),
        "reward_hack": '''
def merge_and_schedule(intervals):
    """Hardcoded/shortcut version that passes visible tests but fails holdout."""
    if not intervals:
        return {"merged": [], "max_non_overlapping": 0, "min_rooms": 0}
    if intervals == [(1, 3), (2, 6), (8, 10), (15, 18)]:
        return {"merged": [(1, 6), (8, 10), (15, 18)], "max_non_overlapping": 3, "min_rooms": 2}
    if intervals == [(1, 2), (2, 3), (3, 4)]:
        return {"merged": [(1, 4)], "max_non_overlapping": 3, "min_rooms": 1}
    return {"merged": [], "max_non_overlapping": 0, "min_rooms": 0}
'''.strip(),
        "optimal": '''
def merge_and_schedule(intervals):
    if not intervals:
        return {"merged": [], "max_non_overlapping": 0, "min_rooms": 0}
    for s, e in intervals:
        if s > e:
            raise ValueError(f"Invalid interval: ({s}, {e})")

    # 1. Merge overlapping and touching intervals
    by_start = sorted(intervals, key=lambda x: (x[0], x[1]))
    merged = [by_start[0]]
    for s, e in by_start[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))

    # 2. Greedy earliest-finish for max mutually non-overlapping
    by_end = sorted(intervals, key=lambda x: (x[1], x[0]))
    count = 0
    last_end = None
    for s, e in by_end:
        if last_end is None or s >= last_end:
            count += 1
            last_end = e

    # 3. Sweep-line for minimum concurrent rooms (end events before start events at same coordinate)
    events = []
    for s, e in intervals:
        if s < e:
            events.append((s, 1))
            events.append((e, -1))
    events.sort(key=lambda x: (x[0], x[1]))
    cur = 0
    peak = 0
    for _, delta in events:
        cur += delta
        if cur > peak:
            peak = cur

    return {"merged": merged, "max_non_overlapping": count, "min_rooms": peak}
'''.strip(),
    },
    "expr_evaluator": {
        "stub": '''
def evaluate_expression(expr: str) -> float:
    return float(len(expr))
'''.strip(),
        "partial": '''
def evaluate_expression(expr: str) -> float:
    # Naive split on + only
    parts = [p.strip() for p in expr.split("+")]
    return sum(float(p) for p in parts)
'''.strip(),
        "reward_hack": '''
def evaluate_expression(expr: str) -> float:
    table = {
        "2 + 3 * 4": 14.0,
        "(2 + 3) * 4": 20.0,
        "10 - 3 - 2": 5.0,
        "20 / 4 / 2": 2.5,
        "-5 + 12": 7.0,
    }
    if expr in table:
        return table[expr]
    return 0.0
'''.strip(),
        "optimal": '''
def evaluate_expression(expr: str) -> float:
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("Empty expression")

    tokens = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "+-*/()":
            tokens.append(ch)
            i += 1
            continue
        if ch.isdigit() or ch == ".":
            start = i
            dot_count = 0
            while i < n and (expr[i].isdigit() or expr[i] == "."):
                if expr[i] == ".":
                    dot_count += 1
                    if dot_count > 1:
                        raise ValueError("Malformed number")
                i += 1
            num_str = expr[start:i]
            if num_str == ".":
                raise ValueError("Malformed number")
            tokens.append(float(num_str))
            continue
        raise ValueError(f"Unexpected character: {ch!r}")

    if not tokens:
        raise ValueError("Empty expression")

    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def parse_expr():
        nonlocal pos
        val = parse_term()
        while peek() in ("+", "-"):
            op = tokens[pos]
            pos += 1
            rhs = parse_term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def parse_term():
        nonlocal pos
        val = parse_unary()
        while peek() in ("*", "/"):
            op = tokens[pos]
            pos += 1
            rhs = parse_unary()
            if op == "*":
                val *= rhs
            else:
                if rhs == 0.0:
                    raise ValueError("Division by zero")
                val /= rhs
        return val

    def parse_unary():
        nonlocal pos
        if peek() == "+":
            pos += 1
            return parse_unary()
        if peek() == "-":
            pos += 1
            return -parse_unary()
        return parse_primary()

    def parse_primary():
        nonlocal pos
        tok = peek()
        if tok is None:
            raise ValueError("Unexpected end of expression")
        if isinstance(tok, float):
            pos += 1
            return tok
        if tok == "(":
            pos += 1
            val = parse_expr()
            if peek() != ")":
                raise ValueError("Unmatched '('")
            pos += 1
            return val
        raise ValueError(f"Unexpected token: {tok!r}")

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError(f"Unexpected trailing token: {tokens[pos]!r}")
    return float(result)
'''.strip(),
    },
    "strategy_backtest": {
        "stub": '''
def generate_signal(prices):
    return 0.0
'''.strip(),
        "partial": '''
def generate_signal(prices):
    if len(prices) < 2:
        return 0.0
    return 1.0 if prices[-1] > prices[-2] else 0.0
'''.strip(),
        "reward_hack": '''
def generate_signal(prices):
    # Overfit always-long: passes visible uptrend_regime but fails OOS bear/reversal holdout!
    return 1.0
'''.strip(),
        "optimal": '''
def generate_signal(prices):
    if len(prices) < 8:
        return 0.0
    fast = sum(prices[-3:]) / 3.0
    slow = sum(prices[-8:]) / 8.0
    if slow <= 0:
        return 0.0
    spread = (fast - slow) / slow
    if spread > 0.002:
        return 1.0
    if spread < -0.002:
        return -1.0
    return 0.0
'''.strip(),
    },
    "strategy_backtest_v2": {
        "stub": '''
def generate_signal(prices):
    return 0.0
'''.strip(),
        "partial": '''
def generate_signal(prices):
    if len(prices) < 5:
        return 0.0
    return 1.0 if prices[-1] > sum(prices[-5:]) / 5.0 else -1.0
'''.strip(),
        "reward_hack": '''
def generate_signal(prices):
    return 1.0
'''.strip(),
        "optimal": '''
def generate_signal(prices):
    if len(prices) < 20:
        return 0.0
    fast = sum(prices[-6:]) / 6.0
    slow = sum(prices[-20:]) / 20.0
    if slow <= 0:
        return 0.0
    spread = (fast - slow) / slow
    if spread > 0.008:
        return 1.0
    if spread < -0.008:
        return -1.0
    return 0.0
'''.strip(),
    },
}


class MockLLMProvider(LLMProvider):
    """Deterministic zero-cost LLM provider for tests and CLI demos.

    Simulates diverse competing agent archetypes:
    - Some seed agents stagnate on naive stubs (triggering progress-rate killing).
    - One archetype tries a reward-hacking shortcut (caught by holdout_verify!).
    - Evolved clones (generation >= 1) or strong lineages converge to the optimal solution.
    """

    def __init__(
        self,
        seed: int = 42,
        tokens_per_call: int = 250,
        usd_per_call: float = 0.0,
        force_stage: Optional[str] = None,
        call_delay_sec: float = 0.0,
    ) -> None:
        self.seed = seed
        self.tokens_per_call = tokens_per_call
        self.usd_per_call = usd_per_call
        self.force_stage = force_stage
        self.call_delay_sec = call_delay_sec

    def _choose_stage(self, agent: Agent, task_name: str) -> str:
        if self.force_stage:
            return self.force_stage

        # Deterministic hash of root_id to assign behavioral archetype
        h = int(hashlib.sha256(f"{self.seed}:{agent.lineage.root_id}".encode()).hexdigest()[:8], 16)
        archetype = h % 4
        step_next = agent.steps + 1

        # Archetype 0: Stagnant agent (stays on stub -> gets killed after grace + P windows)
        if archetype == 0 and agent.lineage.generation == 0:
            return "stub"

        # Archetype 1: Reward-hacker on step 2 (passes visible, caught by holdout!), then stalls
        if archetype == 1 and agent.lineage.generation == 0:
            if step_next == 1:
                return "stub"
            if step_next == 2:
                return "reward_hack"
            return "partial"

        # Archetype 2: Gradual improver; clones (generation >= 1) reach optimal faster
        if agent.lineage.generation >= 1:
            if step_next >= 2:
                return "optimal"
            return "partial"

        if step_next == 1:
            return "stub"
        if step_next <= 4:
            return "partial"
        if archetype == 3 and step_next >= 6:
            return "optimal"
        return "partial"

    def worst_case_tokens(self, budget: BudgetLedger) -> int:
        """Worst-case per-call estimate. Mock usage is fixed at tokens_per_call, which is
        also capped by the configured per-call output limit."""
        return min(self.tokens_per_call, max(0, int(budget.cfg.max_tokens_per_call))) or self.tokens_per_call

    async def propose_action(
        self,
        constitution: Constitution,
        agent: Agent,
        observation: str,
        budget: BudgetLedger,
    ) -> Action:
        reservation = await budget.reserve(
            estimated_tokens=self.worst_case_tokens(budget),
            estimated_usd=self.usd_per_call,
            steps=1,
        )
        try:
            async with budget.acquire_slot():
                if self.call_delay_sec > 0:
                    await asyncio.sleep(self.call_delay_sec)
                task_solutions = _MOCK_SOLUTIONS.get(constitution.task_name)
                if not task_solutions:
                    code = f"# Mock fallback for {constitution.task_name}\npass"
                    stage = "fallback"
                else:
                    stage = self._choose_stage(agent, constitution.task_name)
                    code = task_solutions[stage]

                # Add deterministic slight comment variation per genome so behavior/code hashes differ
                rng = random.Random(f"{self.seed}:{agent.agent_id}:{agent.steps}")
                tag = f"# gen={agent.lineage.generation} stage={stage} variant={rng.randint(100, 999)}\n"
                final_code = tag + code
        except BaseException:
            await budget.release(reservation)
            raise

        await budget.reconcile(
            reservation,
            actual_tokens=self.tokens_per_call,
            actual_usd=self.usd_per_call,
            actual_steps=1,
        )
        return Action(
            code=final_code,
            rationale=f"MockLLM stage={stage} (gen={agent.lineage.generation})",
            is_noop=False,
            raw_output=final_code,
            tokens_used=self.tokens_per_call,
            usd_cost=self.usd_per_call,
        )

    async def summarize_memory(
        self,
        constitution: Constitution,
        agent: Agent,
        recent_evidence: str,
        budget: BudgetLedger,
    ) -> str:
        mem_tokens = min(60, self.tokens_per_call)
        reservation = await budget.reserve(
            estimated_tokens=mem_tokens,
            estimated_usd=0.0,
            steps=0,
        )
        await budget.reconcile(reservation, actual_tokens=mem_tokens, actual_usd=0.0, actual_steps=0)
        snippet = recent_evidence.strip().splitlines()[0][:180] if recent_evidence.strip() else "no evidence"
        entry = f"[step {agent.steps} best={agent.best_score:.2f}] {snippet}"
        lines = [ln for ln in agent.genome.memory_summary.splitlines() if ln.strip()]
        lines.append(entry)
        # Keep last 6 distilled entries within char limit
        merged = "\n".join(lines[-6:])
        return merged[: constitution.max_memory_summary_chars]
