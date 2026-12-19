"""Pre-call global budget gate enforcing token, USD, tick, step, wall-clock, and concurrency caps.

Every LLM call goes through an ATOMIC reservation:

1. `reserve(estimated_tokens, estimated_usd, steps)` checks (under one `asyncio.Lock`)
   committed usage PLUS all outstanding reservations PLUS this call's worst-case estimate
   against the caps, and books the estimate before the call starts. Concurrent callers
   therefore cannot all pass a check against the same stale usage snapshot.
2. The caller acquires a concurrency slot and performs the call.
3. `reconcile(reservation, actual_tokens, actual_usd)` releases the reservation and books
   the actual usage (refunding unused reserved tokens/USD), or `release(reservation)`
   refunds everything if the call failed.
"""

from __future__ import annotations

import asyncio
import itertools
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncIterator

from .schemas import BudgetSnapshot, SwarmConfig


class BudgetExceededError(RuntimeError):
    """Raised when a pre-call budget check fails so no overspend occurs."""

    def __init__(self, reason: str, snapshot: BudgetSnapshot) -> None:
        self.reason = reason
        self.snapshot = snapshot
        super().__init__(f"Budget exceeded ({reason}): {snapshot.model_dump()}")


@dataclass
class Reservation:
    """Worst-case budget booked for one in-flight LLM call."""

    reservation_id: int
    tokens: int
    usd: float
    steps: int
    settled: bool = False


class BudgetLedger:
    """Async-safe global ledger with atomic reserve/reconcile around every LLM call."""

    def __init__(self, cfg: SwarmConfig) -> None:
        self.cfg = cfg
        self._start_time = time.monotonic()
        self._lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(cfg.max_concurrency)
        self._ids = itertools.count(1)
        self._open: dict[int, Reservation] = {}

        self.tokens_used: int = 0
        self.usd_used: float = 0.0
        self.ticks_used: int = 0
        self.steps_used: int = 0

        self.tokens_reserved: int = 0
        self.usd_reserved: float = 0.0
        self.steps_reserved: int = 0

    @property
    def elapsed_sec(self) -> float:
        return time.monotonic() - self._start_time

    @property
    def open_reservations(self) -> int:
        return len(self._open)

    def utilization_ratio(self) -> float:
        """Maximum utilization fraction across tokens, USD, ticks, steps, and wall clock.

        Outstanding reservations count toward utilization (conservative).
        """
        ratios = [
            (self.tokens_used + self.tokens_reserved) / max(1, self.cfg.max_tokens),
            (self.usd_used + self.usd_reserved) / max(1e-9, self.cfg.max_usd),
            self.ticks_used / max(1, self.cfg.max_ticks),
            (self.steps_used + self.steps_reserved) / max(1, self.cfg.max_total_steps),
            self.elapsed_sec / max(1e-9, self.cfg.wall_clock_timeout_sec),
        ]
        return min(1.0, max(ratios))

    def snapshot(self) -> BudgetSnapshot:
        return BudgetSnapshot(
            tokens_used=self.tokens_used,
            max_tokens=self.cfg.max_tokens,
            usd_used=round(self.usd_used, 6),
            max_usd=self.cfg.max_usd,
            ticks_used=self.ticks_used,
            max_ticks=self.cfg.max_ticks,
            steps_used=self.steps_used,
            max_steps=self.cfg.max_total_steps,
            elapsed_sec=round(self.elapsed_sec, 4),
            wall_clock_timeout_sec=self.cfg.wall_clock_timeout_sec,
            utilization_ratio=round(self.utilization_ratio(), 4),
        )

    def check_pre_tick(self, next_tick: int) -> None:
        snap = self.snapshot()
        if next_tick > self.cfg.max_ticks:
            raise BudgetExceededError("max_ticks", snap)
        if self.elapsed_sec >= self.cfg.wall_clock_timeout_sec:
            raise BudgetExceededError("wall_clock_timeout", snap)
        if self.tokens_used >= self.cfg.max_tokens:
            raise BudgetExceededError("max_tokens", snap)
        if self.usd_used >= self.cfg.max_usd:
            raise BudgetExceededError("max_usd", snap)
        if self.steps_used >= self.cfg.max_total_steps:
            raise BudgetExceededError("max_steps", snap)

    def _check_locked(self, tokens: int, usd: float, steps: int) -> None:
        snap = self.snapshot()
        if self.elapsed_sec >= self.cfg.wall_clock_timeout_sec:
            raise BudgetExceededError("wall_clock_timeout", snap)
        if self.tokens_used + self.tokens_reserved + max(0, tokens) > self.cfg.max_tokens:
            raise BudgetExceededError("max_tokens", snap)
        if self.usd_used + self.usd_reserved + max(0.0, usd) > self.cfg.max_usd + 1e-12:
            raise BudgetExceededError("max_usd", snap)
        if steps > 0 and self.steps_used + self.steps_reserved + steps > self.cfg.max_total_steps:
            raise BudgetExceededError("max_steps", snap)

    async def check_pre_call(
        self,
        estimated_tokens: int = 0,
        estimated_usd: float = 0.0,
        consume_step: bool = False,
    ) -> None:
        """Non-booking check (kept for compatibility). Prefer `reserve()` before calls."""
        async with self._lock:
            self._check_locked(estimated_tokens, estimated_usd, 1 if consume_step else 0)

    async def reserve(
        self,
        estimated_tokens: int,
        estimated_usd: float = 0.0,
        steps: int = 1,
    ) -> Reservation:
        """Atomically check caps (including in-flight reservations) and book the estimate.

        Must be called BEFORE acquiring a concurrency slot or invoking the LLM.
        Raises BudgetExceededError without booking anything if the call could overspend.
        """
        est_tokens = max(0, int(estimated_tokens))
        est_usd = max(0.0, float(estimated_usd))
        est_steps = max(0, int(steps))
        async with self._lock:
            self._check_locked(est_tokens, est_usd, est_steps)
            res = Reservation(next(self._ids), est_tokens, est_usd, est_steps)
            self._open[res.reservation_id] = res
            self.tokens_reserved += est_tokens
            self.usd_reserved += est_usd
            self.steps_reserved += est_steps
            return res

    def _unbook_locked(self, reservation: Reservation) -> None:
        if reservation.settled:
            return
        reservation.settled = True
        self._open.pop(reservation.reservation_id, None)
        self.tokens_reserved = max(0, self.tokens_reserved - reservation.tokens)
        self.usd_reserved = max(0.0, self.usd_reserved - reservation.usd)
        self.steps_reserved = max(0, self.steps_reserved - reservation.steps)

    async def reconcile(
        self,
        reservation: Reservation,
        actual_tokens: int,
        actual_usd: float,
        actual_steps: int | None = None,
    ) -> BudgetSnapshot:
        """Release the reservation and book actual usage (refunds unused reserved budget)."""
        async with self._lock:
            if reservation.settled:
                return self.snapshot()
            self._unbook_locked(reservation)
            self.tokens_used += max(0, int(actual_tokens))
            self.usd_used += max(0.0, float(actual_usd))
            self.steps_used += reservation.steps if actual_steps is None else max(0, int(actual_steps))
            return self.snapshot()

    async def release(self, reservation: Reservation) -> BudgetSnapshot:
        """Refund a reservation entirely (call failed / never executed)."""
        async with self._lock:
            self._unbook_locked(reservation)
            return self.snapshot()

    async def record_usage(
        self,
        tokens: int,
        usd: float,
        steps: int = 0,
    ) -> BudgetSnapshot:
        async with self._lock:
            self.tokens_used += max(0, tokens)
            self.usd_used += max(0.0, usd)
            self.steps_used += max(0, steps)
            return self.snapshot()

    def record_tick(self, tick: int) -> None:
        self.ticks_used = max(self.ticks_used, tick)

    @asynccontextmanager
    async def acquire_slot(self) -> AsyncIterator[None]:
        """Bound concurrent LLM / agent executions via asyncio.Semaphore."""
        async with self._semaphore:
            yield
