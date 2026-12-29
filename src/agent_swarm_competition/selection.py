"""Progress-rate killing, novelty scoring, softmax parent selection, and lineage caps."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

from .schemas import Agent, DeathReason, SwarmConfig


@dataclass(frozen=True)
class CloneSpec:
    """Instruction to clone a selected parent into a free population slot."""

    parent: Agent
    from_archive: bool = False
    forced_operator: Optional[str] = None
    secondary_parent: Optional[Agent] = None
    target_island: Optional[int] = None


def compute_diversity(
    agents: list[Agent],
    signatures: dict[str, list[float]],
    k: int = 3,
) -> float:
    """Mean normalized novelty across alive agents (1.0 for <=1 agent)."""
    if len(agents) <= 1:
        return 1.0
    nov = novelty_scores(agents, signatures, k=k)
    return sum(nov.values()) / len(nov) if nov else 0.0


def select_migrants(
    alive: list[Agent],
    num_islands: int,
) -> list[tuple[Agent, int, int]]:
    """Ring migration: pick the top-scoring non-violating agent per island to migrate
    to ``(island_id + 1) % num_islands``. Returns ``[(agent, from_island, to_island)]``.
    """
    if num_islands <= 1:
        return []
    by_island: dict[int, list[Agent]] = {}
    for ag in alive:
        if ag.status == "alive" and not ag.violation:
            by_island.setdefault(ag.lineage.island_id % num_islands, []).append(ag)
    migrants: list[tuple[Agent, int, int]] = []
    for island_id in sorted(by_island.keys()):
        cohort = by_island[island_id]
        # Keep at least 1 agent on an island so migration never empties it.
        if len(cohort) < 2:
            continue
        best = max(cohort, key=lambda a: (a.best_score, -a.steps))
        to_island = (island_id + 1) % num_islands
        migrants.append((best, island_id, to_island))
    return migrants


def progress_rate(agent: Agent, window: int) -> float:
    """Compute progress rate r(a, t) = (best_score(a, t) - best_score(a, t - W)) / W."""
    t = agent.steps
    if t <= 0 or window <= 0:
        return 0.0
    prev_step = max(0, t - window)
    delta = agent.best_at_step(t) - agent.best_at_step(prev_step)
    return delta / float(window)


def _euclidean(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(n)))


def novelty_scores(
    agents: list[Agent],
    signatures: dict[str, list[float]],
    k: int = 3,
) -> dict[str, float]:
    """Mean Euclidean distance to k nearest neighbors in behavior space, normalized to [0, 1]."""
    if len(agents) <= 1:
        return {a.agent_id: 1.0 for a in agents}

    raw: dict[str, float] = {}
    for a in agents:
        sig_a = signatures.get(a.agent_id, [a.best_score])
        dists = sorted(
            _euclidean(sig_a, signatures.get(b.agent_id, [b.best_score]))
            for b in agents
            if b.agent_id != a.agent_id
        )
        neighbors = dists[: max(1, min(k, len(dists)))]
        raw[a.agent_id] = sum(neighbors) / len(neighbors) if neighbors else 0.0

    max_d = max(raw.values()) if raw else 0.0
    if max_d <= 1e-12:
        return {a.agent_id: 0.5 for a in agents}
    return {aid: val / max_d for aid, val in raw.items()}


def _min_max_norm(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    lo = min(values.values())
    hi = max(values.values())
    if hi - lo <= 1e-12:
        return {k: 0.5 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


def _softmax(weights: list[float], temperature: float) -> list[float]:
    if not weights:
        return []
    t = max(1e-6, temperature)
    scaled = [w / t for w in weights]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    total = sum(exps)
    if total <= 0.0:
        return [1.0 / len(weights)] * len(weights)
    return [e / total for e in exps]


class SelectionPolicy:
    """Implements spec 3.3 (progress-rate killing) and spec 3.4 (softmax cloning + lineage caps)."""

    def evaluate_kill_reason(
        self,
        agent: Agent,
        cfg: SwarmConfig,
        budget_utilization: float = 0.0,
    ) -> Optional[DeathReason]:
        """Evaluate whether a single alive agent should be marked for death this tick.

        Mutates agent.stagnation_windows when a window boundary is reached.
        Never kills a verified-solved winner.
        """
        if agent.status != "alive" or agent.holdout_passed:
            return None

        # Immediate hard kills (apply even during newborn grace)
        if agent.violation:
            return "violation"
        if agent.consecutive_errors >= cfg.error_limit:
            return "error_limit"
        if agent.consecutive_noops >= cfg.stall_timeout:
            return "stall_timeout"

        # Newborn grace protection for stagnation
        age = agent.steps
        if age < cfg.newborn_grace:
            return None

        # Only evaluate stagnation windows at multiples of W (or when age >= W)
        w = cfg.progress_window
        if age < w or (age % w != 0):
            return None

        delta = agent.best_at_step(age) - agent.best_at_step(age - w)
        if delta < cfg.min_improvement:
            agent.stagnation_windows += 1
        else:
            agent.stagnation_windows = 0

        effective_patience = (
            1 if budget_utilization > cfg.budget_tighten_ratio else cfg.stagnation_patience
        )
        if agent.stagnation_windows >= effective_patience:
            return "stagnation"
        return None

    def kill_candidates(
        self,
        agents: list[Agent],
        tick: int,
        cfg: SwarmConfig,
        budget_utilization: float = 0.0,
    ) -> list[tuple[Agent, DeathReason]]:
        """Select agents to kill while preserving population floor N_min."""
        alive = [a for a in agents if a.status == "alive"]
        flagged: list[tuple[Agent, DeathReason]] = []
        for agent in alive:
            reason = self.evaluate_kill_reason(agent, cfg, budget_utilization=budget_utilization)
            if reason is not None:
                flagged.append((agent, reason))

        if not flagged:
            return []

        # Sort ascending by (progress_rate, best_score) so worst performers die first.
        # Policy violations are prioritized ahead of stagnation if floor constrains kills.
        def _sort_key(item: tuple[Agent, DeathReason]) -> tuple[int, float, float]:
            ag, rsn = item
            priority = 0 if rsn == "violation" else 1
            return (priority, progress_rate(ag, cfg.progress_window), ag.best_score)

        flagged.sort(key=_sort_key)

        # Safety/policy violations are exempt from the N_min survival floor: violators
        # are ALWAYS removed, even if the alive count drops below N_min.
        violations = [item for item in flagged if item[1] == "violation"]
        others = [item for item in flagged if item[1] != "violation"]

        remaining_alive = len(alive) - len(violations)
        budget_kills = max(0, remaining_alive - cfg.min_population)
        return violations + others[:budget_kills]

    def clone_plan(
        self,
        alive: list[Agent],
        archive: list[Agent],
        signatures: dict[str, list[float]],
        free_slots: int,
        cfg: SwarmConfig,
        rng: random.Random,
    ) -> list[CloneSpec]:
        """Choose parents for free slots via softmax(0.5*r + 0.3*best + 0.2*novelty)
        with 40% lineage cap, archive fallback, <=2 clones/tick, and <=1 clone/parent/tick.
        """
        n_to_clone = min(max(0, free_slots), cfg.max_clones_per_tick)
        if n_to_clone == 0:
            return []

        max_per_lineage = max(1, int(math.floor(cfg.max_lineage_share * cfg.max_population)))
        lineage_counts: dict[str, int] = {}
        for a in alive:
            lineage_counts[a.lineage.root_id] = lineage_counts.get(a.lineage.root_id, 0) + 1

        # Lower quartile threshold among alive agents
        alive_scores = sorted(a.best_score for a in alive)
        q1 = alive_scores[len(alive_scores) // 4] if alive_scores else 0.0

        def _is_eligible_alive(a: Agent) -> bool:
            if a.status != "alive" or a.violation:
                return False
            if a.steps < cfg.newborn_grace:
                return False
            if progress_rate(a, cfg.progress_window) < 0.0:
                return False
            if a.best_score < q1:
                return False
            return True

        pool_alive = [a for a in alive if _is_eligible_alive(a)]
        # Also allow alive non-violating agents past grace if quartile filter was too strict
        if not pool_alive:
            pool_alive = [
                a for a in alive if a.status == "alive" and not a.violation and a.steps >= cfg.newborn_grace
            ]

        # The archive fallback pool only contains NON-alive (dead) agents that did not violate
        # policy, so "from_archive" is only true when sampling really fell back to the archive.
        alive_ids = {a.agent_id for a in alive}
        pool_archive = [
            a
            for a in archive
            if not a.violation and a.status != "alive" and a.agent_id not in alive_ids
        ]

        all_for_novelty = list({a.agent_id: a for a in (alive + pool_archive)}.values())
        nov_map = novelty_scores(all_for_novelty, signatures, k=cfg.novelty_k)

        # Check population diversity floor: if mean novelty among alive is below floor,
        # bias toward exploration (strategy_branch / adaptive mutation weights).
        alive_nov = [nov_map.get(a.agent_id, 0.5) for a in alive]
        low_diversity = bool(alive_nov) and (sum(alive_nov) / len(alive_nov) < cfg.diversity_floor)

        # Island balance: target the least-populated island for each new clone.
        island_counts: dict[int, int] = {i: 0 for i in range(cfg.num_islands)}
        for a in alive:
            isl = a.lineage.island_id % cfg.num_islands
            island_counts[isl] = island_counts.get(isl, 0) + 1

        chosen_specs: list[CloneSpec] = []
        used_parent_counts: dict[str, int] = {}

        for _ in range(n_to_clone):
            target_island = min(island_counts.keys(), key=lambda i: (island_counts[i], i)) if cfg.num_islands > 1 else 0

            # Filter alive pool by per-parent-per-tick cap and 40% lineage cap
            base_candidates = [
                a
                for a in pool_alive
                if used_parent_counts.get(a.agent_id, 0) < cfg.max_clones_per_parent_per_tick
                and lineage_counts.get(a.lineage.root_id, 0) < max_per_lineage
            ]
            # Prefer parents from the target island (niche isolation) when available.
            island_candidates = [a for a in base_candidates if (a.lineage.island_id % cfg.num_islands) == target_island]
            candidates = island_candidates if island_candidates else base_candidates
            from_archive = False

            # Archive fallback when active parents are capped or exhausted
            if not candidates:
                candidates = [
                    a
                    for a in pool_archive
                    if used_parent_counts.get(a.agent_id, 0) < cfg.max_clones_per_parent_per_tick
                    and lineage_counts.get(a.lineage.root_id, 0) < max_per_lineage
                ]
                from_archive = bool(candidates)

            # Last resort if all lineages are at cap: pick from archive or alive respecting parent/tick cap
            if not candidates:
                fallback = pool_archive if pool_archive else [a for a in alive if not a.violation]
                candidates = [
                    a
                    for a in fallback
                    if used_parent_counts.get(a.agent_id, 0) < cfg.max_clones_per_parent_per_tick
                ]
                from_archive = bool(pool_archive and candidates and candidates[0] in pool_archive)

            if not candidates:
                break

            r_raw = {a.agent_id: progress_rate(a, cfg.progress_window) for a in candidates}
            r_norm = _min_max_norm(r_raw)

            fitness = [
                0.5 * r_norm[a.agent_id]
                + 0.3 * a.best_score
                + 0.2 * nov_map.get(a.agent_id, 0.5)
                for a in candidates
            ]
            probs = _softmax(fitness, cfg.softmax_temperature)
            picked = rng.choices(candidates, weights=probs, k=1)[0]

            # Optional crossover: pair with a distinct non-violating parent when enabled.
            secondary: Optional[Agent] = None
            mate_pool = [a for a in (alive + pool_archive) if not a.violation and a.agent_id != picked.agent_id]
            if mate_pool and cfg.crossover_prob > 0.0 and rng.random() < cfg.crossover_prob:
                secondary = rng.choice(mate_pool)

            used_parent_counts[picked.agent_id] = used_parent_counts.get(picked.agent_id, 0) + 1
            lineage_counts[picked.lineage.root_id] = (
                lineage_counts.get(picked.lineage.root_id, 0) + 1
            )
            island_counts[target_island] = island_counts.get(target_island, 0) + 1
            forced_op = "crossover" if secondary is not None else ("strategy_branch" if low_diversity else None)
            chosen_specs.append(
                CloneSpec(
                    parent=picked,
                    # Authoritative: archive origin depends on the picked parent, not the pool flag.
                    from_archive=picked.agent_id not in alive_ids and picked.status != "alive",
                    forced_operator=forced_op,
                    secondary_parent=secondary,
                    target_island=target_island,
                )
            )

        return chosen_specs
