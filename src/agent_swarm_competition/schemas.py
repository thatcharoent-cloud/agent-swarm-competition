"""Typed Pydantic v2 schemas for agent-swarm-competition."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

MutationOperator = Literal[
    "prompt_tweak",
    "strategy_branch",
    "skill_toggle",
    "hyperparam_perturb",
    "memory_prune",
    "crossover",
    "self_improve",
]

DeathReason = Literal[
    "stagnation",
    "stall_timeout",
    "error_limit",
    "violation",
    "budget",
    "run_end",
    "replaced",
    "max_steps_exceeded",
]

AgentStatus = Literal["alive", "dead", "winner"]

TerminationReason = Literal[
    "winner_verified",
    "budget_exhausted",
    "max_ticks_reached",
    "wall_clock_timeout",
    "population_extinct",
]


class SkillRef(BaseModel):
    """Reference to an allow-listed skill that an agent genome may toggle."""

    name: str
    params: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class Genome(BaseModel):
    """Mutable, inheritable agent specification.

    The immutable goal and safety constitution are intentionally kept OUTSIDE
    Genome so neither self-improvement nor mutation can alter them.
    """

    genome_id: str
    version: int = 1
    system_prompt: str = Field(..., min_length=1, max_length=4000)
    strategy: str = Field(..., min_length=1, max_length=2000)
    skills: list[SkillRef] = Field(default_factory=list)
    memory_summary: str = Field(default="", max_length=2000)
    mutation_prompt: str = Field(default="", max_length=600)
    hyperparams: dict[str, Any] = Field(
        default_factory=lambda: {"temperature": 0.7, "max_tokens_per_step": 2000}
    )
    parent_genome_id: Optional[str] = None

    def content_hash(self) -> str:
        payload = self.model_dump(exclude={"genome_id", "version", "parent_genome_id"})
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


class MutationDiff(BaseModel):
    """Structured record of a single controlled mutation applied to a clone."""

    operator: MutationOperator
    description: str
    before_hash: str
    after_hash: str
    patch: str
    secondary_parent_id: Optional[str] = None


class Lineage(BaseModel):
    """Full evolutionary lineage metadata for an agent."""

    agent_id: str
    parent_id: Optional[str] = None
    root_id: str
    generation: int = 0
    island_id: int = 0
    mutation_diff: Optional[MutationDiff] = None
    birth_tick: int = 0
    death_tick: Optional[int] = None
    death_reason: Optional[DeathReason] = None


class ScorePoint(BaseModel):
    """A single time-stamped score measurement for an agent."""

    tick: int
    step: int
    score: float = Field(..., ge=0.0, le=1.0)
    best_so_far: float = Field(..., ge=0.0, le=1.0)
    source: Literal["verifier", "judge", "hybrid"]
    evidence_hash: str


class EvalResult(BaseModel):
    """Result of evaluating an agent's current artifact via verifier or holdout."""

    score: float = Field(..., ge=0.0, le=1.0)
    solved: bool = False
    passed_tests: int = 0
    total_tests: int = 0
    evidence: str = ""
    evidence_hash: str = ""
    violations: list[str] = Field(default_factory=list)
    is_holdout: bool = False
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator("evidence_hash", mode="before")
    @classmethod
    def _default_evidence_hash(cls, v: str, info: Any) -> str:
        if v:
            return v
        ev = info.data.get("evidence", "")
        return hashlib.sha256(ev.encode("utf-8")).hexdigest()[:16]


class Evidence(BaseModel):
    """Sanitized, identity-free evidence bundle handed to the blind Judge."""

    task_goal: str
    artifact_code: str = ""
    stdout: str = ""
    stderr: str = ""
    passed_tests: int = 0
    total_tests: int = 0
    exit_code: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class JudgeScore(BaseModel):
    """Output of the blind rubric judge."""

    score: float = Field(..., ge=0.0, le=1.0)
    progress_evidence: str = ""
    flags: list[str] = Field(default_factory=list)


class Action(BaseModel):
    """Action returned by an agent during a tick."""

    code: Optional[str] = None
    rationale: str = ""
    is_noop: bool = False
    raw_output: str = ""
    tokens_used: int = 0
    usd_cost: float = 0.0
    error: Optional[str] = None


class Observation(BaseModel):
    """Environment feedback after stepping an agent with an action."""

    success: bool
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    artifact_path: Optional[str] = None
    error: Optional[str] = None
    is_noop: bool = False


class Agent(BaseModel):
    """A living or historical competing agent in the swarm."""

    agent_id: str
    genome: Genome
    lineage: Lineage
    status: AgentStatus = "alive"
    steps: int = 0
    tokens_used: int = 0
    usd_used: float = 0.0
    score_history: list[ScorePoint] = Field(default_factory=list)
    best_score: float = 0.0
    baseline_score: float = 0.0
    stagnation_windows: int = 0
    consecutive_errors: int = 0
    consecutive_noops: int = 0
    violation: bool = False
    violation_reasons: list[str] = Field(default_factory=list)
    workspace_path: str = ""
    artifacts: list[str] = Field(default_factory=list)
    last_observation: str = ""
    holdout_score: Optional[float] = None
    holdout_passed: bool = False
    previous_genome: Optional[Genome] = None
    previous_genome_score: Optional[float] = None

    def best_at_step(self, target_step: int) -> float:
        """Return monotone best_so_far at or before agent-local step target_step."""
        if target_step <= 0:
            return self.baseline_score
        best = self.baseline_score
        for pt in self.score_history:
            if pt.step <= target_step:
                best = max(best, pt.best_so_far)
        return best


class SwarmConfig(BaseModel):
    """All caps and evolutionary parameters live in one validated config."""

    model_config = ConfigDict(extra="forbid")

    # Population
    initial_population: int = Field(default=4, ge=1, le=64)
    max_population: int = Field(default=8, ge=1, le=128)
    min_population: int = Field(default=2, ge=1, le=64)
    max_concurrency: int = Field(default=4, ge=1, le=64)

    # Tick & step limits
    max_ticks: int = Field(default=20, ge=1, le=500)
    max_steps_per_agent: int = Field(default=30, ge=1, le=500)
    max_total_steps: int = Field(default=200, ge=1, le=10000)

    # Budget caps
    max_tokens: int = Field(default=200_000, ge=1)
    max_usd: float = Field(default=5.00, gt=0.0)
    max_tokens_per_call: int = Field(default=4000, ge=64, le=32000)
    wall_clock_timeout_sec: float = Field(default=1800.0, gt=0.0)

    # Progress-rate killing rule (spec 3.3)
    progress_window: int = Field(default=4, ge=1)  # W
    min_improvement: float = Field(default=0.02, ge=0.0)  # epsilon
    newborn_grace: int = Field(default=4, ge=0)  # G
    stagnation_patience: int = Field(default=2, ge=1)  # P
    budget_tighten_ratio: float = Field(default=0.80, gt=0.0, le=1.0)
    stall_timeout: int = Field(default=3, ge=1)  # S consecutive no-ops
    error_limit: int = Field(default=3, ge=1)  # E consecutive errors

    # Cloning & diversity (spec 3.4)
    max_clones_per_tick: int = Field(default=2, ge=0)
    max_clones_per_parent_per_tick: int = Field(default=1, ge=1)
    max_lineage_share: float = Field(default=0.40, gt=0.0, le=1.0)
    softmax_temperature: float = Field(default=0.5, gt=0.0)
    novelty_k: int = Field(default=3, ge=1)
    self_improve_interval: int = Field(default=3, ge=1)  # K_si

    # v0.2 Evolution & Diversity (Milestone 3)
    num_islands: int = Field(default=2, ge=1, le=16)
    migration_interval: int = Field(default=5, ge=0)  # ticks between ring migrations (0=off)
    crossover_prob: float = Field(default=0.20, ge=0.0, le=1.0)
    diversity_floor: float = Field(default=0.15, ge=0.0, le=1.0)
    enable_evolvable_mutation_prompt: bool = False

    # v0.2 Bounded Self-Modifying Skills & Rollback (Milestone 4)
    enable_skill_self_mod: bool = False
    rollback_tolerance: float = Field(default=0.10, ge=0.0, le=1.0)

    # Sandbox
    sandbox_timeout_sec: float = Field(default=10.0, gt=0.1)

    # Reproducibility
    seed: int = 42

    @field_validator("min_population")
    @classmethod
    def _validate_min_pop(cls, v: int, info: Any) -> int:
        max_pop = info.data.get("max_population")
        if max_pop is not None and v > max_pop:
            raise ValueError("min_population cannot exceed max_population")
        return v


class BudgetSnapshot(BaseModel):
    """Point-in-time global budget consumption."""

    tokens_used: int = 0
    max_tokens: int = 0
    usd_used: float = 0.0
    max_usd: float = 0.0
    ticks_used: int = 0
    max_ticks: int = 0
    steps_used: int = 0
    max_steps: int = 0
    elapsed_sec: float = 0.0
    wall_clock_timeout_sec: float = 0.0
    utilization_ratio: float = 0.0


class SwarmRunSummary(BaseModel):
    """Final structured summary of a completed swarm competition run."""

    run_id: str
    task_name: str
    termination_reason: TerminationReason
    ticks_completed: int
    total_agents_created: int
    alive_at_end: int
    dead_at_end: int
    winner_id: Optional[str] = None
    best_agent_id: str
    best_visible_score: float
    best_holdout_score: Optional[float] = None
    holdout_verified: bool = False
    reward_hacking_caught: int = 0
    total_kills: int = 0
    total_clones: int = 0
    budget: BudgetSnapshot
    artifacts_dir: str = ""
    sqlite_path: str = ""
    jsonl_path: str = ""
    mermaid_path: str = ""
