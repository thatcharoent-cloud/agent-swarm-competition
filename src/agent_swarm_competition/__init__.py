"""agent-swarm-competition: Evolutionary multi-agent swarm competition orchestrator (MVP v0.1)."""

from .budget import BudgetExceededError, BudgetLedger
from .constitution import ALLOWED_SKILLS, Constitution, GenomeValidationError, GenomeValidator
from .schemas import (
    Action,
    Agent,
    AgentStatus,
    BudgetSnapshot,
    DeathReason,
    EvalResult,
    Evidence,
    Genome,
    JudgeScore,
    Lineage,
    MutationDiff,
    MutationOperator,
    Observation,
    ScorePoint,
    SkillRef,
    SwarmConfig,
    SwarmRunSummary,
    TerminationReason,
)

__all__ = [
    "ALLOWED_SKILLS",
    "Action",
    "Agent",
    "AgentStatus",
    "BudgetExceededError",
    "BudgetLedger",
    "BudgetSnapshot",
    "Constitution",
    "DeathReason",
    "EvalResult",
    "Evidence",
    "Genome",
    "GenomeValidationError",
    "GenomeValidator",
    "JudgeScore",
    "Lineage",
    "MutationDiff",
    "MutationOperator",
    "Observation",
    "ScorePoint",
    "SkillRef",
    "SwarmConfig",
    "SwarmRunSummary",
    "TerminationReason",
]
__version__ = "0.1.0"
