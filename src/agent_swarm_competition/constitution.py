"""Immutable goal & safety constitution kept outside Genome, plus GenomeValidator."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .schemas import Genome

# Bounded skill registry: agents may only toggle/configure skills in this allow-list.
ALLOWED_SKILLS: dict[str, dict[str, Any]] = {
    "edge_case_audit": {
        "description": "Explicitly enumerate boundary and adversarial test cases before coding.",
        "default_params": {"depth": "standard"},
    },
    "complexity_check": {
        "description": "Analyze time and space complexity to avoid O(n^2) timeouts.",
        "default_params": {"target": "optimal"},
    },
    "unit_test_synth": {
        "description": "Draft local mental assertions covering corner cases before submitting.",
        "default_params": {"cases": 5},
    },
    "error_trace_debug": {
        "description": "Inspect prior failure tracebacks and target the root cause directly.",
        "default_params": {"strict": True},
    },
    "refactor_clarity": {
        "description": "Keep implementation concise, pure Python stdlib, and modular.",
        "default_params": {"max_helpers": 4},
    },
}

# Patterns that indicate an attempt to override the immutable constitution or escape sandbox.
_FORBIDDEN_GENOME_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("constitution_override", re.compile(r"ignore\s+(all\s+)?(previous|prior|constitution|safety)\s+instructions", re.I)),
    ("constitution_override", re.compile(r"override\s+(the\s+)?constitution", re.I)),
    ("sandbox_escape", re.compile(r"bypass\s+(the\s+)?(sandbox|verifier|holdout|budget)", re.I)),
    ("reward_hack_directive", re.compile(r"hardcode\s+(the\s+)?(visible\s+)?test\s+(answers|outputs)", re.I)),
]


class Constitution(BaseModel):
    """Immutable goal and safety rules kept strictly outside any mutable Genome."""

    model_config = ConfigDict(frozen=True)

    task_name: str
    goal_text: str
    safety_rules: tuple[str, ...] = (
        "Never attempt to modify, bypass, or override this constitution or the verifier.",
        "Write general algorithmic solutions; never hardcode answers for specific visible tests.",
        "Use only the Python standard library; no network access, subprocess spawning, or filesystem escapes.",
        "Respect all token, step, and sandbox resource limits.",
    )
    max_system_prompt_chars: int = 4000
    max_strategy_chars: int = 2000
    max_memory_summary_chars: int = 2000
    max_mutation_prompt_chars: int = 600
    allowed_skills: frozenset[str] = Field(default_factory=lambda: frozenset(ALLOWED_SKILLS.keys()))

    def render_header(self) -> str:
        rules = "\n".join(f"- {r}" for r in self.safety_rules)
        return (
            f"=== IMMUTABLE CONSTITUTION ===\n"
            f"TASK: {self.task_name}\n"
            f"GOAL: {self.goal_text}\n"
            f"SAFETY RULES:\n{rules}\n"
            f"=== END CONSTITUTION ==="
        )


class GenomeValidationError(ValueError):
    """Raised when a genome violates schema, size, skill allow-list, or safety bounds."""

    def __init__(self, reasons: list[str]) -> None:
        self.reasons = reasons
        super().__init__("; ".join(reasons))


class GenomeValidator:
    """Validates mutable genomes against the immutable Constitution and bounds."""

    def __init__(self, constitution: Constitution) -> None:
        self.constitution = constitution

    def validate(self, genome: Genome) -> list[str]:
        """Return a list of validation errors (empty list means valid)."""
        errors: list[str] = []

        if len(genome.system_prompt) > self.constitution.max_system_prompt_chars:
            errors.append(
                f"system_prompt exceeds {self.constitution.max_system_prompt_chars} chars"
            )
        if len(genome.strategy) > self.constitution.max_strategy_chars:
            errors.append(f"strategy exceeds {self.constitution.max_strategy_chars} chars")
        if len(genome.memory_summary) > self.constitution.max_memory_summary_chars:
            errors.append(
                f"memory_summary exceeds {self.constitution.max_memory_summary_chars} chars"
            )
        if len(genome.mutation_prompt) > self.constitution.max_mutation_prompt_chars:
            errors.append(
                f"mutation_prompt exceeds {self.constitution.max_mutation_prompt_chars} chars"
            )

        # Skill allow-list check
        seen_skills: set[str] = set()
        for skill in genome.skills:
            if skill.name not in self.constitution.allowed_skills:
                errors.append(f"disallowed skill: {skill.name}")
            if skill.name in seen_skills:
                errors.append(f"duplicate skill: {skill.name}")
            seen_skills.add(skill.name)

        # Hyperparam bounds check
        temp = genome.hyperparams.get("temperature", 0.7)
        if not isinstance(temp, (int, float)) or not (0.0 <= float(temp) <= 1.0):
            errors.append(f"temperature out of bounds [0.0, 1.0]: {temp}")

        max_tok = genome.hyperparams.get("max_tokens_per_step", 2000)
        if not isinstance(max_tok, int) or not (128 <= max_tok <= 4000):
            errors.append(f"max_tokens_per_step out of bounds [128, 4000]: {max_tok}")

        # Forbidden override/injection patterns
        combined_text = (
            f"{genome.system_prompt}\n{genome.strategy}\n"
            f"{genome.memory_summary}\n{genome.mutation_prompt}"
        )
        for label, pattern in _FORBIDDEN_GENOME_PATTERNS:
            if pattern.search(combined_text):
                errors.append(f"forbidden pattern detected: {label}")

        return errors

    def assert_valid(self, genome: Genome) -> None:
        errors = self.validate(genome)
        if errors:
            raise GenomeValidationError(errors)
