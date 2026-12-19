"""Controlled single-operator MutationEngine with GenomeValidator enforcement."""

from __future__ import annotations

import difflib
import json
import random
import uuid
from typing import Optional

from .constitution import ALLOWED_SKILLS, GenomeValidator
from .schemas import Genome, MutationDiff, MutationOperator, SkillRef

OPERATOR_WEIGHTS: list[tuple[MutationOperator, float]] = [
    ("prompt_tweak", 0.35),
    ("strategy_branch", 0.30),
    ("skill_toggle", 0.15),
    ("hyperparam_perturb", 0.10),
    ("memory_prune", 0.10),
]

_PROMPT_TWEAKS = [
    "Focus tightly on boundary cases (empty inputs, negative values, capacity=1, invalid arguments).",
    "Verify algorithmic complexity is optimal (O(1) / O(n log n)) before finalizing code.",
    "Write clean helper functions and validate all preconditions with explicit ValueError checks.",
    "Double-check state invariants after every mutating operation so counters never drift.",
    "Trace through adversarial edge cases step-by-step instead of assuming happy-path inputs.",
]

_STRATEGY_BRANCHES = [
    "Use an explicit doubly-linked list + hash map or OrderedDict invariant-first design.",
    "Decompose into pure deterministic helper stages (validate -> transform -> compute) with zero shortcuts.",
    "Adopt a sweep-line / greedy earliest-finish decomposition with strict half-open interval semantics.",
    "Implement a clean tokenizer + recursive-descent parser with explicit lookahead and error recovery.",
    "Prioritize holdout generalization: test mentally against randomized large inputs and error cases.",
]


def _unified_diff(before: str, after: str, field_name: str) -> str:
    diff = difflib.unified_diff(
        before.splitlines(),
        after.splitlines(),
        fromfile=f"parent.{field_name}",
        tofile=f"clone.{field_name}",
        lineterm="",
    )
    out = "\n".join(diff)
    return out if out else f"{field_name}: updated"


class MutationEngine:
    """Applies exactly ONE controlled mutation per clone and validates against Constitution."""

    def __init__(self, validator: GenomeValidator) -> None:
        self.validator = validator

    @staticmethod
    def memory_is_prunable(memory_summary: str) -> bool:
        """memory_prune is only meaningful when there is memory content to drop/condense."""
        return bool(memory_summary and memory_summary.strip())

    def choose_operator(
        self,
        rng: random.Random,
        exclude: Optional[set[MutationOperator]] = None,
    ) -> MutationOperator:
        excluded = exclude or set()
        candidates = [(op, w) for op, w in OPERATOR_WEIGHTS if op not in excluded]
        ops = [op for op, _ in candidates]
        weights = [w for _, w in candidates]
        return rng.choices(ops, weights=weights, k=1)[0]

    def _apply_operator(
        self,
        parent: Genome,
        operator: MutationOperator,
        rng: random.Random,
    ) -> tuple[Genome, str, str]:
        """Return (mutated_genome, description, patch_str)."""
        data = parent.model_dump()
        data["genome_id"] = f"gen-{uuid.uuid4().hex[:8]}"
        data["version"] = parent.version + 1
        data["parent_genome_id"] = parent.genome_id

        if operator == "prompt_tweak":
            addition = rng.choice(_PROMPT_TWEAKS)
            before = parent.system_prompt
            if addition in before:
                addition = f"Checklist: {addition}"
            after = (before.rstrip() + "\n" + addition).strip()
            # Keep safely within size cap
            if len(after) > self.validator.constitution.max_system_prompt_chars:
                after = after[-self.validator.constitution.max_system_prompt_chars :]
            data["system_prompt"] = after
            return Genome(**data), f"prompt_tweak: {addition[:60]}", _unified_diff(before, after, "system_prompt")

        if operator == "strategy_branch":
            branch = rng.choice(_STRATEGY_BRANCHES)
            before = parent.strategy
            after = branch if branch != before else f"{branch} (variant {rng.randint(1, 99)})"
            data["strategy"] = after[: self.validator.constitution.max_strategy_chars]
            return Genome(**data), f"strategy_branch: {after[:60]}", _unified_diff(before, after, "strategy")

        if operator == "skill_toggle":
            before_skills = [s.model_dump() for s in parent.skills]
            skills = [SkillRef(**s) for s in before_skills]
            allowed = sorted(self.validator.constitution.allowed_skills)
            existing_names = {s.name for s in skills}
            missing = [name for name in allowed if name not in existing_names]

            if missing and (not skills or rng.random() < 0.6):
                new_name = rng.choice(missing)
                params = dict(ALLOWED_SKILLS.get(new_name, {}).get("default_params", {}))
                skills.append(SkillRef(name=new_name, params=params, enabled=True))
                desc = f"skill_toggle: enabled {new_name}"
            elif skills:
                idx = rng.randrange(len(skills))
                skills[idx].enabled = not skills[idx].enabled
                state = "enabled" if skills[idx].enabled else "disabled"
                desc = f"skill_toggle: {state} {skills[idx].name}"
            else:
                desc = "skill_toggle: no-op"

            data["skills"] = [s.model_dump() for s in skills]
            patch = json.dumps({"before": before_skills, "after": data["skills"]}, sort_keys=True)
            return Genome(**data), desc, patch

        if operator == "hyperparam_perturb":
            before_hp = dict(parent.hyperparams)
            hp = dict(parent.hyperparams)
            if rng.random() < 0.7:
                old_t = float(hp.get("temperature", 0.7))
                delta = rng.choice([-0.2, -0.1, 0.1, 0.2])
                new_t = round(max(0.0, min(1.0, old_t + delta)), 2)
                if new_t == old_t:
                    new_t = round(max(0.0, min(1.0, old_t - delta)), 2)
                hp["temperature"] = new_t
                desc = f"hyperparam_perturb: temperature {old_t} -> {new_t}"
            else:
                old_m = int(hp.get("max_tokens_per_step", 2000))
                delta = rng.choice([-400, 400])
                new_m = max(256, min(4000, old_m + delta))
                hp["max_tokens_per_step"] = new_m
                desc = f"hyperparam_perturb: max_tokens_per_step {old_m} -> {new_m}"
            data["hyperparams"] = hp
            patch = json.dumps({"before": before_hp, "after": hp}, sort_keys=True)
            return Genome(**data), desc, patch

        if operator == "memory_prune":
            before = parent.memory_summary
            lines = [ln for ln in before.splitlines() if ln.strip()]
            if len(lines) > 1:
                drop_idx = rng.randrange(len(lines))
                kept = [ln for i, ln in enumerate(lines) if i != drop_idx]
                after = "\n".join(kept)
                desc = f"memory_prune: dropped line {drop_idx + 1}/{len(lines)}"
            else:
                after = ""
                desc = "memory_prune: cleared prior memory fixation"
            data["memory_summary"] = after
            return Genome(**data), desc, _unified_diff(before, after, "memory_summary")

        raise ValueError(f"Unsupported mutation operator: {operator}")

    def mutate(
        self,
        parent: Genome,
        rng: random.Random,
        operator: Optional[MutationOperator] = None,
    ) -> tuple[Genome, MutationDiff]:
        """Apply exactly 1 controlled mutation; validate; retry once on failure; fallback cleanly."""
        before_hash = parent.content_hash()
        unavailable: set[MutationOperator] = set()
        if not self.memory_is_prunable(parent.memory_summary):
            # Never pick or log a no-op memory_prune on empty memory.
            unavailable.add("memory_prune")
        if operator is None or operator in unavailable:
            chosen = self.choose_operator(rng, exclude=unavailable)
        else:
            chosen = operator

        tried: set[MutationOperator] = set()
        for attempt in range(2):
            op = chosen if attempt == 0 else self.choose_operator(rng, exclude=tried | unavailable)
            tried.add(op)
            try:
                candidate, desc, patch = self._apply_operator(parent, op, rng)
                if not self.validator.validate(candidate):
                    return candidate, MutationDiff(
                        operator=op,
                        description=desc,
                        before_hash=before_hash,
                        after_hash=candidate.content_hash(),
                        patch=patch,
                    )
            except Exception:
                continue

        # Safe fallback: unmutated copy with new genome_id, logged transparently
        fallback = parent.model_copy(
            update={
                "genome_id": f"gen-{uuid.uuid4().hex[:8]}",
                "version": parent.version + 1,
                "parent_genome_id": parent.genome_id,
            }
        )
        return fallback, MutationDiff(
            operator=chosen,
            description="fallback_unmutated_copy_after_validation_failure",
            before_hash=before_hash,
            after_hash=fallback.content_hash(),
            patch="no-op fallback",
        )
