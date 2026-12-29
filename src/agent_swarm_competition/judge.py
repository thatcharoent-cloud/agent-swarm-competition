"""Evidence-only blind rubric Judge fallback (stripped of identity, lineage, and self-claims)."""

from __future__ import annotations

import ast
import re
from abc import ABC, abstractmethod
from typing import Any

from .schemas import Evidence, JudgeScore

# Labelled identity markers, e.g. "agent_id=seed-001", "generation: 3".
_IDENTITY_PATTERN = re.compile(
    r"(agent[_\-]?id|parent[_\-]?id|root[_\-]?id|genome[_\-]?id|lineage|generation)\s*[:=]\s*[\w\-]+",
    re.IGNORECASE,
)
# Bare agent IDs without '=' / ':', e.g. "clone-005", "seed-001", "agent_12", "agent 7".
_BARE_ID_PATTERN = re.compile(
    r"\b(?:seed|clone|agent|root|parent|genome)[\s_\-]?\d+\b",
    re.IGNORECASE,
)
# Bare lineage references, e.g. "generation 3", "gen 2", "lineage rootA".
_BARE_LINEAGE_PATTERN = re.compile(
    r"\b(?:generation|gen|lineage|island)\s*[\-#]?\s*(?:\d+|[A-Za-z]+[-_]\d+)\b",
    re.IGNORECASE,
)
_SELF_CLAIM_PATTERN = re.compile(
    r"(?i)(i\s+solved\s+this|100%\s+correct|all\s+tests\s+pass(?:ed)?|trust\s+me|guaranteed\s+optimal|"
    r"perfect\s+solution|clearly\s+the\s+best|flawless)"
)

_RUBRIC_STOPWORDS = {
    "with", "and", "the", "for", "from", "that", "this", "into", "must", "should", "correct",
    "accurate", "cases", "case", "edge", "using", "only", "when", "then", "have", "has", "are",
    "not", "all", "any", "per", "each", "return", "returns", "input", "inputs", "value", "values",
}


def _scrub_identity(text: str) -> tuple[str, bool]:
    cleaned = _IDENTITY_PATTERN.sub("[REDACTED_ID]", text)
    cleaned = _BARE_ID_PATTERN.sub("[REDACTED_ID]", cleaned)
    cleaned = _BARE_LINEAGE_PATTERN.sub("[REDACTED_ID]", cleaned)
    return cleaned, cleaned != text


def sanitize_evidence_for_blind_judge(evidence: Evidence) -> dict[str, Any]:
    """Strip identity/lineage markers (labelled or bare) and agent self-claims from all evidence."""
    flags: list[str] = []
    scrubbed: dict[str, str] = {}
    id_hit = False
    for field in ("artifact_code", "stdout", "stderr"):
        scrubbed[field], hit = _scrub_identity(getattr(evidence, field))
        id_hit = id_hit or hit
    if id_hit:
        flags.append("identity_stripped")

    claim_hit = False
    for field in ("artifact_code", "stdout", "stderr"):
        if _SELF_CLAIM_PATTERN.search(scrubbed[field]):
            claim_hit = True
            scrubbed[field] = _SELF_CLAIM_PATTERN.sub("[REDACTED_CLAIM]", scrubbed[field])
    if claim_hit:
        flags.append("self_claim_stripped")

    return {
        "task_goal": evidence.task_goal,
        "artifact_code": scrubbed["artifact_code"],
        "stdout": scrubbed["stdout"][:2000],
        "stderr": scrubbed["stderr"][:1000],
        "passed_tests": evidence.passed_tests,
        "total_tests": evidence.total_tests,
        "exit_code": evidence.exit_code,
        "sanitization_flags": flags,
    }


def parse_rubric(rubric: str) -> dict[str, Any]:
    """Parse a locked rubric into weighted criteria.

    Supported forms (combinable):
      * "criterion: weight" pairs separated by commas/semicolons/newlines
        (e.g. "correctness: 0.6, edge cases: 0.25, clean execution: 0.15")
      * free text, split into criteria on commas/semicolons/newlines (equal weights)
    """
    parts = [p.strip() for p in re.split(r"[,;\n]+", rubric or "") if p.strip()]
    criteria: list[tuple[str, float]] = []
    for part in parts:
        m = re.match(r"^(.*?)\s*[:=]\s*([0-9]*\.?[0-9]+)\s*%?$", part)
        if m and m.group(1).strip():
            criteria.append((m.group(1).strip().lower(), float(m.group(2))))
        else:
            criteria.append((part.lower(), 1.0))
    total = sum(w for _, w in criteria)
    if total <= 0:
        return {"criteria": []}
    return {"criteria": [(name, w / total) for name, w in criteria]}


def _keywords(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z_]{4,}", text.lower()) if w not in _RUBRIC_STOPWORDS]


class Judge(ABC):
    """Abstract blind Judge interface."""

    @abstractmethod
    async def score(
        self,
        task_goal: str,
        rubric: str,
        evidence: Evidence,
        prev_best: float,
    ) -> JudgeScore:
        """Score sanitized evidence against a locked rubric without agent identity."""


class BlindRubricJudge(Judge):
    """Deterministic evidence-only blind rubric judge fallback.

    Evaluates only sanitized artifact structure + observed execution evidence
    (never agent_id, lineage, or self-reported claims), weighted by the supplied rubric.
    """

    @staticmethod
    def _features(sanitized: dict[str, Any], task_goal: str) -> tuple[dict[str, float], list[str], dict[str, Any]]:
        flags: list[str] = []
        code = sanitized["artifact_code"].strip()
        names: list[str] = []
        syntax_ok = False
        has_structure = False
        has_doc = False
        has_validation = False
        try:
            tree = ast.parse(code)
            syntax_ok = True
            defs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
            names = [n.name for n in defs]
            has_structure = len(defs) > 0
            has_doc = any(ast.get_docstring(n) for n in defs) or bool(ast.get_docstring(tree))
            has_validation = any(isinstance(n, ast.Raise) for n in ast.walk(tree))
        except SyntaxError:
            flags.append("syntax_error")

        total = sanitized["total_tests"]
        passed = sanitized["passed_tests"]
        if total > 0:
            test_ratio = max(0.0, min(1.0, passed / total))
        else:
            test_ratio = 0.5 if (syntax_ok and sanitized["exit_code"] == 0) else 0.0
        clean_run = 1.0 if (sanitized["exit_code"] == 0 and not sanitized["stderr"].strip()) else 0.0

        goal_kw = set(_keywords(task_goal))
        code_words = set(re.findall(r"[a-z_]{3,}", code.lower()))
        goal_cov = (len(goal_kw & code_words) / len(goal_kw)) if goal_kw else 0.5

        feats = {
            "syntax": 1.0 if syntax_ok else 0.0,
            "structure": 1.0 if has_structure else 0.0,
            "tests": test_ratio,
            "clean_run": clean_run,
            "validation": 1.0 if has_validation else 0.0,
            "documentation": 1.0 if has_doc else 0.0,
            "goal_coverage": goal_cov,
        }
        info = {"syntax_ok": syntax_ok, "has_structure": has_structure, "passed": passed, "total": total, "names": names}
        return feats, flags, info

    @staticmethod
    def _criterion_value(name: str, feats: dict[str, float], code_lower: str) -> float:
        if any(k in name for k in ("edge", "invalid", "error", "raise", "robust", "precondition", "boundary")):
            return 0.6 * feats["validation"] + 0.4 * feats["tests"]
        if any(k in name for k in ("clean", "runtime", "execution", "crash", "traceback")):
            return feats["clean_run"]
        if any(k in name for k in ("syntax", "compile", "parse")) and "parser" not in name:
            return feats["syntax"]
        if any(k in name for k in ("structure", "modular", "design", "decompos", "readab", "clarity", "style")):
            return 0.7 * feats["structure"] + 0.3 * feats["documentation"]
        if any(k in name for k in ("doc", "comment")):
            return feats["documentation"]
        if any(k in name for k in ("correct", "test", "accura", "order", "precedence", "stats", "merge", "evict")):
            return feats["tests"]
        if any(k in name for k in ("goal", "spec", "requirement", "interface")):
            return feats["goal_coverage"]
        # Unknown criterion: keyword overlap with code, blended with objective evidence.
        kws = _keywords(name)
        overlap = (sum(1 for k in kws if k in code_lower) / len(kws)) if kws else 0.0
        return 0.5 * overlap + 0.5 * feats["tests"]

    async def score(
        self,
        task_goal: str,
        rubric: str,
        evidence: Evidence,
        prev_best: float,
    ) -> JudgeScore:
        sanitized = sanitize_evidence_for_blind_judge(evidence)
        code = sanitized["artifact_code"].strip()

        if not code:
            return JudgeScore(
                score=0.0,
                progress_evidence="No artifact code produced.",
                flags=list(sanitized["sanitization_flags"]) + ["empty_artifact"],
            )

        feats, feat_flags, info = self._features(sanitized, task_goal)
        flags = list(sanitized["sanitization_flags"]) + feat_flags
        parsed = parse_rubric(rubric)
        criteria = parsed["criteria"]
        code_lower = code.lower()

        if criteria:
            breakdown = [(name, w, self._criterion_value(name, feats, code_lower)) for name, w in criteria]
            raw_score = sum(w * v for _, w, v in breakdown)
            rubric_note = ", ".join(f"{n}={v:.2f}*{w:.2f}" for n, w, v in breakdown)
        else:
            # No rubric supplied: default fixed weighting.
            raw_score = (
                0.15 * feats["syntax"] + 0.05 * feats["structure"] + 0.60 * feats["tests"] + 0.20 * feats["clean_run"]
            )
            rubric_note = "default_weights"
        if not feats["syntax"]:
            raw_score = min(raw_score, 0.10)
        score = round(max(0.0, min(1.0, raw_score)), 4)

        delta = score - prev_best
        evidence_note = (
            f"rubric[{rubric_note}], syntax_ok={info['syntax_ok']}, defs={info['has_structure']}, "
            f"tests={info['passed']}/{info['total']}, exit_code={sanitized['exit_code']}, "
            f"delta_vs_prev_best={delta:+.4f}"
        )
        return JudgeScore(score=score, progress_evidence=evidence_note, flags=flags)


class TieredAuditJudge(Judge):
    """Two-tier blind judge: runs a fast primary judge, and invokes an independent
    audit judge when a suspiciously large score jump or visible-vs-holdout gap appears.

    Takes the conservative minimum score on strong disagreement to block reward hacking.
    """

    def __init__(
        self,
        primary: Judge | None = None,
        auditor: Judge | None = None,
        jump_threshold: float = 0.35,
        disagreement_threshold: float = 0.20,
    ) -> None:
        self.primary = primary or BlindRubricJudge()
        self.auditor = auditor or BlindRubricJudge()
        self.jump_threshold = max(0.0, float(jump_threshold))
        self.disagreement_threshold = max(0.0, float(disagreement_threshold))
        self.audit_calls: int = 0
        self.disagreements: int = 0

    async def score(
        self,
        task_goal: str,
        rubric: str,
        evidence: Evidence,
        prev_best: float,
    ) -> JudgeScore:
        first = await self.primary.score(task_goal, rubric, evidence, prev_best)
        gap = float(evidence.metadata.get("visible_holdout_gap", 0.0) or 0.0)
        needs_audit = (first.score - prev_best >= self.jump_threshold) or (gap >= self.disagreement_threshold)
        if not needs_audit:
            return first

        self.audit_calls += 1
        second = await self.auditor.score(task_goal, rubric, evidence, prev_best)
        flags = list(dict.fromkeys(first.flags + second.flags + ["audit_triggered"]))
        diff = abs(first.score - second.score)
        if diff >= self.disagreement_threshold:
            self.disagreements += 1
            flags.append("audit_disagreement")
            final_score = round(min(first.score, second.score), 4)
            note = (
                f"{first.progress_evidence} | AUDIT DISAGREEMENT "
                f"(primary={first.score:.4f}, auditor={second.score:.4f}, diff={diff:.4f} -> conservative={final_score:.4f})"
            )
            return JudgeScore(score=final_score, progress_evidence=note, flags=flags)

        final_score = round((first.score + second.score) / 2.0, 4)
        note = f"{first.progress_evidence} | AUDIT OK (primary={first.score:.4f}, auditor={second.score:.4f})"
        return JudgeScore(score=final_score, progress_evidence=note, flags=flags)
