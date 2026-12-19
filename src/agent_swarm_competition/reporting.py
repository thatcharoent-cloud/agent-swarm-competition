"""Static Mermaid lineage tree and Markdown report generator."""

from __future__ import annotations

from pathlib import Path

from .schemas import Agent, SwarmRunSummary


def _safe_id(agent_id: str) -> str:
    return agent_id.replace("-", "_").replace(".", "_")


def build_mermaid_diagram(agents: list[Agent]) -> str:
    """Build a static Mermaid graph TD lineage diagram showing roots, clones, mutations, scores, and deaths."""
    lines = ["graph TD"]
    ordered = sorted(agents, key=lambda a: (a.lineage.generation, a.lineage.birth_tick, a.agent_id))

    for a in ordered:
        nid = _safe_id(a.agent_id)
        lin = a.lineage
        status_tag = a.status.upper()
        if a.status == "dead" and lin.death_reason:
            status_tag = f"DEAD:{lin.death_reason}@t{lin.death_tick}"
        elif a.status == "winner":
            status_tag = "WINNER"

        holdout_str = f" | holdout={a.holdout_score:.2f}" if a.holdout_score is not None else ""
        label = (
            f"{a.agent_id}<br/>"
            f"gen={lin.generation} t={lin.birth_tick} | best={a.best_score:.2f}{holdout_str}<br/>"
            f"{status_tag}"
        )
        lines.append(f'    {nid}["{label}"]')

        if a.status == "winner":
            lines.append(f"    style {nid} fill:#d4edda,stroke:#155724,stroke-width:2px")
        elif a.status == "dead":
            lines.append(f"    style {nid} fill:#f8d7da,stroke:#721c24,stroke-dasharray: 4 2")
        else:
            lines.append(f"    style {nid} fill:#d1ecf1,stroke:#0c5460")

    for a in ordered:
        if a.lineage.parent_id:
            pid = _safe_id(a.lineage.parent_id)
            cid = _safe_id(a.agent_id)
            op = a.lineage.mutation_diff.operator if a.lineage.mutation_diff else "clone"
            lines.append(f"    {pid} -->|{op}| {cid}")

    return "\n".join(lines) + "\n"


def write_lineage_report(
    run_dir: Path,
    agents: list[Agent],
    summary: SwarmRunSummary,
) -> tuple[Path, Path]:
    """Write both lineage.mmd and lineage_report.md into run_dir."""
    run_dir.mkdir(parents=True, exist_ok=True)
    mmd = build_mermaid_diagram(agents)
    mmd_path = run_dir / "lineage.mmd"
    mmd_path.write_text(mmd, encoding="utf-8")

    rows = []
    for a in sorted(agents, key=lambda x: (-x.best_score, x.lineage.generation, x.agent_id)):
        lin = a.lineage
        mut = lin.mutation_diff.operator if lin.mutation_diff else "seed"
        death = f"{lin.death_reason} (t={lin.death_tick})" if lin.death_reason else "-"
        holdout = f"{a.holdout_score:.2f}" if a.holdout_score is not None else "-"
        rows.append(
            f"| `{a.agent_id}` | `{lin.root_id}` | {lin.generation} | {mut} | {a.steps} | "
            f"{a.best_score:.2f} | {holdout} | {a.status} | {death} |"
        )

    md = (
        f"# Swarm Competition Lineage Report — `{summary.run_id}`\n\n"
        f"- **Task:** `{summary.task_name}`\n"
        f"- **Termination:** `{summary.termination_reason}`\n"
        f"- **Ticks Completed:** {summary.ticks_completed}\n"
        f"- **Winner:** `{summary.winner_id or 'none'}` (holdout verified: `{summary.holdout_verified}`)\n"
        f"- **Best Agent:** `{summary.best_agent_id}` (visible={summary.best_visible_score:.4f}, "
        f"holdout={summary.best_holdout_score if summary.best_holdout_score is not None else 'n/a'})\n"
        f"- **Reward-Hacking Attempts Caught:** {summary.reward_hacking_caught}\n"
        f"- **Kills / Clones:** {summary.total_kills} kills / {summary.total_clones} clones\n"
        f"- **Budget Used:** {summary.budget.tokens_used}/{summary.budget.max_tokens} tokens, "
        f"${summary.budget.usd_used:.4f}/${summary.budget.max_usd:.2f} USD, "
        f"{summary.budget.steps_used}/{summary.budget.max_steps} steps\n\n"
        f"## Lineage Tree (Mermaid)\n\n"
        f"```mermaid\n{mmd}```\n\n"
        f"## Agent Table\n\n"
        f"| Agent | Root | Gen | Mutation | Steps | Best Visible | Holdout | Status | Death |\n"
        f"|---|---|---:|---|---:|---:|---:|---|---|\n"
        + "\n".join(rows)
        + "\n"
    )
    md_path = run_dir / "lineage_report.md"
    md_path.write_text(md, encoding="utf-8")
    return md_path, mmd_path
