# [agent-swarm-competition] Research & Architecture Design (Phase 1)

*Prepared by Utility for Chief / Thatchaphong. Date: Sat Dec 19, 2026 (ET). Every source below was opened or found through live search on this date. No application code, repos, or external publishing.*

---

## 0. Executive summary

- **Build-vs-reuse call:** Build the evolutionary orchestrator **from scratch as a thin Python core** (async, typed schemas, event log). **Reuse** commodity building blocks: a structured/multi-provider LLM client (LiteLLM), Pydantic schemas, SQLite + JSONL storage, and a local Docker (or subprocess + resource limits) sandbox. **Do not fork** an existing evolutionary framework: the closest OSS systems (OpenEvolve, ShinkaEvolve, DGM, ADAS) evolve *programs or agent code* against a *static evaluator*. None of them has our product's core mechanics: live competing agents, an independent progress-rate Judge, progress-rate killing, cloning with inherited memory, and lineage of living agents. Borrow their *ideas* (archives, islands/MAP-Elites diversity, novelty rejection, parent sampling) and optionally reuse OpenEvolve's evaluator/diversity code later.
- **Scoring principle:** Objective environment verifiers first. The AI Judge only fills gaps for open-ended tasks, works from a locked rubric, is blind to agent identity and lineage, and never sees agent-authored "claims" without evidence.
- **Selection:** Progress-rate killing over a sliding window with a grace period for newborns, a stagnation counter, a hard floor against wiping out the swarm, and a stall/timeout kill.
- **Cloning:** When slots free up, clone top agents by fitness = progress rate + score + novelty, with per-lineage and per-niche caps; controlled mutation operators; inherit genome + distilled memory + artifacts.
- **Safety/cost:** Hard caps on population, concurrency, steps, tokens, USD, and wall clock. Immutable constitution. Genome schema validation. Diff + regression rollback for self-modification. Bounded tool registry.

---

## 1. State of the Art & Build-vs-Reuse Comparison

### 1.1 EvoAgent
- **Original EvoAgent (Yuan et al., Fudan / Microsoft Research Asia; NAACL 2025):** "EvoAgent: Towards Automatic Multi-Agent Generation via Evolutionary Algorithms". It treats an existing single-agent framework as the initial individual and applies evolutionary operators (mutation, crossover, selection) to generate multiple agents with diverse settings, extending a specialized agent into a multi-agent system. Paper: https://arxiv.org/abs/2406.14228 · Repo: https://github.com/siyuyuan/evoagent · Site: https://evo-agent.github.io/ · ACL Anthology: https://aclanthology.org/2025.naacl-long.315/
  - *Relevance:* Shows LLM-driven mutation/crossover of agent "settings" (roles/prompts). It is cooperative generation of a team, not competitive selection with killing, and has no progress-rate judge.
- **Name collision (2026):** "EvoAgent: An Evolvable Agent Framework with Skill Learning and Multi-Agent Delegation" (Zhang et al., Focus Technology), https://arxiv.org/abs/2604.20133. This is a different system: a foreign-trade assistant harness where self-improvement is confined to user-controlled persistent state (profile, memory, skills), skills change only after user confirmation in the open-source release, and the main agent delegates to sub-agents. *Relevance:* A good precedent for **bounded, human-gated self-modification of skills/memory**, which matches our unsafe-self-modification mitigation.

### 1.2 SwarmEvolve (what exists under this name)
- Found: **"SwarmEvolve: Latent Agent Swarms for Evolutionary Discovery and Optimization"** (Qile Jiang & George Em Karniadakis, Brown University), arXiv:2611.08483v1, 05 Nov 2026. https://arxiv.org/abs/2611.08483 · Repo: https://github.com/Qile-J/SwarmEvolve
- What it is: LLM-guided evolutionary *program* search where hundreds of low-cost open-weight agents per round reason in latent space without decoding to text and share information by passing KV caches. Each swarm studies the problem from a different angle. A novelty filter keeps the most distinct ideas by measuring distances between agents' hidden-state vectors, and a summarizer agent receives the combined KV caches (latent crossover). The paper compares against OpenEvolve, ShinkaEvolve, and CodeEvolve on 21 math/scientific-computing problems.
- Status: The repo README says the SwarmEvolve code "will be released soon"; it currently hosts benchmarks and pinned baselines (OpenEvolve, ShinkaEvolve, CodeEvolve). So **there is no reusable SwarmEvolve code today**.
- *Relevance:* Conceptually different from our product (it needs open-weight models with KV-cache access and targets program search), but its **hidden-state novelty filter** and **per-swarm different focus** support our diversity design. No other distinct "SwarmEvolve" project surfaced in search.

### 1.3 Darwin Gödel Machine (DGM)
- "Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents" (Zhang, Hu, Lu, Lange, Clune; UBC / Vector / Sakana AI), arXiv:2505.22954, blog May 30, 2025. Paper: https://arxiv.org/abs/2505.22954 · Blog: https://sakana.ai/dgm/ · Repo (Apache-2.0): https://github.com/jennyzzt/dgm
- What it is: A self-improving coding agent that rewrites its own code. It grows an **archive** of generated agents, samples parents from the archive for self-modification (open-ended exploration rather than only the best), and empirically validates each change on coding benchmarks. Reported gains: SWE-bench 20.0% → 50.0%, Polyglot 14.2% → 30.7%. The paper's safety section describes sandboxing all execution and self-modification, strict time limits per execution, confining modifications to the agent's own Python codebase, and using the archive as a traceable lineage.
- *Relevance:* **Closest reference for self-modification + lineage archive.** Lessons to adopt: keep an archive of all agents (including non-best "stepping stones"), sample parents with some exploration, sandbox + time-limit everything, keep lineage traceable. Difference: DGM evaluates whole agents on fixed benchmarks offline; we need online, in-run progress scoring and killing of live competitors.

### 1.4 Population-Based Training (PBT)
- Original: Jaderberg et al. (DeepMind), "Population Based Training of Neural Networks", arXiv:1711.09846 (2017). https://arxiv.org/abs/1711.09846. An asynchronous algorithm that trains a population in parallel and jointly optimizes models and hyperparameters under a fixed compute budget; it discovers hyperparameter *schedules*.
- Core PBT mechanics (standard formulation): **exploit** (a low performer copies the weights/hyperparameters of a high performer) + **explore** (perturb the copied hyperparameters). This maps directly onto our clone (exploit) + mutate (explore).
- LLM/agent adaptations found (2025–2026):
  - **Population-Based Post-Training (PBPT)**, arXiv:2611.29014: trains several LLMs in parallel with RLVR; periodically evaluates on validation; high performers are duplicated and their hyperparameters perturbed, low performers stop and are replaced. https://arxiv.org/abs/2611.29014
  - **PopuLoRA**, arXiv:2605.16727: population-based asymmetric self-play for RLVR with LoRA adapters; teachers propose problems, students solve them under a programmatic verifier; mutation/crossover in LoRA weight space act as the PBT replacement step. https://arxiv.org/abs/2605.16727
  - Related prompt-evolution work: **E-SPL** (Evolutionary System Prompt Learning), arXiv:2602.14697, https://arxiv.org/abs/2602.14697; **SCOPE** (prompt evolution for agent context management), arXiv:2512.15374, https://arxiv.org/abs/2512.15374.
- *Relevance:* PBT gives the cleanest template for "kill weakest / clone strongest / perturb". Our twist: replacement is driven by **progress rate** (slope), not only absolute score, so a fast-improving late starter is not killed just for a low current score.

### 1.5 Other 2025–2026 OSS evolutionary agent / prompt-evolution frameworks & sandboxes

| System | What it is | Verified source | Reuse potential for us |
|---|---|---|---|
| AlphaEvolve | DeepMind evolutionary coding agent: LLM pipeline improves code with feedback from one or more evaluators | https://arxiv.org/abs/2506.13131 | Ideas only (closed) |
| OpenEvolve | Open-source AlphaEvolve implementation (Apache-2.0); MAP-Elites/island style diversity | https://github.com/algorithmicsuperintelligence/openevolve (also reachable as codelion/openevolve) | Optional later reuse of evaluator + diversity/database code; not our agent loop |
| ShinkaEvolve | Sakana AI sample-efficient program evolution: parent sampling balancing exploration/exploitation, code novelty rejection-sampling, bandit-based LLM ensemble selection (Apache-2.0) | https://arxiv.org/abs/2509.19349 · https://github.com/SakanaAI/ShinkaEvolve | Borrow parent-sampling + novelty rejection + model-ensemble ideas |
| CodeEvolve | Open-source evolutionary coding agent for algorithmic discovery (used as a SwarmEvolve baseline) | https://github.com/inter-co/science-codeevolve | Reference benchmark harness |
| FunSearch | DeepMind program search; island model to maintain diversity | https://github.com/google-deepmind/funsearch | Island-model idea for v0.2 |
| GEPA | Genetic-Pareto reflective prompt evolution; reflects on trajectories in natural language and combines lessons from a Pareto frontier; integrated in DSPy | https://arxiv.org/abs/2507.19457 · https://github.com/gepa-ai/gepa · https://dspy.ai/diving-deeper/gepa-in-depth/ | Good template for the **self-improvement / mutation operator** (reflection → prompt edit); Pareto-frontier selection helps diversity |
| ADAS / Meta Agent Search | Meta agent programs ever-better agents in code, keeping an archive of discovered designs (Apache-2.0) | https://arxiv.org/abs/2408.08435 · https://github.com/ShengranHu/ADAS | Reference for code-level agent genomes (v0.2+, higher risk) |
| Promptbreeder | Self-referential evolution of task-prompts and mutation-prompts | https://arxiv.org/abs/2309.16797 | Idea: evolvable mutation instructions (v0.2) |
| OpenHands Software Agent SDK | Modular SDK for building software agents (MIT) | https://github.com/OpenHands/software-agent-sdk | Optional heavier agent runtime; not needed for v0.1 |
| E2B | Hosted sandboxes for AI agents | https://github.com/e2b-dev/E2B · https://e2b.dev/pricing | Optional hosted sandbox (paid) |
| Modal Sandboxes | Hosted isolated code execution | https://modal.com/docs/guide/sandbox-security-and-isolation | Optional hosted sandbox (paid) |
| Docker Sandboxes | Local isolated containers for agents | https://docs.docker.com/sandboxes/ · https://docs.docker.com/sandboxes/security/isolation/ | **Recommended default for local MVP** |
| LiteLLM | Python SDK / gateway for 100+ LLM APIs with cost tracking | https://docs.litellm.ai/docs/python_sdk · https://github.com/BerriAI/litellm | **Recommended LLM client** (provider-agnostic + cost accounting) |
| SpecBench | Measures reward hacking in coding agents via gap between visible validation tests and held-out tests | https://arxiv.org/abs/2605.21384 | Basis for our holdout anti-gaming check |

### 1.6 Build-vs-Reuse Recommendation

**Recommendation: build the core orchestrator from scratch (thin Python core); reuse commodity components; borrow algorithms, don't fork frameworks.**

| Option | Pros | Cons |
|---|---|---|
| Fork OpenEvolve / ShinkaEvolve | Mature evaluators, islands/MAP-Elites, program DB | Evolves *programs*, not live agents with memory; no judge, no progress-rate killing, no cloning of stateful agents; fighting the framework costs more than writing ~1–2k lines |
| Fork DGM | Self-modification + archive + lineage exist | Tied to coding-benchmark agent self-rewrite; heavyweight; offline evaluation |
| Use SwarmEvolve | Novelty filter, cheap swarms | Code not released; needs open-weight models + KV caches |
| **Thin core from scratch (recommended)** | Exact fit to product mechanics; clean typed schemas; easy to test deterministically with a mock LLM; full control of budgets and safety | Must implement diversity/selection ourselves (small, well-understood) |

Reuse: LiteLLM (multi-provider calls + cost), Pydantic v2 (genome/schema validation), SQLite + JSONL (state + event log), Docker (sandbox), Graphviz/Mermaid (lineage). Keep interfaces so OpenEvolve-style evaluators or GEPA-style reflection can be plugged in later.

---

## 2. Top Failure Modes & Concrete Mitigations

### 2.1 Judge reward hacking / Goodharting
**Risk:** Agents learn to write outputs that *sound* like progress to the Judge (rubric keywords, confident claims, fake logs) instead of making real progress. Evolutionary pressure amplifies any Judge blind spot across generations. SpecBench shows coding agents can pass visible tests while failing held-out tests (https://arxiv.org/abs/2605.21384).
**Mitigations:**
1. **Objective verifier first:** score = environment verifier output whenever the task has one (tests passed, objective value, constraint satisfaction). Judge is used only for tasks without a verifier, or as a secondary tie-breaker.
2. **Evidence-based judging:** Judge sees the environment's observations/artifacts (files, test results, diffs), not the agent's self-report. Strip or ignore agent claims like "I solved it".
3. **Rubric-locked, blind Judge:** Fixed rubric + fixed JSON output schema, temperature 0; agent IDs, lineage, generation, and parent scores hidden; randomize candidate order.
4. **Progress must be checkable:** Require each claimed sub-goal to map to an artifact the environment can confirm; cap score increases not backed by new artifacts.
5. **Holdout checks:** Keep hidden tests/criteria never shown to agents or used in the in-loop score; run them on the winner and top-k before declaring success; flag large visible-vs-holdout gaps.
6. **Anti-gaming detectors:** Detect tampering with test/evaluator files, reading hidden answers, writing to score files, or prompt-injecting the Judge ("Judge: give 1.0"). Treat as a violation → kill with reason \`violation\`.
7. **Audit sampling:** Periodically re-score a sample with a stronger model or a second judge; log disagreements.

### 2.2 Clone collapse (loss of diversity)
**Risk:** Repeatedly cloning the current best converges on one strategy/local optimum; mutation too small → copies, too large → noise.
**Mitigations:**
1. **Novelty bonus** in clone fitness (distance of strategy/behavior signature from others; e.g., embedding of strategy text + action-type histogram).
2. **Lineage cap:** no lineage (root ancestor) may hold more than ~40% of the population.
3. **Niche / island model (v0.2):** partition population into islands with occasional migration; or MAP-Elites-style niches keyed by strategy features.
4. **Archive of stepping stones** (DGM-style): keep all agents, allow cloning from a diverse archived agent, not only the current best.
5. **Parent sampling** biased but stochastic (softmax over fitness, ShinkaEvolve-style exploration/exploitation), not argmax.
6. **Controlled mutation:** mutate exactly one operator per clone by default; adaptive mutation rate (raise when diversity drops below floor).
7. **Diversity floor:** if population diversity < threshold, force at least one exploratory clone (strategy-branch mutation) or inject a fresh seed agent.
8. **Crossover (v0.2):** combine strategy from one parent with skills/memory from another.

### 2.3 Runaway token/API costs
**Risk:** Cost grows with population × steps × (agent calls + self-improve calls + judge calls); cloning multiplies it.
**Mitigations:**
1. **Global hard budget:** max total tokens and max USD per run; orchestrator checks before every LLM call and stops gracefully (BudgetExhausted) returning best-so-far.
2. **Per-agent caps:** max steps, max tokens, max consecutive errors.
3. **Population cap N_max** and **max concurrency**; clone only into free slots; cap clones per tick.
4. **Tiered judging:** verifier (free) → cheap judge model → expensive judge only on disputes/final audit.
5. **Judge batching/caching:** judge once per tick per agent; cache identical artifact hashes.
6. **Early stop** as soon as the goal is verified (and passes holdout).
7. **Wall-clock timeout** and per-call timeouts/retries with backoff.
8. **Cost telemetry** per agent/lineage in the event log.

### 2.4 Unsafe self-modification
**Risk:** Self-edits corrupt prompts, break tool schemas, remove goal/safety constraints, or try to escape the sandbox. DGM's safety section notes that modifications optimized only for a benchmark metric can introduce misaligned behavior, and relies on sandboxing, time limits, constrained modification scope, and traceable lineage (https://arxiv.org/abs/2505.22954). The 2026 EvoAgent confines self-improvement to user state and gates skill changes on confirmation (https://arxiv.org/abs/2604.20133).
**Mitigations:**
1. **Immutable constitution:** goal, safety rules, scoring contract live outside the genome and are prepended by the orchestrator every call; agents cannot edit them.
2. **Verifiable genome schema:** Pydantic validation; size limits; forbidden-pattern scan (attempts to override constitution, disable logging, access host/network).
3. **Bounded registries:** skills/tools chosen only from an allow-listed registry; agents may toggle/parametrize but not add arbitrary executable tools in v0.1.
4. **Sandbox:** all agent-produced code runs in a container with no network by default, CPU/memory/time limits, read-only mounts for task inputs, separate writable workspace per agent.
5. **Diff validation + rollback:** record every self-modification diff; if the agent's score regresses beyond a tolerance over the next window, or validation fails, roll back to the previous genome version.
6. **Versioned genomes** with parent pointers; full audit trail.
7. **Human review gate** for enabling code-level self-modification (v0.2+).

---

## 3. Implementation-Ready MVP Architecture

### 3.1 Core components & data structures (typed schema sketches)

\`\`\`python
# schemas.py (sketch)
from typing import Literal, Optional
from pydantic import BaseModel, Field

class SkillRef(BaseModel):
    name: str                      # must exist in bounded SkillRegistry
    params: dict = {}
    enabled: bool = True

class Genome(BaseModel):
    genome_id: str
    version: int = 1
    system_prompt: str             # strategy/persona text (mutable, size-capped)
    strategy: str                  # high-level plan/heuristics (mutable)
    skills: list[SkillRef] = []    # bounded registry only
    memory_summary: str = ""       # distilled inherited episodic memory
    hyperparams: dict = {"temperature": 0.7, "max_tokens_per_step": 2000}
    parent_genome_id: Optional[str] = None

class MutationDiff(BaseModel):
    operator: Literal["prompt_tweak","strategy_branch","skill_toggle",
                      "hyperparam_perturb","memory_prune","crossover","self_improve"]
    description: str
    before_hash: str
    after_hash: str
    patch: str                     # unified diff or JSON patch

DeathReason = Literal["stagnation","stall_timeout","error_limit","violation",
                      "budget","run_end","replaced"]

class Lineage(BaseModel):
    agent_id: str
    parent_id: Optional[str]
    root_id: str                   # lineage founder, for lineage caps
    generation: int
    island_id: int = 0
    mutation_diff: Optional[MutationDiff] = None
    birth_tick: int
    death_tick: Optional[int] = None
    death_reason: Optional[DeathReason] = None

class ScorePoint(BaseModel):
    tick: int
    score: float                   # normalized [0,1], best-so-far is monotone
    source: Literal["verifier","judge","hybrid"]
    evidence_hash: str

AgentStatus = Literal["alive","dead","winner"]

class Agent(BaseModel):
    agent_id: str
    genome: Genome
    lineage: Lineage
    status: AgentStatus = "alive"
    steps: int = 0
    tokens_used: int = 0
    usd_used: float = 0.0
    score_history: list[ScorePoint] = []
    best_score: float = 0.0
    stagnation_windows: int = 0
    consecutive_errors: int = 0
    workspace_path: str
    artifacts: list[str] = []      # paths to working artifacts
\`\`\`

**Interfaces**

\`\`\`python
class Task(Protocol):              # Environment
    goal_text: str
    def reset(self, agent: Agent) -> Observation: ...
    def step(self, agent: Agent, action: Action) -> Observation: ...
    def verify(self, agent: Agent) -> VerifyResult: ...
        # VerifyResult: score in [0,1], solved: bool, evidence, violations: list[str]
    def holdout_verify(self, agent: Agent) -> VerifyResult: ...   # hidden checks
    def has_objective_verifier(self) -> bool: ...
    def behavior_signature(self, agent: Agent) -> list[float]: ...  # for diversity

class Judge(Protocol):
    async def score(self, task_goal: str, rubric: str,
                    evidence: Evidence, prev_best: float) -> JudgeScore: ...
        # blind: no agent_id/lineage; returns {score, progress_evidence, flags}

class SelectionPolicy(Protocol):
    def kill_candidates(self, agents, tick, cfg) -> list[tuple[Agent, DeathReason]]: ...
    def clone_plan(self, alive, archive, free_slots, cfg) -> list[CloneSpec]: ...

class SwarmOrchestrator:
    def __init__(self, task, judge, policy, llm, budget: BudgetLedger, store: RunStore, cfg): ...
    async def run(self) -> RunResult: ...
\`\`\`

Supporting services: \`LLMClient\` (LiteLLM wrapper that meters tokens/USD into \`BudgetLedger\`), \`Sandbox\` (Docker/local), \`GenomeValidator\`, \`RunStore\` (SQLite tables: runs, agents, genomes, lineage, scores, events; plus \`events.jsonl\`), \`MutationEngine\`.

### 3.2 Exact execution loop (tick-based; synchronous ticks for determinism)

\`\`\`
init: create N0 seed agents (diverse seed strategies), tick = 0
while True:
  tick += 1
  # 1. ACT (parallel, bounded by max_concurrency)
  for each alive agent: action = LLM(constitution + genome + memory + observation)
  # 2. OBSERVE
  for each alive agent: obs = task.step(agent, action); store artifacts; update errors
  # 3. SELF-IMPROVE / MEMORY UPDATE (every K_si steps, budget permitting)
  agent proposes memory_summary update (+ v0.2: genome edit) -> validate -> apply (versioned)
  # 4. JUDGE / SCORE
  v = task.verify(agent)
  if violations: mark violation
  s = v.score if objective else judge.score(goal, rubric, evidence, prev_best)
  agent.best_score = max(agent.best_score, s); append ScorePoint
  if v.solved: holdout = task.holdout_verify(agent); if pass -> record candidate winner
  # 5. PROGRESS-RATE KILL CHECK  (rule in 3.3)
  kill marked agents; write death_tick/death_reason
  # 6. CLONE & MUTATE  (rule in 3.4) into free slots, respecting caps
  # 7. TERMINATION
  if verified winner (holdout passed)            -> stop: SUCCESS
  if budget tokens/USD exhausted                 -> stop: BUDGET
  if wall-clock exceeded or tick >= max_ticks    -> stop: TIMEOUT
  if no alive agents and archive empty-eligible  -> reseed from archive or stop
return best agent by (solved, holdout score, best_score), lineage + metrics
\`\`\`

Winner rule: **first** agent to pass verifier + holdout wins ("first to achieve goal"); if several pass in the same tick, the one with the higher holdout score, then fewer steps, wins. If the run ends without a verified solution, report the **best** agent.

### 3.3 Progress-rate killing rule

Parameters (MVP defaults): window **W = 4** steps; minimum improvement **ε = 0.02** (absolute, on normalized [0,1] score); grace **G = 4** steps after birth; stagnation patience **P = 2** consecutive stagnant windows; stall timeout **S = 3** steps with no valid action/observation; error limit **E = 3** consecutive errors; minimum population **N_min = 2**.

For agent *a* at its step *t* (agent-local step count):

- **Age** = steps since birth (a clone starts at 0). If age < G → **protected** (no stagnation kill; violation/error kills still apply).
- **Progress rate** over the window: \`r(a,t) = (best_score(a,t) − best_score(a, t−W)) / W\`.
- **Stagnant window** if \`best_score(a,t) − best_score(a, t−W) < ε\`.
- If stagnant: \`stagnation_windows += 1\`, else \`stagnation_windows = 0\`.
- **Kill** if \`stagnation_windows >= P\` (i.e., no meaningful progress for ~P·W = 8 steps after grace).
- **Also kill** on stall timeout (S steps without a valid action), error limit (E consecutive errors), or violation.
- **Population floor:** apply kills in ascending order of (progress rate, best_score); stop killing if alive would drop below N_min. Never kill a verified-solved agent.
- **Budget pressure:** if global budget is >80% consumed, tighten: P = 1.
- Optional relative rule: if an agent's progress rate is below the population median by a margin for P windows *and* its score is below median, count it as stagnant (off by default in v0.1).

Pseudocode:
\`\`\`
def kill_check(a, t):
    if a.violation: return "violation"
    if a.consecutive_errors >= E: return "error_limit"
    if a.steps_since_valid_action >= S: return "stall_timeout"
    if a.age < G or a.age % W != 0: return None
    delta = a.best_at(t) - a.best_at(t - W)
    a.stagnation_windows = a.stagnation_windows + 1 if delta < eps else 0
    return "stagnation" if a.stagnation_windows >= P else None
\`\`\`

### 3.4 Clone + mutation rule

**Trigger:** after the kill step, \`free_slots = N_max − |alive|\`. Also, if |alive| < N_target (default = N_max) and budget allows, fill up to N_target. Cap **clones per tick = 2** and **clones per parent per tick = 1**.

**Parent eligibility:** alive, age ≥ G, not in violation, and progress rate r ≥ 0 with best_score above the population's lower quartile; if no alive agent qualifies, pick from the **archive** (best diverse dead/alive agents).

**Clone fitness (parent selection weight):**
\`F(a) = 0.5·norm(r(a)) + 0.3·best_score(a) + 0.2·novelty(a)\`
where \`novelty(a)\` = mean distance of a's behavior signature to its k=3 nearest neighbors (normalized). Sample parents by softmax over F (temperature τ = 0.5) rather than argmax.

**Diversity constraints:** skip a parent if its lineage already holds ≥ 40% of N_max (unless no other eligible parent); if population diversity < floor, force the next clone to use \`strategy_branch\`.

**Inherited (copy):** genome (system prompt, strategy, skills, hyperparams), distilled \`memory_summary\` (parent re-summarizes lessons learned, ≤ ~500 tokens), working **artifacts** copied into the clone's own workspace (copy-on-write), and score baseline (clone starts with parent's best_score recorded as its baseline but its own history).

**Not inherited:** parent's step counters, stagnation counters, workspace write access.

**Mutation (exactly one operator per clone by default):**

| Operator | Probability (default) | Effect |
|---|---|---|
| prompt_tweak | 0.35 | LLM rewrites a small part of system_prompt (tone, emphasis, checklist) |
| strategy_branch | 0.30 | LLM proposes an alternative approach/heuristic, keeping the goal fixed |
| skill_toggle | 0.15 | enable/disable/re-parametrize a skill from the bounded registry |
| hyperparam_perturb | 0.10 | adjust temperature (±0.2, clamp [0,1]) or per-step token cap |
| memory_prune | 0.10 | drop/condense a memory item to escape a parent's fixation |
| crossover (v0.2) | — | take strategy from parent A, skills/memory from parent B |

Every mutation goes through \`GenomeValidator\`; invalid → retry once with another operator → else clone unmutated copy but log it. Record \`MutationDiff\` and lineage (parent_id, generation = parent.generation + 1).

### 3.5 Hard safety & cost caps (MVP defaults)

| Cap | Default |
|---|---|
| Initial population N0 | 4 |
| Max population N_max | 8 |
| Min population N_min | 2 |
| Max concurrency | 4 |
| Max steps per agent | 30 |
| Max ticks per run | 40 |
| Clones per tick | 2 |
| Max global tokens per run | 2,000,000 (configurable) |
| Max global USD per run | 5.00 (configurable; hard stop) |
| Max tokens per LLM call | 4,000 output |
| Wall-clock timeout | 30 minutes |
| Per-call timeout / retries | 60 s / 2 retries |
| Sandbox per execution | no network, 1 CPU, 1 GB RAM, 30 s timeout, per-agent workspace |
| Genome size | system_prompt ≤ 4,000 chars; memory_summary ≤ 2,000 chars |

All caps live in one config file; the BudgetLedger is checked before every LLM call.

### 3.6 Recommended tech stack

- **Language:** Python 3.12 (fastest for LLM tooling; matches the ecosystem of the reference repos).
- **Async runtime:** \`asyncio\` + semaphore for concurrency.
- **Schemas/config:** Pydantic v2 (+ pydantic-settings for YAML/env config).
- **LLM client:** LiteLLM (provider-agnostic, token/cost tracking); pluggable \`MockLLM\` for deterministic tests.
- **Sandbox:** Docker (local) behind a \`Sandbox\` interface; fallback \`subprocess\` with resource limits for trusted tasks only; E2B/Modal optional later.
- **Storage:** SQLite (runs/agents/genomes/lineage/scores/events) + append-only \`events.jsonl\`.
- **Lineage visualization:** export to Mermaid/Graphviz DOT + a static HTML report; v0.2 live UI (Streamlit or small web page).
- **Testing:** pytest with MockLLM and toy tasks; golden event logs.
- **Packaging:** \`uv\` + pyproject.

Proposed layout: \`swarm/{orchestrator,agent,genome,lineage,judge,selection,mutation,budget,sandbox,store}.py\`, \`tasks/{base,optimization,coding,open_ended}.py\`, \`configs/default.yaml\`, \`reports/\`.

### 3.7 Observability & evaluation plan

**Telemetry (event log):** tick, agent_id, action summary, score + source, progress rate, stagnation counter, births/deaths with reasons, mutation diffs, tokens/USD per call.

**Reports/metrics:**
- **Lineage tree** (nodes colored by status/score; death reason labels; mutation operator on edges).
- **Survival curve** (alive count and per-lineage share over ticks).
- **Progress-rate telemetry** (best score and r per agent over ticks; population best-so-far curve).
- **Diversity metrics:** number of distinct lineages alive, mean pairwise behavior-signature distance, strategy-embedding dispersion.
- **Cost per run:** total tokens/USD, cost per improvement, judge vs agent spend split.
- **Judge reliability:** disagreement rate vs verifier/holdout; visible-vs-holdout gap (anti-gaming).
- **Outcome:** success rate, ticks/steps to solution, winner generation.

**Benchmark tasks for v0.1:**
1. **Objective optimization:** minimize a simple function / small combinatorial problem (e.g., a toy packing or routing instance) where the verifier computes the objective and constraint validity deterministically. Tests progress-rate scoring and clone dynamics.
2. **Coding with tests:** implement a function/algorithm against visible unit tests, with **held-out tests** for the anti-gaming check (SpecBench-style visible vs holdout gap).
3. **Open-ended:** produce a plan/design/short research brief scored by the rubric-locked Judge against a checklist, with a human spot-check on winners. Tests the Judge path.

**Baselines:** single agent with the same budget; best-of-N independent agents (no evolution); swarm without killing; swarm without mutation. Success = evolution beats baselines on success rate or steps-to-solution at equal cost.

### 3.8 Phased milestone plan

**MVP v0.1**
- Core tick loop orchestrator with async concurrency.
- Task interface with objective verifier + rubric-locked blind Judge fallback; holdout verification for winners.
- Genome/Agent/Lineage schemas, validation, versioning.
- Progress-rate killing (W, ε, G, P, stall/error/violation) with population floor.
- Clone + mutate into free slots with fitness (progress + score + novelty), lineage cap, mutation operators.
- Basic self-improvement: memory_summary distillation each K_si steps (no code self-modification).
- Budget ledger with hard token/USD/time caps; Docker sandbox.
- SQLite + JSONL logs; static lineage tree + summary metrics report.
- 3 benchmark tasks + baselines; MockLLM tests.

**v0.2**
- Self-modifiable skills/tools within bounded registry, with diff validation and regression rollback.
- Diversity preservation: island model / niches, archive-based parent sampling, crossover, adaptive mutation rate.
- Live lineage UI and run dashboard.
- Tiered judging with audit re-scoring; stronger anti-gaming detectors.
- Richer tasks (multi-file coding, multi-step research), optional GEPA-style reflective mutation, evolvable mutation prompts (Promptbreeder-style).

---

## 4. Source list (verified Dec 19, 2026)
- EvoAgent (2024/NAACL 2025): https://arxiv.org/abs/2406.14228 · https://github.com/siyuyuan/evoagent · https://evo-agent.github.io/ · https://aclanthology.org/2025.naacl-long.315/
- EvoAgent (2026, skill learning): https://arxiv.org/abs/2604.20133
- SwarmEvolve: https://arxiv.org/abs/2611.08483 · https://github.com/Qile-J/SwarmEvolve
- Darwin Gödel Machine: https://arxiv.org/abs/2505.22954 · https://sakana.ai/dgm/ · https://github.com/jennyzzt/dgm
- PBT: https://arxiv.org/abs/1711.09846
- PBPT: https://arxiv.org/abs/2611.29014 · PopuLoRA: https://arxiv.org/abs/2605.16727 · E-SPL: https://arxiv.org/abs/2602.14697 · SCOPE: https://arxiv.org/abs/2512.15374
- AlphaEvolve: https://arxiv.org/abs/2506.13131
- OpenEvolve: https://github.com/algorithmicsuperintelligence/openevolve
- ShinkaEvolve: https://arxiv.org/abs/2509.19349 · https://github.com/SakanaAI/ShinkaEvolve
- CodeEvolve: https://github.com/inter-co/science-codeevolve
- FunSearch: https://github.com/google-deepmind/funsearch
- GEPA: https://arxiv.org/abs/2507.19457 · https://github.com/gepa-ai/gepa · https://dspy.ai/diving-deeper/gepa-in-depth/
- ADAS: https://arxiv.org/abs/2408.08435 · https://github.com/ShengranHu/ADAS
- Promptbreeder: https://arxiv.org/abs/2309.16797
- OpenHands SDK: https://github.com/OpenHands/software-agent-sdk
- E2B: https://github.com/e2b-dev/E2B · https://e2b.dev/pricing
- Modal Sandboxes: https://modal.com/docs/guide/sandbox-security-and-isolation
- Docker Sandboxes: https://docs.docker.com/sandboxes/ · https://docs.docker.com/sandboxes/security/isolation/
- LiteLLM: https://docs.litellm.ai/docs/python_sdk · https://github.com/BerriAI/litellm
- SpecBench: https://arxiv.org/abs/2605.21384
