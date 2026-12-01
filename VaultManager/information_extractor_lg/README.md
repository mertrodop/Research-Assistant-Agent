# Research Agent v4.3 (LangGraph)

A paper-grounded scientific investigation pipeline with a global reader, grouped evidence checker and adaptive planner/executor/verifier. This repository contains only the current implementation, not older experiments or legacy agents.

This is the LangGraph edition of `information_extractor`: the Stage II plan → execute → verify → commit loop is orchestrated by a LangGraph `StateGraph` (see [LangGraph orchestration](#langgraph-orchestration)). Scientific behaviour, prompts, schemas and the run-directory format are unchanged.

## Quick start

Use Python 3.11+ and open the notebooks from this directory (restart the kernel after upgrading).

```bash
python -m pip install -r requirements.txt
cp .env.example .env
```

Put your OpenRouter key in `.env` (`OPENROUTER_API_KEY=...`). Do not commit this file. No key is needed in demo mode.

1. **Paper_Preprocessing_Debug.ipynb:** set `SOURCE_CANDIDATES` to your Markdown manuscript and run all cells. It writes `paper_parser_outputs/ParsedPaper.json` and `SectionCatalog.json`.
2. **Stage1_Debug.ipynb:** set `MODE = 'live'`, `PAPER_PATH`, `PARSED_PATH` and `CATALOG_PATH`. Run all cells. The default handoff is `stage1_runs_global_atomic_restored/stage1_agent_handoff.json`. The global extraction and grouped-checker scientific prompts and algorithms are unchanged. Shared audit helpers have been separated from removed legacy code.
3. **Stage2_Debug.ipynb:** set `MODE = 'live'` and `HANDOFF_PATH` to that handoff (or an existing compatible handoff). Default output: `stage2_runs/`. Use a new run directory for a new experiment. If the source moved, set `SOURCE_PATHS` to `(markdown, parsed_paper, section_catalog)`.

Both agent notebooks default to a scripted offline demo; it is not an LLM benchmark. To compare versions fairly, reuse exactly the same Stage I handoff. Old Stage II checkpoints cannot be resumed by this version because the executor schema and planner projection changed. Unchanged v4.3 checkpoints can be reopened with the identical source, config and model transport.

## Scientific workflow

The planner chooses only `CONSOLIDATE` or `INVESTIGATE`. The latter can retrieve source sections or reason from memory, recover missing knowledge, evaluate experimental claims, propose corrections, investigate contradictions and discover new questions. The verifier independently checks scientific proposals. Python alone commits verified updates, supersedes incorrect facts with source-grounded replacements and invalidates affected dependencies. Source-based tasks also receive bounded section-associated active facts. Scientific verification is LLM-based, not a guarantee of truth.

The default planning horizon is three rounds, with up to two additional rounds justified by consequential scientific value. Round six is a runtime ceiling, not an additional prompt-authorized investigation round. The model must return empty tasks when further investigation is not justified. Two tasks per round; 36 calls and 150,000 reported tokens are safety allowances. The token allowance is checked before calls and can be exceeded by the final call's reported usage. No deterministic calculator, compaction LLM or extra reflection calls are added.

## LangGraph orchestration

The Stage II loop is a compiled LangGraph `StateGraph` built in `research_agent/stage2/graph.py`:

```mermaid
flowchart LR
    START((start)) -->|route| close_round
    START -->|route| execute
    START -->|route| finish
    close_round -->|limits reached| finish
    close_round --> plan
    plan -->|route| execute
    plan -->|route| close_round
    plan -->|planner stopped / route| finish
    execute -->|scientific proposals| verify
    execute -->|none, questions only, or error| commit
    verify --> commit
    commit -->|route: next task| execute
    commit -->|route: round done| close_round
    commit -->|route: terminated| finish
    finish --> END((end))
```

| Node | Responsibility |
|---|---|
| `close_round` | End-of-round bookkeeping (no-progress counter), round and stagnation limits, save before the planner call |
| `plan` | Planner projection, context eviction, planner call, plan normalisation and validation |
| `execute` | Section-fact expansion, context caps, repeated-investigation guard, executor call, per-item result validation |
| `verify` | Independent verifier call and review normalisation (skipped when there are no scientific proposals) |
| `commit` | Python-only commit of verified proposals on a copy of memory; records the episode and saves |
| `finish` | Emits the termination event |

`route` is a deterministic conditional edge (no LLM): stop if a termination reason is set, plan a new round if all tasks are dispatched, otherwise execute the next task.

* `agent.run(callback)` runs the whole loop as one graph execution and streams each `plan` / `task` / `terminated` event to `callback` as it happens.
* `agent.step()` runs the graph in single-step mode: it stops after exactly one plan, one task or the termination event, as before.
* `agent.graph_mermaid()` returns the live graph as Mermaid source.

LangGraph owns control flow only. The persistent scientific state is still `state.json` (plus `state_history/`), written at exactly the same points as the former hand-written loop; no LangGraph checkpointer is used, so there is a single source of truth. A task is atomic on disk: an interruption inside `execute`/`verify` re-runs that task on resume, and already-logged LLM calls are replayed from `call_logs/` without a new API call. Because the checkpoint identity is unchanged, run directories created by the non-LangGraph v4.3 `information_extractor` can be resumed here with the identical source, config and model transport. New manifests record `"orchestrator": "langgraph"`.

## Executor-to-planner feedback

The executor's structured result contains `findings`, `resolutions`, and `feedback`. The latter is an empty string if unnecessary, otherwise a concise diagnosis of a material obstacle, false task premise or insufficient context and a useful alternative. It is saved even when there are no accepted proposals. The verifier's rejected proposal indices and reasons are also recorded. These are operational feedback, not scientific facts. They inform subsequent planning; they do not bypass verification or update semantic memory automatically. The recurring projection uses bounded extractive previews (400 characters for executor feedback, 240 for a rejection reason, 160 for rejected proposal text); the original full texts are archived. There is no LLM-generated summary.

## Deterministic context management

The planner payload cap is **45,000 serialized JSON characters**, not model context tokens. The executor payload cap remains 24,000 characters. System prompts and schemas are not subject to eviction. Native model limits and actual token usage are separate; the notebook reports provider tokens. Context pressure is calculated on the serialized planner user payload.

| Threshold | Default | Behavior |
|---|---:|---|
| Target | 70% / 31,500 chars | Aspirational size after eviction |
| Trigger | 80% / 36,000 chars | Start priority-based removal |
| FIFO threshold | 95% / 42,750 chars | If still at or above after priority eviction, remove previous plan instances FIFO |
| Hard limit | 100% / 45,000 chars | No planner call if it cannot fit |

The hierarchy is implemented in `research_agent/stage2/eviction.py`. It works on a deep copy of the projection and checks the size after each removal:

1. Remove empty optional fields and exact duplicate feedback with the same full task objective and scope.
2. Remove old successful routine episodes with no material feedback. The six most recent episodes are protected at this level (`recent_episodes=6`); this is not a pre-threshold history truncation.
3. Remove planner-deferred questions only if they have no scientific answer, meaningful member history or verified search scope. Active facts, active questions, unique answers and verified assessments are protected. No new importance scoring model is introduced.
4. If still at or above 95%, remove the oldest remaining planning round's task episodes as a group. Carry material operational feedback forward separately when possible. If still above the hard cap, remove oldest carried operational feedback as a last resort. Scientific non-findings and contradiction assessments remain in semantic memory.
5. If protected context still cannot fit, checkpoint and stop with `context_budget_exhausted`. No scientific facts are silently dropped. A projection above the 70% target but below the hard limit is acceptable; no need to exhaust every eviction strategy. If a larger cap is needed, the strict checkpoint identity requires a new run/config rather than silently resuming with altered limits. Fact indexing and partitioned planning are deliberately not implemented.

All omitted records remain on disk. Every planner projection is rebuilt from the full persistent state, so temporary omissions are reversible. Evicted deferred questions are unavailable as planner references for that particular call and may reappear in a later projection. We do not infer that an old error has been resolved merely because it is old. FIFO does not erase task fingerprints used to detect exact repeated investigations.

## Audit and reproducibility

Each run preserves its source input bytes and prompt/schema definitions in `input_archive/`, plus full call inputs, available raw responses (including invalid completions), parsed results, model settings, errors and usage in `call_logs/`. Stage II also archives the Stage I handoff. Keep the original Stage I run directory if reusing a handoff; it contains its complete historical call audit. A handoff alone cannot reconstruct old calls that are no longer available.

Stage II writes `state.json` atomically and retains content-addressed full checkpoint snapshots in `state_history/`. `plan_inputs/` contains the exact projected planner payloads, and `evictions/Rnnn.json` records sizes, thresholds, strategy, omitted IDs and whether the context fits, even when a planner call is prevented. Full generated plans, feedback, accepted and rejected proposals and execution histories remain in state and exported `plans.json` and `episodes.json`. The audit contains no API key field; do not put secrets in prompts or model extra-body configuration. Provider failures without a returned response cannot be archived as raw completions; the error is logged instead.

`scientific_knowledge.md` is a readable ledger, not a claim of independently established scientific truth. Export through the notebook or `agent.export()`.

## Tests

```bash
python -m pytest -q
```

Tests use synthetic scripted LLM responses. They exercise the current global extraction and adaptive stages, provenance, semantic corrections, context recovery, feedback, pressure-triggered eviction, FIFO, protected-memory overflow, and the LangGraph orchestration (`tests/test_graph.py`: single-step stopping, streamed events, run/step equivalence). No live API calls are required.
