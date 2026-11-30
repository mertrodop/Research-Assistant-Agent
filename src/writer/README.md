# writer (component 3)

Writes a LaTeX paper draft from the team's Obsidian vault: related-work notes (OCR pipeline),
summaries, and reproduction results (reproducer). The model plans, gathers evidence and writes
prose; code inserts every number and citation and checks the draft.

```
plan (+ plan gate) -> research (ReAct per section) -> [gap -> re-plan] -> write sections
  -> assemble (\val -> numbers, \vcite -> BibTeX) -> compile + validators
  -> [compile fix | revise] -> judge -> [revise | reflect (lesson) -> re-plan] -> report
```

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"        # Linux: .venv/bin/python
echo "OPENROUTER_API_KEY=..." > .env                    # git-ignored; OPEN_ROUTER_API_KEY also works
```

Model: any OpenAI-compatible endpoint, OpenRouter by default (the team's choice). The
default is a **free** model, `nvidia/nemotron-3.5-super-vl:free` (no cost; 20 requests/min
and 50 requests/day without bought credits, shared by all free models). For a `:free` model
the writer waits 3.2 s between calls, asks for low reasoning effort, plans at most 4 sections
with 4 research steps each (about 25-30 calls, so about one run a day), and when the daily
limit is hit each step degrades to a missing-input box instead of failing the run. Other settings: `WRITER_LLM_MODEL`, `WRITER_LLM_BASE_URL` (e.g. a model server
on typhoon through an ssh tunnel), `WRITER_JSON_MODE` (`schema` | `object` | `none`),
`WRITER_MIN_INTERVAL_S`, `WRITER_RESEARCH_STEPS`, `WRITER_TOKEN_BUDGET`. Free models come
and go; `google/gemma-4-31b-it:free` (with `WRITER_JSON_MODE=object`) is an alternative.
`WRITER_REASONING_EFFORT` (default `low`; empty to omit) controls thinking on reasoning models.
LaTeX needs `latexmk` on PATH; `--no-compile` skips it.

`python -m writer check-llm` shows the model, the key's free-tier status and remaining limit
(never the key), and makes one test call.

## Use

```bash
python -m writer inventory --vault tests/fixtures/vault
python -m writer run --vault tests/fixtures/vault --goal "Reproducibility report on Cutout"
python -m writer run ... --llm offline        # no model: deterministic stand-in, for demos/CI
python -m writer run ... --alias cutout=<OCR note slug>   # join a reproduction to its paper note
```

Output in `outputs/drafts/<name>/` (git-ignored): `main.tex`, `refs.bib`, `main.pdf`,
`source_map.json` (section -> evidence cards with source note and exact quote), `report.md`
(status, open findings, missing inputs, loop counters, tokens), `trace.jsonl` (every step).
Lessons and episodes go to `memory/` (git-ignored). Exit code 0 = clean draft, 1 = degraded
draft (see report), 2 = no API key.

## Rules the code enforces

- The model only writes `\vcite{E3}` and `\val{E5.ours}`; code resolves them from evidence
  cards made from vault notes. A typed number, an unknown card or a missing field is a finding.
- "Reproduced" wording is a finding when a cited result is not within tolerance.
- A section without evidence becomes a visible `\missing{...}` box, never invented text.
- Bounds: plan attempts 3, ReAct steps 8 per section, re-plans 1, compile fixes 3,
  revisions 2, Reflexion trials 2, token budget (see `writer/config.py`). A repeated tool call
  or two tool errors in a row end a section's research.
- The vault is read-only for the writer.

## Tests

```bash
.venv/Scripts/python -m pytest -q
```

`tests/fixtures/vault` holds notes in the three teammates' formats (see
`tests/fixtures/README.md`). The graph tests drive every loop with a scripted model.
