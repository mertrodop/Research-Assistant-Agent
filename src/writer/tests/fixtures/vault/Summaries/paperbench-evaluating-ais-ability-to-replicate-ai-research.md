# PaperBench: Evaluating AI's Ability to Replicate AI Research

<!-- fixture: format of origin/obsidian VaultManager/summary.md (Emre's prototype). Location
Summaries/<slug>.md is an assumption until the summary format is agreed. Content is taken
from the abstract in the PaperBench note. -->

## Metadata
- **Authors:** Giulio Starace, Oliver Jaffe, Dane Sherburn, James Aung, Jun Shern Chan, Leon Maksin, Rachel Dias, Evan Mays, Benjamin Kinsella, Wyatt Thompson, Johannes Heidecke, Amelia Glaese, Tejal Patwardhan
- **Year:** 2025
- **Venue:** arXiv cs.AI
- **DOI:** Not reported

## TL;DR
PaperBench is a benchmark evaluating the ability of AI agents to replicate state-of-the-art AI research: agents must replicate 20 ICML 2024 Spotlight and Oral papers from scratch, graded against author-approved hierarchical rubrics by an LLM-based judge.

## Motivation
Grading a single replication attempt can take a human expert tens of hours, so the benchmark uses rubrics that decompose each replication into individually gradable tasks and an LLM judge to grade them at scale.

## Proposed Methodology
- Hierarchical rubrics co-developed with the authors of each paper, 8,316 individually gradable tasks in total.
- An LLM-based judge grades replication attempts against the rubrics.
- JudgeEval, a separate benchmark, measures the judge against human expert grades.

## Evaluation Metrics
- Average replication score

## Limitations
- Not reported in this summary.
