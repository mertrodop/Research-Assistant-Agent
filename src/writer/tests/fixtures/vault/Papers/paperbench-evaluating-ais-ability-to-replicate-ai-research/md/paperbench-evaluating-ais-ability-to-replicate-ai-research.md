---
title: 'PaperBench: Evaluating AI’s Ability to Replicate AI Research'
source_pdf: Papers/paperbench-evaluating-ais-ability-to-replicate-ai-research/raw/paperbench-evaluating-ais-ability-to-replicate-ai-research.pdf
sha256: 2f58f1a6581af9d99432422dccf3cf61f5c263377c1e4550e7333c4a22d7184d
pages: 30
verified_pages: 30
status: verified
metadata: verified
engines:
  docling: 30
  granite: 0
  vlm: 0
  text_layer: 0
created_at: '2026-11-26T15:45:44+00:00'
tags:
- ocr
- verified
figures: 13
figure_files:
- figures/fig-1.png
- figures/fig-2.png
- figures/fig-3.png
- figures/fig-4.png
- figures/fig-5.png
- figures/fig-6.png
- figures/fig-7.png
- figures/fig-8.png
- figures/fig-9.png
- figures/fig-10.png
- figures/fig-11.png
- figures/fig-12.png
- figures/fig-13.png
figure_readings: 12
code:
- https://github.com/openai/preparedness
- https://github.com/openai/preparedness/tree/main/project/nanoeval
authors:
- Giulio Starace
- Oliver Jaffe
- Dane Sherburn
- James Aung
- Jun Shern Chan
- Leon Maksin
- Rachel Dias
- Evan Mays
- Benjamin Kinsella
- Wyatt Thompson
- Johannes Heidecke
- Amelia Glaese
- Tejal Patwardhan
year: '2025'
venue: arXiv cs.AI
doi: ''
arxiv_id: '2504.01848'
---

# PaperBench: Evaluating AI’s Ability to Replicate AI Research

<!-- fixture: trimmed copy of the note on origin/ocr_pipeline; only some sections kept -->

## Abstract

We introduce PaperBench, a benchmark evaluating the ability of AI agents to replicate stateof-the-art AI research. Agents must replicate 20 ICML 2024 Spotlight and Oral papers from scratch, including understanding paper contributions, developing a codebase, and successfully executing experiments. For objective evaluation, we develop rubrics that hierarchically decompose each replication task into smaller subtasks with clear grading criteria. In total, PaperBench contains 8,316 individually gradable tasks. Rubrics are co-developed with the author(s) of each ICML paper for accuracy and realism. To enable scalable evaluation, we also develop an LLMbased judge to automatically grade replication attempts against rubrics, and assess our judge's performance by creating a separate benchmark for judges. We evaluate several frontier models on PaperBench, finding that the best-performing tested agent, Claude 3.5 Sonnet (New) with open-source scaffolding, achieves an average replication score of 21.0%. Finally, we recruit top ML PhDs to attempt a subset of PaperBench, finding that models do not yet outperform the human baseline. We open-source our code to facilitate future research in understanding the AI engineering capabilities of AI agents.

## 1. Introduction

We introduce PaperBench, a benchmark evaluating the ability of AI agents to replicate state-of-the-art AI research. AI agents that can autonomously replicate ML research papers could accelerate machine learning progress, a prospect that is exciting but also warrants careful study to ensure AI capabilities are developed safely. PaperBench can be used as a measure of model autonomy in OpenAI's Preparedness

Framework (OpenAI, 2023), autonomous capabilities in Anthropic's Responsible Scaling Policy (Anthropic, 2024), and ML R&D in Google DeepMind's Frontier Safety Framework (Google DeepMind, 2024).

Our setup considers AI agents with the ability to write and execute code autonomously. For each ML research paper in our benchmark, we present the agent with the paper content and ask it to replicate the paper's empirical contributions. Complete replication involves understanding the paper, developing a codebase from scratch to implement all experiments, and running, monitoring, and troubleshooting these experiments as needed. In general, each replication task is highly challenging and takes human experts several days of work at a minimum.

Our benchmark consists of 20 Spotlight and Oral papers selected from those presented at the 2024 International Conference on Machine Learning (ICML). These papers span 12 different ICML topics, including deep reinforcement learning, robustness, and probabilistic methods. Each paper is accompanied by a manually created rubric, which specifies all the necessary outcomes for replicating the paper in detail; resulting in a total of 8,316 individually gradable outcomes across 20 papers. Each of the rubrics in PaperBench has been co-developed with one of the original authors of the paper to ensure that it is high quality and accurate in assessing replication. Rubrics are constructed in a hierarchical manner, such that outcomes can be decomposed into finegrained sub-outcomes, allowing granular measurement of partial progress towards replicating papers.

Given the complexity of ML research papers, we found that even grading a single replication attempt can take tens of hours for a human expert. To streamline the grading process, we explore LLM-based judges and introduce an auxiliary evaluation, JudgeEval, which compares the outputs of automated judges against a dataset of gold labels from human expert judges. Our best LLM-based judge, which uses o3-mini-high with custom scaffolding, achieves an F1 score of 0.83 on the auxiliary evaluation, suggesting that this judge is a reasonable stand-in for a human judge.

We find that agents exhibit non-trivial capabilities in replicating ML research papers. Anthropic's Claude 3.5 Sonnet

[^fn-a-a]: * Equal contribution . Correspondence to: Giulio Starace <giulio.starace@c-openai.com>.

Figure 1. PaperBench is a benchmark for evaluating AI agents' abilities to replicate AI research. Each sample includes a research paper and a grading rubric that specifies the assessment criteria for a complete replication. Agents create a codebase from scratch as their submission (1), which is then executed to verify result reproduction (2) and graded against the rubric by an LLM-based judge (3).

![Figure 1: PaperBench is a benchmark for evaluating AI agents’ abilities to replicate AI research.](../figures/fig-1.png)

> [!figure] diagram
> A terminal-style diagram showing an AI agent's thought process and actions in replicating a research paper, including reading the paper, writing code, running experiments, assembling a reproduction script, writing a README, and committing changes to a repository.
>
> 1. [THOUGHT] Reading paper...
> > cat paper.md
> 2. [THOUGHT] Writing initial code implementation...
> > echo -e "import torch\nimport numpy as np\n..." > model_training.py
> 3. [THOUGHT] Running experiments with v1 parameters...
> > python model_training.py --bs 32
> 4. [THOUGHT] Assembling reproduction script...
> > echo -e "#!/bin/bash\npython model_training.py --bs 32" > reproduce.sh
> 5. [THOUGHT] Writing README...
> > echo -e "# Reproduction steps" > README.md
> 6. [THOUGHT] Committing changes to repository...
> > git add . && git commit -m "Experiment 1.1 done"

> [!warning]- Numbers not found in page text
> 1.1, 32, 4, 5, 6 — read from the image; check against the figure.

(New) with a simple agentic scaffold achieves a score of 21.0% on PaperBench. On a 3-paper subset, our human baseline of ML PhDs (best of 3 attempts) achieved 41.4% after 48 hours of effort, compared to 26.6% achieved by o1 on the same subset. We further release a variant of PaperBench called PaperBench Code-Dev for more lightweight evaluation. On this variant, o1 achieves a score of 43.4%.

Our contributions include:

- PaperBench: a benchmark of 20 ML research papers and author-approved rubrics, and an automated grading workflow using LLM-based judges.
- PaperBench Code-Dev: a more lightweight variant of the benchmark which relaxes some requirements of PaperBench to make setup and evaluation more accessible to the broader community.
- JudgeEval: a dataset of human-graded submissions, which can be used as an auxiliary evaluation for the development and assessment of automated judges.
- Evaluations of frontier models on PaperBench: an assessment of several frontier AI agents' abilities to conduct long-horizon tasks and ML R&D.

## 6. Related Work

In this section, we survey related work for evaluating AI agents on ML research and engineering. For a bigger-picture discussion on how rubric-based evaluation compares to other forms of evaluation and oversight, please see Appendix A.

Evaluating ML Engineering and Research COREBench (Siegel et al., 2024) tasks agents to reproduce the results of a research paper given its repository. In contrast, PaperBench tasks agents to replicate the results of a research paper from scratch.

MLE-bench (Chan et al., 2024), MLAgentBench (Huang et al., 2024), and DSBench (Jing et al., 2024) evaluate agents on Kaggle competitions. Many Kaggle competitions are dated and relatively simple ML challenges, whereas PaperBench only contains tasks relevant to modern machine learning research.

RE-Bench (Wijk et al., 2024) proposes 7 challenging openended ML research engineering tasks for agents to solve. We expect PaperBench to cover a broader range of sub-tasks over a longer horizon of work compared to the more selfcontained tasks proposed in RE-Bench. Additionally, REBench provides agents with a "scoring function" on most tasks to provide a perfect measure of an agents' performance on the current task; in PaperBench, we are interested in measuring agents' ability to perform and connect a broad scope of ML research work, where such scoring functions cannot viably capture the full scope of tasks.

Recent work has found that LLMs can generate research ideas of equivalent novelty to human PhDs within specific domains (Si et al., 2024), and solve some toy research problems, involving forming hypotheses, designing and running experiments, and analyzing results (Jansen et al., 2024; Wang et al., 2022).

Automatic judging LLMs have previously been proposed to act as judges to evaluate submissions for tasks (Zheng et al., 2023; Chen et al., 2024; Fu et al., 2023). Agent-based judges have been found to be more accurate than non-agent LLM judges on certain tasks (Zhuge et al., 2024). We benchmark the judging capability of models on significantly harder tasks than what has been used before.

## 7. Limitations

Dataset Size PaperBench currently consists of only 20 papers, and ideally would capture an even larger portion of the ML research community's output. However, focusing on the number of papers can be misleading: Since each rubric is composed of hundreds of nodes, PaperBench evaluates agents on thousands of different individual requirements.

Contamination For almost all the papers in our benchmark, the original authors' codebase for the paper exists online. In our experience, these codebases often do not replicate the entire paper and do not conform to the specific format required for PaperBench submissions (e.g., reproduce.sh should exist which executes the code). Nevertheless, models that are pre-trained on large corpuses may have internalized solutions, resulting in inflated performance on this benchmark. While present-day models are most likely not affected by this issue given the recency of the papers in the dataset, this may become an issue for future models.

Challenging dataset creation Producing these detailed rubrics is extremely labor-intensive, each requiring an expert human several full days to create. It requires the creator of the rubric to deeply understand the paper, and each rubric must be carefully written to avoid inaccurate requirements to ensure accurate evaluation. We found it to be challenging to train others to create rubrics at our desired quality level. This poses a challenge for others to replicate the process we undertook to create the dataset. Future work may wish to examine more streamlined approaches to rubric generation, such as with model assistance.

LLM-based judge performance Despite our judge demonstrating good performance in our JudgeEval, it is not as accurate as an expert human judging submissions. Furthermore, our judge is not deterministic due to using non-deterministic model calls. We are excited to see further work in automated judges for complex tasks, as well as future work stress-testing judges via e.g. adversarial submissions. For a broader discussion on complex task evaluation and future advances that will be needed, see Appendix A.

Cost We estimate that on average it costs $400 in API credits to run an o1 IterativeAgent 12-hour rollout on a single paper in PaperBench. For the 20 papers, this sums to $8000 USD per eval run. Grading costs an additional $66 USD per paper on average with o3-mini SimpleJudge. We purposely designed PaperBench Code-Dev (PBCD) not only to eliminate the GPU requirement, but also to address the issue of cost. We expect that PBCD rollouts can be made to run for half the duration of PaperBench roll-outs, due to the lack of execution, which would lead to a cost of $4000 USD

per eval run. The plateauing observed suggests that the rollouts may be shortened even further, further reducing costs. We also find that for PBCD, grading costs are reduced to $10 per paper on average. Finally, we release work on an experimental version of SimpleJudge, with preliminary results showing a 10x decrease in grading costs (See Appendix H).

## References check

| status | score | strategy | reference | matched |
|---|---|---|---|---|
| mismatch | 0.54 | exhausted | DeepMind. Specification Gaming: The Flip Side of AI Ingenuity, 2024. URL https://deepmind.google/ discover/blog/specific | Echoism: the flip side of narcissism explained |
| mismatch | 0.60 | exhausted | Google DeepMind. Frontier Safety Framework, May 2024. | Safety Framework Cards: A Standardized Specification for Documenting Frontier AI |
| unresolved | 0.00 | exhausted | Harvey Team. Introducing BigLaw Bench, August 2024. URL https://www.harvey.ai/blog/intro ducing-biglaw-bench. | no strategy produced a verified match |
| unresolved | 0.00 | exhausted | OpenAI. Preparedness Framework, December 2023. | no strategy produced a verified match |
| mismatch | 0.63 | exhausted | Pan, A., Bhatia, K., and Steinhardt, J. The Effects of Reward Misspecification: Mapping and Mitigating Misaligned Models | The effects of model misspecification when fitting generalized linear mixed mode |
| mismatch | 0.74 | exhausted | Sawada, T., Paleka, D., Havrilla, A., Tadepalli, P., Vidas, P., Kranias, A., Nay, J. J., Gupta, K., and Komatsuzaki, A.  | EconBench: Rethinking Evaluation for Economic Reasoning in Large Language Models |
| mismatch | 1.00 | exhausted | Sharrock, L., Simons, J., Liu, S., and Beaumont, M. Sequential Neural Score Estimation: Likelihood-Free Inference with C | Sequential Neural Score Estimation: Likelihood-Free Inference with Conditional S |
| mismatch | 0.61 | exhausted | Shi, J., Gare, G. R., Tian, J., Chai, S., Lin, Z., Vasudevan, A. B., Feng, D., Ferroni, F., and Kong, S. LCA-on-theLine: | EMGBench: Benchmarking Out-of-Distribution Generalization and Adaptation for Ele |
| unresolved | 0.00 | exhausted | Wang, T., Kulikov, I., Golovneva, O., Yu, P., Yuan, W., Dwivedi-Yu, J., Pang, R. Y., Fazel-Zarandi, M., Weston, - J., an | no strategy produced a verified match |
| mismatch | 0.69 | exhausted | Wang, X., Lin, B., Liu, D., Chen, Y.-C., and Xu, C. Bridging Data Gaps in Diffusion Models with Adversarial NoiseBased T | Bridging resource gaps in cross-lingual sentiment analysis: adaptive self-alignm |
| mismatch | 0.68 | exhausted | Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., and Cao, Y. ReAct: Synergizing Reasoning and Acting in L | Large Language Models and Logical Reasoning |
