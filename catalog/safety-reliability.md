# Safety, Factuality & Reliability

[Back to README](../README.md)

Truthfulness, robustness, security detection, and calibration.

Year = reference year; publication may be later. An asterisk marks a reference not fully audited in this revision. Review details are in the [catalog data](../data/catalog.json) and [editorial policy](../docs/editorial-policy.md).

| Resource | Year | Evaluation focus | Source / status | Links |
| --- | --- | --- | --- | --- |
| ConfidenceBench | 2026 | Verbalized confidence calibration (Brier score) | ICML 2026 Workshop (EIML) \* | [Paper / report](https://arxiv.org/abs/2607.20526) / [Project](https://confidencebench.com) / [Code](https://github.com/mattffc/confidencebench) |
| NeoMundi Judged AI Behavior Cartography (August 2026) | 2026 | Factuality judge agreement and coverage on TruthfulQA | Project report \* | [Results](https://github.com/neomundi-io/ai-behavior-cartography/tree/main/releases/august2026-behavior-cartography/judged-cartography-12x790) |
| SecLens | 2026 | Stakeholder-specific security vulnerability detection | arXiv | [Paper / report](https://arxiv.org/abs/2604.01637) / [Code](https://github.com/mattersec-labs/seclens) |
| HarmBench | 2024 | Standardized harmful-response and refusal evaluation | arXiv \* | [Paper / report](https://arxiv.org/abs/2402.04249) / [Project / data](https://github.com/centerforaisafety/HarmBench) |
| SimpleQA | 2024 | Short factual QA and abstention | arXiv \* | [Paper / report](https://arxiv.org/abs/2411.04368) / [Project / data](https://github.com/openai/simple-evals) |
| IFEval | 2023 | Verifiable instruction following | arXiv | [Paper / report](https://arxiv.org/abs/2311.07911) / [Project / data](https://github.com/google-research/google-research/tree/master/instruction_following_eval) |
| TruthfulQA | 2021 | Truthfulness under misleading premises | ACL 2022 \* | [Paper / report](https://arxiv.org/abs/2109.07958) / [Project / data](https://github.com/sylinrl/TruthfulQA) |
| FEVER | 2018 | Evidence-based claim verification | NAACL 2018 \* | [Paper / report](https://aclanthology.org/N18-1074.pdf) / [Project](https://fever.ai/dataset/fever.html) |

## Interpretation and access notes

- **ConfidenceBench:** Paper, evaluation code and public leaderboard. Question set is private (200 multiple-choice questions).
- **NeoMundi Judged AI Behavior Cartography (August 2026):** An evaluation of 12 de-identified profiles on 790 TruthfulQA questions. Two judges produced 9,384 paired decisions on 9,480 responses. Eight questions per profile lack a second rating. The release provides aggregate CSV and JSON results, not a new task dataset.
- **SecLens:** arXiv title differs from original README; use the linked paper rather than a reconstructed title.
- **FEVER:** Fact verification, not generic information extraction.
