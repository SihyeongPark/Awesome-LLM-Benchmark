# Knowledge, Reasoning & Mathematics

[Back to README](../README.md)

General knowledge, scientific reasoning, mathematics, and abstract reasoning.

Year = reference year; publication may be later. An asterisk marks a reference not fully audited in this revision. Review details are in the [catalog data](../data/catalog.json) and [editorial policy](../docs/editorial-policy.md).

| Resource | Year | Evaluation focus | Source / status | Links |
| --- | --- | --- | --- | --- |
| ARC-AGI-3 | 2026 | Interactive goal discovery and adaptive reasoning | Technical report / project | [Project / data](https://arcprize.org/arc-agi/3) |
| ARC-AGI-2 | 2025 | Abstract reasoning with upgraded grid tasks | Technical report | [Paper / report](https://arxiv.org/abs/2505.11831) / [Project / data](https://arcprize.org/arc-agi/2) |
| Humanity's Last Exam (HLE) | 2025 | Difficult expert academic questions | Nature 2026 \* | [Paper / report](https://arxiv.org/abs/2501.14249) / [Project / data](https://lastexam.ai/) |
| FrontierMath | 2024 | Advanced expert-authored mathematics | arXiv \* | [Paper / report](https://arxiv.org/abs/2411.04872) / [Project / data](https://epoch.ai/frontiermath) |
| LiveBench | 2024 | Refreshable objective evaluation tasks | Project / paper \* | [Paper / report](https://arxiv.org/abs/2406.19314) / [Project / data](https://github.com/LiveBench/LiveBench) |
| MMLU-Pro | 2024 | Harder multidisciplinary knowledge and reasoning | arXiv \* | [Paper / report](https://arxiv.org/abs/2406.01574) / [Project / data](https://github.com/TIGER-AI-Lab/MMLU-Pro) |
| GPQA / GPQA Diamond | 2023 | Expert-written science questions | COLM 2024 \* | [Paper / report](https://arxiv.org/abs/2311.12022) / [Project / data](https://github.com/idavidrein/gpqa) |
| BIG-bench | 2022 | Broad language-model capabilities across many tasks | arXiv \* | [Paper / report](https://arxiv.org/pdf/2206.04615.pdf) / [Code](https://github.com/google/BIG-bench) |
| BIG-Bench Hard (BBH) | 2022 | Challenging subset of BIG-bench tasks | arXiv \* | [Paper / report](https://arxiv.org/abs/2210.09261) / [Project / data](https://github.com/suzgunmirac/BIG-Bench-Hard) |
| GSM8K | 2021 | Grade-school mathematical word problems | arXiv \* | [Paper / report](https://arxiv.org/pdf/2110.14168.pdf) / [Code](https://github.com/openai/grade-school-math) |
| MATH | 2021 | Competition mathematics | NeurIPS 2021 \* | [Paper / report](https://arxiv.org/pdf/2103.03874.pdf) / [Code](https://github.com/hendrycks/math/) |
| MMLU | 2020 | Multidisciplinary knowledge and problem solving | ICLR 2021 \* | [Paper / report](https://arxiv.org/abs/2009.03300) / [Code](https://github.com/hendrycks/test) |
| ARC-AGI-1 | 2019 | Abstract grid transformation and rule induction | arXiv | [Paper / report](https://arxiv.org/pdf/1911.01547.pdf) / [Code](https://github.com/fchollet/ARC/) |
| COPA | 2019 | Causal commonsense alternatives | SuperGLUE reference \* | [Paper / report](https://arxiv.org/abs/1905.00537) |
| DROP | 2019 | Discrete reasoning over passages | NAACL 2019 \* | [Paper / report](https://aclanthology.org/N19-1246.pdf) / [Code](https://github.com/allenai/allennlp-models#tasks-and-components) |
| HellaSwag | 2019 | Commonsense sentence completion | ACL 2019 \* | [Paper / report](https://aclanthology.org/P19-1472.pdf) / [Code](https://github.com/rowanz/hellaswag) |
| PIQA | 2019 | Physical commonsense reasoning | AAAI 2020 \* | [Paper / report](https://arxiv.org/pdf/1911.11641.pdf) / [Project](https://yonatanbisk.com/piqa/) |
| WinoGrande | 2019 | Commonsense pronoun resolution | AAAI 2020 \* | [Paper / report](https://arxiv.org/pdf/1907.10641.pdf) / [Code](https://github.com/allenai/winogrande) |
| AI2 ARC (Easy / Challenge) | 2018 | Grade-school science question answering | arXiv | [Paper / report](https://arxiv.org/abs/1803.05457) / [Project / data](https://huggingface.co/datasets/allenai/ai2_arc) |
| OpenBookQA | 2018 | Science QA and commonsense reasoning | EMNLP 2018 \* | [Paper / report](https://aclanthology.org/D18-1260.pdf) / [Code](https://github.com/allenai/OpenBookQA) |
| SWAG | 2018 | Grounded commonsense inference | EMNLP 2018 \* | [Paper / report](https://aclanthology.org/D18-1009/) / [Project](https://rowanzellers.com/swag/) |

## Interpretation and access notes

- **ARC-AGI-3:** Record harness and efficiency scoring; distinct from static ARC tasks.
- **ARC-AGI-2:** Record split and inference budget.
- **Humanity's Last Exam (HLE):** Specify tool access and question subset.
- **FrontierMath:** Record tier and access conditions.
- **LiveBench:** Pin release date.
- **MMLU-Pro:** Do not compare raw accuracy directly to MMLU.
- **GPQA / GPQA Diamond:** Specify full vs Diamond subset.
- **BIG-bench:** Do not conflate task counts across versions.
- **MMLU:** Corrected name; first preprint 2020.
- **ARC-AGI-1:** Distinct from AI2 ARC (science QA).
- **COPA:** Suite reference year.
- **AI2 ARC (Easy / Challenge):** Not ARC-AGI.
- **SWAG:** Not a general NLI dataset.
