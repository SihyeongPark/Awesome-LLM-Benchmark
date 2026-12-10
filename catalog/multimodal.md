# Multimodal & Document Understanding

[Back to README](../README.md)

Visual reasoning, document extraction, and multimodal tasks.

Year = reference year; publication may be later. An asterisk marks a reference not fully audited in this revision. Review details are in the [catalog data](../data/catalog.json) and [editorial policy](../docs/editorial-policy.md).

| Resource | Year | Evaluation focus | Source / status | Links |
| --- | --- | --- | --- | --- |
| Cross-Task Dissociation | 2026 | Visual perspective-taking and intention attribution | arXiv | [Paper / report](https://arxiv.org/abs/2608.00261) |
| DocuBench | 2026 | Schema-guided structured document extraction | Repository \* | [Code](https://github.com/DocuPipe/DocuBench) |
| lab-reading-bench | 2026 | Extraction of values, units, and flags from synthetic laboratory reports | Dataset card / archive | [Code (access unconfirmed)](https://github.com/caraulani/lab-reading-bench) / [Companion data](https://huggingface.co/datasets/lifefrom/lab-report-corpus) / [Archive](https://doi.org/10.5281/zenodo.24543314) |
| MMMU-Pro | 2024 | More demanding multimodal understanding | ACL 2025 \* | [Paper / report](https://aclanthology.org/2025.acl-long.736/) / [Project / data](https://github.com/MMMU-Benchmark/MMMU) |
| MathVista | 2023 | Mathematical reasoning in visual contexts | ICLR 2024 \* | [Paper / report](https://arxiv.org/abs/2310.02255) / [Project / data](https://mathvista.github.io/) |
| MMMU | 2023 | Multidisciplinary visual reasoning | CVPR 2024 \* | [Paper / report](https://arxiv.org/abs/2311.16502) / [Project / data](https://github.com/MMMU-Benchmark/MMMU) |
| ChartQA | 2022 | Chart interpretation and reasoning | Findings of ACL 2022 \* | [Paper / report](https://aclanthology.org/2022.findings-acl.177/) / [Project / data](https://github.com/vis-nlp/ChartQA) |
| DocVQA | 2020 | Visual document question answering | WACV 2021 \* | [Paper / report](https://arxiv.org/abs/2007.00398) / [Project / data](https://www.docvqa.org/) |

## Interpretation and access notes

- **Cross-Task Dissociation:** Original README claims EMNLP Findings; formal publication not independently confirmed in this review. Existing psychology tasks are adapted for VLM evaluation.
- **DocuBench:** No paper supplied; version and scoring implementation require review.
- **lab-reading-bench:** Dataset card confirms 4,000 synthetic reports and six conventions; repository access failed during review. Not clinical validation.
