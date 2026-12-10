# Domain-Specific & Research Evaluation

[Back to README](../README.md)

Scientific, healthcare, legal, ESG, and other specialized assessments.

Year = reference year; publication may be later. An asterisk marks a reference not fully audited in this revision. Review details are in the [catalog data](../data/catalog.json) and [editorial policy](../docs/editorial-policy.md).

| Resource | Year | Evaluation focus | Source / status | Links |
| --- | --- | --- | --- | --- |
| Procurement Bench | 2026 | Long procurement tasks across contract management, negotiation and tenders | Project report | [Project](https://procurementlab.org/en/procurement-benchmark/) / [Results](https://huggingface.co/datasets/ProcurementLab/procurement-bench-v1) / [Repository](https://github.com/procurementlab/procurement-bench) |
| REFUTE | 2026 | Scientific critique and epistemic calibration | Dataset card \* | [Paper / report](https://huggingface.co/datasets/BGPT-OFFICIAL/refute/blob/main/TECHNICAL_REPORT.md) / [Dataset](https://huggingface.co/datasets/BGPT-OFFICIAL/refute) |
| SciΠvot | 2026 | Research judgment at consequential agent decision points | arXiv | [Paper / report](https://arxiv.org/abs/2610.21082) / [Code](https://github.com/AutoResearch-Factory/SciPIvot) |
| ESGenius | 2025 | Source-grounded ESG and sustainability QA | EMNLP 2025 | [Paper / report](https://aclanthology.org/2025.emnlp-main.739/) / [Code](https://github.com/ANGEL-NTU/ESGenius) / [Data](https://huggingface.co/datasets/cy0307/ESGenius) |
| HealthBench | 2025 | Health-related conversational responses | Project report \* | [Paper / report](https://openai.com/index/healthbench/) |
| PaperBench | 2025 | Reproduction of machine learning research | Project / paper \* | [Paper / report](https://openai.com/index/paperbench/) |
| MLE-bench | 2024 | Machine learning engineering competitions | Project / paper \* | [Paper / report](https://arxiv.org/abs/2410.07095) / [Project / data](https://github.com/openai/mle-bench) |
| LegalBench | 2023 | Legal reasoning tasks | NeurIPS 2023 \* | [Paper / report](https://arxiv.org/abs/2308.11462) / [Project / data](https://github.com/HazyResearch/legalbench) |
| MedQA | 2020 | Medical exam question answering | arXiv \* | [Paper / report](https://arxiv.org/abs/2009.13081) / [Project / data](https://github.com/jind11/MedQA) |

## Interpretation and access notes

- **Procurement Bench:** V1 has 12 tasks; source files, prompts and answer keys are not public. Public result tables are not a runnable task dataset.
- **REFUTE:** Publisher-provided resource; peer-review status not established.
- **ESGenius:** 1,136 questions; 231 reference documents. Zero-shot and RAG conditions.
- **HealthBench:** Not a substitute for clinical evaluation.
- **PaperBench:** Pin paper subset and resource budget.
- **MedQA:** Not clinical certification.
