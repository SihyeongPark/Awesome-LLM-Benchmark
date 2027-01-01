# Long Context, Retrieval & RAG

[Back to README](../README.md)

Long-context comprehension, evidence retrieval, and grounded generation.

Year = reference year; publication may be later. An asterisk marks a reference not fully audited in this revision. Review details are in the [catalog data](../data/catalog.json) and [editorial policy](../docs/editorial-policy.md).

| Resource | Year | Evaluation focus | Source / status | Links |
| --- | --- | --- | --- | --- |
| QuestionnaireBench | 2027 | Grounded vendor security questionnaire answering, policy-section citation F1, and unanswerable hallucination refusal (360 questions, 4 synthetic policy packs) | Open Release \* | [GitHub](https://github.com/KUSHALPURIRI7/questionnairebench) / [Dataset](https://huggingface.co/datasets/4567kp/questionnairebench) / [Leaderboard](https://kushalpuriri7.github.io/questionnairebench/) |
| NoLiMa | 2025 | Long-context retrieval beyond literal matching | arXiv \* | [Paper / report](https://arxiv.org/abs/2502.05167) |
| T2-RAGBench | 2025 | Text-and-table QA over financial reports | EACL 2026 | [Paper / report](https://aclanthology.org/2026.eacl-long.8/) / [Project / data](https://t2ragbench.demo.hcds.uni-hamburg.de/) |
| LongBench v2 | 2024 | Long-context reasoning | ACL 2025 \* | [Paper / report](https://aclanthology.org/2025.acl-long.183/) / [Project / data](https://github.com/THUDM/LongBench) |
| RAGBench | 2024 | Component-level RAG quality | arXiv | [Paper / report](https://arxiv.org/abs/2407.11005) / [Project / data](https://huggingface.co/datasets/rungalileo/ragbench) |
| RAGTruth | 2024 | Unsupported and contradictory content in RAG outputs | ACL 2024 | [Paper / report](https://arxiv.org/abs/2401.00396) |
| RULER | 2024 | Synthetic long-context capability and effective context length | arXiv \* | [Paper / report](https://arxiv.org/abs/2404.06654) / [Project / data](https://github.com/NVIDIA/RULER) |
| LongBench | 2023 | Long-context understanding across tasks | ACL 2024 \* | [Paper / report](https://arxiv.org/abs/2308.14508) / [Project / data](https://github.com/THUDM/LongBench) |
| BEIR | 2021 | Heterogeneous information retrieval | NeurIPS 2021 | [Paper / report](https://arxiv.org/abs/2104.08663) / [Project / data](https://github.com/beir-cellar/beir) |
| KILT | 2020 | Knowledge-intensive tasks and evidence provenance | NAACL 2021 | [Paper / report](https://arxiv.org/abs/2009.02252) / [Project / data](https://ai.meta.com/tools/kilt) |
| HotpotQA | 2018 | Multi-hop QA with supporting facts | EMNLP 2018 \* | [Paper / report](https://aclanthology.org/D18-1259/) / [Project / data](https://hotpotqa.github.io/) |

## Interpretation and access notes

- **QuestionnaireBench:** 360 original security questionnaire items mapped to SOC 2, ISO 27001, GDPR, and DPDP; includes 72 unanswerable abstention tests and a zero-dependency scorer.
- **RAGTruth:** Preprint timestamp may fall on 2023-12-31; reference year 2024.
