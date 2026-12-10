# Revision Notes — 2026-12-10

[Back to README](../README.md)

## Scope and provenance

The source of this revision is the supplied 350-line README dated 2026-12-10. The earlier 338-line attachment is used only to identify the four additions. The public repository was inspected, but no commit or remote write was performed. The unmodified source is archived.

## Newly submitted resources in the December snapshot

| Resource | Disposition | Evidence |
| --- | --- | --- |
| Cross-Task Dissociation | Retain as an evaluation study, not a new dataset. Original EMNLP Findings claim remains unconfirmed. | [arXiv](https://arxiv.org/abs/2608.00261) |
| lab-reading-bench | Retain in document understanding; companion corpus and versioned archive confirmed. GitHub page could not be opened. | [Data card](https://huggingface.co/datasets/lifefrom/lab-report-corpus), [Zenodo](https://doi.org/10.5281/zenodo.24543314) |
| ESGenius | Retain in domain-specific evaluation; use proceedings and dataset links. | [EMNLP 2025](https://aclanthology.org/2025.emnlp-main.739/), [Data](https://huggingface.co/datasets/cy0307/ESGenius) |
| Procurement Bench | Retain as results/evaluation; public HF tables do not contain task inputs or keys. | [Results card](https://huggingface.co/datasets/ProcurementLab/procurement-bench-v1) |

## Corrections and normalization

| Original item | Change / reason | Reference or status |
| --- | --- | --- |
| BERT: NAACL 2018 | Preprint 2018, conference 2019; pretraining on BooksCorpus and Wikipedia, not GLUE/SQuAD. | [Paper](https://aclanthology.org/N19-1423/) |
| BART: ACL 2019; training BERT | Preprint 2019, ACL 2020; BERT is not a training corpus. | [Paper](https://aclanthology.org/2020.acl-main.703/) |
| T5: JMLR 2019 | Preprint 2019, JMLR 2020; C4 as primary pretraining corpus. | [Paper](https://jmlr.org/papers/v21/20-074.html) |
| ALBERT: ICLR 2019 | Separate preprint 2019 from ICLR 2020. | [Preprint](https://arxiv.org/abs/1909.11942) |
| DeBERTa: ICLR 2020 | Separate preprint 2020 from ICLR 2021. | [Paper](https://openreview.net/forum?id=XPZIaotutsD) |
| Switch Transformer: JMLR 2021 | Separate preprint 2021 from JMLR 2022. | [Paper](https://jmlr.org/papers/v23/21-0998.html) |
| DistilBERT training: Megatron-LM | Replace model-name-as-corpus claim; distinguish teacher model and data. | [Paper](https://arxiv.org/abs/1910.01108) |
| ELMo training lists downstream tasks | Separate 1B Word pretraining from downstream evaluation. | [Paper](https://arxiv.org/abs/1802.05365) |
| GPT-1 pretraining | BookCorpus; remove inherited 1BW claim. | [Paper](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) |
| ELETRA | Correct name to ELECTRA; do not call BERT and XLNet training datasets. | [Paper](https://openreview.net/forum?id=r1xMH1BtvB) |
| InstructGPT / ChatGPT | Separate training procedures from datasets; avoid unsupported product-data assertions. | [InstructGPT](https://arxiv.org/abs/2203.02155) |
| MULL | MMLU, 2020 preprint and ICLR 2021. | [Paper](https://arxiv.org/abs/2009.03300) |
| ARC | Distinguish AI2 ARC science QA from ARC-AGI grid reasoning. | [AI2](https://arxiv.org/abs/1803.05457), [ARC-AGI-2](https://arxiv.org/abs/2505.11831) |
| GLUE | 2018 preprint and ICLR 2019. | [Paper](https://arxiv.org/abs/1804.07461) |
| DROP: NACCL | Normalize venue to NAACL. | [Paper](https://aclanthology.org/N19-1246/) |
| SQuAD | Separate v1.1 and v2.0 references. | [v1](https://aclanthology.org/D16-1264/), [v2](https://aclanthology.org/P18-2124/) |
| SRL | Task/method reference, not a new standalone dataset. Original malformed repository path corrected; link still needs recheck. | [Paper](https://aclanthology.org/P17-1044/) |
| ROUGE | Move to metrics, not dataset suite. | [Paper](https://aclanthology.org/W04-1013/) |
| FEVER | Fact verification rather than generic extraction. | [Paper](https://aclanthology.org/N18-1074/) |
| MBPP | Move from reading comprehension to coding. | [Paper](https://arxiv.org/abs/2108.07732) |
| HellaSwag, SWAG, Story Cloze | Move from NLI to commonsense reasoning or narrative completion. | Cited source papers in catalog |
| RTE, MultiRC | Deduplicate category entries. | Original category index |
| Humanities, Social Science, STEM | Treat as subject domains, not independent datasets. | MMLU and related suites |
| NER | Retain as a task, with CoNLL-2003 as dataset. | Original category index |
| SecLens | Linked arXiv title differs from original README; use canonical source URL and concise focus. | [Paper](https://arxiv.org/abs/2604.01637) |
| ClawBench | Do not merge task counts from different paper/repository releases. | [Paper](https://arxiv.org/abs/2604.08523) |
| StructEval | 2025 preprint and 2026 revision; TMLR publication claim pending independent confirmation. | [Paper](https://arxiv.org/abs/2505.20139) |
| Framework support matrix | Preserve as legacy. TorchMetrics scoring is not equivalent to native dataset loading. | [TFDS](https://www.tensorflow.org/datasets/catalog/overview), [TorchMetrics](https://lightning.ai/docs/torchmetrics/stable/) |

These are selective corrections, not a full audit of every cited paper, model-training corpus or package version. The original text is preserved even where its claims are uncertain.

## Recent research additions verified against primary materials

- [ARC-AGI-3](https://arcprize.org/arc-agi/3): interaction, goal discovery and adaptive reasoning.
- [Terminal-Bench 4.0.0 revision 5](https://hub.harborframework.com/orgs/terminal-bench/datasets/terminal-bench/latest/readme): published November 3, 2026; the catalog records 66 tasks for that snapshot.
- [SWE-sweep](https://swesweep.com/): repository-level bug discovery and repair; November 2 update.
- [SkillsBench 1.1](https://www.skillsbench.ai/blogs/skillsbench-1-1): 87 tasks; paired with/without skills evaluation.
- [APEX-Agents 1.1](https://www.mercor.com/blog/introducing-apex-agents-1-1/): revised professional workflows and grading.
- [LifeVal](https://openai.com/index/lifeval/): everyday personalized agent tasks; November 2 announcement.
- [MLPerf results](https://results.mlcommons.org/): Endpoints v1.0 portal snapshot dated December 2, 2026; Training v6.1 dated November 16.
- [SWE-bench Verified audit](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) and [SWE-bench Pro audit](https://openai.com/index/separating-signal-from-noise-coding-evaluations/): retain benchmarks, but record documented limitations.

## Remaining review work

1. Confirm formal venue for Cross-Task Dissociation and StructEval.
2. Confirm full repository access, release tags, licenses, and runnable evaluation setup for repository-only submissions (including YYLO, WebsiteBench and DocuBench).
3. Audit historical training and evaluation columns against each model paper. The normalized historical table is not a certified dataset inventory.
4. Recheck external URLs and version-specific framework compatibility. Only selected primary references were accessed during this revision; a URL-format check is not a network check.
5. Review the remaining category-only historical references and data availability before using them in experiments. No benchmark execution or score reproduction was attempted.
6. The existing repository logo is referenced at `resources/logo.png`; this update does not replace the asset or change the repository license. The original archived file intentionally retains its original relative logo path.
