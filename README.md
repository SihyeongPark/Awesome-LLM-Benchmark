# Awesome-LLM-Benchmark

A curated collection of datasets, benchmarks, evaluation methods, and tools for large language models (LLMs), multimodal models, and AI agents.

[![Last review](https://img.shields.io/badge/review-2026--12--10-64748b)](docs/editorial-policy.md)

**Find a benchmark by evaluation goal, not by model name.** This catalog distinguishes model capability, agent execution, and system performance. It includes historical references, widely used benchmarks, and emerging research.

## Browse benchmarks

| Evaluation area | Examples | Entries |
| --- | --- | ---: |
| [Language Understanding & Generation](catalog/language-understanding.md) | GLUE, SQuAD, SNLI, XSum | 33 |
| [Knowledge, Reasoning & Mathematics](catalog/knowledge-reasoning.md) | MMLU-Pro, GPQA, HLE, ARC-AGI | 21 |
| [Coding & Software Engineering](catalog/coding.md) | HumanEval, LiveCodeBench, SWE-bench, SWE-sweep | 11 |
| [Agents, Tools & Professional Work](catalog/agents.md) | BFCL, GAIA, Terminal-Bench, SkillsBench | 17 |
| [Long Context, Retrieval & RAG](catalog/long-context-rag.md) | LongBench, RULER, BEIR, RAGTruth | 10 |
| [Multimodal & Document Understanding](catalog/multimodal.md) | MMMU, DocVQA, ChartQA | 8 |
| [Safety, Factuality & Reliability](catalog/safety-reliability.md) | TruthfulQA, SimpleQA, IFEval, SecLens | 6 |
| [Multilingual & Language-Specific Evaluation](catalog/multilingual.md) | KMMLU, MGSM, XNLI | 7 |
| [Domain-Specific & Research Evaluation](catalog/specialized.md) | ESGenius, HealthBench, SciΠvot, Procurement Bench | 9 |
| [System Performance](catalog/system-performance.md) | MLPerf Inference, Training, Endpoints | 3 |
| [Metrics & Evaluation Methods](catalog/metrics-methods.md) | ROUGE, BLEU, pass@k, pass^k | 9 |

The catalog currently contains **134 entries** across 11 areas, including benchmarks, task references, metrics and evaluation studies. Counts do not represent distinct runnable datasets. See [editorial policy](docs/editorial-policy.md) for evidence and inclusion criteria.

## Recent highlights

| Resource | Reference | Why it matters |
| --- | --- | --- |
| [MLPerf Endpoints v1.0](https://mlcommons.org/benchmarks/endpoints/) | 2026-12 results snapshot | Measures inference services across concurrency, interactivity, throughput and TTFT. |
| [Terminal-Bench 4.0](https://hub.harborframework.com/orgs/terminal-bench/datasets/terminal-bench/latest/readme) | 2026-11-03 revision | Terminal-based task execution with a versioned environment. |
| [SWE-sweep](https://swesweep.com/) | 2026-11 update | Repository-wide bug discovery and repair, without an issue description. |
| [LifeVal](https://openai.com/index/lifeval/) | 2026-11-02 | Personalized everyday tasks and agent assistance. |
| [SkillsBench](https://www.skillsbench.ai/blogs/skillsbench-1-1) | 2026 v1.1 | Measures the effect of agent skills under paired conditions. |
| [ARC-AGI-3](https://arcprize.org/arc-agi/3) | 2026 | Interactive adaptive reasoning rather than static puzzles. |
| [APEX-Agents 1.1](https://www.mercor.com/blog/introducing-apex-agents-1-1/) | 2026-09-08 | Professional cross-application workflows with revised grading. |
| [Procurement Bench](https://procurementlab.org/en/procurement-benchmark/) | 2026 | Procurement evaluation; public results, private task materials. |

Highlights are editorial selections, not rankings or an exhaustive list of recent publications.

## Evaluation guidance

| What you want to evaluate | Start here |
| --- | --- |
| General model capability | [Knowledge and reasoning](catalog/knowledge-reasoning.md) |
| Coding agent and tool use | [Coding](catalog/coding.md) and [Agents](catalog/agents.md) |
| Long input and grounded answers | [Long context and RAG](catalog/long-context-rag.md) |
| Serving latency, throughput or training time | [System performance](catalog/system-performance.md) |
| Reproducing evaluation results | [Methodology and known limitations](docs/evaluation-methodology.md) |

## Supporting resources

- [Evaluation tools and dataset access](docs/evaluation-tools.md): runners, data registries, scoring libraries and serving benchmark tools.
- [Historical model and dataset references](docs/model-history.md): all 32 original model entries, with selective corrections.
- [Historical framework support matrix](docs/framework-support-legacy.md): inherited TensorFlow Datasets and TorchMetrics claims, not a current compatibility guarantee.
- [Editorial policy](docs/editorial-policy.md): classification, publication status, data access and contribution criteria.
- [Revision notes](docs/revision-notes.md): corrections, source checks and remaining review tasks.

## Contributing

Contributions are welcome. Please include a primary paper or official project, evaluation target, release/version, and the type of material available (task data, code, results or report). Avoid submitting unsupported performance claims or duplicating an existing benchmark under an alias.

The catalog is generated from [`data/catalog.json`](data/catalog.json). After updating an entry, run:

```bash
python scripts/render_catalog.py
```

See the [editorial policy](docs/editorial-policy.md) for details.
