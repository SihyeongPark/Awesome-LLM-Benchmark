# Metrics & Evaluation Methods

[Back to README](../README.md)

Scoring methods and task references, not standalone benchmark datasets.

Year = reference year; publication may be later. An asterisk marks a reference not fully audited in this revision. Review details are in the [catalog data](../data/catalog.json) and [editorial policy](../docs/editorial-policy.md).

| Resource | Year | Evaluation focus | Source / status | Links |
| --- | --- | --- | --- | --- |
| SRL | 2017 | Semantic role labeling method using CoNLL task data | ACL 2017 \* | [Paper / report](https://aclanthology.org/P17-1044.pdf) / [Code](https://github.com/luheng/deep_srl) |
| ROUGE | 2004 | Lexical overlap for summarization | ACL workshop 2004 \* | [Paper / report](https://aclanthology.org/W04-1013.pdf) / [Code](https://github.com/google-research/google-research/tree/master/rouge) |
| BERTScore | — | Semantic similarity of generated text | Metric / method \* | [Project / data](https://arxiv.org/abs/1904.09675) |
| BLEU | — | Translation n-gram precision | Metric / method \* | [Project / data](https://aclanthology.org/P02-1040/) |
| Exact match / F1 | — | Answer and token-overlap scoring | Metric / method \* | [Project / data](https://rajpurkar.github.io/SQuAD-explorer/) |
| pass@k | — | At least one correct sample in k generated attempts | Metric / method \* | [Project / data](https://arxiv.org/abs/2107.03374) |
| pass^k | — | All k repeated trials succeed | Metric / method \* | [Project / data](https://arxiv.org/abs/2406.12045) |
| Perplexity | — | Exponentiated mean negative log-likelihood | Metric / method \* | [Project / data](https://huggingface.co/docs/transformers/perplexity) |
| SacreBLEU | — | Reproducible BLEU calculation | Metric / method \* | [Project / data](https://github.com/mjpost/sacrebleu) |

## Interpretation and access notes

- **SRL:** The cited 2017 paper is a method, not a new benchmark named SRL.
- **ROUGE:** Not a dataset or benchmark suite.
- **BERTScore:** Metric / method
- **BLEU:** Metric / method
- **Exact match / F1:** Metric / method
- **pass@k:** Metric / method
- **pass^k:** Metric / method
- **Perplexity:** Metric / method
- **SacreBLEU:** Metric / method
