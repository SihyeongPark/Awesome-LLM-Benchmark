# Language Understanding & Generation

[Back to README](../README.md)

Classical NLP tasks, question answering, and language generation.

Year = reference year; publication may be later. An asterisk marks a reference not fully audited in this revision. Review details are in the [catalog data](../data/catalog.json) and [editorial policy](../docs/editorial-policy.md).

| Resource | Year | Evaluation focus | Source / status | Links |
| --- | --- | --- | --- | --- |
| StayLocal | 2026 | Open-book field extraction with evidence spans and abstention | GitHub repository (no paper) \* | [Project](https://github.com/Mine-FNL/staylocal) / [Data](https://github.com/Mine-FNL/staylocal/blob/main/data/test.jsonl) / [Scorer](https://github.com/Mine-FNL/staylocal/blob/main/evaluate.py) |
| ANLI | 2020 | Adversarial natural language inference | ACL 2020 \* | [Paper / report](https://aclanthology.org/2020.acl-main.441.pdf) / [Code](https://github.com/facebookresearch/anli) |
| CoQA | 2019 | Conversational reading comprehension | TACL 2019 \* | [Paper / report](https://aclanthology.org/Q19-1016.pdf) / [Project](https://stanfordnlp.github.io/coqa/) |
| Natural Questions (NQ) | 2019 | Open-domain QA from real queries | TACL 2019 \* | [Paper / report](https://aclanthology.org/Q19-1026.pdf) / [Project](https://ai.google.com/research/NaturalQuestions/dataset) |
| SuperGLUE | 2019 | Challenging natural language understanding suite | NeurIPS 2019 \* | [Paper / report](https://arxiv.org/abs/1905.00537) / [Code](https://github.com/nyu-mll/jiant) |
| AX (GLUE) | 2018/2019 | Diagnostic natural language inference | GLUE / SuperGLUE reference \* | [Paper / report](https://arxiv.org/abs/1804.07461) |
| BoolQ | 2018/2019 | Yes/no question answering | GLUE / SuperGLUE reference \* | [Paper / report](https://arxiv.org/abs/1905.00537) |
| CB | 2018/2019 | Textual entailment with embedded clauses | GLUE / SuperGLUE reference \* | [Paper / report](https://arxiv.org/abs/1905.00537) |
| CoLA | 2018/2019 | Linguistic acceptability | GLUE / SuperGLUE reference \* | [Paper / report](https://arxiv.org/abs/1804.07461) |
| GLUE | 2018 | Multi-task natural language understanding | ICLR 2019 \* | [Paper / report](https://openreview.net/pdf?id=rJ4km2R5t7) / [Code](https://github.com/nyu-mll/GLUE-baselines) |
| MNLI | 2018/2019 | Multi-genre natural language inference | GLUE / SuperGLUE reference \* | [Paper / report](https://arxiv.org/abs/1804.07461) |
| MRPC | 2018/2019 | Paraphrase identification | GLUE / SuperGLUE reference \* | [Paper / report](https://arxiv.org/abs/1804.07461) |
| MultiRC | 2018/2019 | Multi-sentence reading comprehension | GLUE / SuperGLUE reference \* | [Paper / report](https://arxiv.org/abs/1905.00537) |
| QNLI | 2018/2019 | Question-answering natural language inference | GLUE / SuperGLUE reference \* | [Paper / report](https://arxiv.org/abs/1804.07461) |
| QQP | 2018/2019 | Duplicate question identification | GLUE / SuperGLUE reference \* | [Paper / report](https://arxiv.org/abs/1804.07461) |
| QuAC | 2018 | Information-seeking conversational QA | EMNLP 2018 \* | [Paper / report](https://aclanthology.org/D18-1241.pdf) / [Project](https://quac.ai/) |
| ReCoRD | 2018/2019 | Commonsense reading comprehension | GLUE / SuperGLUE reference \* | [Paper / report](https://arxiv.org/abs/1905.00537) |
| RTE | 2018/2019 | Recognizing textual entailment | GLUE / SuperGLUE reference \* | [Paper / report](https://arxiv.org/abs/1804.07461) |
| SciTail | 2018 | Science-domain textual entailment | AAAI 2018 \* | [Paper / report](http://ai2-website.s3.amazonaws.com/publications/scitail-aaai-2018_cameraready.pdf) / [Code](https://github.com/allenai/scitail) |
| STS-B | 2018/2019 | Semantic textual similarity | GLUE / SuperGLUE reference \* | [Paper / report](https://arxiv.org/abs/1804.07461) |
| WiC | 2018/2019 | Word-sense disambiguation | GLUE / SuperGLUE reference \* | [Paper / report](https://arxiv.org/abs/1905.00537) |
| WNLI | 2018/2019 | Winograd-style natural language inference | GLUE / SuperGLUE reference \* | [Paper / report](https://arxiv.org/abs/1804.07461) |
| WSC | 2018/2019 | Winograd schema coreference | GLUE / SuperGLUE reference \* | [Paper / report](https://arxiv.org/abs/1905.00537) |
| XSum | 2018 | Single-sentence abstractive summarization | EMNLP 2018 \* | [Paper / report](https://aclanthology.org/D18-1206.pdf) / [Code](https://github.com/EdinburghNLP/XSum/tree/master/XSum-Dataset) |
| CNN/DailyMail | 2017 | News article summarization | ACL 2017 \* | [Paper / report](https://aclanthology.org/P17-1099.pdf) / [Code](https://github.com/abisee/cnn-dailymail) |
| RACE | 2017 | Exam-style reading comprehension | EMNLP 2017 \* | [Paper / report](https://aclanthology.org/D17-1082.pdf) / [Code](https://github.com/qizhex/RACE_AR_baselines) |
| TriviaQA | 2017 | Evidence-based question answering | ACL 2017 \* | [Paper / report](https://aclanthology.org/P17-1147.pdf) / [Code](https://github.com/mandarjoshi90/triviaqa) |
| LAMBADA | 2016 | Discourse-dependent final-word prediction | ACL 2016 \* | [Paper / report](https://aclanthology.org/P16-1144.pdf) / [Data](https://zenodo.org/record/2630551) |
| SQuAD v1.1 / v2.0 | 2016/2018 | Extractive QA; v2 includes unanswerable questions | EMNLP 2016 / ACL 2018 \* | [Paper / report](https://aclanthology.org/D16-1264/) / [v2 paper](https://aclanthology.org/P18-2124/) / [Project](https://rajpurkar.github.io/SQuAD-explorer/) |
| Story Cloze | 2016 | Commonsense narrative completion | NAACL 2016 \* | [Paper / report](https://aclanthology.org/N16-1098.pdf) / [Project](https://cs.rochester.edu/nlp/rocstories/) |
| SNLI | 2015 | Natural language inference | EMNLP 2015 \* | [Paper / report](https://aclanthology.org/D15-1075.pdf) |
| SST / SST-2 | 2013 | Fine-grained and binary sentiment classification | EMNLP 2013 \* | [Paper / report](https://aclanthology.org/D13-1170.pdf) / [Project](https://nlp.stanford.edu/sentiment/) |
| IMDb (Large Movie Review Dataset) | 2011 | Binary movie-review sentiment classification | ACL 2011 \* | [Paper / report](https://aclanthology.org/P11-1015.pdf) / [Project](http://ai.stanford.edu/~amaas/data/sentiment/) |
| CoNLL-2003 | 2003 | Named entity recognition | CoNLL 2003 workshop \* | [Paper / report](https://aclanthology.org/W03-0419.pdf) |

## Interpretation and access notes

- **StayLocal:** Repository-hosted benchmark, submitted by its author. 140-row test split across seven subsets and four difficulty levels; an instance counts as correct only when every gold field matches, every evidence span occurs in the document and every abstain field stays empty. MIT licence, dependency-free scorer, eval.yaml for Hugging Face Hub registration. No paper and no published model results.
- **AX (GLUE):** Suite reference year, not the original task release year.
- **BoolQ:** Suite reference year, not the original task release year.
- **CB:** Suite reference year, not the original task release year.
- **CoLA:** Suite reference year, not the original task release year.
- **GLUE:** First paper 2018; ICLR publication 2019.
- **MNLI:** Suite reference year, not the original task release year.
- **MRPC:** Suite reference year, not the original task release year.
- **MultiRC:** Suite reference year, not the original task release year.
- **QNLI:** Suite reference year, not the original task release year.
- **QQP:** Suite reference year, not the original task release year.
- **ReCoRD:** Suite reference year, not the original task release year.
- **RTE:** Suite reference year, not the original task release year.
- **STS-B:** Suite reference year, not the original task release year.
- **WiC:** Suite reference year, not the original task release year.
- **WNLI:** Suite reference year, not the original task release year.
- **WSC:** Suite reference year, not the original task release year.
- **CNN/DailyMail:** 2017 refers to the cited summarization paper, not necessarily the first dataset release.
- **Story Cloze:** Access and evaluation split should be checked; do not label unavailable without evidence.
