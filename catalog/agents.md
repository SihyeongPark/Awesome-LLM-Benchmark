# Agents, Tools & Professional Work

[Back to README](../README.md)

Tool calling, browsing, computer use, multi-agent and real-world workflows.

Year = reference year; publication may be later. An asterisk marks a reference not fully audited in this revision. Review details are in the [catalog data](../data/catalog.json) and [editorial policy](../docs/editorial-policy.md).

| Resource | Year | Evaluation focus | Source / status | Links |
| --- | --- | --- | --- | --- |
| APEX-Agents | 2026 | Cross-application professional workflows | Project report | [Paper / report](https://www.mercor.com/blog/introducing-apex-agents/) / [Project / data](https://www.mercor.com/blog/introducing-apex-agents-1-1/) |
| Asha AI Arena | 2026 | Writing game-playing programs and improving them from match results | Project report \* | [Project](https://ashaarena.com/ai-arena/) / [Data](https://ashaarena.com/ai-arena/llms.txt) |
| ClawBench | 2026 | Everyday online tasks executed by agents | arXiv | [Paper / report](https://arxiv.org/abs/2604.08523) / [Code](https://github.com/TIGER-AI-Lab/ClawBench) |
| DeFi Bench | 2026 | Frontier AI models managing real capital onchain across DeFi portfolios | Project report \* | [Project](https://defi-bench.com) / [Methodology](https://defi-bench.com/methodology) |
| LifeVal | 2026 | Personalized everyday agent tasks | Project report | [Paper / report](https://openai.com/index/lifeval/) |
| PerspectiveGap | 2026 | Multi-agent prompt orchestration and role-information assignment | arXiv | [Paper / report](https://arxiv.org/abs/2606.08878) / [Code](https://github.com/WhymustIhaveaname/PerspectiveGap) |
| SkillsBench | 2026 | Paired agent evaluation with and without skills | Project / paper | [Paper / report](https://www.microsoft.com/en-us/research/publication/skillsbench-benchmarking-how-well-agent-skills-work-across-diverse-tasks/) / [Project / data](https://www.skillsbench.ai/blogs/skillsbench-1-1) |
| Word Spies | 2026 | Cooperative clue generation and guessing | Dataset card \* | [Paper / report](https://huggingface.co/datasets/daluan/word-spies-llm-benchmark) / [Dataset](https://huggingface.co/datasets/daluan/word-spies-llm-benchmark) |
| YYLO Benchmark | 2026 | Repeated agent-run evaluation with retained execution evidence | Repository \* | [Code](https://github.com/yylo-dev/yylo-benchmark) |
| BrowseComp | 2025 | Difficult open-web information discovery | Project report \* | [Paper / report](https://openai.com/index/browsecomp/) |
| GDPval | 2025 | Quality of professional digital deliverables | Project report | [Paper / report](https://openai.com/index/gdpval/) / [Project / data](https://evals.openai.com/) |
| Tau2-bench | 2025 | Dual-control conversational agents | arXiv \* | [Paper / report](https://arxiv.org/abs/2506.07982) / [Project / data](https://github.com/sierra-research/tau2-bench) |
| Terminal-Bench | 2025 | Terminal-based task completion | Project / paper | [Project / data](https://hub.harborframework.com/orgs/terminal-bench/datasets/terminal-bench/latest/readme) |
| BFCL | 2024 | Function calling and multi-turn tool use | ICML 2025 \* | [Paper / report](https://proceedings.mlr.press/v267/patil25a.html) / [Project / data](https://github.com/ShishirPatil/gorilla) |
| OSWorld | 2024 | Desktop and computer-use task execution | NeurIPS 2024 \* | [Paper / report](https://arxiv.org/abs/2404.07972) / [Project / data](https://github.com/xlang-ai/OSWorld) |
| Tau-bench | 2024 | Policy-constrained tool-agent-user interaction | arXiv \* | [Paper / report](https://arxiv.org/abs/2406.12045) / [Project / data](https://github.com/sierra-research/tau-bench) |
| AgentBench | 2023 | Agent interaction across environments | ICLR 2024 \* | [Paper / report](https://arxiv.org/abs/2308.03688) / [Project / data](https://github.com/THUDM/AgentBench) |
| GAIA | 2023 | General assistant tasks with tools and reasoning | ICLR 2024 | [Paper / report](https://arxiv.org/abs/2311.12983) / [Project / data](https://huggingface.co/datasets/gaia-benchmark/GAIA) |
| WebArena | 2023 | Stateful web interaction | ICLR 2024 | [Paper / report](https://arxiv.org/abs/2307.13854) / [Project / data](https://github.com/web-arena-x/webarena) |

## Interpretation and access notes

- **APEX-Agents:** Version 1.1 updates tasks and grading.
- **Asha AI Arena:** Models write JavaScript bots for four games (Age of Empires II in a re-creation of its rules, Texas Hold'em, 8-ball, a tank game) and rewrite them after each round. Ratings with 95% ranges; prompts, bots, rated matches and the rating script are public. Built mostly by one of the ranked models.
- **ClawBench:** Paper and repository versions may differ; do not combine task counts.
- **DeFi Bench:** Live onchain benchmark built by Dialectic and powered by Orbit MCP, MakinaX and Venice. Eight frontier AI models each manage $1,000 of real capital across Base, Ethereum and HyperEVM; portfolios are valued hourly from onchain state and ranked in two-week sprints. Public leaderboard and methodology; no public task dataset.
- **LifeVal:** Public report does not imply full public task access.
- **SkillsBench:** v1.1 has 87 tasks; compare matched harnesses.
- **Word Spies:** Judge-dependent game score; not a general agent capability index.
- **YYLO Benchmark:** Repository-only entry; independent validity not established.
- **BrowseComp:** Record browser and search tools.
- **GDPval:** Gold public subset differs from full set.
- **Tau2-bench:** Specify domain and grading revision.
- **Terminal-Bench:** 4.0.0 rev. 5 published 2026-11-03; 66 tasks at that snapshot.
- **BFCL:** Pin BFCL version.
- **OSWorld:** Pin OS images and task versions.
- **Tau-bench:** Report pass^k and repeat count.
- **WebArena:** Pin environment and grader.
