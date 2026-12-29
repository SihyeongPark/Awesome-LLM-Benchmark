# Coding & Software Engineering

[Back to README](../README.md)

Program synthesis, repository work, and executable code tasks.

Year = reference year; publication may be later. An asterisk marks a reference not fully audited in this revision. Review details are in the [catalog data](../data/catalog.json) and [editorial policy](../docs/editorial-policy.md).

| Resource | Year | Evaluation focus | Source / status | Links |
| --- | --- | --- | --- | --- |
| gpuemu-corpus | 2026 | Whether the one-shape allclose check in kernel benchmarks catches LLM-style GPU kernel bugs | arXiv \* | [Paper / report](https://arxiv.org/abs/2606.20128) / [Code](https://github.com/skelf-labs/gpuemu-corpus) / [Checker](https://github.com/skelf-labs/gpuemu) |
| rattle-llm-eval | 2026 | Rattle code generation with a machine-checked proof | Repository \* | [Code](https://github.com/EricFinland/rattle-llm-eval) |
| SafeSight Fresh Bug-Fix | 2026 | Whether coding agents resolve recently merged bug fixes in Go, Python, JavaScript and TypeScript repositories, graded by held-out tests | Repository | [Leaderboard](https://huggingface.co/spaces/safesightanalytics/safesight-fresh-bugfix-leaderboard) / [Code](https://github.com/safesightanalytics/safesight-agent) / [Tasks](https://huggingface.co/datasets/safesightanalytics/safesight-fresh-bugfix-leaderboard) |
| SWE Atlas | 2026 | Codebase comprehension, test writing and refactoring | Project / leaderboard | [Project / data](https://labs.scale.com/leaderboard/swe-atlas) |
| SWE-sweep | 2026 | Autonomous bug discovery and repair | Project / paper | [Paper / report](https://swesweep.com/paper) / [Project / data](https://github.com/facebookresearch/swe-sweep) |
| WebsiteBench | 2026 | Reconstruction of full-stack websites from browser exploration | Repository \* | [Code](https://github.com/TIGER-AI-Lab/WebsiteBench) / [Harbor Hub](https://hub.harborframework.com/datasets/websitebench/WebsiteBench) |
| StructEval | 2025 | Structured text and renderable-format generation | arXiv; TMLR claim pending verification | [Paper / report](https://arxiv.org/abs/2505.20139) / [Code](https://github.com/TIGER-AI-Lab/StructEval) |
| SWE-bench Pro | 2025 | Complex software-engineering tasks | arXiv \* | [Paper / report](https://arxiv.org/abs/2509.16941) / [Project / data](https://github.com/scaleapi/SWE-bench_Pro-os) |
| LiveCodeBench | 2024 | Time-segmented coding challenges | ICLR 2025 \* | [Paper / report](https://arxiv.org/abs/2403.07974) / [Project / data](https://github.com/LiveCodeBench/LiveCodeBench) |
| SWE-bench Verified | 2024 | Human-reviewed SWE-bench issue subset | Project release \* | [Project / data](https://openai.com/index/introducing-swe-bench-verified/) |
| EvalPlus | 2023 | Expanded executable tests for HumanEval and MBPP | arXiv \* | [Paper / report](https://arxiv.org/abs/2305.01210) / [Project / data](https://github.com/evalplus/evalplus) |
| SWE-bench | 2023 | Repository issue resolution | ICLR 2024 \* | [Paper / report](https://arxiv.org/abs/2310.06770) / [Project / data](https://github.com/SWE-bench/SWE-bench) |
| HumanEval | 2021 | Executable Python function synthesis | arXiv \* | [Paper / report](https://arxiv.org/pdf/2107.03374.pdf) / [Code](https://github.com/openai/human-eval) |
| MBPP | 2021 | Basic Python program synthesis | arXiv \* | [Paper / report](https://arxiv.org/pdf/2108.07732.pdf) / [Code](https://github.com/google-research/google-research/tree/master/mbpp) |

## Interpretation and access notes

- **gpuemu-corpus:** Companion corpus to "The Correctness Illusion in LLM-Generated GPU Kernels": 26 ops, 10 seeded LLM-style kernel bugs and 16 correct controls. The one-shape allclose check passes all 10 bugs; a seeded fp64 differential check flags 10/10 bugs and 0/16 controls on 5 GPU classes (paper figures; the raw GPU runs are not public). 4 bugs and 10 controls re-run on CPU in CI. Small; the bugs are LLM-style, not LLM-generated, and it is not a model leaderboard.
- **rattle-llm-eval:** 20 small tasks. Reports answers that pass every test separately from answers that are proved. Tasks, replies and errors are public; the proof track needs Rattle built from source.
- **SWE Atlas:** Track subtask and harness.
- **SWE-sweep:** No issue description supplied to the agent.
- **WebsiteBench:** Pin task release and hidden-test environment.
- **StructEval:** 2025 preprint revised in 2026; pin the release before using task counts.
- **SWE-bench Pro:** A July 2026 [audit](https://openai.com/index/separating-signal-from-noise-coding-evaluations/) estimates ~30% of the audited tasks had breaking issues; pin the release.
- **LiveCodeBench:** Pin release, test time limits, and sampling.
- **SWE-bench Verified:** Known contamination and design concerns; see [audit](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/).
- **SWE-bench:** Record scaffold, split and runtime.
- **MBPP:** Not reading comprehension.
