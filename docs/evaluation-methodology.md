# Evaluation Methodology and Known Limitations

[Back to README](../README.md)

## Record before comparing scores

- Model identifier and revision, quantization, prompt template, dataset version and split, shot count, sampling settings, token budget and evaluator.
- For agent evaluations: scaffold, tool access, environment snapshot, internet permissions, time budget, judge version, repeated-run count, failure handling and task success criteria.
- For system benchmarks: hardware, software, precision, workload distribution, input/output lengths, request arrival pattern, concurrency, accuracy constraint, warmup, measurement interval and power boundary. Report TTFT, inter-token latency or TPOT, end-to-end latency and throughput separately. Report percentile definition and sample counts.
- For RAG: corpus revision, retrieval depth, retrieval metric, evidence-grounded answer score and generation scoring. Do not substitute one for another.

## Known limitations with sources

- SWE-bench Verified: [February 2026 OpenAI audit](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) discusses contamination and task-design problems.
- SWE-bench Pro: [July 2026 OpenAI audit](https://openai.com/index/separating-signal-from-noise-coding-evaluations/) estimates about 30% of audited tasks have breaking issues. This is a reported estimate for the audited release, not a blanket statement about later releases.
- Dynamic benchmarks: pin the dataset and evaluation date. Do not compare scores from different releases without establishing compatibility.
- Public benchmark results do not imply public task material. [Procurement Bench data card](https://huggingface.co/datasets/ProcurementLab/procurement-bench-v1) describes released results but not the underlying task inputs or keys.
- [ARC-AGI-3](https://arcprize.org/arc-agi/3) evaluates interactive adaptive reasoning; report harness and efficiency conditions, not just final score.
- [Lab-report corpus](https://huggingface.co/datasets/lifefrom/lab-report-corpus) is synthetic and explicitly not sufficient to validate a medical device or guide clinical decisions.
- [MLPerf Endpoints](https://mlcommons.org/benchmarks/endpoints/) evaluates production-like service curves. Do not compare unconstrained peak throughput with latency-constrained throughput.

A historical benchmark may still be useful as a regression test even if it no longer differentiates frontier models. Source status, data accessibility and reproducibility are distinct properties. No benchmark score or model ranking is maintained here.
