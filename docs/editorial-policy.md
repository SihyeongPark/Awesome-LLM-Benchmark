# Editorial Policy

[Back to README](../README.md)

This repository separates benchmark datasets, evaluation studies, metrics, software tools, and result-only releases. Add each resource once in the catalog, with one primary category; cross-reference secondary tasks in notes if necessary.

- Use the canonical name, concise capability description and primary paper or project URL.
- Record the reference year and publication venue separately; a suite reference year is not necessarily a dataset launch year.
- Describe publication status precisely. A preprint is not automatically peer reviewed; a repository is not automatically a benchmark dataset.
- Prefer primary papers, dataset cards, and official project releases. Record any disputed metadata in the review notes.
- State whether a link contains task data, result tables, code or only a paper. Do not infer a license or open access from a public GitHub page.
- Use release-specific references for changing task counts. Avoid unqualified saturation claims or current leaderboard scores.
- Do not delete historical references simply because they are old. Mark them as historical or limited, with evidence.

`Source checked` in the catalog means a relevant primary source or project description was inspected for the stated item, not that every linked resource, numerical claim, or experiment was independently reproduced. `Reference / not fully audited` means the resource is carried forward or newly curated but still requires detailed verification.

The JSON in `data/catalog.json` is the catalog source of truth. Edit it and run `python scripts/render_catalog.py`. The renderer checks duplicate IDs, categories, and required fields. A full external URL checker is intentionally not included; GitHub/arXiv rate limits and redirects require a separate review process.
