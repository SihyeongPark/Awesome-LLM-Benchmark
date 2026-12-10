#!/usr/bin/env python3
"""Render category tables from the versioned JSON source (standard library only)."""
import json
import re
from pathlib import Path
from collections import Counter
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "data/catalog.json").read_text(encoding="utf-8"))
SECTIONS = DATA["sections"]
ENTRIES = DATA["entries"]


def cell(value):
    return str(value).replace("|", r"\|").replace("\n", " ")


def render():
    ids = [entry["id"] for entry in ENTRIES]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate catalog IDs")
    for entry in ENTRIES:
        for key in ("id", "name", "category", "year", "venue", "focus", "kind", "review", "origin"):
            if not entry.get(key):
                raise ValueError(f"Missing {key}: {entry}")
        if entry["category"] not in SECTIONS:
            raise ValueError(f"Unknown category: {entry['category']}")
        for url in [entry.get("paper"), *entry.get("resources", {}).values()]:
            if url and (urlparse(url).scheme not in ("http", "https") or not urlparse(url).netloc):
                raise ValueError(f"Invalid URL: {url}")
    for slug, section in SECTIONS.items():
        items = sorted((e for e in ENTRIES if e["category"] == slug), key=lambda e: (-int(e["year"][:4]) if e["year"][:4].isdigit() else 0, e["name"].lower()))
        lines = [f"# {section['title']}", "", "[Back to README](../README.md)", "", section["description"], "", "Year = reference year; publication may be later. An asterisk marks a reference not fully audited in this revision. Review details are in the [catalog data](../data/catalog.json) and [editorial policy](../docs/editorial-policy.md).", "", "| Resource | Year | Evaluation focus | Source / status | Links |", "| --- | --- | --- | --- | --- |"]
        for e in items:
            refs = ([f"[Paper / report]({e['paper']})"] if e.get("paper") else []) + [f"[{label}]({url})" for label, url in e.get("resources", {}).items()]
            lines.append("| " + " | ".join(map(cell, [e["name"], e["year"], e["focus"], e["venue"] + (r" \*" if e["review"] != "Source checked" else ""), " / ".join(refs) or "—"])) + " |")
        notes = [e for e in items if e.get("note") or e["kind"] != "Benchmark"]
        if notes:
            lines += ["", "## Interpretation and access notes", ""]
            for e in notes:
                detail = e.get("note") or e["kind"]
                lines.append(f"- **{e['name']}:** {detail}")
        (ROOT / "catalog" / f"{slug}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    counts = Counter(e["category"] for e in ENTRIES)
    readme_path = ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    for slug in SECTIONS:
        pattern = rf"(^\| \[[^\]]+\]\(catalog/{re.escape(slug)}\.md\) \| [^|]+ \| )\d+( \|$)"
        readme, matched = re.subn(pattern, lambda m: f"{m.group(1)}{counts[slug]}{m.group(2)}", readme, flags=re.MULTILINE)
        if matched != 1:
            raise ValueError(f"Update README category index for {slug}")
    readme = re.sub(r"The catalog currently contains \*\*\d+ entries\*\* across \d+ areas", f"The catalog currently contains **{len(ENTRIES)} entries** across {len(SECTIONS)} areas", readme)
    readme_path.write_text(readme, encoding="utf-8")
    print(f"Rendered {len(ENTRIES)} entries across {len(counts)} categories")


if __name__ == "__main__":
    render()
