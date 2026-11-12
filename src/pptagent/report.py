"""
Save a research run to its folder:

    plan.json       the deck plan (title, audience, sections, questions, citation style)
    sources.json    every source read: title, authors, date, trust tier, link
    evidence.json   every fact: claim, exact quote, which source and question
    factsheet.md    the facts per question with in-text citations, and the reference list
"""
from __future__ import annotations

import json
from pathlib import Path

from .citations import in_text, reference
from .plan import DeckPlan
from .research import Library, coverage_summary
from .sources import TIER_NAMES


def save_run(folder: Path, plan: DeckPlan, library: Library) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plan.json").write_text(plan.model_dump_json(indent=2))
    (folder / "sources.json").write_text(json.dumps([s.model_dump() for s in library.sources], indent=2))
    (folder / "evidence.json").write_text(json.dumps([f.model_dump() for f in library.facts], indent=2))
    factsheet = folder / "factsheet.md"
    factsheet.write_text(factsheet_markdown(plan, library))
    return factsheet


def citation_numbers(plan: DeckPlan, library: Library) -> dict[str, int]:
    """Source id -> reference number, in order of first use (IEEE numbers references this way)."""
    numbers: dict[str, int] = {}
    for question in plan.questions:
        for fact in library.facts_for(question.id):
            numbers.setdefault(fact.source_id, len(numbers) + 1)
    return numbers


def factsheet_markdown(plan: DeckPlan, library: Library) -> str:
    style = plan.citation_style
    numbers = citation_numbers(plan, library)
    lines = [
        f"# {plan.title}",
        "",
        f"Topic: {plan.topic}  ",
        f"Audience: {plan.audience}  ",
        f"Citation style: {style}  ",
        f"Researched on: {plan.made_on}",
        "",
        "## Coverage",
        "",
        "```",
        *coverage_summary(plan, library),
        "```",
    ]

    for question in plan.questions:
        lines += ["", f"## {question.id}. {question.question}", ""]
        facts = library.facts_for(question.id)
        if not facts:
            lines.append("_No facts with a verifiable quote were found._")
        for fact in facts:
            source = library.source(fact.source_id)
            cite = in_text(source, style, numbers[source.id])
            lines.append(f"- {fact.claim} {cite}")
            lines.append(f"  > \"{fact.quote}\"")

    lines += ["", "## References", ""]
    cited = sorted(numbers, key=numbers.get)
    if style == "IEEE":
        lines += [f"[{numbers[sid]}] {reference(library.source(sid), style)}  " for sid in cited]
    else:  # APA and Harvard list references alphabetically
        entries = sorted(reference(library.source(sid), style) for sid in cited)
        lines += [f"{entry}  " for entry in entries]

    uncited = [s for s in library.sources if s.id not in numbers]
    if uncited:
        lines += ["", "## Read but not used", ""]
        lines += [f"- {s.title or s.url} ({TIER_NAMES[s.tier]}) {s.url}" for s in uncited]
    return "\n".join(lines) + "\n"
