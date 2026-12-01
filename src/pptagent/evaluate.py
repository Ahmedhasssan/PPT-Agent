"""
The test set: make a deck for each topic in eval/topics.toml and score it.

    uv run pptagent evaluate                    # all topics (about 10-15 minutes each)
    uv run pptagent evaluate --only 2           # just the second topic
    uv run pptagent evaluate --score <folder>   # score a finished run, without making it again

Each deck is made exactly as `pptagent make` makes it, then scored on:
  - citations: broken citations (made-up fact ids, numbers that are not in their quote),
    the share of content slides that cite a source, and how many sources have a DOI;
  - fact-check: the share of claims the checker found fully supported, and what it fixed;
  - depth: facts found and used, points per bullet slide, how many slides are visual,
    and how long the speaker notes are;
  - layout: problems the visual review saw on the finished slides;
  - time: minutes from topic to finished deck.
The results go to output/evaluation-<date>.md (a table) and .json (the numbers).
"""
from __future__ import annotations

import json
import re
import subprocess
import time
import tomllib
from datetime import datetime
from pathlib import Path

from .draft import is_background
from .slides import check_citations, fact_ids_on
from .writer import load_deck, load_research

PROJECT = Path(__file__).resolve().parents[2]
TOPICS = PROJECT / "eval" / "topics.toml"
CONTENT_KINDS = ("bullets", "key_numbers", "comparison", "chart", "diagram", "image", "table")
VISUAL_KINDS = ("key_numbers", "comparison", "chart", "diagram", "image", "table")


def load_topics(path: Path = TOPICS) -> list[dict]:
    return tomllib.loads(path.read_text())["topic"]


def make(topic: dict, log=print) -> tuple[Path | None, float]:
    """Run `pptagent make` for one topic: (its run folder or None, minutes taken)."""
    command = ["uv", "run", "pptagent", "make", topic["topic"]]
    for option in ("audience", "slides", "style"):
        if topic.get(option):
            command += [f"--{option}", str(topic[option])]
    started, deck = time.time(), None
    process = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in process.stdout:
        log(f"    | {line.rstrip()}")
        found = re.match(r"\s*Deck:\s*(.+\.pptx)\s*$", line)
        if found:
            deck = PROJECT / found.group(1)   # the path may be relative
    process.wait()
    minutes = round((time.time() - started) / 60, 1)
    return (deck.parent if deck and deck.exists() else None), minutes


def score(folder: Path) -> dict:
    """The numbers for one finished run folder."""
    plan, facts, sources = load_research(folder)
    deck = load_deck(folder)
    content = [slide for slide in deck.slides if slide.kind in CONTENT_KINDS]
    cited = {sources[facts[i].source_id].id for slide in deck.slides for i in fact_ids_on(slide)
             if i in facts and facts[i].source_id in sources}
    used_ids = {i for slide in deck.slides for i in fact_ids_on(slide) if i in facts}
    used = {i for i in used_ids if not is_background(facts[i])}            # from sources
    background_used = {i for i in used_ids if is_background(facts[i])}     # from the knowledge draft
    bullet_slides = [slide for slide in content if slide.kind == "bullets"]
    totals = json.loads((folder / "review.json").read_text()) if (folder / "review.json").exists() else {}
    claims = totals.get("claims_checked", 0)
    flagged = totals.get("partly", 0) + totals.get("unsupported", 0)
    return {
        "folder": folder.name,
        "slides": len(deck.slides),
        "facts_found": sum(1 for fact in facts.values() if not is_background(fact)),
        "background_used": len(background_used),
        "facts_used": len(used),
        "points_per_bullet_slide": round(sum(len(s.bullets) for s in bullet_slides) / len(bullet_slides), 1)
        if bullet_slides else 0,
        "visual_slides": percent(sum(1 for slide in content if slide.kind in VISUAL_KINDS), len(content)),
        "pictures": sum(1 for slide in deck.slides if slide.picture),
        "note_words": round(sum(len(slide.notes.split()) for slide in content) / len(content)) if content else 0,
        "sources_cited": len(cited),
        "sources_with_doi": sum(1 for s in cited if sources[s].doi),
        "broken_citations": len(check_citations(deck, facts)),
        "content_slides_cited": percent(sum(1 for slide in content if fact_ids_on(slide)), len(content)),
        "claims_checked": claims,
        "claims_supported": percent(claims - flagged, claims) if claims else None,
        "removed": totals.get("removed", 0),
        "corrected": totals.get("corrected", 0),
        "titles_rewritten": totals.get("titles_rewritten", 0),
        "visual_review_ran": totals.get("visual_review_ran", False),
        "layout_problems": totals.get("layout_problems", 0),
        "pictures_removed": totals.get("pictures_removed", 0),
    }


def percent(part: int, whole: int) -> int:
    return round(100 * part / whole) if whole else 0


def evaluate(topics: list[dict], log=print) -> Path:
    """Make and score every topic; write the report; return its path."""
    results = []
    for number, topic in enumerate(topics, start=1):
        log(f"\n[{number}/{len(topics)}] {topic['topic']}")
        folder, minutes = make(topic, log)
        result = {"topic": topic["topic"], "field": topic.get("field", ""), "minutes": minutes}
        result.update(score(folder) if folder else {"failed": True})
        results.append(result)
        log(f"  -> {summary_line(result)}")
    return write_results(results)


def summary_line(result: dict) -> str:
    if result.get("failed"):
        return f"FAILED after {result['minutes']} min"
    supported = "n/a" if result["claims_supported"] is None else f"{result['claims_supported']}%"
    return (f"{result['slides']} slides, {result['facts_used']}/{result['facts_found']} facts used, "
            f"{result['visual_slides']}% visual, {result['sources_cited']} sources, "
            f"{result['broken_citations']} broken citations, {supported} claims supported, "
            f"{result['layout_problems']} layout problems, {result['minutes']} min")


def write_results(results: list[dict]) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    base = PROJECT / "output" / f"evaluation-{stamp}"
    base.parent.mkdir(exist_ok=True)
    base.with_suffix(".json").write_text(json.dumps(results, indent=2))
    lines = ["# PPT-Agent evaluation", "", f"{datetime.now():%Y-%m-%d %H:%M}, {len(results)} topic(s).", "",
             "| Topic | Field | Slides | Sources (DOI) | Broken citations | Slides cited | Claims supported "
             "| Removed / corrected | Layout problems | Minutes |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    depth = ["", "## Depth", "",
             "| Topic | Facts used / found | Background points used | Points per bullet slide | Visual slides "
             "| Pictures | Note words per slide |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        if r.get("failed"):
            lines.append(f"| {r['topic']} | {r['field']} | failed | | | | | | | {r['minutes']} |")
            continue
        supported = "n/a" if r["claims_supported"] is None else f"{r['claims_supported']}% of {r['claims_checked']}"
        layout = r["layout_problems"] if r["visual_review_ran"] else "not reviewed"
        lines.append(f"| {r['topic']} | {r['field']} | {r['slides']} | {r['sources_cited']} ({r['sources_with_doi']}) "
                     f"| {r['broken_citations']} | {r['content_slides_cited']}% | {supported} "
                     f"| {r['removed']} / {r['corrected']} | {layout} | {r['minutes']} |")
        depth.append(f"| {r['topic']} | {r['facts_used']} / {r['facts_found']} | {r.get('background_used', 0)} "
                     f"| {r['points_per_bullet_slide']} "
                     f"| {r['visual_slides']}% | {r['pictures']} | {r['note_words']} |")
    done = [r for r in results if not r.get("failed")]
    if done:
        lines += ["", f"Finished {len(done)} of {len(results)}; average {sum(r['minutes'] for r in done) / len(done):.1f} "
                      f"min per deck; {sum(r['broken_citations'] for r in done)} broken citation(s) in all."]
    lines += depth
    path = base.with_suffix(".md")
    path.write_text("\n".join(lines) + "\n")
    return path
