"""
Step 1b: the knowledge draft. Before any search, the expert model writes what an expert would
teach in each section, from its own knowledge: how things work, the key methods and who
introduced them, the history, trade-offs and open problems. This gives the deck its story
and its technical depth; the research then supplies the evidence (papers, numbers, results).

Model knowledge can be wrong, so:
  - no statistics are allowed in the draft (numbers must come from sources); years and names are fine;
  - the lead model (a different model from the expert) reviews every point at once: wrong points are corrected or dropped;
  - on the slides, these "background points" (ids B1, B2, ...) are fact-checked again, and the
    speaker notes say which points come from background knowledge rather than a cited source.

The draft also names the key papers behind its points; the research looks them up, so the
deck can cite the real papers.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .facts import Fact
from .llm import LLMError
from .plan import DeckPlan, Section

POINTS_PER_SECTION = 6
MAX_POINT_WORDS = 22      # the same limit as a point on a slide, so a point fits as it is
MAX_PAPERS_PER_SECTION = 4
# the expert thinks before it answers (as in a chat), which makes its points far more specific
DRAFT_TOKENS, DRAFT_SECONDS = 8000, 420
CHECK_TOKENS = 2500
BACKGROUND = "background"   # the question_id prefix of background points: "background:2" = section 2

# a number that is a statistic, a score or a size: "30%", "150+", "1.5", "7B" (not a year, not
# part of a name such as "DreamerV3", "GPT-4" or "Llama 3")
NUMBER = re.compile(r"(?<![A-Za-z\-.\d])\d[\d,.]*")
YEAR = re.compile(r"^(19|20)\d\d$")


class DraftSection(BaseModel):
    points: list[str] = Field(description="the section's key points, one sentence each")
    papers: list[str] = Field(default=[], description="exact titles of the key papers behind these points")


class PointVerdict(BaseModel):
    point: int = Field(description="the point's number")
    verdict: Literal["correct", "wrong", "unsure"]
    correction: str = Field(default="", description='for "wrong" only: the corrected statement, or ""')


class PointVerdicts(BaseModel):
    verdicts: list[PointVerdict]


class KnowledgeDraft(BaseModel):
    """Per section (in plan order): its checked background points and the papers they name."""
    points: list[list[str]]
    papers: list[str]
    dropped: list[str] = []     # points the checker found wrong and could not correct
    corrected: list[str] = []   # "old -> new"


DRAFT_PROMPT = """You are an expert on "{topic}", preparing one section of a presentation for {audience}.

Deck: "{title}". This section: "{section_title}". Its purpose: {purpose}
It answers:
{questions}
{earlier}
From your own knowledge, write the {count} most important points this section must teach.
{depth_rule}
Rules:
- Each point is one clear sentence of at most 22 words and is specific: name the method,
  model or system, and say how or why it works.
- Name methods and systems, not authors; give a year only if you are sure of it.
- No statistics, percentages, scores, sizes or counts: those must come from sources later.
  Years and names (such as "DreamerV3" or "GPT-4") are fine.
- Only what you are sure is true. Leave out anything you are unsure of.
- Do not repeat points from earlier sections.
- papers: the 1-{max_papers} key papers behind these points, each as its exact title only.
Answer as JSON: {{"points": ["...", ...], "papers": ["...", ...]}}"""

TECHNICAL_RULE = """The audience are specialists: explain how it works inside (architecture, components,
training objective, algorithm steps), how the named methods differ, the history (who introduced
what, and when), trade-offs, failure modes and open problems."""

GENERAL_RULE = """Explain in plain words what it is, how it works, where it came from, why it matters and
what its limits are. Name the key systems or people where it helps."""

CHECK_PROMPT = """You are an expert reviewer. Check each statement about "{topic}" for accuracy, using
your knowledge of the field: names, dates, who introduced what, and how the methods work.

{points}

For EVERY statement give a verdict:
- "correct": accurate as written;
- "wrong": ONLY if you are certain it is false (a wrong name, date, attribution or mechanism).
  Give a corrected statement if you know the right version (same length, no statistics), else "".
  Never mark a point wrong just to make it more general;
- "unsure": you cannot tell, or you do not know this detail."""


def has_statistic(text: str) -> bool:
    """True if the text gives a number other than a year or a version in a name
    ("DreamerV3", "GPT-4", "Llama 3", "Qwen 2.5" are names; "150 tasks" and "30%" are statistics)."""
    for match in NUMBER.finditer(text):
        number = match.group().rstrip(".,")
        if not number or YEAR.match(number):
            continue
        word_before = text[:match.start()].split()[-1:] or [""]
        if word_before[0][:1].isupper() and text[match.start() - 1] == " ":
            continue   # "Llama 3": a version after a name
        return True
    return False


def clean_points(points: list[str]) -> list[str]:
    """Points that may be used: short enough, and without statistics."""
    kept = []
    for point in points:
        point = " ".join(point.split())
        if point and len(point.split()) <= MAX_POINT_WORDS and not has_statistic(point):
            kept.append(point)
    return kept


def draft_section(llm, plan: DeckPlan, section: Section, earlier: list[str], log=print) -> DraftSection:
    """The expert model's points and key papers for one section ("" points if it gave no usable answer)."""
    questions = "\n".join(f"- {q.question}" for q in plan.questions if q.id in section.question_ids)
    said = ("\nEarlier sections already teach:\n" + "\n".join(f"- {p}" for p in earlier) + "\n") if earlier else ""
    prompt = DRAFT_PROMPT.format(
        topic=plan.topic, audience=plan.audience, title=plan.title, section_title=section.title,
        purpose=section.purpose, questions=questions or "-", earlier=said, count=POINTS_PER_SECTION,
        depth_rule=TECHNICAL_RULE if plan.depth == "technical" else GENERAL_RULE,
        max_papers=MAX_PAPERS_PER_SECTION)
    try:
        answer = llm.structured("expert", prompt, DraftSection, think=True, max_tokens=DRAFT_TOKENS,
                                timeout=DRAFT_SECONDS)
    except LLMError as e:
        log(f"    no draft for {section.title!r}: {str(e)[:100]}")
        return DraftSection(points=[])
    papers = [title.strip() for title in answer.papers if title.strip()][:MAX_PAPERS_PER_SECTION]
    return DraftSection(points=clean_points(answer.points), papers=papers)


def check_points(llm, topic: str, points: list[str], draft: KnowledgeDraft) -> list[str]:
    """The points the reviewer (the lead model, not the expert that wrote them) accepts: correct and unsure points stay (the slides are checked again),
    wrong points are replaced by the checker's correction, or dropped if it gives none.
    If the checker gives no usable answer, the points stay as they are."""
    numbered = "\n".join(f"{number}. {point}" for number, point in enumerate(points, start=1))
    try:
        verdicts = llm.structured("lead", CHECK_PROMPT.format(topic=topic, points=numbered), PointVerdicts,
                                  think=False, temperature=0, max_tokens=CHECK_TOKENS).verdicts
    except LLMError:
        return points
    wrong = {v.point: v.correction.strip() for v in verdicts if v.verdict == "wrong"}
    kept = []
    for number, point in enumerate(points, start=1):
        if number not in wrong:
            kept.append(point)
            continue
        correction = clean_points([wrong[number]])
        if correction:
            kept.append(correction[0])
            draft.corrected.append(f"{point} -> {correction[0]}")
        else:
            draft.dropped.append(point)
    return kept


def write_draft(llm, plan: DeckPlan, log=print) -> KnowledgeDraft:
    """The checked background points for every section, and the key papers they name."""
    draft = KnowledgeDraft(points=[], papers=[])
    earlier: list[str] = []
    for section in plan.sections:
        written = draft_section(llm, plan, section, earlier, log)
        new_points = without_repeats(written.points, earlier)
        points = check_points(llm, plan.topic, new_points, draft) if new_points else []
        draft.points.append(points)
        earlier += points
        for title in written.papers:
            if title.lower() not in {p.lower() for p in draft.papers}:
                draft.papers.append(title)
        log(f"  {section.title}: {len(points)} points, papers: {'; '.join(written.papers) or '-'}")
    if draft.corrected or draft.dropped:
        log(f"  reviewer: {len(draft.corrected)} point(s) corrected, {len(draft.dropped)} dropped")
    return draft


def without_repeats(points: list[str], earlier: list[str]) -> list[str]:
    """The points that do not say again what an earlier point (in this or an earlier section) says."""
    from .writer import claim_words, similar   # imported here: writer.py imports this module
    kept_words = [claim_words(point) for point in earlier]
    kept = []
    for point in points:
        words = claim_words(point)
        if not any(similar(words, other) for other in kept_words):
            kept.append(point)
            kept_words.append(words)
    return kept


# ---------------------------------------------------------------- as facts for the writer


def background_facts(draft: KnowledgeDraft) -> list[Fact]:
    """The draft's points as facts with ids B1, B2, ... and no source. Their "quote" is the point
    itself, so the usual checks still work (a number on a slide citing one would not match)."""
    facts = []
    for section_number, points in enumerate(draft.points, start=1):
        for point in points:
            facts.append(Fact(id=f"B{len(facts) + 1}", question_id=f"{BACKGROUND}:{section_number}",
                              source_id="", claim=point, quote=point))
    return facts


def is_background(fact: Fact) -> bool:
    return fact.question_id.startswith(BACKGROUND)


def save_draft(folder: Path, draft: KnowledgeDraft) -> None:
    (folder / "draft.json").write_text(draft.model_dump_json(indent=2))
    (folder / "background.json").write_text(json.dumps([f.model_dump() for f in background_facts(draft)], indent=2))


def load_background(folder: Path) -> list[Fact]:
    """background.json of a run, or [] for runs made before the knowledge draft existed."""
    path = folder / "background.json"
    return [Fact(**item) for item in json.loads(path.read_text())] if path.exists() else []
