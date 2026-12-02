"""
Step 1b: the knowledge draft. Before any search, the expert model plans each section's slides
as an expert would teach them, from its own knowledge: each slide's title and the points it
teaches (how things work, the key methods, the history, trade-offs and open problems). This
gives the deck its story, its slide order and its technical depth; the research then supplies
the evidence (papers, numbers, results), and the writer fills each planned slide.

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

POINTS_PER_SLIDE = "2-4"
MAX_SLIDE_TITLE_WORDS = 10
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


class DraftSlide(BaseModel):
    title: str = Field(description=f"what this slide teaches, at most {MAX_SLIDE_TITLE_WORDS} words")
    points: list[str] = Field(description="the points this slide teaches, one sentence each")


class DraftSection(BaseModel):
    slides: list[DraftSlide]
    papers: list[str] = Field(default=[], description="exact titles of the key papers behind these points")


class DraftPoint(BaseModel):
    text: str
    slide: int           # which slide of its section it belongs to (0 = the first)
    fact_id: str = ""    # "F12" once a source confirmed it (paper check), "B3" as a background point


class PointVerdict(BaseModel):
    point: int = Field(description="the point's number")
    verdict: Literal["correct", "wrong", "unsure"]
    correction: str = Field(default="", description='for "wrong" only: the corrected statement, or ""')


class PointVerdicts(BaseModel):
    verdicts: list[PointVerdict]


class KnowledgeDraft(BaseModel):
    """Per section (in plan order): its slide titles and its checked points; and the papers named."""
    titles: list[list[str]]
    points: list[list[DraftPoint]]
    papers: list[str]
    dropped: list[str] = []     # points the checker found wrong and could not correct
    corrected: list[str] = []   # "old -> new"


DRAFT_PROMPT = """You are an expert on "{topic}", preparing one section of a presentation for {audience}.

Deck: "{title}". This section: "{section_title}". Its purpose: {purpose}
It answers:
{questions}
{earlier}
From your own knowledge, plan this section's {count} slides, in teaching order. For each
slide give its title (at most {title_words} words, saying what the slide teaches) and the
{points_per_slide} points it teaches. The first slide delivers exactly what the section title
and purpose promise, in plain terms (e.g. what the thing is, its parts and how they connect,
what goes in and what comes out). Later slides go into specific systems, details and
trade-offs. Each slide teaches one idea; no two slides make the same point. Every slide stays
within this section's purpose: things that belong to another part of the deck (e.g. results,
safety or public opinion in a section that explains how something works) are left for it.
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
Answer as JSON: {{"slides": [{{"title": "...", "points": ["...", ...]}}, ...], "papers": ["...", ...]}}"""

TECHNICAL_RULE = """The audience are specialists: explain how it works inside (architecture, components,
training objective, algorithm steps), how the named methods differ, the history (who introduced
what, and when), trade-offs, failure modes and open problems."""

GENERAL_RULE = """Explain in plain words what it is, how it works, where it came from, why it matters and
what its limits are; then go one level deeper than a news article would: how it works step by
step, what the main options are and how they differ, and what experts still debate. Name the
key systems, methods or organisations where it helps; explain any technical term the first time."""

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


def draft_section(llm, plan: DeckPlan, section: Section, count: int, earlier: list[str],
                  log=print) -> DraftSection:
    """The expert model's slide plan (titles and points) and key papers for one section; no slides
    if it gave no usable answer. Points that break the rules are left out, and so is a slide
    left with no points."""
    questions = "\n".join(f"- {q.question}" for q in plan.questions if q.id in section.question_ids)
    said = ("\nEarlier sections already teach:\n" + "\n".join(f"- {p}" for p in earlier) + "\n") if earlier else ""
    prompt = DRAFT_PROMPT.format(
        topic=plan.topic, audience=plan.audience, title=plan.title, section_title=section.title,
        purpose=section.purpose, questions=questions or "-", earlier=said, count=count,
        title_words=MAX_SLIDE_TITLE_WORDS, points_per_slide=POINTS_PER_SLIDE,
        depth_rule=TECHNICAL_RULE if plan.depth == "technical" else GENERAL_RULE,
        max_papers=MAX_PAPERS_PER_SECTION)
    try:
        answer = llm.structured("expert", prompt, DraftSection, think=True, max_tokens=DRAFT_TOKENS,
                                timeout=DRAFT_SECONDS)
        if len(answer.slides) < count:   # too few slides leaves the deck short: ask once more
            log(f"    {section.title!r}: {len(answer.slides)} of {count} slides planned; asking again")
            retry = (f"{prompt}\n\nPlan exactly {count} slides, each with its own idea and "
                     f"{POINTS_PER_SLIDE} points. Your last plan had only {len(answer.slides)}.")
            again = llm.structured("expert", retry, DraftSection, think=True, max_tokens=DRAFT_TOKENS,
                                   timeout=DRAFT_SECONDS)
            if len(again.slides) > len(answer.slides):
                answer = again
    except LLMError as e:
        log(f"    no draft for {section.title!r}: {str(e)[:100]}")
        return DraftSection(slides=[])
    slides = []
    for slide in answer.slides[:count]:
        points = clean_points(slide.points)
        title = " ".join(slide.title.split()[:MAX_SLIDE_TITLE_WORDS])
        if points and title:
            slides.append(DraftSlide(title=title, points=points))
    papers = [title.strip() for title in answer.papers if title.strip()][:MAX_PAPERS_PER_SECTION]
    return DraftSection(slides=slides, papers=papers)


def check_points(llm, topic: str, points: list[DraftPoint], draft: KnowledgeDraft) -> list[DraftPoint]:
    """The points the reviewer (the lead model, not the expert that wrote them) accepts: correct and unsure points stay (the slides are checked again),
    wrong points are replaced by the checker's correction, or dropped if it gives none.
    If the checker gives no usable answer, the points stay as they are."""
    numbered = "\n".join(f"{number}. {point.text}" for number, point in enumerate(points, start=1))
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
            draft.corrected.append(f"{point.text} -> {correction[0]}")
            kept.append(point.model_copy(update={"text": correction[0]}))
        else:
            draft.dropped.append(point.text)
    return kept


def write_draft(llm, plan: DeckPlan, log=print) -> KnowledgeDraft:
    """The expert's checked slide plan for every section, and the key papers it names."""
    from .writer import slide_budget   # imported here: writer.py imports this module
    counts = [most for _, most in slide_budget(plan, [])]   # the deck's slides shared out over the sections
    draft = KnowledgeDraft(titles=[], points=[], papers=[])
    earlier: list[str] = []
    for section, count in zip(plan.sections, counts):
        written = draft_section(llm, plan, section, count, earlier, log)
        points = []
        for number, slide in enumerate(written.slides):
            for text in without_repeats(slide.points, earlier + [p.text for p in points]):
                points.append(DraftPoint(text=text, slide=number))
        points = check_points(llm, plan.topic, points, draft) if points else []
        draft.titles.append([slide.title for slide in written.slides])
        draft.points.append(points)
        earlier += [p.text for p in points]
        for title in written.papers:
            if title.lower() not in {p.lower() for p in draft.papers}:
                draft.papers.append(title)
        log(f"  {section.title}: {len(written.slides)} slides, {len(points)} points, "
            f"papers: {'; '.join(written.papers) or '-'}")
        for title in draft.titles[-1]:
            log(f"    - {title}")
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
    """The draft's points that no source confirmed, as facts with ids B1, B2, ... and no source;
    each point is given its id. Their "quote" is the point itself, so the usual checks still work
    (a number on a slide citing one would not match)."""
    facts = []
    for section_number, points in enumerate(draft.points, start=1):
        for point in points:
            if point.fact_id.startswith("F"):
                continue   # confirmed by a source: it is a sourced fact now
            point.fact_id = f"B{len(facts) + 1}"
            facts.append(Fact(id=point.fact_id, question_id=f"{BACKGROUND}:{section_number}",
                              source_id="", claim=point.text, quote=point.text))
    return facts


def expert_slides(draft: KnowledgeDraft | None, section_number: int) -> list[tuple[str, list[str]]]:
    """The expert's planned slides for one section (1 = the first): (title, ids of its points).
    A slide whose points were all dropped is left out."""
    if draft is None or section_number > len(draft.titles):
        return []
    planned = []
    for number, title in enumerate(draft.titles[section_number - 1]):
        ids = [p.fact_id for p in draft.points[section_number - 1] if p.slide == number and p.fact_id]
        if ids:
            planned.append((title, ids))
    return planned


def is_background(fact: Fact) -> bool:
    return fact.question_id.startswith(BACKGROUND)


def save_draft(folder: Path, draft: KnowledgeDraft) -> None:
    background = background_facts(draft)   # gives the points their B ids, so this comes first
    (folder / "background.json").write_text(json.dumps([f.model_dump() for f in background], indent=2))
    (folder / "draft.json").write_text(draft.model_dump_json(indent=2))


def load_draft(folder: Path) -> KnowledgeDraft | None:
    """draft.json of a run, or None for runs without one (or with the older format)."""
    path = folder / "draft.json"
    if not path.exists():
        return None
    try:
        return KnowledgeDraft.model_validate_json(path.read_text())
    except ValueError:
        return None


def load_background(folder: Path) -> list[Fact]:
    """background.json of a run, or [] for runs made before the knowledge draft existed."""
    path = folder / "background.json"
    return [Fact(**item) for item in json.loads(path.read_text())] if path.exists() else []
