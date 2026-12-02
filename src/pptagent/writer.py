"""
Write the slides: the lead model turns the research into a Deck, one section at a time.

Code builds the title, agenda and section slides. For each section the model first plans its
slides (kind, idea and facts for each), then writes them one at a time from those facts only;
then the closing takeaways. Short answers keep the model on track. Every slide is checked:
slide rules by pydantic (slides.py), citations by check_citations. Problems go back to the
model (twice at most); a slide still broken is dropped rather than shown.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator
from pydantic.json_schema import SkipJsonSchema

from .draft import KnowledgeDraft, expert_slides, is_background, load_background
from .facts import Fact, is_a_finding
from .llm import LLMError, json_part
from .plan import DeckPlan, Section
from .slides import MAX_TITLE_WORDS, Bullet, Deck, Slide, fact_ids_on, slide_problems
from .sources import Source

MAX_FACTS_SHOWN = 40     # per section; more would crowd the prompt
MAX_FACTS_PER_SOURCE = 3 # per section: one source cannot fill a section on its own
SAME_FINDING = 0.5       # share of meaningful words two claims must share to count as one finding
COMMON_WORDS = {"that", "this", "with", "from", "have", "were", "which", "their", "they", "than", "these",
                "those", "into", "such", "also", "more", "most", "when", "while", "where", "being", "been",
                "about", "over", "under", "between", "after", "before", "other", "some", "each", "both"}
SECTION_KINDS = ("bullets", "key_numbers", "comparison", "chart", "diagram", "image", "table")
FIXED_SLIDES = 3         # title, agenda and takeaways (the builder adds references after these)
MAX_PER_SECTION = 5      # the most content slides one section may have
MIN_PER_SECTION = 2      # and the fewest asked for
PROCESS_WORDS = re.compile(r"\b(implement\w*|process\w*|steps?|how|timeline|history|adoption|mechanism\w*|"
                           r"pathway\w*|method\w*|procedure\w*|stages?|workflow\w*|cycle)\b", re.I)
FIGURE = re.compile(r"\d+(\.\d+)?\s*(%|percent|per cent|\$|billion|million)|\$\s*\d", re.I)
# Thinking is off for writing (it ran past 16000 tokens without answering). One slide is about
# 300-600 tokens and a section plan about 300; the caps only stop an answer that runs away
# (asking for a whole section at once made flint ramble on for 8000 tokens). Every request sends
# its JSON shape: without it flint writes out its reasoning instead of answering.
OUTLINE_TOKENS, OUTLINE_SECONDS = 1500, 90
SLIDE_TOKENS, SLIDE_SECONDS = 2000, 120
WRITING_TOKENS, WRITING_SECONDS = 4000, 180   # the closing (takeaways)
EXTRA_FACTS = 10        # other facts of the section shown to each slide, in case it needs one more
MIN_POINTS = 4          # a bullets slide with fewer points looks thin (an image slide: 3)
MIN_NOTE_WORDS = 50     # speaker notes shorter than this do not explain the slide
THIN = "thin: "         # marks problems with slides that are kept anyway
MAX_PICTURES = 4        # photos or illustrations per deck
MAX_DIAGRAMS = 2        # diagram slides per deck: boxes hold few words, so more makes a deck thin
MAX_DIAGRAM_BOXES = 4   # a diagram with explaining points underneath: more boxes make all text tiny
VISUAL_KINDS = ("key_numbers", "comparison", "chart", "diagram", "image", "table")
REPAIR_ROUNDS = 2       # the second round only when a slide is wrong, not merely thin
TAKEAWAYS_TITLE = "Key takeaways"
AGENDA_TITLE = "Agenda"
AGENDA_DETAILS = 2      # slide titles shown under each agenda item


class WriterError(Exception):
    pass


# ---------------------------------------------------------------- one section: plan it, then slide by slide


class PlannedSlide(BaseModel):
    kind: Literal["bullets", "key_numbers", "comparison", "chart", "diagram", "image", "table"]
    idea: str = Field(description="what this slide shows, in one sentence")
    fact_ids: list[str] = Field(description="ids of the facts this slide uses")
    title: SkipJsonSchema[str] = ""   # the expert's title for this slide, kept as it is (set by code)


class SectionOutline(BaseModel):
    slides: list[PlannedSlide]


OUTLINE_PROMPT = """You are planning the slides of one section of a research presentation.

Deck: "{deck_title}", for {audience}.
This section: "{section_title}". Its purpose: {purpose}
It must answer these questions, each on at least one slide:
{questions}
{earlier}
Facts you may use. Each line is: fact id | year | source trust (tier 1 is best) | fact
Lines marked "background" (ids B1, B2, ...) are expert knowledge: how things work, the key
methods and their history. Use them to teach; use the source facts (F ids) as evidence.
{facts}

Plan exactly {count} slides for this section.{first} For each slide give its kind, its idea
(one sentence: what it shows) and the ids of the 2-6 facts it will use. Kinds:
- bullets: 4-6 points that explain something or give evidence;
- key_numbers: 2-4 striking numbers, each stated exactly in a fact;
- comparison: two sides or two options, side by side;
- chart: 3-8 comparable values in ONE unit, each from a fact;
- diagram: how something works, a process, a timeline or a cycle (3-7 boxes); or a system's
  architecture: its parts and which part feeds which;
- table: 2-6 named systems, methods or options compared on the same 2-4 properties
  (e.g. model, parameters, training data, benchmark score), every value from a fact;
- image: a photo of the thing being discussed, with 3-4 points beside it.
Tell the section's story in a logical order. The first slide delivers what the section title
promises, directly and clearly (its title says it in a few words). Teach first, then prove:
start with what {audience} must understand (the background points), then the evidence from the
sources. Every slide serves this section's purpose; no two slides make the same point.
Make at least half of the slides visual (not bullets). Use each fact on one slide only. Skip
facts that only give an example about one company, product or person. Prefer recent facts
and tier 1-2 sources.
Answer as JSON: {{"slides": [{{"kind": "...", "idea": "...", "fact_ids": ["F1", "F7"]}}, ...]}}"""


EXPERT_OUTLINE_PROMPT = """You are planning the slides of one section of a research presentation.

Deck: "{deck_title}", for {audience}.
This section: "{section_title}". Its purpose: {purpose}

An expert has planned this section's slides, in teaching order. Keep every slide, in this order:
{expert_slides}

Facts from the sources. Each line is: fact id | year | source trust (tier 1 is best) | fact
{facts}

For EACH planned slide, in the same order, give:
- kind: most slides teach with bullets (4-6 full points). Choose another layout only when it
  shows something points cannot: diagram (a real process with ordered steps, or a system's
  parts and what feeds what), table (2+ named systems compared on the same properties), chart
  or key_numbers (comparable numbers in the facts), comparison (two sides or options), image
  (a physical thing a camera can show);
- idea: the slide's title, as given;
- fact_ids: the slide's own expert ids, plus 1-4 source facts (F ids) above that back it up or
  give its numbers. Use each source fact on one slide only.
{image_rule}
Answer as JSON: {{"slides": [{{"kind": "...", "idea": "...", "fact_ids": ["B1", "F7"]}}, ...]}}"""


IMAGE_RULES = {
    "general": "If a slide is about a physical thing people can picture (a device, a cable, a cell, a "
               "building, a machine, a landscape), make it an image slide: a real photo helps a general "
               "audience see what is discussed.",
    "technical": "Use an image slide only for a physical thing where a photo adds something.",
}


KIND_RULES = {
    "bullets": """A bullets slide: 4-6 points; every point lists the ids of the facts it is based on.
Example: {"kind": "bullets", "title": "...", "bullets": [{"text": "...", "fact_ids": ["F3"]}, ...], "notes": "..."}""",
    "key_numbers": """A key_numbers slide: 2-4 striking numbers, each with a short label and the ONE fact id
it comes from. Copy each number exactly as its fact states it ("17.8%", not "18%"); at most 18
characters, so put long units in the label. The numbers go in "numbers", not in "bullets".
Example: {"kind": "key_numbers", "title": "...", "numbers": [{"value": "74.2%", "label": "had stomach
side effects on semaglutide", "fact_id": "F99"}, ...], "notes": "..."}""",
    "comparison": """A comparison slide: exactly 2 columns (e.g. benefits and risks, or option A and
option B), each with a heading of at most 5 words and 3-5 cited points.
Example: {"kind": "comparison", "title": "...", "columns": [{"heading": "Benefits", "bullets":
[{"text": "...", "fact_ids": ["F4"]}, ...]}, {"heading": "Risks", "bullets": [...]}], "notes": "..."}""",
    "chart": """A chart slide: 3-8 values that measure the SAME thing (e.g. all are protection against
hospitalisation, in %), not merely share a unit, each from one fact, copied exactly. type "column" or "bar" to compare items, "line" for change over years, "range"
for values with a 95% CI (give low and high too).
Example: {"kind": "chart", "title": "...", "chart": {"type": "column", "unit": "% weight loss",
"points": [{"label": "Semaglutide", "value": 14.9, "fact_id": "F12"}, ...]}, "notes": "..."}""",
    "diagram": """A diagram slide: 3-4 short boxes (labels of at most 6 words, an optional detail of at most
12 words) for how something works or a process ("steps"), dated events ("timeline"), a loop
("cycle"), or a system's parts ("architecture": each box lists in "feeds" the labels of the boxes
it sends its output to, e.g. {"label": "Vision encoder", "feeds": ["Language model"]}).
Boxes that state facts list their fact_ids. Use 3-4 boxes. Also give 2-3 short points (at most
16 words each) in "bullets" that explain what the diagram shows (why the order or the links
matter), each citing its ids.
Example: {"kind": "diagram", "title": "...", "diagram": {"type": "steps", "nodes": [{"label":
"Sunlight excites electrons", "detail": "...", "fact_ids": ["F2"]}, ...]}, "bullets": [{"text":
"...", "fact_ids": ["F2"]}, ...], "notes": "..."}""",
    "table": """A table slide: 2-6 rows, each a named system, method or option, compared on the same
2-4 properties. "columns" are the headings (the first one names the rows); each row has a label,
one short value per remaining column (at most 8 words, numbers copied exactly from the facts),
and the ids of the facts its values come from. Fill every cell: leave out a row (or a column)
the facts cannot fill, rather than writing "-".
Example: {"kind": "table", "title": "...", "table": {"columns": ["Model", "Parameters", "Action output",
"LIBERO success"], "rows": [{"label": "OpenVLA", "cells": ["7B", "discrete action tokens", "76.5%"],
"fact_ids": ["F3", "F9"]}, ...]}, "notes": "..."}""",
    "image": """An image slide: a photo of the thing being discussed. Give a search query of 2-4 plain
words naming what a camera would see ("solar panel on roof", "insulin pen"), not an idea
("planning session", "productivity"); a caption of at most 15 words; and 3-4 cited points beside it.
Example: {"kind": "image", "title": "...", "image": {"query": "insulin pen injection", "caption":
"Most GLP-1 drugs are weekly injections"}, "bullets": [{"text": "...", "fact_ids": ["F5"]}, ...],
"notes": "..."}""",
}


SLIDE_PROMPT = """You are writing one slide of a research presentation.

Deck: "{deck_title}", for {audience}. Section: "{section_title}".
This slide's idea: {idea}
{earlier}
Use ONLY these facts. Each line is: fact id | year | source trust (tier 1 is best) | fact.
Lines marked "background" are expert knowledge (no source): use them to explain how things work.
{facts}

{kind_rule}

{rules}
Answer with the slide only, as JSON."""


WRITING_RULES = """Rules:
- Say only what these facts and background points support. Add nothing else from your own
  knowledge: no causes, dates, years, comparisons or trends they do not state. They win over
  the slide's idea: if they do not fully support the idea, say what they do support.
- Stay on the deck's topic ({topic}): leave out facts about something else (another product,
  method or disease) unless the slide compares them with the topic and says so.
- Every number (other than a year) comes from a source fact (an F id), copied exactly.
  Background points (B ids) give no numbers.
- Cite each point's ids: F ids for what the sources say, B ids for background knowledge.
- A diagram's boxes and their order must come from the facts or background points; if they
  give no order or steps, do not invent one.
- {plain_words}
- Every point carries something specific from its fact: a number, a named example, how or why
  something happens, or a direction of effect. No general statements such as "X is effective"
  or "reached high success".
- Every number says what it measures: the metric, the benchmark or test, and the unit
  ("2.28 mean squared error on the PushT benchmark", not "an error of 2.28").
- Each point says something new: never repeat a point on this slide or an earlier one, and do
  not start points with "Latest reported".
- No citation marks or fact ids in the text; put fact ids in fact_ids (or fact_id) only.
- Points at most 22 words. The title has at most 12 words and states the finding, not the
  topic: "Nausea is common; serious harms are rare", not "Risks and safety".
- notes: 4-6 sentences (about 80-120 words) the presenter can say: explain the slide in plain
  words, give the context behind its points, and say why it matters for {audience}. Use only
  these facts and background points."""


PLAIN_WORDS = {
    "general": "This is a general audience: explain every technical term in plain words the first time "
               "(\"BGP, the protocol networks use to share routes\"), or leave the term out.",
    "technical": "This is a specialist audience: use the field's precise terms; no need to explain the basics.",
}


def writing_rules(audience: str, topic: str, depth: str) -> str:
    """The writing rules for this deck's audience, topic and depth."""
    return WRITING_RULES.format(audience=audience, topic=topic, plain_words=PLAIN_WORDS.get(depth, PLAIN_WORDS["general"]))


KIND_PART = {"bullets": "points", "key_numbers": "numbers", "comparison": "two columns", "chart": "chart",
             "diagram": "diagram", "image": "image query and caption", "table": "table"}


REWRITE_PROMPT = """A fact-checker found claims on this slide of a research presentation ("{deck_title}",
for {audience}) that its facts do not support:
{reasons}

The slide now:
{slide}

Its facts. Each line is: fact id: the fact (the source's own words; B ids are background knowledge)
{facts}

Write the slide again as a {kind} slide that says only what these facts support: correct or
drop each claim above and keep what was right. If the facts cannot carry a {kind} slide (for
example, they give no order of steps for a diagram), write a bullets slide instead.

{kind_rule}

{rules}
Answer with the slide only, as JSON."""


def section_facts(section: Section, facts: list[Fact], sources: dict[str, Source]) -> list[Fact]:
    """The facts that answer this section's questions, best first (most trusted source, then newest),
    with at most MAX_FACTS_PER_SOURCE from any one source (so one paper cannot fill a section) and
    without facts that repeat a better one in other words."""
    relevant = [fact for fact in facts if fact.question_id in section.question_ids]
    relevant.sort(key=lambda fact: (sources[fact.source_id].tier, -year_of(sources[fact.source_id])))
    shown, per_source = [], {}
    for fact in without_near_repeats(relevant):
        if per_source.get(fact.source_id, 0) < MAX_FACTS_PER_SOURCE:
            shown.append(fact)
            per_source[fact.source_id] = per_source.get(fact.source_id, 0) + 1
    return shown[:MAX_FACTS_SHOWN]


def claim_words(claim: str) -> set[str]:
    """The words that carry a claim's meaning: lower case, numbers kept, short and common words left out."""
    return {word for word in re.findall(r"[a-z0-9.%]+", claim.lower())
            if (len(word) > 3 or any(c.isdigit() for c in word)) and word not in COMMON_WORDS}


def similar(a: set[str], b: set[str]) -> bool:
    """Two claims say nearly the same thing if they share at least half their meaningful words and
    give no different numbers ("95.5% on LIBERO" and "85.5% on LIBERO" are two results, not one)."""
    numbers_a = {word for word in a if word[0].isdigit()}   # "95.5%", "2024"; not names like "sglt2"
    numbers_b = {word for word in b if word[0].isdigit()}
    if numbers_a and numbers_b and numbers_a != numbers_b:
        return False
    return bool(a and b) and len(a & b) / min(len(a), len(b)) >= SAME_FINDING


def without_near_repeats(facts: list[Fact], already: list[Fact] = ()) -> list[Fact]:
    """The facts in order, leaving out any that says nearly what an earlier one (or one in
    `already`) says: different sources often state one finding in slightly different words."""
    kept_words = [claim_words(fact.claim) for fact in already]
    kept = []
    for fact in facts:
        words = claim_words(fact.claim)
        if not any(similar(words, other) for other in kept_words):
            kept.append(fact)
            kept_words.append(words)
    return kept


def year_of(source: Source) -> int:
    return int(source.year) if source.year.isdigit() else 0


def fact_lines(facts: list[Fact], sources: dict[str, Source]) -> str:
    """One line per fact, as the prompt shows them: "F12 | 2025 | tier 1 | the claim",
    or "B3 | background | the point" for the knowledge draft's points."""
    lines = []
    for fact in facts:
        if is_background(fact):   # a knowledge-draft point: no source, no year
            lines.append(f"{fact.id} | background | {fact.claim}")
            continue
        source = sources[fact.source_id]
        lines.append(f"{fact.id} | {source.year or 'n.d.'} | tier {source.tier} | {fact.claim}")
    return "\n".join(lines)


def write_section(llm, plan: DeckPlan, section: Section, facts: dict[str, Fact], sources: dict[str, Source],
                  low: int, high: int, log=print, earlier: list[Slide] | None = None,
                  visual: str = "", background: list[Fact] | None = None,
                  expert: list[tuple[str, list[str]]] | None = None) -> list[Slide]:
    """The content slides for one section: first a short plan of up to `high` slides (kind, idea,
    facts), then each slide written and checked on its own. `background` holds the section's
    points from the knowledge draft (B ids), which the slides may use beside the source facts.
    `expert` is the expert's plan for this section (each slide's title and point ids): when given,
    the section has exactly those slides, in that order, with those titles. (`low` is kept for the caller's
    budget; a slide that cannot be made right is left out rather than shown.)"""
    used = {fact_id for slide in earlier or [] for fact_id in fact_ids_on(slide)}
    used_facts = [facts[fact_id] for fact_id in used if fact_id in facts]
    shown = without_near_repeats([fact for fact in section_facts(section, list(facts.values()), sources)
                                  if fact.id not in used], already=used_facts)   # nothing said twice
    # the section's background points come first: they teach the idea, the facts prove it
    shown = [fact for fact in background or [] if fact.id not in used] + shown
    if not shown and not expert:
        log(f"    no facts for {section.title!r}; section left out")
        return []
    context = SectionContext(plan, section, shown, sources)
    if expert:
        outline = plan_expert_section(llm, context, expert, facts, log, earlier=earlier)
    else:
        outline = plan_section(llm, context, high, visual, earlier or [], log)
    log(f"    planned: {', '.join(planned.kind for planned in outline)}")
    slides: list[Slide] = []
    for number, planned in enumerate(outline, start=1):
        slide = write_slide(llm, context, planned, facts, (earlier or []) + slides, log)
        if slide is None:
            log(f"    slide {number} ({planned.kind}) left out: it could not be made right")
        else:
            slides.append(slide)
    return slides


@dataclass
class SectionContext:
    """What every prompt of one section needs to know."""
    plan: DeckPlan
    section: Section
    shown: list[Fact]                 # this section's facts, best first
    sources: dict[str, Source]

    def questions(self) -> str:
        return "\n".join(f"- {q.question}" for q in self.plan.questions if q.id in self.section.question_ids)


# ---------------------------------------------------------------- planning a section


def plan_section(llm, context: SectionContext, count: int, visual: str, earlier: list[Slide], log=print) -> list[PlannedSlide]:
    """Which slides this section gets: kind, idea and facts for each. Code makes sure the
    suggested visual comes first, at most `count` slides are kept, and only real fact ids are used."""
    first = f" Make the first slide a {visual} slide." if visual else ""
    prompt = OUTLINE_PROMPT.format(deck_title=context.plan.title, audience=context.plan.audience,
                                   section_title=context.section.title, purpose=context.section.purpose,
                                   questions=context.questions(), earlier=already_said(earlier),
                                   facts=fact_lines(context.shown, context.sources), count=count, first=first)
    outline = []
    for attempt in (1, 2):   # one more try before falling back to a simple plan
        try:
            reply = llm.chat("lead", [{"role": "user", "content": prompt}], schema=SectionOutline.model_json_schema(),
                             think=False, max_tokens=OUTLINE_TOKENS, timeout=OUTLINE_SECONDS)
            outline = SectionOutline.model_validate(read_json(reply.text)).slides
            break
        except (LLMError, ValueError) as e:
            log(f"    could not plan the section ({type(e).__name__})" + ("; trying again" if attempt == 1 else
                                                                         "; using a simple plan"))
    return checked_outline(outline, context.shown, count, visual)


def plan_expert_section(llm, context: SectionContext, expert: list[tuple[str, list[str]]],
                        facts: dict[str, Fact], log=print, earlier: list[Slide] | None = None) -> list[PlannedSlide]:
    """The expert's slides, each with a layout and supporting source facts chosen by the writer.
    The expert's order, titles and point ids always stay; only the kind and the extra F ids come
    from the model (a slide falls back to bullets with its own points if the model gives none)."""
    lines = []
    for number, (title, ids) in enumerate(expert, start=1):
        lines.append(f"{number}. {title}")
        lines += [f"   {fact_id}: {facts[fact_id].claim}" for fact_id in ids if fact_id in facts]
    expert_ids = {fact_id for _, ids in expert for fact_id in ids}
    sourced = [fact for fact in context.shown if fact.id not in expert_ids and not is_background(fact)]
    prompt = EXPERT_OUTLINE_PROMPT.format(
        deck_title=context.plan.title, audience=context.plan.audience, section_title=context.section.title,
        purpose=context.section.purpose, expert_slides="\n".join(lines),
        facts=fact_lines(sourced, context.sources) or "(none)",
        image_rule=IMAGE_RULES.get(context.plan.depth, IMAGE_RULES["general"]))
    answer: list[PlannedSlide] = []
    try:
        reply = llm.chat("lead", [{"role": "user", "content": prompt}], schema=SectionOutline.model_json_schema(),
                         think=False, max_tokens=OUTLINE_TOKENS, timeout=OUTLINE_SECONDS)
        answer = SectionOutline.model_validate(read_json(reply.text)).slides
    except (LLMError, ValueError) as e:
        log(f"    could not plan the layouts ({type(e).__name__}); using points slides")
    known_sources = {fact.id for fact in sourced}
    taken: set[str] = set()
    planned = []
    for number, (title, ids) in enumerate(expert):
        chosen = answer[number] if number < len(answer) else None
        extra = [i for i in (chosen.fact_ids if chosen else []) if i in known_sources and i not in taken]
        taken |= set(extra)
        planned.append(PlannedSlide(kind=chosen.kind if chosen else "bullets", idea=title,
                                    fact_ids=[i for i in ids if i in facts] + extra, title=title))
    return varied_layouts(planned, [slide.kind for slide in earlier or []], log)


def varied_layouts(planned: list[PlannedSlide], kinds_before: list[str], log=print) -> list[PlannedSlide]:
    """Keep the deck dense and varied: a visual layout never follows the same layout, there are
    at most MAX_DIAGRAMS diagrams and MAX_PICTURES photos in the deck; a slide that breaks a rule
    becomes a bullets slide (its points and facts stay)."""
    kinds = list(kinds_before)
    result = []
    for slide in planned:
        kind = slide.kind
        repeated = kinds and kinds[-1] == kind and kind in VISUAL_KINDS
        too_many = (kind == "diagram" and kinds.count("diagram") >= MAX_DIAGRAMS) or \
                   (kind == "image" and kinds.count("image") >= MAX_PICTURES)
        if repeated or too_many:
            log(f"    {slide.title or slide.idea!r}: a {kind} slide again, so points instead")
            slide = slide.model_copy(update={"kind": "bullets"})
        kinds.append(slide.kind)
        result.append(slide)
    return result


def checked_outline(outline: list[PlannedSlide], shown: list[Fact], count: int, visual: str) -> list[PlannedSlide]:
    """The model's plan made safe: real fact ids only, each on one slide (so no finding is repeated),
    at most `count` slides, the visual first.
    Without a usable plan, the facts are shared out over plain slides."""
    known = {fact.id for fact in shown}
    kept, taken = [], set()
    for planned in outline:
        planned.fact_ids = [fact_id for fact_id in dict.fromkeys(planned.fact_ids)   # real, and not on an earlier slide
                            if fact_id in known and fact_id not in taken]
        taken |= set(planned.fact_ids)
        if planned.fact_ids:
            kept.append(planned)
    if not kept:
        kept = simple_outline(shown, count)
    kept = kept[:count]
    if visual:
        wanted = next((planned for planned in kept if planned.kind == visual), None)
        if wanted is None:
            kept[0] = kept[0].model_copy(update={"kind": visual})
        else:
            kept.remove(wanted)
            kept.insert(0, wanted)
    return kept


def simple_outline(shown: list[Fact], count: int) -> list[PlannedSlide]:
    """A plan without the model: the facts shared out in order over `count` bullets slides."""
    count = max(1, min(count, len(shown) // 2 or 1))
    size = -(-len(shown) // count)   # facts per slide, rounded up
    return [PlannedSlide(kind="bullets", idea="the main findings of these facts",
                         fact_ids=[fact.id for fact in shown[i:i + size]])
            for i in range(0, size * count, size) if shown[i:i + size]]


# ---------------------------------------------------------------- writing one slide


def write_slide(llm, context: SectionContext, planned: PlannedSlide, facts: dict[str, Fact],
                earlier: list[Slide], log=print) -> Slide | None:
    """One slide as planned, checked; mistakes go back to the model (REPAIR_ROUNDS times), a slide
    that is only thin gets one try to be fuller. A visual slide that cannot be made right is
    tried once more as a bullets slide; None if even that fails. Points that repeat an earlier
    point (on this slide or before) are dropped."""
    slide = attempt_slide(llm, context, planned, facts, earlier, log)
    if slide is None and planned.kind != "bullets":
        log(f"    {planned.kind} slide did not work; trying it as a bullets slide")
        slide = attempt_slide(llm, context, planned.model_copy(update={"kind": "bullets"}), facts, earlier, log)
    if slide is not None and planned.title:   # the expert's title, so the slides follow its plan
        slide = slide.model_copy(update={"title": fit_words(planned.title, MAX_TITLE_WORDS), "topic_title": True})
    return without_repeated_points(slide, earlier, log) if slide is not None else None


def said_on(slides: list[Slide]) -> list[set[str]]:
    """The meaningful words of every point, number and column point on these slides."""
    texts = []
    for slide in slides:
        texts += [bullet.text for bullet in slide.bullets]
        texts += [f"{key.value} {key.label}" for key in slide.numbers]
        texts += [bullet.text for column in slide.columns for bullet in column.bullets]
    return [claim_words(text) for text in texts]


def without_repeated_points(slide: Slide, earlier: list[Slide], log=print) -> Slide | None:
    """The slide without points that say what an earlier point already said; None if a points
    slide is left with fewer than 2 points (then it adds nothing new)."""
    if not slide.bullets and not slide.columns and not slide.numbers:
        return slide
    known = said_on(earlier)
    used_before = {fact_id for other in earlier for fact_id in fact_ids_on(other)}

    def is_repeat(bullet: Bullet) -> bool:
        """Says what an earlier point said: in similar words, or by citing only background points
        already used (a background point is one statement, so citing it again repeats it)."""
        words = claim_words(bullet.text)
        only_used_background = (bullet.fact_ids and all(i.startswith("B") for i in bullet.fact_ids)
                                and set(bullet.fact_ids) <= used_before)
        if any(similar(words, other) for other in known) or only_used_background:
            log(f"    dropped a repeated point: {bullet.text[:80]}")
            return True
        known.append(words)
        return False

    kept = [bullet for bullet in slide.bullets if not is_repeat(bullet)]
    shown_numbers = {key.fact_id for other in earlier for key in other.numbers} | \
                    {(key.value, key.label.lower()) for other in earlier for key in other.numbers}
    numbers = [key for key in slide.numbers
               if key.fact_id not in shown_numbers and (key.value, key.label.lower()) not in shown_numbers]
    if slide.kind == "key_numbers" and len(numbers) < len(slide.numbers):
        log(f"    dropped {len(slide.numbers) - len(numbers)} number(s) already shown on an earlier slide")
        if len(numbers) < 2:
            log(f"    slide {slide.title!r} left out: its numbers were already shown")
            return None
        slide = slide.model_copy(update={"numbers": numbers})
    columns = [column.model_copy(update={"bullets": [b for b in column.bullets if not is_repeat(b)]})
               for column in slide.columns]
    if len(kept) == len(slide.bullets) and columns == slide.columns:
        return slide
    too_thin = (slide.kind == "bullets" and len(kept) < 2) or any(len(c.bullets) < 2 for c in columns)
    if too_thin:
        log(f"    slide {slide.title!r} left out: it mostly repeated earlier points")
        return None
    return slide.model_copy(update={"bullets": kept, "columns": columns})


def attempt_slide(llm, context: SectionContext, planned: PlannedSlide, facts: dict[str, Fact],
                  earlier: list[Slide], log=print) -> Slide | None:
    prompt = slide_prompt(context, planned, earlier)
    best, problems = ask_for_slide(llm, prompt, planned.kind, facts)
    thin_retry_done = False
    for _ in range(REPAIR_ROUNDS):
        wrong = [p for p in problems if not p.startswith(THIN)]
        if not problems or (not wrong and thin_retry_done):
            break
        thin_retry_done = thin_retry_done or not wrong
        retry = (f"{prompt}\n\nYour previous answer had these problems:\n- "
                 + "\n- ".join(p.removeprefix(THIN) for p in problems)
                 + "\n\nWrite the slide again with these problems fixed. Where a number does not match its "
                   "fact, copy it exactly from the fact or leave that number out.")
        slide, new_problems = ask_for_slide(llm, retry, planned.kind, facts)
        if slide is not None and (best is None or len(new_problems) <= len(problems)):
            best, problems = slide, new_problems
        elif best is None:
            problems = new_problems
    if best is not None:
        for problem in problems:
            log(f"    kept, though still thin: {problem.removeprefix(THIN)}")
    else:
        log(f"    {planned.kind} slide failed: " + " | ".join(p[:160] for p in problems[:2]))
    return best


def slide_prompt(context: SectionContext, planned: PlannedSlide, earlier: list[Slide]) -> str:
    """The prompt for one slide: its planned facts first, then the rest of the section's facts
    (a chart or a comparison may need one more)."""
    used = {fact_id for slide in earlier for fact_id in fact_ids_on(slide)}
    planned_facts = [fact for fact in context.shown if fact.id in planned.fact_ids]
    others = [fact for fact in context.shown if fact.id not in planned.fact_ids and fact.id not in used][:EXTRA_FACTS]
    facts = fact_lines(planned_facts, context.sources)
    if others:
        facts += "\nAlso available if needed:\n" + fact_lines(others, context.sources)
    return SLIDE_PROMPT.format(deck_title=context.plan.title, audience=context.plan.audience,
                               section_title=context.section.title, idea=planned.idea,
                               earlier=already_said(earlier), facts=facts, kind_rule=KIND_RULES[planned.kind],
                               rules=writing_rules(context.plan.audience, context.plan.topic, context.plan.depth))


def read_json(text: str):
    """The JSON in a model's answer. flint sometimes repeats a key with an empty value at the end
    ({"slides": [...], "slides": []}); normally the last copy wins, so here the first filled one does."""
    def first_filled(pairs):
        result = {}
        for key, value in pairs:
            if key not in result or (not result[key] and value):
                result[key] = value
        return result
    return json.loads(json_part(text), object_pairs_hook=first_filled)


def ask_for_slide(llm, prompt: str, kind: str, facts: dict[str, Fact]) -> tuple[Slide | None, list[str]]:
    """Ask for one slide: (the slide if it passed every check, else None; what is wrong or thin)."""
    try:
        reply = llm.chat("lead", [{"role": "user", "content": prompt}], schema=Slide.model_json_schema(),
                         think=False, max_tokens=SLIDE_TOKENS, timeout=SLIDE_SECONDS)
        item = read_json(reply.text)
    except LLMError as e:
        return None, [f"no answer from the model: {e}"]
    except ValueError:
        return None, ["the answer was not one slide as JSON"]
    if isinstance(item, dict) and isinstance(item.get("slides"), list) and item["slides"]:
        item = item["slides"][0]          # a list of one slide is fine too
    if isinstance(item, dict):
        item = {**item, "kind": item.get("kind") or kind}
    try:
        slide = Slide.model_validate(rescue_kind(item))
    except ValidationError as e:
        return None, ["; ".join(error["msg"] for error in e.errors())]
    if slide.kind != kind:   # a planned diagram, chart or numbers slide must not quietly become points
        return None, [f"this must be a {kind} slide (with its {KIND_PART[kind]}), not a {slide.kind} slide"]
    citation_problems = slide_problems(1, slide, facts)
    if citation_problems:
        return None, citation_problems
    return slide, thin_parts(1, slide)


def rewrite_slide(llm, deck: Deck, slide: Slide, reasons: list[str], facts: dict[str, Fact]) -> Slide | None:
    """The slide written again so it says only what its facts support, given the fact-checker's
    reasons; None if no good slide came back (then the fact-check removes what it must)."""
    if slide.kind not in KIND_RULES:
        return None
    cited = [facts[fact_id] for fact_id in fact_ids_on(slide) if fact_id in facts]
    if not cited:
        return None
    prompt = REWRITE_PROMPT.format(
        deck_title=deck.title, audience=deck.audience, reasons="\n".join(f"- {reason}" for reason in reasons),
        slide=outline_of([slide]), kind=slide.kind, kind_rule=KIND_RULES[slide.kind],
        facts="\n".join(f'{fact.id}: {fact.claim} (the source: "{fact.quote}")' for fact in cited),
        rules=writing_rules(deck.audience, deck.title, "general"))
    rewritten, problems = ask_for_slide(llm, prompt, slide.kind, facts)
    if rewritten is None and slide.kind != "bullets":   # the prompt allows a bullets slide instead
        rewritten, problems = ask_for_slide(llm, prompt, "bullets", facts)
    if rewritten is None:
        return None
    rewritten = without_repeated_points(rewritten, [], log=lambda line: None)   # no point said twice on it
    if rewritten is None:
        return None
    keep = {"section": slide.section, "topic_title": slide.topic_title}   # its place in the deck's plan
    if slide.topic_title:
        keep["title"] = slide.title   # the expert's title stays
    if rewritten.kind == "image":
        keep["picture"] = slide.picture
    return rewritten.model_copy(update=keep)


def suggest_visual(section: Section, shown: list[Fact], already: list[str], explains: bool = False) -> str:
    """The visual slide kind to start this section with, so every section has one.
    (The writer is also asked for at least one more visual, so numbers still get their charts.)

    image    the first section (a photo sets the scene)
    diagram  the first section after it that explains how something works or is a process
    image    every other section, up to MAX_PICTURES photos per deck
    chart    when 3+ of its facts give percentages or money figures (alternating with key_numbers)
    image    otherwise
    """
    if not already:
        return "image"
    if "diagram" not in already and (explains or PROCESS_WORDS.search(f"{section.title} {section.purpose}")):
        return "diagram"
    if already[-1] != "image" and already.count("image") < MAX_PICTURES:
        return "image"
    if sum(1 for fact in shown if FIGURE.search(fact.claim)) >= 3:
        return "key_numbers" if already[-1] == "chart" else "chart"
    return "image" if already.count("image") < MAX_PICTURES else ""


def already_said(earlier: list[Slide]) -> str:
    """The slides written for earlier sections, so this section does not repeat their findings."""
    if not earlier:
        return ""
    return "\nAlready said on earlier slides; do not repeat these findings:\n" + outline_of(earlier) + "\n"


def rescue_kind(item: dict) -> dict:
    """flint sometimes labels a list of points as key_numbers but puts them in "bullets" and
    leaves "numbers" empty. The points themselves are fine, so the slide becomes a bullets slide."""
    if not isinstance(item, dict) or not item.get("bullets"):
        return item
    if item.get("kind") == "key_numbers" and not item.get("numbers"):
        return {**item, "kind": "bullets"}
    if item.get("kind") in ("title", "agenda", "section", "takeaways"):   # only code makes these slides
        return {**item, "kind": "bullets"}
    return item


def is_empty(cell: str) -> bool:
    """A table cell with nothing in it: "", "-", "–", "n/a", "N/A", "unknown"."""
    return cell.strip().lower() in ("", "-", "–", "—", "n/a", "na", "unknown", "not reported")


def thin_parts(position: int, slide: Slide) -> list[str]:
    """What makes a correct slide too thin: few points, or notes too short to explain it."""
    thin = []
    if slide.kind == "bullets" and len(slide.bullets) < MIN_POINTS:
        thin.append(f"{THIN}slide {position} ({slide.title!r}) has only {len(slide.bullets)} points; give {MIN_POINTS}-6")
    if slide.kind == "image" and len(slide.bullets) < MIN_POINTS - 1:
        thin.append(f"{THIN}slide {position} ({slide.title!r}) has only {len(slide.bullets)} points beside the "
                    f"photo; give {MIN_POINTS - 1}-4")
    empty_cells = [row.label for row in slide.table.rows if any(is_empty(cell) for cell in row.cells)] \
        if slide.table else []
    if empty_cells:
        thin.append(f"{THIN}slide {position} ({slide.title!r}): rows {', '.join(empty_cells)} have empty cells; fill "
                    "every cell from the facts, or leave out the row or column they cannot fill")
    if slide.diagram and slide.bullets and len(slide.diagram.nodes) > MAX_DIAGRAM_BOXES:
        thin.append(f"{THIN}slide {position} ({slide.title!r}): use at most {MAX_DIAGRAM_BOXES} boxes, so the "
                    "text stays readable")
    if slide.kind == "diagram" and len(slide.bullets) < 2:
        thin.append(f"{THIN}slide {position} ({slide.title!r}): add 2-3 points in \"bullets\" that explain "
                    "what the diagram shows")
    if slide.kind == "comparison" and any(len(column.bullets) < 3 for column in slide.columns):
        thin.append(f"{THIN}slide {position} ({slide.title!r}): give each column 3-5 points")
    if len(slide.notes.split()) < MIN_NOTE_WORDS:
        thin.append(f"{THIN}slide {position} ({slide.title!r}): the notes are too short; write 80-120 words that "
                    "explain the slide")
    return thin


# ---------------------------------------------------------------- sharing out the slides


def uses_dividers(plan: DeckPlan) -> bool:
    """Section dividers only when, after adding them, every section still has room for 3 content slides
    (dividers carry no content, so they must not crowd it out)."""
    sections = len(plan.sections)
    return plan.slide_count - FIXED_SLIDES - sections >= 3 * sections


def slide_budget(plan: DeckPlan, facts: list[Fact]) -> list[tuple[int, int]]:
    """For each section, how many content slides to ask for, as (fewest, most).
    The plan's slide count is shared out in proportion to how many facts each section has."""
    dividers = len(plan.sections) if uses_dividers(plan) else 0
    available = max(len(plan.sections), plan.slide_count - FIXED_SLIDES - dividers)
    weights = [max(1, sum(1 for fact in facts if fact.question_id in section.question_ids))
               for section in plan.sections]
    budget = []
    for weight in weights:
        # half the slides shared equally (every section matters), half by how many facts it has
        share = available * (0.5 / len(weights) + 0.5 * weight / sum(weights))
        most = min(MAX_PER_SECTION, max(MIN_PER_SECTION, round(share)))
        budget.append((max(1, most - 1), most))
    return budget


# ---------------------------------------------------------------- closing


class Closing(BaseModel):
    subtitle: str = Field(description=f"one line under the deck title, at most {MAX_TITLE_WORDS} words")
    takeaways: list[Bullet] = Field(min_length=3, max_length=5,
                                    description="the deck's 3-5 most important messages, each citing its fact ids")
    notes: str = Field(description="2-4 sentences to close the talk")

    @field_validator("subtitle")
    @classmethod
    def subtitle_short_enough(cls, subtitle: str) -> str:
        words = len(subtitle.split())
        if words > MAX_TITLE_WORDS:
            raise ValueError(f"subtitle has {words} words; shorten it to at most {MAX_TITLE_WORDS}")
        return subtitle.strip()


CLOSING_PROMPT = """These are the slides of a research presentation, "{deck_title}", for {audience}:

{outline}

Write:
- subtitle: one line to go under the title on the first slide (at most {title_words} words).
  It adds what the title does not say (the scope or the main finding); it must not repeat the title;
- takeaways: the 3 to 5 most important messages of the whole deck, each at most 22 words,
  each listing the fact ids of the points it sums up;
- notes: 2-4 sentences the presenter can say to close the talk.
Use only what the slides say. Add nothing new."""


def write_closing(llm, plan: DeckPlan, slides: list[Slide], facts: dict[str, Fact],
                  log=print) -> tuple[str, Slide | None]:
    """The subtitle for the title slide and the takeaways slide, summed up from the written slides."""
    prompt = CLOSING_PROMPT.format(deck_title=plan.title, audience=plan.audience, outline=outline_of(slides),
                                   title_words=MAX_TITLE_WORDS)
    try:
        closing = llm.structured("lead", prompt, Closing, think=False, max_tokens=WRITING_TOKENS,
                                 timeout=WRITING_SECONDS)
    except LLMError as e:
        log(f"    could not write the takeaways: {e}")
        return "", None
    for bullet in closing.takeaways:   # keep only real fact ids; a takeaway may also cite none
        bullet.fact_ids = [fact_id for fact_id in bullet.fact_ids if fact_id in facts]
    takeaways = Slide(kind="takeaways", title=TAKEAWAYS_TITLE, bullets=closing.takeaways, notes=closing.notes)
    return closing.subtitle, takeaways


def outline_of(slides: list[Slide]) -> str:
    """The written slides as short text: each title, then its points with their fact ids."""
    lines = []
    for slide in slides:
        lines.append(slide.title)
        for bullet in slide.bullets:
            lines.append(f"  - {bullet.text} [{', '.join(bullet.fact_ids)}]")
        for key in slide.numbers:
            lines.append(f"  - {key.value}: {key.label} [{key.fact_id}]")
        for column in slide.columns:
            for bullet in column.bullets:
                lines.append(f"  - {column.heading}: {bullet.text} [{', '.join(bullet.fact_ids)}]")
    return "\n".join(lines)


# ---------------------------------------------------------------- the whole deck


def write_deck(llm, plan: DeckPlan, facts: dict[str, Fact], sources: dict[str, Source], log=print,
               draft: KnowledgeDraft | None = None) -> Deck:
    """The whole deck: title, agenda, each section's slides (with dividers if there is room), takeaways.
    With the knowledge draft, each section has the slides the expert planned for it."""
    budget = slide_budget(plan, list(facts.values()))
    dividers = uses_dividers(plan)
    body, content, covered, visuals = [], [], [], []
    for number, (section, (low, high)) in enumerate(zip(plan.sections, budget), start=1):
        background = [fact for fact in facts.values() if fact.question_id == f"background:{number}"]
        explains = any(q.kind == "explain" for q in plan.questions if q.id in section.question_ids)
        expert = expert_slides(draft, number)
        visual = "" if expert else suggest_visual(section, section_facts(section, list(facts.values()), sources),
                                                  visuals, explains)
        visuals.append(visual)
        if expert:
            log(f"\n{section.title}: the expert's {len(expert)} slide(s)")
        else:
            log(f"\n{section.title}: asking for {low}-{high} slide(s)" + (f", starting with a {visual}" if visual else ""))
        slides = write_section(llm, plan, section, facts, sources, low, high, log, earlier=content, visual=visual,
                               background=background, expert=expert)
        if not slides:
            continue
        slides = [slide.model_copy(update={"section": number}) for slide in slides]
        covered.append((number, section.title, [slide.title for slide in slides]))
        if dividers:
            body.append(Slide(kind="section", title=fit_words(section.title, MAX_TITLE_WORDS), section=number))
        body += slides
        content += slides
    if not content:
        raise WriterError("no section could be written; check the research for this topic")

    log("\nClosing ...")
    subtitle, takeaways = write_closing(llm, plan, content, facts, log)
    title = Slide(kind="title", title=fit_words(plan.title, MAX_TITLE_WORDS), subtitle=subtitle)
    slides = [title]
    if len(covered) >= 2:   # an agenda of one item is not an agenda
        slides.append(Slide(kind="agenda", title=AGENDA_TITLE,
                            bullets=[Bullet(text=name, fact_ids=[], detail=agenda_detail(titles, name), section=number)
                                     for number, name, titles in covered]))
    slides += body
    if takeaways:
        slides.append(takeaways)
    return Deck(title=plan.title, subtitle=subtitle, audience=plan.audience,
                citation_style=plan.citation_style, slides=slides)


def without_repeats_on_slides(deck: Deck) -> Deck:
    """The deck with no point said twice on the same slide (a slide that would be left too thin
    keeps its points as they are)."""
    slides = []
    for slide in deck.slides:
        if slide.kind in ("bullets", "comparison", "image", "diagram", "key_numbers"):
            slide = without_repeated_points(slide, [], log=lambda line: None) or slide
        slides.append(slide)
    return deck.model_copy(update={"slides": slides})


def refresh_agenda(deck: Deck) -> Deck:
    """The deck with its agenda and section dividers matching the slides that are left (the
    fact-check may remove slides): a part with no slides left loses its agenda item and its
    divider, and each item lists its current slide titles. An agenda of one item is dropped."""
    titles: dict[int, list[str]] = {}
    for slide in deck.slides:
        if slide.section and slide.kind not in ("section", "agenda"):
            titles.setdefault(slide.section, []).append(slide.title)
    slides = []
    for slide in deck.slides:
        if slide.kind == "section" and slide.section and slide.section not in titles:
            continue   # a divider for a part that has no slides left
        if slide.kind == "agenda":
            items = [item.model_copy(update={"detail": agenda_detail(titles[item.section], item.text)})
                     for item in slide.bullets if not item.section or item.section in titles]
            if len(items) < 2:
                continue
            slide = slide.model_copy(update={"bullets": items})
        slides.append(slide)
    return deck.model_copy(update={"slides": slides})


def agenda_detail(titles: list[str], heading: str = "") -> str:
    """What one part of the deck covers, for its agenda line: its first slide titles, shortened,
    leaving out a title that only repeats the part's own heading."""
    heading_words = claim_words(heading)
    useful = [title for title in titles if not (heading_words and similar(claim_words(title), heading_words))]
    return " · ".join(fit_words(title, 7) for title in useful[:AGENDA_DETAILS])


def fit_words(text: str, limit: int) -> str:
    """Shorten text to `limit` words (with "…") when a plan title is longer than a slide title may be."""
    words = text.split()
    return text if len(words) <= limit else " ".join(words[:limit]) + "…"


def load_research(folder: Path) -> tuple[DeckPlan, dict[str, Fact], dict[str, Source]]:
    """Read a research run (plan.json, evidence.json, background.json, sources.json) back in."""
    plan = DeckPlan.model_validate_json((folder / "plan.json").read_text())
    facts = [Fact(**item) for item in json.loads((folder / "evidence.json").read_text())]
    facts += load_background(folder)   # the knowledge draft's points (B1, B2, ...), if this run has them
    sources = [Source(**item) for item in json.loads((folder / "sources.json").read_text())]
    findings = [fact for fact in facts if is_a_finding(fact.claim)]   # older runs may hold "the text does not say..."
    return plan, {fact.id: fact for fact in findings}, {source.id: source for source in sources}


def save_deck(deck: Deck, folder: Path) -> Path:
    """The slide spec as deck.json, next to the research files (the builder reads it from there)."""
    path = folder / "deck.json"
    path.write_text(deck.model_dump_json(indent=2))
    return path


def load_deck(folder: Path) -> Deck | None:
    """deck.json from an earlier run, or None if there is none yet."""
    path = folder / "deck.json"
    return Deck.model_validate_json(path.read_text()) if path.exists() else None
