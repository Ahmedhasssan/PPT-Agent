"""
Write the slides: the lead model turns the research into a Deck, one section at a time.

Code builds the title, agenda and section slides; the model writes each section's content
slides from that section's facts only, then the closing takeaways. Every answer is checked:
slide rules by pydantic (slides.py), citations by check_citations. Problems go back to the
model once; anything still broken is dropped rather than shown.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, field_validator

from .facts import Fact, is_a_finding
from .llm import LLMError
from .plan import DeckPlan, Section
from .slides import MAX_TITLE_WORDS, Bullet, Deck, Slide, slide_problems
from .sources import Source

MAX_FACTS_SHOWN = 40     # per section; more would crowd the prompt
SECTION_KINDS = ("bullets", "key_numbers", "comparison", "chart", "diagram", "image")
FIXED_SLIDES = 3         # title, agenda and takeaways (the builder adds references after these)
MAX_PER_SECTION = 4      # the most content slides one section may have (as in SectionDraft)
PROCESS_WORDS = re.compile(r"\b(implement\w*|process\w*|steps?|how|timeline|history|adoption|mechanism\w*|"
                           r"pathway\w*|method\w*|procedure\w*|stages?|workflow\w*|cycle)\b", re.I)
FIGURE = re.compile(r"\d+(\.\d+)?\s*(%|percent|per cent|\$|billion|million)|\$\s*\d", re.I)
WRITING_SECONDS = 120   # a normal section takes 3-40 s; Ollama 0.40.16 sometimes stalls one answer for many minutes
WRITING_TOKENS = 4000    # thinking is off for writing (it ran past 16000 tokens without answering);
                         # an answer takes about 500 tokens, so this only stops a runaway
TAKEAWAYS_TITLE = "Key takeaways"
AGENDA_TITLE = "Agenda"


class WriterError(Exception):
    pass


class SectionDraft(BaseModel):
    slides: list[Slide] = Field(min_length=1, max_length=4)

    @field_validator("slides")
    @classmethod
    def content_kinds_only(cls, slides: list[Slide]) -> list[Slide]:
        for slide in slides:
            if slide.kind not in SECTION_KINDS:
                raise ValueError(f"slide {slide.title!r} is a {slide.kind} slide; "
                                 f"a section may only use {', '.join(SECTION_KINDS)}")
        return slides


SECTION_PROMPT = """You are writing slides for a research presentation.

Deck: "{deck_title}", for {audience}.
This section: "{section_title}". Its purpose: {purpose}
Write {low} to {high} slides for this section.{suggestion}
{earlier}
Use ONLY these facts. Each line is: fact id | year | source trust (tier 1 is best) | fact
{facts}

Slide kinds:
- bullets: 2-6 short points; every point lists the ids of the facts it is based on.
- key_numbers: 2-4 striking numbers, each with a short label and the ONE fact id it comes
  from. Copy each number exactly as its fact states it ("17.8%", not "18%"). The numbers go
  in "numbers", not in "bullets". Example: {{"kind": "key_numbers", "title": "...", "numbers":
  [{{"value": "74.2%", "label": "had stomach side effects on semaglutide", "fact_id": "F99"}}, ...]}}
- comparison: exactly 2 columns (for example benefits and risks), 2-5 cited points each.
- chart: 3-8 values in the SAME unit that are worth comparing, each from one fact, copied
  exactly. type "column" or "bar" to compare items, "line" for change over years, "range"
  for values with a 95% CI (give low and high too). Example: {{"kind": "chart", "title": "...",
  "chart": {{"type": "column", "unit": "% weight loss", "points": [{{"label": "Semaglutide",
  "value": 14.9, "fact_id": "F12"}}, ...]}}}}
- diagram: 3-7 short boxes for a process ("steps"), dated events ("timeline") or a loop
  ("cycle"); boxes that state facts list their fact_ids. Example: {{"kind": "diagram",
  "title": "...", "diagram": {{"type": "steps", "nodes": [{{"label": "Recruit companies"}}, ...]}}}}
- image: a real photo helps (a device, a place, an organism, a procedure). Give a search
  query of 2-4 plain words naming what a camera would see ("office desk with laptop",
  "insulin pen"), not an idea ("planning session", "productivity"); and a caption.
  Add 2-4 cited points beside the photo. At most ONE image
  slide per section. Example: {{"kind": "image", "title": "...", "image": {{"query":
  "insulin pen injection", "caption": "Most GLP-1 drugs are weekly injections"}}}}
Choose the kind that fits the facts: chart when 3+ facts give comparable numbers in one unit;
key_numbers for 2-4 striking but unrelated numbers; comparison when the section weighs two
sides; diagram for a process or timeline; bullets otherwise. Vary the kinds across slides.
Where the facts allow it, make at least one slide in this section visual (chart, key_numbers,
diagram or image) rather than only bullets.

Rules:
- Say only what the cited facts support. Add nothing from your own knowledge.
- Prefer recent facts and tier 1-2 sources. Do not repeat the same finding twice.
- Every point carries something specific from its fact: a number, a named trial or drug,
  or a direction of effect. No general statements such as "X is effective".
- No citation marks or fact ids in the text; put fact ids in fact_ids (or fact_id) only.
- Points at most 22 words. Titles at most 12 words and state the finding, not the topic:
  "Nausea is common; serious harms are rare", not "Risks and safety".
- notes: 2-5 sentences the presenter can say, using only these facts."""


def section_facts(section: Section, facts: list[Fact], sources: dict[str, Source]) -> list[Fact]:
    """The facts that answer this section's questions, best first: most trusted source, then newest."""
    relevant = [fact for fact in facts if fact.question_id in section.question_ids]
    relevant.sort(key=lambda fact: (sources[fact.source_id].tier, -year_of(sources[fact.source_id])))
    return relevant[:MAX_FACTS_SHOWN]


def year_of(source: Source) -> int:
    return int(source.year) if source.year.isdigit() else 0


def fact_lines(facts: list[Fact], sources: dict[str, Source]) -> str:
    """One line per fact, as the prompt shows them: "F12 | 2025 | tier 1 | the claim" """
    lines = []
    for fact in facts:
        source = sources[fact.source_id]
        lines.append(f"{fact.id} | {source.year or 'n.d.'} | tier {source.tier} | {fact.claim}")
    return "\n".join(lines)


# ---------------------------------------------------------------- one section


def write_section(llm, plan: DeckPlan, section: Section, facts: dict[str, Fact], sources: dict[str, Source],
                  low: int, high: int, log=print, earlier: list[Slide] | None = None,
                  visual: str = "") -> list[Slide]:
    """The content slides for one section. Each slide is checked on its own; broken ones get one
    chance to be fixed, and whichever answer has more good slides is kept."""
    shown = section_facts(section, list(facts.values()), sources)
    if not shown:
        log(f"    no facts for {section.title!r}; section left out")
        return []
    details = dict(deck_title=plan.title, audience=plan.audience, section_title=section.title,
                   purpose=section.purpose, low=low, high=high, facts=fact_lines(shown, sources),
                   earlier=already_said(earlier or []))
    prompt = SECTION_PROMPT.format(**details, suggestion=suggestion_line(visual))
    best = checked_answer(llm, prompt, facts, low)
    if best.problems:  # one repair round, with the exact problems shown; the writer may now pick any kind
        log(f"    {len(best.problems)} problem(s); asking for a fix")
        free_choice = SECTION_PROMPT.format(**details, suggestion="")
        retry = (f"{free_choice}\n\nYour previous answer had these problems:\n- " + "\n- ".join(best.problems)
                 + "\n\nWrite all the slides for this section again, with these problems fixed.")
        second = checked_answer(llm, retry, facts, low)
        if len(second.slides) > len(best.slides):
            best = second
    for problem in best.problems:
        log(f"    still a problem, left out: {problem}")
    if len(best.slides) > high:  # the model may write more than asked; the deck must keep its length
        kept = trim(best.slides, high)
        extra = [f"{slide.kind}: {slide.title}" for slide in best.slides if slide not in kept]
        log(f"    {len(extra)} slide(s) over this section's limit of {high}, left out: {extra}")
        return kept
    return best.slides


def trim(slides: list[Slide], limit: int) -> list[Slide]:
    """Keep `limit` slides in their order, cutting plain bullet slides first so charts, numbers,
    diagrams and photos (which carry the most) survive."""
    kept = list(slides)
    while len(kept) > limit:
        bullets = [slide for slide in kept if slide.kind == "bullets"]
        kept.remove(bullets[-1] if bullets else kept[-1])
    return kept


def suggest_visual(section: Section, shown: list[Fact], already: list[str]) -> str:
    """A visual slide kind to ask for in this section, or "" to leave the choice to the writer.

    diagram  when the section is about a process (implementation, steps, timeline, ...)
    image    one photo per deck, in the first section (it sets the scene)
    chart    when 3+ of its facts give percentages or money figures (alternating with key_numbers)
    """
    if PROCESS_WORDS.search(f"{section.title} {section.purpose}") and "diagram" not in already:
        return "diagram"
    if not already:
        return "image"
    if sum(1 for fact in shown if FIGURE.search(fact.claim)) >= 3:
        return "key_numbers" if already and already[-1] == "chart" else "chart"
    return ""


def suggestion_line(visual: str) -> str:
    if not visual:
        return ""
    return f"\nMake the first slide of this section a {visual} slide."


def already_said(earlier: list[Slide]) -> str:
    """The slides written for earlier sections, so this section does not repeat their findings."""
    if not earlier:
        return ""
    return "\nAlready said on earlier slides; do not repeat these findings:\n" + outline_of(earlier) + "\n"


def rescue_kind(item: dict) -> dict:
    """flint sometimes labels a list of points as key_numbers but puts them in "bullets" and
    leaves "numbers" empty. The points themselves are fine, so the slide becomes a bullets slide."""
    if isinstance(item, dict) and item.get("kind") == "key_numbers" and not item.get("numbers") and item.get("bullets"):
        return {**item, "kind": "bullets"}
    return item


@dataclass
class Answer:
    slides: list[Slide]   # slides that passed every check
    problems: list[str]   # what was wrong with the rest


def checked_answer(llm, prompt: str, facts: dict[str, Fact], low: int) -> Answer:
    """Ask once and keep only the slides that pass every check (shape, length, citations)."""
    try:
        slides, problems = ask_for_slides(llm, prompt)
    except LLMError as e:
        return Answer([], [f"no answer from the model: {e}"])
    good = []
    for position, slide in enumerate(slides, start=1):
        citation_problems = slide_problems(position, slide, facts)
        if citation_problems:
            problems += citation_problems
        else:
            good.append(slide)
    if len(good) < low:
        problems.append(f"this section needs at least {low} good slides; {len(good)} passed the checks")
    return Answer(good, problems)


def ask_for_slides(llm, prompt: str) -> tuple[list[Slide], list[str]]:
    """Ask for a section's slides and check each one on its own: (the good slides, problems with the rest)."""
    reply = llm.chat("lead", [{"role": "user", "content": prompt}], schema=SectionDraft.model_json_schema(),
                     think=False, max_tokens=WRITING_TOKENS, timeout=WRITING_SECONDS)
    try:
        items = json.loads(reply.text)["slides"]
    except (ValueError, KeyError, TypeError):
        return [], ['the answer was not JSON with a "slides" list']
    good, problems = [], []
    for position, item in enumerate(items[:MAX_PER_SECTION], start=1):
        try:
            slide = Slide.model_validate(rescue_kind(item))
        except ValidationError as e:
            problems.append(f"slide {position}: " + "; ".join(error["msg"] for error in e.errors()))
            continue
        if slide.kind not in SECTION_KINDS:
            problems.append(f"slide {position}: a section may only use {', '.join(SECTION_KINDS)}")
            continue
        good.append(slide)
    return good, problems


# ---------------------------------------------------------------- sharing out the slides


def uses_dividers(plan: DeckPlan) -> bool:
    """Section dividers only when, after adding them, every section still has room for 2 content slides."""
    return plan.slide_count - FIXED_SLIDES >= 3 * len(plan.sections)


def slide_budget(plan: DeckPlan, facts: list[Fact]) -> list[tuple[int, int]]:
    """For each section, how many content slides to ask for, as (fewest, most).
    The plan's slide count is shared out in proportion to how many facts each section has."""
    dividers = len(plan.sections) if uses_dividers(plan) else 0
    available = max(len(plan.sections), plan.slide_count - FIXED_SLIDES - dividers)
    weights = [max(1, sum(1 for fact in facts if fact.question_id in section.question_ids))
               for section in plan.sections]
    budget = []
    for weight in weights:
        share = available * weight / sum(weights)
        most = min(MAX_PER_SECTION, max(1, round(share)))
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


def write_deck(llm, plan: DeckPlan, facts: dict[str, Fact], sources: dict[str, Source], log=print) -> Deck:
    """The whole deck: title, agenda, each section's slides (with dividers if there is room), takeaways."""
    budget = slide_budget(plan, list(facts.values()))
    dividers = uses_dividers(plan)
    body, content, covered, visuals = [], [], [], []
    for section, (low, high) in zip(plan.sections, budget):
        visual = suggest_visual(section, section_facts(section, list(facts.values()), sources), visuals)
        visuals.append(visual)
        log(f"\n{section.title}: asking for {low}-{high} slide(s)" + (f", starting with a {visual}" if visual else ""))
        slides = write_section(llm, plan, section, facts, sources, low, high, log, earlier=content, visual=visual)
        if not slides:
            continue
        covered.append(section.title)
        if dividers:
            body.append(Slide(kind="section", title=fit_words(section.title, MAX_TITLE_WORDS)))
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
                            bullets=[Bullet(text=name, fact_ids=[]) for name in covered]))
    slides += body
    if takeaways:
        slides.append(takeaways)
    return Deck(title=plan.title, subtitle=subtitle, audience=plan.audience,
                citation_style=plan.citation_style, slides=slides)


def fit_words(text: str, limit: int) -> str:
    """Shorten text to `limit` words (with "…") when a plan title is longer than a slide title may be."""
    words = text.split()
    return text if len(words) <= limit else " ".join(words[:limit]) + "…"


def load_research(folder: Path) -> tuple[DeckPlan, dict[str, Fact], dict[str, Source]]:
    """Read a research run (plan.json, evidence.json, sources.json) back in."""
    plan = DeckPlan.model_validate_json((folder / "plan.json").read_text())
    facts = [Fact(**item) for item in json.loads((folder / "evidence.json").read_text())]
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
