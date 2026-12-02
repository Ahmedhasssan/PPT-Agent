"""
Step 1: plan the deck. The lead model turns a topic into a DeckPlan: title, audience,
sections, and the research questions the research step must answer.

The citation style follows the topic's field (your rule), unless you choose one:
    science and engineering             -> IEEE
    health, life and social sciences    -> APA
    business, economics, law, humanities -> Harvard
"""
from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, model_validator

STYLE_FOR_DOMAIN = {
    "science_engineering": "IEEE",
    "health_social": "APA",
    "business_humanities": "Harvard",
}
STYLES = ["IEEE", "APA", "Harvard"]
MAX_QUESTIONS = 16


class Question(BaseModel):
    id: str = Field(pattern=r"^Q([1-9]|1[0-6])$", description='"Q1", "Q2", ...')
    question: str = Field(description="a specific question the slides need answered with facts")
    # explain: what something is, how it works, why it matters (background, any year is fine)
    # data:    the latest figures, findings and trends
    kind: Literal["explain", "data"] = "data"


class Section(BaseModel):
    title: str
    purpose: str = Field(description="what this part of the deck must show")
    question_ids: list[str] = Field(description="ids of the questions whose answers this section uses")


class PlanDraft(BaseModel):
    """What the lead model fills in."""
    title: str
    audience: str
    domain: Literal["science_engineering", "health_social", "business_humanities"]
    # technical: specialists (engineers, researchers, clinicians, developers) who want how things
    # work in detail; general: everyone else
    depth: Literal["general", "technical"] = "general"
    # 1-3 short terms any source truly about the topic mentions ("world model"); sources that
    # mention none of them are about something else and are skipped
    key_terms: list[str] = Field(default=[], max_length=3)
    slide_count: int = Field(ge=5, le=30)
    sections: list[Section] = Field(min_length=2, max_length=8)
    questions: list[Question] = Field(min_length=4, max_length=MAX_QUESTIONS)

    @model_validator(mode="after")
    def sections_use_real_questions(self):
        ids = [q.id for q in self.questions]
        if len(set(ids)) != len(ids):
            raise ValueError("question ids must be unique")
        for section in self.sections:
            unknown = [qid for qid in section.question_ids if qid not in ids]
            if unknown:
                raise ValueError(f"section {section.title!r} uses unknown questions {unknown}")
        return self


class DeckPlan(PlanDraft):
    topic: str
    citation_style: str  # IEEE, APA or Harvard
    made_on: str         # date the plan was made, e.g. 2026-11-10


PLAN_PROMPT = """Plan a research-based presentation.

Topic: {topic}
Audience: {audience}
Number of slides: {slides}
Today's date: {today}

Write:
- a clear title of at most 10 words (it must fit the title slide);
- the audience: a short phrase of at most 8 words, with no explanation (use the one given,
  or the most likely one), e.g. "business and HR leaders";
- the domain: science_engineering, health_social or business_humanities;
- the depth: {depth_rule};
- key_terms: 1 to 3 short terms (1-3 words each) that any source truly about this topic must
  mention, in their usual singular form, e.g. "world model" for world models in AI, "heat pump",
  "GLP-1". Pick terms that a page about something else would not use;
- {slides_rule};
- 4 to 6 sections that tell a logical story and cover, for ANY audience, three levels:
  1. the basics: what it is, why it matters, the key terms, how it works at a glance;
  2. the key information: the main facts, evidence, numbers and real examples;
  3. depth: how it works in detail, how the approaches differ, trade-offs, limits and open
     questions.
  Pitch each level to the audience: a general audience gets depth in plain words; specialists
  get the basics briefly (one section at most) and much more depth. For a technical deck,
  follow how an expert would teach the field, e.g. the core idea; its history (the key systems
  in order); how the main methods work inside; competing approaches; applications; open
  problems. Give sections specific titles, not generic ones such as "Foundations" or "Evidence";
- research questions (ids Q1, Q2, ...): 2 or 3 for EVERY section, {questions} in total. Each asks
  one thing, in plain searchable words, and has a kind:
  - "explain": what something is, how it works, why it happens or matters, how two things
    differ (e.g. "How does a heat pump move heat from outside air?");
  - "data": the latest figures, findings or trends. Ask for the latest available figures
    (e.g. "What is the latest record efficiency of ...?" or "How has ... changed since
    {since}?"), not for one exact year.
  Every section needs at least one "explain" question and at least one "data" question, so
  the slides can both teach the idea and show the evidence.
  If the depth is "technical", ask what a specialist wants to know, not the basics:
  - how it works inside: architecture, components, algorithms, mechanisms, step by step;
  - named systems, methods or products and how they differ from each other;
  - training data, materials, parameters, compute, doses or settings;
  - results with their setup: which benchmark, trial or test, which metric, which conditions;
  - failure modes, limitations, trade-offs and open problems.
  At most one "What is ...?" question, and no counting questions ("How many ... released?").
Every section lists the ids of the questions it uses."""


def questions_for(slides: int | None) -> str:
    """How many research questions to ask for: about one per content slide."""
    if not slides:
        return "10 to 16"
    most = max(6, min(MAX_QUESTIONS, slides))
    return f"{max(6, most - 3)} to {most}"


def make_plan(llm, topic: str, *, audience: str | None = None, slides: int | None = None,
              style: str | None = None, depth: str | None = None) -> DeckPlan:
    today = date.today()
    prompt = PLAN_PROMPT.format(
        topic=topic,
        audience=audience or "not given",
        slides=slides or "your choice",
        slides_rule=f"slide_count = {slides}" if slides else "a slide count between 15 and 20",
        today=today.isoformat(),
        since=today.year - 5,
        questions=questions_for(slides),
        depth_rule=f'"{depth}" (chosen by the user)' if depth else
                   '"technical" if the audience are specialists (engineers, researchers, clinicians, '
                   'developers, analysts), else "general"',
    )
    draft = llm.structured("expert", prompt, PlanDraft)   # the model that knows the field best plans the story
    if depth:
        draft = draft.model_copy(update={"depth": depth})
    return DeckPlan(
        **draft.model_dump(),
        topic=topic,
        citation_style=style or STYLE_FOR_DOMAIN[draft.domain],
        made_on=today.isoformat(),
    )
