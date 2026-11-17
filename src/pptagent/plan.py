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


class Question(BaseModel):
    id: str = Field(pattern=r"^Q[1-9]$", description='"Q1", "Q2", ...')
    question: str = Field(description="a specific question the slides need answered with facts")


class Section(BaseModel):
    title: str
    purpose: str = Field(description="what this part of the deck must show")
    question_ids: list[str] = Field(description="ids of the questions whose answers this section uses")


class PlanDraft(BaseModel):
    """What the lead model fills in."""
    title: str
    audience: str
    domain: Literal["science_engineering", "health_social", "business_humanities"]
    slide_count: int = Field(ge=5, le=30)
    sections: list[Section] = Field(min_length=2, max_length=8)
    questions: list[Question] = Field(min_length=4, max_length=8)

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
- a clear title;
- the audience: a short phrase of at most 8 words, with no explanation (use the one given,
  or the most likely one), e.g. "business and HR leaders";
- the domain: science_engineering, health_social or business_humanities;
- {slides_rule};
- 2 to 8 sections that tell a logical story;
- 4 to 8 research questions (ids Q1, Q2, ...) that the slides need answered with facts,
  statistics or recent findings. Each asks one thing, in plain searchable words. Where
  numbers matter, ask for the latest available figures (for example "What is the latest
  record efficiency of ...?" or "How has ... changed since {since}?"), not for one exact year.
Every section lists the ids of the questions it uses."""


def make_plan(llm, topic: str, *, audience: str | None = None, slides: int | None = None,
              style: str | None = None) -> DeckPlan:
    today = date.today()
    prompt = PLAN_PROMPT.format(
        topic=topic,
        audience=audience or "not given",
        slides=slides or "your choice",
        slides_rule=f"slide_count = {slides}" if slides else "a slide count between 8 and 15",
        today=today.isoformat(),
        since=today.year - 5,
    )
    draft = llm.structured("lead", prompt, PlanDraft)
    return DeckPlan(
        **draft.model_dump(),
        topic=topic,
        citation_style=style or STYLE_FOR_DOMAIN[draft.domain],
        made_on=today.isoformat(),
    )
