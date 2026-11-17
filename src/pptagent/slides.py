"""
The slide spec: what a deck and its slides contain, before any PowerPoint is made.

The writer model fills this in; the builder turns it into a .pptx. Every rule here
(length limits, required parts, real fact ids) is checked by pydantic. When the model
breaks a rule, the error is shown to it and it tries again (see llm.structured).
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .facts import Fact

MAX_BULLET_WORDS = 22
MAX_NUMBER_CHARS = 14
MAX_LABEL_WORDS = 10
MAX_TITLE_WORDS = 12

# "approximately 30%" -> "~30%" ("nearly" and "almost" mean just under, so they are not shortened)
APPROXIMATELY = re.compile(r"^(approximately|approx\.?|about|around|roughly)\s+", re.I)

# fact ids written into the text ("... renal failure. Fact IDs: F168"), but not "F1 score"
FACT_ID_IN_TEXT = re.compile(r"\bF\d+\b(?! score)|\bfact ids?\b", re.I)

# fact ids at the end of a point: " (F174).", ". F162", " [F2, F7]", ". Fact IDs: F168"
TRAILING_FACT_IDS = re.compile(r"[\s.;,]*[(\[]?\s*(fact ids?:?\s*)?(F\d+(\s*,\s*F\d+)*)\s*[)\]]?\s*\.?\s*$", re.I)

SlideKind = Literal["title", "agenda", "section", "bullets", "key_numbers", "comparison", "takeaways"]


class Bullet(BaseModel):
    text: str = Field(description=f"one short point, at most {MAX_BULLET_WORDS} words, no citation marks")
    fact_ids: list[str] = Field(description='ids of the facts this point is based on, e.g. ["F3", "F7"]')

    @model_validator(mode="before")
    @classmethod
    def move_trailing_fact_ids(cls, data):
        """Models often end a point with its fact ids ("... per month (F174)."). Those ids are
        moved into fact_ids instead of the point being rejected. Ids anywhere else in the text
        are still an error (see no_fact_ids_in_text)."""
        if not isinstance(data, dict) or not isinstance(data.get("text"), str):
            return data
        match = TRAILING_FACT_IDS.search(data["text"])
        if not match:
            return data
        moved = re.findall(r"F\d+", match.group(2), re.I)
        return {**data,
                "text": data["text"][:match.start()].rstrip(),
                "fact_ids": without_repeats(list(data.get("fact_ids") or []) + [i.upper() for i in moved])}

    @field_validator("text")
    @classmethod
    def short_enough(cls, text: str) -> str:
        words = len(text.split())
        if words > MAX_BULLET_WORDS:
            raise ValueError(f"bullet has {words} words; shorten it to at most {MAX_BULLET_WORDS}")
        return text.strip()

    @field_validator("text")
    @classmethod
    def no_fact_ids_in_text(cls, text: str) -> str:
        return without_fact_ids(text)


class KeyNumber(BaseModel):
    value: str = Field(description='the number with its unit, as shown on the slide, e.g. "18%" or "2.2 TW"')
    label: str = Field(description=f"what the number measures, at most {MAX_LABEL_WORDS} words")
    fact_id: str = Field(description='id of the one fact this number comes from, e.g. "F12"')

    @field_validator("value")
    @classmethod
    def is_a_short_number(cls, value: str) -> str:
        value = APPROXIMATELY.sub("~", value.strip())
        if not any(ch.isdigit() for ch in value):
            raise ValueError(f"value {value!r} has no digits; it must be a number such as \"18%\"")
        if len(value) > MAX_NUMBER_CHARS:
            raise ValueError(f"value {value!r} is too long for a big number; keep it to {MAX_NUMBER_CHARS} characters")
        return value

    @field_validator("label")
    @classmethod
    def label_short_enough(cls, label: str) -> str:
        words = len(label.split())
        if words > MAX_LABEL_WORDS:
            raise ValueError(f"label has {words} words; shorten it to at most {MAX_LABEL_WORDS}")
        return without_fact_ids(label.strip())


def without_fact_ids(text: str) -> str:
    """Reject text that has fact ids written into it; they belong in fact_ids, where citations come from."""
    if FACT_ID_IN_TEXT.search(text):
        raise ValueError(f"remove the fact ids from the text {text!r}; put them only in fact_ids")
    return text


class Column(BaseModel):
    heading: str = Field(description="column heading, at most 5 words, e.g. \"Benefits\"")
    bullets: list[Bullet] = Field(description="2 to 5 points")


class Slide(BaseModel):
    kind: SlideKind
    title: str = Field(description=f"slide title, at most {MAX_TITLE_WORDS} words")
    subtitle: str = Field(default="", description="title slide only")
    bullets: list[Bullet] = Field(default=[], description="agenda, bullets and takeaways slides")
    numbers: list[KeyNumber] = Field(default=[], description="key_numbers slides: 2 to 4")
    columns: list[Column] = Field(default=[], description="comparison slides: exactly 2")
    notes: str = Field(default="", description="speaker notes: what to say, 2 to 5 sentences")

    @field_validator("title")
    @classmethod
    def title_short_enough(cls, title: str) -> str:
        words = len(title.split())
        if words > MAX_TITLE_WORDS:
            raise ValueError(f"title has {words} words; shorten it to at most {MAX_TITLE_WORDS}")
        return title.strip()

    @model_validator(mode="after")
    def has_the_right_parts(self) -> Slide:
        kind = self.kind
        if kind in ("agenda", "bullets", "takeaways"):
            low, high = (2, 8) if kind == "agenda" else (2, 6)
            require_count(kind, "bullets", self.bullets, low, high)
        if kind == "key_numbers":
            require_count(kind, "numbers", self.numbers, 2, 4)
        if kind == "comparison":
            require_count(kind, "columns", self.columns, 2, 2)
            for column in self.columns:
                require_count(kind, f"bullets in column {column.heading!r}", column.bullets, 2, 5)
        if kind in ("bullets", "comparison"):
            for bullet in self.bullets + [b for c in self.columns for b in c.bullets]:
                if not bullet.fact_ids:
                    raise ValueError(f"{kind} slide {self.title!r}: the point {bullet.text!r} cites no fact; "
                                     "every point on this kind of slide must be based on facts")
        return self


def require_count(kind: str, part: str, items: list, low: int, high: int) -> None:
    if not low <= len(items) <= high:
        wanted = f"exactly {low}" if low == high else f"{low} to {high}"
        raise ValueError(f"a {kind} slide needs {wanted} {part}, not {len(items)}")


class Deck(BaseModel):
    title: str
    subtitle: str = ""
    audience: str
    citation_style: Literal["IEEE", "APA", "Harvard"]
    slides: list[Slide]

    @model_validator(mode="after")
    def starts_with_one_title_slide(self) -> Deck:
        kinds = [slide.kind for slide in self.slides]
        if not kinds or kinds[0] != "title":
            raise ValueError("the first slide must be the title slide")
        if kinds.count("title") > 1:
            raise ValueError(f"a deck has one title slide, not {kinds.count('title')}")
        return self


# ---------------------------------------------------------------- citations


def fact_ids_on(slide: Slide) -> list[str]:
    """The fact ids one slide cites, in the order they appear, each listed once."""
    ids = []
    all_bullets = slide.bullets + [bullet for column in slide.columns for bullet in column.bullets]
    for bullet in all_bullets:
        ids += bullet.fact_ids
    ids += [key.fact_id for key in slide.numbers]
    return without_repeats(ids)


def cited_fact_ids(deck: Deck) -> list[str]:
    """Every fact id the deck cites, in order of first use. IEEE numbers references this way."""
    ids = []
    for slide in deck.slides:
        ids += fact_ids_on(slide)
    return without_repeats(ids)


def without_repeats(items: list[str]) -> list[str]:
    unique = []
    for item in items:
        if item not in unique:
            unique.append(item)
    return unique


def check_citations(deck: Deck, facts: dict[str, Fact]) -> list[str]:
    """Problems with the deck's citations; an empty list means all is well.

    1. Every cited fact id must exist in evidence.json.
    2. Every big number must appear in the quote of the fact it cites, so a number
       the model changed or made up ("21%" when the source says "18%") is caught.
    """
    problems = []
    for position, slide in enumerate(deck.slides, start=1):
        problems += slide_problems(position, slide, facts)
    return problems


def slide_problems(position: int, slide: Slide, facts: dict[str, Fact]) -> list[str]:
    """Citation problems on one slide (see check_citations)."""
    problems = []
    for fact_id in fact_ids_on(slide):
        if fact_id not in facts:
            problems.append(f"slide {position} ({slide.title!r}) cites {fact_id}, which does not exist")
    for key in slide.numbers:
        fact = facts.get(key.fact_id)
        if fact and not numbers_match(key.value, fact.quote):
            problems.append(f"slide {position} ({slide.title!r}): {key.value!r} does not appear in the quote "
                            f"of {key.fact_id}: \"{fact.quote}\"")
    return problems


def numbers_match(value: str, quote: str) -> bool:
    """True if every number in value ("2.2 TW", "1 in 8") also appears in the quote.
    Compared as numbers, so "18" matches "18.0" (but not "17.8")."""
    wanted = [as_number(n) for n in numbers_in(value)]
    found = [as_number(n) for n in numbers_in(quote)]
    return len(wanted) > 0 and all(number in found for number in wanted)


def as_number(text: str) -> float | None:
    """"18.0" -> 18.0; something like "1.2.3" (a version or section number) -> None"""
    try:
        return float(text)
    except ValueError:
        return None


def numbers_in(text: str) -> list[str]:
    """"$1,200.5 million, up 18%" -> ["1200.5", "18"]"""
    return [number.replace(",", "").rstrip(".") for number in re.findall(r"\d[\d,.]*", text)]
