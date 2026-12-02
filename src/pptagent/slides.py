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
from pydantic.json_schema import SkipJsonSchema

from .facts import Fact

MAX_BULLET_WORDS = 22
MAX_NUMBER_CHARS = 18   # e.g. "4.1 particles/L"
MAX_LABEL_WORDS = 10
MAX_TITLE_WORDS = 12
MAX_POINTS = 8          # bars or points on one chart
MAX_POINT_LABEL_WORDS = 6
MAX_NODE_WORDS = 6
MAX_DETAIL_WORDS = 12
MAX_CAPTION_WORDS = 15

# "approximately 30%" -> "~30%" ("nearly" and "almost" mean just under, so they are not shortened)
APPROXIMATELY = re.compile(r"^(approximately|approx\.?|about|around|roughly)\s+", re.I)

# fact ids written into the text ("... renal failure. Fact IDs: F168"), but not "F1 score"
FACT_ID_IN_TEXT = re.compile(r"\bF\d+\b(?! score)|\bfact ids?\b", re.I)

# background ids after a comma or bracket at the end of a point: "..., B1", "... (B2, B4)."
# (a comma or bracket is required, so "vitamin B12" stays as it is)
TRAILING_BACKGROUND_IDS = re.compile(r"\s*[,;(\[]\s*(B\d+(\s*,\s*B\d+)*)\s*[)\]]?\s*\.?\s*$")

# a citation written into a point: " (Zainuddin, 2024)", " (Doe et al., 2025)", " (Doe & Roe 2023)"
WRITTEN_CITATION = re.compile(r"\s*\((?:[A-Z][\w\-]+(?: et al\.)?(?: (?:&|and) [A-Z][\w\-]+)?,? (?:19|20)\d\d[a-z]?"
                              r"(?:; )?)+\)")

# ids cited in words: "per B2", ", per B2 and B3", "see F3", "(from F1)"
WRITTEN_IDS = re.compile(r"[,;]?\s*\(?\b(?:per|see|from|cf\.?)\s+[FB]\d+(?:\s*(?:,|and)\s*[FB]\d+)*\)?", re.I)
LEFTOVER_PER = re.compile(r"[,;]?\s*\bper\s*\.?\s*$", re.I)

# ids in square brackets anywhere in a point: "... GRU rollout [B11]", " [F2, B7]"
BRACKETED_IDS = re.compile(r"\s*\[\s*([FB]\d+(\s*,\s*[FB]\d+)*)\s*\]")

# fact ids at the end of a point: " (F174).", ". F162", " [F2, F7]", ". Fact IDs: F168"
TRAILING_FACT_IDS = re.compile(r"[\s.;,]*[(\[]?\s*(fact ids?:?\s*)?(F\d+(\s*,\s*F\d+)*)\s*[)\]]?\s*\.?\s*$", re.I)

SlideKind = Literal["title", "agenda", "section", "bullets", "key_numbers", "comparison", "chart", "diagram", "image",
                    "table", "takeaways"]
MAX_CELL_WORDS = 8       # a table cell is a value or a short phrase, not a sentence


class Bullet(BaseModel):
    text: str = Field(description=f"one short point, at most {MAX_BULLET_WORDS} words, no citation marks")
    fact_ids: list[str] = Field(description='ids of the facts this point is based on, e.g. ["F3", "F7"]')
    detail: SkipJsonSchema[str] = ""   # a small second line, set by code (the agenda lists what each part covers)
    section: SkipJsonSchema[int] = 0   # agenda items only: which part of the deck this item is (set by code)

    @model_validator(mode="before")
    @classmethod
    def move_trailing_fact_ids(cls, data):
        """Models often end a point with its fact ids ("... per month (F174)."). Those ids are
        moved into fact_ids instead of the point being rejected. Ids anywhere else in the text
        are still an error (see no_fact_ids_in_text)."""
        if not isinstance(data, dict) or not isinstance(data.get("text"), str):
            return data
        bracketed = [i.upper() for found in BRACKETED_IDS.findall(data["text"]) for i in re.findall(r"[FB]\d+", found[0], re.I)]
        if bracketed:   # "[B11]" written into the text: move it to fact_ids
            data = {**data, "text": BRACKETED_IDS.sub("", data["text"]).strip(),
                    "fact_ids": without_repeats(list(data.get("fact_ids") or []) + bracketed)}
        trailing_background = TRAILING_BACKGROUND_IDS.search(data["text"])
        if trailing_background:
            data = {**data, "text": data["text"][:trailing_background.start()].rstrip(),
                    "fact_ids": without_repeats(list(data.get("fact_ids") or [])
                                                + re.findall(r"B\d+", trailing_background.group(1)))}
        match = TRAILING_FACT_IDS.search(data["text"])
        if not match:
            return data
        moved = re.findall(r"F\d+", match.group(2), re.I)
        return {**data,
                "text": data["text"][:match.start()].rstrip(),
                "fact_ids": without_repeats(list(data.get("fact_ids") or []) + [i.upper() for i in moved])}

    @field_validator("text")
    @classmethod
    def without_written_citations(cls, text: str) -> str:
        """Drop a citation the model wrote into the point ("... budgets (Zainuddin, 2024).",
        "..., per B2 and B3."); the slide's source line already cites it."""
        text = WRITTEN_CITATION.sub("", text)
        text = WRITTEN_IDS.sub("", text)
        text = LEFTOVER_PER.sub(".", text)   # "..., per." left by an id removed earlier
        return text.strip()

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


class DataPoint(BaseModel):
    label: str = Field(description=f'what this bar or point is, at most {MAX_POINT_LABEL_WORDS} words, e.g. "Semaglutide"')
    value: float = Field(description="the number exactly as its fact states it")
    low: float | None = Field(default=None, description="for range charts only: lower end (e.g. of a 95% CI)")
    high: float | None = Field(default=None, description="for range charts only: upper end")
    fact_id: str = Field(description="id of the fact this number comes from")

    @field_validator("label")
    @classmethod
    def label_short_enough(cls, label: str) -> str:
        words = len(label.split())
        if words > MAX_POINT_LABEL_WORDS:
            raise ValueError(f"point label has {words} words; shorten it to at most {MAX_POINT_LABEL_WORDS}")
        return without_fact_ids(label.strip())


class Chart(BaseModel):
    type: Literal["bar", "column", "line", "range"] = Field(
        description="bar: compare items; column: compare a few items or years; line: change over time; "
                    "range: values with lower/upper ends (confidence intervals)")
    unit: str = Field(description='unit of the values, e.g. "%", "kg", "$ billion"')
    points: list[DataPoint] = Field(min_length=2, max_length=MAX_POINTS)

    @model_validator(mode="after")
    def ranges_have_both_ends(self) -> Chart:
        if self.type == "range":
            for point in self.points:
                if point.low is None or point.high is None:
                    raise ValueError(f"range chart: point {point.label!r} needs both low and high")
        return self


class DiagramNode(BaseModel):
    label: str = Field(description=f"box text, at most {MAX_NODE_WORDS} words")
    detail: str = Field(default="", description=f"optional line under the label, at most {MAX_DETAIL_WORDS} words")
    fact_ids: list[str] = Field(default=[], description="ids of the facts behind this box, if it states a fact")
    feeds: list[str] = Field(default=[], description='architecture diagrams only: the labels of the boxes this box '
                                                     'sends its output to')

    @field_validator("label", "detail")
    @classmethod
    def short_enough(cls, text: str, info) -> str:
        limit = MAX_NODE_WORDS if info.field_name == "label" else MAX_DETAIL_WORDS
        words = len(text.split())
        if words > limit:
            raise ValueError(f"diagram {info.field_name} has {words} words; shorten it to at most {limit}")
        return without_fact_ids(text.strip())


class Diagram(BaseModel):
    type: Literal["steps", "timeline", "cycle", "architecture"] = Field(
        description="steps: a process in order; timeline: dated events; cycle: steps that repeat; "
                    "architecture: a system's parts, each box listing the boxes it feeds")
    nodes: list[DiagramNode] = Field(min_length=3, max_length=7)


class TableRow(BaseModel):
    label: str = Field(description="what this row is about, e.g. a named model or method (at most 6 words)")
    cells: list[str] = Field(description="one short value per column after the first, in column order")
    fact_ids: list[str] = Field(min_length=1, description="ids of the facts this row's values come from")

    @field_validator("cells")
    @classmethod
    def cells_short(cls, cells: list[str]) -> list[str]:
        for cell in cells:
            if len(cell.split()) > MAX_CELL_WORDS:
                raise ValueError(f"table cell {cell!r} is too long; at most {MAX_CELL_WORDS} words")
        return [without_fact_ids(cell.strip()) for cell in cells]


class Table(BaseModel):
    columns: list[str] = Field(min_length=3, max_length=5,
                               description='the headings, the first for the row labels, e.g. ["Model", "Parameters", "Score"]')
    rows: list[TableRow] = Field(min_length=2, max_length=6)

    @model_validator(mode="after")
    def every_row_fills_every_column(self) -> "Table":
        for row in self.rows:
            if len(row.cells) != len(self.columns) - 1:
                raise ValueError(f"table row {row.label!r} has {len(row.cells)} values; it needs "
                                 f"{len(self.columns) - 1} (one per column after the first)")
        return self


class ImageRequest(BaseModel):
    query: str = Field(description='what to look for in free photo libraries, 2-6 words, e.g. "insulin pen injection"')
    caption: str = Field(description=f"one line under the photo, at most {MAX_CAPTION_WORDS} words")

    @field_validator("caption")
    @classmethod
    def caption_short_enough(cls, caption: str) -> str:
        words = len(caption.split())
        if words > MAX_CAPTION_WORDS:
            raise ValueError(f"caption has {words} words; shorten it to at most {MAX_CAPTION_WORDS}")
        return without_fact_ids(caption.strip())


class Picture(BaseModel):
    """A real photo found for an image slide (filled in by images.py, never by the writer model)."""
    file: str            # file name inside the run's images/ folder
    title: str
    creator: str         # "" if the library does not name one
    licence: str         # e.g. "CC BY-SA 4.0", "Public domain"
    licence_url: str
    page_url: str        # the photo's page in the library, for the credit
    library: str         # "Wikimedia Commons", "Openverse", or the image model for AI illustrations
    ai_generated: bool = False   # True for AI illustrations: always labelled as such on the slide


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
    chart: Chart | None = Field(default=None, description="chart slides only")
    diagram: Diagram | None = Field(default=None, description="diagram slides only")
    image: ImageRequest | None = Field(default=None, description="image slides only")
    table: Table | None = Field(default=None, description="table slides only")
    picture: SkipJsonSchema[Picture | None] = None   # the photo found for `image`; hidden from the writer model
    section: SkipJsonSchema[int] = 0         # which part of the deck it belongs to (1 = the first; set by code)
    topic_title: SkipJsonSchema[bool] = False   # the title names what the slide teaches (the expert's plan),
                                                # so it is not fact-checked as a claim
    notes: str = Field(default="", description="speaker notes: what to say, 4 to 6 sentences")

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
        if kind == "chart" and self.chart is None:
            raise ValueError(f"chart slide {self.title!r} needs a chart")
        if kind == "diagram" and self.diagram is None:
            raise ValueError(f"diagram slide {self.title!r} needs a diagram")
        if kind == "table" and self.table is None:
            raise ValueError(f"table slide {self.title!r} needs a table")
        if kind == "image":
            if self.image is None:
                raise ValueError(f"image slide {self.title!r} needs an image (a search query and a caption)")
            require_count(kind, "bullets beside the image", self.bullets, 0, 4)
        if kind == "comparison":
            require_count(kind, "columns", self.columns, 2, 2)
            for column in self.columns:
                require_count(kind, f"bullets in column {column.heading!r}", column.bullets, 2, 5)
        if kind == "diagram":
            require_count(kind, "points explaining the diagram", self.bullets, 0, 4)
        if kind in ("bullets", "comparison", "image", "diagram"):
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
    if slide.chart:
        ids += [point.fact_id for point in slide.chart.points]
    if slide.diagram:
        for node in slide.diagram.nodes:
            ids += node.fact_ids
    if slide.table:
        for row in slide.table.rows:
            ids += row.fact_ids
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
    if slide.chart:
        for point in slide.chart.points:
            fact = facts.get(point.fact_id)
            for number in [point.value, point.low, point.high]:
                if fact and number is not None and not numbers_match(number_text(number), fact.quote):
                    problems.append(f"slide {position} ({slide.title!r}): chart value {number_text(number)} for "
                                    f"{point.label!r} does not appear in the quote of {point.fact_id}: \"{fact.quote}\"")
    if slide.table:
        for row in slide.table.rows:
            quotes = " ".join(facts[fact_id].quote for fact_id in row.fact_ids if fact_id in facts)
            for cell in row.cells:
                if any(c.isdigit() for c in cell) and not numbers_match(cell, quotes):
                    problems.append(f"slide {position} ({slide.title!r}): table value {cell!r} for {row.label!r} "
                                    f"does not appear in the quotes of {', '.join(row.fact_ids)}: \"{quotes}\"")
    return problems


def number_text(number: float) -> str:
    """71.7 -> "71.7", 12.0 -> "12", 71700000000.0 -> "71700000000" (never "7.17e+10")"""
    return format(number, "f").rstrip("0").rstrip(".")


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


NUMBER_WORDS = {word: str(value) for value, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
NUMBER_WORDS.update({"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
                     "eighty": "80", "ninety": "90", "hundred": "100"})


def numbers_in(text: str) -> list[str]:
    """"$1,200.5 million, up 18%" -> ["1200.5", "18"];  "Seventeen states" -> ["17"]"""
    digits = [number.replace(",", "").rstrip(".") for number in re.findall(r"\d[\d,.]*", text)]
    words = [NUMBER_WORDS[word] for word in re.findall(r"[a-z]+", text.lower()) if word in NUMBER_WORDS]
    return digits + words
