"""
Pull facts out of a source. The reader model returns, for each fact, a one-sentence claim
and the exact words in the source that support it.

The quote is then searched for in the source text. If it is not there word for word (the
model paraphrased or made it up), the fact is dropped. This is the main guard against
invented facts: every fact the agent keeps is backed by text that really exists.
"""
from __future__ import annotations

import re

from pydantic import BaseModel, Field

from .plan import Question
from .sources import Source

CHUNK = 9000      # characters of source text the reader sees at once
MAX_CHUNKS = 3    # long documents: only the first three chunks are read
MAX_CHUNKS_TECHNICAL = 4   # a full paper in a technical deck: the start, then the most technical parts
TECHNICAL_WORDS = re.compile(r"\b(method\w*|approach|architecture|model|framework|algorithm|implementation|"
                             r"training|dataset|experiment\w*|result\w*|evaluation|benchmark\w*|ablation|"
                             r"limitation\w*|parameter\w*|table|figure|baseline\w*|protocol|procedure|"
                             r"materials?|setup|accuracy|performance)\b", re.I)
REFERENCES_HEADING = re.compile(r"\n\s*(references|bibliography|acknowledg(e)?ments?)\s*\n", re.I)
MIN_QUOTE = 25    # characters; shorter quotes are too thin to prove anything

# Ways a model says "nothing here" while filling in a fact ("The text does not provide ...")
NOT_A_FACT = re.compile(r"\b(text|article|source|study|passage) (does not|doesn't|did not) "
                        r"|\bnot (mentioned|stated|specified|provided|reported|discussed)\b"
                        r"|\bno (information|data|details) (is |are |was |were )?(given|provided|available)", re.I)


class Fact(BaseModel):
    id: str = ""        # "F1", "F2", ...
    question_id: str
    source_id: str = ""
    claim: str          # one sentence in plain words
    quote: str          # copied exactly from the source


class FoundFact(BaseModel):
    question_id: str = Field(description="id of the question this fact answers")
    claim: str = Field(description="the fact in one clear sentence, with numbers, units and dates")
    quote: str = Field(description="the sentence(s) from the text that state this, copied exactly")


class FoundFacts(BaseModel):
    facts: list[FoundFact]


READER_PROMPT = """Read the text and find facts that answer the questions below.
The presentation is about: {topic}. Only take facts about this topic. If the text is about
something else (for example the same words used for a different subject), return {{"facts": []}}.

Questions:
{questions}

Rules:
- Only use what the text says. Do not add knowledge of your own.
- Skip hypothetical worked examples ("say you buy 100 shares at $50 ..."); keep real findings,
  general rules and real data.
- "quote" must be copied exactly from the text, word for word (one or two sentences).
- For "data" questions prefer specific facts: numbers with units, dates, named results, comparisons.
- For "explain" questions a clear definition, explanation of how something works, cause, or
  difference between two things counts as a fact, if the text states it plainly.
- A fact counts if it answers a question even partly (e.g. a record value without the exact
  year asked for). Give the year or date in the claim if the text states one.
- At most 3 facts per question and 12 facts in total: the most important and specific ones,
  not several versions of the same finding. Skip questions the text does not answer at all.
{technical}- Return {{"facts": []}} if the text answers none of them.

Text (from "{title}"):
<<<
{text}
>>>"""


TECHNICAL_RULE = """- This is for a technical audience. Prefer technical specifics: named methods, models,
  components and how they work; architectures, algorithms and settings; parameter counts,
  datasets and training setups; results together with their conditions (which benchmark or
  test, which metric, compared with what); and stated limitations. A result without its
  setup is less useful than one with it.
"""


def extract_facts(llm, source: Source, questions: list[Question], technical: bool = False,
                  topic: str = "") -> list[Fact]:
    question_list = "\n".join(f"{q.id} ({q.kind}): {q.question}" for q in questions)
    known_ids = {q.id for q in questions}
    facts = []
    chunks = technical_chunks(source.text) if technical else split_text(source.text, CHUNK)[:MAX_CHUNKS]
    for chunk in chunks:
        prompt = READER_PROMPT.format(questions=question_list, title=source.title, text=chunk,
                                      topic=topic or "the subject of the questions",
                                      technical=TECHNICAL_RULE if technical else "")
        answer = llm.structured("reader", prompt, FoundFacts, think=False, temperature=0, max_tokens=4000)
        for found in answer.facts:
            if found.question_id in known_ids and quote_is_in(found.quote, chunk) and is_a_finding(found.claim):
                facts.append(Fact(question_id=found.question_id, source_id=source.id,
                                  claim=found.claim.strip(), quote=found.quote.strip()))
    return facts


def technical_chunks(text: str) -> list[str]:
    """For a long paper: its first chunk (abstract and introduction), then the chunks with the most
    method and result words, in reading order, at most MAX_CHUNKS_TECHNICAL. The reference
    list at the end is left out."""
    cut = REFERENCES_HEADING.search(text, len(text) // 2)
    chunks = split_text(text[:cut.start()] if cut else text, CHUNK)
    if len(chunks) <= MAX_CHUNKS_TECHNICAL:
        return chunks
    ranked = sorted(range(1, len(chunks)), key=lambda i: -len(TECHNICAL_WORDS.findall(chunks[i])))
    chosen = sorted([0] + ranked[:MAX_CHUNKS_TECHNICAL - 1])
    return [chunks[i] for i in chosen]


def is_a_finding(claim: str) -> bool:
    """False for "claims" that only say the text lacks something ("The text does not provide ...")."""
    return not NOT_A_FACT.search(claim)


def normalise(text: str) -> str:
    """Lower case, straight quotes, plain dashes, single spaces: so small typing differences
    (curly quotes, line breaks) do not make a real quote look invented."""
    text = text.lower()
    text = re.sub(r"[‘’‚′]", "'", text)
    text = re.sub(r"[“”„″]", '"', text)
    text = re.sub(r"[‐‑‒–—−]", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def quote_is_in(quote: str, text: str) -> bool:
    quote = normalise(quote).strip(" .\"'")
    return len(quote) >= MIN_QUOTE and quote in normalise(text)


def split_text(text: str, size: int) -> list[str]:
    """Split into chunks of about `size` characters, at paragraph breaks where possible."""
    chunks, current = [], ""
    for paragraph in text.split("\n"):
        if current and len(current) + len(paragraph) > size:
            chunks.append(current)
            current = ""
        current += paragraph + "\n"
        while len(current) > size:  # a single very long paragraph
            chunks.append(current[:size])
            current = current[size:]
    if current.strip():
        chunks.append(current)
    return chunks
