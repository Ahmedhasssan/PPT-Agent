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

Questions:
{questions}

Rules:
- Only use what the text says. Do not add knowledge of your own.
- "quote" must be copied exactly from the text, word for word (one or two sentences).
- Prefer specific facts: numbers with units, dates, named results, comparisons.
- A fact counts if it answers a question even partly (e.g. a record value without the exact
  year asked for). Give the year or date in the claim if the text states one.
- At most 2 facts per question and 8 facts in total: the most important and specific ones,
  not several versions of the same finding. Skip questions the text does not answer at all.
- Return {{"facts": []}} if the text answers none of them.

Text (from "{title}"):
<<<
{text}
>>>"""


def extract_facts(llm, source: Source, questions: list[Question]) -> list[Fact]:
    question_list = "\n".join(f"{q.id}: {q.question}" for q in questions)
    known_ids = {q.id for q in questions}
    facts = []
    for chunk in split_text(source.text, CHUNK)[:MAX_CHUNKS]:
        prompt = READER_PROMPT.format(questions=question_list, title=source.title, text=chunk)
        answer = llm.structured("reader", prompt, FoundFacts, think=False, temperature=0, max_tokens=3000)
        for found in answer.facts:
            if found.question_id in known_ids and quote_is_in(found.quote, chunk) and is_a_finding(found.claim):
                facts.append(Fact(question_id=found.question_id, source_id=source.id,
                                  claim=found.claim.strip(), quote=found.quote.strip()))
    return facts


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
