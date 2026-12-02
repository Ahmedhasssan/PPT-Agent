"""
Step 2b: check the knowledge draft against the papers and pages the research read.

A model's memory is often slightly wrong about details (which version introduced what, which
planner a system used). So each background point is compared with the passages of the research
sources that are most about it:

    supported     a passage states it  -> it becomes a sourced fact (with that exact quote),
                                          so the slide can cite the real paper
    contradicted  a passage says something different about the same thing
                                       -> it is replaced by a corrected, sourced fact
    not found     no passage covers it -> it stays a background point (and is fact-checked
                                          again on the slide)

The judge is the lead model (not the expert that wrote the draft). Its quote must be found word
for word in the passage, or its verdict is not used.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from .draft import KnowledgeDraft, clean_points
from .facts import Fact, quote_is_in
from .llm import LLMError
from .plan import DeckPlan
from .research import Library
from .sources import Source

PASSAGES_SHOWN = 4          # the best passages shown for each point
SENTENCES_PER_PASSAGE = 3
MIN_SHARED_WORDS = 3        # a passage sharing fewer meaningful words is not about the point
NAME_WEIGHT = 3             # a shared name ("DreamerV3", "PlaNet") counts this many times
CHECK_TOKENS, CHECK_SECONDS = 800, 90
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
COMMON_WORDS = {"that", "this", "with", "from", "have", "were", "which", "their", "they", "than", "these",
                "those", "into", "such", "also", "more", "most", "when", "while", "where", "being", "been",
                "about", "over", "under", "between", "after", "before", "other", "some", "each", "both",
                "model", "models", "world", "using", "uses", "used", "learn", "learns", "learned"}


@dataclass
class Passage:
    source: Source
    text: str
    score: int


class PaperVerdict(BaseModel):
    verdict: Literal["supported", "contradicted", "not_found"]
    passage: int = Field(default=0, description="the number of the passage that shows it, or 0")
    quote: str = Field(default="", description="the sentence(s) of that passage that show it, copied exactly")
    correction: str = Field(default="", description='for "contradicted" only: the statement rewritten to agree '
                                                    'with the passage, at most 22 words')


CHECK_PROMPT = """Check this statement about "{topic}" against passages from research papers and sources.

Statement: {point}

Passages:
{passages}

Verdict:
- "supported": a passage clearly states this (the same claim, not just the same topic);
- "contradicted": a passage says something different about the same thing (a different
  version, method, year, component or result);
- "not_found": no passage says whether it is right.
For "supported" and "contradicted", give the passage number and copy the sentence(s) that show
it exactly. For "contradicted", also rewrite the statement so it agrees with the passage (at
most 22 words, no statistics unless the quote gives them)."""


# ---------------------------------------------------------------- finding the passages about a point


def meaningful_words(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9-]+", text.lower()) if len(word) > 3 and word not in COMMON_WORDS}


def names_in(text: str) -> set[str]:
    """Words that look like names of systems or methods: "DreamerV3", "PlaNet", "RSSM", "MuZero"."""
    return {word.lower() for word in re.findall(r"\b[A-Za-z][A-Za-z0-9-]*\b", text)
            if any(c.isupper() for c in word[1:]) or any(c.isdigit() for c in word)}


def passages_of(source: Source) -> list[str]:
    """The source's text cut into short overlapping passages of a few sentences."""
    sentences = [s.strip() for s in SENTENCE_END.split(" ".join(source.text.split())) if s.strip()]
    step = max(1, SENTENCES_PER_PASSAGE - 1)
    return [" ".join(sentences[i:i + SENTENCES_PER_PASSAGE]) for i in range(0, len(sentences), step)]


def best_passages(point: str, sources: list[Source], how_many: int = PASSAGES_SHOWN) -> list[Passage]:
    """The passages most about this point: most shared words, names counting extra."""
    words, names = meaningful_words(point), names_in(point)
    found = []
    for source in sources:
        for text in passages_of(source):
            shared = words & meaningful_words(text)
            if len(shared) < MIN_SHARED_WORDS:
                continue
            score = len(shared) + NAME_WEIGHT * len(names & names_in(text))
            found.append(Passage(source, text, score))
    found.sort(key=lambda passage: -passage.score)
    return found[:how_many]


# ---------------------------------------------------------------- judging one point


def judge_point(llm, topic: str, point: str, passages: list[Passage]) -> tuple[str, Passage | None, str, str]:
    """(verdict, the passage that shows it, its exact quote, the corrected statement).
    A verdict whose quote is not really in its passage counts as "not_found"."""
    shown = "\n".join(f"[{number}] ({p.source.title[:80]}) {p.text}" for number, p in enumerate(passages, start=1))
    try:
        answer = llm.structured("lead", CHECK_PROMPT.format(topic=topic, point=point, passages=shown), PaperVerdict,
                                think=False, temperature=0, max_tokens=CHECK_TOKENS, timeout=CHECK_SECONDS)
    except LLMError:
        return "not_found", None, "", ""
    if answer.verdict == "not_found" or not 1 <= answer.passage <= len(passages):
        return "not_found", None, "", ""
    passage = passages[answer.passage - 1]
    if not quote_is_in(answer.quote, passage.text):
        return "not_found", None, "", ""   # a quote that is not in the passage proves nothing
    correction = clean_points([answer.correction])[0] if clean_points([answer.correction]) else ""
    return answer.verdict, passage, answer.quote.strip(), correction


# ---------------------------------------------------------------- the whole draft


@dataclass
class PaperCheck:
    supported: int = 0
    corrected: int = 0
    not_found: int = 0
    dropped: int = 0


def check_against_papers(llm, plan: DeckPlan, draft: KnowledgeDraft, library: Library, log=print) -> PaperCheck:
    """Compare every point of the draft with the research sources. Supported and corrected points
    become sourced facts in the library (for the section's first question) and the point takes
    that fact's id, so its planned slide cites the source; the rest stay background points."""
    result = PaperCheck()
    sources = [source for source in library.sources if source.text]
    for number, (section, points) in enumerate(zip(plan.sections, draft.points)):
        question_id = section.question_ids[0] if section.question_ids else plan.questions[0].id
        kept = []
        for point in points:
            passages = best_passages(point.text, sources)
            verdict, passage, quote, correction = ("not_found", None, "", "")
            if passages:
                verdict, passage, quote, correction = judge_point(llm, plan.topic, point.text, passages)
            if verdict == "supported":
                fact_id = add_fact(library, passage.source, question_id, point.text, quote)
                kept.append(point.model_copy(update={"fact_id": fact_id}))
                result.supported += 1
            elif verdict == "contradicted" and correction:
                fact_id = add_fact(library, passage.source, question_id, correction, quote)
                draft.corrected.append(f"{point.text} -> {correction} (from {passage.source.title[:60]})")
                log(f"    corrected from a source: {point.text[:70]} -> {correction[:70]}")
                kept.append(point.model_copy(update={"text": correction, "fact_id": fact_id}))
                result.corrected += 1
            elif verdict == "contradicted":
                draft.dropped.append(point.text)
                log(f"    dropped (a source says otherwise): {point.text[:90]}")
                result.dropped += 1
            else:
                kept.append(point)
                result.not_found += 1
        draft.points[number] = kept
    return result


def add_fact(library: Library, source: Source, question_id: str, claim: str, quote: str) -> str:
    """A checked point as a fact of the source that confirmed it; returns the new fact's id."""
    fact_id = f"F{len(library.facts) + 1}"
    library.facts.append(Fact(id=fact_id, question_id=question_id, source_id=source.id, claim=claim, quote=quote))
    return fact_id
