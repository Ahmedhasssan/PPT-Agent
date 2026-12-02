"""
Fact-check the written deck with an independent model: the "checker", a different model from
the writer, so a mistake by one is not simply repeated by the other.

Every claim on every slide is checked against the exact quotes of the facts behind it (or,
for background points from the knowledge draft, against the checker's own knowledge):
  - each point, big number, chart value, comparison point and diagram box;
  - the order of a diagram's steps;
  - the slide title (against all the facts on the slide);
  - each takeaway (against the facts it cites, or against the slides it sums up).
Verdicts: "supported", "partly" (true but overstated or missing a condition) or "unsupported".

Fixes, all done by code:
  - an unsupported point, number, chart value or box is removed;
  - a slide that becomes too thin to stand on its own is removed;
  - a diagram whose order is unsupported is removed;
  - an unsupported or partly supported title is rewritten by the writer model from the facts.
"partly" points stay, and are listed in the report for a human to look at.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from .draft import is_background
from .facts import Fact
from .llm import LLMError
from .diagrams import arrows
from .slides import MAX_TITLE_WORDS, Deck, Slide, fact_ids_on, number_text

CHECK_TOKENS = 3000
CHECKED_KINDS = ("bullets", "key_numbers", "comparison", "chart", "diagram", "image", "table", "takeaways")


@dataclass
class Claim:
    """One thing a slide says, and where it lives on the slide (so a fix can find it)."""
    text: str
    fact_ids: list[str]
    part: str            # "title", "bullet", "number", "column", "point", "node", "order", "row"
    index: int = 0       # which bullet, number, ... on the slide
    column: int = 0      # for comparison points: which column


@dataclass
class Finding:
    slide: int           # slide number in the deck (1 = title slide)
    claim: Claim
    verdict: str
    reason: str
    correction: str = ""  # the checker's fully supported version, for "partly" claims
    action: str = ""      # what was done about it


@dataclass
class FactCheck:
    deck: Deck
    findings: list[Finding] = field(default_factory=list)
    claims: int = 0       # how many claims the checker gave a verdict on


# ---------------------------------------------------------------- what a slide claims


def claims_on(slide: Slide) -> list[Claim]:
    """Every checkable statement on a slide, each with the facts it should rest on."""
    on_slide = fact_ids_on(slide)
    claims = [Claim(slide.title, on_slide, "title")]
    for number, bullet in enumerate(slide.bullets):
        claims.append(Claim(bullet.text, bullet.fact_ids, "bullet", number))
    for number, key in enumerate(slide.numbers):
        claims.append(Claim(f"{key.value}: {key.label}", [key.fact_id], "number", number))
    for column_number, column in enumerate(slide.columns):
        for number, bullet in enumerate(column.bullets):
            claims.append(Claim(f"{column.heading}: {bullet.text}", bullet.fact_ids, "column", number, column_number))
    if slide.chart:
        for number, point in enumerate(slide.chart.points):
            claims.append(Claim(f"{point.label}: {number_text(point.value)} {slide.chart.unit}", [point.fact_id],
                                "point", number))
    if slide.diagram:
        for number, node in enumerate(slide.diagram.nodes):
            if node.fact_ids:
                claims.append(Claim(f"{node.label} {node.detail}".strip(), node.fact_ids, "node", number))
        if slide.diagram.type in ("steps", "timeline", "cycle"):
            order = " -> ".join(node.label for node in slide.diagram.nodes)
            claims.append(Claim(f"These happen in this order: {order}", on_slide, "order"))
        if slide.diagram.type == "architecture":
            nodes = slide.diagram.nodes
            links = "; ".join(f"{nodes[a].label} feeds {nodes[b].label}" for a, b in arrows(slide.diagram))
            claims.append(Claim(f"The parts connect like this: {links}", on_slide, "order"))
    if slide.table:
        for number, row in enumerate(slide.table.rows):
            values = "; ".join(f"{heading} = {cell}" for heading, cell in zip(slide.table.columns[1:], row.cells))
            claims.append(Claim(f"{row.label}: {values}", row.fact_ids, "row", number))
    return claims


# ---------------------------------------------------------------- asking the checker


class Verdict(BaseModel):
    claim: int = Field(description="the claim's number")
    verdict: Literal["supported", "partly", "unsupported"]
    reason: str = Field(description="one short sentence")
    correction: str = Field(default="", description='for "partly" only: the claim rewritten so the evidence '
                                                    'fully supports it, about as short; otherwise ""')


class Verdicts(BaseModel):
    verdicts: list[Verdict]


CHECK_PROMPT = """You are fact-checking a slide of a research presentation against its sources.

Evidence (each line: fact id: the exact words of the source):
{evidence}

Claims on the slide:
{claims}

For EVERY claim decide, using only the evidence above:
- "supported": the evidence says this, including any number exactly;
- "partly": broadly true but overstated, missing a condition, or mixing up details;
- "unsupported": the evidence does not say this, or contradicts it.
Evidence marked "(background knowledge)" is not from a source: it is expert knowledge from
the knowledge draft. A claim resting on it is "supported" if it is accurate by established
knowledge of the field, "partly" if a name, date or detail is wrong, and "unsupported" if it
is false. Use your own knowledge only for such claims; numbers must always come from a source.
A title is supported if it fairly sums up what the evidence says. A title that only names a
topic ("How the RSSM trains") is supported unless it states something false. For an order of steps,
judge whether the evidence supports that order. For each "partly" claim, also write a
correction: the same claim, rewritten so the evidence fully supports it (keep units exact)."""


def check_claims(llm, claims: list[Claim], evidence: dict[str, str]) -> list[Verdict]:
    """The checker's verdict on each claim (claims it skips count as unchecked)."""
    evidence_lines = "\n".join(f"{fact_id}: {quote}" for fact_id, quote in evidence.items()) or "(none)"
    claim_lines = "\n".join(f"{number}. {claim.text}" for number, claim in enumerate(claims, start=1))
    prompt = CHECK_PROMPT.format(evidence=evidence_lines, claims=claim_lines)
    try:
        return llm.structured("checker", prompt, Verdicts, think=False, temperature=0,
                              max_tokens=CHECK_TOKENS).verdicts
    except LLMError:
        return []


def evidence_for(claims: list[Claim], facts: dict[str, Fact]) -> dict[str, str]:
    """The quotes behind a slide's claims, each fact once."""
    evidence = {}
    for claim in claims:
        for fact_id in claim.fact_ids:
            if fact_id in facts and is_background(facts[fact_id]):
                evidence[fact_id] = f"(background knowledge) {facts[fact_id].quote}"
            elif fact_id in facts:
                evidence[fact_id] = facts[fact_id].quote
    return evidence


# ---------------------------------------------------------------- the whole deck


def fact_check(llm, deck: Deck, facts: dict[str, Fact], log=print, rewrite=None) -> FactCheck:
    """Check every content slide; remove what is unsupported; rewrite unsupported titles.

    rewrite(slide, reasons) -> Slide | None, if given, writes a slide with unsupported claims
    again from the checker's reasons; the new slide is checked too, and kept if it has fewer
    unsupported claims (so a slide is fixed rather than emptied where possible)."""
    result = FactCheck(deck)
    slides = []
    for number, slide in enumerate(deck.slides, start=1):
        if slide.kind not in CHECKED_KINDS:
            slides.append(slide)
            continue
        checked, findings = judge(llm, deck, slide, number, facts)
        if rewrite and slide.kind != "takeaways" and unsupported(findings):
            better = rewrite(slide, [f"{f.claim.text}: {f.reason}" for f in findings if f.verdict != "supported"])
            if better is not None:
                checked_again, findings_again = judge(llm, deck, better, number, facts)
                if checked_again and unsupported(findings_again) < unsupported(findings):
                    log(f"    slide {number}: written again after the fact-check "
                        f"({unsupported(findings)} -> {unsupported(findings_again)} unsupported claims)")
                    slide, checked, findings = better, checked_again, findings_again
        result.claims += checked
        if not checked:
            log(f"    slide {number}: the checker gave no usable answer; left as written")
        fixed = apply_fixes(llm, slide, findings, facts, log)
        result.findings += findings
        if fixed is not None:
            slides.append(fixed)
        else:
            log(f"    slide {number} ({slide.title!r}) removed: too little left after the fact-check")
    result.deck = deck.model_copy(update={"slides": slides})
    return result


def judge(llm, deck: Deck, slide: Slide, number: int, facts: dict[str, Fact]) -> tuple[int, list[Finding]]:
    """(how many of the slide's claims got a verdict, the claims that are not fully supported)."""
    claims = claims_on(slide)
    evidence = evidence_for(claims, facts)
    if slide.kind == "takeaways" and not evidence:   # uncited takeaways: check them against the slides
        evidence = {"SLIDES": outline_text(deck)}
    verdicts = {v.claim: v for v in check_claims(llm, claims, evidence)}
    findings = []
    for position, claim in enumerate(claims, start=1):
        verdict = verdicts.get(position)
        if verdict and verdict.verdict != "supported":
            findings.append(Finding(number, claim, verdict.verdict, verdict.reason, verdict.correction.strip()))
    return sum(1 for position in range(1, len(claims) + 1) if position in verdicts), findings


def unsupported(findings: list[Finding]) -> int:
    return sum(1 for f in findings if f.verdict == "unsupported")


def outline_text(deck: Deck) -> str:
    """Everything the content slides say, as plain text (evidence for uncited takeaways)."""
    lines = []
    for slide in deck.slides:
        if slide.kind in CHECKED_KINDS and slide.kind != "takeaways":
            lines += [claim.text for claim in claims_on(slide)]
    return " | ".join(lines)


# ---------------------------------------------------------------- fixing


def apply_fixes(llm, slide: Slide, findings: list[Finding], facts: dict[str, Fact], log=print) -> Slide | None:
    """The slide with unsupported parts removed and a weak title rewritten; None if too little is left."""
    data = slide.model_dump()
    removed = {"bullet": set(), "number": set(), "point": set(), "node": set(), "row": set()}
    removed_columns: dict[int, set[int]] = {}
    corrections: dict[tuple[str, int, int], str] = {}   # (part, column, index) -> corrected text
    for finding in findings:
        claim = finding.claim
        if claim.part == "title":
            continue
        if finding.verdict == "partly":
            if claim.part in ("bullet", "column") and finding.correction:
                corrections[(claim.part, claim.column, claim.index)] = finding.correction
                finding.action = f"corrected: {finding.correction!r}"
            else:
                finding.action = "kept; worth a human look"
            continue
        if claim.part == "order":
            finding.action = "slide removed (diagram order not supported)"
            return None
        if claim.part == "column":
            removed_columns.setdefault(claim.column, set()).add(claim.index)
        else:
            removed[claim.part].add(claim.index)
        finding.action = "removed"

    for (part, column_number, index), text in corrections.items():   # before removals, while indexes still match
        target = data["bullets"][index] if part == "bullet" else data["columns"][column_number]["bullets"][index]
        target["text"] = text
    data["bullets"] = [b for i, b in enumerate(data["bullets"]) if i not in removed["bullet"]]
    data["numbers"] = [n for i, n in enumerate(data["numbers"]) if i not in removed["number"]]
    for column_number, column in enumerate(data["columns"]):
        column["bullets"] = [b for i, b in enumerate(column["bullets"]) if i not in removed_columns.get(column_number, set())]
    if data["chart"]:
        data["chart"]["points"] = [p for i, p in enumerate(data["chart"]["points"]) if i not in removed["point"]]
    if data["diagram"]:
        data["diagram"]["nodes"] = [n for i, n in enumerate(data["diagram"]["nodes"]) if i not in removed["node"]]
    if data["table"]:
        data["table"]["rows"] = [r for i, r in enumerate(data["table"]["rows"]) if i not in removed["row"]]

    try:
        fixed = Slide.model_validate(data)
    except ValidationError:
        if corrections:
            # a correction broke a slide rule (e.g. too long): keep the original wording instead
            for finding in findings:
                if finding.action.startswith("corrected"):
                    finding.action = "kept; correction did not fit the slide"
            without_corrections = [f for f in findings if f.verdict != "partly"]
            return apply_fixes(llm, slide, without_corrections, facts, log)
        for finding in findings:
            if finding.action == "removed":
                finding.action = "removed, and with it the whole slide (too little left)"
        return None

    title_finding = next((f for f in findings if f.claim.part == "title"), None)
    if title_finding and slide.topic_title and title_finding.verdict != "unsupported":
        title_finding.action = "title kept (the expert's topic title; only a false one is rewritten)"
    elif title_finding:
        new_title = rewrite_title(llm, fixed, facts, topic=slide.topic_title)
        if new_title:
            title_finding.action = f"title rewritten: {new_title!r}"
            fixed = fixed.model_copy(update={"title": new_title})
        else:
            title_finding.action = "title kept (no better title written)"
    return fixed


class NewTitle(BaseModel):
    title: str = Field(description=f"the new title, at most {MAX_TITLE_WORDS} words")


TITLE_PROMPT = """This slide's title overstates or misstates its evidence. Write a new title of at
most {words} words that states the slide's main finding accurately, using only this evidence:
{evidence}

The slide's points:
{points}"""


TOPIC_TITLE_PROMPT = """This slide's title states something false. Write a new title of at most {words}
words that names what the slide teaches, accurately (a topic, e.g. "How carbon taxes set a
price"), using only this evidence:
{evidence}

The slide's points:
{points}"""


def rewrite_title(llm, slide: Slide, facts: dict[str, Fact], topic: bool = False) -> str:
    claims = [c for c in claims_on(slide) if c.part != "title"]
    evidence = evidence_for(claims, facts)
    if not evidence:
        return ""
    prompt = (TOPIC_TITLE_PROMPT if topic else TITLE_PROMPT).format(words=MAX_TITLE_WORDS,
                                 evidence="\n".join(f"- {quote}" for quote in evidence.values()),
                                 points="\n".join(f"- {c.text}" for c in claims))
    try:
        title = llm.structured("lead", prompt, NewTitle, think=False, max_tokens=500, timeout=120).title.strip()
    except LLMError:
        return ""
    if topic:
        title = title_case(title)   # like the expert's other titles
    return title if 0 < len(title.split()) <= MAX_TITLE_WORDS else ""


SMALL_WORDS = {"a", "an", "and", "as", "at", "but", "by", "for", "from", "in", "into", "of", "on", "or",
               "the", "to", "vs", "versus", "via", "with"}


def title_case(title: str) -> str:
    """"Carbon pricing: from pledges to hard signals" -> "Carbon Pricing: From Pledges to Hard Signals".
    Words already holding capitals ("CO2", "DreamerV3", "EU") stay as they are."""
    words = title.split()
    result = []
    for position, word in enumerate(words):
        starts_part = position == 0 or words[position - 1].endswith(":")
        if any(c.isupper() for c in word) or (word.lower() in SMALL_WORDS and not starts_part):
            result.append(word)
        else:
            result.append(word[:1].upper() + word[1:])
    return " ".join(result)
