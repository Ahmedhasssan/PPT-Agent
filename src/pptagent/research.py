"""
Step 2: research. For each question in the plan:

    queries  the clerk model writes 2 web queries and 1 scholarly query
    search   SearXNG (web; one query limited to the past year) and OpenAlex (papers, last 5 years)
    rank     by trust tier, then search position; blogs only if nothing better was found
    read     download and extract the text (several at once); papers use their abstract
    facts    the reader model pulls out facts with exact quotes (checked against the text)

Then the lead model looks at what is still thin and asks for up to 4 more searches.
Every source is read once, for all questions, because a page found for one question
often answers another.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date

import httpx
from pydantic import BaseModel, Field

from .egress import Egress, EgressBlocked
from .facts import Fact, extract_facts
from .llm import LLMError
from .plan import DeckPlan, Question
from .reading import read_web_source
from .sources import TIER_NAMES, Source, from_openalex, tier_for

WEB_RESULTS_PER_QUERY = 8
WEB_SOURCES_PER_QUESTION = 4
PAPERS_PER_QUESTION = 3
PAPER_YEARS = 5           # OpenAlex: papers from the last 5 years
MAX_FOLLOW_UPS = 4
PARALLEL_DOWNLOADS = 6


@dataclass
class Library:
    """Every source kept so far (each with an id S1, S2, ...) and every fact found."""
    sources: list[Source] = field(default_factory=list)
    facts: list[Fact] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)  # URLs and DOIs already considered

    @staticmethod
    def _keys(source: Source) -> set[str]:
        return {source.url.lower().rstrip("/")} | ({source.doi.lower()} if source.doi else set())

    def is_new(self, source: Source) -> bool:
        return not (self._keys(source) & self.seen)

    def remember(self, sources: list[Source]) -> None:
        """Mark sources as considered, so later searches do not pick them again."""
        for source in sources:
            self.seen |= self._keys(source)

    def add(self, source: Source, facts: list[Fact]) -> None:
        source.id = f"S{len(self.sources) + 1}"
        self.sources.append(source)
        for fact in facts:
            fact.source_id = source.id
            fact.id = f"F{len(self.facts) + 1}"
            self.facts.append(fact)

    def has_doi(self, doi: str) -> bool:
        return any(s.doi.lower() == doi.lower() for s in self.sources)

    def facts_for(self, question_id: str) -> list[Fact]:
        return [f for f in self.facts if f.question_id == question_id]

    def source(self, source_id: str) -> Source:
        return next(s for s in self.sources if s.id == source_id)


# ---------------------------------------------------------------- queries

class Queries(BaseModel):
    web: list[str] = Field(min_length=1, max_length=2, description="1-2 web search queries")
    scholarly: str = Field(description="1 query for a database of scientific papers")


QUERY_PROMPT = """Write search queries to answer this research question.
Deck topic: {topic}
Question: {question}

- web: 2 short web search queries (3-8 words each), e.g. include an organisation that
  publishes such data, or the word "statistics", "report" or the year {year}.
- scholarly: 1 query of 3-6 key terms for a database of scientific papers.
Write queries only, no explanations."""


def write_queries(llm, plan: DeckPlan, question: Question) -> Queries:
    prompt = QUERY_PROMPT.format(topic=plan.topic, question=question.question, year=date.today().year)
    return llm.structured("clerk", prompt, Queries, think=False, temperature=0, max_tokens=300)


# ---------------------------------------------------------------- searching

def search_web(egress: Egress, query: str, recent: bool) -> list[Source]:
    """Web results as (unread) sources, best tier first. Wikipedia and the like are skipped."""
    results = egress.search(query, time_range="year" if recent else None)[:WEB_RESULTS_PER_QUERY]
    found = []
    for position, result in enumerate(results):
        tier = tier_for(result["url"])
        if tier is None:
            continue
        kind = "news" if tier == 3 else "web"
        found.append((tier, position, Source(url=result["url"], title=result.get("title", ""), tier=tier,
                                             kind=kind, published=(result.get("publishedDate") or "")[:10],
                                             found_by=query)))
    found.sort(key=lambda item: (item[0], item[1]))
    return [source for _, _, source in found]


def search_papers(egress: Egress, query: str) -> list[Source]:
    since = date.today().year - PAPER_YEARS
    response = egress.get("https://api.openalex.org/works", purpose="search papers", api=True, params={
        "search": query,
        "filter": f"from_publication_date:{since}-01-01,has_abstract:true",
        "per-page": 10,
        "select": "id,doi,title,publication_date,type,authorships,primary_location,biblio,"
                  "abstract_inverted_index,cited_by_count",
    })
    response.raise_for_status()
    papers = [from_openalex(work, query) for work in response.json().get("results", [])]
    return [p for p in papers if p is not None]


def remove_duplicates(sources: list[Source]) -> list[Source]:
    """Both web queries may find the same page; keep its first appearance."""
    seen, unique = set(), []
    for source in sources:
        if source.url not in seen:
            seen.add(source.url)
            unique.append(source)
    return unique


def pick_web_sources(candidates: list[Source], limit: int) -> list[Source]:
    """The best `limit` sources; tier 4 (blogs, company pages) only to reach at least 2."""
    good = [s for s in candidates if s.tier <= 3]
    if len(good) >= 2:
        return good[:limit]
    return (good + [s for s in candidates if s.tier == 4])[:max(2, len(good))]


# ---------------------------------------------------------------- one round of research

def research_question(llm, egress: Egress, plan: DeckPlan, library: Library, cache_dir,
                      web_queries: list[str], paper_query: str | None, log=print) -> None:
    """Search, read and extract facts for one set of queries; results go into the library."""
    web: list[Source] = []
    for i, query in enumerate(web_queries):
        try:
            web += search_web(egress, query, recent=(i == 1))
        except (httpx.HTTPError, EgressBlocked) as e:
            log(f"    web search failed ({query!r}): {e}")
    web = remove_duplicates(web)
    web.sort(key=lambda s: s.tier)  # best tier first; within a tier, search order is kept
    web = pick_web_sources([s for s in web if library.is_new(s)], WEB_SOURCES_PER_QUESTION)
    library.remember(web)

    papers: list[Source] = []
    if paper_query:
        try:
            papers = [p for p in search_papers(egress, paper_query) if library.is_new(p)][:PAPERS_PER_QUESTION]
            library.remember(papers)
        except (httpx.HTTPError, EgressBlocked) as e:
            log(f"    paper search failed ({paper_query!r}): {e}")

    # Download the web pages several at a time; papers already have their abstract.
    with ThreadPoolExecutor(PARALLEL_DOWNLOADS) as pool:
        read = list(pool.map(lambda s: _try_read(egress, s, cache_dir, log), web))
    to_extract = [s for s in read if s is not None] + papers

    for source in to_extract:
        if source.doi and library.has_doi(source.doi):
            continue  # the same paper, already found another way (its DOI is only known after reading)
        try:
            facts = extract_facts(llm, source, plan.questions)
        except LLMError as e:  # one bad answer should not end the whole run
            log(f"    skipped (reader failed): {source.title[:60]}: {e}")
            continue
        library.add(source, facts)
        log(f"    {len(facts):2d} facts  tier {source.tier}  {source.title[:70] or source.url}")


def _try_read(egress, source, cache_dir, log):
    try:
        return read_web_source(egress, source, cache_dir)
    except (httpx.HTTPError, EgressBlocked, ValueError) as e:
        log(f"    could not read {source.url[:70]}: {type(e).__name__}")
        return None


# ---------------------------------------------------------------- gap review

class FollowUp(BaseModel):
    question_id: str
    query: str = Field(description="a new search query, different from the ones already tried")
    scholarly: bool = Field(description="true to search scientific papers, false for the web")


class FollowUps(BaseModel):
    searches: list[FollowUp] = Field(max_length=MAX_FOLLOW_UPS)


REVIEW_PROMPT = """You are checking research coverage for a presentation: "{title}".
Today's date: {today}. Below, each question with the facts found so far (source trust tier
1 = journals/official, 2 = academic, 3 = news, 4 = other web).

{coverage}

Which questions still lack solid, recent facts (fewer than 2 facts from tier 1-3, or only old
data)? For each, give one NEW search query that would find what is missing. At most
{max_follow_ups} searches; return {{"searches": []}} if coverage is good."""


def review_coverage(llm, plan: DeckPlan, library: Library) -> list[FollowUp]:
    lines = []
    for q in plan.questions:
        lines.append(f"{q.id}: {q.question}")
        facts = library.facts_for(q.id)
        if not facts:
            lines.append("   (no facts yet)")
        for fact in facts[:6]:
            source = library.source(fact.source_id)
            lines.append(f"   - tier {source.tier}, {source.year or 'n.d.'}: {fact.claim}")
    prompt = REVIEW_PROMPT.format(title=plan.title, today=date.today().isoformat(),
                                  coverage="\n".join(lines), max_follow_ups=MAX_FOLLOW_UPS)
    known = {q.id for q in plan.questions}
    return [s for s in llm.structured("lead", prompt, FollowUps).searches if s.question_id in known]


# ---------------------------------------------------------------- the whole step

def run_research(llm, egress: Egress, plan: DeckPlan, cache_dir, log=print) -> Library:
    library = Library()
    for question in plan.questions:
        log(f"\n{question.id}: {question.question}")
        queries = write_queries(llm, plan, question)
        log(f"    queries: {queries.web} | papers: {queries.scholarly!r}")
        research_question(llm, egress, plan, library, cache_dir, queries.web, queries.scholarly, log)

    log("\nReviewing coverage ...")
    follow_ups = review_coverage(llm, plan, library)
    if not follow_ups:
        log("    coverage is good, no follow-up searches")
    for follow_up in follow_ups:
        log(f"\n{follow_up.question_id} follow-up: {follow_up.query!r} ({'papers' if follow_up.scholarly else 'web'})")
        research_question(llm, egress, plan, library, cache_dir,
                          web_queries=[] if follow_up.scholarly else [follow_up.query],
                          paper_query=follow_up.query if follow_up.scholarly else None, log=log)
    return library


def coverage_summary(plan: DeckPlan, library: Library) -> list[str]:
    lines = []
    for q in plan.questions:
        facts = library.facts_for(q.id)
        tiers = sorted({library.source(f.source_id).tier for f in facts})
        tier_text = ", ".join(TIER_NAMES[t] for t in tiers) if tiers else "-"
        lines.append(f"{q.id}: {len(facts):2d} facts  ({tier_text})")
    return lines
