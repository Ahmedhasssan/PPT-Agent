"""
Step 2: research. For each question in the plan:

    queries  the clerk model writes 2 web queries and 1 scholarly query
    search   SearXNG (web; one query limited to the past year) and OpenAlex (papers, last 5 years)
    rank     by trust tier, then search position; blogs only if nothing better was found
    read     download and extract the text (several at once); papers use their abstract, and for
             a technical deck the first two open-access papers per search are read in full
    facts    the reader model pulls out facts with exact quotes (checked against the text)

Then the lead model looks at what is still thin and asks for up to 4 more searches.
Every source is read once, for all questions, because a page found for one question
often answers another.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field

from .egress import Egress, EgressBlocked
from .facts import Fact, extract_facts
from .llm import LLMError
from .plan import DeckPlan, Question
from .reading import read_full_text, read_web_source
from .sources import TIER_NAMES, Source, from_openalex, tier_for

WEB_RESULTS_PER_QUERY = 8
WEB_SOURCES_PER_QUESTION = 4
PAPERS_PER_QUESTION = 3
PAPER_YEARS = 5           # OpenAlex: papers from the last 5 years
MAX_FOLLOW_UPS = 6
PARALLEL_DOWNLOADS = 6
LANDMARK_PAPERS = 4        # technical decks: the most-cited papers with a key term in their title
FULL_TEXTS_PER_SEARCH = 2   # technical decks: papers per search read in full (the rest by their abstract)
MIN_FACTS = 15             # after a search limit was hit, fewer facts than this: stop instead of a thin deck
TOO_MANY_REQUESTS = 429    # the HTTP status a service sends when its limit is reached
OPENALEX_CACHE_DAYS = 7     # OpenAlex answers are reused for a week
MIN_SEARCH_CREDITS = 100   # OpenAlex credits a deck needs at least (one search costs 10)
FULL_TEXTS_NAMED = 4       # technical decks: the key papers (landmarks, named ones) read in full
ENOUGH_NAMED_PAPERS = 3    # found this many of the draft's papers: skip the landmark search
MAX_NAMED_PAPERS = 12      # papers named by the knowledge draft that are looked up
SAME_TITLE = 0.7           # share of words two titles must share to be the same paper


class SearchUnavailable(Exception):
    """The search services refuse us (usually a daily limit), so a deck made now would be empty."""


@dataclass
class Library:
    """Every source kept so far (each with an id S1, S2, ...) and every fact found."""
    sources: list[Source] = field(default_factory=list)
    facts: list[Fact] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)  # URLs and DOIs already considered
    paper_search_off: bool = False   # OpenAlex said "limit reached": do not ask it again this run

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

{hint}
Write queries only, no explanations."""

DATA_HINT = """- web: 2 short web search queries (3-8 words each), e.g. include an organisation that
  publishes such data, or the word "statistics", "report" or the year {year}.
- scholarly: 1 query of 3-6 key terms for a database of scientific papers."""

EXPLAIN_HINT = """- web: 2 short web search queries (3-8 words each) that find a clear, trustworthy
  explanation, e.g. add "explained", "how it works" or "guide", or name a university,
  government agency or professional body that explains it.
- scholarly: 1 query of 3-6 key terms plus the word "review", to find review papers."""


def write_queries(llm, plan: DeckPlan, question: Question) -> Queries:
    hint = EXPLAIN_HINT if question.kind == "explain" else DATA_HINT.format(year=date.today().year)
    prompt = QUERY_PROMPT.format(topic=plan.topic, question=question.question, hint=hint)
    return llm.structured("clerk", prompt, Queries, think=False, temperature=0, max_tokens=300)


# ---------------------------------------------------------------- searching

def search_web(egress: Egress, query: str, recent: bool) -> list[Source]:
    """Web results as (unread) sources, best tier first. Wikipedia and the like are skipped."""
    results = egress.search(query, time_range="year" if recent else None)[:WEB_RESULTS_PER_QUERY]
    found = []
    for position, result in enumerate(results):
        if not urlsplit(result["url"]).hostname:
            continue   # a broken link with no website in it (Brave sometimes sends "http:///go/v1/...")
        tier = tier_for(result["url"])
        if tier is None:
            continue
        kind = "news" if tier == 3 else "web"
        found.append((tier, position, Source(url=result["url"], title=result.get("title", ""), tier=tier,
                                             kind=kind, published=(result.get("publishedDate") or "")[:10],
                                             found_by=query)))
    found.sort(key=lambda item: (item[0], item[1]))
    return [source for _, _, source in found]


def openalex_works(egress: Egress, params: dict, purpose: str) -> list[dict]:
    """The results of one OpenAlex search. Each search costs a tenth of the free daily allowance
    (about 100 searches a day), so answers are kept on disk for OPENALEX_CACHE_DAYS: asking again
    for the same topic (a retry, a test run) costs nothing."""
    cache_dir = getattr(egress, "cache_dir", None)
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:24]
    path = cache_dir / "openalex" / f"{key}.json" if cache_dir else None
    if path and path.exists() and time.time() - path.stat().st_mtime < OPENALEX_CACHE_DAYS * 86400:
        return json.loads(path.read_text())
    response = egress.get("https://api.openalex.org/works", purpose=purpose, api=True, params=params)
    response.raise_for_status()
    results = response.json().get("results", [])
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results))
    return results


def search_papers(egress: Egress, query: str) -> list[Source]:
    since = date.today().year - PAPER_YEARS
    results = openalex_works(egress, {
        "search": query,
        "filter": f"from_publication_date:{since}-01-01,has_abstract:true",
        "per-page": 10,
        "select": "id,doi,title,publication_date,type,authorships,primary_location,biblio,"
                  "abstract_inverted_index,cited_by_count,open_access,best_oa_location",
    }, purpose="search papers")
    papers = [from_openalex(work, query) for work in results]
    papers = [p for p in papers if p is not None]
    egress.register(p.full_text_url for p in papers)   # links an API returned may be read
    return papers


def find_landmarks(egress: Egress, key_terms: list[str], how_many: int = LANDMARK_PAPERS) -> list[Source]:
    """The most-cited papers of any year with a key term in their title ("World Models",
    "Dream to Control ... world models"): the work a field builds on, which a search for recent
    papers misses. Singular and plural forms of each term are both searched."""
    found = []   # (times cited, paper)
    for term in key_terms[:2]:
        base = term.strip().rstrip("s")
        for form in (base, base + "s"):
            results = openalex_works(egress, {"filter": f'title.search:"{form}",has_abstract:true',
                                              "sort": "cited_by_count:desc", "per-page": how_many,
                                              "select": "id,doi,title,publication_date,type,authorships,"
                                                        "primary_location,biblio,abstract_inverted_index,"
                                                        "cited_by_count,open_access,best_oa_location"},
                                     purpose="find landmark papers")
            for work in results:
                paper = from_openalex(work, f"landmark: {form}")
                if paper is not None:
                    found.append((work.get("cited_by_count") or 0, paper))
    found.sort(key=lambda item: -item[0])
    papers, titles = [], set()
    for _, paper in found:
        if paper.title.lower() not in titles:
            titles.add(paper.title.lower())
            papers.append(paper)
    egress.register(p.full_text_url for p in papers)
    return papers[:how_many]


def find_named_papers(egress: Egress, titles: list[str], log=print) -> list[Source]:
    """The papers the knowledge draft names, looked up by title in OpenAlex (any year). A paper is
    kept only if the title found matches the one asked for, so a misremembered title finds nothing
    rather than a different paper."""
    papers = []
    for title in titles[:MAX_NAMED_PAPERS]:
        results = openalex_works(egress, {
            "search": title, "filter": "has_abstract:true", "per-page": 3,
            "select": "id,doi,title,publication_date,type,authorships,primary_location,biblio,"
                      "abstract_inverted_index,cited_by_count,open_access,best_oa_location"}, purpose="find named paper")
        for work in results:
            paper = from_openalex(work, f"named: {title}")
            if paper is not None and same_title(paper.title, title):
                papers.append(paper)
                break
        else:
            log(f"    not found: {title[:80]}")
    egress.register(p.full_text_url for p in papers)
    return papers


def same_title(found: str, wanted: str) -> bool:
    """True if two titles share most of their words ("World Models" vs "World models")."""
    found_words = set(re.findall(r"[a-z0-9]+", found.lower()))
    wanted_words = set(re.findall(r"[a-z0-9]+", wanted.lower()))
    if not found_words or not wanted_words:
        return False
    return len(found_words & wanted_words) / max(len(found_words), len(wanted_words)) >= SAME_TITLE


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
                      web_queries: list[str], paper_query: str | None, log=print, explain: bool = False,
                      given_papers: list[Source] | None = None) -> None:
    """Search, read and extract facts for one set of queries; results go into the library.
    For data questions the second web query only looks at the past year; explanations can be any age."""
    web: list[Source] = []
    for i, query in enumerate(web_queries):
        try:
            web += search_web(egress, query, recent=(i == 1 and not explain))
        except (httpx.HTTPError, EgressBlocked) as e:
            log(f"    web search failed ({query!r}): {e}")
    web = remove_duplicates(web)
    web.sort(key=lambda s: s.tier)  # best tier first; within a tier, search order is kept
    web = pick_web_sources([s for s in web if library.is_new(s)], WEB_SOURCES_PER_QUESTION)
    library.remember(web)

    papers: list[Source] = [p for p in given_papers or [] if library.is_new(p)]
    library.remember(papers)
    if paper_query and not library.paper_search_off:
        try:
            found = [p for p in search_papers(egress, paper_query) if library.is_new(p)][:PAPERS_PER_QUESTION]
            library.remember(found)
            papers += found
        except (httpx.HTTPError, EgressBlocked) as e:
            if is_limit_reached(e):
                library.paper_search_off = True
                log("    paper search (OpenAlex) limit reached: no more paper searches in this run")
            else:
                log(f"    paper search failed ({paper_query!r}): {e}")

    # Download the web pages several at a time; papers already have their abstract. For a technical
    # deck, the first papers with a free full-text copy are read in full (methods and results).
    full_texts = FULL_TEXTS_NAMED if given_papers else FULL_TEXTS_PER_SEARCH
    full = [p for p in papers if p.full_text_url][:full_texts] if plan.depth == "technical" else []
    with ThreadPoolExecutor(PARALLEL_DOWNLOADS) as pool:
        read = list(pool.map(lambda s: _try_read(egress, s, cache_dir, log), web))
        bodies = list(pool.map(lambda p: _try_full_text(egress, p, cache_dir, log), full))
    for paper, body in zip(full, bodies):
        if body:
            paper.text = f"{paper.text}\n\n{body}"
            log(f"    full text read: {paper.title[:70]}")
    to_extract = [s for s in read if s is not None] + papers

    for source in to_extract:
        if source.doi and library.has_doi(source.doi):
            continue  # the same paper, already found another way (its DOI is only known after reading)
        if not is_on_topic(source, plan.key_terms):
            log(f"    skipped (not about {', '.join(plan.key_terms)}): {source.title[:70]}")
            continue
        try:
            facts = extract_facts(llm, source, plan.questions, technical=plan.depth == "technical",
                                  topic=plan.topic)
        except LLMError as e:  # one bad answer should not end the whole run
            log(f"    skipped (reader failed): {source.title[:60]}: {e}")
            continue
        library.add(source, facts)
        log(f"    {len(facts):2d} facts  tier {source.tier}  {source.title[:70] or source.url}")


def is_on_topic(source: Source, key_terms: list[str]) -> bool:
    """True if the source's title or text mentions at least one of the plan's key terms (plurals,
    hyphens and case do not matter). Without key terms (older plans) every source counts."""
    if not key_terms:
        return True
    text = re.sub(r"[-‐‑–]", " ", f"{source.title}\n{source.text}".lower())
    for term in key_terms:
        words = re.sub(r"[-‐‑–]", " ", term.lower()).split()
        if not words:
            continue
        stem = " ".join(words[:-1] + [words[-1].rstrip("s")])   # "world models" -> "world model"
        if stem and stem in text:
            return True
    return False


def _try_full_text(egress, paper, cache_dir, log) -> str:
    try:
        return read_full_text(egress, paper.full_text_url, cache_dir)
    except (httpx.HTTPError, EgressBlocked, ValueError, RuntimeError) as e:
        log(f"    could not read the full text of {paper.title[:60]}: {type(e).__name__}")
        return ""


def _try_read(egress, source, cache_dir, log):
    try:
        return read_web_source(egress, source, cache_dir)
    except (httpx.HTTPError, EgressBlocked, ValueError) as e:
        log(f"    could not read {source.url[:70]}: {type(e).__name__}")
        return None


# ---------------------------------------------------------------- are the search services working?

def is_limit_reached(error: Exception) -> bool:
    """True if a service answered "too many requests" (its limit is used up)."""
    return isinstance(error, httpx.HTTPStatusError) and error.response.status_code == TOO_MANY_REQUESTS


def resets_in(response: httpx.Response) -> str:
    """"; it resets in about 5 hours", from the service's Retry-After header, or "" if it does not say."""
    seconds = response.headers.get("retry-after", "")
    if not seconds.isdigit():
        return ""
    hours = max(1, round(int(seconds) / 3600))
    return f"; it resets in about {hours} hour(s)"


def paper_search_problem(egress: Egress) -> str:
    """"" if OpenAlex answers; otherwise a short reason, such as its daily limit being used up."""
    try:
        response = egress.get("https://api.openalex.org/works", purpose="check paper search", api=True,
                              params={"filter": "has_abstract:true", "per-page": 1, "select": "id"})
    except (httpx.HTTPError, EgressBlocked) as e:
        return f"not reachable ({type(e).__name__})"
    if response.status_code == TOO_MANY_REQUESTS:
        return "daily limit reached" + resets_in(response)
    if response.status_code != 200:
        return f"answered with error {response.status_code}"
    # This check is a cheap request; a real search costs more. So also look at what is left.
    remaining = response.headers.get("x-ratelimit-remaining", "")
    if remaining.isdigit() and int(remaining) < MIN_SEARCH_CREDITS:
        return "daily limit nearly used up" + resets_in(response)
    return ""


def web_search_problem(egress: Egress) -> str:
    """"" if SearXNG finds results; otherwise a short reason, such as the engines blocking us."""
    try:
        response = egress.get(f"{egress.searxng}/search", params={"q": "climate", "format": "json"},
                              purpose="check web search")
        response.raise_for_status()
        answer = response.json()
    except (httpx.HTTPError, EgressBlocked, ValueError) as e:
        return f"not reachable ({type(e).__name__})"
    if answer.get("results"):
        return ""
    refusals = [f"{engine}: {reason}" for engine, reason in answer.get("unresponsive_engines", [])]
    if refusals:
        return "no results, the search engines refuse us for now (" + "; ".join(refusals) + ")"
    return "no results"


# ---------------------------------------------------------------- gap review

class FollowUp(BaseModel):
    question_id: str
    query: str = Field(description="a new search query, different from the ones already tried")
    scholarly: bool = Field(description="true to search scientific papers, false for the web")


class FollowUps(BaseModel):
    searches: list[FollowUp] = Field(max_length=MAX_FOLLOW_UPS)


REVIEW_PROMPT = """You are checking research coverage for a presentation: "{title}".
Today's date: {today}. Below, each question (with its kind) and the facts found so far (source
trust tier 1 = journals/official, 2 = academic, 3 = news, 4 = other web).

{coverage}

Which questions are still thin?
- an "explain" question: fewer than 2 facts that clearly explain it (any year is fine);
- a "data" question: fewer than 2 facts from tier 1-3, or only old data.
For each thin question, give one NEW search query that would find what is missing. At most
{max_follow_ups} searches; return {{"searches": []}} if coverage is good."""


def review_coverage(llm, plan: DeckPlan, library: Library) -> list[FollowUp]:
    lines = []
    for q in plan.questions:
        lines.append(f"{q.id} ({q.kind}): {q.question}")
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

def run_research(llm, egress: Egress, plan: DeckPlan, cache_dir, log=print,
                 named_papers: list[str] = ()) -> Library:
    """All the research for a plan. named_papers: titles from the knowledge draft, looked up first."""
    library = Library()
    log("\nChecking the search services ...")
    paper_problem = paper_search_problem(egress)
    web_problem = web_search_problem(egress)
    if paper_problem and web_problem:
        raise SearchUnavailable(f"paper search (OpenAlex): {paper_problem}. Web search: {web_problem}.")
    if paper_problem:
        log(f"    paper search (OpenAlex): {paper_problem}; using web search only")
        library.paper_search_off = True
    if web_problem:
        log(f"    web search: {web_problem}; using paper search only")
    if not paper_problem and not web_problem:
        log("    both working")

    named: list[Source] = []
    if named_papers and not library.paper_search_off:
        log("\nPapers named in the knowledge draft ...")
        try:
            named = find_named_papers(egress, list(named_papers), log)
        except (httpx.HTTPError, EgressBlocked) as e:
            log(f"    named paper search failed: {e}")
            if is_limit_reached(e):
                library.paper_search_off = True
            named = []
        research_question(llm, egress, plan, library, cache_dir, [], None, log, given_papers=named)
    # the most-cited papers on the key terms, unless the draft's own key papers were found
    if (plan.depth == "technical" and plan.key_terms and not library.paper_search_off
            and len(named) < ENOUGH_NAMED_PAPERS):
        log("\nLandmark papers (most cited, any year) ...")
        try:
            landmarks = find_landmarks(egress, plan.key_terms)
        except (httpx.HTTPError, EgressBlocked) as e:
            log(f"    landmark search failed: {e}")
            if is_limit_reached(e):
                library.paper_search_off = True
            landmarks = []
        research_question(llm, egress, plan, library, cache_dir, [], None, log, given_papers=landmarks)
    for question in plan.questions:
        log(f"\n{question.id}: {question.question}")
        queries = write_queries(llm, plan, question)
        log(f"    queries: {queries.web} | papers: {queries.scholarly!r}")
        research_question(llm, egress, plan, library, cache_dir, queries.web, queries.scholarly, log,
                          explain=question.kind == "explain")

    log("\nReviewing coverage ...")
    try:
        follow_ups = review_coverage(llm, plan, library)
    except LLMError as e:  # a bad answer here only costs the follow-up searches, not the deck
        log(f"    coverage review failed, going on without follow-up searches: {str(e)[:120]}")
        follow_ups = []
    if not follow_ups:
        log("    coverage is good, no follow-up searches")
    kinds = {q.id: q.kind for q in plan.questions}
    for follow_up in follow_ups:
        log(f"\n{follow_up.question_id} follow-up: {follow_up.query!r} ({'papers' if follow_up.scholarly else 'web'})")
        research_question(llm, egress, plan, library, cache_dir,
                          web_queries=[] if follow_up.scholarly else [follow_up.query],
                          paper_query=follow_up.query if follow_up.scholarly else None, log=log,
                          explain=kinds[follow_up.question_id] == "explain")

    # A search limit hit along the way can leave too little to write a real deck: say so plainly.
    limit_hit = library.paper_search_off or bool(web_problem)
    if limit_hit and len(library.facts) < MIN_FACTS:
        raise SearchUnavailable(f"only {len(library.facts)} facts found, because a search limit was reached "
                                f"during the research")
    return library


def coverage_summary(plan: DeckPlan, library: Library) -> list[str]:
    lines = []
    for q in plan.questions:
        facts = library.facts_for(q.id)
        tiers = sorted({library.source(f.source_id).tier for f in facts})
        tier_text = ", ".join(TIER_NAMES[t] for t in tiers) if tiers else "-"
        lines.append(f"{q.id}: {len(facts):2d} facts  ({tier_text})")
    return lines
