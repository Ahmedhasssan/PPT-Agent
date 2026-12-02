"""The agent notices when the search services refuse it, instead of making an empty deck."""
import httpx
import pytest

from pptagent.llm import LLMError
from pptagent.plan import DeckPlan
from pptagent import research
from pptagent.research import (Library, SearchUnavailable, is_limit_reached, paper_search_problem,
                               run_research, web_search_problem)


class FakeEgress:
    """Answers OpenAlex and SearXNG with fixed responses."""
    searxng = "http://127.0.0.1:8888"

    def __init__(self, openalex: httpx.Response, searx: httpx.Response):
        self.openalex, self.searx = openalex, searx

    def get(self, url, *, params=None, purpose="", api=False):
        request = httpx.Request("GET", url)
        answer = self.openalex if "openalex" in url else self.searx
        return httpx.Response(answer.status_code, headers=answer.headers, content=answer.content, request=request)


LIMIT = httpx.Response(429, headers={"retry-after": "18000"})
OPENALEX_OK = httpx.Response(200, json={"results": [{"id": "W1"}]})
SEARX_OK = httpx.Response(200, json={"results": [{"url": "https://who.int/x"}]})
SEARX_BLOCKED = httpx.Response(200, json={"results": [], "unresponsive_engines": [["brave", "Suspended: too many requests"]]})


def test_paper_limit_is_reported_with_reset_time():
    assert paper_search_problem(FakeEgress(LIMIT, SEARX_OK)) == "daily limit reached; it resets in about 5 hour(s)"
    assert paper_search_problem(FakeEgress(OPENALEX_OK, SEARX_OK)) == ""


def test_blocked_web_engines_are_reported():
    problem = web_search_problem(FakeEgress(OPENALEX_OK, SEARX_BLOCKED))
    assert "brave: Suspended: too many requests" in problem
    assert web_search_problem(FakeEgress(OPENALEX_OK, SEARX_OK)) == ""


def test_limit_error_is_recognised():
    response = httpx.Response(429, request=httpx.Request("GET", "https://api.openalex.org/works"))
    error = httpx.HTTPStatusError("429", request=response.request, response=response)
    assert is_limit_reached(error)
    assert not is_limit_reached(httpx.ConnectError("refused"))


def plan() -> DeckPlan:
    # no questions, so no searches run beyond the service checks (model_construct skips validation)
    return DeckPlan.model_construct(topic="microplastics", title="Microplastics", audience="public",
                                    slide_count=10, citation_style="APA", domain="health_social",
                                    questions=[], sections=[], depth="general", key_terms=["microplastic"])


def test_stops_when_both_searches_refuse():
    with pytest.raises(SearchUnavailable, match="daily limit reached"):
        run_research(None, FakeEgress(LIMIT, SEARX_BLOCKED), plan(), None, log=lambda line: None)


def test_bad_coverage_answer_does_not_end_the_run(monkeypatch):
    def fails(*args):
        raise LLMError("gave no valid FollowUps")
    monkeypatch.setattr(research, "review_coverage", fails)
    library = run_research(None, FakeEgress(OPENALEX_OK, SEARX_OK), plan(), None, log=lambda line: None)
    assert isinstance(library, Library)


def test_stops_when_a_limit_leaves_too_few_facts(monkeypatch):
    monkeypatch.setattr(research, "review_coverage", lambda *args: [])
    with pytest.raises(SearchUnavailable, match="only 0 facts"):
        run_research(None, FakeEgress(LIMIT, SEARX_OK), plan(), None, log=lambda line: None)


def test_broken_links_from_search_are_skipped():
    class Searx:
        def search(self, query, time_range=None):
            return [{"url": "http:///go/v1/AfbhXYZ", "title": "broken"},
                    {"url": "https://www.who.int/news/x", "title": "good"}]
    found = research.search_web(Searx(), "microplastics", recent=False)
    assert [source.url for source in found] == ["https://www.who.int/news/x"]


def test_nearly_used_up_paper_allowance_is_reported():
    nearly = httpx.Response(200, headers={"x-ratelimit-remaining": "1", "retry-after": "3600"}, json={"results": []})
    assert paper_search_problem(FakeEgress(nearly, SEARX_OK)).startswith("daily limit nearly used up")
    plenty = httpx.Response(200, headers={"x-ratelimit-remaining": "900"}, json={"results": []})
    assert paper_search_problem(FakeEgress(plenty, SEARX_OK)) == ""


def test_only_one_deck_at_a_time(cfg):
    import fcntl
    from pptagent.cli import one_deck_at_a_time
    with one_deck_at_a_time(cfg):
        with open(cfg.paths.output / ".deck.lock", "w") as other:
            with pytest.raises(BlockingIOError):   # a second deck cannot start meanwhile
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_openalex_answers_are_reused_from_disk(tmp_path):
    from pptagent.research import openalex_works
    calls = []

    class Counting(FakeEgress):
        cache_dir = tmp_path
        def get(self, url, **kw):
            calls.append(url)
            return super().get(url, **kw)
    egress = Counting(OPENALEX_OK, SEARX_OK)
    first = openalex_works(egress, {"search": "world models"}, "test")
    again = openalex_works(egress, {"search": "world models"}, "test")
    assert first == again == [{"id": "W1"}] and len(calls) == 1   # the second answer came from disk
