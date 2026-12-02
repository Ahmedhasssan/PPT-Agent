import json

import httpx
import pytest

from pptagent.egress import Egress, EgressBlocked

PUBLIC = "93.184.215.14"


def make(cfg, handler=None, dns=None):
    dns = dns or {}
    transport = httpx.MockTransport(handler or (lambda r: httpx.Response(200, text="ok")))
    return Egress(cfg, resolver=lambda host: [dns.get(host, PUBLIC)], transport=transport)


def audit(cfg):
    return [json.loads(l) for l in (cfg.paths.logs / "egress.jsonl").read_text().splitlines()]


def test_api_hosts_are_allowed(cfg):
    make(cfg).check("https://api.openalex.org/works?search=x", api=True)


def test_unknown_page_needs_provenance(cfg):
    eg = make(cfg)
    with pytest.raises(EgressBlocked, match="not from a search"):
        eg.check("https://news.example.org/article")
    eg.register(["https://news.example.org/article#section-2"])
    eg.check("https://news.example.org/article")


@pytest.mark.parametrize("url", ["https://www.reddit.com/r/x", "https://m.facebook.com/p", "https://bit.ly/abc"])
def test_blocked_hosts_even_with_provenance(cfg, url):
    eg = make(cfg)
    eg.register([url])
    with pytest.raises(EgressBlocked, match="blocked host"):
        eg.check(url)


def test_plain_http_is_refused(cfg):
    with pytest.raises(EgressBlocked, match="only https"):
        make(cfg).check("http://api.openalex.org/works")


@pytest.mark.parametrize("addr", ["127.0.0.1", "192.168.1.5", "10.0.0.8", "169.254.1.1", "::1"])
def test_private_addresses_are_refused(cfg, addr):
    eg = make(cfg, dns={"api.openalex.org": addr})
    with pytest.raises(EgressBlocked, match="private address"):
        eg.check("https://api.openalex.org/works")


def test_local_searxng_is_allowed(cfg):
    make(cfg).check(f"{cfg.search.searxng}/search?q=x")


def test_personal_details_are_removed_from_params_and_logged(cfg):
    seen = {}

    def handler(req):
        seen["q"] = req.url.params["search"]
        return httpx.Response(200, json={})

    make(cfg, handler).get("https://api.openalex.org/works", params={"search": "contact jane@x.org about trials"},
                           purpose="test", api=True)
    assert seen["q"] == "contact [EMAIL] about trials"
    entry = audit(cfg)[-1]
    assert entry["redacted"] == 1 and entry["status"] == 200 and "jane" not in json.dumps(entry)


def test_redirects_are_checked_hop_by_hop(cfg):
    def handler(req):
        if req.url.host == "news.example.org":
            return httpx.Response(302, headers={"location": "https://localhost.example/steal"})
        return httpx.Response(200, text="should not get here")

    eg = make(cfg, handler, dns={"localhost.example": "127.0.0.1"})
    eg.register(["https://news.example.org/a"])
    with pytest.raises(EgressBlocked, match="private address"):
        eg.get("https://news.example.org/a", purpose="test")
    assert "blocked" in audit(cfg)[-1]


def test_blocked_requests_are_logged(cfg):
    with pytest.raises(EgressBlocked):
        make(cfg).get("https://evil.example/collect", params={"d": "secret"}, purpose="test")
    assert audit(cfg)[-1]["blocked"].startswith("not from a search")


def test_size_cap(cfg):
    from dataclasses import replace
    small = replace(cfg, egress=replace(cfg.egress, max_bytes=100))
    eg = make(small, lambda r: httpx.Response(200, content=b"x" * 1000))
    with pytest.raises(EgressBlocked, match="larger than"):
        eg.get("https://api.openalex.org/works", purpose="test", api=True)


def test_no_cookies_are_kept(cfg):
    sent = []

    def handler(req):
        sent.append(req.headers.get("cookie"))
        return httpx.Response(200, headers={"set-cookie": "track=1; Path=/"})

    eg = make(cfg, handler)
    eg.get("https://api.openalex.org/a", purpose="test", api=True)
    eg.get("https://api.openalex.org/b", purpose="test", api=True)
    assert sent == [None, None]


def test_search_results_become_fetchable(cfg):
    def handler(req):
        return httpx.Response(200, json={"results": [{"url": "https://journal.example/paper", "title": "P"}]})

    eg = make(cfg, handler)
    eg.search("ocean acidification")
    eg.check("https://journal.example/paper")


def test_too_many_redirects(cfg):
    eg = make(cfg, lambda r: httpx.Response(302, headers={"location": "https://api.openalex.org/again"}))
    with pytest.raises(EgressBlocked, match="redirects"):
        eg.get("https://api.openalex.org/start", purpose="test", api=True)


def test_interrupted_request_is_still_logged(cfg):
    def handler(req):
        raise KeyboardInterrupt  # like pressing Ctrl+C mid-request

    with pytest.raises(KeyboardInterrupt):
        make(cfg, handler).get("https://api.openalex.org/works", purpose="test", api=True)
    entry = audit(cfg)[-1]
    assert "status" not in entry and "seconds" in entry and entry["url"].endswith("/works")


def test_wikimedia_gets_the_tool_name_others_do_not():
    from pptagent.egress import TOOL_HEADERS, headers_for
    assert headers_for("https://commons.wikimedia.org/w/api.php") == TOOL_HEADERS
    assert headers_for("https://upload.wikimedia.org/x.jpg") == TOOL_HEADERS
    assert headers_for("https://www.who.int/x") is None
    assert "ahmad" not in TOOL_HEADERS["User-Agent"].lower()   # nothing about the user
