"""
The agent's only door to the internet.

Before any request is sent, check() applies these rules in order:
  1. Our own SearXNG on this Mac is always allowed.
  2. Only https is allowed.
  3. Blocked hosts (social media, link shorteners, ad networks) are never contacted.
  4. The destination must be an allowed API, or a URL that a search or API returned.
     So a model cannot invent a URL to send data somewhere.
  5. The host must be on the public internet, not this Mac or the home network.

On top of that, get():
  - removes personal details from query parameters,
  - follows redirects itself, so every hop goes through the same rules,
  - keeps no cookies and refuses downloads above the size limit,
  - writes every request, allowed or blocked, to logs/egress.jsonl.

Use it like this:
    egress.search("ocean acidification")                     # web search
    egress.get(url, purpose="read source")                   # a page a search returned
    egress.get(api_url, params={...}, purpose="...", api=True)  # one of the allowed APIs
"""
from __future__ import annotations

import ipaddress
import json
import socket
import threading
import time
from urllib.parse import urldefrag, urljoin, urlsplit

import httpx

from . import privacy
from .config import Config

MAX_REDIRECTS = 5


class EgressBlocked(Exception):
    """A request broke a rule. Nothing was sent."""


def lookup_addresses(host: str) -> list[str]:
    """The IP addresses a host name points to (DNS)."""
    return [info[4][0] for info in socket.getaddrinfo(host, None)]


def without_fragment(url: str) -> str:
    """https://site/page#section -> https://site/page"""
    return urldefrag(url.strip())[0]


def remove_personal_details(params: dict) -> tuple[dict, int]:
    """Query parameters with personal details replaced, and how many were replaced."""
    cleaned, count = {}, 0
    for name, value in params.items():
        if isinstance(value, str):
            findings = privacy.scan(value)
            count += len(findings)
            value = privacy.redact(value, findings)
        cleaned[name] = value
    return cleaned, count


# Wikimedia asks automated tools to name themselves; a script that looks like a browser is throttled
# ("429 Too Many Requests" on every photo search). The name says nothing about the user.
TOOL_HEADERS = {"User-Agent": "PPT-Agent/0.3 (local presentation tool)"}
TOOL_NAMED_HOSTS = ("wikimedia.org", "wikipedia.org")


def headers_for(url: str) -> dict | None:
    """Extra headers for this address: the tool's own name for Wikimedia, else none."""
    host = (urlsplit(url).hostname or "").lower()
    if any(host == name or host.endswith("." + name) for name in TOOL_NAMED_HOSTS):
        return TOOL_HEADERS
    return None


class Egress:
    def __init__(self, cfg: Config, *, resolver=lookup_addresses, transport: httpx.BaseTransport | None = None):
        """resolver and transport can be replaced in tests, so no real network is used."""
        self.settings = cfg.egress
        self.searxng = cfg.search.searxng
        self.audit_path = cfg.paths.logs / "egress.jsonl"
        self.cache_dir = cfg.paths.cache   # where answers worth keeping are stored (see research.openalex_works)
        self.resolve = resolver
        self.urls_from_results: set[str] = set()
        self.lock = threading.Lock()
        self.totals = {"requests": 0, "seconds": 0.0, "bytes": 0}  # for the end-of-run summary
        self.client = httpx.Client(
            headers={"User-Agent": self.settings.user_agent, "Accept-Language": "en", "DNT": "1"},
            timeout=self.settings.timeout,
            follow_redirects=False,  # we follow redirects ourselves, see _fetch()
            transport=transport,
        )

    def register(self, urls) -> None:
        """Remember URLs that a search or API returned; check() then allows fetching them."""
        for url in urls:
            if url:
                self.urls_from_results.add(without_fragment(url))

    # ---------------------------------------------------------------- the rules

    def check(self, url: str, *, api: bool = False) -> None:
        """Raise EgressBlocked if url breaks one of the rules (see the top of this file)."""
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        if not host:
            raise EgressBlocked(f"no host in {url!r}")

        if self._is_local_search(url):                       # rule 1
            return
        if parts.scheme != "https":                          # rule 2
            raise EgressBlocked(f"only https is allowed: {url}")
        if self._matches(host, self.settings.blocked_hosts):  # rule 3
            raise EgressBlocked(f"blocked host: {host}")
        if not self._is_permitted_destination(url, host):    # rule 4
            if api:
                raise EgressBlocked(f"not an allowed API: {host}")
            raise EgressBlocked(f"not from a search or API result: {url}")
        self._refuse_private_addresses(host)                 # rule 5

    def _is_local_search(self, url: str) -> bool:
        local = urlsplit(self.searxng)
        target = urlsplit(url)
        return (target.scheme, target.hostname, target.port) == (local.scheme, local.hostname, local.port)

    @staticmethod
    def _matches(host: str, rules: list[str]) -> bool:
        """True if host is one of the rules or a subdomain of one (m.facebook.com matches facebook.com)."""
        return any(host == rule or host.endswith("." + rule) for rule in rules)

    def _is_permitted_destination(self, url: str, host: str) -> bool:
        return self._matches(host, self.settings.api_hosts) or without_fragment(url) in self.urls_from_results

    def _refuse_private_addresses(self, host: str) -> None:
        try:
            addresses = self.resolve(host)
        except OSError as e:
            raise EgressBlocked(f"cannot resolve {host}: {e}") from None
        for address in addresses:
            ip = ipaddress.ip_address(address.split("%")[0])  # drop an IPv6 zone like "%en0"
            if not ip.is_global:
                raise EgressBlocked(f"{host} points to a private address ({address})")

    # ---------------------------------------------------------------- requests

    def get(self, url: str, *, params: dict | None = None, purpose: str, api: bool = False) -> httpx.Response:
        """GET url under the rules. purpose is a short label for the audit log."""
        params, removed = remove_personal_details(params or {})
        started = time.time()
        log = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"),  # when the request started
               "purpose": purpose, "url": url, "params": params, "redacted": removed}
        try:
            response = self._fetch(url, params, api)
            log.update(final_url=str(response.url), status=response.status_code, bytes=len(response.content))
            return response
        except EgressBlocked as e:
            log["blocked"] = str(e)
            raise
        except httpx.HTTPError as e:
            log["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:  # runs even if the request is interrupted (e.g. Ctrl+C), so nothing goes unlogged
            self.client.cookies.clear()  # never keep cookies between requests
            log["seconds"] = round(time.time() - started, 2)
            self._write_audit(log)
            with self.lock:
                self.totals["requests"] += 1
                self.totals["seconds"] += log["seconds"]
                self.totals["bytes"] += log.get("bytes", 0)

    def _fetch(self, url: str, params: dict, api: bool) -> httpx.Response:
        """Send the request, following redirects one hop at a time so that each hop is checked."""
        for _ in range(MAX_REDIRECTS + 1):
            self.check(url, api=api)
            request = self.client.build_request("GET", url, params=params, headers=headers_for(url))
            response = self.client.send(request, stream=True)
            if not response.is_redirect:
                return self._read_with_limit(response)

            response.close()
            url = urljoin(str(response.url), response.headers.get("location", ""))
            params = None  # the new URL carries its own query string
            if not api:
                self.register([url])  # a page that redirects may be followed; rules 1-5 still apply
        raise EgressBlocked(f"more than {MAX_REDIRECTS} redirects")

    def _read_with_limit(self, response: httpx.Response) -> httpx.Response:
        """Read the body, stopping if it grows past max_bytes."""
        chunks, size = [], 0
        try:
            for chunk in response.iter_bytes():
                size += len(chunk)
                if size > self.settings.max_bytes:
                    raise EgressBlocked(f"response larger than {self.settings.max_bytes} bytes")
                chunks.append(chunk)
        finally:
            response.close()
        # The body is already decompressed, so the compression headers no longer apply.
        headers = {name: value for name, value in response.headers.items()
                   if name.lower() not in ("content-encoding", "content-length", "transfer-encoding")}
        return httpx.Response(response.status_code, headers=headers, content=b"".join(chunks),
                              request=response.request)

    def _write_audit(self, log: dict) -> None:
        with self.lock:  # several downloads may finish at the same moment
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open("a") as f:
                f.write(json.dumps(log) + "\n")

    # ---------------------------------------------------------------- search

    def search(self, query: str, *, categories: str = "general", time_range: str | None = None,
               pages: int = 1) -> list[dict]:
        """Web search through the local SearXNG. The result URLs become fetchable.

        categories: "general", "science", "news", ...   time_range: "day", "month" or "year"
        """
        results = []
        for page in range(1, pages + 1):
            params = {"q": query, "format": "json", "categories": categories, "pageno": page}
            if time_range:
                params["time_range"] = time_range
            response = self.get(f"{self.searxng}/search", params=params, purpose=f"search:{categories}")
            response.raise_for_status()
            results += response.json().get("results", [])
        self.register(result.get("url") for result in results)
        return results

    def close(self) -> None:
        self.client.close()
