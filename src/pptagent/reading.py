"""
Read a web source: download it through the network gate and keep only the readable text
(no menus, ads or comments), plus its title, authors, date and site name.

Journal pages also carry "citation_..." tags (citation_author, citation_journal_title,
citation_doi, ...) for reference managers such as Zotero. When present they give exact
bibliographic details, so a paper read as a web page is still cited as a journal article.
If a page has a DOI but no authors, the details are looked up in OpenAlex.

Downloads are cached in cache/ (one JSON file per URL), so re-running a topic is fast and
does not contact the site again. Delete the cache with: pptagent purge
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import lxml.html
import pymupdf
import trafilatura

from .egress import Egress
from .sources import Source

MIN_TEXT = 400        # characters; shorter pages are usually error pages or paywalls
MAX_PDF_PAGES = 30
CACHE_VERSION = 2     # raise when the cached fields change, so old entries are read again
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
                                      "nov", "dec"], start=1)}

ARXIV_ID = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", re.I)

def read_web_source(egress: Egress, source: Source, cache_dir: Path) -> Source | None:
    """source with its text and details filled in, or None if it has no usable text."""
    cached = _load_cache(cache_dir, source.url)
    if cached is None:
        response = egress.get(source.url, purpose="read source")
        if response.status_code != 200:
            return None
        is_pdf = "pdf" in response.headers.get("content-type", "") or response.content[:5] == b"%PDF-"
        cached = _from_pdf(response.content) if is_pdf else _from_html(response.text, source.url)
        _save_cache(cache_dir, source.url, cached)

    if len(cached["text"]) < MIN_TEXT:
        return None
    arxiv = arxiv_doi(source.url)
    if arxiv and not cached["doi"]:
        # an arXiv page: its authors are read badly from the page (affiliations, "arxiv.org"),
        # so they come from OpenAlex instead, by the paper's arXiv DOI (a cheap lookup)
        cached = fill_from_openalex(egress, {**cached, "doi": arxiv, "authors": []})
    elif cached["doi"] and not cached["authors"]:
        cached = fill_from_openalex(egress, cached)

    is_article = bool(cached["journal"] or cached["doi"])
    if is_article:
        kind = "article"
    elif is_report(cached, source.url):
        kind = "report"
    else:
        kind = source.kind
    return source.model_copy(update={
        "text": cached["text"],
        "title": cached["title"] or source.title,
        "authors": cached["authors"] or source.authors,
        "organisation": cached["site"] or source.organisation,
        "container": cached["journal"] or cached["site"] or source.container,
        "published": cached["date"] or source.published,
        "doi": cached["doi"],
        "volume": cached["volume"],
        "issue": cached["issue"],
        "pages": cached["pages"],
        "kind": kind,
    })


def read_full_text(egress: Egress, url: str, cache_dir: Path) -> str:
    """The text of a paper's free full-text copy (PDF or web page); "" if it cannot be read."""
    cached = _load_cache(cache_dir, url)
    if cached is None:
        response = egress.get(url, purpose="read full text")
        if response.status_code != 200:
            return ""
        is_pdf = "pdf" in response.headers.get("content-type", "") or response.content[:5] == b"%PDF-"
        cached = _from_pdf(response.content) if is_pdf else _from_html(response.text, url)
        _save_cache(cache_dir, url, cached)
    return cached["text"] if len(cached["text"]) >= MIN_TEXT else ""


def empty_details(fmt: str) -> dict:
    return {"text": "", "title": "", "authors": [], "site": "", "date": "", "format": fmt,
            "journal": "", "doi": "", "volume": "", "issue": "", "pages": ""}


def _from_html(html: str, url: str) -> dict:
    details = empty_details("html")
    doc = trafilatura.bare_extraction(html, url=url, with_metadata=True, include_comments=False,
                                      include_tables=True, favor_precision=True)
    if doc is not None:
        site = doc.sitename or ""
        details.update(text=doc.text or "", site=site, date=doc.date or "",
                       title=strip_site_name(doc.title or "", site),
                       authors=split_authors(doc.author or "", site))

    # Journal pages: the citation tags are more exact than what the page text suggests
    tags = citation_tags(html)
    if tags.get("citation_title"):
        details["title"] = tags["citation_title"][0]
    if tags.get("citation_author"):
        details["authors"] = tags["citation_author"]
    for field, tag in [("journal", "citation_journal_title"), ("volume", "citation_volume"),
                       ("issue", "citation_issue")]:
        details[field] = tags.get(tag, [""])[0]
    details["doi"] = tags.get("citation_doi", [""])[0].removeprefix("doi:")
    first, last = tags.get("citation_firstpage", [""])[0], tags.get("citation_lastpage", [""])[0]
    details["pages"] = f"{first}-{last}" if first and last and last != first else first
    for tag in ("citation_publication_date", "citation_date", "citation_online_date"):
        if tags.get(tag):
            details["date"] = iso_date(tags[tag][0]) or details["date"]
            break
    return details


def citation_tags(html: str) -> dict[str, list[str]]:
    """<meta name="citation_author" content="Gu, Weijun"> ... -> {"citation_author": ["Gu, Weijun", ...]}"""
    try:
        tree = lxml.html.fromstring(html.encode())
    except (ValueError, lxml.etree.ParserError):
        return {}
    tags: dict[str, list[str]] = {}
    for meta in tree.iter("meta"):
        name = (meta.get("name") or "").lower()
        content = (meta.get("content") or "").strip()
        if name.startswith("citation_") and content:
            tags.setdefault(name, []).append(content)
    return tags


def iso_date(text: str) -> str:
    """"2026/06/22" -> "2026-06-22", "2025 Dec 1" -> "2025-12-01", "2024" -> "2024", else "" """
    parts = re.findall(r"[A-Za-z]+|\d+", text)
    numbers = [p for p in parts if p.isdigit()]
    year = next((n for n in numbers if len(n) == 4), "")
    if not year:
        return ""
    month = next((MONTHS[p[:3].lower()] for p in parts if p[:3].lower() in MONTHS), None)
    others = [int(n) for n in numbers if n != year]
    if month is None and others:
        month = others.pop(0)
    day = others[0] if others else None
    if month and day and 1 <= month <= 12 and 1 <= day <= 31:
        return f"{year}-{month:02d}-{day:02d}"
    return year


def strip_site_name(title: str, site: str) -> str:
    """"Some finding | Johns Hopkins Bloomberg School" -> "Some finding" (when the end is the site)"""
    if not site:
        return title
    for separator in (" | ", " - ", " – ", " — "):
        if separator in title:
            head, tail = title.rsplit(separator, 1)
            if tail.lower() in site.lower() or site.lower() in tail.lower():
                return head.strip()
    return title


def arxiv_doi(url: str) -> str:
    """"https://arxiv.org/html/2509.18428v1" -> "10.48550/arXiv.2509.18428"; "" for other pages."""
    found = ARXIV_ID.search(url)
    return f"10.48550/arXiv.{found.group(1)}" if found else ""


def fill_from_openalex(egress: Egress, details: dict) -> dict:
    """Authors, journal and issue details for a DOI, from OpenAlex."""
    try:
        work = egress.get(f"https://api.openalex.org/works/doi:{details['doi']}", purpose="look up DOI",
                          api=True).json()
    except Exception:  # the page is still usable without these details
        return details
    location = work.get("primary_location") or {}
    biblio = work.get("biblio") or {}
    first, last = biblio.get("first_page") or "", biblio.get("last_page") or ""
    return {**details,
            "authors": [a["author"]["display_name"] for a in work.get("authorships", []) if a.get("author")],
            "journal": details["journal"] or (location.get("source") or {}).get("display_name") or "",
            "date": work.get("publication_date") or details["date"],
            "volume": details["volume"] or biblio.get("volume") or "",
            "issue": details["issue"] or biblio.get("issue") or "",
            "pages": details["pages"] or (f"{first}-{last}" if first and last and first != last else first)}


def _from_pdf(data: bytes) -> dict:
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        pages = [pdf[i].get_text() for i in range(min(len(pdf), MAX_PDF_PAGES))]
        meta = pdf.metadata or {}
    text = re.sub(r"[ \t]+", " ", "\n".join(pages))
    created = meta.get("creationDate") or ""  # "D:20250314..." in PDF files
    year = created[2:6] if created.startswith("D:") and created[2:6].isdigit() else ""
    details = empty_details("pdf")
    details.update(text=text, title=meta.get("title") or "", date=year,
                   authors=split_authors(meta.get("author") or "", ""))
    return details


ORGANISATION_WORDS = {"center", "centre", "institute", "university", "agency", "administration", "department",
                      "ministry", "office", "organization", "organisation", "association", "society", "council",
                      "foundation", "commission", "authority", "board", "bureau", "group", "team", "staff",
                      "editors", "news", "inc", "ltd", "llc", "corporation", "company"}


def split_authors(raw: str, site: str) -> list[str]:
    """"Jane Doe; John Roe" -> ["Jane Doe", "John Roe"].
    Organisations ("Center for Drug Evaluation and Research") and the site's own name are not
    people, so they are left out; the source then uses its site name as the author."""
    names = [name.strip() for name in re.split(r";|\|", raw) if name.strip()]
    return [name for name in names if name.lower() != site.lower() and not looks_like_organisation(name)]


def looks_like_organisation(name: str) -> bool:
    words = set(re.findall(r"[a-z]+", name.lower()))
    return bool(words & ORGANISATION_WORDS) or len(name.split()) > 5


def is_report(cached: dict, url: str) -> bool:
    """PDFs from official or research publishers are reports rather than web pages."""
    return cached.get("format") == "pdf" or "/report" in url.lower()


# ---------------------------------------------------------------- cache

def _cache_file(cache_dir: Path, url: str) -> Path:
    return cache_dir / (hashlib.sha1(url.encode()).hexdigest() + ".json")


def _load_cache(cache_dir: Path, url: str) -> dict | None:
    path = _cache_file(cache_dir, url)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return data if data.get("version") == CACHE_VERSION else None


def _save_cache(cache_dir: Path, url: str, data: dict) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    _cache_file(cache_dir, url).write_text(json.dumps({"url": url, "version": CACHE_VERSION, **data}))
