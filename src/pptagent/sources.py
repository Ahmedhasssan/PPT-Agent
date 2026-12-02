"""
A Source is one document the agent may cite: a paper, a report, a web page.

Each source gets a trust tier from who published it:
    1  peer-reviewed journals, governments, international organisations
    2  universities, preprints, research organisations
    3  established news organisations
    4  everything else (company sites, blogs); used only when nothing better is found
Wikipedia and video sites are never cited (they are summaries of other sources).
"""
from __future__ import annotations

import re

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

TIER_NAMES = {1: "peer-reviewed / official", 2: "academic / research", 3: "established news", 4: "other web"}

TIER_1_HOSTS = [
    # international and government bodies
    "who.int", "un.org", "undp.org", "unep.org", "unesco.org", "unicef.org", "oecd.org", "worldbank.org",
    "imf.org", "europa.eu", "iea.org", "irena.org", "ipcc.ch", "wto.org", "ilo.org", "fao.org",
    # journals and publishers of peer-reviewed work
    "nature.com", "science.org", "cell.com", "thelancet.com", "nejm.org", "bmj.com", "jamanetwork.com",
    "pnas.org", "ieee.org", "acm.org", "springer.com", "sciencedirect.com", "wiley.com", "tandfonline.com",
    "sagepub.com", "oup.com", "cambridge.org", "plos.org", "aps.org", "acs.org", "rsc.org", "iop.org",
    "ncbi.nlm.nih.gov", "pubmed.ncbi.nlm.nih.gov", "europepmc.org", "doi.org",
]
TIER_2_HOSTS = [
    "arxiv.org", "biorxiv.org", "medrxiv.org", "ssrn.com", "researchgate.net", "mdpi.com", "frontiersin.org",
    "ourworldindata.org", "pewresearch.org", "rand.org", "brookings.edu", "chathamhouse.org", "nber.org",
]
TIER_3_HOSTS = [
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "theguardian.com", "nytimes.com", "ft.com",
    "economist.com", "washingtonpost.com", "bloomberg.com", "aljazeera.com", "npr.org", "dw.com",
    "scientificamerican.com", "newscientist.com", "technologyreview.com", "statnews.com",
]
NEVER_CITED = ["wikipedia.org", "wikimedia.org", "wikiwand.com", "youtube.com", "youtu.be", "medium.com"]


def host_of(url: str) -> str:
    host = url.split("://", 1)[-1].split("/", 1)[0].split(":", 1)[0].lower()
    return host.removeprefix("www.")


def _matches(host: str, rules: list[str]) -> bool:
    return any(host == rule or host.endswith("." + rule) for rule in rules)


def is_government(host: str) -> bool:
    """.gov, .gov.uk, .gov.pk, .gouv.fr, .gob.mx, .go.jp, .gc.ca, .mil"""
    labels = host.split(".")
    return (labels[-1] in ("gov", "mil") or "gov" in labels[:-1] or "gouv" in labels or "gob" in labels
            or host.endswith((".go.jp", ".go.kr", ".gc.ca")))


def is_academic(host: str) -> bool:
    """.edu, .edu.pk, .ac.uk, .ac.jp, ..."""
    labels = host.split(".")
    return labels[-1] == "edu" or "edu" in labels[:-1] or "ac" in labels[:-1]


def tier_for(url: str) -> int | None:
    """The trust tier of a URL, or None if it must never be cited."""
    host = host_of(url)
    if _matches(host, NEVER_CITED):
        return None
    if _matches(host, TIER_1_HOSTS) or is_government(host):
        return 1
    if _matches(host, TIER_2_HOSTS) or is_academic(host):
        return 2
    if _matches(host, TIER_3_HOSTS):
        return 3
    return 4


NAME_PARTICLES = {"van", "von", "de", "der", "den", "da", "di", "du", "la", "le", "bin", "al", "el", "y", "dos", "del"}


def looks_like_a_person(name: str) -> bool:
    """True for "Jane Doe", "J. M. Doe", "Doe, Jane", "Ludwig van Beethoven"; false for the junk web
    pages give as authors: one word ("Step"), or ordinary lower-case words ("A. L. L. updated")."""
    words = name.replace(",", " ").split()
    if len(words) < 2:
        return False
    return all(word[0].isupper() or word.lower() in NAME_PARTICLES for word in words)


ET_AL = re.compile(r"\s*(,?\s*et\.? al\.?|\s+and others)\s*$", re.I)

class Source(BaseModel):
    id: str = ""            # "S1", "S2", ... given when the source is kept
    url: str
    title: str = ""
    authors: list[str] = []  # people, as written ("Jane M. Doe")
    organisation: str = ""   # used as the author when no people are named
    container: str = ""      # journal or website name
    published: str = ""      # "2025-03-14", "2025" or "" if unknown
    doi: str = ""            # "10.1234/abcd" (without https://doi.org/)
    volume: str = ""
    issue: str = ""
    pages: str = ""
    kind: Literal["article", "preprint", "report", "web", "news"] = "web"
    tier: int = 4
    found_by: str = ""       # the query that found it
    accessed: str = Field(default_factory=lambda: date.today().isoformat())
    full_text_url: str = ""  # a free full-text copy of a paper (PDF or page), if OpenAlex knows one
    text: str = Field(default="", exclude=True)  # the readable text; kept out of sources.json

    @field_validator("authors")
    @classmethod
    def clean_author_names(cls, authors: list[str]) -> list[str]:
        """Web pages sometimes give one author as "Doe et al." or "Jane Doe and others": keep the
        person's name only (otherwise "al." would be cited as a surname)."""
        cleaned = []
        for name in authors:
            surname_only = bool(ET_AL.search(name))   # "Doe et al.": one capitalised surname is fine here
            name = ET_AL.sub("", name).strip(" ,;")
            if looks_like_a_person(name) or (surname_only and name[:1].isupper() and len(name.split()) == 1):
                cleaned.append(name)
        return cleaned

    @property
    def year(self) -> str:
        return self.published[:4]


# ---------------------------------------------------------------- OpenAlex (scholarly works)

def from_openalex(work: dict, query: str) -> Source | None:
    """A Source from one OpenAlex work, with its abstract as the text. None if unusable."""
    abstract = rebuild_abstract(work.get("abstract_inverted_index"))
    if not work.get("title") or len(abstract) < 200:
        return None
    location = work.get("primary_location") or {}
    journal = (location.get("source") or {}).get("display_name") or ""
    biblio = work.get("biblio") or {}
    first, last = biblio.get("first_page") or "", biblio.get("last_page") or ""
    doi = (work.get("doi") or "").removeprefix("https://doi.org/")
    is_preprint = work.get("type") == "preprint" or "arxiv" in journal.lower()
    return Source(
        url=work.get("doi") or location.get("landing_page_url") or work["id"],
        title=work["title"],
        authors=[a["author"]["display_name"] for a in work.get("authorships", []) if a.get("author")],
        container=journal,
        published=work.get("publication_date") or "",
        doi=doi,
        volume=biblio.get("volume") or "",
        issue=biblio.get("issue") or "",
        pages=f"{first}-{last}" if first and last and first != last else first,
        kind="preprint" if is_preprint else "article",
        tier=2 if is_preprint else 1,
        found_by=query,
        full_text_url=free_full_text(work),
        text=abstract,
    )


def free_full_text(work: dict) -> str:
    """A link to a free full-text copy of a paper (open access), preferring a PDF; "" if none.
    arXiv landing pages (/abs/) are turned into their PDF (/pdf/)."""
    best = work.get("best_oa_location") or {}
    url = best.get("pdf_url") or (work.get("open_access") or {}).get("oa_url") or ""
    if "arxiv.org/abs/" in url:
        url = url.replace("/abs/", "/pdf/")
    url = url.replace("http://", "https://", 1)
    return url if url.startswith("https://") else ""


def rebuild_abstract(inverted: dict | None) -> str:
    """OpenAlex stores abstracts as {word: [positions]}; put the words back in order."""
    if not inverted:
        return ""
    positions = {}
    for word, places in inverted.items():
        for place in places:
            positions[place] = word
    return " ".join(positions[i] for i in sorted(positions))
