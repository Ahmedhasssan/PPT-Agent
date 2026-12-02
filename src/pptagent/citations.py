"""
Format references in IEEE, APA (7th edition) or Harvard (Cite Them Right) style.

    reference(source, "APA")            -> the entry for the reference list (markdown italics)
    in_text(source, "APA", number=3)    -> "(Doe & Roe, 2025)"  or "[3]" for IEEE

Author lists follow each style's rule: IEEE names up to 6 authors (then first + "et al."), APA
up to 20 (then the first 19, "...", and the last), Harvard (Cite Them Right) up to 3 (then
first + "et al."). A source without named people uses its organisation as the author.
"""
from __future__ import annotations

from urllib.parse import urlsplit

from datetime import date

from .sources import Source

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
MAX_AUTHORS = {"IEEE": 6, "APA": 20, "Harvard": 3}


# ---------------------------------------------------------------- names

def split_name(full: str) -> tuple[list[str], str]:
    """"Jane Mary Doe" -> (["Jane", "Mary"], "Doe");  "Doe, Jane Mary" -> the same"""
    if "," in full:
        family, given = full.split(",", 1)
        return given.split(), family.strip()
    parts = full.split()
    return parts[:-1], parts[-1] if parts else ""


def initials(given: list[str], spaced: bool) -> str:
    letters = [name[0].upper() + "." for name in given if name]
    return (" " if spaced else "").join(letters)


def ieee_name(full: str) -> str:      # "J. M. Doe"
    given, family = split_name(full)
    return f"{initials(given, spaced=True)} {family}".strip()


def apa_name(full: str) -> str:       # "Doe, J. M."
    given, family = split_name(full)
    return f"{family}, {initials(given, spaced=True)}".strip(", ")


def harvard_name(full: str) -> str:   # "Doe, J.M."
    given, family = split_name(full)
    return f"{family}, {initials(given, spaced=False)}".strip(", ")


MAX_PUBLISHER_WORDS = 6   # a longer "organisation" is really a page title

# well-known publishers, by web address, with the name they use for themselves
KNOWN_PUBLISHERS = {
    "who.int": "World Health Organization", "cdc.gov": "Centers for Disease Control and Prevention",
    "fda.gov": "U.S. Food and Drug Administration", "nih.gov": "National Institutes of Health",
    "medlineplus.gov": "MedlinePlus", "genome.gov": "National Human Genome Research Institute",
    "ema.europa.eu": "European Medicines Agency", "nhs.uk": "NHS", "gov.uk": "GOV.UK",
    "oecd.org": "OECD", "unesco.org": "UNESCO", "worldbank.org": "World Bank", "imf.org": "IMF",
    "iea.org": "International Energy Agency", "energy.gov": "U.S. Department of Energy",
    "nrel.gov": "National Renewable Energy Laboratory", "europa.eu": "European Union",
    "congress.gov": "Congressional Research Service", "ecb.europa.eu": "European Central Bank",
}


def publisher(source: Source) -> str:
    """Who to name when a source has no named people: the organisation or site the page gives
    (with a well-known publisher's own spelling, "Medlineplus" -> "MedlinePlus"); if the page
    gives none, the well-known publisher's name or the web address ("fda.gov"); never "Anon."."""
    host = (urlsplit(source.url).hostname or "").removeprefix("www.")
    matches = [domain for domain in KNOWN_PUBLISHERS if host == domain or host.endswith("." + domain)]
    known = KNOWN_PUBLISHERS[max(matches, key=len)] if matches else ""   # the most specific: ecb.europa.eu, not europa.eu
    given = source.organisation or source.container
    if given and (len(given.split()) > MAX_PUBLISHER_WORDS or given.strip().lower() == source.title.strip().lower()):
        given = ""   # a page title read as the site name ("Global Carbon Pricing Revenues Top a Record...")
    if given:
        return known if known and given.lower() == known.lower() else given
    return known or host or "Anon."


def join_names(names: list[str], last_joiner: str) -> str:
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + last_joiner + names[-1]


def author_list(source: Source, style: str) -> str:
    if not source.authors:
        return publisher(source)
    people = source.authors
    if style == "APA":
        names = [apa_name(p) for p in people]
        if len(names) > MAX_AUTHORS["APA"]:  # APA: first 19, an ellipsis, then the last author
            return ", ".join(names[:19]) + ", . . . " + names[-1]
        return join_names(names, ", & ")      # "Doe, J., & Roe, A."
    if len(people) > MAX_AUTHORS[style]:
        first = ieee_name(people[0]) if style == "IEEE" else harvard_name(people[0])
        return first + " et al."
    if style == "IEEE":
        return join_names([ieee_name(p) for p in people], ", and " if len(people) > 2 else " and ")
    return join_names([harvard_name(p) for p in people], " and ")


# ---------------------------------------------------------------- dates

def year_or_nd(source: Source) -> str:
    return source.year or "n.d."


def long_date(iso: str) -> str:
    """"2026-11-10" -> "10 November 2026" """
    d = date.fromisoformat(iso)
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def ieee_date(iso: str) -> str:
    """"2026-11-10" -> "Nov. 10, 2026" """
    d = date.fromisoformat(iso)
    month = MONTHS[d.month - 1]
    short = month if len(month) <= 4 else month[:3] + "."
    return f"{short} {d.day}, {d.year}"


# ---------------------------------------------------------------- references

def doi_link(source: Source) -> str:
    return f"https://doi.org/{source.doi}" if source.doi else source.url


def reference(source: Source, style: str) -> str:
    if style == "IEEE":
        return _ieee(source)
    if style == "APA":
        return _apa(source)
    return _harvard(source)


def _ieee(s: Source) -> str:
    who = author_list(s, "IEEE")
    if s.kind in ("article", "preprint") and s.container:
        parts = [f'{who}, "{s.title}," *{s.container}*']
        if s.volume:
            parts.append(f"vol. {s.volume}")
        if s.issue:
            parts.append(f"no. {s.issue}")
        if s.pages:
            parts.append(f"{'pp.' if '-' in s.pages else 'p.'} {s.pages.replace('-', '–')}")
        parts.append(year_or_nd(s))
        text = ", ".join(parts)
        return text + (f", doi: {s.doi}." if s.doi else ".")
    site = f" {s.container}." if s.container and s.container != who else ""
    return f'{who}, "{s.title},"{site} Accessed: {ieee_date(s.accessed)}. [Online]. Available: {s.url}'


def _apa(s: Source) -> str:
    who = author_list(s, "APA")
    if s.kind in ("article", "preprint") and s.container:
        volume = f", *{s.volume}*" if s.volume else ""
        issue = f"({s.issue})" if s.issue else ""
        pages = f", {s.pages.replace('-', '–')}" if s.pages else ""
        return f"{who} ({year_or_nd(s)}). {s.title}. *{s.container}*{volume}{issue}{pages}. {doi_link(s)}"
    site = f" {s.container}." if s.container and s.container != who else ""
    return f"{who} ({year_or_nd(s)}). *{s.title}*.{site} {s.url}"


def _harvard(s: Source) -> str:
    who = author_list(s, "Harvard")
    if s.kind in ("article", "preprint") and s.container:
        volume = f", {s.volume}" if s.volume else ""
        issue = f"({s.issue})" if s.issue else ""
        pages = f", pp. {s.pages.replace('-', '–')}" if s.pages else ""
        return (f"{who} ({year_or_nd(s)}) '{s.title}', *{s.container}*{volume}{issue}{pages}. "
                f"Available at: {doi_link(s)}" + ("." if s.doi else f" (Accessed: {long_date(s.accessed)})."))
    return f"{who} ({year_or_nd(s)}) *{s.title}*. Available at: {s.url} (Accessed: {long_date(s.accessed)})."


# ---------------------------------------------------------------- in-text citations

def in_text(source: Source, style: str, number: int) -> str:
    if style == "IEEE":
        return f"[{number}]"
    year = year_or_nd(source)
    if not source.authors:
        who = publisher(source)
    else:
        families = [split_name(p)[1] for p in source.authors]
        if len(families) == 1:
            who = families[0]
        elif len(families) == 2:
            who = f"{families[0]} {'&' if style == 'APA' else 'and'} {families[1]}"
        else:
            who = f"{families[0]} et al."
    return f"({who}, {year})"
