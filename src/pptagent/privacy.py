"""
Finds personal details in text, so they can be removed before anything leaves the Mac.

Two layers:
  1. Patterns: always on and instant. See DETECTORS below.
  2. A model (privacy.model_role in config.toml): optional. It catches what patterns cannot,
     such as "notes from Hamza, who sits next to me". It may only flag text that really
     appears in the input.

Public figures, organisations, places and the research topic itself are not personal details.

Use it like this:
    report = PrivacyGuard(cfg, llm).check("text")
    report.findings   # what was found
    report.redacted   # the text with each finding replaced, e.g. "[EMAIL]"
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel

from .config import Config


@dataclass(frozen=True)
class Finding:
    kind: str   # e.g. "email"
    text: str   # the text that matched
    start: int  # position in the original text
    end: int


# ---------------------------------------------------------------- extra checks
# A pattern alone gives false alarms on research text (years, version numbers, statistics).
# These checks run on each match and reject the ones that are not real personal details.

def passes_luhn_check(text: str) -> bool:
    """Card numbers end with a check digit (the Luhn algorithm); random digit strings fail it."""
    digits = [int(ch) for ch in text if ch.isdigit()]
    total = 0
    for position, digit in enumerate(reversed(digits)):
        if position % 2 == 1:  # every second digit from the right is doubled
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def is_valid_iban(text: str) -> bool:
    """IBANs carry a checksum: moved and converted to a number, the IBAN mod 97 must be 1."""
    iban = text.replace(" ", "")
    if not 15 <= len(iban) <= 34:
        return False
    rearranged = iban[4:] + iban[:4]
    as_number = "".join(str(int(ch, 36)) for ch in rearranged)  # A=10, B=11, ...
    return int(as_number) % 97 == 1


def looks_like_phone(text: str) -> bool:
    digits = re.sub(r"\D", "", text)
    if not 9 <= len(digits) <= 15:
        return False
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", text):
        return False  # shaped like an IP address
    groups = re.findall(r"\d+", text)
    if all(len(g) == 4 and g.startswith(("19", "20")) for g in groups):
        return False  # a list of years, like "1990 2000 2010"
    return True


def is_valid_ip(text: str) -> bool:
    return all(int(part) <= 255 for part in text.split("."))


# ---------------------------------------------------------------- the patterns

@dataclass(frozen=True)
class Detector:
    kind: str
    pattern: re.Pattern  # if it has a group named "found", only that part is the finding
    is_real: Callable[[str], bool] | None = None  # optional extra check on each match


RELATIONSHIPS = ("patient|client|customer|son|daughter|child|kid|wife|husband|partner|fianc[eé]e?|mother|"
                 "father|mom|mum|dad|brother|sister|cousin|uncle|aunt|grandmother|grandfather|friend|"
                 "colleague|co-?worker|neighbou?r|boss|manager|employee|student|tenant|landlord|roommate")

DETECTORS = [
    # my patient Sara Malik, my son Omar's reports   (someone known personally to the user)
    Detector("private_person", re.compile(
        rf"\b(?:my|our)\s+(?:own\s+)?(?:{RELATIONSHIPS})(?:'s)?,?\s+(?P<found>[A-Z][a-z]+(?:\s+[A-Z][a-z]+){{0,2}})")),

    # jane.doe@example.co.uk
    Detector("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")),

    # https://site.test/doc?token=abc123   (a link that carries a password or key)
    Detector("url_secret", re.compile(
        r"https?://\S*?[?&](token|key|apikey|api_key|access_token|password|pwd|secret|session|sid)=\S+", re.I)),

    # 4111 1111 1111 1111   (13-19 digits, spaces or dashes allowed)
    Detector("card_number", re.compile(r"(?<!\d)(\d[ -]?){12,18}\d(?!\d)"), passes_luhn_check),

    # GB82 WEST 1234 5698 7654 32
    Detector("iban", re.compile(r"\b[A-Z]{2}\d{2}( ?[A-Z0-9]{4}){2,7}( ?[A-Z0-9]{1,4})?\b"), is_valid_iban),

    # 123-45-6789 (US SSN), 35202-1234567-1 (Pakistan CNIC), QQ123456C (UK National Insurance)
    Detector("national_id", re.compile(r"\b\d{3}-\d{2}-\d{4}\b|\b\d{5}-\d{7}-\d\b|\b[A-CEGHJ-PR-TW-Z]{2}\d{6}[A-D]\b")),

    # +44 20 7946 0958, (415) 555-0134, 0300 1234567
    Detector("phone", re.compile(
        r"(?<![\w.])(\+\d{1,3}[\s.-]?)?(\(\d{1,4}\)[\s.-]?)?\d{2,5}([\s.-]?\d{2,5}){1,4}(?![\w.])"), looks_like_phone),

    # 192.168.1.20
    Detector("ip_address", re.compile(r"(?<![\d.])(\d{1,3}\.){3}\d{1,3}(?![\d.])"), is_valid_ip),

    # 221 Baker Street
    Detector("street_address", re.compile(
        r"\b\d{1,5}\s+([A-Z][a-z]+\s+){1,3}"
        r"(Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Boulevard|Blvd|Drive|Dr|Court|Ct|Way|Close|Crescent)\b\.?")),

    # born on 12/03/1987, DOB: 1987-03-12
    Detector("date_of_birth", re.compile(
        r"\b(born( on)?|DOB|date of birth)\b[:\s]{0,3}[^.\n]{0,15}?\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4}", re.I)),
]


def scan(text: str) -> list[Finding]:
    """Every pattern match in text, with overlapping matches removed."""
    findings = []
    for detector in DETECTORS:
        for match in detector.pattern.finditer(text):
            part = "found" if "found" in detector.pattern.groupindex else 0
            if detector.is_real and not detector.is_real(match.group(part)):
                continue
            findings.append(Finding(detector.kind, match.group(part), match.start(part), match.end(part)))
    return remove_overlaps(findings)


def remove_overlaps(findings: list[Finding]) -> list[Finding]:
    """When matches overlap (a card number also looks like a phone number), keep the one that
    starts first; if they start at the same place, keep the longer one."""
    ordered = sorted(findings, key=lambda f: (f.start, -(f.end - f.start)))
    kept: list[Finding] = []
    for finding in ordered:
        if kept and finding.start < kept[-1].end:
            continue  # overlaps the finding we already kept
        kept.append(finding)
    return kept


def redact(text: str, findings: list[Finding]) -> str:
    """Replace each finding with its kind, e.g. "[EMAIL]"."""
    # Work from the end of the text, so earlier positions are not shifted by the replacements.
    for finding in sorted(findings, key=lambda f: f.start, reverse=True):
        text = text[:finding.start] + f"[{finding.kind.upper()}]" + text[finding.end:]
    return text


# ---------------------------------------------------------------- the model check

class FlaggedItem(BaseModel):
    text: str
    kind: str


class FlaggedItems(BaseModel):
    items: list[FlaggedItem]


MODEL_PROMPT = """You protect the user's privacy. List the PRIVATE people and personal details in the text.

PRIVATE (list these): people the user knows personally or describes as a case (patients, family,
friends, colleagues, clients, neighbours, the user themself), their home addresses, contact
details, ID or account numbers.
PUBLIC (never list these): famous or historical people, scientists known for their work,
politicians, company leaders, companies, organisations, places, products, scientific terms.

Examples:
Text: Slides on the case of my patient Tom Reed and his heart surgery.
Answer: {{"items": [{{"text": "Tom Reed", "kind": "name"}}]}}
Text: A talk about Bilal, who works with me, and his long COVID symptoms.
Answer: {{"items": [{{"text": "Bilal", "kind": "name"}}]}}
Text: How Satya Nadella changed Microsoft's cloud strategy.
Answer: {{"items": []}}
Text: Rosalind Franklin's X-ray images and the discovery of DNA's structure.
Answer: {{"items": []}}
Text: final-year engineering students and their lecturers
Answer: {{"items": []}}

Copy each item exactly as written in the text.

Text: {text}
Answer:"""


@dataclass
class Report:
    findings: list[Finding]
    redacted: str

    @property
    def clean(self) -> bool:
        return not self.findings


class PrivacyGuard:
    def __init__(self, cfg: Config, llm=None):
        self.cfg = cfg
        self.llm = llm

    def check(self, text: str, *, use_llm: bool | None = None) -> Report:
        """Find personal details. use_llm=None follows config.toml (privacy.llm_check)."""
        findings = scan(text)
        if use_llm is None:
            use_llm = self.cfg.privacy.llm_check
        if use_llm and self.llm is not None:
            findings = add_new_findings(findings, self.ask_model(text))
        return Report(findings, redact(text, findings))

    def ask_model(self, text: str) -> list[Finding]:
        answer = self.llm.structured(self.cfg.privacy.model_role, MODEL_PROMPT.format(text=text), FlaggedItems,
                                     think=False, temperature=0, max_tokens=300)
        findings = []
        for item in answer.items:
            finding = locate(item, text)
            if finding:
                findings.append(finding)
        return findings


def locate(item: FlaggedItem, text: str) -> Finding | None:
    """Where the model's item appears in text, or None if the model made it up."""
    needle = item.text.strip()
    if len(needle) < 3:
        return None
    if not re.search(r"\b[A-Z]|\d", needle):
        return None  # a lower-case phrase ("engineering students") describes a group, not a person
    start = text.lower().find(needle.lower())
    if start < 0:
        return None
    kind = "personal:" + (item.kind.strip().lower() or "detail")
    return Finding(kind, text[start:start + len(needle)], start, start + len(needle))


def add_new_findings(existing: list[Finding], new: list[Finding]) -> list[Finding]:
    """existing plus each new finding that does not overlap one already there."""
    result = list(existing)
    for finding in new:
        overlaps = any(finding.start < other.end and other.start < finding.end for other in result)
        if not overlaps:
            result.append(finding)
    return sorted(result, key=lambda f: f.start)
