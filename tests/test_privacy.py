import pytest

from pptagent.privacy import PrivacyGuard, redact, scan


@pytest.mark.parametrize("text, kind", [
    ("write to jane.doe@example.co.uk today", "email"),
    ("call +44 20 7946 0958 now", "phone"),
    ("call (415) 555-0134", "phone"),
    ("call 415.555.0134", "phone"),
    ("WhatsApp 0300 1234567", "phone"),
    ("card 4111 1111 1111 1111 expires", "card_number"),
    ("IBAN GB82 WEST 1234 5698 7654 32", "iban"),
    ("SSN 123-45-6789", "national_id"),
    ("CNIC 35202-1234567-1", "national_id"),
    ("server at 192.168.1.20 is down", "ip_address"),
    ("she lives at 221 Baker Street, London", "street_address"),
    ("born on 12/03/1987 in Lahore", "date_of_birth"),
    ("see https://site.test/doc?id=4&token=abc123", "url_secret"),
    ("the case of my patient Sara Malik", "private_person"),
    ("using my son Omar's school reports", "private_person"),
])
def test_finds(text, kind):
    assert kind in {f.kind for f in scan(text)}


@pytest.mark.parametrize("text", [
    "global solar capacity 2015-2024",
    "emissions in 1990 2000 2010 2020",
    "CRISPR-Cas9 off-target effects in 2025 trials",
    "card 4111 1111 1111 1112",          # fails the Luhn check
    "version 3.11.4 of the library",
    "the 300.400.500.600 sequence",      # not a valid IP address
    "a sample of 12,500 patients aged 40-65",
])
def test_leaves_research_text_alone(text):
    assert scan(text) == []


def test_private_person_finding_is_only_the_name():
    [finding] = scan("Deck on my colleague Bilal Ahmed's divorce")
    assert finding.text == "Bilal Ahmed"


def test_public_people_are_not_patterns():
    assert scan("Marie Curie and my favourite topic, radiotherapy") == []


def test_redact_replaces_each_finding():
    text = "mail a@b.com and b@c.org"
    assert redact(text, scan(text)) == "mail [EMAIL] and [EMAIL]"


def test_card_number_is_not_also_a_phone():
    kinds = [f.kind for f in scan("4111-1111-1111-1111")]
    assert kinds == ["card_number"]


class FakeLLM:
    def __init__(self, items):
        self.items = items

    def structured(self, role, prompt, cls, **kw):
        return cls.model_validate({"items": self.items})


def test_llm_findings_must_appear_in_text(cfg):
    guard = PrivacyGuard(cfg, FakeLLM([{"text": "Hamza", "kind": "name"},
                                       {"text": "Invented Person", "kind": "name"}]))
    rep = guard.check("notes from Hamza, who sits next to me", use_llm=True)
    assert [f.text for f in rep.findings] == ["Hamza"]
    assert rep.redacted == "notes from [PERSONAL:NAME], who sits next to me"


def test_llm_check_can_be_skipped(cfg):
    guard = PrivacyGuard(cfg, FakeLLM([{"text": "Hamza", "kind": "name"}]))
    assert guard.check("notes from Hamza, who sits next to me", use_llm=False).clean


def test_model_findings_that_describe_groups_are_ignored(cfg):
    guard = PrivacyGuard(cfg, FakeLLM([{"text": "engineering students", "kind": "group"}]))
    assert guard.check("for engineering students", use_llm=True).clean
