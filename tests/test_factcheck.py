import json
from types import SimpleNamespace

from pptagent.facts import Fact
from pptagent.factcheck import claims_on, fact_check
from pptagent.slides import Deck, Slide

FACTS = {f"F{i}": Fact(id=f"F{i}", question_id="Q1", source_id="S1", claim="c", quote=f"Quote {i}: 1{i}%")
         for i in range(1, 6)}


def bullets_slide(*texts):
    return {"kind": "bullets", "title": "Weight loss is large",
            "bullets": [{"text": text, "fact_ids": [f"F{i}"]} for i, text in enumerate(texts, start=1)]}


def deck(*slides):
    return Deck(title="T", audience="A", citation_style="APA", slides=[{"kind": "title", "title": "T"}, *slides])


class FakeChecker:
    """Answers each check with prepared verdicts: {claim number: verdict}; rewrites titles as given."""

    def __init__(self, *answers, new_title="A fairer title"):
        self.answers, self.new_title, self.prompts = list(answers), new_title, []

    def structured(self, role, prompt, cls, **kw):
        self.prompts.append((role, prompt))
        if cls.__name__ == "NewTitle":
            return cls(title=self.new_title)
        verdicts = self.answers.pop(0)
        return cls.model_validate({"verdicts": [{"claim": n, "verdict": v, "reason": "r"} for n, v in verdicts.items()]})


def test_claims_cover_every_part_of_a_slide():
    slide = Slide(kind="diagram", title="How trials ran", diagram={"type": "steps", "nodes": [
        {"label": "Prepare", "fact_ids": ["F1"]}, {"label": "Run"}, {"label": "Measure"}]})
    parts = [c.part for c in claims_on(slide)]
    assert parts == ["title", "node", "order"]
    assert claims_on(slide)[-1].text == "These happen in this order: Prepare -> Run -> Measure"


def test_unsupported_points_are_removed_and_partly_ones_kept():
    checker = FakeChecker({1: "supported", 2: "supported", 3: "unsupported", 4: "partly"})   # 1 is the title
    result = fact_check(checker, deck(bullets_slide("A", "B", "C")), FACTS, log=lambda m: None)
    assert [b.text for b in result.deck.slides[1].bullets] == ["A", "C"]
    assert [(f.claim.text, f.verdict, f.action) for f in result.findings] == [
        ("B", "unsupported", "removed"), ("C", "partly", "kept; worth a human look")]
    assert checker.prompts[0][0] == "checker" and "F2: Quote 2: 12%" in checker.prompts[0][1]


def test_a_slide_left_too_thin_is_removed():
    checker = FakeChecker({2: "unsupported"})
    result = fact_check(checker, deck(bullets_slide("A", "B")), FACTS, log=lambda m: None)
    assert [s.kind for s in result.deck.slides] == ["title"]
    assert result.findings[0].action.startswith("removed, and with it the whole slide")


def test_an_overstated_title_is_rewritten():
    checker = FakeChecker({1: "partly"})
    result = fact_check(checker, deck(bullets_slide("A", "B")), FACTS, log=lambda m: None)
    assert result.deck.slides[1].title == "A fairer title"
    assert result.findings[0].action == "title rewritten: 'A fairer title'"


def test_an_unsupported_diagram_order_removes_the_slide():
    diagram = {"kind": "diagram", "title": "Steps", "diagram": {"type": "steps", "nodes": [
        {"label": "Run", "fact_ids": ["F1"]}, {"label": "Prepare"}, {"label": "Measure"}]}}
    checker = FakeChecker({3: "unsupported"})
    result = fact_check(checker, deck(diagram), FACTS, log=lambda m: None)
    assert [s.kind for s in result.deck.slides] == ["title"]


def test_no_answer_leaves_the_slide_as_written():
    class Silent(FakeChecker):
        def structured(self, role, prompt, cls, **kw):
            from pptagent.llm import LLMError
            raise LLMError("no answer")
    result = fact_check(Silent(), deck(bullets_slide("A", "B")), FACTS, log=lambda m: None)
    assert [b.text for b in result.deck.slides[1].bullets] == ["A", "B"] and result.findings == []



def test_partly_supported_points_are_replaced_by_the_correction():
    class Correcting(FakeChecker):
        def structured(self, role, prompt, cls, **kw):
            return cls.model_validate({"verdicts": [
                {"claim": 3, "verdict": "partly", "reason": "points, not percent", "correction": "Productivity rose 0.7 points"}]})
    result = fact_check(Correcting(), deck(bullets_slide("A", "Productivity rose 0.7%")), FACTS, log=lambda m: None)
    assert [b.text for b in result.deck.slides[1].bullets] == ["A", "Productivity rose 0.7 points"]
    assert result.findings[0].action == "corrected: 'Productivity rose 0.7 points'"


def test_a_slide_with_unsupported_claims_is_written_again_and_kept_if_better():
    checker = FakeChecker({2: "unsupported"},               # the slide as written: point A is unsupported
                          {1: "supported", 2: "supported", 3: "supported"})   # the rewritten slide: all supported
    better = Slide(**bullets_slide("A fixed", "B"))
    asked = []
    rewrite = lambda slide, reasons: asked.append(reasons) or better
    result = fact_check(checker, deck(bullets_slide("A", "B")), FACTS, log=lambda m: None, rewrite=rewrite)
    assert asked == [["A: r"]]
    assert [b.text for b in result.deck.slides[1].bullets] == ["A fixed", "B"] and result.findings == []


def test_a_rewrite_that_is_no_better_is_not_used():
    checker = FakeChecker({2: "unsupported"}, {2: "unsupported", 3: "unsupported"})
    worse = Slide(**bullets_slide("X", "Y"))
    result = fact_check(checker, deck(bullets_slide("A", "B")), FACTS, log=lambda m: None,
                        rewrite=lambda slide, reasons: worse)
    assert [s.kind for s in result.deck.slides] == ["title"]         # the original, fixed as before: too thin
    assert result.findings[0].claim.text == "A"
