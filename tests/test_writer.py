import json

import pytest

from pptagent.facts import Fact, is_a_finding
from pptagent.plan import DeckPlan
from pptagent.sources import Source
from pptagent.writer import SectionDraft, section_facts, write_section

# ---------------------------------------------------------------- M2 fix: non-facts


@pytest.mark.parametrize("claim", [
    "The text does not provide information about long-term outcomes.",
    "The study did not report costs.",
    "Dosing schedules are not mentioned.",
    "No information is provided on children.",
])
def test_absence_is_not_a_finding(claim):
    assert not is_a_finding(claim)


@pytest.mark.parametrize("claim", [
    "Weight was not regained in the treatment group.",
    "Tirzepatide reduced weight by 20.9% at 72 weeks.",
    "There was no difference in mortality between groups.",
])
def test_real_findings_pass(claim):
    assert is_a_finding(claim)


# ---------------------------------------------------------------- writing a section with a fake model

SOURCES = {"S1": Source(id="S1", url="https://a.org", title="Old blog", published="2019", tier=4),
           "S2": Source(id="S2", url="https://b.org", title="New paper", published="2026", tier=1)}
FACTS = {
    "F1": Fact(id="F1", question_id="Q1", source_id="S1", claim="old", quote="Weight fell by 5% in 2019."),
    "F2": Fact(id="F2", question_id="Q1", source_id="S2", claim="new", quote="Weight fell by 17.8% at 72 weeks."),
    "F3": Fact(id="F3", question_id="Q2", source_id="S2", claim="other question", quote="Something else, 3%."),
}
PLAN = DeckPlan(title="T", audience="A", domain="health_social", slide_count=8, topic="t", citation_style="APA",
                made_on="2026-11-11",
                sections=[{"title": "Effect", "purpose": "p", "question_ids": ["Q1"]},
                          {"title": "Other", "purpose": "p", "question_ids": ["Q2"]}],
                questions=[{"id": f"Q{i}", "question": "?"} for i in range(1, 5)])


def numbers_slide(value):
    return {"slides": [{"kind": "key_numbers", "title": "Effect size", "numbers": [
        {"value": value, "label": "weight loss", "fact_id": "F2"},
        {"value": "5%", "label": "older estimate", "fact_id": "F1"}]}]}


class FakeLLM:
    """Gives prepared answers in order, to structured() (closing) and chat() (sections)."""

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def structured(self, role, prompt, cls, **kw):
        self.prompts.append(prompt)
        return cls.model_validate(self.answers.pop(0))

    def chat(self, role, messages, **kw):
        from types import SimpleNamespace
        self.prompts.append(messages[-1]["content"])
        return SimpleNamespace(text=json.dumps(self.answers.pop(0)))


def test_section_facts_are_this_sections_best_first():
    shown = section_facts(PLAN.sections[0], list(FACTS.values()), SOURCES)
    assert [f.id for f in shown] == ["F2", "F1"]   # tier 1 and 2026 before tier 4 and 2019; F3 is Q2


def test_good_answer_is_kept_as_is():
    llm = FakeLLM(numbers_slide("17.8%"))
    slides = write_section(llm, PLAN, PLAN.sections[0], FACTS, SOURCES, 1, 2, log=lambda m: None)
    assert [s.title for s in slides] == ["Effect size"] and len(llm.prompts) == 1
    assert "F2 | 2026 | tier 1 | new" in llm.prompts[0] and "F3" not in llm.prompts[0]


def test_a_wrong_number_is_sent_back_with_the_quote():
    llm = FakeLLM(numbers_slide("18%"), numbers_slide("17.8%"))
    slides = write_section(llm, PLAN, PLAN.sections[0], FACTS, SOURCES, 1, 2, log=lambda m: None)
    assert len(slides) == 1 and "'18%' does not appear" in llm.prompts[1] and "17.8% at 72 weeks" in llm.prompts[1]


def test_a_slide_still_wrong_after_the_retry_is_dropped():
    messages = []
    llm = FakeLLM(numbers_slide("18%"), numbers_slide("18%"))
    assert write_section(llm, PLAN, PLAN.sections[0], FACTS, SOURCES, 1, 2, log=messages.append) == []
    assert any("left out" in m and "Effect size" in m for m in messages)


def test_a_section_without_facts_is_left_out():
    empty = PLAN.sections[0].model_copy(update={"question_ids": ["Q4"]})
    assert write_section(FakeLLM(), PLAN, empty, FACTS, SOURCES, 1, 2, log=lambda m: None) == []


def test_sections_contain_content_slides_only():
    with pytest.raises(ValueError):
        SectionDraft(slides=[{"kind": "agenda", "title": "A", "bullets": [{"text": "x", "fact_ids": []}] * 2}])


# ---------------------------------------------------------------- sharing out the slides

from pptagent.writer import slide_budget, uses_dividers


def plan_with(slide_count, sections):
    return PLAN.model_copy(update={"slide_count": slide_count, "sections": [
        PLAN.sections[0].model_copy(update={"title": f"S{i}", "question_ids": [f"Q{i}"]}) for i in range(1, sections + 1)]})


def facts_per_question(*counts):
    return [Fact(id=f"F{q}{n}", question_id=f"Q{q}", source_id="S1", claim="c", quote="q")
            for q, count in enumerate(counts, start=1) for n in range(count)]


def test_dividers_only_when_there_is_room():
    assert not uses_dividers(plan_with(12, 6))
    assert uses_dividers(plan_with(20, 5))


def test_slides_follow_the_facts():
    # 11 slides - 3 fixed = 8 left, less than the 9 that dividers would need: 8 content slides,
    # shared 30 : 10 : 5 -> 5.3, 1.8, 0.9 -> rounded and capped at 4
    budget = slide_budget(plan_with(11, 3), facts_per_question(30, 10, 5))
    assert budget == [(3, 4), (1, 2), (1, 1)]


def test_every_section_gets_at_least_one_slide():
    assert all(low >= 1 and high >= 1 for low, high in slide_budget(plan_with(5, 4), facts_per_question(0, 0, 0, 9)))


# ---------------------------------------------------------------- closing

from pptagent.slides import Slide
from pptagent.writer import outline_of, write_closing

WRITTEN = [Slide(kind="key_numbers", title="Effect size", numbers=[
    {"value": "17.8%", "label": "weight loss", "fact_id": "F2"}, {"value": "5%", "label": "older", "fact_id": "F1"}])]


def closing_answer(*fact_ids):
    return {"subtitle": "What the evidence shows", "notes": "Thank you.",
            "takeaways": [{"text": f"Message {i}", "fact_ids": list(fact_ids)} for i in range(3)]}


def test_outline_shows_points_with_their_fact_ids():
    assert outline_of(WRITTEN) == "Effect size\n  - 17.8%: weight loss [F2]\n  - 5%: older [F1]"


def test_closing_gives_a_subtitle_and_a_takeaways_slide():
    llm = FakeLLM(closing_answer("F2", "F99"))
    subtitle, slide = write_closing(llm, PLAN, WRITTEN, FACTS, log=lambda m: None)
    assert subtitle == "What the evidence shows"
    assert slide.kind == "takeaways" and len(slide.bullets) == 3
    assert slide.bullets[0].fact_ids == ["F2"]            # the invented F99 is removed
    assert "17.8%: weight loss [F2]" in llm.prompts[0]


def test_closing_failure_leaves_the_deck_without_takeaways():
    class Failing:
        def structured(self, *a, **k):
            from pptagent.llm import LLMError
            raise LLMError("no valid answer")
    assert write_closing(Failing(), PLAN, WRITTEN, FACTS, log=lambda m: None) == ("", None)


# ---------------------------------------------------------------- the whole deck

import json

from pptagent.writer import WriterError, fit_words, load_research, save_deck, write_deck


def test_write_deck_assembles_title_agenda_sections_and_takeaways():
    two_sections = PLAN.model_copy(update={"slide_count": 6})
    other = {"slides": [{"kind": "bullets", "title": "Other finding", "bullets": [
        {"text": "Something else", "fact_ids": ["F3"]}, {"text": "And more", "fact_ids": ["F3"]}]}]}
    llm = FakeLLM(numbers_slide("17.8%"), other, closing_answer("F2"))
    deck = write_deck(llm, two_sections, FACTS, SOURCES, log=lambda m: None)
    assert [s.kind for s in deck.slides] == ["title", "agenda", "key_numbers", "bullets", "takeaways"]
    assert deck.slides[0].subtitle == "What the evidence shows" and deck.citation_style == "APA"
    assert [b.text for b in deck.slides[1].bullets] == ["Effect", "Other"]


def test_a_skipped_section_is_left_off_the_agenda():
    llm = FakeLLM(numbers_slide("18%"), numbers_slide("18%"),   # section 1: still wrong after the retry
                  {"slides": [{"kind": "bullets", "title": "Other finding", "bullets": [
                      {"text": "a", "fact_ids": ["F3"]}, {"text": "b", "fact_ids": ["F3"]}]}]},
                  closing_answer())
    deck = write_deck(llm, PLAN, FACTS, SOURCES, log=lambda m: None)
    assert [s.kind for s in deck.slides] == ["title", "bullets", "takeaways"]   # one section: no agenda


def test_nothing_written_is_an_error():
    empty = PLAN.model_copy(update={"sections": [PLAN.sections[0].model_copy(update={"question_ids": ["Q4"]}),
                                                 PLAN.sections[1].model_copy(update={"question_ids": ["Q4"]})]})
    with pytest.raises(WriterError):
        write_deck(FakeLLM(), empty, FACTS, SOURCES, log=lambda m: None)


def test_fit_words():
    assert fit_words("a b c", 5) == "a b c"
    assert fit_words("one two three four", 2) == "one two…"


def test_load_research_drops_non_facts_and_save_deck_round_trips(tmp_path):
    small = PLAN.model_copy(update={"slide_count": 5})   # 2 content slides: one per section
    (tmp_path / "plan.json").write_text(small.model_dump_json())
    junk = Fact(id="F9", question_id="Q1", source_id="S2", claim="The text does not provide costs.", quote="q")
    (tmp_path / "evidence.json").write_text(json.dumps([f.model_dump() for f in [*FACTS.values(), junk]]))
    (tmp_path / "sources.json").write_text(json.dumps([s.model_dump() for s in SOURCES.values()]))
    plan, facts, sources = load_research(tmp_path)
    assert sorted(facts) == ["F1", "F2", "F3"] and sorted(sources) == ["S1", "S2"]
    deck = write_deck(FakeLLM(numbers_slide("17.8%"), {"slides": [{"kind": "bullets", "title": "X", "bullets": [
        {"text": "a", "fact_ids": ["F3"]}, {"text": "b", "fact_ids": ["F3"]}]}]}, closing_answer()),
        plan, facts, sources, log=lambda m: None)
    from pptagent.slides import Deck
    assert Deck.model_validate_json(save_deck(deck, tmp_path).read_text()) == deck


def test_too_few_slides_is_sent_back():
    two_wanted = FakeLLM(numbers_slide("17.8%"), {"slides": [numbers_slide("17.8%")["slides"][0],
                                                             {"kind": "bullets", "title": "More", "bullets": [
                                                                 {"text": "a", "fact_ids": ["F1"]},
                                                                 {"text": "b", "fact_ids": ["F2"]}]}]})
    slides = write_section(two_wanted, PLAN, PLAN.sections[0], FACTS, SOURCES, 2, 3, log=lambda m: None)
    assert len(slides) == 2 and "needs at least 2 good slides; 1 passed" in two_wanted.prompts[1]


def good_bullets(title):
    return {"kind": "bullets", "title": title, "bullets": [{"text": "a", "fact_ids": ["F1"]},
                                                           {"text": "b", "fact_ids": ["F2"]}]}


def test_one_broken_slide_does_not_sink_the_section():
    broken = {"kind": "key_numbers", "title": "No numbers given"}
    llm = FakeLLM({"slides": [good_bullets("Good one"), broken]}, {"slides": [good_bullets("Good one")]})
    slides = write_section(llm, PLAN, PLAN.sections[0], FACTS, SOURCES, 1, 2, log=lambda m: None)
    assert [s.title for s in slides] == ["Good one"]
    assert "slide 2: Value error, a key_numbers slide needs 2 to 4 numbers, not 0" in llm.prompts[1]


def test_a_worse_retry_does_not_replace_a_better_first_answer():
    broken = {"kind": "key_numbers", "title": "No numbers given"}
    first = {"slides": [good_bullets("One"), good_bullets("Two"), broken]}
    llm = FakeLLM(first, {"slides": [broken]})
    slides = write_section(llm, PLAN, PLAN.sections[0], FACTS, SOURCES, 1, 3, log=lambda m: None)
    assert [s.title for s in slides] == ["One", "Two"]


def test_at_most_two_model_calls_per_section():
    llm = FakeLLM({"slides": []}, {"slides": []})
    write_section(llm, PLAN, PLAN.sections[0], FACTS, SOURCES, 1, 2, log=lambda m: None)
    assert len(llm.prompts) == 2 and llm.answers == []


def test_points_labelled_key_numbers_become_a_bullets_slide():
    from pptagent.writer import rescue_kind
    mislabelled = {**good_bullets("Side effects are common"), "kind": "key_numbers"}
    llm = FakeLLM({"slides": [mislabelled]})
    slides = write_section(llm, PLAN, PLAN.sections[0], FACTS, SOURCES, 1, 1, log=lambda m: None)
    assert [(s.kind, s.title) for s in slides] == [("bullets", "Side effects are common")]
    real = {"kind": "key_numbers", "title": "T", "numbers": [{"value": "1%", "label": "x", "fact_id": "F1"}]}
    assert rescue_kind(real) is real                      # a real numbers slide is left alone


def test_writing_runs_without_thinking():
    class Recorder(FakeLLM):
        def chat(self, role, messages, **kw):
            self.options = kw
            return super().chat(role, messages, **kw)
    llm = Recorder(numbers_slide("17.8%"))
    write_section(llm, PLAN, PLAN.sections[0], FACTS, SOURCES, 1, 1, log=lambda m: None)
    assert llm.options["think"] is False and llm.options["max_tokens"] == 4000


def test_a_section_never_has_more_slides_than_its_limit():
    messages = []
    llm = FakeLLM({"slides": [good_bullets("First"), good_bullets("Second"), good_bullets("Third")]})
    slides = write_section(llm, PLAN, PLAN.sections[0], FACTS, SOURCES, 1, 1, log=messages.append)
    assert [s.title for s in slides] == ["First"]          # the model's own order is kept
    assert any("over this section's limit of 1" in m and "Third" in m for m in messages)


def test_later_sections_are_told_what_was_already_said():
    llm = FakeLLM(numbers_slide("17.8%"), {"slides": [good_bullets("Other finding")]}, closing_answer())
    write_deck(llm, PLAN.model_copy(update={"slide_count": 5}), FACTS, SOURCES, log=lambda m: None)
    assert "do not repeat" not in llm.prompts[0]                                  # first section: nothing yet
    assert "do not repeat these findings" in llm.prompts[1] and "17.8%: weight loss [F2]" in llm.prompts[1]



def test_trimming_cuts_bullet_slides_first():
    from pptagent.writer import trim
    chart = Slide(kind="chart", title="C", chart={"type": "column", "unit": "%", "points": [
        {"label": "a", "value": 1, "fact_id": "F1"}, {"label": "b", "value": 2, "fact_id": "F1"}]})
    one, two = Slide(**good_bullets("B1")), Slide(**good_bullets("B2"))
    assert [s.title for s in trim([one, chart, two], 1)] == ["C"]
    assert [s.title for s in trim([one, chart, two], 2)] == ["B1", "C"]



def test_suggested_visuals():
    from pptagent.writer import suggest_visual
    process = PLAN.sections[0].model_copy(update={"title": "How trials were implemented"})
    plain = PLAN.sections[0].model_copy(update={"title": "Context", "purpose": "set the scene"})
    figures = [Fact(id=f"F{i}", question_id="Q1", source_id="S1", claim=f"Revenue rose {i}%", quote="q") for i in range(3)]
    assert suggest_visual(process, [], []) == "diagram"
    assert suggest_visual(plain, figures, []) == "image"                   # the first section sets the scene
    assert suggest_visual(plain, figures, ["image"]) == "chart"
    assert suggest_visual(plain, figures, ["image", "chart"]) == "key_numbers"   # not two charts in a row
    assert suggest_visual(plain, [], ["image"]) == ""                      # nothing to show: writer's choice
