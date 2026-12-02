import json

import pytest

from pptagent.facts import Fact, is_a_finding
from pptagent.plan import DeckPlan
from pptagent.sources import Source
from pptagent.writer import section_facts, write_section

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
NOTES = " ".join(["This sentence explains the slide in plain words for the audience."] * 6)


def outline(*planned):
    """A section plan answer: outline(("key_numbers", ["F2", "F1"]), ("bullets", ["F1"]))"""
    return {"slides": [{"kind": kind, "idea": "an idea", "fact_ids": ids} for kind, ids in planned]}


def numbers(value, title="Effect size"):
    return {"kind": "key_numbers", "title": title, "notes": NOTES, "numbers": [
        {"value": value, "label": "weight loss", "fact_id": "F2"},
        {"value": "5%", "label": "older estimate", "fact_id": "F1"}]}


def points(title, fact_id="F1", count=4, notes=NOTES):
    return {"kind": "bullets", "title": title, "notes": notes,
            "bullets": [{"text": f"point {i}", "fact_ids": [fact_id]} for i in range(count)]}


@pytest.fixture
def no_visuals(monkeypatch):
    """Deck tests check how a deck is put together, so no visual is asked for."""
    import pptagent.writer
    monkeypatch.setattr(pptagent.writer, "suggest_visual", lambda *args, **kwargs: "")


class FakeLLM:
    """Gives prepared answers in order, to structured() (closing) and chat() (plans and slides).
    An answer that is a str is sent as it is (to test answers that are not JSON)."""

    def __init__(self, *answers):
        self.answers, self.prompts, self.options = list(answers), [], []

    def structured(self, role, prompt, cls, **kw):
        self.prompts.append(prompt)
        return cls.model_validate(self.answers.pop(0))

    def chat(self, role, messages, **kw):
        from types import SimpleNamespace
        self.prompts.append(messages[-1]["content"])
        self.options.append(kw)
        answer = self.answers.pop(0) if self.answers else "out of answers"
        return SimpleNamespace(text=answer if isinstance(answer, str) else json.dumps(answer))


def write(llm, high=2, visual="", messages=None):
    log = messages.append if messages is not None else (lambda m: None)
    return write_section(llm, PLAN, PLAN.sections[0], FACTS, SOURCES, 1, high, log=log, visual=visual)


def test_section_facts_are_this_sections_best_first():
    shown = section_facts(PLAN.sections[0], list(FACTS.values()), SOURCES)
    assert [f.id for f in shown] == ["F2", "F1"]   # tier 1 and 2026 before tier 4 and 2019; F3 is Q2


def test_a_section_is_planned_then_written_slide_by_slide():
    llm = FakeLLM(outline(("key_numbers", ["F2"]), ("bullets", ["F1"])), numbers("17.8%"), points("More"))
    slides = write(llm)
    assert [s.title for s in slides] == ["Effect size", "More"] and len(llm.prompts) == 3
    assert "Plan exactly 2 slides" in llm.prompts[0] and "F2 | 2026 | tier 1 | new" in llm.prompts[0]
    assert "F3" not in llm.prompts[0]                                   # another section's fact
    assert "A key_numbers slide" in llm.prompts[1] and "A bullets slide" in llm.prompts[2]
    assert "Effect size" in llm.prompts[2]                              # the second slide knows the first


def test_a_wrong_number_is_sent_back_with_the_quote():
    llm = FakeLLM(outline(("key_numbers", ["F2", "F1"])), numbers("18%"), numbers("17.8%"))
    assert len(write(llm, high=1)) == 1
    assert "'18%' does not appear" in llm.prompts[2] and "17.8% at 72 weeks" in llm.prompts[2]


def test_a_visual_that_stays_wrong_is_tried_as_bullets():
    messages = []
    llm = FakeLLM(outline(("key_numbers", ["F2", "F1"])), numbers("18%"), numbers("18%"), numbers("18%"),
                  points("As points"))
    slides = write(llm, high=1, messages=messages)
    assert [(s.kind, s.title) for s in slides] == [("bullets", "As points")]
    assert any("trying it as a bullets slide" in m for m in messages)


def test_a_slide_that_never_works_is_left_out():
    messages = []
    llm = FakeLLM(outline(("bullets", ["F1"])), "not json", "not json", "not json")
    assert write(llm, high=1, messages=messages) == [] and len(llm.prompts) == 4   # plan + 3 tries
    assert any("left out" in m for m in messages)


def test_a_section_without_facts_is_left_out():
    empty = PLAN.sections[0].model_copy(update={"question_ids": ["Q4"]})
    assert write_section(FakeLLM(), PLAN, empty, FACTS, SOURCES, 1, 2, log=lambda m: None) == []


def test_thin_slides_get_one_try_to_be_fuller():
    llm = FakeLLM(outline(("bullets", ["F1"])), points("Thin", count=2, notes="Short."), points("Fuller"))
    assert [s.title for s in write(llm, high=1)] == ["Fuller"]
    assert "has only 2 points" in llm.prompts[2] and "notes are too short" in llm.prompts[2]


def test_a_slide_that_stays_thin_is_kept_after_one_try():
    thin = points("Thin", count=2, notes="Short.")
    llm = FakeLLM(outline(("bullets", ["F1"])), thin, thin, thin)
    assert [s.title for s in write(llm, high=1)] == ["Thin"] and len(llm.prompts) == 3


def test_the_plan_is_made_safe():
    from pptagent.writer import PlannedSlide, checked_outline
    shown = [FACTS["F2"], FACTS["F1"]]
    plan = [PlannedSlide(kind="bullets", idea="a", fact_ids=["F1", "F99"]),      # F99 does not exist
            PlannedSlide(kind="chart", idea="b", fact_ids=["F77"]),             # nothing real left: dropped
            PlannedSlide(kind="diagram", idea="c", fact_ids=["F2"]),
            PlannedSlide(kind="bullets", idea="d", fact_ids=["F2"])]
    safe = checked_outline([p.model_copy() for p in plan], shown, 2, "diagram")
    assert [(p.kind, p.fact_ids) for p in safe] == [("diagram", ["F2"]), ("bullets", ["F1"])]   # visual first
    forced = checked_outline([p.model_copy() for p in plan], shown, 2, "image")
    assert [p.kind for p in forced] == ["image", "diagram"]                  # no image planned: the first becomes one


def test_a_fact_is_planned_for_one_slide_only():
    from pptagent.writer import PlannedSlide, checked_outline
    shown = [FACTS["F2"], FACTS["F1"]]
    plan = [PlannedSlide(kind="bullets", idea="a", fact_ids=["F1", "F2", "F1"]),
            PlannedSlide(kind="bullets", idea="b", fact_ids=["F2"])]     # only repeats: dropped
    assert [p.fact_ids for p in checked_outline(plan, shown, 3, "")] == [["F1", "F2"]]


def test_facts_used_in_earlier_sections_are_not_offered_again():
    earlier = [Slide(**numbers("17.8%"))]                    # cites F2 and F1: nothing new is left for section 1
    assert write_section(FakeLLM(), PLAN, PLAN.sections[0], FACTS, SOURCES, 1, 2,
                         log=lambda m: None, earlier=earlier) == []


def test_without_a_usable_plan_the_facts_are_shared_out():
    llm = FakeLLM("not json", "not json", points("From facts"))   # the plan fails twice
    assert [s.title for s in write(llm, high=2)] == ["From facts"]          # 2 facts: one simple slide


def test_points_labelled_key_numbers_become_a_bullets_slide():
    from pptagent.writer import rescue_kind
    mislabelled = {**points("Side effects are common"), "kind": "key_numbers"}
    llm = FakeLLM(outline(("key_numbers", ["F1"])), mislabelled, mislabelled, mislabelled, mislabelled)
    assert [(s.kind, s.title) for s in write(llm, high=1)] == [("bullets", "Side effects are common")]
    assert "this must be a key_numbers slide" in llm.prompts[2]          # first asked again for real numbers
    real = {"kind": "key_numbers", "title": "T", "numbers": [{"value": "1%", "label": "x", "fact_id": "F1"}]}
    assert rescue_kind(real) is real                      # a real numbers slide is left alone


def test_a_slide_in_a_list_is_accepted():
    llm = FakeLLM(outline(("bullets", ["F1"])), {"slides": [points("In a list")]})
    assert [s.title for s in write(llm, high=1)] == ["In a list"]


def test_writing_runs_without_thinking_and_with_small_answers():
    from pptagent.writer import OUTLINE_TOKENS, SLIDE_TOKENS
    llm = FakeLLM(outline(("bullets", ["F1"])), points("P"))
    write(llm, high=1)
    assert all(options["think"] is False for options in llm.options)
    assert [options["max_tokens"] for options in llm.options] == [OUTLINE_TOKENS, SLIDE_TOKENS]


# ---------------------------------------------------------------- sharing out the slides

from pptagent.writer import slide_budget, uses_dividers


def plan_with(slide_count, sections):
    return PLAN.model_copy(update={"slide_count": slide_count, "sections": [
        PLAN.sections[0].model_copy(update={"title": f"S{i}", "question_ids": [f"Q{i}"]}) for i in range(1, sections + 1)]})


def facts_per_question(*counts):
    return [Fact(id=f"F{q}{n}", question_id=f"Q{q}", source_id="S1", claim="c", quote="q")
            for q, count in enumerate(counts, start=1) for n in range(count)]


def test_dividers_only_when_there_is_room():
    assert not uses_dividers(plan_with(16, 4))     # 16 - 3 - 4 dividers = 9 content slides: too few for 4 sections
    assert uses_dividers(plan_with(20, 4))         # 13 content slides: room for 3 per section


def test_slides_follow_the_facts():
    # 11 slides - 3 fixed = 8 left, with no room for dividers: 8 content slides,
    # half shared equally, half by facts (30 : 10 : 5) -> 4.0, 2.2, 1.8 -> rounded, at least 2
    budget = slide_budget(plan_with(11, 3), facts_per_question(30, 10, 5))
    assert budget == [(3, 4), (1, 2), (1, 2)]


def test_every_section_gets_at_least_one_slide():
    assert all(low >= 1 and high >= 1 for low, high in slide_budget(plan_with(5, 4), facts_per_question(0, 0, 0, 9)))


# ---------------------------------------------------------------- closing

from pptagent.slides import Bullet, Slide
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


def test_a_slide_is_rewritten_from_the_checkers_reasons():
    from pptagent.slides import Deck
    from pptagent.writer import rewrite_slide
    deck = Deck(title="T", audience="A", citation_style="APA", slides=[Slide(kind="title", title="T")])
    wrong = Slide(**points("Heat drives decay"))
    llm = FakeLLM(points("Moisture drives decay"))
    fixed = rewrite_slide(llm, deck, wrong, ["Heat drives decay: heat is not mentioned"], FACTS)
    assert fixed.title == "Moisture drives decay"
    assert "heat is not mentioned" in llm.prompts[0] and 'the source: "Weight fell by 5% in 2019."' in llm.prompts[0]
    assert rewrite_slide(FakeLLM("not json"), deck, wrong, ["x"], FACTS) is None


# ---------------------------------------------------------------- the whole deck

from pptagent.writer import WriterError, fit_words, load_research, save_deck, write_deck


def test_write_deck_assembles_title_agenda_sections_and_takeaways(no_visuals):
    two_sections = PLAN.model_copy(update={"slide_count": 6})
    llm = FakeLLM(outline(("key_numbers", ["F2", "F1"])), numbers("17.8%"),
                  outline(("bullets", ["F3"])), points("Other finding", "F3"), closing_answer("F2"))
    deck = write_deck(llm, two_sections, FACTS, SOURCES, log=lambda m: None)
    assert [s.kind for s in deck.slides] == ["title", "agenda", "key_numbers", "bullets", "takeaways"]
    assert deck.slides[0].subtitle == "What the evidence shows" and deck.citation_style == "APA"
    assert [b.text for b in deck.slides[1].bullets] == ["Effect", "Other"]


def test_a_skipped_section_is_left_off_the_agenda(no_visuals):
    llm = FakeLLM(outline(("bullets", ["F1"])), "x", "x", "x",          # section 1: its only slide never works
                  outline(("bullets", ["F3"])), points("Other finding", "F3"), closing_answer())
    deck = write_deck(llm, PLAN, FACTS, SOURCES, log=lambda m: None)
    assert [s.kind for s in deck.slides] == ["title", "bullets", "takeaways"]   # one section: no agenda


def test_nothing_written_is_an_error(no_visuals):
    empty = PLAN.model_copy(update={"sections": [PLAN.sections[0].model_copy(update={"question_ids": ["Q4"]}),
                                                 PLAN.sections[1].model_copy(update={"question_ids": ["Q4"]})]})
    with pytest.raises(WriterError):
        write_deck(FakeLLM(), empty, FACTS, SOURCES, log=lambda m: None)


def test_later_sections_are_told_what_was_already_said(no_visuals):
    llm = FakeLLM(outline(("key_numbers", ["F2", "F1"])), numbers("17.8%"),
                  outline(("bullets", ["F3"])), points("Other finding", "F3"), closing_answer())
    write_deck(llm, PLAN.model_copy(update={"slide_count": 5}), FACTS, SOURCES, log=lambda m: None)
    assert "do not repeat" not in llm.prompts[0]                                  # first section: nothing yet
    assert "do not repeat these findings" in llm.prompts[2] and "17.8%: weight loss [F2]" in llm.prompts[2]


def test_fit_words():
    assert fit_words("a b c", 5) == "a b c"
    assert fit_words("one two three four", 2) == "one two…"


def test_load_research_drops_non_facts_and_save_deck_round_trips(tmp_path, no_visuals):
    small = PLAN.model_copy(update={"slide_count": 5})
    (tmp_path / "plan.json").write_text(small.model_dump_json())
    junk = Fact(id="F9", question_id="Q1", source_id="S2", claim="The text does not provide costs.", quote="q")
    (tmp_path / "evidence.json").write_text(json.dumps([f.model_dump() for f in [*FACTS.values(), junk]]))
    (tmp_path / "sources.json").write_text(json.dumps([s.model_dump() for s in SOURCES.values()]))
    plan, facts, sources = load_research(tmp_path)
    assert sorted(facts) == ["F1", "F2", "F3"] and sorted(sources) == ["S1", "S2"]
    llm = FakeLLM(outline(("key_numbers", ["F2", "F1"])), numbers("17.8%"),
                  outline(("bullets", ["F3"])), points("X", "F3"), closing_answer())
    deck = write_deck(llm, plan, facts, sources, log=lambda m: None)
    from pptagent.slides import Deck
    assert Deck.model_validate_json(save_deck(deck, tmp_path).read_text()) == deck


def test_suggested_visuals():
    from pptagent.writer import suggest_visual
    process = PLAN.sections[0].model_copy(update={"title": "How trials were implemented"})
    plain = PLAN.sections[0].model_copy(update={"title": "Context", "purpose": "set the scene"})
    figures = [Fact(id=f"F{i}", question_id="Q1", source_id="S1", claim=f"Revenue rose {i}%", quote="q") for i in range(3)]
    assert suggest_visual(plain, figures, []) == "image"                   # the first section sets the scene
    assert suggest_visual(process, [], ["image"]) == "diagram"             # then one diagram for how it works
    assert suggest_visual(plain, [], ["image"], explains=True) == "diagram"
    assert suggest_visual(process, figures, ["image", "diagram"]) == "image"     # photos every other section
    assert suggest_visual(plain, figures, ["image", "diagram", "image"]) == "chart"
    assert suggest_visual(plain, figures, ["image", "diagram", "image", "chart"]) == "image"
    four = ["image", "diagram", "image", "chart", "image", "key_numbers", "image", "chart"]
    assert suggest_visual(plain, figures, four) == "key_numbers"            # 4 photos are enough; no 2 charts in a row
    assert suggest_visual(plain, [], four + ["key_numbers"]) == ""


def test_a_repeated_empty_key_does_not_wipe_the_answer():
    from pptagent.writer import read_json
    assert read_json('{"slides": [1, 2], "slides": []}') == {"slides": [1, 2]}
    assert read_json('{"a": "", "a": "x"}') == {"a": "x"}


def test_one_finding_said_twice_is_kept_once_but_different_results_stay():
    from pptagent.writer import without_near_repeats
    fact = lambda i, claim: Fact(id=f"F{i}", question_id="Q1", source_id="S1", claim=claim, quote="q")
    a = fact(1, "AI models underpredict record-breaking event intensity.")
    b = fact(2, "AI models underpredict record intensity across regions and lead times.")
    c = fact(3, "UniVLA achieves 95.5% average success on LIBERO.")
    d = fact(4, "pi0-FAST achieves 85.5% average success on LIBERO.")
    assert [f.id for f in without_near_repeats([a, b, c, d])] == ["F1", "F3", "F4"]
    assert without_near_repeats([b], already=[a]) == []


def test_one_source_cannot_fill_a_section():
    from pptagent.writer import MAX_FACTS_PER_SOURCE
    many = {f"F{i}": Fact(id=f"F{i}", question_id="Q1", source_id="S2", claim=f"finding number {i} about topic {i}",
                          quote="q") for i in range(10, 20)}
    shown = section_facts(PLAN.sections[0], list(many.values()) + [FACTS["F1"]], SOURCES)
    assert sum(f.source_id == "S2" for f in shown) == MAX_FACTS_PER_SOURCE and FACTS["F1"] in shown


def test_points_that_repeat_earlier_ones_are_dropped():
    from pptagent.writer import without_repeated_points
    earlier = [Slide(kind="bullets", title="A", bullets=[{"text": "Frontier models score 57% on WorldPrediction-WM", "fact_ids": ["F1"]},
                                                        {"text": "Dreamer learns latent dynamics with an RSSM", "fact_ids": ["F1"]}])]
    slide = Slide(kind="bullets", title="B", bullets=[
        {"text": "Frontier models barely score 57% on WorldPrediction-WM tasks", "fact_ids": ["F2"]},   # repeat
        {"text": "Video world models lack physical consistency", "fact_ids": ["F2"]},
        {"text": "Synthetic video data can cover long-tailed cases", "fact_ids": ["F2"]},
        {"text": "Synthetic video data can cover rare long-tailed cases", "fact_ids": ["F2"]}])           # repeat on the slide
    kept = without_repeated_points(slide, earlier, log=lambda m: None)
    assert [b.text[:20] for b in kept.bullets] == ["Video world models l", "Synthetic video data"]
    only_repeats = Slide(kind="bullets", title="C", bullets=earlier[0].bullets)
    assert without_repeated_points(only_repeats, earlier, log=lambda m: None) is None


def test_a_planned_diagram_is_not_quietly_replaced_by_points():
    diagram = {"kind": "diagram", "title": "How it works", "notes": NOTES, "diagram": {"type": "steps", "nodes": [
        {"label": "Encode", "fact_ids": ["F1"]}, {"label": "Predict"}, {"label": "Plan"}]}}
    llm = FakeLLM(outline(("diagram", ["F1"])), points("Just points"), diagram)
    slides = write(llm, high=1)
    assert [s.kind for s in slides] == ["diagram"] and "this must be a diagram slide" in llm.prompts[2]


# ---------------------------------------------------------------- a section the expert planned

BACKGROUND = {
    "B1": Fact(id="B1", question_id="background:1", claim="A world model predicts the next latent state.",
               quote="A world model predicts the next latent state."),
    "B2": Fact(id="B2", question_id="background:1", claim="It is trained on imagined rollouts.",
               quote="It is trained on imagined rollouts."),
}


def test_the_expert_plan_sets_order_titles_and_ids():
    facts = FACTS | BACKGROUND
    expert = [("What a world model is", ["B1"]), ("How it trains", ["B2"])]
    # the writer swaps the titles and adds a fact from another section and a made-up id: all ignored
    llm = FakeLLM({"slides": [{"kind": "bullets", "idea": "x", "fact_ids": ["F2", "F99"]},
                              {"kind": "bullets", "idea": "y", "fact_ids": ["F2", "F3"]}]},
                  points("Model title one", "B1"),
                  {"kind": "bullets", "title": "Model title two", "notes": NOTES, "bullets": [
                      {"text": text, "fact_ids": ["B2"]}
                      for text in ("Imagined rollouts replace real steps", "Critic estimates returns",
                                   "Actor follows value gradients", "Replay buffer stores episodes")]})
    slides = write_section(llm, PLAN, PLAN.sections[0], facts, SOURCES, 1, 2, log=lambda m: None,
                           background=list(BACKGROUND.values()), expert=expert)
    assert [s.title for s in slides] == ["What a world model is", "How it trains"]   # the expert's titles
    assert "Keep every slide, in this order" in llm.prompts[0]
    assert "B1: A world model predicts the next latent state." in llm.prompts[0]


def test_without_a_layout_answer_the_expert_slides_become_points():
    from pptagent.writer import SectionContext, plan_expert_section
    llm = FakeLLM("not json")
    context = SectionContext(PLAN, PLAN.sections[0], list(BACKGROUND.values()), SOURCES)
    planned = plan_expert_section(llm, context, [("What it is", ["B1"]), ("How it trains", ["B2"])],
                                  FACTS | BACKGROUND, log=lambda m: None)
    assert [(p.kind, p.title, p.fact_ids) for p in planned] == [("bullets", "What it is", ["B1"]),
                                                                  ("bullets", "How it trains", ["B2"])]


def test_agenda_follows_the_slides_left_after_the_fact_check():
    from pptagent.slides import Deck
    from pptagent.writer import refresh_agenda
    agenda = Slide(kind="agenda", title="Agenda", bullets=[
        Bullet(text="Core idea", fact_ids=[], section=1), Bullet(text="Training", fact_ids=[], section=2),
        Bullet(text="Open problems", fact_ids=[], section=3)])
    slides = [Slide(kind="title", title="T"), agenda,
              Slide(kind="section", title="Core idea", section=1), points_slide("What it is", 1),
              Slide(kind="section", title="Training", section=2),          # its slide was removed
              Slide(kind="section", title="Open problems", section=3), points_slide("Drift", 3)]
    deck = refresh_agenda(Deck(title="T", audience="A", citation_style="APA", slides=slides))
    assert [s.title for s in deck.slides] == ["T", "Agenda", "Core idea", "What it is", "Open problems", "Drift"]
    assert [(b.text, b.detail) for b in deck.slides[1].bullets] == [("Core idea", "What it is"),
                                                                     ("Open problems", "Drift")]


def test_expert_topic_titles_are_only_rewritten_when_false():
    from pptagent.factcheck import Claim, Finding, apply_fixes
    slide = points_slide("Why Paris Made Carbon Pricing Mandatory", 1).model_copy(update={"topic_title": True})
    title = Claim(slide.title, ["F1"], "title")
    partly = [Finding(3, title, "partly", "a bit broad")]
    assert apply_fixes(None, slide, partly, FACTS, log=lambda m: None).title == slide.title   # kept

    class Titler:
        def structured(self, role, prompt, cls, **kw):
            assert "names what the slide teaches" in prompt
            return cls(title="How Paris Links to Carbon Pricing")
    false = [Finding(3, title, "unsupported", "Paris does not mandate carbon pricing")]
    assert apply_fixes(Titler(), slide, false, FACTS, log=lambda m: None).title == "How Paris Links to Carbon Pricing"


def points_slide(title, section):
    return Slide(kind="bullets", title=title, section=section, bullets=[
        {"text": "first point", "fact_ids": ["F1"]}, {"text": "second idea", "fact_ids": ["F2"]}])


def test_layouts_vary_and_diagrams_are_few():
    from pptagent.writer import PlannedSlide, varied_layouts
    planned = [PlannedSlide(kind=kind, idea=str(n), fact_ids=["B1"]) for n, kind in
               enumerate(["diagram", "diagram", "table", "diagram", "bullets", "diagram"])]
    kinds = [p.kind for p in varied_layouts(planned, ["bullets"], log=lambda m: None)]
    assert kinds == ["diagram", "bullets", "table", "diagram", "bullets", "bullets"]   # max 2 diagrams, none twice in a row


def test_a_number_already_shown_is_not_shown_again():
    from pptagent.writer import without_repeated_points
    first = Slide(kind="key_numbers", title="Real-world protection", numbers=[
        {"value": "48.3%", "label": "hospitalisation protection, adults 65+", "fact_id": "F2"},
        {"value": "45.9%", "label": "hospitalisation protection, adults 75+", "fact_id": "F1"}])
    again = Slide(kind="key_numbers", title="Reviews", numbers=[
        {"value": "59.3%", "label": "hospitalisation protection, adults 65+", "fact_id": "F3"},
        {"value": "48.3%", "label": "hospitalisation protection, adults 65+", "fact_id": "F2"}])
    assert without_repeated_points(again, [first], log=lambda m: None) is None   # only one new number left


def test_agenda_detail_skips_a_title_that_repeats_the_heading():
    from pptagent.writer import agenda_detail
    heading = "Global Coverage, Price Signals, and the New Border Toll"
    titles = ["Global Coverage, Price Signals, and Border Toll", "Hedging Volumes and Voluntary-Market Demand"]
    assert agenda_detail(titles, heading) == "Hedging Volumes and Voluntary-Market Demand"


def test_rewritten_topic_titles_use_title_case():
    from pptagent.factcheck import title_case
    assert title_case("Carbon pricing: from nonbinding pledges to hard price signals") == \
        "Carbon Pricing: From Nonbinding Pledges to Hard Price Signals"
    assert title_case("how DreamerV3 uses symlog for CO2 data") == "How DreamerV3 Uses Symlog for CO2 Data"


def test_points_said_twice_on_one_slide_are_cleaned_after_the_check():
    from pptagent.slides import Deck
    from pptagent.writer import without_repeats_on_slides
    slide = Slide(kind="bullets", title="Renal dosing", bullets=[
        {"text": "SGLT2 inhibitors stop below eGFR cut-offs; most GLP-1 RAs need no renal dose adjustment", "fact_ids": ["F1"]},
        {"text": "Most GLP-1 RAs require no renal dose adjustment regardless of kidney function", "fact_ids": ["F2"]},
        {"text": "Tirzepatide dosing does not change in hepatic impairment", "fact_ids": ["F3"]}])
    deck = Deck(title="T", audience="A", citation_style="APA", slides=[Slide(kind="title", title="T"), slide])
    assert len(without_repeats_on_slides(deck).slides[1].bullets) == 2
