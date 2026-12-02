"""The knowledge draft: the model's own expert points, checked, then used beside the sources."""
from pptagent.builder import Citations, background_note
from pptagent.draft import (DraftPoint, KnowledgeDraft, background_facts, check_points, clean_points,
                            expert_slides, has_statistic, is_background)
from pptagent.facts import Fact
from pptagent.factcheck import evidence_for, Claim
from pptagent.research import same_title
from pptagent.slides import Deck, Slide
from pptagent.sources import Source
from pptagent.writer import fact_lines


class FakeChecker:
    """Answers structured() with one prepared answer."""

    def __init__(self, answer):
        self.answer = answer

    def structured(self, role, prompt, cls, **kw):
        return cls.model_validate(self.answer)


# ---------------------------------------------------------------- no statistics from memory

def test_statistics_are_found_but_years_and_names_are_not():
    assert has_statistic("DreamerV3 generalizes to 150 tasks")
    assert has_statistic("about 30% fewer samples")
    assert not has_statistic("Ha and Schmidhuber introduced World Models in 2018")
    assert not has_statistic("GPT-4, Llama 3 and Qwen 2.5 are language models")


def test_clean_points_drop_statistics_and_long_points():
    long_point = " ".join(["word"] * 40)
    kept = clean_points(["RSSM splits the state into a deterministic and a stochastic part.",
                         "It scores 92% on Atari.", long_point, "  "])
    assert kept == ["RSSM splits the state into a deterministic and a stochastic part."]


# ---------------------------------------------------------------- the checker reviews the draft

def points(*texts):
    return [DraftPoint(text=text, slide=0) for text in texts]


def test_wrong_points_are_corrected_or_dropped():
    draft = KnowledgeDraft(titles=[], points=[], papers=[])
    checker = FakeChecker({"verdicts": [
        {"point": 1, "verdict": "correct"},
        {"point": 2, "verdict": "wrong", "correction": "DreamerV3 was published in 2023."},
        {"point": 3, "verdict": "wrong", "correction": ""},
        {"point": 4, "verdict": "unsure"},
    ]})
    kept = check_points(checker, "world models", points("A", "DreamerV3 was published in 2021.", "C", "D"), draft)
    assert [p.text for p in kept] == ["A", "DreamerV3 was published in 2023.", "D"]
    assert draft.dropped == ["C"]
    assert len(draft.corrected) == 1


def test_points_stay_when_the_checker_gives_no_answer():
    class Broken:
        def structured(self, *args, **kw):
            from pptagent.llm import LLMError
            raise LLMError("no answer")
    kept = check_points(Broken(), "t", points("A", "B"), KnowledgeDraft(titles=[], points=[], papers=[]))
    assert [p.text for p in kept] == ["A", "B"]


# ---------------------------------------------------------------- background points as facts

def test_background_points_become_b_facts_per_section():
    draft = KnowledgeDraft(titles=[["One"], ["Two"]], papers=[], points=[
        [DraftPoint(text="a", slide=0), DraftPoint(text="b", slide=0, fact_id="F9")],   # b: confirmed by a source
        [DraftPoint(text="c", slide=0)]])
    facts = background_facts(draft)
    assert [f.id for f in facts] == ["B1", "B2"]
    assert [f.question_id for f in facts] == ["background:1", "background:2"]
    assert all(is_background(f) and f.source_id == "" for f in facts)
    assert [p.fact_id for p in draft.points[0]] == ["B1", "F9"]   # each point knows its id


def test_expert_slides_keep_order_titles_and_ids():
    draft = KnowledgeDraft(titles=[["What it is", "Dropped slide", "How it trains"]], papers=[], points=[[
        DraftPoint(text="a", slide=0, fact_id="B1"), DraftPoint(text="b", slide=0, fact_id="F9"),
        DraftPoint(text="c", slide=2, fact_id="B2")]])
    assert expert_slides(draft, 1) == [("What it is", ["B1", "F9"]), ("How it trains", ["B2"])]
    assert expert_slides(draft, 2) == [] and expert_slides(None, 1) == []


SOURCES = {"S1": Source(id="S1", url="https://doi.org/10.1/a", title="Dreamer paper", authors=["Dan Hafner"],
                        container="ICLR", published="2020", kind="article", tier=1)}
FACTS = {
    "F1": Fact(id="F1", question_id="Q1", source_id="S1", claim="Dreamer learns from imagined rollouts.",
               quote="Dreamer learns behaviors from imagined trajectories."),
    "B1": Fact(id="B1", question_id="background:1", claim="RSSM has a deterministic and a stochastic state.",
               quote="RSSM has a deterministic and a stochastic state."),
}


def test_writer_sees_background_lines():
    lines = fact_lines([FACTS["B1"], FACTS["F1"]], SOURCES).splitlines()
    assert lines[0] == "B1 | background | RSSM has a deterministic and a stochastic state."
    assert lines[1].startswith("F1 | 2020 | tier 1 |")


def test_checker_is_told_which_evidence_is_background():
    evidence = evidence_for([Claim("x", ["B1", "F1"], "bullet")], FACTS)
    assert evidence["B1"].startswith("(background knowledge)")
    assert evidence["F1"] == "Dreamer learns behaviors from imagined trajectories."


def test_background_points_get_no_citation_but_a_note():
    slide = Slide(kind="bullets", title="How Dreamer works", bullets=[
        {"text": "Two-part latent state", "fact_ids": ["B1"]},
        {"text": "Learns in imagination", "fact_ids": ["F1"]}])
    deck = Deck(title="T", audience="A", citation_style="IEEE", slides=[Slide(kind="title", title="T"), slide])
    citations = Citations(deck, FACTS, SOURCES)
    assert citations.in_text(["B1"]) == ""
    assert citations.in_text(["B1", "F1"]) == "[1]"
    assert len(citations.reference_list()) == 1
    note = background_note(slide, citations)
    assert "Two-part latent state" in note and "Learns in imagination" not in note


# ---------------------------------------------------------------- finding the papers the draft names

def test_same_title_ignores_case_and_punctuation_but_not_other_papers():
    assert same_title("World models", "World Models")
    assert same_title("Mastering Diverse Domains through World Models",
                      "Mastering diverse domains through world models.")
    assert not same_title("World Models for Weather Forecasting at Scale", "World Models")


def test_points_already_made_in_an_earlier_section_are_left_out():
    from pptagent.draft import without_repeats
    earlier = ["World models suffer from compounding rollout errors over long horizons."]
    points = ["World models suffer from compounding rollout errors over long imagined horizons.",
              "JEPA predicts in an embedding space instead of reconstructing pixels."]
    assert without_repeats(points, earlier) == points[1:]


def test_bracketed_background_ids_move_out_of_the_text():
    from pptagent.slides import Bullet
    bullet = Bullet(text="Dreamer backpropagates through a small GRU latent rollout [B11]", fact_ids=["B11"])
    assert bullet.text == "Dreamer backpropagates through a small GRU latent rollout"
    assert bullet.fact_ids == ["B11"]
    assert Bullet(text="Vitamin B12 matters [B3, F2]", fact_ids=[]).fact_ids == ["B3", "F2"]


def test_trailing_background_ids_move_out_but_vitamin_b12_stays():
    from pptagent.slides import Bullet
    bullet = Bullet(text="DreamerV3's RSSM models transitions in one latent space, B1", fact_ids=["B1"])
    assert bullet.text == "DreamerV3's RSSM models transitions in one latent space"
    assert Bullet(text="Some people lack vitamin B12", fact_ids=["F1"]).text == "Some people lack vitamin B12"


def test_a_point_that_only_recites_earlier_facts_is_a_repeat():
    from pptagent.slides import Slide
    from pptagent.writer import without_repeated_points
    earlier = [Slide(kind="bullets", title="One", bullets=[
        {"text": "RSSM couples transitions and action effects", "fact_ids": ["B1"]},
        {"text": "Imagined rollouts train the actor-critic", "fact_ids": ["B2"]}])]
    slide = Slide(kind="comparison", title="Two", columns=[
        {"heading": "DreamerV3", "bullets": [{"text": "Joint continuous latent objective for both", "fact_ids": ["B1"]},
                                             {"text": "Symlog rewards", "fact_ids": ["F3"]},
                                             {"text": "Free bits on the KL loss", "fact_ids": ["F4"]}]},
        {"heading": "IRIS", "bullets": [{"text": "Discrete tokens", "fact_ids": ["F5"]},
                                        {"text": "Transformer dynamics", "fact_ids": ["F6"]}]}])
    kept = without_repeated_points(slide, earlier, log=lambda line: None)
    assert [b.text for b in kept.columns[0].bullets] == ["Symlog rewards", "Free bits on the KL loss"]


def test_too_few_planned_slides_are_asked_for_again():
    from pptagent.draft import draft_section
    from pptagent.plan import DeckPlan

    class Expert:
        def __init__(self):
            self.answers = [
                {"slides": [{"title": "One", "points": ["Tokens become embeddings."]}]},
                {"slides": [{"title": t, "points": [f"{t} explains a separate idea."]} for t in ("One", "Two", "Three")]}]
            self.prompts = []

        def structured(self, role, prompt, cls, **kw):
            self.prompts.append(prompt)
            return cls.model_validate(self.answers.pop(0))

    plan = DeckPlan.model_construct(topic="LLM training", title="T", audience="engineers", depth="technical",
                                    questions=[])
    section = type("S", (), {"title": "Core", "purpose": "p", "question_ids": []})()
    expert = Expert()
    written = draft_section(expert, plan, section, 3, [], log=lambda m: None)
    assert [s.title for s in written.slides] == ["One", "Two", "Three"]
    assert "Plan exactly 3 slides" in expert.prompts[1]
