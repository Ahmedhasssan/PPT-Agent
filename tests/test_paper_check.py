"""Background points are checked against the passages of the papers the research read."""
from pptagent.draft import DraftPoint, KnowledgeDraft
from pptagent.paper_check import best_passages, check_against_papers, judge_point, names_in
from pptagent.plan import DeckPlan
from pptagent.research import Library
from pptagent.sources import Source

DREAMER = Source(id="S1", url="https://arxiv.org/abs/2301.04104", title="Mastering Diverse Domains through World Models",
                 tier=2, text="DreamerV3 learns a world model from experience. "
                              "DreamerV3 transforms rewards and returns with the symlog function to handle "
                              "signals of different magnitudes. The actor and critic learn from imagined trajectories. "
                              "Free bits clip the KL loss below one nat.")
PLANET = Source(id="S2", url="https://arxiv.org/abs/1811.04551", title="Learning Latent Dynamics for Planning from Pixels",
                tier=2, text="PlaNet plans in latent space with the cross entropy method. "
                             "PlaNet uses a recurrent state space model with deterministic and stochastic components.")


class FakeJudge:
    """Answers each structured() call with the next prepared answer."""

    def __init__(self, *answers):
        self.answers = list(answers)

    def structured(self, role, prompt, cls, **kw):
        assert role == "lead"   # not the expert that wrote the draft
        return cls.model_validate(self.answers.pop(0))


def plan() -> DeckPlan:
    return DeckPlan.model_construct(topic="world models", title="World Models", audience="researchers",
                                    sections=[type("S", (), {"question_ids": ["Q1"]})()], questions=[])


def test_names_are_found():
    assert names_in("PlaNet and DreamerV3 use an RSSM, unlike GPT-4") == {"planet", "dreamerv3", "rssm", "gpt-4"}


def test_passages_about_the_point_come_first():
    passages = best_passages("DreamerV3 uses the symlog function to transform rewards and returns",
                             [PLANET, DREAMER])
    assert passages and passages[0].source is DREAMER
    assert "symlog" in passages[0].text


def test_a_quote_that_is_not_in_the_passage_proves_nothing():
    passages = best_passages("DreamerV3 uses the symlog function to transform rewards", [DREAMER])
    judge = FakeJudge({"verdict": "supported", "passage": 1, "quote": "DreamerV3 uses symlog everywhere it can."})
    assert judge_point(judge, "world models", "DreamerV3 uses symlog", passages)[0] == "not_found"


def test_points_are_confirmed_corrected_or_kept():
    library = Library(sources=[DREAMER, PLANET])
    draft = KnowledgeDraft(titles=[["How Dreamer trains"]], papers=[], points=[[DraftPoint(text=text, slide=0) for text in [
        "DreamerV2 introduced the symlog function to transform rewards and returns of different magnitudes.",
        "PlaNet plans in latent space with the cross entropy method over a recurrent state space model.",
        "World models matter for safety research in robotics and embodied agents everywhere.",
    ]]])
    judge = FakeJudge(
        {"verdict": "contradicted", "passage": 1, "correction": "DreamerV3 uses symlog to transform rewards and returns.",
         "quote": "DreamerV3 transforms rewards and returns with the symlog function to handle signals of different magnitudes."},
        {"verdict": "supported", "passage": 1, "quote": "PlaNet plans in latent space with the cross entropy method."},
        {"verdict": "not_found"},
    )
    result = check_against_papers(judge, plan(), draft, library, log=lambda line: None)
    assert (result.supported, result.corrected, result.not_found) == (1, 1, 1)
    claims = {fact.claim: fact.source_id for fact in library.facts}
    assert claims["DreamerV3 uses symlog to transform rewards and returns."] == "S1"
    assert claims["PlaNet plans in latent space with the cross entropy method over a recurrent state space model."] == "S2"
    texts = [p.text for p in draft.points[0]]
    assert texts[0] == "DreamerV3 uses symlog to transform rewards and returns."     # corrected, now sourced
    assert [p.fact_id for p in draft.points[0]] == ["F1", "F2", ""]                  # the last stays background
    assert all(fact.question_id == "Q1" for fact in library.facts)
