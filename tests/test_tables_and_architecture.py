"""Table slides and architecture diagrams (for technical decks)."""
import pytest
from pptx import Presentation

from pptagent.builder import build_deck
from pptagent.diagrams import arrows
from pptagent.factcheck import claims_on, fact_check
from pptagent.facts import Fact
from pptagent.slides import Deck, Diagram, Slide, check_citations
from pptagent.sources import Source

FACTS = {
    "F1": Fact(id="F1", question_id="Q1", source_id="S1", claim="c", quote="OpenVLA has 7B parameters and reaches 76.5% on LIBERO."),
    "F2": Fact(id="F2", question_id="Q1", source_id="S1", claim="c", quote="pi0 uses a 3B backbone and reaches 94.2% on LIBERO."),
}
SOURCES = {"S1": Source(id="S1", url="https://a.org", title="VLA survey", authors=["A. Author"], published="2025",
                        container="J", kind="article", tier=1)}


def table_slide(score="76.5%"):
    return Slide(kind="table", title="VLA models compared", table={
        "columns": ["Model", "Parameters", "LIBERO success"],
        "rows": [{"label": "OpenVLA", "cells": ["7B", score], "fact_ids": ["F1"]},
                 {"label": "pi0", "cells": ["3B", "94.2%"], "fact_ids": ["F2"]}]})


def test_a_row_must_fill_every_column():
    with pytest.raises(ValueError, match="needs 2"):
        Slide(kind="table", title="T", table={"columns": ["Model", "Parameters", "Score"],
                                             "rows": [{"label": "A", "cells": ["7B"], "fact_ids": ["F1"]}] * 2})


def test_table_numbers_must_come_from_the_rows_facts():
    deck = Deck(title="T", audience="A", citation_style="IEEE", slides=[Slide(kind="title", title="T"), table_slide()])
    assert check_citations(deck, FACTS) == []
    wrong = deck.model_copy(update={"slides": [deck.slides[0], table_slide("80%")]})
    assert "table value '80%'" in check_citations(wrong, FACTS)[0]


def test_a_table_is_built_as_a_real_powerpoint_table(tmp_path):
    deck = Deck(title="T", audience="A", citation_style="IEEE", slides=[Slide(kind="title", title="T"), table_slide()])
    slides = Presentation(build_deck(deck, FACTS, SOURCES, tmp_path / "deck.pptx")).slides
    table = [shape for shape in slides[1].shapes if shape.has_table][0].table
    assert [table.cell(0, c).text for c in range(3)] == ["Model", "Parameters", "LIBERO success"]
    assert [table.cell(2, c).text for c in range(3)] == ["pi0", "3B", "94.2%"]


def test_architecture_arrows_follow_what_each_box_feeds():
    diagram = Diagram(type="architecture", nodes=[
        {"label": "Vision encoder", "feeds": ["Language model"]},
        {"label": "Text tokenizer", "feeds": ["language model"]},          # case does not matter
        {"label": "Language model", "feeds": ["Action head", "Nowhere"]},   # unknown labels are ignored
        {"label": "Action head"}])
    assert arrows(diagram) == [(0, 2), (1, 2), (2, 3)]
    steps = Diagram(type="steps", nodes=[{"label": "A"}, {"label": "B"}, {"label": "C"}])
    assert arrows(steps) == [(0, 1), (1, 2)]


def test_each_table_row_is_checked_and_an_unsupported_row_is_removed():
    slide = table_slide()
    assert [c.text for c in claims_on(slide) if c.part == "row"] == [
        "OpenVLA: Parameters = 7B; LIBERO success = 76.5%", "pi0: Parameters = 3B; LIBERO success = 94.2%"]

    class Checker:
        def structured(self, role, prompt, cls, **kw):
            if cls.__name__ == "NewTitle":
                return cls(title="New")
            verdicts = [{"claim": 1, "verdict": "supported", "reason": "r"},
                        {"claim": 2, "verdict": "supported", "reason": "r"},
                        {"claim": 3, "verdict": "unsupported", "reason": "r"}]
            return cls.model_validate({"verdicts": verdicts})
    three = slide.model_copy(update={"table": slide.table.model_copy(update={
        "rows": slide.table.rows + [slide.table.rows[0].model_copy(update={"label": "Copy"})]})})
    deck = Deck(title="T", audience="A", citation_style="IEEE", slides=[Slide(kind="title", title="T"), three])
    result = fact_check(Checker(), deck, FACTS, log=lambda m: None)
    assert [row.label for row in result.deck.slides[1].table.rows] == ["OpenVLA", "Copy"]


def test_empty_table_cells_ask_for_another_try():
    from pptagent.slides import Slide
    from pptagent.writer import thin_parts
    slide = Slide(kind="table", title="Families", notes=" ".join(["word"] * 60), table={
        "columns": ["System", "Dynamics", "Planning"],
        "rows": [{"label": "MuZero", "cells": ["-", "MCTS at inference"], "fact_ids": ["F1"]},
                 {"label": "DreamerV3", "cells": ["RSSM", "imagined rollouts"], "fact_ids": ["F2"]}]})
    problems = thin_parts(1, slide)
    assert any("MuZero" in p and "empty cells" in p for p in problems)
