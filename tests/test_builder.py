from pptagent.builder import Citations
from pptagent.facts import Fact
from pptagent.slides import Deck
from pptagent.sources import Source

SOURCES = {
    "S1": Source(id="S1", url="https://doi.org/10.1/a", title="Zebra study", authors=["Ann Young"],
                 container="Lancet", published="2025", kind="article", accessed="2026-11-11"),
    "S2": Source(id="S2", url="https://doi.org/10.1/b", title="Apple study", authors=["Bo Adams", "Cy Li"],
                 container="BMJ", published="2026", kind="article", accessed="2026-11-11"),
}
FACTS = {
    "F1": Fact(id="F1", question_id="Q1", source_id="S1", claim="c", quote="q"),
    "F2": Fact(id="F2", question_id="Q1", source_id="S2", claim="c", quote="q"),
    "F3": Fact(id="F3", question_id="Q2", source_id="S1", claim="c", quote="q"),  # same paper as F1
}


def deck(style):
    return Deck(title="T", audience="A", citation_style=style, slides=[
        {"kind": "title", "title": "T"},
        {"kind": "bullets", "title": "One", "bullets": [{"text": "a", "fact_ids": ["F1"]},
                                                        {"text": "b", "fact_ids": ["F2", "F3"]}]},
    ])


def test_ieee_numbers_sources_not_facts():
    c = Citations(deck("IEEE"), FACTS, SOURCES)
    assert c.number == {"S1": 1, "S2": 2}
    assert c.in_text(["F3"]) == "[1]"             # F3 is from the same paper as F1
    assert c.in_text(["F2", "F1", "F3"]) == "[1], [2]"


def test_ieee_reference_list_is_numbered_in_order_of_first_use():
    refs = Citations(deck("IEEE"), FACTS, SOURCES).reference_list()
    assert refs[0].startswith('[1] A. Young, "Zebra study,"') and refs[1].startswith("[2] B. Adams and C. Li")


def test_apa_cites_authors_and_lists_alphabetically():
    c = Citations(deck("APA"), FACTS, SOURCES)
    assert c.in_text(["F1", "F2"]) == "(Young, 2025; Adams & Li, 2026)"
    refs = c.reference_list()
    assert refs[0].startswith("Adams, B., & Li, C. (2026)") and refs[1].startswith("Young, A. (2025)")


def test_harvard_joins_two_authors_with_and():
    assert Citations(deck("Harvard"), FACTS, SOURCES).in_text(["F2"]) == "(Adams and Li, 2026)"


# ---------------------------------------------------------------- a whole deck, built and re-opened

import zipfile

from pptx import Presentation

from pptagent.builder import build_deck, split_into_pages
from pptagent.theme import NEUTRAL


def full_deck(style="IEEE"):
    point = lambda text, *ids: {"text": text, "fact_ids": list(ids)}
    return Deck(title="GLP-1 drugs", subtitle="Benefits and risks", audience="clinicians", citation_style=style, slides=[
        {"kind": "title", "title": "GLP-1 drugs", "subtitle": "Benefits and risks"},
        {"kind": "agenda", "title": "Agenda", "bullets": [point("Benefits"), point("Risks")]},
        {"kind": "section", "title": "Benefits"},
        {"kind": "bullets", "title": "Weight loss", "notes": "Trial averages.",
         "bullets": [point("About 12% with semaglutide", "F2"), point("About 18% with tirzepatide", "F1")]},
        {"kind": "key_numbers", "title": "In numbers", "numbers": [
            {"value": "18%", "label": "weight loss", "fact_id": "F1"},
            {"value": "0.80", "label": "hazard ratio", "fact_id": "F3"}]},
        {"kind": "comparison", "title": "Benefits and risks", "columns": [
            {"heading": "Benefits", "bullets": [point("Weight loss", "F1"), point("Fewer heart events", "F3")]},
            {"heading": "Risks", "bullets": [point("Nausea", "F2"), point("Regain after stopping", "F2")]}]},
        {"kind": "takeaways", "title": "Takeaways", "bullets": [point("Effective"), point("Not risk-free")]},
    ])


def build(tmp_path, style="IEEE"):
    path = build_deck(full_deck(style), FACTS, SOURCES, tmp_path / "deck.pptx")
    return path, Presentation(path)


def test_every_slide_is_built_with_a_real_title(tmp_path):
    _, pptx = build(tmp_path)
    titles = [slide.shapes.title.text for slide in pptx.slides]
    assert titles == ["GLP-1 drugs", "Agenda", "Benefits", "Weight loss", "In numbers", "Benefits and risks",
                      "Takeaways", "References"]
    assert pptx.slide_width == 12192000   # exactly PowerPoint's "Widescreen" (16:9) width


def texts(slide):
    return [shape.text_frame.text for shape in slide.shapes if shape.has_text_frame and shape != slide.shapes.title]


def test_source_lines_and_notes_use_the_same_numbers(tmp_path):
    _, pptx = build(tmp_path)
    weight_loss = pptx.slides[3]
    assert "Sources: [1], [2]" in texts(weight_loss)   # F2 (S2) is cited first, but IEEE lists numbers in order
    notes = weight_loss.notes_slide.notes_text_frame.text
    assert notes.startswith("Trial averages.") and "[1] B. Adams and C. Li" in notes and "*" not in notes
    assert not any(t.startswith("Sources:") for t in texts(pptx.slides[1]))   # agenda: no citations
    assert not pptx.slides[0].has_notes_slide                                 # title slide: no empty notes


def test_references_slide_lists_cited_sources_with_italics(tmp_path):
    _, pptx = build(tmp_path, "APA")
    references = pptx.slides[-1]
    reference_box = [s for s in references.shapes
                     if s.has_text_frame and s.text_frame.text and s != references.shapes.title][0]
    paragraphs = reference_box.text_frame.paragraphs
    assert [p.text[:10] for p in paragraphs] == ["Adams, B.,", "Young, A. "]   # APA: alphabetical
    assert any(run.font.italic and run.text == "BMJ" for run in paragraphs[0].runs)


def test_no_author_name_is_written(tmp_path):
    path, pptx = build(tmp_path)
    assert pptx.core_properties.author == "" and pptx.core_properties.title == "GLP-1 drugs"
    with zipfile.ZipFile(path) as archive:
        assert b"python-pptx" not in archive.read("docProps/core.xml")


def test_long_reference_lists_are_split_over_slides():
    assert len(split_into_pages(["x" * 200] * 30, NEUTRAL)) >= 3
    assert split_into_pages(["one very long entry " * 50], NEUTRAL) == [["one very long entry " * 50]]
