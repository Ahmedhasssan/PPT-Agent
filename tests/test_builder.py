import pytest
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

from pptagent.builder import build_deck, design_for, reference_layout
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
    boxes = [s for s in references.shapes if s.has_text_frame and s.text_frame.text and s != references.shapes.title]
    paragraphs = [p for box in boxes for p in box.text_frame.paragraphs]      # two columns, read left then right
    assert [p.text[:10] for p in paragraphs] == ["Adams, B.,", "Young, A. "]   # APA: alphabetical
    assert any(run.font.italic and run.text == "BMJ" for run in paragraphs[0].runs)


def test_no_author_name_is_written(tmp_path):
    path, pptx = build(tmp_path)
    assert pptx.core_properties.author == "" and pptx.core_properties.title == "GLP-1 drugs"
    with zipfile.ZipFile(path) as archive:
        assert b"python-pptx" not in archive.read("docProps/core.xml")


def test_references_fit_on_one_slide_unless_the_list_is_very_long():
    size, pages = reference_layout(["x" * 200] * 8, NEUTRAL)
    assert len(pages) == 1 and size == NEUTRAL.reference_size          # 8 long entries: one slide, full size
    size, pages = reference_layout(["x" * 200] * 16, NEUTRAL)
    assert len(pages) == 1 and size < NEUTRAL.reference_size           # 16: still one slide, smaller type
    size, pages = reference_layout(["x" * 200] * 60, NEUTRAL)
    assert len(pages) >= 2 and size == 9 and sum(map(len, pages)) == 60   # very long: more slides, in order


def test_points_slides_take_turns_with_designs():
    from pptagent.slides import Slide
    four = Slide(kind="bullets", title="T", bullets=[{"text": f"p{i}", "fact_ids": ["F1"]} for i in range(4)])
    two = Slide(kind="bullets", title="T", bullets=[{"text": f"p{i}", "fact_ids": ["F1"]} for i in range(2)])
    designs, previous = [], ""
    for _ in range(5):
        previous = design_for(four, previous)
        designs.append(previous)
    assert designs == ["list", "cards", "numbered", "highlight", "list"]
    assert design_for(two, "numbered") == "list"                       # a key message needs 3+ points
    agenda = Slide(kind="agenda", title="Agenda", bullets=[{"text": "a", "fact_ids": []}] * 2)
    assert design_for(agenda, "list") == "numbered"


def test_notes_master_is_listed_so_keynote_can_open_the_file(tmp_path):
    path, _ = build(tmp_path)
    with zipfile.ZipFile(path) as archive:
        presentation = archive.read("ppt/presentation.xml").decode()
    assert presentation.count("<p:notesMasterId ") == 1
    assert presentation.index("</p:sldMasterIdLst>") < presentation.index("<p:notesMasterIdLst>") < presentation.index("<p:sldIdLst>")



# ---------------------------------------------------------------- chart, diagram and image slides

from PIL import Image as PILImage

from pptagent.diagrams import D2


@pytest.mark.skipif(not D2.exists(), reason="D2 not installed (./install-tools.sh)")
def test_visual_slides_and_image_credits(tmp_path):
    (tmp_path / "images").mkdir()
    PILImage.new("RGB", (1600, 1000), "grey").save(tmp_path / "images" / "slide04.jpg")
    picture = {"file": "slide04.jpg", "title": "Office", "creator": "A. Photographer", "licence": "CC BY 4.0",
               "licence_url": "", "page_url": "https://commons.wikimedia.org/x", "library": "Wikimedia Commons"}
    point = {"text": "A cited point", "fact_ids": ["F1"]}
    deck = Deck(title="T", audience="A", citation_style="IEEE", slides=[
        {"kind": "title", "title": "T"},
        {"kind": "chart", "title": "Weight loss by drug", "chart": {"type": "column", "unit": "%", "points": [
            {"label": "A", "value": 12, "fact_id": "F2"}, {"label": "B", "value": 18, "fact_id": "F1"}]}},
        {"kind": "diagram", "title": "How trials ran", "diagram": {"type": "steps", "nodes": [
            {"label": "Recruit"}, {"label": "Cut hours", "fact_ids": ["F1"]}, {"label": "Measure"}]}},
        {"kind": "image", "title": "Where the work happens", "image": {"query": "office", "caption": "A shared office"},
         "picture": picture, "bullets": [point, point]},
    ])
    path = build_deck(deck, FACTS, SOURCES, tmp_path / "deck.pptx")
    slides = Presentation(path).slides
    assert [s.shapes.title.text for s in slides] == ["T", "Weight loss by drug", "How trials ran",
                                                     "Where the work happens", "References"]   # no credits slide
    assert any(shape.has_chart for shape in slides[1].shapes)
    alt_texts = [shape._element.xpath("./*[1]/p:cNvPr")[0].get("descr") for shape in slides[2].shapes
                 if shape.shape_type == 13]
    assert alt_texts == ["Steps diagram: Recruit; Cut hours; Measure"]
    assert "Photo: \u201cOffice\u201d by A. Photographer, CC BY 4.0, via Wikimedia Commons" in texts(slides[3])
    notes = slides[3].notes_slide.notes_text_frame.text                 # the credit and link are in the notes
    assert "Photo: \u201cOffice\u201d by A. Photographer, CC BY 4.0" in notes and "commons.wikimedia.org/x" in notes
    assert (tmp_path / "visuals" / "slide03-diagram.png").exists()



def test_ai_illustrations_are_labelled_on_the_slide(tmp_path):
    (tmp_path / "images").mkdir()
    PILImage.new("RGB", (1344, 768), "white").save(tmp_path / "images" / "slide02.png")
    picture = {"file": "slide02.png", "title": "office worker at a desk", "creator": "",
               "licence": "AI-generated illustration", "licence_url": "", "page_url": "",
               "library": "Z-Image-Turbo, generated locally", "ai_generated": True}
    deck = Deck(title="T", audience="A", citation_style="IEEE", slides=[
        {"kind": "title", "title": "T"},
        {"kind": "image", "title": "A new working week", "picture": picture,
         "image": {"query": "office worker at a desk", "caption": "Trials reorganised the week"}}])
    slides = Presentation(build_deck(deck, FACTS, SOURCES, tmp_path / "deck.pptx")).slides
    assert any(t.startswith("Illustration: AI-generated illustration") for t in texts(slides[1]))
    alt = [s._element.xpath("./*[1]/p:cNvPr")[0].get("descr") for s in slides[1].shapes if s.shape_type == 13]
    assert alt == ["AI-generated illustration: Trials reorganised the week"]
    assert [s.shapes.title.text for s in slides] == ["T", "A new working week"]   # nothing cited: no references


def test_wide_diagrams_go_above_their_points(tmp_path):
    from PIL import Image
    from pptagent.builder import is_wide
    Image.new("RGB", (900, 300)).save(tmp_path / "row.png")     # a row of steps
    Image.new("RGB", (500, 600)).save(tmp_path / "tall.png")    # an architecture drawn top to bottom
    assert is_wide(tmp_path / "row.png") and not is_wide(tmp_path / "tall.png")


def test_agenda_details_fit_on_one_line():
    from pptagent.builder import lines_needed, one_line
    detail = "Free Allocation, Auctions, and the Market-Stability Reserve · EU ETS Price Shifts Since 2021"
    short = one_line(detail, 14, 6.0)
    assert lines_needed(short, 14, 6.0) == 1 and short.startswith("Free Allocation")
