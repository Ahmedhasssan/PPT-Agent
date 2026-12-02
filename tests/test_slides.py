import pytest

from pptagent.facts import Fact
from pptagent.slides import (Bullet, Deck, KeyNumber, Slide, check_citations, cited_fact_ids, fact_ids_on,
                             numbers_in, numbers_match)


def point(text="A point", *fact_ids):
    return {"text": text, "fact_ids": list(fact_ids)}


TITLE = {"kind": "title", "title": "GLP-1 drugs", "subtitle": "Benefits and risks"}
BULLETS = {"kind": "bullets", "title": "Weight loss", "bullets": [point("Semaglutide about 12%", "F2", "F1"),
                                                                  point("Tirzepatide about 18%", "F1")]}
NUMBERS = {"kind": "key_numbers", "title": "In numbers",
           "numbers": [{"value": "18%", "label": "weight loss, tirzepatide", "fact_id": "F3"},
                       {"value": "0.80", "label": "hazard ratio for heart events", "fact_id": "F4"}]}


def deck(*slides):
    return Deck(title="T", audience="A", citation_style="IEEE", slides=[TITLE, *slides])


def reject(model, **data):
    with pytest.raises(ValueError):
        model(**data)


# ---------------------------------------------------------------- length and shape rules

def test_long_parts_are_rejected():
    reject(Bullet, text=" ".join(["word"] * 23), fact_ids=["F1"])
    reject(KeyNumber, value="18%", label=" ".join(["word"] * 11), fact_id="F1")
    reject(Slide, kind="section", title=" ".join(["word"] * 13))


def test_a_key_number_must_be_a_short_number():
    reject(KeyNumber, value="Significant", label="effect", fact_id="F1")
    reject(KeyNumber, value="1,234,567,890 people", label="x", fact_id="F1")
    assert KeyNumber(value=" 2.2 TW ", label="solar capacity", fact_id="F1").value == "2.2 TW"


@pytest.mark.parametrize("slide", [
    {"kind": "bullets", "title": "Too few", "bullets": [point("only one", "F1")]},
    {"kind": "takeaways", "title": "Too many", "bullets": [point()] * 7},
    {"kind": "key_numbers", "title": "None"},
    {"kind": "comparison", "title": "One column", "columns": [{"heading": "A", "bullets": [point("a", "F1")] * 2}]},
    {"kind": "chart", "title": "Unknown kind"},
])
def test_each_kind_needs_its_parts(slide):
    reject(Slide, **slide)


def test_fact_slides_need_citations_but_agenda_does_not():
    reject(Slide, kind="bullets", title="X", bullets=[point("cited", "F1"), point("not cited")])
    reject(Slide, kind="comparison", title="X", columns=[{"heading": "A", "bullets": [point("a", "F1")] * 2},
                                                         {"heading": "B", "bullets": [point("b")] * 2}])
    Slide(kind="agenda", title="Agenda", bullets=[point("Part one"), point("Part two")])


def test_deck_starts_with_exactly_one_title_slide():
    deck(BULLETS)
    reject(Deck, title="T", audience="A", citation_style="IEEE", slides=[BULLETS, TITLE])
    reject(Deck, title="T", audience="A", citation_style="IEEE", slides=[TITLE, TITLE])
    reject(Deck, title="T", audience="A", citation_style="Vancouver", slides=[TITLE])


# ---------------------------------------------------------------- citations

def test_fact_ids_are_listed_once_in_order_of_first_use():
    assert fact_ids_on(Slide(**BULLETS)) == ["F2", "F1"]
    assert cited_fact_ids(deck(BULLETS, NUMBERS)) == ["F2", "F1", "F3", "F4"]


def fact(fact_id, quote):
    return Fact(id=fact_id, question_id="Q1", source_id="S1", claim="c", quote=quote)


FACTS = {
    "F1": fact("F1", "Tirzepatide lowered weight by about 18%."),
    "F2": fact("F2", "Semaglutide lowered weight by about 12%."),
    "F3": fact("F3", "Mean weight loss was 18.0% at 72 weeks."),
    "F4": fact("F4", "hazard ratio, 0.80; 95% CI, 0.72 to 0.90"),
}


def test_good_citations_pass():
    assert check_citations(deck(BULLETS, NUMBERS), FACTS) == []


def test_unknown_fact_ids_are_reported():
    problems = check_citations(deck(BULLETS, NUMBERS), {k: v for k, v in FACTS.items() if k != "F2"})
    assert len(problems) == 1 and "F2, which does not exist" in problems[0]


def test_a_number_not_in_its_quote_is_reported():
    changed = {**NUMBERS, "numbers": [{"value": "21%", "label": "weight loss", "fact_id": "F1"},
                                      NUMBERS["numbers"][1]]}
    problems = check_citations(deck(changed), FACTS)
    assert len(problems) == 1 and "'21%' does not appear" in problems[0] and "18%" in problems[0]


@pytest.mark.parametrize("value, quote, ok", [
    ("18%", "lost 18% of body weight.", True),
    ("1,200", "about 1200 people", True),
    ("1 in 8", "one in 8 adults", True),         # number words count ("one" = 1)
    ("1 in 8", "one in 9 adults", False),        # but every number must be there
    ("18%", "lost 17.8% of body weight", False),  # rounding is not allowed
    ("18%", "mean loss was 18.0% at 72 weeks", True),  # the same number, written differently
    ("18%", "at week 18, weight fell 12%", True),  # the digits are present (the writer must still pick sensibly)
])
def test_numbers_match(value, quote, ok):
    assert numbers_match(value, quote) is ok


def test_numbers_in():
    assert numbers_in("$1,200.5 million, up 18%. Done.") == ["1200.5", "18"]


@pytest.mark.parametrize("text", ["Lower risk (F168) of heart failure", "Fact IDs F2 and F7 show a 12% fall",
                                  "See fact id F3 for the trial design"])
def test_fact_ids_may_not_be_written_into_the_text(text):   # mid-sentence; ids at the end are moved instead
    reject(Bullet, text=text, fact_ids=["F1"])


def test_an_f1_score_is_not_a_fact_id():
    assert Bullet(text="The model reached an F1 score of 0.91", fact_ids=["F1"])


@pytest.mark.parametrize("raw, tidy", [("approximately 30%", "~30%"), ("About 1 in 8", "~1 in 8"),
                                       ("around $4 bn", "~$4 bn"), ("nearly 30%", "nearly 30%")])
def test_approximate_numbers_are_tidied(raw, tidy):
    assert KeyNumber(value=raw, label="x", fact_id="F1").value == tidy


# ---------------------------------------------------------------- fact ids at the end of a point are moved

@pytest.mark.parametrize("written, text, ids", [   # what flint wrote in the GLP-1 decks
    ("US GLP-1 spending rose from $13.7B to $71.7B from 2018 to 2023, a >500% increase (F51).",
     "US GLP-1 spending rose from $13.7B to $71.7B from 2018 to 2023, a >500% increase", ["F51"]),
    ("GLP-1 RA costs can exceed $1000 per month through traditional pharmacies (F174).",
     "GLP-1 RA costs can exceed $1000 per month through traditional pharmacies", ["F174"]),
    ("High list prices and insurance gaps limit equitable distribution of GLP-1s. F162",
     "High list prices and insurance gaps limit equitable distribution of GLP-1s", ["F162"]),
    ("Lower risk of heart failure and renal failure. Fact IDs: F168",
     "Lower risk of heart failure and renal failure", ["F168"]),
    ("Nausea was the most common side effect [F2, F7]", "Nausea was the most common side effect", ["F2", "F7"]),
])
def test_trailing_fact_ids_are_moved_into_fact_ids(written, text, ids):
    bullet = Bullet(text=written, fact_ids=[])
    assert bullet.text == text and bullet.fact_ids == ids


def test_moved_ids_are_added_once():
    assert Bullet(text="Point (F2, F7)", fact_ids=["F7"]).fact_ids == ["F7", "F2"]


def test_fact_ids_in_the_middle_are_still_rejected():
    reject(Bullet, text="Weight fell (F2) in men but not in women", fact_ids=["F2"])



# ---------------------------------------------------------------- charts

def chart_slide(chart_type="column", **point_extra):
    return {"kind": "chart", "title": "Weight loss by drug", "chart": {"type": chart_type, "unit": "%", "points": [
        {"label": "Semaglutide", "value": 12, "fact_id": "F2", **point_extra},
        {"label": "Tirzepatide", "value": 18, "fact_id": "F1", **point_extra}]}}


def test_a_chart_slide_needs_a_chart_with_2_to_8_points():
    Slide(**chart_slide())
    reject(Slide, kind="chart", title="No chart")
    one_point = chart_slide(); one_point["chart"]["points"] = one_point["chart"]["points"][:1]
    reject(Slide, **one_point)


def test_range_charts_need_both_ends():
    reject(Slide, **chart_slide("range"))
    Slide(**chart_slide("range", low=10, high=20))


def test_chart_fact_ids_are_cited():
    assert fact_ids_on(Slide(**chart_slide())) == ["F2", "F1"]


def test_chart_values_must_appear_in_their_quotes():
    assert check_citations(deck(chart_slide()), FACTS) == []
    wrong = chart_slide(); wrong["chart"]["points"][1]["value"] = 21
    problems = check_citations(deck(wrong), FACTS)
    assert len(problems) == 1 and "chart value 21 for 'Tirzepatide'" in problems[0]


def test_number_text_never_uses_scientific_notation():
    from pptagent.slides import number_text
    assert [number_text(n) for n in (71.7, 12.0, 71700000000.0, 0.8)] == ["71.7", "12", "71700000000", "0.8"]



# ---------------------------------------------------------------- diagrams and images

def diagram_slide(nodes=3):
    return {"kind": "diagram", "title": "How a trial runs", "diagram": {"type": "steps", "nodes": [
        {"label": f"Step {i}", "fact_ids": ["F1"] if i == 1 else []} for i in range(1, nodes + 1)]}}


def test_diagram_slides_need_3_to_7_boxes():
    Slide(**diagram_slide(3))
    reject(Slide, **diagram_slide(2))
    reject(Slide, **diagram_slide(8))
    reject(Slide, kind="diagram", title="No diagram")


def test_diagram_text_is_short_and_cited_boxes_count():
    long = diagram_slide(); long["diagram"]["nodes"][0]["label"] = "one two three four five six seven"
    reject(Slide, **long)
    assert fact_ids_on(Slide(**diagram_slide())) == ["F1"]


def test_image_slides_need_a_request_and_cited_points():
    image = {"query": "insulin pen injection", "caption": "A weekly GLP-1 pen"}
    Slide(kind="image", title="How it is taken", image=image)
    Slide(kind="image", title="How it is taken", image=image, bullets=[point("Weekly injection", "F1")])
    reject(Slide, kind="image", title="No image")
    reject(Slide, kind="image", title="Uncited", image=image, bullets=[point("No source")])
    reject(Slide, kind="image", title="Long caption", image={"query": "pen", "caption": " ".join(["w"] * 16)})



def test_number_words_count_as_numbers():
    assert numbers_match("17", "Seventeen states include anti-obesity medications")
    assert numbers_match("9", "nine states") and not numbers_match("8", "nine states")


def test_citations_written_into_a_point_are_removed():
    from pptagent.slides import Bullet
    bullet = Bullet(text="AI implementation costs squeeze stretched budgets (Zainuddin, 2024).", fact_ids=["F1"])
    assert bullet.text == "AI implementation costs squeeze stretched budgets."
    assert Bullet(text="Gains (Doe et al., 2025; Roe & Li 2023) held", fact_ids=["F1"]).text == "Gains held"
    assert Bullet(text="Efficiency rose (to 26.1%) in 2024", fact_ids=["F1"]).text == "Efficiency rose (to 26.1%) in 2024"


def test_ids_cited_in_words_are_removed():
    from pptagent.slides import Bullet
    assert Bullet(text="Root leads to TLD, per B2 and B3", fact_ids=["B2"]).text == "Root leads to TLD"
    assert Bullet(text="Each segment fits the path MTU, per.", fact_ids=["F1"]).text == "Each segment fits the path MTU."
    assert Bullet(text="Rates rose 3 per cent", fact_ids=["F1"]).text == "Rates rose 3 per cent"
