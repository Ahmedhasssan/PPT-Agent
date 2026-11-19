import pytest

from pptagent.diagrams import D2, d2_source, render_diagram, use_font, wrap
from pptagent.slides import Diagram
from pptagent.theme import NEUTRAL


def diagram(kind="steps", *labels):
    return Diagram(type=kind, nodes=[{"label": label} for label in (labels or ("Plan", "Trial", "Measure"))])


def test_source_joins_boxes_in_order_in_theme_colours():
    source = d2_source(diagram(), NEUTRAL)
    assert 'n0: "Plan"' in source and "n0 -> n1" in source and "n1 -> n2" in source
    assert f'"#{NEUTRAL.accent}"' in source and "n2 -> n0" not in source


def test_a_cycle_goes_back_to_the_start():
    assert "n2 -> n0" in d2_source(diagram("cycle"), NEUTRAL)


def test_quotes_cannot_break_the_d2_text():
    source = d2_source(diagram("steps", 'Say "hi"', "B", "C"), NEUTRAL)
    assert "n0: \"Say 'hi'\"" in source


def test_long_labels_wrap_into_lines():
    assert wrap("Measure revenue sick days and burnout") == "Measure revenue\\nsick days and\\nburnout"


def test_every_font_is_pointed_at_the_deck_font():
    svg = '.a{font-family: "d2-1-font-bold";} .b{font-family: d2-1-font-regular}'
    assert use_font(svg, "Arial") == ".a{font-family: Arial;} .b{font-family: Arial}"


@pytest.mark.skipif(not D2.exists(), reason="D2 not installed (./install-tools.sh)")
def test_render_writes_a_png(tmp_path):
    path = render_diagram(diagram(), NEUTRAL, tmp_path / "d.png")
    assert path.read_bytes()[:4] == b"\x89PNG"
