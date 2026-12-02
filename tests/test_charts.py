import pytest
from pptx import Presentation
from pptx.util import Inches

from pptagent.charts import add_native_chart, nice_axis
from pptagent.slides import Chart
from pptagent.theme import NEUTRAL


@pytest.mark.parametrize("largest, top, step", [(18, 20, 5), (71.7, 80, 20), (0.8, 1, 0.2), (1200, 1500, 500), (4, 5, 1)])
def test_nice_axis(largest, top, step):
    assert nice_axis(largest) == pytest.approx((top, step))


def build(chart_type, values):
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    chart = Chart(type=chart_type, unit="%", points=[{"label": f"P{i}", "value": v, "fact_id": "F1"}
                                                      for i, v in enumerate(values)])
    return add_native_chart(slide, chart, NEUTRAL, left=0, top=0, width=10, height=5).chart


@pytest.mark.parametrize("chart_type", ["bar", "column", "line"])
def test_native_chart_is_one_series_without_legend(chart_type):
    chart = build(chart_type, [5, 12, 18])
    assert not chart.has_legend and len(list(chart.series)) == 1
    assert chart.value_axis.maximum_scale == 20 and chart.value_axis.minimum_scale == 0


def test_negative_values_keep_the_automatic_axis():
    assert build("column", [-9.4, 3]).value_axis.maximum_scale is None


def test_same_decimals():
    from pptagent.charts import same_decimals
    assert same_decimals(0.8, 0.72, 0.9) == ["0.80", "0.72", "0.90"]
    assert same_decimals(12, 10, 14) == ["12", "10", "14"]


def test_range_chart_image_is_written(tmp_path):
    from pptagent.charts import range_chart_image
    chart = Chart(type="range", unit="hazard ratio", points=[
        {"label": "A", "value": 0.8, "low": 0.72, "high": 0.9, "fact_id": "F1"},
        {"label": "B", "value": 0.93, "low": 0.74, "high": 1.15, "fact_id": "F1"}])
    path = range_chart_image(chart, NEUTRAL, 10, 4, tmp_path / "range.png")
    assert path.read_bytes()[:4] == b"\x89PNG" and path.stat().st_size > 10_000


@pytest.mark.parametrize("chart_type, has_chart", [("column", True), ("range", False)])
def test_add_chart_picks_the_method_and_writes_alt_text(tmp_path, chart_type, has_chart):
    from pptagent.charts import add_chart
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    chart = Chart(type=chart_type, unit="hazard ratio", points=[
        {"label": "A", "value": 0.8, "low": 0.72, "high": 0.9, "fact_id": "F1"},
        {"label": "B", "value": 0.93, "low": 0.74, "high": 1.15, "fact_id": "F1"}])
    shape = add_chart(slide, chart, NEUTRAL, tmp_path / "c.png", left=0, top=0, width=10, height=4)
    assert shape.has_chart is has_chart
    alt = shape._element.xpath("./*[1]/p:cNvPr")[0].get("descr")
    expected = ("Range chart of hazard ratio: A 0.80 (0.72 to 0.90), B 0.93 (0.74 to 1.15)" if chart_type == "range"
                else "Column chart of hazard ratio: A 0.8, B 0.93")
    assert alt == expected



def test_columns_with_long_labels_become_horizontal_bars():
    from pptx.enum.chart import XL_CHART_TYPE
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    chart = Chart(type="column", unit="%", points=[{"label": "Productivity increase without pay cut", "value": 20, "fact_id": "F1"},
                                                    {"label": "Short", "value": 70, "fact_id": "F1"}])
    drawn = add_native_chart(slide, chart, NEUTRAL, left=0, top=0, width=10, height=5).chart
    assert drawn.chart_type == XL_CHART_TYPE.BAR_CLUSTERED


def test_value_labels_have_no_stray_decimal_point():
    from pptagent.charts import label_format
    assert label_format([13, 66, 69.5]) == "#,##0.0"
    assert label_format([13, 66]) == "#,##0"
    assert label_format([0.72, 1.5]) == "#,##0.00"
