"""
Draw a chart slide's chart from its cited numbers.

Bar, column and line charts become real PowerPoint charts (editable: click them and change the
data later). Range charts (values with lower/upper ends, such as 95% confidence intervals) are
drawn as a sharp image with matplotlib, because PowerPoint has no good native form for them.

Design rules (one series, so one colour and no legend; values at the bar tips; quiet grey
gridlines; labels in text colours, never the series colour) follow common chart-design practice.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                        # draw straight to image files, never open a window
import matplotlib.pyplot as plt
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.util import Inches, Pt

from .slides import Chart, number_text
from .theme import Theme

LONG_LABEL = 14   # characters; columns with longer labels are drawn as horizontal bars, where labels fit

NATIVE_TYPES = {"bar": XL_CHART_TYPE.BAR_CLUSTERED, "column": XL_CHART_TYPE.COLUMN_CLUSTERED,
                "line": XL_CHART_TYPE.LINE_MARKERS}


def add_native_chart(slide, chart: Chart, theme: Theme, *, left: float, top: float, width: float, height: float):
    """An editable PowerPoint chart: one series in the accent colour, values at the bar tips, quiet axes."""
    data = CategoryChartData()
    data.categories = [point.label for point in chart.points]
    data.add_series(chart.unit, [point.value for point in chart.points])
    if chart.type == "column" and max(len(point.label) for point in chart.points) > LONG_LABEL:
        chart = chart.model_copy(update={"type": "bar"})   # long labels would overlap under columns
    frame = slide.shapes.add_chart(NATIVE_TYPES[chart.type], Inches(left), Inches(top),
                                   Inches(width), Inches(height), data)
    plot = frame.chart
    plot.has_legend = False                       # one series: the slide title says what it shows
    plot.has_title = False                        # else PowerPoint adds the series name ("%") as a title
    plot.font.name = theme.body_font
    plot.font.size = Pt(theme.label_size)
    plot.font.color.rgb = RGBColor.from_string(theme.muted)

    series = plot.series[0]
    if chart.type == "line":
        series.format.line.color.rgb = RGBColor.from_string(theme.accent)
        series.format.line.width = Pt(2.25)
        series.marker.size = 8                    # large enough to see and point at
        series.marker.format.fill.solid()
        series.marker.format.fill.fore_color.rgb = RGBColor.from_string(theme.accent)
    else:
        series.format.fill.solid()
        series.format.fill.fore_color.rgb = RGBColor.from_string(theme.accent)
        plot.plots[0].gap_width = 80              # bars a bit slimmer than PowerPoint's default

    plot.plots[0].has_data_labels = True
    labels = plot.plots[0].data_labels           # the value at each bar tip or point
    labels.show_value = True
    labels.number_format = label_format([point.value for point in chart.points])
    labels.number_format_is_linked = False
    labels.font.size = Pt(theme.label_size)
    labels.font.color.rgb = RGBColor.from_string(theme.text)
    labels.position = XL_LABEL_POSITION.ABOVE if chart.type == "line" else XL_LABEL_POSITION.OUTSIDE_END

    values = plot.value_axis
    values.has_major_gridlines = True
    values.major_gridlines.format.line.color.rgb = RGBColor.from_string(theme.rule)
    values.format.line.fill.background()          # no axis line; the gridlines are enough
    largest = max(point.value for point in chart.points)
    if largest > 0 and min(point.value for point in chart.points) >= 0:   # negative values: keep PowerPoint's own axis
        values.maximum_scale, values.major_unit = nice_axis(largest)
        values.minimum_scale = 0
    values.has_title = True
    values.axis_title.text_frame.text = chart.unit
    if chart.type == "bar":
        plot.category_axis.reverse_order = True   # first item at the top, as it was written
    return frame


def label_format(values: list[float]) -> str:
    """The number format for the value labels: as many decimals as the most precise value, and
    none for whole numbers ("#,##0.###" showed 13 as "13.")."""
    places = max(len(number_text(value).partition(".")[2]) for value in values)
    return "#,##0" + ("." + "0" * places if places else "")


def nice_axis(largest: float) -> tuple[float, float]:
    """A round top and step for the value axis, e.g. 18 -> (20, 5), 71.7 -> (80, 20)."""
    raw_step = largest / 4                                   # aim for about 4 gridlines
    magnitude = 10 ** math.floor(math.log10(raw_step))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw_step)
    return math.ceil(largest * 1.05 / step) * step, step    # 5% headroom above the tallest bar


def range_chart_image(chart: Chart, theme: Theme, width: float, height: float, path: Path) -> Path:
    """A range chart (each value with its lower and upper end, e.g. a 95% CI) as a 300-dpi PNG."""
    plt.rcParams.update({"font.family": theme.body_font, "font.size": theme.label_size})
    accent, text, muted, rule = (f"#{c}" for c in (theme.accent, theme.text, theme.muted, theme.rule))
    figure, axes = plt.subplots(figsize=(width, height), dpi=300)
    rows = list(range(len(chart.points)))[::-1]                  # first item at the top
    for row, point in zip(rows, chart.points):
        axes.plot([point.low, point.high], [row, row], color=accent, linewidth=2.5, solid_capstyle="round")
        axes.plot(point.value, row, "o", color=accent, markersize=10, markeredgecolor="white", markeredgewidth=2)
        value, low, high = same_decimals(point.value, point.low, point.high)
        axes.annotate(f"{value} ({low}–{high})",
                      xy=(1, row), xycoords=("axes fraction", "data"), xytext=(10, 0),
                      textcoords="offset points", va="center", color=text)
    if "ratio" in chart.unit.lower():
        axes.axvline(1, color=muted, linewidth=1)                # 1 = no difference
    axes.set_yticks(rows, [point.label for point in chart.points], color=text)
    axes.set_xlabel(chart.unit, color=muted)
    axes.grid(axis="x", color=rule, linewidth=1)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(rule)
    axes.tick_params(colors=muted, length=0)
    figure.tight_layout()
    figure.savefig(path, dpi=300, facecolor="white")
    plt.close(figure)
    return path


def same_decimals(*numbers: float) -> list[str]:
    """Write numbers with the most decimals any of them has: 0.8, 0.72, 0.9 -> "0.80", "0.72", "0.90"."""
    places = max(len(number_text(n).partition(".")[2]) for n in numbers)
    return [f"{n:.{places}f}" for n in numbers]


def add_chart(slide, chart: Chart, theme: Theme, image_path: Path, *, left: float, top: float,
              width: float, height: float):
    """Draw the chart (native for bar/column/line, an image for range) and give it alt text."""
    if chart.type == "range":
        range_chart_image(chart, theme, width, height, image_path)
        shape = slide.shapes.add_picture(str(image_path), Inches(left), Inches(top), Inches(width), Inches(height))
    else:
        shape = add_native_chart(slide, chart, theme, left=left, top=top, width=width, height=height)
    shape._element.xpath("./*[1]/p:cNvPr")[0].set("descr", describe(chart))   # alt text
    return shape


def describe(chart: Chart) -> str:
    """Alt text with every value: "Column chart of % weight loss: Liraglutide 5, Semaglutide 12" """
    parts = []
    for point in chart.points:
        if chart.type == "range":
            value, low, high = same_decimals(point.value, point.low, point.high)
            parts.append(f"{point.label} {value} ({low} to {high})")
        else:
            parts.append(f"{point.label} {number_text(point.value)}")
    return f"{chart.type.capitalize()} chart of {chart.unit}: " + ", ".join(parts)
