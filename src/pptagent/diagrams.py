"""
Draw a diagram slide's diagram with D2 (https://d2lang.com), as a sharp PNG.

D2 lays out the boxes and arrows; we only describe them. The drawing uses the deck's
colours and font. D2 writes SVG (vector) files; resvg turns them into PNG, because
PowerPoint pictures must be regular images.

D2 is kept in tools/d2 inside the project (install it with ./install-tools.sh).
"""
from __future__ import annotations

import re
import subprocess
import tempfile
import textwrap
from pathlib import Path

import resvg_py

from .slides import Diagram
from .theme import Theme

D2 = Path(__file__).resolve().parents[2] / "tools" / "d2"
WRAP_AT = 18          # characters per line inside a box, so long labels make taller boxes, not wider ones
ZOOM = 4              # render at 4x so the picture stays sharp on a projector


class DiagramError(Exception):
    pass


def find_d2() -> Path:
    if not D2.exists():
        raise DiagramError("the D2 diagram tool is not installed; run ./install-tools.sh")
    return D2


def d2_source(diagram: Diagram, theme: Theme) -> str:
    """The diagram in D2's language: boxes in order, joined by arrows, in the deck's colours."""
    lines = [
        "direction: right",
        "*.style.fill: \"#FFFFFF\"",
        f"*.style.stroke: \"#{theme.accent}\"",
        "*.style.stroke-width: 2",
        "*.style.border-radius: 8",
        f"*.style.font-color: \"#{theme.text}\"",
        "*.style.font-size: 20",
        f"(* -> *)[*].style.stroke: \"#{theme.muted}\"",
        "(* -> *)[*].style.stroke-width: 2",
    ]
    for number, node in enumerate(diagram.nodes):
        text = wrap(node.label)
        if node.detail:
            text += "\\n\\n" + wrap(node.detail)   # a blank line keeps the detail apart from the label
        lines.append(f'n{number}: "{text}"')
    for start, end in arrows(diagram):
        lines.append(f"n{start} -> n{end}")
    return "\n".join(lines) + "\n"


def arrows(diagram: Diagram) -> list[tuple[int, int]]:
    """Which box points to which, as (from, to) box numbers. Steps, timelines and cycles go in
    order (a cycle back to the start); an architecture follows each box's "feeds" list, matched by
    label, and falls back to plain order if no box names a box that exists."""
    count = len(diagram.nodes)
    in_order = [(number, number + 1) for number in range(count - 1)]
    if diagram.type == "cycle":
        return in_order + [(count - 1, 0)]
    if diagram.type != "architecture":
        return in_order
    number_of = {node.label.strip().lower(): number for number, node in enumerate(diagram.nodes)}
    links = []
    for number, node in enumerate(diagram.nodes):
        for target in node.feeds:
            other = number_of.get(target.strip().lower())
            if other is not None and other != number and (number, other) not in links:
                links.append((number, other))
    return links or in_order


def wrap(text: str) -> str:
    """Split text into short lines for a box ("\\n" is D2's line break inside a label)."""
    safe = text.replace("\\", "").replace('"', "'")       # nothing that could break the D2 string
    return "\\n".join(textwrap.wrap(safe, WRAP_AT)) or safe


def render_diagram(diagram: Diagram, theme: Theme, path: Path) -> Path:
    """Draw the diagram to a PNG at path."""
    d2 = find_d2()
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "diagram.d2"
        svg = Path(work) / "diagram.svg"
        source.write_text(d2_source(diagram, theme))
        result = subprocess.run([str(d2), "--layout=dagre", "--pad=16", str(source), str(svg)],
                                capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or not svg.exists():
            raise DiagramError(f"D2 could not draw the diagram: {result.stderr.strip()[:300]}")
        drawing = use_font(svg.read_text(), theme.body_font)
    png = resvg_py.svg_to_bytes(svg_string=drawing, zoom=ZOOM, background="#FFFFFF",
                                sans_serif_family=theme.body_font)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(png))
    return path


def use_font(svg: str, font: str) -> str:
    """D2 embeds its own font, which the PNG converter cannot read (it would fall back to a serif
    font). Point every text at the deck's font instead."""
    return re.sub(r'font-family:\s*("[^"]*"|[^;"}]*)', f"font-family: {font}", svg)
