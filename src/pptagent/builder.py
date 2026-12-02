"""
Turn a Deck (the slide spec) into a .pptx file.

No model is involved here: the writer has already decided what each slide says, and this
file only decides how it looks, using the values in theme.py. Every slide gets a citation
line at the bottom and its full references in the speaker notes; a references slide (two
columns; a second slide only if the list is very long) closes the deck. Photo credits are
printed under each photo, with the link in that slide's notes.

Points slides take turns with four designs (a list, cards, numbered rows, and a key message
in a coloured panel), and text is sized and spaced to fill its space.
"""
from __future__ import annotations

from datetime import date
from math import ceil
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from PIL import Image

from .charts import add_chart
from .citations import in_text, reference
from .diagrams import render_diagram
from .editing import crop_to_fill
from .facts import Fact
from .slides import Bullet, Deck, Picture, Slide, cited_fact_ids, fact_ids_on, without_repeats
from .sources import Source
from .theme import NEUTRAL, Theme

ALIGN = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER}
ANCHOR = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM}

TITLE_TOP = 0.45      # inches from the top edge to the title box
TITLE_HEIGHT = 0.9
RULE_TOP = 1.45       # the short accent line under the title
BODY_TOP = 1.75       # where the slide's content starts
BOLD_WIDTH = 0.85     # share of a box's width bold text can be fitted to
DIAGRAM_SHARE = 0.58  # of the content area a diagram takes when it has explaining points
WIDE_DIAGRAM = 1.8    # a diagram this many times wider than tall goes above its points, not beside them
BULLET_INDENT = 0.3   # inches between the "•" and the text; wrapped lines line up with the text
TILE_GAP = 0.4        # inches between big-number tiles
COLUMN_GAP = 0.6      # inches between the two columns of a comparison
CHAR_WIDTH = 0.6      # a bold Arial character is at most about 0.6 of the font size wide
REFERENCE_INDENT = 0.4   # hanging indent: the second line of an entry starts this far in
LINE_SPACING = 1.2       # a line of text takes about 1.2 times the font size, top to bottom
AVERAGE_CHAR = 0.5       # an average Arial character is about half the font size wide
PHOTO_SHARE = 0.58       # an image slide with points: the photo takes this share of the width
CAPTION_HEIGHT = 0.75    # inches under a photo for its caption and credit line
WIDEST_PICTURE = 16 / 9  # a picture is never cropped wider than this; wider spaces centre it instead
CARD_GAP = 0.3           # inches between cards
CARD_PADDING = 0.3       # inches between a card's edge and its text
HIGHLIGHT_SHARE = 0.38   # the key-message panel's share of the width
SMALLEST_REFERENCE = 9   # points: the reference list may shrink to this to fit on one slide
SPARE_TO_CENTRE = 0.8    # inches: a list leaving more than this empty is centred top-to-bottom
DESIGNS = ("list", "cards", "numbered", "highlight")   # the designs points slides take turns with


class Citations:
    """Turns fact ids into in-text citations and a reference list, in the deck's style.

    IEEE numbers sources (not facts) in order of first citation, so two facts from the same
    paper both show [1]. APA and Harvard cite author and year instead.
    """

    def __init__(self, deck: Deck, facts: dict[str, Fact], sources: dict[str, Source]):
        self.style = deck.citation_style
        self.facts = facts
        self.sources = sources
        self.number: dict[str, int] = {}  # source id -> reference number
        for fact_id in self.sourced(cited_fact_ids(deck)):
            source_id = facts[fact_id].source_id
            if source_id not in self.number:
                self.number[source_id] = len(self.number) + 1

    def sourced(self, fact_ids: list[str]) -> list[str]:
        """The fact ids that come from a source; background points (B ids) have none, so they
        get no citation and no reference (the speaker notes list them instead)."""
        return [fact_id for fact_id in fact_ids if fact_id in self.facts
                and self.facts[fact_id].source_id in self.sources]

    def in_text(self, fact_ids: list[str]) -> str:
        """["F3", "F7"] -> "[1], [4]"   or   "(Doe, 2025; Roe & Li, 2026)";  [] -> "" """
        fact_ids = self.sourced(fact_ids)
        if not fact_ids:
            return ""
        source_ids = without_repeats([self.facts[fact_id].source_id for fact_id in fact_ids])
        if self.style == "IEEE":
            numbers = sorted(self.number[source_id] for source_id in source_ids)
            return ", ".join(f"[{n}]" for n in numbers)
        parts = [in_text(self.sources[source_id], self.style, 0).strip("()") for source_id in source_ids]
        return "(" + "; ".join(parts) + ")"

    def reference_list(self) -> list[str]:
        """Entries for the references slide: numbered in IEEE, alphabetical in APA and Harvard."""
        cited = sorted(self.number, key=self.number.get)
        if self.style == "IEEE":
            return [f"[{self.number[source_id]}] {reference(self.sources[source_id], 'IEEE')}" for source_id in cited]
        return sorted(reference(self.sources[source_id], self.style) for source_id in cited)

    def entries_for(self, fact_ids: list[str]) -> list[str]:
        """Full references for the sources behind these facts, for one slide's speaker notes."""
        fact_ids = self.sourced(fact_ids)
        source_ids = without_repeats([self.facts[fact_id].source_id for fact_id in fact_ids])
        return [self.label(source_id) + reference(self.sources[source_id], self.style) for source_id in source_ids]

    def label(self, source_id: str) -> str:
        return f"[{self.number[source_id]}] " if self.style == "IEEE" else ""


# ---------------------------------------------------------------- text


def style_run(run, theme: Theme, size: int, color: str, bold: bool = False, italic: bool = False,
              font: str | None = None) -> None:
    """Give one piece of text a font (the theme's body font unless given), size, colour and weight."""
    run.font.name = font or theme.body_font
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)
    run.font.bold = bold
    run.font.italic = italic


def add_text(slide, text: str, theme: Theme, *, left: float, top: float, width: float, height: float,
             size: int, color: str, bold: bool = False, align: str = "left", anchor: str = "top"):
    """A text box at a position given in inches, with one paragraph of styled text.
    Returns the text frame, so more paragraphs can be added (bullets do this)."""
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True                    # long lines wrap inside the box
    frame.auto_size = MSO_AUTO_SIZE.NONE      # the box keeps its size; our length rules make text fit
    frame.vertical_anchor = ANCHOR[anchor]
    frame.margin_left = frame.margin_right = Inches(0)
    paragraph = frame.paragraphs[0]
    paragraph.alignment = ALIGN[align]
    run = paragraph.add_run()
    run.text = text
    style_run(run, theme, size, color, bold)
    return frame


# ---------------------------------------------------------------- parts most slides share


def set_title(slide, text: str, theme: Theme, *, top: float, height: float, size: int, color: str,
              anchor: str) -> None:
    """Put text in the slide's own title placeholder, placed and styled as given."""
    title = slide.shapes.title
    title.left, title.top = Inches(theme.margin), Inches(top)
    title.width, title.height = Inches(theme.width - 2 * theme.margin), Inches(height)
    frame = title.text_frame
    frame.word_wrap = True
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.vertical_anchor = ANCHOR[anchor]
    frame.margin_left = frame.margin_right = Inches(0)
    paragraph = frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.LEFT
    run = paragraph.add_run()
    run.text = text
    style_run(run, theme, size, color, bold=True, font=theme.heading_font)


def add_title(slide, text: str, theme: Theme) -> None:
    """A content slide's title (screen readers, the outline view and the navigator read it),
    with the short accent line under it."""
    set_title(slide, text, theme, top=TITLE_TOP, height=TITLE_HEIGHT, size=theme.title_size,
              color=theme.text, anchor="bottom")   # one- and two-line titles both end just above the line
    add_rule(slide, theme, top=RULE_TOP)


def add_rule(slide, theme: Theme, top: float, width: float = 1.2, left: float | None = None) -> None:
    """A short, thin bar in the accent colour (under titles, on top of cards)."""
    left = theme.margin if left is None else left
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = RGBColor.from_string(theme.accent)
    bar.line.fill.background()   # no outline


def add_source_line(slide, citation: str, theme: Theme) -> None:
    """The small grey line at the bottom of a slide, e.g. "Sources: [1], [4]"."""
    if not citation:
        return
    add_text(slide, f"Sources: {citation}", theme, left=theme.margin, top=theme.height - theme.margin - 0.3,
             width=theme.width - 2 * theme.margin, height=0.3, size=theme.source_size, color=theme.muted,
             anchor="bottom")


def add_notes(slide, notes: str, references: list[str]) -> None:
    """Speaker notes: what to say, then the full reference for every source on this slide."""
    text = notes.strip()
    if references:
        text += "\n\nSources:\n" + "\n".join(plain(entry) for entry in references)
    if not text.strip():
        return
    slide.notes_slide.notes_text_frame.text = text.strip()


def plain(text: str) -> str:
    """Drop the *italic* markers from a reference: speaker notes are plain text."""
    return text.replace("*", "")


# ---------------------------------------------------------------- slide kinds


def title_slide(slide, spec: Slide, theme: Theme) -> None:
    """The first slide: accent line, deck title, subtitle, and today's date at the bottom."""
    add_rule(slide, theme, top=2.55, width=1.6)
    set_title(slide, spec.title, theme, top=2.75, height=1.7, size=theme.deck_title_size,
              color=theme.text, anchor="top")
    if spec.subtitle:
        add_text(slide, spec.subtitle, theme, left=theme.margin, top=4.55, width=theme.width - 2 * theme.margin,
                 height=0.9, size=theme.subtitle_size, color=theme.muted)
    add_text(slide, date.today().strftime("%-d %B %Y"), theme, left=theme.margin,
             top=theme.height - theme.margin - 0.4, width=6, height=0.4, size=theme.label_size, color=theme.muted)


def section_slide(slide, spec: Slide, theme: Theme) -> None:
    """A divider between parts: the whole slide in the accent colour, the section name in white."""
    background = slide.background.fill
    background.solid()
    background.fore_color.rgb = RGBColor.from_string(theme.accent)
    set_title(slide, spec.title, theme, top=2.9, height=1.7, size=theme.deck_title_size,
              color=theme.background, anchor="middle")


def bullets_slide(slide, spec: Slide, theme: Theme, citations: Citations, design: str = "list") -> None:
    """Title, the points in one of the DESIGNS, and the citation line."""
    add_title(slide, spec.title, theme)
    left, width, height = theme.margin, theme.width - 2 * theme.margin, body_height(theme)
    if design == "cards":
        add_cards(slide, spec.bullets, theme, left=left, top=BODY_TOP, width=width, height=height)
    elif design == "numbered":
        add_numbered_rows(slide, spec.bullets, theme, left=left, top=BODY_TOP, width=width, height=height)
    elif design == "highlight":
        add_highlight(slide, spec.bullets, theme, left=left, top=BODY_TOP, width=width, height=height)
    else:
        add_bullets(slide, spec.bullets, theme, left=left, top=BODY_TOP, width=width, height=height)
    add_source_line(slide, citations.in_text(fact_ids_on(spec)), theme)


def body_height(theme: Theme) -> float:
    """From the top of the content to just above the source line."""
    return theme.height - BODY_TOP - theme.margin - 0.4


# ---------------------------------------------------------------- fitting text to its space


def lines_needed(text: str, size: float, width: float) -> int:
    """About how many lines `text` takes at `size` points in a box `width` inches wide."""
    per_line = max(1, int(width * 72 / (size * AVERAGE_CHAR)))
    return max(1, ceil(len(text) / per_line))


def fitting_text_size(texts: list[str], width: float, height: float, largest: int, smallest: int = 14,
                      gap_share: float = 0.6) -> int:
    """The largest size (points) at which all `texts`, one paragraph each with a gap of
    `gap_share` of a line between them, fit in a box of `width` x `height` inches."""
    for size in range(largest, smallest - 1, -1):
        lines = sum(lines_needed(text, size, width) for text in texts)
        needed = (lines + gap_share * (len(texts) - 1)) * size * LINE_SPACING / 72
        if needed <= height:
            return size
    return smallest


def spread_gap(texts: list[str], size: int, width: float, height: float) -> float:
    """The space (points) after each paragraph that spreads the paragraphs over the box's height,
    so a short list does not sit at the top with the bottom half empty (at most 1.4 lines)."""
    used = sum(lines_needed(text, size, width) for text in texts) * size * LINE_SPACING / 72
    if len(texts) < 2:
        return 0
    spare = max(0.0, height - used) * 72 / (len(texts) - 1)
    return min(spare * 0.85, size * 1.4)


def add_bullets(slide, bullets: list[Bullet], theme: Theme, *, left: float, top: float, width: float,
                height: float, largest: int = 28, centre: bool = True) -> None:
    """One text box holding all the points, each a real bullet paragraph, sized and spaced to fill the box.
    If a short list still leaves much of the box empty, it sits in the middle (if `centre`)."""
    texts = [bullet.text for bullet in bullets]
    text_width = width - BULLET_INDENT
    size = fitting_text_size(texts, text_width, height, largest)
    gap = spread_gap(texts, size, text_width, height)
    used = (sum(lines_needed(text, size, text_width) for text in texts) * size * LINE_SPACING
            + gap * (len(texts) - 1)) / 72
    anchor = "middle" if centre and height - used > SPARE_TO_CENTRE else "top"
    frame = add_text(slide, texts[0], theme, left=left, top=top, width=width, height=height,
                     size=size, color=theme.text, anchor=anchor)
    for text in texts[1:]:
        run = frame.add_paragraph().add_run()
        run.text = text
        style_run(run, theme, size, theme.text)
    for paragraph in frame.paragraphs:
        paragraph.space_after = Pt(gap)
        make_bullet(paragraph, theme)


def add_box(slide, theme: Theme, *, left: float, top: float, width: float, height: float, fill: str):
    """A softly rounded box with no outline: the background of a card, column or tile."""
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.06                    # only slightly rounded corners
    box.fill.solid()
    box.fill.fore_color.rgb = RGBColor.from_string(fill)
    box.line.fill.background()
    box.shadow.inherit = False                   # no drop shadow
    return box


# ---------------------------------------------------------------- designs for a list of points


def card_grid(count: int) -> tuple[int, int]:
    """(columns, rows) for this many cards: 2 or 4 in a 2-wide grid, 3, 5 or 6 in a 3-wide grid."""
    columns = 2 if count in (1, 2, 4) else 3
    return columns, ceil(count / columns)


def add_cards(slide, bullets: list[Bullet], theme: Theme, *, left: float, top: float, width: float,
              height: float) -> None:
    """Each point on its own tinted card, in a grid that fills the space; a short accent bar tops each card."""
    columns, rows = card_grid(len(bullets))
    card_width = (width - CARD_GAP * (columns - 1)) / columns
    card_height = (height - CARD_GAP * (rows - 1)) / rows
    inner_width, inner_height = card_width - 2 * CARD_PADDING, card_height - 2 * CARD_PADDING - 0.15
    size = min(fitting_text_size([b.text], inner_width, inner_height, 24) for b in bullets)
    for position, bullet in enumerate(bullets):
        row, column = divmod(position, columns)
        # a last row that is not full (5 cards in a 3 x 2 grid) is centred, so no gap is left at the end
        in_this_row = min(columns, len(bullets) - row * columns)
        row_start = left + (columns - in_this_row) * (card_width + CARD_GAP) / 2
        x = row_start + column * (card_width + CARD_GAP)
        y = top + row * (card_height + CARD_GAP)
        add_box(slide, theme, left=x, top=y, width=card_width, height=card_height, fill=theme.tint)
        add_rule(slide, theme, top=y + CARD_PADDING, width=0.6, left=x + CARD_PADDING)
        add_text(slide, bullet.text, theme, left=x + CARD_PADDING, top=y + CARD_PADDING + 0.15,
                 width=inner_width, height=inner_height, size=size, color=theme.text, anchor="middle")


def add_numbered_rows(slide, bullets: list[Bullet], theme: Theme, *, left: float, top: float, width: float,
                      height: float) -> None:
    """Each point on its own row: a numbered accent circle, then the text (and its detail line, if any),
    with the rows spread evenly over the space and thin lines between them."""
    row_height = height / len(bullets)
    circle = min(0.6, row_height * 0.7)
    text_left = left + circle + 0.35
    text_width = width - circle - 0.35
    texts = [bullet.text for bullet in bullets]
    size = min(fitting_text_size([text], text_width, row_height * (0.6 if bullets[0].detail else 0.9), 26)
               for text in texts)
    for position, bullet in enumerate(bullets):
        y = top + position * row_height
        dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(left), Inches(y + (row_height - circle) / 2),
                                     Inches(circle), Inches(circle))
        dot.fill.solid()
        dot.fill.fore_color.rgb = RGBColor.from_string(theme.accent)
        dot.line.fill.background()
        dot.shadow.inherit = False
        number = dot.text_frame
        number.margin_left = number.margin_right = number.margin_top = number.margin_bottom = 0
        number.vertical_anchor = MSO_ANCHOR.MIDDLE
        number.paragraphs[0].alignment = PP_ALIGN.CENTER
        run = number.paragraphs[0].add_run()
        run.text = str(position + 1)
        style_run(run, theme, max(12, int(circle * 72 * 0.45)), theme.background, bold=True)
        frame = add_text(slide, bullet.text, theme, left=text_left, top=y, width=text_width, height=row_height,
                         size=size, color=theme.text, bold=bool(bullet.detail), anchor="middle")
        if bullet.detail:
            detail_size = max(12, size - 6)
            run = frame.add_paragraph().add_run()
            run.text = one_line(bullet.detail, detail_size, text_width)   # a second line would run into the next row
            style_run(run, theme, detail_size, theme.muted)
        if position < len(bullets) - 1:
            line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(text_left), Inches(y + row_height - 0.01),
                                          Inches(text_width), Inches(0.01))
            line.fill.solid()
            line.fill.fore_color.rgb = RGBColor.from_string(theme.rule)
            line.line.fill.background()


def one_line(detail: str, size: float, width: float) -> str:
    """An agenda detail ("Title one · Title two · Title three") cut to fit one line: whole titles
    are dropped from the end first; a single title that is still too long is shortened with "…"."""
    parts = detail.split(" · ")
    while len(parts) > 1 and lines_needed(" · ".join(parts), size, width) > 1:
        parts.pop()
    text = " · ".join(parts)
    words = text.split()
    while len(words) > 1 and lines_needed(" ".join(words) + "…", size, width) > 1:
        words.pop()
    return text if len(words) == len(text.split()) else " ".join(words) + "…"


def add_highlight(slide, bullets: list[Bullet], theme: Theme, *, left: float, top: float, width: float,
                  height: float) -> None:
    """The first point as the key message in a coloured panel on the left; the other points beside it."""
    panel_width = width * HIGHLIGHT_SHARE
    add_box(slide, theme, left=left, top=top, width=panel_width, height=height, fill=theme.accent)
    inner = panel_width - 2 * CARD_PADDING
    # bold text runs about 15% wider than the plain text the estimate assumes, so fit it narrower
    size = fitting_text_size([bullets[0].text], inner * BOLD_WIDTH, height - 2 * CARD_PADDING, 30, smallest=14)
    add_text(slide, bullets[0].text, theme, left=left + CARD_PADDING, top=top + CARD_PADDING, width=inner,
             height=height - 2 * CARD_PADDING, size=size, color=theme.background, bold=True, anchor="middle")
    rest_left = left + panel_width + 0.5
    add_bullets(slide, bullets[1:], theme, left=rest_left, top=top, width=left + width - rest_left, height=height,
                largest=24)


def design_for(spec: Slide, previous: str) -> str:
    """Which design a points slide gets: they take turns (list, cards, numbered, highlight), so no
    two points slides in a row look the same, skipping designs that do not suit the slide."""
    count = len(spec.bullets)
    if spec.kind == "agenda" or spec.kind == "takeaways":
        return "numbered"
    suitable = [design for design in DESIGNS
                if not (design == "cards" and count > 6)
                and not (design == "highlight" and count < 3)]
    following = DESIGNS[(DESIGNS.index(previous) + 1) % len(DESIGNS)] if previous in DESIGNS else DESIGNS[0]
    while following not in suitable:
        following = DESIGNS[(DESIGNS.index(following) + 1) % len(DESIGNS)]
    return following


# ---------------------------------------------------------------- other content slides


def make_bullet(paragraph, theme: Theme) -> None:
    """Turn a paragraph into a real bullet point: a blue "•" hanging to the left, with wrapped lines
    lined up under the text. python-pptx has no setting for this, so it is written into the
    paragraph's XML (the same markup PowerPoint itself writes for a bullet)."""
    hanging_indent(paragraph, BULLET_INDENT)              # the bullet hangs to the left of the text
    settings = paragraph._p.get_or_add_pPr()
    color = settings.makeelement(qn("a:buClr"), {})
    color.append(color.makeelement(qn("a:srgbClr"), {"val": theme.accent}))
    font = settings.makeelement(qn("a:buFont"), {"typeface": theme.body_font})
    character = settings.makeelement(qn("a:buChar"), {"char": "•"})
    for element in (color, font, character):              # PowerPoint requires this order
        settings.append(element)


def key_numbers_slide(slide, spec: Slide, theme: Theme, citations: Citations) -> None:
    """Title, then 2-4 tinted tiles side by side, each with a big number and its label, filling the slide."""
    add_title(slide, spec.title, theme)
    count = len(spec.numbers)
    tile = (theme.width - 2 * theme.margin - TILE_GAP * (count - 1)) / count
    tile_top, tile_height = BODY_TOP + 0.2, body_height(theme) - 0.2
    longest = max(len(key.value) for key in spec.numbers)
    size = min(theme.number_size + 6, fitting_size(longest, tile - 2 * CARD_PADDING))   # one size for all tiles
    label_size = min(fitting_text_size([key.label], tile - 2 * CARD_PADDING, tile_height * 0.4, 22)
                     for key in spec.numbers)
    for position, key in enumerate(spec.numbers):
        left = theme.margin + position * (tile + TILE_GAP)
        add_box(slide, theme, left=left, top=tile_top, width=tile, height=tile_height, fill=theme.tint)
        add_text(slide, key.value, theme, left=left + CARD_PADDING, top=tile_top + 0.3, width=tile - 2 * CARD_PADDING,
                 height=tile_height * 0.45, size=size, color=theme.accent, bold=True, align="center", anchor="bottom")
        add_text(slide, key.label, theme, left=left + CARD_PADDING, top=tile_top + 0.3 + tile_height * 0.5,
                 width=tile - 2 * CARD_PADDING, height=tile_height * 0.45 - 0.3, size=label_size, color=theme.text,
                 align="center")
    add_source_line(slide, citations.in_text(fact_ids_on(spec)), theme)


def fitting_size(characters: int, width: float) -> int:
    """The largest font size (points) at which this many characters fit on one line of `width` inches."""
    return int(width * 72 / (characters * CHAR_WIDTH))


def comparison_slide(slide, spec: Slide, theme: Theme, citations: Citations) -> None:
    """Title, then two tinted columns side by side, each with a heading band and its points."""
    add_title(slide, spec.title, theme)
    width = (theme.width - 2 * theme.margin - COLUMN_GAP) / 2
    height = body_height(theme)
    band = 0.65
    inner_width, inner_height = width - 2 * CARD_PADDING, height - band - 2 * CARD_PADDING
    # one text size for both columns (each fitted on its own, the shorter column looked shouted)
    size = min(fitting_text_size([b.text for b in column.bullets], inner_width, inner_height, 24)
               for column in spec.columns)
    for position, column in enumerate(spec.columns):
        left = theme.margin + position * (width + COLUMN_GAP)
        add_box(slide, theme, left=left, top=BODY_TOP, width=width, height=height, fill=theme.tint)
        add_box(slide, theme, left=left, top=BODY_TOP, width=width, height=band,
                fill=theme.accent if position == 0 else theme.text)
        add_text(slide, column.heading, theme, left=left + CARD_PADDING, top=BODY_TOP, width=width - 2 * CARD_PADDING,
                 height=band, size=theme.body_size + 2, color=theme.background, bold=True, anchor="middle")
        add_bullets(slide, column.bullets, theme, left=left + CARD_PADDING, top=BODY_TOP + band + CARD_PADDING,
                    width=inner_width, height=inner_height, largest=size,
                    centre=False)   # two columns read best when both start at the top
    add_source_line(slide, citations.in_text(fact_ids_on(spec)), theme)


def table_slide(slide, spec: Slide, theme: Theme, citations: Citations) -> None:
    """Title, then a real (editable) PowerPoint table: an accent header row, tinted every other row,
    the first column in bold. Text is sized to fit the rows into the space."""
    add_title(slide, spec.title, theme)
    table = spec.table
    rows, columns = len(table.rows) + 1, len(table.columns)
    width, height = theme.width - 2 * theme.margin, body_height(theme)
    longest = max([len(" ".join(row.cells + [row.label])) for row in table.rows] + [1])
    size = 24 if rows <= 3 and longest < 80 else 20 if rows <= 4 and longest < 60 else 18 if rows <= 5 else 16
    shape = slide.shapes.add_table(rows, columns, Inches(theme.margin), Inches(BODY_TOP), Inches(width),
                                   Inches(min(height, rows * (size / 72) * 3)))
    grid = shape.table
    first_width = width * 0.3 if columns > 2 else width / 2
    grid.columns[0].width = Inches(first_width)
    for number in range(1, columns):
        grid.columns[number].width = Inches((width - first_width) / (columns - 1))
    values = [table.columns] + [[row.label] + row.cells for row in table.rows]
    for r, line in enumerate(values):
        for c, value in enumerate(line):
            cell = grid.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor.from_string(
                theme.accent if r == 0 else theme.tint if r % 2 == 0 else theme.background)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            frame = cell.text_frame
            frame.word_wrap = True
            frame.paragraphs[0].text = ""
            run = frame.paragraphs[0].add_run()
            run.text = value
            style_run(run, theme, size, theme.background if r == 0 else theme.text, bold=(r == 0 or c == 0))
    add_source_line(slide, citations.in_text(fact_ids_on(spec)), theme)


# ---------------------------------------------------------------- references


def references_slides(presentation, citations: Citations, theme: Theme) -> None:
    """The reference list in two columns on one slide, in smaller type if needed; a second
    slide only when even the smallest type does not fit."""
    entries = citations.reference_list()
    if not entries:
        return
    size, pages = reference_layout(entries, theme)
    for number, page in enumerate(pages, start=1):
        slide = presentation.slides.add_slide(title_only_layout(presentation))
        add_title(slide, "References" if len(pages) == 1 else f"References ({number} of {len(pages)})", theme)
        columns = split_columns(page, size, theme)
        column_width = (theme.width - 2 * theme.margin - COLUMN_GAP) / 2
        for position, column in enumerate(columns):
            if not column:
                continue
            frame = add_text(slide, "", theme, left=theme.margin + position * (column_width + COLUMN_GAP),
                             top=BODY_TOP, width=column_width, height=reference_height(theme),
                             size=size, color=theme.text)
            for index, entry in enumerate(column):
                paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
                add_reference(paragraph, entry, theme, size)


def reference_height(theme: Theme) -> float:
    """References have no source line under them, so they may use the space down to the margin."""
    return theme.height - BODY_TOP - theme.margin


def entry_lines(entry: str, size: int, theme: Theme) -> float:
    """Lines one reference takes in a column at `size`, plus its space after."""
    column_width = (theme.width - 2 * theme.margin - COLUMN_GAP) / 2 - REFERENCE_INDENT
    return lines_needed(plain(entry), size, column_width) + 0.5


def column_lines(size: int, theme: Theme) -> float:
    return reference_height(theme) * 72 / (size * LINE_SPACING)


def reference_layout(entries: list[str], theme: Theme) -> tuple[int, list[list[str]]]:
    """(text size, the entries on each slide): one slide at the largest size from the theme's
    reference size down to SMALLEST_REFERENCE; otherwise as few slides as fit at that smallest size."""
    for size in range(theme.reference_size, SMALLEST_REFERENCE - 1, -1):
        if sum(entry_lines(entry, size, theme) for entry in entries) <= 2 * column_lines(size, theme) * 0.95:
            return size, [entries]
    size = SMALLEST_REFERENCE
    per_slide = 2 * column_lines(size, theme) * 0.95
    pages, page, used = [], [], 0.0
    for entry in entries:
        lines = entry_lines(entry, size, theme)
        if page and used + lines > per_slide:
            pages.append(page)
            page, used = [], 0.0
        page.append(entry)
        used += lines
    if page:
        pages.append(page)
    return size, pages


def split_columns(entries: list[str], size: int, theme: Theme) -> tuple[list[str], list[str]]:
    """Fill the left column first, then the right one, keeping each entry whole and in order."""
    half = sum(entry_lines(entry, size, theme) for entry in entries) / 2
    left, used = [], 0.0
    for entry in entries:
        if used >= half and left:
            break
        left.append(entry)
        used += entry_lines(entry, size, theme)
    return left, entries[len(left):]


def credit(picture: Picture) -> str:
    """ "Office worker" by A. Photographer, CC BY 4.0, via Wikimedia Commons """
    if picture.ai_generated:
        return f"AI-generated illustration of \u201c{picture.title}\u201d, made with {picture.library}"
    author = picture.creator or "author not named"
    return f"\u201c{picture.title}\u201d by {author}, {picture.licence}, via {picture.library}"


def add_reference(paragraph, entry: str, theme: Theme, size: int | None = None) -> None:
    """One reference, with the parts between *...* in italics (journal and book titles)."""
    size = size or theme.reference_size
    for position, part in enumerate(entry.split("*")):
        if part:
            run = paragraph.add_run()
            run.text = part
            style_run(run, theme, size, theme.text, italic=(position % 2 == 1))
    paragraph.space_after = Pt(size * 0.5)
    hanging_indent(paragraph, REFERENCE_INDENT)


def hanging_indent(paragraph, inches: float) -> None:
    """The first line starts at the left edge; the following lines start `inches` further in."""
    settings = paragraph._p.get_or_add_pPr()
    settings.set("marL", str(Inches(inches)))
    settings.set("indent", str(-Inches(inches)))


# ---------------------------------------------------------------- the whole deck


def build_deck(deck: Deck, facts: dict[str, Fact], sources: dict[str, Source], path: Path,
               theme: Theme = NEUTRAL) -> Path:
    """Make the .pptx for a deck and save it at `path`."""
    citations = Citations(deck, facts, sources)
    presentation = Presentation()
    presentation.slide_width = Inches(theme.width)
    presentation.slide_height = Inches(theme.height)
    folder = path.parent   # the run folder: photos are in images/, drawn charts and diagrams go to visuals/
    design, pictures = "", 0
    for number, spec in enumerate(deck.slides, start=1):
        slide = presentation.slides.add_slide(title_only_layout(presentation))
        if spec.kind in ("bullets", "agenda", "takeaways"):
            design = design_for(spec, design)
        if spec.kind == "image" and spec.picture:
            pictures += 1
        make_slide(slide, spec, theme, citations, folder, number, design, photo_right=pictures % 2 == 0)
        add_notes(slide, spec.notes + photo_note(spec) + background_note(spec, citations),
                  citations.entries_for(fact_ids_on(spec)))
    references_slides(presentation, citations, theme)
    list_notes_master(presentation)
    set_properties(presentation, deck)
    path.parent.mkdir(parents=True, exist_ok=True)
    presentation.save(path)
    return path


def background_note(spec: Slide, citations: Citations) -> str:
    """For the speaker notes: the points on this slide that rest only on background knowledge
    (the knowledge draft, checked by the fact-checker) rather than on a cited source."""
    parts = [(bullet.text, bullet.fact_ids) for bullet in spec.bullets]
    parts += [(bullet.text, bullet.fact_ids) for column in spec.columns for bullet in column.bullets]
    if spec.diagram:
        parts += [(f"{node.label}: {node.detail}".rstrip(": "), node.fact_ids) for node in spec.diagram.nodes]
    if spec.table:
        parts += [(row.label, row.fact_ids) for row in spec.table.rows]
    background = [text for text, fact_ids in parts if fact_ids and not citations.sourced(fact_ids)]
    if not background or spec.kind in ("agenda", "title", "section"):
        return ""
    return ("\n\nBackground (from the model's knowledge, checked but not from a cited source):\n"
            + "\n".join(f"- {text}" for text in background))


def photo_note(spec: Slide) -> str:
    """For the speaker notes of a photo slide: the full credit and where the photo can be found
    (the licence asks for a link; the slide itself shows the credit under the photo)."""
    if not spec.picture or spec.picture.ai_generated:
        return ""
    link = f" {spec.picture.page_url}" if spec.picture.page_url else ""
    licence = f" (licence: {spec.picture.licence_url})" if spec.picture.licence_url else ""
    return f"\n\nPhoto: {credit(spec.picture)}.{link}{licence}"


def make_slide(slide, spec: Slide, theme: Theme, citations: Citations, folder: Path, number: int,
               design: str = "list", photo_right: bool = False) -> None:
    """Draw one slide according to its kind (points slides in the given design)."""
    if spec.kind == "chart":
        chart_slide(slide, spec, theme, citations, folder / "visuals" / f"slide{number:02d}-chart.png")
    elif spec.kind == "diagram":
        diagram_slide(slide, spec, theme, citations, folder / "visuals" / f"slide{number:02d}-diagram.png")
    elif spec.kind == "image":
        image_slide(slide, spec, theme, citations, folder / "images", folder / "visuals" / f"slide{number:02d}-photo",
                    photo_right)
    elif spec.kind == "title":
        title_slide(slide, spec, theme)
    elif spec.kind == "section":
        section_slide(slide, spec, theme)
    elif spec.kind == "key_numbers":
        key_numbers_slide(slide, spec, theme, citations)
    elif spec.kind == "table":
        table_slide(slide, spec, theme, citations)
    elif spec.kind == "comparison":
        comparison_slide(slide, spec, theme, citations)
    else:  # agenda, bullets and takeaways
        bullets_slide(slide, spec, theme, citations, design)


def title_only_layout(presentation):
    """PowerPoint's "Title Only" layout, found by name (safer than a position number)."""
    for layout in presentation.slide_layouts:
        if layout.name == "Title Only":
            return layout
    raise ValueError('this PowerPoint template has no "Title Only" layout')


def list_notes_master(presentation) -> None:
    """python-pptx creates the notes master but does not list it in presentation.xml.
    PowerPoint does not mind; Keynote rejects the file ("The file format is invalid")."""
    root = presentation.part._element
    if root.find(qn("p:notesMasterIdLst")) is not None:
        return                                    # already listed
    if not any(slide.has_notes_slide for slide in presentation.slides):
        return                                    # no notes, nothing to list
    rel_id = presentation.part.relate_to(presentation.notes_master.part, RELATIONSHIP_TYPE.NOTES_MASTER)
    id_list = root.makeelement(qn("p:notesMasterIdLst"), {})
    id_list.append(id_list.makeelement(qn("p:notesMasterId"), {qn("r:id"): rel_id}))
    root.find(qn("p:sldMasterIdLst")).addnext(id_list)   # the file format wants it right here


def set_properties(presentation, deck: Deck) -> None:
    """The file details shown in Finder and in PowerPoint's File > Properties.
    No author name is written: python-pptx would otherwise put "python-pptx" there, and a
    deck should never carry a name you did not choose."""
    properties = presentation.core_properties
    properties.title = deck.title
    properties.subject = deck.subtitle
    properties.author = ""
    properties.last_modified_by = ""
    properties.keywords = ""
    properties.comments = f"Audience: {deck.audience}. Citation style: {deck.citation_style}."


# ---------------------------------------------------------------- visuals


def chart_slide(slide, spec: Slide, theme: Theme, citations: Citations, image_path: Path) -> None:
    """Title, the chart across the whole content area, and the citation line."""
    add_title(slide, spec.title, theme)
    add_chart(slide, spec.chart, theme, image_path, left=theme.margin, top=BODY_TOP,
              width=theme.width - 2 * theme.margin, height=body_height(theme))
    add_source_line(slide, citations.in_text(fact_ids_on(spec)), theme)


def diagram_slide(slide, spec: Slide, theme: Theme, citations: Citations, image_path: Path) -> None:
    """Title, the diagram, its explaining points (if any), and the citation line.
    A wide diagram (a row of steps) goes above its points; a tall one goes beside them.
    Without points, the diagram is centred in the whole content area."""
    add_title(slide, spec.title, theme)
    render_diagram(spec.diagram, theme, image_path)
    left, width, height = theme.margin, theme.width - 2 * theme.margin, body_height(theme)
    if not spec.bullets:
        picture = add_picture_fit(slide, image_path, left=left, top=BODY_TOP, width=width, height=height, middle=True)
    elif is_wide(image_path):
        diagram_height = height * DIAGRAM_SHARE
        picture = add_picture_fit(slide, image_path, left=left, top=BODY_TOP, width=width,
                                  height=diagram_height, middle=True)
        add_bullets(slide, spec.bullets, theme, left=left, top=BODY_TOP + diagram_height + 0.2, width=width,
                    height=height - diagram_height - 0.2, largest=20, centre=False)
    else:
        diagram_width = width * DIAGRAM_SHARE
        picture = add_picture_fit(slide, image_path, left=left, top=BODY_TOP, width=diagram_width,
                                  height=height, middle=True)
        add_bullets(slide, spec.bullets, theme, left=left + diagram_width + 0.4, top=BODY_TOP,
                    width=width - diagram_width - 0.4, height=height, largest=20)
    steps = "; ".join(node.label + (f" ({node.detail})" if node.detail else "") for node in spec.diagram.nodes)
    set_alt_text(picture, f"{spec.diagram.type.capitalize()} diagram: {steps}")
    add_source_line(slide, citations.in_text(fact_ids_on(spec)), theme)


def is_wide(image_path: Path) -> bool:
    """True if a drawn diagram is much wider than tall (a row of steps), so it goes above its points."""
    with Image.open(image_path) as image:
        return image.width / image.height >= WIDE_DIAGRAM


def image_slide(slide, spec: Slide, theme: Theme, citations: Citations, images: Path, edited: Path,
                photo_right: bool = False) -> None:
    """Title, the photo with its caption and credit, and the slide's points beside it (if any).
    Photo slides take turns putting the photo on the left and on the right."""
    if spec.picture is None:            # no photo was found or looked for: show the points on their own
        if len(spec.bullets) >= 2:
            bullets_slide(slide, spec, theme, citations)
        else:
            add_title(slide, spec.title, theme)
        return
    add_title(slide, spec.title, theme)
    full_width = theme.width - 2 * theme.margin
    photo_height = body_height(theme) - CAPTION_HEIGHT
    photo_width = full_width * PHOTO_SHARE if spec.bullets else full_width
    photo_width = min(photo_width, photo_height * WIDEST_PICTURE)   # a very wide crop would cut the subject
    source = images / spec.picture.file
    filled = crop_to_fill(source, photo_width / photo_height, edited.with_suffix(source.suffix))
    space = full_width * PHOTO_SHARE if spec.bullets else full_width
    gap = 0.5
    on_right = photo_right and bool(spec.bullets)
    photo_left = theme.margin + full_width - photo_width if on_right else theme.margin
    picture = add_picture_fit(slide, filled, left=photo_left if on_right else theme.margin, top=BODY_TOP,
                              width=photo_width if on_right else space, height=photo_height, centre=not spec.bullets)
    set_alt_text(picture, ("AI-generated illustration: " if spec.picture.ai_generated else "") + spec.image.caption)
    caption_top = BODY_TOP + picture.height / 914400 + 0.1
    caption_left = picture.left / 914400
    caption_width = picture.width / 914400
    add_text(slide, spec.image.caption, theme, left=caption_left, top=caption_top, width=caption_width, height=0.35,
             size=theme.source_size + 2, color=theme.text)
    label = "Illustration: " if spec.picture.ai_generated else "Photo: "
    add_text(slide, label + credit(spec.picture), theme, left=caption_left, top=caption_top + 0.32,
             width=caption_width, height=0.3, size=theme.source_size, color=theme.muted)
    if spec.bullets:
        points_left = theme.margin if on_right else theme.margin + photo_width + gap
        add_bullets(slide, spec.bullets, theme, left=points_left, top=BODY_TOP,
                    width=full_width - photo_width - gap, height=body_height(theme), largest=24)
    add_source_line(slide, citations.in_text(fact_ids_on(spec)), theme)


def add_picture_fit(slide, path: Path, *, left: float, top: float, width: float, height: float, centre: bool = True,
                    middle: bool = False):
    """Place a picture as large as fits in the box without stretching it: centred left-to-right if
    `centre`, and top-to-bottom if `middle`."""
    with Image.open(path) as image:
        pixels_wide, pixels_high = image.size
    scale = min(width / pixels_wide, height / pixels_high)
    shown_width, shown_height = pixels_wide * scale, pixels_high * scale
    if centre:
        left += (width - shown_width) / 2
    if middle:
        top += (height - shown_height) / 2
    return slide.shapes.add_picture(str(path), Inches(left), Inches(top), Inches(shown_width), Inches(shown_height))


def set_alt_text(shape, text: str) -> None:
    """What screen readers say for a picture."""
    shape._element.xpath("./*[1]/p:cNvPr")[0].set("descr", text)
