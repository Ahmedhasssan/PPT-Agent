"""
Turn a Deck (the slide spec) into a .pptx file.

No model is involved here: the writer has already decided what each slide says, and this
file only decides how it looks, using the values in theme.py. Every slide gets a citation
line at the bottom and its full references in the speaker notes; a references slide (or
several, if the list is long) closes the deck.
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
        for fact_id in cited_fact_ids(deck):
            source_id = facts[fact_id].source_id
            if source_id not in self.number:
                self.number[source_id] = len(self.number) + 1

    def in_text(self, fact_ids: list[str]) -> str:
        """["F3", "F7"] -> "[1], [4]"   or   "(Doe, 2025; Roe & Li, 2026)";  [] -> "" """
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


def add_rule(slide, theme: Theme, top: float, width: float = 1.2) -> None:
    """A short, thin bar in the accent colour: the deck's one decorative element."""
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(theme.margin), Inches(top), Inches(width), Inches(0.05))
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


def bullets_slide(slide, spec: Slide, theme: Theme, citations: Citations) -> None:
    """Title, a list of points, and the citation line (agenda and takeaways slides look the same)."""
    add_title(slide, spec.title, theme)
    add_bullets(slide, spec.bullets, theme, left=theme.margin, top=BODY_TOP,
                width=theme.width - 2 * theme.margin, height=body_height(theme))
    add_source_line(slide, citations.in_text(fact_ids_on(spec)), theme)


def body_height(theme: Theme) -> float:
    """From the top of the content to just above the source line."""
    return theme.height - BODY_TOP - theme.margin - 0.4


def add_bullets(slide, bullets: list[Bullet], theme: Theme, *, left: float, top: float, width: float,
                height: float) -> None:
    """One text box holding all the points, each a real bullet paragraph."""
    frame = add_text(slide, bullets[0].text, theme, left=left, top=top, width=width, height=height,
                     size=theme.body_size, color=theme.text)
    for bullet in bullets[1:]:
        run = frame.add_paragraph().add_run()
        run.text = bullet.text
        style_run(run, theme, theme.body_size, theme.text)
    for paragraph in frame.paragraphs:
        paragraph.space_after = Pt(theme.body_size * 0.6)   # breathing room between points
        make_bullet(paragraph, theme)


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
    """Title, then 2-4 big numbers side by side, each with its label underneath."""
    add_title(slide, spec.title, theme)
    count = len(spec.numbers)
    tile = (theme.width - 2 * theme.margin - TILE_GAP * (count - 1)) / count
    longest = max(len(key.value) for key in spec.numbers)
    size = min(theme.number_size, fitting_size(longest, tile))   # one size for all tiles on the slide
    for position, key in enumerate(spec.numbers):
        left = theme.margin + position * (tile + TILE_GAP)
        add_text(slide, key.value, theme, left=left, top=BODY_TOP + 0.8, width=tile, height=1.2,
                 size=size, color=theme.accent, bold=True, anchor="bottom")
        add_text(slide, key.label, theme, left=left, top=BODY_TOP + 2.15, width=tile, height=1.3,
                 size=theme.label_size, color=theme.text)
    add_source_line(slide, citations.in_text(fact_ids_on(spec)), theme)


def fitting_size(characters: int, width: float) -> int:
    """The largest font size (points) at which this many characters fit on one line of `width` inches."""
    return int(width * 72 / (characters * CHAR_WIDTH))


def comparison_slide(slide, spec: Slide, theme: Theme, citations: Citations) -> None:
    """Title, then two columns side by side, each with a heading and its points."""
    add_title(slide, spec.title, theme)
    width = (theme.width - 2 * theme.margin - COLUMN_GAP) / 2
    for position, column in enumerate(spec.columns):
        left = theme.margin + position * (width + COLUMN_GAP)
        add_text(slide, column.heading, theme, left=left, top=BODY_TOP, width=width, height=0.5,
                 size=theme.body_size, color=theme.accent, bold=True)
        add_bullets(slide, column.bullets, theme, left=left, top=BODY_TOP + 0.65, width=width,
                    height=body_height(theme) - 0.65)
    add_source_line(slide, citations.in_text(fact_ids_on(spec)), theme)


# ---------------------------------------------------------------- references


def references_slides(presentation, citations: Citations, theme: Theme) -> None:
    """The reference list on as many slides as it needs, each titled "References (1 of 2)" etc."""
    list_slides(presentation, "References", citations.reference_list(), theme)


def image_credits_slides(presentation, deck: Deck, theme: Theme) -> None:
    """Who made each photo, its licence and where it came from: required by CC BY and CC BY-SA."""
    entries = []
    for number, slide in enumerate(deck.slides, start=1):
        if slide.picture:
            source = f" {slide.picture.page_url}" if slide.picture.page_url else ""
            entries.append(f"Slide {number}: {credit(slide.picture)}.{source}")
    list_slides(presentation, "Image credits", entries, theme)


def credit(picture: Picture) -> str:
    """ "Office worker" by A. Photographer, CC BY 4.0, via Wikimedia Commons """
    if picture.ai_generated:
        return f"AI-generated illustration of \u201c{picture.title}\u201d, made with {picture.library}"
    author = picture.creator or "author not named"
    return f"\u201c{picture.title}\u201d by {author}, {picture.licence}, via {picture.library}"


def list_slides(presentation, heading: str, entries: list[str], theme: Theme) -> None:
    """A list (references, image credits) on as many slides as it needs: "References (1 of 2)" etc."""
    if not entries:
        return
    pages = split_into_pages(entries, theme)
    for number, page in enumerate(pages, start=1):
        slide = presentation.slides.add_slide(title_only_layout(presentation))
        title = heading if len(pages) == 1 else f"{heading} ({number} of {len(pages)})"
        add_title(slide, title, theme)
        frame = add_text(slide, "", theme, left=theme.margin, top=BODY_TOP, width=theme.width - 2 * theme.margin,
                         height=body_height(theme), size=theme.reference_size, color=theme.text)
        for position, entry in enumerate(page):
            paragraph = frame.paragraphs[0] if position == 0 else frame.add_paragraph()
            add_reference(paragraph, entry, theme)


def split_into_pages(entries: list[str], theme: Theme) -> list[list[str]]:
    """Group references into slides, estimating each entry's lines from its length."""
    lines_per_slide = body_height(theme) * 72 / (theme.reference_size * LINE_SPACING)
    usable_width = theme.width - 2 * theme.margin - REFERENCE_INDENT
    characters_per_line = usable_width * 72 / (theme.reference_size * AVERAGE_CHAR)
    pages, page, used = [], [], 0.0
    for entry in entries:
        lines = ceil(len(plain(entry)) / characters_per_line) + 0.5   # + the space after each entry
        if page and used + lines > lines_per_slide:
            pages.append(page)
            page, used = [], 0.0
        page.append(entry)
        used += lines
    if page:
        pages.append(page)
    return pages


def add_reference(paragraph, entry: str, theme: Theme) -> None:
    """One reference, with the parts between *...* in italics (journal and book titles)."""
    for position, part in enumerate(entry.split("*")):
        if part:
            run = paragraph.add_run()
            run.text = part
            style_run(run, theme, theme.reference_size, theme.text, italic=(position % 2 == 1))
    paragraph.space_after = Pt(theme.reference_size * 0.5)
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
    for number, spec in enumerate(deck.slides, start=1):
        slide = presentation.slides.add_slide(title_only_layout(presentation))
        make_slide(slide, spec, theme, citations, folder, number)
        add_notes(slide, spec.notes, citations.entries_for(fact_ids_on(spec)))
    references_slides(presentation, citations, theme)
    image_credits_slides(presentation, deck, theme)
    list_notes_master(presentation)
    set_properties(presentation, deck)
    path.parent.mkdir(parents=True, exist_ok=True)
    presentation.save(path)
    return path


def make_slide(slide, spec: Slide, theme: Theme, citations: Citations, folder: Path, number: int) -> None:
    """Draw one slide according to its kind."""
    if spec.kind == "chart":
        chart_slide(slide, spec, theme, citations, folder / "visuals" / f"slide{number:02d}-chart.png")
    elif spec.kind == "diagram":
        diagram_slide(slide, spec, theme, citations, folder / "visuals" / f"slide{number:02d}-diagram.png")
    elif spec.kind == "image":
        image_slide(slide, spec, theme, citations, folder / "images", folder / "visuals" / f"slide{number:02d}-photo")
    elif spec.kind == "title":
        title_slide(slide, spec, theme)
    elif spec.kind == "section":
        section_slide(slide, spec, theme)
    elif spec.kind == "key_numbers":
        key_numbers_slide(slide, spec, theme, citations)
    elif spec.kind == "comparison":
        comparison_slide(slide, spec, theme, citations)
    else:  # agenda, bullets and takeaways share one layout
        bullets_slide(slide, spec, theme, citations)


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
    """Title, the diagram centred in the content area, and the citation line (if boxes cite facts)."""
    add_title(slide, spec.title, theme)
    render_diagram(spec.diagram, theme, image_path)
    picture = add_picture_fit(slide, image_path, left=theme.margin, top=BODY_TOP,
                              width=theme.width - 2 * theme.margin, height=body_height(theme), middle=True)
    steps = "; ".join(node.label + (f" ({node.detail})" if node.detail else "") for node in spec.diagram.nodes)
    set_alt_text(picture, f"{spec.diagram.type.capitalize()} diagram: {steps}")
    add_source_line(slide, citations.in_text(fact_ids_on(spec)), theme)


def image_slide(slide, spec: Slide, theme: Theme, citations: Citations, images: Path, edited: Path) -> None:
    """Title, the photo with its caption and credit, and the slide's points beside it (if any)."""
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
    picture = add_picture_fit(slide, filled, left=theme.margin, top=BODY_TOP,
                              width=space, height=photo_height, centre=not spec.bullets)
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
        gap = 0.5
        add_bullets(slide, spec.bullets, theme, left=theme.margin + photo_width + gap, top=BODY_TOP,
                    width=full_width - photo_width - gap, height=body_height(theme))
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
