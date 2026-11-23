"""
The look of the deck: page size, fonts, colours, text sizes and spacing, in one place.

The builder reads every visual choice from a Theme, so changing the look (or adding a
brand theme later) never means touching the builder. Sizes are inches and points;
colours are hex codes without "#".
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Theme:
    # page: 16:9 widescreen, PowerPoint's default
    width: float = 40 / 3   # inches: exactly 13⅓, PowerPoint's "Widescreen" size
    height: float = 7.5
    margin: float = 0.6     # space kept clear on every edge

    # fonts: Arial is installed on every Mac and Windows computer, so text never reflows
    heading_font: str = "Arial"
    body_font: str = "Arial"

    # colours
    background: str = "FFFFFF"  # white
    text: str = "1F2328"        # near-black: softer than pure black, still high contrast
    muted: str = "5B6370"       # grey for subtitles, labels and citation lines
    accent: str = "1F5FAD"      # one blue for emphasis: big numbers, section slides, the title rule
    rule: str = "D0D4DA"        # light grey for thin lines and dividers
    tint: str = "EAF1FB"        # very light blue behind cards, columns and number tiles

    # text sizes in points
    title_size: int = 32        # slide titles
    deck_title_size: int = 40   # the title slide
    subtitle_size: int = 24     # the subtitle on the title slide
    body_size: int = 20         # bullets: 18 is the usual minimum for reading across a room
    number_size: int = 54       # big numbers on key_numbers slides
    label_size: int = 16        # labels under big numbers, column headings
    source_size: int = 10       # the citation line at the bottom of a slide
    reference_size: int = 12    # the reference list (made smaller, down to 9, to fit on one slide)


NEUTRAL = Theme()


# ---------------------------------------------------------------- readability

def contrast_ratio(color_a: str, color_b: str) -> float:
    """How readable one colour is on the other, from 1 (identical) to 21 (black on white).
    WCAG asks for at least 4.5 for normal text and 3 for large text."""
    lighter = max(luminance(color_a), luminance(color_b))
    darker = min(luminance(color_a), luminance(color_b))
    return (lighter + 0.05) / (darker + 0.05)


def luminance(color: str) -> float:
    """How bright a colour looks to the eye, from 0 (black) to 1 (white)."""
    red, green, blue = (int(color[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return 0.2126 * linear(red) + 0.7152 * linear(green) + 0.0722 * linear(blue)


def linear(channel: float) -> float:
    """Undo the screen's brightness curve (sRGB gamma), so brightness can be added up."""
    if channel <= 0.03928:
        return channel / 12.92
    return ((channel + 0.055) / 1.055) ** 2.4
