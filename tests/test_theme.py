import pytest

from pptagent.theme import NEUTRAL, contrast_ratio

NORMAL_TEXT = 4.5   # WCAG AA for normal-size text


def test_contrast_ratio_extremes():
    assert contrast_ratio("000000", "FFFFFF") == pytest.approx(21)
    assert contrast_ratio("FFFFFF", "000000") == pytest.approx(21)   # order does not matter
    assert contrast_ratio("5B6370", "5B6370") == pytest.approx(1)


@pytest.mark.parametrize("foreground, background, where", [
    ("text", "background", "body text"),
    ("muted", "background", "subtitles, labels, citation lines"),
    ("accent", "background", "big numbers and accents"),
    ("background", "accent", "white text on the blue section slides"),
])
def test_neutral_theme_is_readable(foreground, background, where):
    ratio = contrast_ratio(getattr(NEUTRAL, foreground), getattr(NEUTRAL, background))
    assert ratio >= NORMAL_TEXT, f"{where}: contrast {ratio:.1f} is below {NORMAL_TEXT}"
