import pytest
from PIL import Image

from pptagent.editing import crop_box, crop_to_fill


def test_a_wide_photo_loses_equal_strips_at_the_sides():
    assert crop_box(2000, 1000, 1.0) == (500, 0, 1500, 1000)


def test_a_tall_photo_keeps_more_of_the_top():
    left, top, right, bottom = crop_box(1000, 2000, 1.0)        # 1000 px must go: 300 from the top, 700 below
    assert (left, top, right, bottom) == (0, 300, 1000, 1300)


def test_the_right_shape_is_left_alone():
    assert crop_box(1600, 900, 16 / 9) == (0, 0, 1600, 900)


@pytest.mark.parametrize("suffix", [".jpg", ".png"])
def test_crop_to_fill_saves_a_copy_with_the_new_shape(tmp_path, suffix):
    source = tmp_path / f"photo{suffix}"
    Image.new("RGB", (1200, 1600), "grey").save(source)
    result = crop_to_fill(source, 7 / 4, tmp_path / "out" / f"photo{suffix}")
    with Image.open(result) as picture:
        assert abs(picture.width / picture.height - 7 / 4) < 0.01
    assert source.exists()                                        # the original is kept
