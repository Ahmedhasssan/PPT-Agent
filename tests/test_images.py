import io
import json
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from pptagent.egress import Egress
from pptagent.images import Candidate, download, find_images, find_picture, is_free, plain_text
from pptagent.slides import Deck, ImageRequest


@pytest.mark.parametrize("licence, free", [
    ("Public domain", True), ("CC0", True), ("CC BY 4.0", True), ("CC BY-SA 3.0", True), ("cc by-sa", True),
    ("CC BY-NC 4.0", False), ("CC BY-ND 2.0", False), ("CC BY-NC-SA 4.0", False), ("All rights reserved", False),
])
def test_only_free_licences(licence, free):
    assert is_free(licence) is free


def test_plain_text_strips_html():
    assert plain_text('<bdi><a href="x">Marjory Collins</a></bdi> &amp; team') == "Marjory Collins & team"


def jpeg_with_gps(width=1600, height=900):
    photo = Image.new("RGB", (width, height), "white")
    exif = Image.Exif()
    exif[0x8825] = {2: (51, 30, 0)}          # a GPS block, like a phone photo
    exif[0x010F] = "PhoneMaker"              # camera make
    buffer = io.BytesIO()
    photo.save(buffer, "JPEG", exif=exif)
    return buffer.getvalue()


def egress_serving(cfg, data):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=data))
    egress = Egress(cfg, resolver=lambda host: ["93.184.215.14"], transport=transport)
    egress.register(["https://upload.wikimedia.org/photo.jpg"])
    return egress


CANDIDATE = Candidate(image_url="https://upload.wikimedia.org/photo.jpg", page_url="https://commons.wikimedia.org/x",
                      title="Office", creator="A. Photographer", licence="CC BY 4.0", licence_url="", width=4000,
                      library="Wikimedia Commons")


def test_download_removes_hidden_data_and_limits_size(cfg, tmp_path):
    path = download(egress_serving(cfg, jpeg_with_gps(4000, 3000)), CANDIDATE, tmp_path / "p.jpg")
    saved = Image.open(path)
    assert max(saved.size) == 2000 and len(saved.getexif()) == 0


class FakeEyes:
    def __init__(self, number):
        self.number = number

    def chat(self, role, messages, **kw):
        assert role == "eyes" and len(messages[0]["images"]) == 1
        return SimpleNamespace(text=json.dumps({"number": self.number, "reason": "fits"}))


REQUEST = ImageRequest(query="office", caption="An office")


def test_the_chosen_photo_is_kept_with_its_credit(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr("pptagent.images.find_candidates", lambda egress, query, log=print: [CANDIDATE])
    picture = find_picture(FakeEyes(1), egress_serving(cfg, jpeg_with_gps()), REQUEST, tmp_path, "slide03", log=lambda m: None)
    assert picture.file == "slide03.jpg" and picture.creator == "A. Photographer" and picture.licence == "CC BY 4.0"
    assert sorted(p.name for p in (tmp_path / "images").iterdir()) == ["slide03.jpg"]


def test_when_nothing_fits_no_files_are_left(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr("pptagent.images.find_candidates", lambda egress, query, log=print: [CANDIDATE])
    assert find_picture(FakeEyes(0), egress_serving(cfg, jpeg_with_gps()), REQUEST, tmp_path, "s", log=lambda m: None) is None
    assert list((tmp_path / "images").iterdir()) == []


def test_image_slides_without_a_photo_become_bullets_or_are_left_out(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr("pptagent.images.find_picture", lambda *a, **k: None)
    monkeypatch.setattr("pptagent.images.make_illustration", lambda *a, **k: None)
    point = {"text": "A point", "fact_ids": ["F1"]}
    deck = Deck(title="T", audience="A", citation_style="APA", slides=[
        {"kind": "title", "title": "T"},
        {"kind": "image", "title": "With points", "image": REQUEST.model_dump(), "bullets": [point, point]},
        {"kind": "image", "title": "Photo only", "image": REQUEST.model_dump()}])
    result = find_images(None, None, deck, tmp_path, log=lambda m: None)
    assert [(s.kind, s.title) for s in result.slides] == [("title", "T"), ("bullets", "With points")]
