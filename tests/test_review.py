import json
from types import SimpleNamespace

from PIL import Image

from pptagent import review
from pptagent.review import visual_review, without_picture
from pptagent.slides import Deck, Slide

PICTURE = {"file": "s.jpg", "title": "Alarm clock", "creator": "", "licence": "CC0", "licence_url": "",
           "page_url": "", "library": "Openverse"}
POINT = {"text": "A cited point", "fact_ids": ["F1"]}


def deck(*slides):
    return Deck(title="T", audience="A", citation_style="APA", slides=[{"kind": "title", "title": "T"}, *slides])


class FakeEyes:
    def __init__(self, *answers):
        self.answers = list(answers)

    def chat(self, role, messages, **kw):
        assert role == "eyes" and len(messages[0]["images"]) == 1
        return SimpleNamespace(text=json.dumps({"problems": self.answers.pop(0)}))


def fake_render(tmp_path, count):
    def render(pptx, folder):
        folder.mkdir(parents=True, exist_ok=True)
        pictures = []
        for i in range(count):
            path = folder / f"slide.{i + 1:03d}.png"
            Image.new("RGB", (16, 9), "white").save(path)
            pictures.append(path)
        return pictures
    return render


def test_a_poorly_fitting_photo_is_removed_and_the_points_kept(tmp_path, monkeypatch):
    image_slide = {"kind": "image", "title": "Office work", "image": {"query": "office desk", "caption": "c"},
                   "picture": PICTURE, "bullets": [POINT, POINT]}
    monkeypatch.setattr(review, "render", fake_render(tmp_path, 2))
    eyes = FakeEyes([], [{"kind": "image_does_not_fit", "detail": "an alarm clock, not an office"}])
    new_deck, findings, ran = visual_review(eyes, deck(image_slide), tmp_path / "deck.pptx", tmp_path, log=lambda m: None)
    assert ran and [s.kind for s in new_deck.slides] == ["title", "bullets"]
    assert [(f.slide, f.kind, f.action) for f in findings] == [(2, "image_does_not_fit", "picture removed")]


def test_layout_problems_are_reported_not_changed(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "render", fake_render(tmp_path, 2))
    bullets = {"kind": "bullets", "title": "Points", "bullets": [POINT, POINT]}
    eyes = FakeEyes([], [{"kind": "text_overflow", "detail": "last point runs off the slide"}])
    new_deck, findings, ran = visual_review(eyes, deck(bullets), tmp_path / "deck.pptx", tmp_path, log=lambda m: None)
    assert ran and new_deck == deck(bullets) and findings[0].action == "reported"   # ran, even with nothing changed


def test_without_keynote_the_review_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "render", lambda pptx, folder: [])
    _, findings, ran = visual_review(FakeEyes(), deck(), tmp_path / "deck.pptx", tmp_path, log=lambda m: None)
    assert not ran and findings == []


def test_a_photo_only_slide_without_its_photo_is_left_out():
    slide = Slide(kind="image", title="Photo", image={"query": "q", "caption": "c"}, picture=PICTURE)
    assert without_picture(slide) is None


def test_report_lists_findings_and_pictures(tmp_path):
    from pptagent.factcheck import Claim, Finding
    from pptagent.review import VisualFinding, write_report
    image_slide = {"kind": "image", "title": "Office", "image": {"query": "q", "caption": "c"}, "picture": PICTURE}
    findings = [Finding(2, Claim("US Ireland revenue: 38 %", ["F1"], "point"), "unsupported", "not Ireland", action="removed")]
    visual = [VisualFinding(3, "text_overflow", "runs | off the slide")]
    path = write_report(tmp_path, deck(image_slide), findings, visual, True, {"checker": "ornith", "eyes": "qwen"})
    text = path.read_text()
    assert "1 claim(s) flagged: 1 removed" in text and "| 2 | unsupported | US Ireland revenue: 38 % |" in text
    assert "runs / off the slide" in text and "- Slide 2: Alarm clock (CC0, Openverse)" in text
