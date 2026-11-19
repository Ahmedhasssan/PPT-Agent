import json
from types import SimpleNamespace

from PIL import Image

from pptagent import illustrations
from pptagent.illustrations import NEGATIVE, illustration_prompt, make_illustration
from pptagent.slides import ImageRequest

REQUEST = ImageRequest(query="office worker at a desk", caption="Trials reorganised the working week")


def test_prompt_and_negative_prompt_keep_text_out():
    prompt = illustration_prompt(REQUEST)
    assert "office worker at a desk" in prompt and "No text" in prompt
    assert "numbers" in NEGATIVE and "calendar" in NEGATIVE


class FakeLLM:
    """Reviews each illustration with the next prepared verdict; records memory clean-ups."""

    def __init__(self, *verdicts):
        self.verdicts, self.unloads = list(verdicts), 0

    def unload_all(self):
        self.unloads += 1

    def chat(self, role, messages, **kw):
        assert role == "eyes" and len(messages[0]["images"]) == 1
        return SimpleNamespace(text=json.dumps(self.verdicts.pop(0)))


def verdict(has_text=False, shows=True, professional=True):
    return {"shows_subject": shows, "has_text": has_text, "professional": professional, "reason": "checked"}


def fake_generate(prompt, path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 36), "white").save(path)
    return path


def test_text_in_the_picture_means_another_try(tmp_path, monkeypatch):
    monkeypatch.setattr(illustrations, "available", lambda: True)
    monkeypatch.setattr(illustrations, "generate", fake_generate)
    llm = FakeLLM(verdict(has_text=True), verdict())
    picture = make_illustration(llm, REQUEST, tmp_path, "slide03", log=lambda m: None)
    assert picture.ai_generated and picture.file == "slide03.png" and llm.unloads == 2


def test_gives_up_after_the_last_try_and_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(illustrations, "available", lambda: True)
    monkeypatch.setattr(illustrations, "generate", fake_generate)
    llm = FakeLLM(*[verdict(has_text=True)] * illustrations.MAX_TRIES)
    assert make_illustration(llm, REQUEST, tmp_path, "s", log=lambda m: None) is None
    assert not (tmp_path / "images" / "s.png").exists()


def test_not_installed_means_no_illustration(tmp_path, monkeypatch):
    monkeypatch.setattr(illustrations, "available", lambda: False)
    assert make_illustration(FakeLLM(), REQUEST, tmp_path, "s", log=lambda m: None) is None
