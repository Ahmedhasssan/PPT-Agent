import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from pptagent import server


class FakeService:
    """Records added jobs instead of running pptagent make."""

    def __init__(self, tmp_path):
        self.jobs, self.tmp_path = {}, tmp_path

    def add(self, topic, audience="", slides=0, style="", depth=""):
        job = server.Job("abc123", topic, audience, slides, style, status="done",
                         deck=str(self.tmp_path / "run" / "deck.pptx"))
        Path(job.deck).parent.mkdir(parents=True)
        Path(job.deck).write_bytes(b"PK fake pptx")
        self.jobs[job.id] = job
        return job


@pytest.fixture
def running(tmp_path):
    service = FakeService(tmp_path)
    http = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(service, "secret"))
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_address[1]}", service
    http.shutdown()


def call(url, method="GET", body=None, key="secret"):
    request = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body else None,
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_requests_need_the_key(running):
    base, _ = running
    assert call(f"{base}/decks/abc123", key="wrong")[0] == 401


def test_a_deck_can_be_asked_for_followed_and_downloaded(running):
    base, service = running
    status, body = call(f"{base}/decks", "POST", {"topic": "Solar power", "slides": 99, "style": "IEEE"})
    assert status == 202 and json.loads(body)["id"] == "abc123"
    job = service.jobs["abc123"]
    assert (job.topic, job.slides, job.style) == ("Solar power", 0, "IEEE")    # 99 slides is out of range
    assert json.loads(call(f"{base}/decks/abc123")[1])["status"] == "done"
    assert call(f"{base}/decks/abc123/file") == (200, b"PK fake pptx")


def test_bad_requests(running):
    base, _ = running
    assert call(f"{base}/decks", "POST", {"audience": "x"})[0] == 400
    assert call(f"{base}/decks/nope")[0] == 404


def test_the_same_request_again_gets_the_same_job(monkeypatch):
    monkeypatch.setattr(server.threading, "Thread", lambda **kw: type("T", (), {"start": lambda self: None})())
    service = server.DeckService()
    first = service.add("Solar power", "students", 12, "IEEE")
    assert service.add("Solar power", "students", 12, "IEEE") is first          # waiting: same job
    first.status, first.finished = "done", server.time.time()
    assert service.add("Solar power", "students", 12, "IEEE") is first          # just finished: same deck
    first.finished -= 11 * 60
    assert service.add("Solar power", "students", 12, "IEEE") is not first      # an hour later: a new deck
    assert service.add("Wind power", "students", 12, "IEEE") is not first


def test_the_tool_reads_any_slide_number():
    import importlib.util
    spec = importlib.util.spec_from_file_location("tool", server.PROJECT / "openwebui" / "ppt_agent_tool.py")
    tool = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(tool)
    except ModuleNotFoundError:        # aiohttp is only installed inside Open WebUI
        pytest.skip("aiohttp not installed here")
    assert [tool.whole_number(v) for v in (12, "12", "12.0", " 15 slides", "", None, "many")] == [12, 12, 12, 15, 0, 0, 0]
