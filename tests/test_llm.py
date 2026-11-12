import json

import httpx
from pydantic import BaseModel

from pptagent.llm import LLM, visible


class Plan(BaseModel):
    title: str
    slides: int


def fake_ollama(replies: list[str], log: list[dict]):
    def handler(req):
        body = json.loads(req.content)
        log.append({"path": req.url.path, **body})
        if req.url.path == "/api/generate":  # unload
            return httpx.Response(200, json={})
        return httpx.Response(200, json={"message": {"role": "assistant", "content": replies.pop(0)},
                                         "eval_count": 5, "done_reason": "stop"})
    return httpx.MockTransport(handler)


def test_structured_retries_with_the_validation_error(cfg):
    log = []
    llm = LLM(cfg, transport=fake_ollama(['{"title": "X"}', '{"title": "X", "slides": 9}'], log))
    plan = llm.structured("lead", "plan it", Plan)
    assert plan == Plan(title="X", slides=9)
    assert log[0]["format"]["title"] == "Plan"            # the schema constrains the output
    assert "invalid" in log[1]["messages"][-1]["content"]  # the error is fed back


def test_big_models_are_loaded_one_at_a_time(cfg):
    log = []
    llm = LLM(cfg, transport=fake_ollama(["a", "b", "c", "d"], log))
    llm.ask("lead", "x")
    llm.ask("clerk", "x")    # resident: does not unload the big model
    llm.ask("eyes", "x")     # a different big model: the lead model is unloaded first
    llm.ask("eyes", "x")
    unloads = [e["model"] for e in log if e["path"] == "/api/generate"]
    assert unloads == [cfg.models["lead"]]
    chats = [e for e in log if e["path"] == "/api/chat"]
    assert chats[1]["keep_alive"] == "30m" and chats[0]["keep_alive"] == "10m"


def test_visible_strips_thinking():
    assert visible("<think>hmm</think>\nAnswer") == "Answer"
    assert visible("partial <think>never closed") == "partial"


def test_every_call_has_a_token_cap(cfg):
    log = []
    llm = LLM(cfg, transport=fake_ollama(["a", "b"], log))
    llm.ask("clerk", "x")
    llm.ask("clerk", "x", max_tokens=300)
    caps = [e["options"]["num_predict"] for e in log if e["path"] == "/api/chat"]
    assert caps == [cfg.ollama.max_tokens, 300]
