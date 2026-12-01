import json

import httpx
from pydantic import BaseModel

from pptagent.llm import LLM, visible


class Plan(BaseModel):
    title: str
    slides: int


def fake_ollama(replies: list[str], log: list[dict], loaded: list[str] | None = None):
    def handler(req):
        if req.url.path == "/api/ps":   # what Ollama has in memory
            return httpx.Response(200, json={"models": [{"name": name} for name in (loaded or [])]})
        body = json.loads(req.content)
        log.append({"path": req.url.path, **body})
        if req.url.path == "/api/generate":  # unload: like Ollama, forget the model
            if loaded is not None and body.get("model") in loaded:
                loaded.remove(body["model"])
            return httpx.Response(200, json={})
        return httpx.Response(200, json={"message": {"role": "assistant", "content": replies.pop(0)},
                                         "eval_count": 5, "done_reason": "stop"})
    return httpx.MockTransport(handler)


def test_structured_retries_with_the_validation_error(cfg):
    log = []
    llm = LLM(cfg, transport=fake_ollama(['{"title": "X"}', '{"title": "X", "slides": 9}'], log))
    plan = llm.structured("reader", "plan it", Plan)   # a role with enforced JSON (see config json_in_prompt)
    assert plan == Plan(title="X", slides=9)
    assert log[0]["format"]["title"] == "Plan"            # the schema constrains the output
    assert "invalid" in log[1]["messages"][-1]["content"]  # the error is fed back


def test_big_models_are_loaded_one_at_a_time(cfg):
    log = []
    loaded = []
    llm = LLM(cfg, transport=fake_ollama(["a", "b", "c", "d"], log, loaded))
    llm.ask("lead", "x")
    llm.ask("clerk", "x")    # resident: does not unload the big model
    loaded[:] = [cfg.models["lead"], cfg.models["clerk"]]
    llm.ask("eyes", "x")     # a different big model: everything else in memory is unloaded first
    llm.ask("eyes", "x")     # same model again: nothing to unload
    unloads = [e["model"] for e in log if e["path"] == "/api/generate"]
    assert sorted(unloads) == sorted([cfg.models["lead"], cfg.models["clerk"]])
    chats = [e for e in log if e["path"] == "/api/chat"]
    assert chats[1]["keep_alive"] == "30m" and chats[0]["keep_alive"] == "10m"


def test_models_left_by_earlier_runs_are_unloaded(cfg):
    log = []
    llm = LLM(cfg, transport=fake_ollama(["a"], log, loaded=["some-other-model:30b"]))
    llm.ask("lead", "x")
    assert [e["model"] for e in log if e["path"] == "/api/generate"] == ["some-other-model:30b"]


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



def test_unload_resident_unloads_the_small_models(cfg):
    log = []
    llm = LLM(cfg, transport=fake_ollama([], log))
    llm.unload_resident()
    assert sorted(e["model"] for e in log if e["path"] == "/api/generate") == sorted(cfg.models[r] for r in cfg.resident)



def test_json_in_prompt_roles_get_the_shape_described_not_enforced(cfg):
    log = []
    llm = LLM(cfg, transport=fake_ollama(['Sure! ```json\n{"title": "X", "slides": 3}\n```'], log))
    plan = llm.structured("lead", "plan it", Plan)
    assert plan == Plan(title="X", slides=3)
    assert "format" not in log[0] and "fits this JSON schema" in log[0]["messages"][-1]["content"]


def test_other_roles_keep_enforced_json(cfg):
    log = []
    llm = LLM(cfg, transport=fake_ollama(['{"title": "X", "slides": 3}'], log))
    llm.structured("reader", "plan it", Plan)
    assert log[0]["format"]["title"] == "Plan"



def test_a_stalled_reply_becomes_an_error(cfg):
    import pytest
    from pptagent.llm import LLMError

    def stall(request):
        raise httpx.ReadTimeout("no answer", request=request)

    llm = LLM(cfg, transport=httpx.MockTransport(stall))
    with pytest.raises(LLMError, match="did not answer within 5 s"):
        llm.chat("clerk", [{"role": "user", "content": "x"}], timeout=5)



def test_schema_labels_are_dropped_but_title_fields_kept():
    from pptagent.llm import without_labels
    schema = {"title": "NewTitle", "type": "object",
              "properties": {"title": {"title": "Title", "type": "string"}}, "required": ["title"]}
    assert without_labels(schema) == {"type": "object", "properties": {"title": {"type": "string"}},
                                      "required": ["title"]}


def test_a_model_stuck_unloading_is_waited_for_then_reported(cfg, capsys):
    stuck = ["qwen3.8:latest"]

    def handler(req):   # Ollama that never lets go of the model ("Stopping...")
        if req.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": name} for name in stuck]})
        return httpx.Response(200, json={})
    llm = LLM(cfg, transport=httpx.MockTransport(handler))
    assert llm.wait_until_unloaded(stuck, seconds=0.1) is False
    assert "still unloading qwen3.8:latest" in capsys.readouterr().out
