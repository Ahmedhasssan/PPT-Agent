"""
Talks to the local models through Ollama on this Mac. Nothing here uses the internet.

Every call names a role ("clerk", "lead", ...) and config.toml says which model plays it.

Memory: the "resident" roles (small models) stay loaded. The other roles use big models,
and only one big model is loaded at a time: before a different big model answers, the
previous one is unloaded. Two big models together would overflow the Mac's memory.

Use it like this:
    llm.ask("clerk", "Rewrite this as a search query: ...")       -> text
    llm.structured("lead", "Plan a deck about ...", DeckPlan)     -> a DeckPlan object
    llm.chat("lead", messages, tools=[...])                        -> Reply (for tool use)
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from .config import Config

T = TypeVar("T", bound=BaseModel)

UNLOAD_WAIT_SECONDS = 90   # how long to wait for Ollama to free a model's memory

class LLMError(Exception):
    pass


@dataclass
class Reply:
    text: str                 # the answer, without the model's thinking
    thinking: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    message: dict = field(default_factory=dict)  # the reply in the form to add to `messages`
    tokens: int = 0
    truncated: bool = False   # True if the reply hit the token limit


def visible(text: str | None) -> str:
    """Remove a <think>...</think> section if a model leaves one in its answer."""
    text = text or ""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    if "<think>" in text:  # thinking that never finished
        text = text.split("<think>")[0]
    return text.strip()


def with_shape_described(messages: list[dict], schema: dict) -> list[dict]:
    """The same messages, with the JSON shape spelled out at the end of the last one."""
    last = dict(messages[-1])
    last["content"] = (f"{last['content']}\n\nAnswer with only a JSON object (no other text) that fits "
                       f"this JSON schema:\n{json.dumps(without_labels(schema))}")
    return messages[:-1] + [last]


def without_labels(schema):
    """The schema without pydantic's "title" labels ("NewTitle", "Slide", ...): a model reading the
    schema as text may copy such a label as its answer. Fields that are *named* title are kept."""
    if isinstance(schema, list):
        return [without_labels(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    cleaned = {}
    for key, value in schema.items():
        if key == "title" and isinstance(value, str):
            continue                                   # a label, not a field
        if key == "properties":
            cleaned[key] = {name: without_labels(field) for name, field in value.items()}
        else:
            cleaned[key] = without_labels(value)
    return cleaned


def json_part(text: str) -> str:
    """The JSON object in a reply, without ```json fences or words around it."""
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if 0 <= start < end else text


class LLM:
    def __init__(self, cfg: Config, *, transport: httpx.BaseTransport | None = None):
        """transport can be replaced in tests, so no real Ollama is needed."""
        self.cfg = cfg
        self.http = httpx.Client(base_url=cfg.ollama.url, timeout=cfg.ollama.timeout, transport=transport)
        self.big_model_loaded: str | None = None
        self.usage: dict[str, dict] = {}  # role -> calls, seconds, tokens, cut_off (see usage_lines)

    def model_for(self, role: str) -> str:
        if role not in self.cfg.models:
            raise LLMError(f"unknown role {role!r}")
        return self.cfg.models[role]

    def chat(self, role: str, messages: list[dict], *, schema: dict | None = None,
             tools: list[dict] | None = None, think: bool | None = None,
             temperature: float | None = None, max_tokens: int | None = None,
             timeout: float | None = None) -> Reply:
        """One model reply.

        schema:   a JSON schema the answer must follow
        tools:    tools the model may call (the caller runs them)
        think:    turn the model's thinking on or off (None = the model's default)
        max_tokens: longest reply allowed (default: ollama.max_tokens in config.toml); a model
                  that never stops is cut off here instead of running until the timeout
        timeout:  seconds to wait for this reply (default: ollama.timeout); a reply that takes
                  longer raises LLMError, so a stalled model costs minutes, not hours
        """
        model = self.model_for(role)
        is_resident = role in self.cfg.resident
        if not is_resident:
            self._make_room_for(model)

        options = {"num_ctx": self.cfg.ollama.context, "num_predict": max_tokens or self.cfg.ollama.max_tokens}
        if temperature is not None:
            options["temperature"] = temperature

        body = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": options,
            "keep_alive": "30m" if is_resident else "10m",  # how long Ollama keeps it loaded
        }
        json_in_prompt = schema is not None and role in self.cfg.ollama.json_in_prompt
        if json_in_prompt:   # describe the shape instead of enforcing it (see config.toml)
            body["messages"] = with_shape_described(messages, schema)
        elif schema is not None:
            body["format"] = schema
        if tools:
            body["tools"] = tools
        if think is not None:
            body["think"] = think

        started = time.time()
        data = self._post("/api/chat", body, model, timeout)
        self._count(role, time.time() - started, data)
        answer = data.get("message", {})
        tool_calls = answer.get("tool_calls") or []
        message = {"role": "assistant", "content": answer.get("content", "")}
        if tool_calls:
            message["tool_calls"] = tool_calls
        text = visible(answer.get("content"))
        if json_in_prompt:
            text = json_part(text)
        return Reply(
            text=text,
            thinking=answer.get("thinking", ""),
            tool_calls=tool_calls,
            message=message,
            tokens=data.get("eval_count", 0),
            truncated=data.get("done_reason") == "length",
        )

    def ask(self, role: str, prompt: str, *, system: str | None = None, **options) -> str:
        """A single question; returns the answer text."""
        return self.chat(role, self._messages(prompt, system), **options).text

    def structured(self, role: str, prompt: str, answer_type: type[T], *, system: str | None = None,
                   retries: int = 2, **options) -> T:
        """An answer that must fit answer_type (a pydantic model).

        Ollama is given the JSON schema, so the model can only produce that shape. If the result
        still fails validation (say a number out of range), the error is shown to the model and
        it tries again, up to `retries` more times.
        """
        messages = self._messages(prompt, system)
        schema = answer_type.model_json_schema()
        error = ""
        for _ in range(1 + retries):
            reply = self.chat(role, messages, schema=schema, **options)
            try:
                return answer_type.model_validate_json(reply.text)
            except ValidationError as e:
                error = str(e)
                messages.append(reply.message)
                messages.append({"role": "user", "content": f"That JSON is invalid:\n{error}\nReturn only corrected JSON."})
        raise LLMError(f"{self.model_for(role)} gave no valid {answer_type.__name__}: {error[:300]}")

    def unload(self, model: str) -> None:
        try:
            self.http.post("/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
        except httpx.HTTPError:
            pass
        if self.big_model_loaded == model:
            self.big_model_loaded = None

    def unload_all(self) -> None:
        """Unload every model Ollama holds, e.g. before the image model needs the memory."""
        for model in self.loaded_models():
            self.unload(model)
        self.big_model_loaded = None

    def unload_resident(self) -> None:
        """Unload the small models that normally stay loaded, to give a big model all the memory.
        (After an Ollama update the lead model grew from 22 to 29 GB; with the small models also
        loaded the Mac started swapping and writing became 25 times slower.)"""
        for role in self.cfg.resident:
            self.unload(self.model_for(role))

    def installed(self) -> dict[str, list[str]]:
        """Installed models and what each can do, e.g. {"qwen3.8:latest": ["completion", "vision", ...]}."""
        models = self.http.get("/api/tags", timeout=10).json()["models"]
        result = {}
        for m in models:
            details = self.http.post("/api/show", json={"model": m["name"]}, timeout=30).json()
            result[m["name"]] = details.get("capabilities", [])
        return result

    def close(self) -> None:
        self.http.close()

    def usage_lines(self) -> list[str]:
        """e.g. "reader   ornith:latest    9.8 min   95 calls   41,203 tokens   2 cut off" """
        lines = []
        for role, u in sorted(self.usage.items(), key=lambda item: -item[1]["seconds"]):
            cut = f"   {u['cut_off']} cut off" if u["cut_off"] else ""
            lines.append(f"{role:<8} {self.model_for(role):<18} {u['seconds'] / 60:5.1f} min  {u['calls']:4d} calls"
                         f"  {u['tokens']:8,d} tokens{cut}")
        return lines

    # ---------------------------------------------------------------- helpers

    def _count(self, role: str, seconds: float, data: dict) -> None:
        u = self.usage.setdefault(role, {"calls": 0, "seconds": 0.0, "tokens": 0, "cut_off": 0})
        u["calls"] += 1
        u["seconds"] += seconds
        u["tokens"] += data.get("eval_count", 0)
        u["cut_off"] += data.get("done_reason") == "length"

    def _make_room_for(self, model: str) -> None:
        """Before a big model answers, unload every other model in memory, including ones left
        loaded by earlier runs (Ollama keeps models for minutes after use). A 30 GB model next to
        another big one overflows the GPU's memory and runs many times slower."""
        if self.big_model_loaded == model:
            return
        others = [loaded for loaded in self.loaded_models() if loaded != model]
        for loaded in others:
            self.unload(loaded)
        self.wait_until_unloaded(others)
        self.big_model_loaded = model

    def unload_big(self) -> None:
        """Unload the big model in use (if any) and wait until it is gone, e.g. when a step that
        needed it is done and the next step only uses the small resident models."""
        if self.big_model_loaded:
            model = self.big_model_loaded
            self.unload(model)
            self.wait_until_unloaded([model])

    def wait_until_unloaded(self, models: list[str], seconds: float = UNLOAD_WAIT_SECONDS) -> bool:
        """Wait until Ollama no longer holds these models. Unloading usually takes a second, but a
        model can hang in "Stopping..." for minutes while still holding its memory; the next model
        then runs many times slower (this left a whole research step with empty answers).
        True if they are gone; False (with a warning) if they were still there after `seconds`."""
        deadline = time.time() + seconds
        while time.time() < deadline:
            if not set(models) & set(self.loaded_models()):
                return True
            time.sleep(1)
        print(f"  warning: Ollama is still unloading {', '.join(models)}; the next steps may be slow "
              f"(if this repeats, restart Ollama)")
        return False

    def loaded_models(self) -> list[str]:
        try:
            return [m["name"] for m in self.http.get("/api/ps", timeout=10).json().get("models", [])]
        except (httpx.HTTPError, ValueError):
            return []

    def _post(self, path: str, body: dict, model: str, timeout: float | None = None) -> dict:
        try:
            response = self.http.post(path, json=body, timeout=timeout or self.cfg.ollama.timeout)
        except httpx.TimeoutException:
            raise LLMError(f"{model} did not answer within {timeout or self.cfg.ollama.timeout:.0f} s") from None
        except httpx.HTTPError as e:
            raise LLMError(f"Ollama not reachable at {self.cfg.ollama.url}: {e}") from None
        if response.status_code != 200:
            raise LLMError(f"{model}: HTTP {response.status_code} {response.text[:300]}")
        return response.json()

    @staticmethod
    def _messages(prompt: str, system: str | None) -> list[dict]:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        return messages
