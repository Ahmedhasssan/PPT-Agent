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

import time
from dataclasses import dataclass, field
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from .config import Config

T = TypeVar("T", bound=BaseModel)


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
             temperature: float | None = None, max_tokens: int | None = None) -> Reply:
        """One model reply.

        schema:   a JSON schema the answer must follow
        tools:    tools the model may call (the caller runs them)
        think:    turn the model's thinking on or off (None = the model's default)
        max_tokens: longest reply allowed (default: ollama.max_tokens in config.toml); a model
                  that never stops is cut off here instead of running until the timeout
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
        if schema is not None:
            body["format"] = schema
        if tools:
            body["tools"] = tools
        if think is not None:
            body["think"] = think

        started = time.time()
        data = self._post("/api/chat", body, model)
        self._count(role, time.time() - started, data)
        answer = data.get("message", {})
        tool_calls = answer.get("tool_calls") or []
        message = {"role": "assistant", "content": answer.get("content", "")}
        if tool_calls:
            message["tool_calls"] = tool_calls
        return Reply(
            text=visible(answer.get("content")),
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
        """Unload the big model that is loaded now, if it is a different one."""
        if self.big_model_loaded and self.big_model_loaded != model:
            self.unload(self.big_model_loaded)
        self.big_model_loaded = model

    def _post(self, path: str, body: dict, model: str) -> dict:
        try:
            response = self.http.post(path, json=body)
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
