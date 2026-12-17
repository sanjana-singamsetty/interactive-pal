"""Thin wrapper around any OpenAI-compatible chat endpoint (Ollama, LM Studio, vLLM, hosted APIs)."""
from __future__ import annotations

import json
import re
from typing import Iterator, Protocol

import config

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class ChatClient(Protocol):
    def chat(self, messages: list[dict], *, model: str | None = None,
             temperature: float = 0.8, max_tokens: int = 700) -> str: ...

    # Optional: clients that can stream also have
    # stream(messages, *, model=None, temperature=0.8, max_tokens=700) -> Iterator[str]


class ThinkFilter:
    """Hides a <think>...</think> block at the start of a streamed reply."""

    def __init__(self):
        self.buffer, self.state = "", "start"  # start -> thinking -> writing

    def feed(self, chunk: str) -> str:
        if self.state == "writing":
            return chunk
        self.buffer += chunk
        if self.state == "start":
            head = self.buffer.lstrip()
            if head.lower().startswith("<think>"):
                self.state = "thinking"
            elif len(head) >= 7 or (head and not "<think>".startswith(head.lower())):
                self.state, out, self.buffer = "writing", self.buffer.lstrip(), ""
                return out
            else:
                return ""
        if self.state == "thinking" and "</think>" in self.buffer.lower():
            idx = self.buffer.lower().index("</think>") + len("</think>")
            self.state, out, self.buffer = "writing", self.buffer[idx:].lstrip(), ""
            return out
        return ""


def clean(text: str) -> str:
    """Drop reasoning blocks that some models (Qwen 3.x) put in the reply."""
    text = _THINK_RE.sub("", text or "")
    if "</think>" in text:  # opening tag was cut off
        text = text.split("</think>", 1)[1]
    return text.strip()


def parse_json(text: str):
    """Pull the first JSON object or array out of a model reply."""
    text = clean(text)
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    pairs = sorted((("{", "}"), ("[", "]")),
                   key=lambda pair: text.find(pair[0]) if pair[0] in text else len(text))
    for opener, closer in pairs:
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"No JSON found in: {text[:200]!r}")


def detect_backend(base_url: str, setting: str = "auto") -> str:
    """Which kind of server we talk to: ollama, llamacpp or openai (anything else)."""
    if setting and setting != "auto":
        return setting
    return "ollama" if ":11434" in base_url else "openai"


def request_extras(backend: str, thinking: str) -> dict:
    """Server-specific fields sent with every request.

    llama.cpp: `cache_prompt` keeps the prompt's KV cache in its slot so the next request only
    processes the new tokens (it is the default, but we ask explicitly), and Qwen's thinking is
    switched off through the chat template. Ollama reuses the cache on its own; its settings live
    on the server (see the README). Plain OpenAI-style servers get only `reasoning_effort`.
    """
    extras = {}
    if backend == "llamacpp":
        extras["cache_prompt"] = True
        if thinking == "none":
            extras["chat_template_kwargs"] = {"enable_thinking": False}
    elif thinking != "default":
        extras["reasoning_effort"] = thinking
    return extras


def cache_usage(obj) -> tuple[int, int] | None:
    """(prompt tokens, of which reused from the KV cache) from a reply or final stream chunk.

    llama.cpp reports `timings.cache_n` / `timings.prompt_n`; OpenAI-style servers report
    `usage.prompt_tokens_details.cached_tokens`. Ollama reports neither, so this returns None.
    """
    extra = getattr(obj, "model_extra", None) or {}
    timings = extra.get("timings") if isinstance(extra, dict) else None
    if isinstance(timings, dict) and "cache_n" in timings:
        cached, fresh = int(timings.get("cache_n") or 0), int(timings.get("prompt_n") or 0)
        return cached + fresh, cached
    usage = getattr(obj, "usage", None)
    details = getattr(usage, "prompt_tokens_details", None) if usage else None
    cached = getattr(details, "cached_tokens", None) if details else None
    if usage is not None and cached is not None:
        return int(usage.prompt_tokens or 0), int(cached)
    return None


class CacheStats:
    """Running count of how much of each prompt the server read from its KV cache."""

    def __init__(self):
        self.calls = self.prompt_tokens = self.cached_tokens = 0
        self.last: tuple[int, int] | None = None

    def add(self, pair: tuple[int, int] | None) -> None:
        if pair is None:
            return
        self.calls += 1
        self.prompt_tokens += pair[0]
        self.cached_tokens += pair[1]
        self.last = pair

    def summary(self) -> str:
        if not self.calls:
            return ""
        share = 100 * self.cached_tokens / max(1, self.prompt_tokens)
        last = f" Last reply: {self.last[1]:,} of {self.last[0]:,} prompt tokens reused." if self.last else ""
        return f"KV cache reused {share:.0f}% of prompt tokens over {self.calls} calls.{last}"


class OpenAICompatClient:
    def __init__(self, base_url: str = config.LLM_BASE_URL, api_key: str = config.LLM_API_KEY,
                 model: str = config.LLM_MODEL, backend: str = config.LLM_BACKEND):
        from openai import OpenAI

        self._client = OpenAI(base_url=base_url, api_key=api_key, max_retries=1, timeout=900)
        self.model = model
        self.backend = detect_backend(base_url, backend)
        self._extra = request_extras(self.backend, config.THINKING)
        self._usage_in_stream = True  # ask for usage on the last streamed chunk
        self.cache_stats = CacheStats()

    def _create(self, **kwargs):
        stream = kwargs.get("stream")
        if stream and self._usage_in_stream:
            kwargs["stream_options"] = {"include_usage": True}
        try:
            return self._client.chat.completions.create(extra_body=self._extra or None, **kwargs)
        except Exception as exc:
            # A server that doesn't know one of the optional fields: drop them and try once more.
            text = str(exc).lower()
            if not any(word in text for word in ("reasoning", "cache_prompt", "chat_template",
                                                 "stream_options", "unrecognized")):
                raise
            self._extra, self._usage_in_stream = {}, False
            kwargs.pop("stream_options", None)
            return self._client.chat.completions.create(**kwargs)

    def chat(self, messages, *, model=None, temperature=0.8, max_tokens=700) -> str:
        resp = self._create(model=model or self.model, messages=messages,
                            temperature=temperature, max_tokens=max_tokens)
        self.cache_stats.add(cache_usage(resp))
        return clean(resp.choices[0].message.content or "")

    def stream(self, messages, *, model=None, temperature=0.8, max_tokens=700) -> Iterator[str]:
        """Yield the reply a few words at a time, with any thinking block hidden."""
        chunks = self._create(model=model or self.model, messages=messages,
                              temperature=temperature, max_tokens=max_tokens, stream=True)
        think = ThinkFilter()
        usage = None
        for chunk in chunks:
            usage = cache_usage(chunk) or usage
            if not chunk.choices:
                continue
            text = think.feed(chunk.choices[0].delta.content or "")
            if text:
                yield text
        self.cache_stats.add(usage)

    def list_models(self) -> list[str]:
        return sorted(m.id for m in self._client.models.list().data)

    def ping(self) -> tuple[bool, str]:
        try:
            ids = self.list_models()
        except Exception as exc:  # connection refused, bad URL, tunnel down
            return False, f"Can't reach the model server: {exc}"
        if self.model not in ids:
            return False, f"Server is up but '{self.model}' isn't pulled. Available: {', '.join(ids) or 'none'}"
        return True, "Connected"
