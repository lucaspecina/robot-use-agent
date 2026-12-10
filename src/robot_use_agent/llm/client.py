"""The connection to the model that writes the code.

Any OpenAI-compatible chat endpoint works (Azure Foundry in our case: set
OPENAI_BASE_URL, OPENAI_API_KEY, RUA_MODEL in `.env`). This module only does
three things the agent loop shouldn't care about:

- retrying when the endpoint is busy (HTTP 429) or flaky (5xx, timeouts),
- counting tokens, so every episode knows what it cost,
- turning the reply into a plain dataclass,
- speaking either of OpenAI's two APIs (see below).

Two APIs. The agent loop keeps its history in the Chat Completions shape (user /
assistant / tool messages). PyRUA-Lean sent exactly that, with reasoning on. But
Azure refuses tools + reasoning on Chat Completions for gpt-6-astra ("To use
function tools, use /v1/responses or set reasoning_effort to 'none'", seen
2026-11-20), and reasoning off would be a much weaker planner. So with
api="responses" we translate the same history into Responses API items on every
call. Like PyRUA-Lean, the model's reasoning is not sent back: each request is the
visible conversation only.
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string, as the model wrote it


@dataclass
class Reply:
    text: str
    tool_calls: list[ToolCall]
    raw_message: dict  # what goes back into the conversation history
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    seconds: float


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    seconds: float = 0.0
    retries: int = 0
    history: list[dict] = field(default_factory=list)

    def add(self, reply: Reply) -> None:
        self.calls += 1
        self.prompt_tokens += reply.prompt_tokens
        self.completion_tokens += reply.completion_tokens
        self.reasoning_tokens += reply.reasoning_tokens
        self.seconds += reply.seconds
        self.history.append({
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
            "reasoning_tokens": reply.reasoning_tokens,
            "seconds": round(reply.seconds, 2),
        })


class LLMClient:
    def __init__(
        self,
        model: str | None = None,
        max_completion_tokens: int = 8192,
        reasoning_effort: str | None = "high",
        timeout_s: float = 3600.0,
        max_wait_s: float = 1800.0,
        extra_body: dict | None = None,
        api: str = "responses",
    ):
        if api not in ("chat", "responses"):
            raise ValueError("api must be 'chat' or 'responses'")
        self.api = api
        self.model = model or os.environ["RUA_MODEL"]
        self.max_completion_tokens = max_completion_tokens
        self.reasoning_effort = reasoning_effort
        self.max_wait_s = max_wait_s  # give up after waiting this long across retries
        self.extra_body = extra_body or {}
        self.client = OpenAI(timeout=timeout_s, max_retries=0)  # we retry ourselves
        self.usage = Usage()

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Reply:
        if self.api == "responses":
            return self._call(self.client.responses.create, self._responses_kwargs(messages, tools),
                              self._parse_responses)
        return self._call(self.client.chat.completions.create, self._chat_kwargs(messages, tools),
                          self._parse_chat)

    def _chat_kwargs(self, messages, tools) -> dict:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": self.max_completion_tokens,
        }
        if tools:
            kwargs["tools"] = tools
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body

        return kwargs

    def _responses_kwargs(self, messages, tools) -> dict:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": to_responses_input(messages),
            "max_output_tokens": self.max_completion_tokens,
            "store": False,
        }
        if tools:
            kwargs["tools"] = [{"type": "function", **t["function"]} for t in tools]
        if self.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        return kwargs

    def _call(self, create, kwargs, parse) -> Reply:
        waited = 0.0
        attempt = 0
        while True:
            start = time.monotonic()
            try:
                response = create(**kwargs)
                break
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                error = exc
            except APIStatusError as exc:
                if exc.status_code < 500:
                    raise  # a 400 is our bug (bad request), retrying won't help
                error = exc
            attempt += 1
            self.usage.retries += 1
            # exponential backoff with jitter, capped at 60 s per wait
            delay = min(60.0, 2.0 ** min(attempt, 6)) * (0.5 + random.random())
            waited += delay + (time.monotonic() - start)
            if waited > self.max_wait_s:
                raise RuntimeError(f"endpoint unavailable after {waited:.0f}s: {error}") from error
            time.sleep(delay)
        reply = parse(response, time.monotonic() - start)
        self.usage.add(reply)
        return reply

    @staticmethod
    def _parse_chat(response, seconds: float) -> Reply:
        message = response.choices[0].message
        tool_calls = [
            ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments or "{}")
            for tc in (message.tool_calls or [])
        ]
        usage = response.usage
        details = getattr(usage, "completion_tokens_details", None)
        return Reply(
            text=message.content or "",
            tool_calls=tool_calls,
            raw_message=message.model_dump(exclude_none=True),
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            reasoning_tokens=(getattr(details, "reasoning_tokens", 0) or 0) if details else 0,
            seconds=seconds,
        )

    @staticmethod
    def _parse_responses(response, seconds: float) -> Reply:
        texts, calls = [], []
        for item in response.output:
            if item.type == "message":
                texts += [c.text for c in item.content if getattr(c, "type", "") == "output_text"]
            elif item.type == "function_call":
                calls.append(ToolCall(id=item.call_id, name=item.name,
                                      arguments=item.arguments or "{}"))
        usage = response.usage
        details = getattr(usage, "output_tokens_details", None)
        return Reply(
            text="\n".join(texts),
            tool_calls=calls,
            raw_message={"output_types": [i.type for i in response.output]},
            prompt_tokens=usage.input_tokens if usage else 0,
            completion_tokens=usage.output_tokens if usage else 0,
            reasoning_tokens=(getattr(details, "reasoning_tokens", 0) or 0) if details else 0,
            seconds=seconds,
        )


def to_responses_input(messages: list[dict]) -> list[dict]:
    """Chat Completions history -> Responses API input items."""
    items: list[dict] = []
    for m in messages:
        role = m["role"]
        if role == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"],
                          "output": m["content"]})
            continue
        content = m.get("content")
        if role == "assistant":
            if content:
                items.append({"role": "assistant",
                              "content": [{"type": "output_text", "text": content}]})
            for tc in m.get("tool_calls") or []:
                items.append({"type": "function_call", "call_id": tc["id"],
                              "name": tc["function"]["name"],
                              "arguments": tc["function"]["arguments"]})
            continue
        parts = []
        if isinstance(content, str):
            parts.append({"type": "input_text", "text": content})
        else:
            for part in content or []:
                if part["type"] == "text":
                    parts.append({"type": "input_text", "text": part["text"]})
                elif part["type"] == "image_url":
                    parts.append({"type": "input_image", "image_url": part["image_url"]["url"]})
        items.append({"role": role, "content": parts})
    return items
