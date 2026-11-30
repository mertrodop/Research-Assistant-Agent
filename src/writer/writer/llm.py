"""Model interface. One call shape for every LLM step: `structured(schema, task, system, user)`
returns a validated pydantic object or raises. Implementations:

- OpenAICompatLLM: any OpenAI-compatible endpoint (OpenRouter by default, as the team uses).
- ScriptedLLM: replays fixed responses per task (tests).
- writer.offline.OfflinePolicy: deterministic stand-in that reads `ctx` (demo without a key).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from pydantic import BaseModel, ValidationError

from writer.config import LLMSettings

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class BudgetExceeded(LLMError):
    pass


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    by_task: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, task: str, prompt: int, completion: int) -> None:
        self.calls += 1
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.by_task[task] = self.by_task.get(task, 0) + prompt + completion


class BaseLLM:
    name = "base"

    def __init__(self, token_budget: int = 200_000):
        self.usage = Usage()
        self.token_budget = token_budget

    def check_budget(self) -> None:
        if self.usage.total >= self.token_budget:
            raise BudgetExceeded(f"token budget {self.token_budget} used up")

    def structured(self, schema: type[T], *, task: str, system: str, user: str,
                   ctx: dict[str, Any] | None = None) -> T:
        raise NotImplementedError


def _extract_json(text: str) -> str:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        return fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    return text[start:end + 1] if start != -1 and end > start else text


class OpenAICompatLLM(BaseLLM):
    name = "openai-compatible"

    def __init__(self, settings: LLMSettings, token_budget: int = 200_000):
        super().__init__(token_budget)
        from openai import OpenAI  # imported here so tests never need a key

        key = settings.api_key()
        if not key:
            raise LLMError(f"no API key: set one of {', '.join(settings.api_key_envs)} "
                           "in the environment or in src/writer/.env")
        self.s = settings
        self._last_call = 0.0
        self.client = OpenAI(base_url=settings.base_url, api_key=key, timeout=settings.timeout_s)
        self.name = f"{settings.model} @ {settings.base_url}"

    def structured(self, schema: type[T], *, task: str, system: str, user: str,
                   ctx: dict[str, Any] | None = None) -> T:
        schema_json = json.dumps(schema.model_json_schema())
        kwargs: dict[str, Any] = {}
        if self.s.json_mode == "schema":
            kwargs["response_format"] = {"type": "json_schema", "json_schema": {
                "name": schema.__name__, "schema": schema.model_json_schema(), "strict": False}}
        elif self.s.json_mode == "object":
            kwargs["response_format"] = {"type": "json_object"}
        if self.s.reasoning_effort and "openrouter.ai" in self.s.base_url:
            kwargs["extra_body"] = {"reasoning": {"effort": self.s.reasoning_effort}}
        system = (f"{system}\n\nReply with exactly one JSON object that matches this JSON "
                  f"schema, and nothing else:\n{schema_json}")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        last_error = ""
        for attempt in range(3):  # validation reflection: the error goes back to the model
            self.check_budget()
            text = self._call(messages, kwargs, task)
            try:
                return schema.model_validate_json(_extract_json(text))
            except (ValidationError, ValueError) as e:
                last_error = str(e)[:800]
                messages += [{"role": "assistant", "content": text},
                             {"role": "user", "content": "Your reply did not validate against "
                              f"the schema:\n{last_error}\nReply again with only the JSON object."}]
        raise LLMError(f"{task}: no valid {schema.__name__} after 3 attempts: {last_error}")

    def _call(self, messages: list[dict], kwargs: dict, task: str) -> str:
        max_tokens = self.s.max_tokens
        for _ in range(2):  # an empty reply cut by length: thinking used the budget; retry once
            content, finish = self._call_once(messages, kwargs, task, max_tokens)
            if content:
                return content
            if finish != "length":
                break
            max_tokens = min(4 * max_tokens, 16000)
        raise LLMError(f"{task}: empty reply (finish_reason={finish})")

    def _call_once(self, messages: list[dict], kwargs: dict, task: str,
                   max_tokens: int) -> tuple[str | None, str | None]:
        from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

        for attempt in range(4):  # transient errors: silent backoff, not the model's problem
            wait = self.s.min_interval_s - (time.monotonic() - self._last_call)
            if wait > 0:  # client-side throttle (free tier: 20 requests/min)
                time.sleep(wait)
            self._last_call = time.monotonic()
            try:
                resp = self.client.chat.completions.create(
                    model=self.s.model, messages=messages, temperature=self.s.temperature,
                    max_tokens=max_tokens, **kwargs)
                break
            except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as e:
                if isinstance(e, RateLimitError) and "per-day" in str(e).lower():
                    raise LLMError(f"{task}: daily request limit of the free tier reached "
                                   "(resets at 00:00 UTC)") from e
                if attempt == 3:
                    raise LLMError(f"{task}: {type(e).__name__}: {e}") from e
                time.sleep(min(60, 5 * 2 ** attempt) if isinstance(e, RateLimitError) else 2 ** attempt)
        u = resp.usage
        self.usage.add(task, getattr(u, "prompt_tokens", 0) or 0,
                       getattr(u, "completion_tokens", 0) or 0)
        return resp.choices[0].message.content, resp.choices[0].finish_reason


class ScriptedLLM(BaseLLM):
    """Replays responses per task, in order. A callable response gets (ctx) and returns one."""

    name = "scripted"

    def __init__(self, script: dict[str, list[Any]], token_budget: int = 200_000):
        super().__init__(token_budget)
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[tuple[str, dict]] = []

    def structured(self, schema: type[T], *, task: str, system: str, user: str,
                   ctx: dict[str, Any] | None = None) -> T:
        self.check_budget()
        self.calls.append((task, ctx or {}))
        queue = self.script.get(task)
        if not queue:
            raise LLMError(f"script has no response left for task '{task}'")
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Callable):  # type: ignore[arg-type]
            item = item(ctx or {})
        self.usage.add(task, len(system + user) // 4, 50)
        return item if isinstance(item, schema) else schema.model_validate(item)
