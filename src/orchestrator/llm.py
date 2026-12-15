"""LLM providers: Claude (Anthropic API) and a deterministic offline mock.

Every call streams text through an async `on_token` callback and returns token usage,
so the orchestrator can forward tokens to the user and charge each call to its agent.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

from pydantic import BaseModel

from .cost import Usage

TokenSink = Callable[[str], Awaitable[None]]
T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Base class. `retryable` says whether trying again can help."""

    retryable = False


class TransientLLMError(LLMError):
    retryable = True  # 429 / 5xx / network


class RefusalError(LLMError):
    retryable = False


@dataclass
class LLMRequest:
    task: str  # e.g. "agent:code", "synthesizer" — used for logging, cost and the mock
    system: str
    prompt: str
    max_tokens: int = 2048
    effort: str = "low"  # low | medium | high
    image: tuple[str, str] | None = None  # (media_type, base64)


@dataclass
class LLMResult:
    text: str
    usage: Usage


class LLMProvider(Protocol):
    name: str

    async def stream(self, req: LLMRequest, on_token: TokenSink) -> LLMResult: ...

    async def parse(self, req: LLMRequest, schema: type[T]) -> tuple[T, Usage]: ...


# ---- Claude -----------------------------------------------------------------------------
class ClaudeProvider:
    """Claude Opus 5.5 with server-side refusal fallbacks; effort is tuned per agent."""

    BETAS = ("server-side-fallback-2026-07-01",)

    def __init__(self, model: str = "claude-opus-5-5"):
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.AsyncAnthropic(max_retries=0)  # the orchestrator owns retries
        self.name = model

    def _content(self, req: LLMRequest) -> list[dict]:
        content: list[dict] = []
        if req.image:
            media_type, data = req.image
            content.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}})
        content.append({"type": "text", "text": req.prompt})
        return content

    def _translate(self, exc: Exception) -> LLMError:
        a = self._anthropic
        if isinstance(exc, (a.RateLimitError, a.InternalServerError, a.APIConnectionError)):
            return TransientLLMError(str(exc))
        return LLMError(str(exc))

    async def stream(self, req: LLMRequest, on_token: TokenSink) -> LLMResult:
        try:
            async with self.client.beta.messages.stream(
                model=self.name,
                max_tokens=req.max_tokens,
                system=req.system,
                messages=[{"role": "user", "content": self._content(req)}],
                output_config={"effort": req.effort},
                betas=list(self.BETAS),
                fallbacks="default",
            ) as stream:
                async for text in stream.text_stream:
                    await on_token(text)
                msg = await stream.get_final_message()
        except self._anthropic.APIError as exc:
            raise self._translate(exc) from exc
        if msg.stop_reason == "refusal":
            raise RefusalError("model declined the request")
        text = "".join(b.text for b in msg.content if b.type == "text")
        return LLMResult(text, Usage(msg.model, msg.usage.input_tokens, msg.usage.output_tokens))

    async def parse(self, req: LLMRequest, schema: type[T]) -> tuple[T, Usage]:
        try:
            msg = await self.client.beta.messages.parse(
                model=self.name,
                max_tokens=req.max_tokens,
                system=req.system,
                messages=[{"role": "user", "content": self._content(req)}],
                output_config={"effort": req.effort},
                output_format=schema,
                betas=list(self.BETAS),
                fallbacks="default",
            )
        except self._anthropic.APIError as exc:
            raise self._translate(exc) from exc
        if msg.stop_reason == "refusal" or msg.parsed_output is None:
            raise RefusalError("no structured output returned")
        return msg.parsed_output, Usage(msg.model, msg.usage.input_tokens, msg.usage.output_tokens)


# ---- Mock -------------------------------------------------------------------------------
def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class MockProvider:
    """Deterministic offline LLM.

    fail:  {task_substring: n} -> the first n matching calls raise TransientLLMError
    hang:  {task_substring: seconds} -> matching calls sleep (to trigger timeouts / kill-switch)
    """

    token_delay_s: float = 0.003
    fail: dict[str, int] = field(default_factory=dict)
    hang: dict[str, float] = field(default_factory=dict)
    name: str = "mock"
    calls: list[str] = field(default_factory=list)

    async def _faults(self, task: str) -> None:
        self.calls.append(task)
        for key, seconds in self.hang.items():
            if key in task:
                await asyncio.sleep(seconds)
        for key, remaining in list(self.fail.items()):
            if key in task and remaining > 0:
                self.fail[key] = remaining - 1
                raise TransientLLMError(f"injected transient failure for {task}")

    def _reply(self, req: LLMRequest) -> str:
        p = req.prompt
        if req.task == "agent:code":
            return "Here is a solution:\n```python\ndef solve(items):\n    return sorted(set(items))\n```\nIt removes duplicates and sorts in O(n log n)."
        if req.task == "agent:planner":
            return f"Plan: break '{p[:60]}' into independent steps, run them in parallel where possible, then combine."
        if req.task.startswith("agent:"):
            return f"{req.task.split(':')[1].title()} result: " + re.sub(r"\s+", " ", p)[:220]
        if req.task == "synthesizer":
            body = p.split("Results:", 1)[-1].strip()
            return "Combined answer: " + re.sub(r"\s+", " ", body)[:400]
        return "Answer: " + p[:200]

    async def stream(self, req: LLMRequest, on_token: TokenSink) -> LLMResult:
        await self._faults(req.task)
        text = self._reply(req)
        for word in re.findall(r"\S+\s*", text):
            await on_token(word)
            await asyncio.sleep(self.token_delay_s)
        return LLMResult(text, Usage(self.name, _approx_tokens(req.system + req.prompt), _approx_tokens(text)))

    async def parse(self, req: LLMRequest, schema: type[T]) -> tuple[T, Usage]:
        raise LLMError("mock provider has no structured output; callers use heuristics")
