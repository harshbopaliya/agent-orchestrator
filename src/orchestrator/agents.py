"""Agent class hierarchy.

    BaseAgent (abstract: name, timeout, retry policy, run(ctx) -> str)
    ├── LLMAgent      streams an LLM completion; subclasses set prompt + effort
    │   ├── PlannerAgent   breaks a goal into steps          (effort: medium)
    │   ├── CodeAgent      writes code                       (effort: high)
    │   ├── SearchAgent    BM25 over the knowledge base, then summarises with citations
    │   └── VisionAgent    describes an attached image (needs an image)
    └── ToolAgent     deterministic, no LLM needed
        └── MathAgent      extracts the expression, evaluates it with a safe AST calculator

The retry / timeout / state-machine logic lives in the executor, not in the agents, so every
agent gets the same failure semantics for free.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from importlib.resources import files
from typing import ClassVar

from .cost import Usage
from .llm import LLMProvider, LLMRequest
from .tools import MathError, SearchIndex, extract_expression, safe_eval


class AgentError(Exception):
    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


@dataclass
class AgentContext:
    node_id: str
    query: str  # the user's original question
    task: str  # this node's instruction
    provider: LLMProvider
    emit: Callable[[dict], Awaitable[None]]
    record_usage: Callable[[Usage], None]
    inputs: dict[str, str] = field(default_factory=dict)  # outputs of successful dependencies
    failed_inputs: list[str] = field(default_factory=list)  # dependencies that failed
    image: tuple[dict, str] | None = None  # (info, base64)

    async def token(self, text: str) -> None:
        await self.emit({"type": "token", "node": self.node_id, "text": text})


class BaseAgent(ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    default_timeout_s: ClassVar[float] = 15.0
    default_max_retries: ClassVar[int] = 2

    def __init__(self, timeout_s: float | None = None, max_retries: int | None = None):
        self.timeout_s = timeout_s if timeout_s is not None else self.default_timeout_s
        self.max_retries = max_retries if max_retries is not None else self.default_max_retries

    @abstractmethod
    async def run(self, ctx: AgentContext) -> str: ...

    @staticmethod
    def context_block(ctx: AgentContext) -> str:
        parts = [f"[{k}]\n{v}" for k, v in ctx.inputs.items()]
        if ctx.failed_inputs:
            parts.append(f"(unavailable: steps {', '.join(ctx.failed_inputs)} failed)")
        return "\n\n".join(parts)


class LLMAgent(BaseAgent):
    system_prompt: ClassVar[str]
    effort: ClassVar[str] = "low"
    max_tokens: ClassVar[int] = 2048

    def build_prompt(self, ctx: AgentContext) -> str:
        ctx_block = self.context_block(ctx)
        prompt = f"Task: {ctx.task}"
        if ctx.task != ctx.query:
            prompt += f"\n(Overall user question: {ctx.query})"
        if ctx_block:
            prompt += f"\n\nResults from earlier steps:\n{ctx_block}"
        return prompt

    def attached_image(self, ctx: AgentContext) -> tuple[str, str] | None:
        return None  # only the vision agent sends the image (it is expensive in tokens)

    async def complete(self, ctx: AgentContext, prompt: str) -> str:
        req = LLMRequest(task=f"agent:{self.name}", system=self.system_prompt, prompt=prompt,
                         max_tokens=self.max_tokens, effort=self.effort, image=self.attached_image(ctx))
        result = await ctx.provider.stream(req, ctx.token)
        ctx.record_usage(result.usage)
        return result.text

    async def run(self, ctx: AgentContext) -> str:
        return await self.complete(ctx, self.build_prompt(ctx))


class ToolAgent(BaseAgent):
    """Agents that solve their task with deterministic tools."""

    default_max_retries = 0  # deterministic: retrying gives the same answer


class PlannerAgent(LLMAgent):
    name = "planner"
    description = "Turns a goal into an ordered, concrete plan."
    effort = "medium"
    system_prompt = "You are a planning agent. Produce a short numbered plan of concrete steps. No preamble."


class CodeAgent(LLMAgent):
    name = "code"
    description = "Writes or explains code."
    effort = "high"
    default_timeout_s = 25.0
    system_prompt = "You are a senior software engineer. Reply with working code in one fenced block, then at most two sentences."


class SearchAgent(LLMAgent):
    name = "search"
    description = "Looks facts up in the local knowledge base and answers with citations."
    system_prompt = (
        "Answer the task using only the search results. Cite results like [kb:id]. "
        "If the results don't answer it, say so in one sentence."
    )

    def __init__(self, index: SearchIndex | None = None, **kw):
        super().__init__(**kw)
        self.index = index or SearchIndex.from_jsonl(files("orchestrator").joinpath("data/kb.jsonl"))

    async def run(self, ctx: AgentContext) -> str:
        hits = self.index.search(ctx.task, k=3)
        await ctx.emit({"type": "tool", "node": ctx.node_id, "tool": "kb_search",
                        "results": [{"id": d.id, "title": d.title, "score": s} for d, s in hits]})
        if not hits:
            text = "No matching documents in the knowledge base."
            await ctx.token(text)
            return text
        results = "\n".join(f"[kb:{d.id}] {d.title}: {d.text}" for d, _ in hits)
        return await self.complete(ctx, f"{self.build_prompt(ctx)}\n\nSearch results:\n{results}")


class VisionAgent(LLMAgent):
    name = "vision"
    description = "Describes or answers questions about an attached image."
    system_prompt = "You are a vision agent. Describe what is relevant to the task in the image, briefly."

    def attached_image(self, ctx: AgentContext) -> tuple[str, str] | None:
        return (ctx.image[0]["media_type"], ctx.image[1]) if ctx.image else None

    async def run(self, ctx: AgentContext) -> str:
        if ctx.image is None:
            raise AgentError("vision agent needs an attached image", retryable=False)
        info = ctx.image[0]
        dims = f"{info.get('width', '?')}x{info.get('height', '?')} {info['format']}"
        return await self.complete(ctx, f"{self.build_prompt(ctx)}\n(Attached image: {dims})")


class MathAgent(ToolAgent):
    name = "math"
    description = "Evaluates arithmetic exactly with a sandboxed calculator."

    async def run(self, ctx: AgentContext) -> str:
        expr = extract_expression(ctx.task)
        if expr is None:
            raise AgentError(f"no arithmetic expression found in: {ctx.task!r}")
        await ctx.emit({"type": "tool", "node": ctx.node_id, "tool": "calculator", "expression": expr})
        try:
            value = safe_eval(expr)
        except MathError as exc:
            raise AgentError(f"could not evaluate {expr!r}: {exc}") from exc
        pretty = f"{value:,.6g}" if isinstance(value, float) else f"{value:,}"
        text = f"{expr} = {pretty}"
        await ctx.token(text)
        return text


AGENT_TYPES: dict[str, type[BaseAgent]] = {
    cls.name: cls for cls in (PlannerAgent, CodeAgent, SearchAgent, MathAgent, VisionAgent)
}


def default_agents(**overrides: dict) -> dict[str, BaseAgent]:
    """Instantiate one of each agent; `overrides={"search": {"timeout_s": 1}}`."""
    return {name: cls(**overrides.get(name, {})) for name, cls in AGENT_TYPES.items()}
