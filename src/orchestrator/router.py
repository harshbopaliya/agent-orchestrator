"""Routing: (a) answer directly, (b) send to one specialised agent, or (c) plan a DAG.

A cheap keyword classifier handles the clear cases for free. When it is ambiguous and a real
LLM is configured, a structured-output call (low effort) decides. The heuristic is also the
fallback if that call fails, so routing never takes the request down.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .cost import CostTracker
from .llm import LLMError, LLMProvider, LLMRequest, MockProvider
from .tools import extract_expression

AgentName = Literal["planner", "code", "search", "math", "vision"]

_SIGNALS: dict[str, re.Pattern] = {
    "code": re.compile(r"\b(code|function|python|javascript|sql|regex|implement|script|bug|refactor|class)\b", re.I),
    "search": re.compile(r"\b(search|look up|find|what is|what are|who|explain|define|docs?|according to)\b", re.I),
    "planner": re.compile(r"\b(plan|roadmap|steps to|strategy|how should i|schedule)\b", re.I),
    "vision": re.compile(r"\b(image|picture|photo|screenshot|diagram)\b", re.I),
}
_MULTI_STEP = re.compile(r"\b(and then|then|after that|finally)\b|;", re.I)


class Route(BaseModel):
    mode: Literal["direct", "single", "dag"]
    agent: AgentName | None = None
    reason: str = Field(..., max_length=300)

    @model_validator(mode="after")
    def _single_needs_agent(self) -> Route:
        if self.mode == "single" and self.agent is None:
            raise ValueError("single-agent routes must name an agent")
        return self


def classify(text: str, has_image: bool = False) -> list[str]:
    """Which agents' signals appear in `text` (ordered, deduplicated)."""
    hits = [name for name, rx in _SIGNALS.items() if rx.search(text)]
    if extract_expression(text):
        hits.append("math")
    if has_image and "vision" not in hits:
        hits.insert(0, "vision")
    return hits


def heuristic_route(query: str, has_image: bool = False) -> tuple[Route, bool]:
    """Return (route, confident)."""
    hits = classify(query, has_image)
    multi_step = bool(_MULTI_STEP.search(query))
    if has_image and not multi_step and set(hits) <= {"vision", "search"}:
        return Route(mode="single", agent="vision", reason="question about the attached image"), True
    if "math" in hits and not multi_step and set(hits) <= {"math", "search"}:
        return Route(mode="single", agent="math", reason="arithmetic expression found"), True
    if (multi_step and hits) or len(set(hits)) >= 2:
        return Route(mode="dag", reason=f"multi-step request touching {sorted(set(hits)) or 'several steps'}"), True
    if len(hits) == 1:
        return Route(mode="single", agent=hits[0], reason=f"keyword match: {hits[0]}"), True
    return Route(mode="direct", reason="no specialised capability needed"), False


ROUTER_SYSTEM = """You route user requests for a multi-agent system.
Agents: planner (make a plan), code (write code), search (facts from the internal knowledge base about
AI engineering), math (exact arithmetic), vision (questions about an attached image).
Choose mode "direct" for chit-chat or general questions one LLM call can answer, "single" with an agent
when exactly one capability is needed, and "dag" when the request needs several steps or capabilities."""


async def route(query: str, provider: LLMProvider, tracker: CostTracker, has_image: bool = False) -> Route:
    guess, confident = heuristic_route(query, has_image)
    if confident or isinstance(provider, MockProvider):
        return guess
    try:
        decided, usage = await provider.parse(
            LLMRequest(task="router", system=ROUTER_SYSTEM, prompt=f"Request: {query}\nImage attached: {has_image}",
                       max_tokens=1024, effort="low"),
            Route,
        )
        tracker.record("router", usage)
        return decided
    except LLMError:
        return guess
