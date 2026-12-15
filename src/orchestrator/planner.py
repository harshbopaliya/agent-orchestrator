"""DAG planning: decompose a request into agent steps with dependencies, then validate it."""

from __future__ import annotations

import re
from collections import deque

from pydantic import BaseModel, Field

from .cost import CostTracker
from .llm import LLMError, LLMProvider, LLMRequest, MockProvider
from .router import AgentName, classify

MAX_NODES = 6


class PlanNode(BaseModel):
    id: str = Field(..., pattern=r"^[a-z0-9_]{1,24}$")
    agent: AgentName
    task: str = Field(..., min_length=1, max_length=500)
    depends_on: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    nodes: list[PlanNode] = Field(..., min_length=1, max_length=MAX_NODES)


class InvalidPlan(ValueError):
    pass


def topological_order(plan: Plan) -> list[str]:
    """Kahn's algorithm; raises InvalidPlan on unknown deps, duplicates or cycles."""
    ids = [n.id for n in plan.nodes]
    if len(set(ids)) != len(ids):
        raise InvalidPlan("duplicate node ids")
    indeg = {n.id: 0 for n in plan.nodes}
    children: dict[str, list[str]] = {n.id: [] for n in plan.nodes}
    for n in plan.nodes:
        for d in n.depends_on:
            if d not in indeg:
                raise InvalidPlan(f"{n.id} depends on unknown node {d}")
            if d == n.id:
                raise InvalidPlan(f"{n.id} depends on itself")
            indeg[n.id] += 1
            children[d].append(n.id)
    queue = deque(i for i in ids if indeg[i] == 0)
    order = []
    while queue:
        i = queue.popleft()
        order.append(i)
        for c in children[i]:
            indeg[c] -= 1
            if indeg[c] == 0:
                queue.append(c)
    if len(order) != len(ids):
        raise InvalidPlan("plan has a cycle")
    return order


def heuristic_plan(query: str, has_image: bool = False) -> Plan:
    """'A and B, then C' -> A ∥ B → C. Each part goes to the agent its keywords suggest."""
    stages = [s for s in re.split(r"\b(?:and then|then|after that|finally)\b|;", query, flags=re.I) if s and s.strip()]
    nodes: list[PlanNode] = []
    prev: list[str] = []
    for stage in stages:
        parts = [p.strip(" ,.") for p in re.split(r",\s*and\b|\band\b(?=\s+(?:write|find|search|compute|calculate|plan|explain|describe|look))", stage, flags=re.I)]
        current = []
        for part in filter(None, parts):
            if len(nodes) >= MAX_NODES:
                break
            hits = classify(part, has_image and not nodes)
            agent = hits[0] if hits else "search"
            node_id = f"s{len(nodes) + 1}_{agent}"
            nodes.append(PlanNode(id=node_id, agent=agent, task=part, depends_on=list(prev)))
            current.append(node_id)
        prev = current or prev
    return Plan(nodes=nodes or [PlanNode(id="s1_search", agent="search", task=query)])


PLANNER_SYSTEM = f"""You decompose a request into at most {MAX_NODES} steps for these agents:
planner, code, search (internal AI-engineering knowledge base), math (exact arithmetic), vision (attached image).
Give each step a short snake_case id, one agent, a self-contained task, and depends_on listing the ids
whose output it needs. Steps without dependencies run in parallel, so only add a dependency when the
output is really needed."""


async def make_plan(query: str, provider: LLMProvider, tracker: CostTracker, has_image: bool = False) -> Plan:
    plan = None
    if not isinstance(provider, MockProvider):
        try:
            plan, usage = await provider.parse(
                LLMRequest(task="planner", system=PLANNER_SYSTEM, prompt=f"Request: {query}\nImage attached: {has_image}",
                           max_tokens=4096, effort="medium"),
                Plan,
            )
            tracker.record("planner", usage)
            topological_order(plan)
        except (LLMError, InvalidPlan):
            plan = None  # fall back to the heuristic rather than failing the request
    plan = plan or heuristic_plan(query, has_image)
    topological_order(plan)
    return plan
