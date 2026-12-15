"""The orchestrator: route → (plan) → run agents as a DAG → synthesise, streaming throughout.

Guarantees
- Streaming: every agent's tokens are forwarded as they arrive (tagged with the node id), and
  the final answer streams too, so the user sees progress even while agents are chained.
- Back-pressure: events go through a bounded asyncio.Queue. If the client reads slowly,
  producers wait instead of buffering without limit.
- Per-agent timeout + retries with exponential backoff and jitter (retryable errors only).
  If a retried node had already streamed tokens, a `node_retry` event tells the client to
  discard that node's partial text.
- Partial failure: a node runs if at least one dependency succeeded (and is told which ones
  failed); it is SKIPPED only when all its dependencies failed. The answer says what is missing.
- Kill-switch: the whole request is bounded (default 30 s) and optionally by a cost budget.
  On trip, running agents are cancelled and the completed results are returned as a partial answer.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from .agents import AgentContext, AgentError, BaseAgent, default_agents
from .cost import BudgetExceeded, CostTracker
from .llm import LLMError, LLMProvider, LLMRequest
from .planner import Plan, PlanNode, make_plan
from .router import Route, route
from .state import AgentRun, State


@dataclass
class OrchestratorConfig:
    kill_after_s: float = 30.0
    max_cost_usd: float | None = None
    queue_size: int = 64
    backoff_base_s: float = 0.25
    backoff_max_s: float = 4.0
    agent_overrides: dict[str, dict] = field(default_factory=dict)  # e.g. {"code": {"timeout_s": 5}}


SYNTH_SYSTEM = (
    "Combine the step results into one clear answer to the user's request. Use only the results given. "
    "If some steps failed, answer with what is available and say briefly what is missing."
)


class Orchestrator:
    def __init__(self, provider: LLMProvider, config: OrchestratorConfig | None = None,
                 agents: dict[str, BaseAgent] | None = None):
        self.provider = provider
        self.config = config or OrchestratorConfig()
        self.agents = agents or default_agents(**self.config.agent_overrides)

    # ---- public API -----------------------------------------------------------------
    async def run(self, query: str, image: tuple[dict, str] | None = None) -> AsyncIterator[dict]:
        """Yield events: route, plan?, node_start, tool, token, node_retry, node_end, killed?, done."""
        queue: asyncio.Queue = asyncio.Queue(maxsize=self.config.queue_size)
        driver = asyncio.create_task(self._drive(query, image, queue.put))
        try:
            while True:
                getter = asyncio.ensure_future(queue.get())
                done, _ = await asyncio.wait({getter, driver}, return_when=asyncio.FIRST_COMPLETED)
                if getter in done:
                    event = getter.result()
                    yield event
                    if event["type"] == "done":
                        return
                else:
                    getter.cancel()
                    driver.result()  # re-raise an unexpected crash in the driver
                    while not queue.empty():  # drain what the driver left before finishing
                        event = queue.get_nowait()
                        yield event
                        if event["type"] == "done":
                            return
                    return
        finally:
            if not driver.done():
                driver.cancel()  # client went away: stop all agent work
                await asyncio.gather(driver, return_exceptions=True)

    async def answer(self, query: str, image: tuple[dict, str] | None = None) -> dict:
        """Non-streaming convenience: run to completion and return the `done` event."""
        result: dict = {}
        async for ev in self.run(query, image):
            if ev["type"] == "done":
                result = ev
        return result

    # ---- driver -----------------------------------------------------------------------
    async def _drive(self, query: str, image, emit) -> None:
        started = time.perf_counter()
        tracker = CostTracker(self.config.max_cost_usd)
        runs: dict[str, AgentRun] = {}
        outputs: dict[str, str] = {}
        status, kill_reason, answer = "complete", None, ""
        decision: Route | None = None

        try:
            async with asyncio.timeout(self.config.kill_after_s):
                decision = await route(query, self.provider, tracker, has_image=image is not None)
                await emit({"type": "route", **decision.model_dump()})

                if decision.mode == "direct":
                    answer = await self._synthesize(query, {}, [], tracker, emit, direct=True)
                else:
                    if decision.mode == "single":
                        plan = Plan(nodes=[PlanNode(id=f"s1_{decision.agent}", agent=decision.agent, task=query)])
                    else:
                        plan = await make_plan(query, self.provider, tracker, has_image=image is not None)
                    await emit({"type": "plan", "nodes": [n.model_dump() for n in plan.nodes]})
                    await self._run_dag(plan, query, image, runs, outputs, tracker, emit)

                    failed = [r.node_id for r in runs.values() if not r.state.ok]
                    if decision.mode == "single" and not failed:
                        answer = next(iter(outputs.values()))  # already streamed; no extra LLM call
                    elif not outputs:
                        answer = "Sorry, every step failed: " + "; ".join(
                            f"{r.node_id} ({r.state.value}: {r.error})" for r in runs.values())
                    else:
                        answer = await self._synthesize(query, outputs, failed, tracker, emit)
        except TimeoutError:
            status, kill_reason = "killed", f"time limit of {self.config.kill_after_s:g}s exceeded"
        except BudgetExceeded as exc:
            status, kill_reason = "killed", str(exc)

        if status == "killed":
            await emit({"type": "killed", "reason": kill_reason})
            answer = self._partial_answer(runs, outputs)
        elif any(not r.state.ok for r in runs.values()):
            status = "partial"

        await emit({
            "type": "done",
            "status": status,
            "kill_reason": kill_reason,
            "route": decision.model_dump() if decision else None,
            "answer": answer,
            "nodes": [r.to_dict() for r in runs.values()],
            "cost": tracker.summary(),
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        })

    # ---- DAG scheduling ----------------------------------------------------------------
    async def _run_dag(self, plan: Plan, query, image, runs, outputs, tracker, emit) -> None:
        pending = {n.id: n for n in plan.nodes}
        for n in plan.nodes:
            runs[n.id] = AgentRun(n.id, n.agent)
        tasks: dict[asyncio.Task, str] = {}
        finished: set[str] = set()  # nodes whose task (incl. its node_end event) is complete
        try:
            while pending or tasks:
                for nid, node in list(pending.items()):
                    if not all(d in finished for d in node.depends_on):
                        continue
                    del pending[nid]
                    ok = [d for d in node.depends_on if runs[d].state.ok]
                    failed = [d for d in node.depends_on if not runs[d].state.ok]
                    if node.depends_on and not ok:
                        runs[nid].to(State.SKIPPED, f"all dependencies failed: {failed}")
                        await emit({"type": "node_end", **runs[nid].to_dict()})
                        finished.add(nid)
                        continue
                    ctx = AgentContext(
                        node_id=nid, query=query, task=node.task, provider=self.provider, emit=emit,
                        record_usage=lambda u, a=node.agent: tracker.record(f"agent:{a}", u),
                        inputs={d: outputs[d] for d in ok}, failed_inputs=failed, image=image,
                    )
                    task = asyncio.create_task(self._run_node(self.agents[node.agent], runs[nid], ctx, outputs, emit))
                    tasks[task] = nid
                if not tasks:
                    break
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for t in done:
                    finished.add(tasks.pop(t))
                    t.result()  # propagates BudgetExceeded (a kill-switch), nothing else escapes
        finally:
            for t in tasks:
                t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            for r in runs.values():
                if not r.state.terminal:
                    r.to(State.CANCELLED, "cancelled by kill-switch")

    async def _run_node(self, agent: BaseAgent, run: AgentRun, ctx: AgentContext, outputs: dict, emit) -> None:
        await emit({"type": "node_start", "node": run.node_id, "agent": run.agent, "task": ctx.task,
                    "depends_on_failed": ctx.failed_inputs})
        for attempt in range(agent.max_retries + 1):
            run.to(State.RUNNING)
            try:
                async with asyncio.timeout(agent.timeout_s):
                    out = await agent.run(ctx)
            except TimeoutError:
                err, retryable, final = f"timed out after {agent.timeout_s:g}s", True, State.TIMED_OUT
            except (LLMError, AgentError) as exc:
                err, retryable, final = str(exc), exc.retryable, State.FAILED
            except BudgetExceeded:
                raise
            except Exception as exc:
                err, retryable, final = f"{type(exc).__name__}: {exc}", False, State.FAILED
            else:
                run.output = out
                outputs[run.node_id] = out
                run.to(State.SUCCEEDED)
                await emit({"type": "node_end", **run.to_dict()})
                return

            if retryable and attempt < agent.max_retries:
                run.to(State.RETRYING, err)
                delay = min(self.config.backoff_max_s, self.config.backoff_base_s * 2**attempt)
                delay *= 0.5 + random.random()  # full jitter keeps retries from synchronising
                await emit({"type": "node_retry", "node": run.node_id, "attempt": attempt + 1,
                            "error": err, "retry_in_s": round(delay, 3), "discard_partial_output": True})
                await asyncio.sleep(delay)
                continue
            run.to(final, err)
            await emit({"type": "node_end", **run.to_dict()})
            return

    # ---- answer -----------------------------------------------------------------------
    async def _synthesize(self, query, outputs: dict[str, str], failed: list[str], tracker, emit,
                          direct: bool = False) -> str:
        if direct:
            system, prompt = "You are a helpful assistant. Answer concisely.", query
        else:
            results = "\n\n".join(f"[{k}]\n{v}" for k, v in outputs.items())
            missing = f"\nFailed steps: {', '.join(failed)}" if failed else ""
            system, prompt = SYNTH_SYSTEM, f"User request: {query}{missing}\n\nResults:\n{results}"

        async def on_token(text: str) -> None:
            await emit({"type": "token", "node": "answer", "text": text})

        task = "direct" if direct else "synthesizer"
        for attempt in range(2):
            try:
                result = await self.provider.stream(LLMRequest(task=task, system=system, prompt=prompt), on_token)
                tracker.record(task, result.usage)
                return result.text
            except LLMError as exc:
                if not exc.retryable or attempt == 1:
                    break
                await emit({"type": "node_retry", "node": "answer", "attempt": 1, "error": str(exc),
                            "retry_in_s": 0.0, "discard_partial_output": True})
        # synthesis failed: fall back to the raw step results rather than nothing
        return self._partial_answer({}, outputs)

    @staticmethod
    def _partial_answer(runs: dict[str, AgentRun], outputs: dict[str, str]) -> str:
        if not outputs:
            return "No results were completed before the request was stopped."
        lines = ["Partial results:"] + [f"- [{k}] {v.strip()}" for k, v in outputs.items()]
        missing = [r.node_id for r in runs.values() if not r.state.ok]
        if missing:
            lines.append(f"Not completed: {', '.join(missing)}")
        return "\n".join(lines)
