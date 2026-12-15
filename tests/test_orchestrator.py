import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from orchestrator.api import create_app
from orchestrator.executor import Orchestrator, OrchestratorConfig
from orchestrator.llm import MockProvider


def make(provider=None, **cfg) -> Orchestrator:
    cfg.setdefault("backoff_base_s", 0.01)
    return Orchestrator(provider or MockProvider(token_delay_s=0.0), OrchestratorConfig(**cfg))


async def collect(orch: Orchestrator, query: str) -> list[dict]:
    return [ev async for ev in orch.run(query)]


def run(orch, query):
    events = asyncio.run(collect(orch, query))
    return events, events[-1]


def test_single_math_agent_needs_no_llm():
    events, done = run(make(), "What is 12% of 250?")
    assert done["status"] == "complete"
    assert done["answer"] == "12/100*250 = 30"
    assert done["cost"]["total_usd"] == 0  # the calculator answered: zero LLM tokens
    assert [e["type"] for e in events][:3] == ["route", "plan", "node_start"]


def test_direct_route_streams_answer_tokens():
    events, done = run(make(), "hello there!")
    tokens = [e for e in events if e["type"] == "token"]
    assert tokens and all(t["node"] == "answer" for t in tokens)
    assert done["route"]["mode"] == "direct" and done["cost"]["by_component"]["direct"]["calls"] == 1


def test_dag_streams_every_agent_then_answer_and_tracks_cost():
    events, done = run(make(), "explain what BM25 is and explain what HNSW is, then write python code comparing them")
    assert done["status"] == "complete"
    streamed_nodes = {e["node"] for e in events if e["type"] == "token"}
    assert {n["node"] for n in done["nodes"]} <= streamed_nodes and "answer" in streamed_nodes
    comps = done["cost"]["by_component"]
    assert set(comps) == {"agent:search", "agent:code", "synthesizer"}
    assert done["cost"]["total_usd"] == pytest.approx(sum(c["usd"] for c in comps.values()), abs=1e-6)
    # the code step started only after both search steps finished
    order = [e["node"] for e in events if e["type"] in ("node_start", "node_end")]
    code = next(n["node"] for n in done["nodes"] if n["agent"] == "code")
    assert order.index(code) > max(i for i, n in enumerate(order) if n != code)


def test_independent_agents_run_in_parallel():
    slow = MockProvider(token_delay_s=0.0, hang={"agent:search": 0.3})
    t0 = time.perf_counter()
    _, done = run(make(slow), "explain what BM25 is and explain what HNSW is")
    assert done["status"] == "complete"
    assert time.perf_counter() - t0 < 0.55  # two 0.3 s searches overlapped, not 0.6 s+


def test_transient_failure_is_retried_and_partial_text_discarded():
    flaky = MockProvider(token_delay_s=0.0, fail={"agent:code": 2})
    events, done = run(make(flaky), "Write a python function to dedupe a list")
    retries = [e for e in events if e["type"] == "node_retry"]
    assert len(retries) == 2 and all(r["discard_partial_output"] for r in retries)
    node = done["nodes"][0]
    assert node["state"] == "succeeded" and node["attempts"] == 3
    assert node["history"] == ["running", "retrying", "running", "retrying", "running", "succeeded"]


def test_partial_result_when_one_branch_fails():
    broken = MockProvider(token_delay_s=0.0, fail={"agent:search": 99})  # search always fails
    _, done = run(make(broken), "explain what BM25 is and write python code for a tokenizer")
    states = {n["agent"]: n["state"] for n in done["nodes"]}
    assert states == {"search": "failed", "code": "succeeded"}
    assert done["status"] == "partial"
    assert "Combined answer" in done["answer"]  # the synthesizer still answered with what it had


def test_downstream_skipped_only_when_all_dependencies_fail():
    broken = MockProvider(token_delay_s=0.0, fail={"agent:search": 99})
    _, done = run(make(broken), "explain what BM25 is, then write python code for it")
    states = [n["state"] for n in done["nodes"]]
    assert states == ["failed", "skipped"] and done["status"] == "partial"


def test_per_agent_timeout():
    slow = MockProvider(token_delay_s=0.0, hang={"agent:code": 5})
    orch = make(slow, agent_overrides={"code": {"timeout_s": 0.1, "max_retries": 1}})
    _, done = run(orch, "Write a python function to dedupe a list")
    node = done["nodes"][0]
    assert node["state"] == "timed_out" and node["attempts"] == 2


def test_kill_switch_cancels_and_returns_partial_results():
    slow = MockProvider(token_delay_s=0.0, hang={"agent:code": 10})
    orch = make(slow, kill_after_s=0.5)
    t0 = time.perf_counter()
    events, done = run(orch, "explain what BM25 is and write python code for a tokenizer")
    assert time.perf_counter() - t0 < 2.0
    assert any(e["type"] == "killed" for e in events)
    assert done["status"] == "killed"
    states = {n["agent"]: n["state"] for n in done["nodes"]}
    assert states == {"search": "succeeded", "code": "cancelled"}
    assert done["answer"].startswith("Partial results:") and "Not completed" in done["answer"]


def test_cost_budget_kill_switch():
    _, done = run(make(max_cost_usd=0.000001), "explain what BM25 is and write python code for a tokenizer")
    assert done["status"] == "killed" and "budget" in done["kill_reason"]


class CountingProvider(MockProvider):
    """Counts tokens the agents managed to hand to the orchestrator."""

    produced: int = 0

    async def stream(self, req, on_token):
        async def counted(text):
            await on_token(text)
            self.produced += 1

        return await super().stream(req, counted)


def test_back_pressure_bounded_queue():
    async def scenario(queue_size):
        provider = CountingProvider(token_delay_s=0.0)
        orch = make(provider, queue_size=queue_size)
        gen = orch.run("explain what BM25 is and write python code for a tokenizer")
        await anext(gen)
        await asyncio.sleep(0.2)  # the consumer stalls
        during_stall = provider.produced
        rest = [ev async for ev in gen]
        return during_stall, provider.produced, rest[-1]["type"]

    stalled, total, last = asyncio.run(scenario(queue_size=4))
    assert last == "done"
    assert stalled <= 4 < total  # producers blocked once the queue was full
    unbounded_stall, _, _ = asyncio.run(scenario(queue_size=10_000))
    assert unbounded_stall > stalled  # without a bound, agents race ahead of the client


def test_client_disconnect_stops_work():
    async def scenario():
        provider = MockProvider(token_delay_s=0.01)
        orch = make(provider)
        gen = orch.run("explain what BM25 is and write python code for a tokenizer")
        async for ev in gen:
            if ev["type"] == "token":
                break
        await gen.aclose()  # client went away
        n = len(provider.calls)
        await asyncio.sleep(0.2)
        return n, len(provider.calls)

    before, after = asyncio.run(scenario())
    assert before == after  # no new LLM calls (e.g. the synthesizer) after the disconnect


def test_sse_api():
    client = TestClient(create_app(make()))
    assert client.get("/healthz").json()["provider"] == "mock"
    assert {a["name"] for a in client.get("/v1/agents").json()} == {"planner", "code", "search", "math", "vision"}
    r = client.post("/v1/query", json={"query": "What is 7 times 6?"})
    events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
    assert events[-1]["type"] == "done" and events[-1]["answer"] == "7 * 6 = 42"
    assert client.post("/v1/query", json={"query": "x", "image_base64": "not-an-image"}).status_code == 400
