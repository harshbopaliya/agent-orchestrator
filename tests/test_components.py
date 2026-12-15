import pytest

from orchestrator.cost import BudgetExceeded, CostTracker, Usage
from orchestrator.planner import InvalidPlan, Plan, PlanNode, heuristic_plan, topological_order
from orchestrator.router import heuristic_route
from orchestrator.state import AgentRun, InvalidTransition, State
from orchestrator.tools import MathError, SearchIndex, extract_expression, image_info, safe_eval


# ---- tools -----------------------------------------------------------------------------
@pytest.mark.parametrize("expr,value", [("2 + 3 * 4", 14), ("sqrt(144) + 3^2", 21), ("(1+2)/4", 0.75), ("-pi*0", 0)])
def test_safe_eval(expr, value):
    assert safe_eval(expr) == pytest.approx(value)


@pytest.mark.parametrize("evil", ["__import__('os').system('echo hi')", "open('x')", "2**10**10", "[1,2]", "a.b"])
def test_safe_eval_rejects_code(evil):
    with pytest.raises(MathError):
        safe_eval(evil)


@pytest.mark.parametrize("text,expr", [
    ("What is 12% of 250?", "12/100*250"),
    ("compute sqrt(144) + 3^2 please", "sqrt(144) + 3^2"),
    ("what is 7 times 6", "7 * 6"),
    ("tell me a joke", None),
])
def test_extract_expression(text, expr):
    assert extract_expression(text) == expr


def test_bm25_search_ranks_relevant_doc_first():
    from importlib.resources import files

    idx = SearchIndex.from_jsonl(files("orchestrator").joinpath("data/kb.jsonl"))
    assert idx.search("how does a KV cache speed up decoding")[0][0].id == "kv_cache"
    assert idx.search("zzzz qqqq") == []


def test_image_info_png():
    png = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + (640).to_bytes(4, "big") + (480).to_bytes(4, "big") + b"\x08\x02"
    assert image_info(png) == {"format": "png", "media_type": "image/png", "width": 640, "height": 480}


# ---- state machine --------------------------------------------------------------------
def test_state_machine_happy_path_and_retry():
    r = AgentRun("n1", "code")
    for s in (State.RUNNING, State.RETRYING, State.RUNNING, State.SUCCEEDED):
        r.to(s)
    assert r.attempts == 2 and r.state.terminal and r.history[-1] == "succeeded"


@pytest.mark.parametrize("path", [
    [State.SUCCEEDED],  # must run first
    [State.RUNNING, State.SUCCEEDED, State.RUNNING],  # terminal is final
    [State.RUNNING, State.RETRYING, State.SUCCEEDED],  # retrying must go back to running
])
def test_state_machine_rejects_invalid_transitions(path):
    r = AgentRun("n1", "code")
    with pytest.raises(InvalidTransition):
        for s in path:
            r.to(s)


# ---- routing & planning ---------------------------------------------------------------
@pytest.mark.parametrize("query,mode,agent", [
    ("What is 12% of 250?", "single", "math"),
    ("Write a python function to reverse a linked list", "single", "code"),
    ("Explain what reciprocal rank fusion is", "single", "search"),
    ("Make a plan to learn Rust in 4 weeks", "single", "planner"),
    ("hello there!", "direct", None),
    ("Find what a KV cache is and then write python code for one", "dag", None),
])
def test_heuristic_route(query, mode, agent):
    route, _ = heuristic_route(query)
    assert (route.mode, route.agent) == (mode, agent)


def test_image_routes_to_vision():
    assert heuristic_route("what is in this?", has_image=True)[0].agent == "vision"


def test_heuristic_plan_parallel_then_sequential():
    plan = heuristic_plan("explain what BM25 is and explain what HNSW is, then write python code comparing them")
    by_id = {n.id: n for n in plan.nodes}
    first, second, last = plan.nodes
    assert first.depends_on == [] and second.depends_on == []  # parallel stage
    assert set(last.depends_on) == {first.id, second.id} and last.agent == "code"
    assert topological_order(plan)[-1] == last.id and len(by_id) == 3


def test_plan_validation_catches_cycles_and_unknown_deps():
    cyc = Plan(nodes=[PlanNode(id="a", agent="code", task="x", depends_on=["b"]),
                      PlanNode(id="b", agent="code", task="y", depends_on=["a"])])
    with pytest.raises(InvalidPlan, match="cycle"):
        topological_order(cyc)
    with pytest.raises(InvalidPlan, match="unknown"):
        topological_order(Plan(nodes=[PlanNode(id="a", agent="math", task="1+1", depends_on=["zz"])]))


# ---- cost -----------------------------------------------------------------------------
def test_cost_tracking_and_budget():
    t = CostTracker(max_cost_usd=0.05)
    t.record("agent:code", Usage("claude-opus-5-5", 1000, 1000))  # 0.004 + 0.02 = 0.024
    assert t.total_usd == pytest.approx(0.024)
    assert t.summary()["by_component"]["agent:code"]["calls"] == 1
    with pytest.raises(BudgetExceeded):
        t.record("agent:code", Usage("claude-opus-5-5", 1000, 1500))
