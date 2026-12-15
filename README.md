# Multi-agent Orchestrator

Routes each query to **(a)** a single LLM call, **(b)** one of five specialised agents
(planner · code · search · math · vision), or **(c)** a DAG of agents. Tokens stream to the user
even when agents are chained, every agent has its own timeout and retry policy, one failing
branch doesn't sink the request (you get a partial answer), every request carries a cost
breakdown, and a kill-switch stops everything after 30 s (or when a cost budget is exceeded).

Runs on Claude Opus 5.5 (server-side refusal fallbacks on, `effort` tuned per agent), or fully
offline on a deterministic mock provider with fault injection. That's how the tests and the
demos below show retries, timeouts and the kill-switch working.

## Demo

```text
$ orchestrate "explain what a KV cache is and explain what BM25 is, then write python code for an LRU cache" --fail agent:search:1
route → dag: multi-step request touching ['code', 'search']
plan  s1_search [search] explain what a KV cache is
plan  s2_search [search] explain what BM25 is
plan  s3_code [code] write python code for an LRU cache ← s1_search, s2_search
  tool kb_search: ['kv_cache', 'bm25']
  ↻ s1_search attempt 1 failed (injected transient failure); retrying in 0.132s
[s2_search] ...streams...
[s1_search] ...streams...
[s3_code]   ...streams...
[answer]    ...streams...
status: complete  148 ms  cost $0.00832 (819 in / 252 out)
  s1_search  search  succeeded  attempts=2
  s2_search  search  succeeded  attempts=1
  s3_code    code    succeeded  attempts=1

$ orchestrate "explain what RAG is and write python code to chunk text" --hang agent:code:20 --kill-after 2
  KILL-SWITCH: time limit of 2s exceeded
status: killed  2014 ms  cost $0.00185
  s1_search  search  succeeded
  s2_code    code    cancelled
Partial results:
- [s1_search] ...
Not completed: s2_code
```

## 1 · Topology

```mermaid
flowchart LR
    U([user]) -->|query + optional image| API[FastAPI · SSE]
    API --> O[Orchestrator]
    O --> R{Router<br/>keywords → LLM if ambiguous}
    R -- direct --> S[LLM call]
    R -- single --> A
    R -- dag --> P[Planner<br/>structured output → validated DAG]
    P --> X[DAG executor<br/>parallel where independent]
    X --> A
    subgraph A [agents]
      PL[planner] & CO[code] & SE[search] & MA[math] & VI[vision]
    end
    SE --- KB[(BM25 knowledge base)]
    MA --- CALC[[safe AST calculator]]
    A --> SY[Synthesizer]
    S & SY --> Q[[bounded event queue<br/>back-pressure]]
    A -. tokens .-> Q
    Q --> API
    O --- K[[kill-switch: 30 s / $ budget]]
    O --- C[[cost tracker]]
```

## 2 · Agent class hierarchy

```mermaid
classDiagram
    class BaseAgent {
      <<abstract>>
      +name: str
      +timeout_s: float
      +max_retries: int
      +run(ctx) str*
    }
    class LLMAgent {
      +system_prompt
      +effort
      +build_prompt(ctx)
      +complete(ctx, prompt)
      +attached_image(ctx)
    }
    class ToolAgent { default_max_retries = 0 }
    BaseAgent <|-- LLMAgent
    BaseAgent <|-- ToolAgent
    LLMAgent <|-- PlannerAgent : effort=medium
    LLMAgent <|-- CodeAgent : effort=high, 25 s
    LLMAgent <|-- SearchAgent : BM25 then cite
    LLMAgent <|-- VisionAgent : sends image
    ToolAgent <|-- MathAgent : no LLM tokens
    class AgentContext {
      node_id, query, task
      inputs, failed_inputs
      emit(), record_usage()
    }
    BaseAgent ..> AgentContext
```

Agents only implement `run(ctx)`. Retries, timeouts, state transitions and cost accounting live
in the executor, so every agent gets the same failure semantics, and a new agent is ~10 lines.

## 3 · Single-agent execution state machine

```mermaid
stateDiagram-v2
    [*] --> PENDING
    PENDING --> RUNNING: dependencies done (≥1 succeeded)
    PENDING --> SKIPPED: all dependencies failed
    RUNNING --> SUCCEEDED
    RUNNING --> RETRYING: retryable error / timeout, attempts left
    RETRYING --> RUNNING: after backoff (exp + jitter)
    RUNNING --> FAILED: fatal error / out of attempts
    RUNNING --> TIMED_OUT: timeout, out of attempts
    PENDING --> CANCELLED: kill-switch
    RUNNING --> CANCELLED: kill-switch
    RETRYING --> CANCELLED: kill-switch
    SUCCEEDED --> [*]
    FAILED --> [*]
    TIMED_OUT --> [*]
    SKIPPED --> [*]
    CANCELLED --> [*]
```

The transition table is enforced in code (`state.py`); an illegal transition raises.

## 4 · Streaming under an agent chain

```mermaid
sequenceDiagram
    participant U as Client (SSE)
    participant O as Orchestrator
    participant Q as Event queue (bounded)
    participant S as search agent
    participant C as code agent
    participant L as LLM
    U->>O: POST /v1/query
    O->>Q: route, plan
    Q-->>U: route, plan
    par independent steps
      O->>S: run(ctx)
      S->>L: stream
      L-->>S: tokens
      S->>Q: token {node: s1}
      Q-->>U: token {node: s1}
    end
    Note over S,Q: queue full → S awaits (back-pressure)
    S-->>O: output
    O->>C: run(ctx + s1 output)
    C->>L: stream
    L--xC: 503
    C->>Q: node_retry {discard_partial_output}
    C->>L: stream (attempt 2)
    L-->>C: tokens
    C->>Q: token {node: s2}
    O->>L: synthesize(results)
    L-->>O: tokens
    O->>Q: token {node: answer}
    O->>Q: done {status, nodes, cost}
    Q-->>U: …, done
```

## How each requirement is met

| Requirement | Implementation |
|---|---|
| Decide direct / single / DAG | `router.py`: free keyword classifier for clear cases; structured-output Claude call (low effort) only when ambiguous; heuristic fallback if that call fails |
| DAG planning | `planner.py`: Claude structured output → `Plan` (pydantic), validated with Kahn's algorithm (unknown deps, duplicates, cycles); heuristic planner fallback |
| Stream tokens through chains | every agent forwards tokens tagged with its node id; the synthesizer streams the final answer as `node: "answer"` |
| Back-pressure | bounded `asyncio.Queue`: a slow client blocks producers instead of letting memory grow (tested) |
| Per-agent timeouts + retries | `asyncio.timeout` per attempt; exponential backoff with jitter; retries only for retryable errors (429/5xx/network/timeout); a `node_retry` event tells the client to discard the partial text |
| Partial results | a node runs if ≥1 dependency succeeded and is told which ones failed; it's skipped only if all failed; status `partial` |
| Cost tracking | `Usage` from every LLM call (the served model, so a fallback is priced correctly) → per-component breakdown; optional `$` budget kill-switch |
| Kill-switch | `asyncio.timeout(30 s)` around the whole request cancels running agent tasks, marks them `CANCELLED` and returns the completed results |
| Client disconnect | closing the stream cancels the driver task: no further LLM calls are made (tested) |
| Safety | the math agent never `eval`s: whitelisted AST nodes, bounded exponents; `max_retries=0` on the Claude client so retries aren't doubled |

## Run it

```bash
pip install -e ".[dev]"
orchestrate "What is 12% of 250?"                                 # math agent, zero LLM tokens
orchestrate "explain BM25 and explain HNSW, then write python code comparing them"
orchestrate "..." --fail agent:search:2 --hang agent:code:20 --kill-after 5   # fault injection (mock)
uvicorn --factory orchestrator.api:create_app --port 8000          # POST /v1/query (SSE), GET /v1/agents
```

With `ANTHROPIC_API_KEY` set it uses Claude Opus 5.5; otherwise (or with `--provider mock`) it
uses the offline mock.

## Tests

`pytest`: 42 tests. Routing, plan validation, the state machine (including illegal transitions),
the safe calculator rejecting code, BM25, retries and discarding partial output, per-agent timeouts,
parallel execution of independent steps, partial results, skip-on-all-deps-failed, the time and cost
kill-switches, back-pressure, client disconnect, and the SSE API.
