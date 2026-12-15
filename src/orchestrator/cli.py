"""`orchestrate "your question"` — stream an orchestration run in the terminal.

Fault injection for demos (mock provider):
    orchestrate "explain RAG and then write python code to chunk text" --fail search:1
    orchestrate "find what a KV cache is and write code for it" --hang code:20 --kill-after 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

from .executor import Orchestrator, OrchestratorConfig
from .llm import ClaudeProvider, MockProvider
from .tools import load_image

DIM, BOLD, RED, GREEN, YELLOW, RESET = "\033[2m", "\033[1m", "\033[31m", "\033[32m", "\033[33m", "\033[0m"


def _pairs(items: list[str], cast) -> dict:
    out = {}
    for item in items:
        key, _, val = item.rpartition(":")  # task names contain ":" (agent:search)
        out[key] = cast(val or 1)
    return out


async def _main(args: argparse.Namespace) -> int:
    use_claude = args.provider == "claude" or (args.provider == "auto" and os.environ.get("ANTHROPIC_API_KEY"))
    provider = ClaudeProvider() if use_claude else MockProvider(fail=_pairs(args.fail, int), hang=_pairs(args.hang, float))
    overrides = {name: {"timeout_s": t} for name, t in _pairs(args.timeout, float).items()}
    orch = Orchestrator(provider, OrchestratorConfig(kill_after_s=args.kill_after, max_cost_usd=args.max_cost,
                                                     agent_overrides=overrides))
    image = load_image(args.image) if args.image else None

    current = None
    async for ev in orch.run(args.query, image):
        if args.json:
            print(json.dumps(ev))
            continue
        t = ev["type"]
        if t == "route":
            print(f"{DIM}route → {ev['mode']}{' / ' + ev['agent'] if ev.get('agent') else ''}: {ev['reason']}{RESET}")
        elif t == "plan":
            for n in ev["nodes"]:
                deps = f" ← {', '.join(n['depends_on'])}" if n["depends_on"] else ""
                print(f"{DIM}plan  {n['id']} [{n['agent']}] {n['task']}{deps}{RESET}")
        elif t == "tool":
            print(f"\n{DIM}  tool {ev['tool']}: {ev.get('expression') or [r['id'] for r in ev.get('results', [])]}{RESET}", end="")
        elif t == "token":
            if ev["node"] != current:
                current = ev["node"]
                label = "answer" if current == "answer" else current
                print(f"\n{BOLD}[{label}]{RESET} ", end="")
            print(ev["text"], end="", flush=True)
        elif t == "node_retry":
            current = None
            print(f"\n{YELLOW}  ↻ {ev['node']} attempt {ev['attempt']} failed ({ev['error']}); retrying in {ev['retry_in_s']}s{RESET}", end="")
        elif t == "node_end" and ev["state"] != "succeeded":
            print(f"\n{RED}  ✗ {ev['node']} {ev['state']}: {ev['error']}{RESET}", end="")
        elif t == "killed":
            print(f"\n{RED}{BOLD}  KILL-SWITCH: {ev['reason']}{RESET}", end="")
        elif t == "done":
            colour = GREEN if ev["status"] == "complete" else YELLOW
            print(f"\n\n{colour}{BOLD}status: {ev['status']}{RESET}  {ev['elapsed_ms']:.0f} ms  "
                  f"cost ${ev['cost']['total_usd']:.5f} ({ev['cost']['input_tokens']} in / {ev['cost']['output_tokens']} out)")
            for n in ev["nodes"]:
                print(f"{DIM}  {n['node']:<16} {n['agent']:<8} {n['state']:<10} attempts={n['attempts']} {n['elapsed_ms']} ms{RESET}")
            if ev["status"] == "killed":
                print(f"\n{ev['answer']}")
    print()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="orchestrate")
    ap.add_argument("query")
    ap.add_argument("--image", help="png/jpeg to attach (vision agent)")
    ap.add_argument("--provider", choices=["auto", "claude", "mock"], default="auto")
    ap.add_argument("--kill-after", type=float, default=30.0, help="kill-switch in seconds")
    ap.add_argument("--max-cost", type=float, help="kill-switch on cost (USD)")
    ap.add_argument("--timeout", nargs="*", default=[], metavar="AGENT:SECONDS", help="per-agent timeout override")
    ap.add_argument("--fail", nargs="*", default=[], metavar="TASK:N", help="mock: fail first N calls of a task")
    ap.add_argument("--hang", nargs="*", default=[], metavar="TASK:SECONDS", help="mock: delay a task")
    ap.add_argument("--json", action="store_true", help="print raw events")
    args = ap.parse_args(argv)
    if sys.platform == "win32":
        os.system("")  # enable ANSI colours in the Windows console
    return asyncio.run(_main(args))


if __name__ == "__main__":
    sys.exit(main())
