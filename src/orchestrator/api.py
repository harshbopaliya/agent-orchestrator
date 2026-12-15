"""HTTP API: POST /v1/query streams orchestration events as Server-Sent Events."""

from __future__ import annotations

import base64
import binascii
import json
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .agents import AGENT_TYPES
from .executor import Orchestrator, OrchestratorConfig
from .llm import ClaudeProvider, LLMProvider, MockProvider
from .tools import image_info


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    image_base64: str | None = Field(None, max_length=7_000_000)  # ~5 MB image


def default_provider() -> LLMProvider:
    if os.environ.get("ORCH_PROVIDER", "auto") == "mock" or not os.environ.get("ANTHROPIC_API_KEY"):
        return MockProvider()
    return ClaudeProvider()


def create_app(orchestrator: Orchestrator | None = None) -> FastAPI:
    orch = orchestrator or Orchestrator(
        default_provider(), OrchestratorConfig(kill_after_s=float(os.environ.get("ORCH_KILL_AFTER_S", 30)))
    )
    app = FastAPI(title="Multi-agent Orchestrator", version="0.1.0")

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "provider": orch.provider.name}

    @app.get("/v1/agents")
    def agents() -> list[dict]:
        return [{"name": a.name, "description": a.description, "timeout_s": a.timeout_s,
                 "max_retries": a.max_retries, "kind": type(a).__mro__[1].__name__}
                for a in orch.agents.values() if a.name in AGENT_TYPES]

    @app.post("/v1/query")
    async def query(req: QueryRequest) -> StreamingResponse:
        image = None
        if req.image_base64:
            try:
                image = (image_info(base64.b64decode(req.image_base64, validate=True)), req.image_base64)
            except (binascii.Error, ValueError) as exc:
                raise HTTPException(400, f"invalid image: {exc}") from exc

        async def sse():
            async for ev in orch.run(req.query, image):
                yield f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    return app
