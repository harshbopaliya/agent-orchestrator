"""Single-agent execution state machine.

    PENDING ──start──▶ RUNNING ──ok──────────▶ SUCCEEDED
       │                 │ ├─retryable error─▶ RETRYING ──backoff──▶ RUNNING
       │                 │ ├─timeout─────────▶ TIMED_OUT (or RETRYING if attempts left)
       │                 │ └─fatal / no tries▶ FAILED
       ├─dependency failed (required)────────▶ SKIPPED
       └─kill-switch (from any non-terminal)─▶ CANCELLED
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum


class State(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    RETRYING = "retrying"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"

    @property
    def terminal(self) -> bool:
        return self in TERMINAL

    @property
    def ok(self) -> bool:
        return self is State.SUCCEEDED


TERMINAL = {State.SUCCEEDED, State.FAILED, State.TIMED_OUT, State.CANCELLED, State.SKIPPED}

TRANSITIONS: dict[State, set[State]] = {
    State.PENDING: {State.RUNNING, State.SKIPPED, State.CANCELLED},
    State.RUNNING: {State.SUCCEEDED, State.RETRYING, State.FAILED, State.TIMED_OUT, State.CANCELLED},
    State.RETRYING: {State.RUNNING, State.CANCELLED},
    **{s: set() for s in TERMINAL},
}


class InvalidTransition(RuntimeError):
    pass


@dataclass
class AgentRun:
    """Book-keeping for one node of the plan: state, attempts, timings, output, error."""

    node_id: str
    agent: str
    state: State = State.PENDING
    attempts: int = 0
    output: str | None = None
    error: str | None = None
    started_at: float | None = None
    ended_at: float | None = None
    history: list[str] = field(default_factory=list)

    def to(self, new: State, error: str | None = None) -> None:
        if new not in TRANSITIONS[self.state]:
            raise InvalidTransition(f"{self.node_id}: {self.state.value} -> {new.value}")
        now = time.perf_counter()
        if new is State.RUNNING:
            self.attempts += 1
            self.started_at = self.started_at or now
        if new.terminal:
            self.ended_at = now
        if error:
            self.error = error
        self.history.append(new.value)
        self.state = new

    @property
    def elapsed_ms(self) -> float | None:
        if self.started_at is None:
            return None
        return round(((self.ended_at or time.perf_counter()) - self.started_at) * 1000, 1)

    def to_dict(self) -> dict:
        return {
            "node": self.node_id,
            "agent": self.agent,
            "state": self.state.value,
            "attempts": self.attempts,
            "elapsed_ms": self.elapsed_ms,
            "error": self.error,
            "history": self.history,
        }
