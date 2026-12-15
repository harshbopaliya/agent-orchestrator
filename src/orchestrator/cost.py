"""Per-request cost tracking from token usage."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

# USD per million tokens (input, output)
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-4-8": (5.00, 25.00),
}
DEFAULT_PRICE = PRICES["claude-opus-5-5"]  # unknown / mock models are priced like the default model


@dataclass(frozen=True)
class Usage:
    model: str
    input_tokens: int
    output_tokens: int

    @property
    def cost_usd(self) -> float:
        p_in, p_out = PRICES.get(self.model, DEFAULT_PRICE)
        return (self.input_tokens * p_in + self.output_tokens * p_out) / 1_000_000


class BudgetExceeded(RuntimeError):
    pass


class CostTracker:
    def __init__(self, max_cost_usd: float | None = None):
        self.max_cost_usd = max_cost_usd
        self.calls: list[tuple[str, Usage]] = []

    def record(self, component: str, usage: Usage) -> None:
        self.calls.append((component, usage))
        if self.max_cost_usd is not None and self.total_usd > self.max_cost_usd:
            raise BudgetExceeded(f"request cost ${self.total_usd:.4f} exceeded budget ${self.max_cost_usd:.4f}")

    @property
    def total_usd(self) -> float:
        return sum(u.cost_usd for _, u in self.calls)

    def summary(self) -> dict:
        by: dict[str, dict] = defaultdict(lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0})
        for comp, u in self.calls:
            row = by[comp]
            row["calls"] += 1
            row["input_tokens"] += u.input_tokens
            row["output_tokens"] += u.output_tokens
            row["usd"] += u.cost_usd
        for row in by.values():
            row["usd"] = round(row["usd"], 6)
        return {
            "total_usd": round(self.total_usd, 6),
            "input_tokens": sum(u.input_tokens for _, u in self.calls),
            "output_tokens": sum(u.output_tokens for _, u in self.calls),
            "by_component": dict(by),
        }
