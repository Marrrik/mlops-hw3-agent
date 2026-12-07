"""Post-hoc cost estimate of an LLM call. This is accounting, not a spending limit: hard limits are the
token/call/time budgets enforced before and between calls."""
from __future__ import annotations

from .config import PricingConfig


def estimate_cost(p: PricingConfig, input_tokens: int | None, output_tokens: int | None) -> tuple[float | None, str]:
    if p.kind == "unavailable" or p.input_per_1m is None or p.output_per_1m is None:
        return None, "pricing unavailable"
    if input_tokens is None or output_tokens is None:
        return None, "token counts unavailable"
    cost = input_tokens / 1e6 * p.input_per_1m + output_tokens / 1e6 * p.output_per_1m
    return cost, f"{p.kind}; {p.currency}; {p.source}; {p.date}"
