"""List prices of the models job-radar uses, for per-run cost accounting and caps.

The same table as llm-gateway's ledger (Groq list prices, checked 2026-12-10), so costs reported
here and in the gateway agree. The gateway ledger stays the authoritative record.
"""

from collections.abc import Mapping

# USD per million tokens: (input, output).
PRICES: Mapping[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.17, 0.36),
    "openai/gpt-oss-120b": (0.33, 0.71),
}


def cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    prices: Mapping[str, tuple[float, float]] = PRICES,
) -> float | None:
    """Cost of one call at list price.

    Args:
        model: Model id.
        prompt_tokens: Prompt tokens.
        completion_tokens: Completion tokens (reasoning included).
        prices: Price table.

    Returns:
        Cost in USD, or None for a model without a known price (never a silent zero).
    """
    price = prices.get(model)
    if price is None:
        return None
    return (prompt_tokens * price[0] + completion_tokens * price[1]) / 1_000_000
