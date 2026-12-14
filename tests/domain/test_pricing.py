import pytest

from app.domain.pricing import cost_usd


def test_cost_at_list_price():
    assert cost_usd("openai/gpt-oss-120b", 1_000_000, 1_000_000) == pytest.approx(1.04)
    assert cost_usd("openai/gpt-oss-20b", 2000, 1000) == pytest.approx(0.0007)


def test_unknown_model_has_unknown_cost():
    assert cost_usd("mystery", 1, 1) is None
