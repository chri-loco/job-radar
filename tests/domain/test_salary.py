import pytest

from app.domain.extraction import Salary
from app.domain.salary import find_amounts, find_salaries, first_salary, salary_is_grounded


@pytest.mark.parametrize(
    "text,expected",
    [
        ("$150,000 - $200,000 per year", (150000, 200000, "USD", "year")),
        ("€60k–80k", (60000, 80000, "EUR", "year")),
        ("The range is $150-200k base", (150000, 200000, "USD", "year")),
        ("£45,000 to £55,000", (45000, 55000, "GBP", "year")),
        ("USD 120,000–160,000 per-year-salary", (120000, 160000, "USD", "year")),
        ("$250K – $445K • Offers Equity", (250000, 445000, "USD", "year")),
        ("$45 - $60 per hour", (45, 60, "USD", "hour")),
        ("€300 - €400 per day", (300, 400, "EUR", "day")),
        ("€4,000 - €5,000 monthly", (4000, 5000, "EUR", "month")),
        ("60.000 - 75.000 EUR annui", (60000, 75000, "EUR", "year")),
        ("CHF 120 000 - 140 000", (120000, 140000, "CHF", "year")),
        ("C$90,000 - C$110,000", (90000, 110000, "CAD", "year")),
        ("CA$196.8K – CA$270.6K", (196800, 270600, "CAD", "year")),
        ("AU$150,000 - AU$180,000 base", (150000, 180000, "AUD", "year")),
        ("$20 - $30", (20, 30, "USD", "hour")),
        ("$600 - $900", (600, 900, "USD", "unknown")),
    ],
)
def test_find_salaries(text, expected):
    [s] = find_salaries(text)

    assert (s.min, s.max, s.currency, s.period) == expected


@pytest.mark.parametrize(
    "text",
    ["between 2020 and 2024", "5-7 years of experience", "EUR 1–2", "$300 - $100", "$2020 - $2024"],
)
def test_ignores_non_salaries(text):
    assert find_salaries(text) == []


def test_first_salary_prefers_earlier_texts():
    assert first_salary("no pay here", "€50k-60k", "$1-2k").currency == "EUR"
    assert first_salary("nothing", "") is None


def test_salary_grounding():
    text = "Base pay: $150,000 - $200,000 per year."

    assert salary_is_grounded(Salary(min=150000, max=200000), text)
    assert salary_is_grounded(Salary(min=None, max=None), text)
    assert salary_is_grounded(Salary(min=None, max=200000), text)
    assert not salary_is_grounded(Salary(min=500000, max=900000), text)
    assert not salary_is_grounded(Salary(min=150000, max=250000), "no figures at all")


def test_single_amounts_count_for_grounding():
    text = "The salary for this position is $11,000 monthly. Bonus up to €5k."
    assert find_amounts(text) == [11000.0, 5000.0]
    assert salary_is_grounded(Salary(min=11000, max=11000, currency="USD", period="month"), text)
    assert not salary_is_grounded(Salary(min=11000, max=33000), text)
    assert find_amounts("$150,000 - $200,000 per year") == [150000.0, 200000.0, 150000.0, 200000.0]
    assert find_amounts("5 years, 3 offices") == []
