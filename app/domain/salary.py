"""Rule-based salary finder: the non-LLM baseline and the grounding check for LLM salaries."""

import re

from app.domain.extraction import Salary, SalaryPeriod

_SYMBOLS = {
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "CHF": "CHF",
    "C$": "CAD",
    "A$": "AUD",
    "CA$": "CAD",
    "AU$": "AUD",
}
_CODES = ("USD", "EUR", "GBP", "CHF", "CAD", "AUD", "SEK", "NOK", "DKK", "PLN", "INR", "SGD", "JPY")
_CUR = r"(?:CA\$|AU\$|C\$|A\$|\$|€|£|\b(?:" + "|".join(_CODES) + r")\b)"
_NUM = r"\d{1,3}(?:[,.\s]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_YEAR_WORDS = r"per year|a year|annual|annually|yearly|/\s?y(?:ea)?r|p\.?a\.?|salary|base|ote"
_PERIODS: list[tuple[SalaryPeriod, re.Pattern[str]]] = [
    ("hour", re.compile(r"\b(?:per hour|an hour|hourly|/\s?h(?:ou)?r)\b", re.IGNORECASE)),
    ("day", re.compile(r"\b(?:per day|a day|daily|/\s?day)\b", re.IGNORECASE)),
    ("month", re.compile(r"\b(?:per month|a month|monthly|/\s?mo(?:nth)?)\b", re.IGNORECASE)),
    ("year", re.compile(rf"\b(?:{_YEAR_WORDS})\b", re.IGNORECASE)),
]


def _amount(prefix: str) -> str:
    """Regex of one amount with an optional currency before or after and an optional ``k``.

    Args:
        prefix: Group-name prefix, so two amounts can share one pattern.

    Returns:
        The pattern source.
    """
    return (
        f"(?P<{prefix}cur1>{_CUR})?\\s?(?P<{prefix}num>{_NUM})\\s?"
        f"(?P<{prefix}k>[kK]\\b)?\\s?(?P<{prefix}cur2>{_CUR})?"
    )


_RANGE = re.compile(
    _amount("a") + r"\s*(?:-|–|—|to|and)\s*" + _amount("b") + r"(?P<period>[^\n]{0,40})",
    re.IGNORECASE,
)


def _number(raw: str, thousands: bool) -> float:
    """Parse ``150,000`` / ``150.000`` / ``150 000`` / ``150.5`` (with ``k``) into a float.

    Args:
        raw: The digits as written.
        thousands: A ``k`` suffix follows.

    Returns:
        The value.
    """
    compact = raw.replace(" ", "")
    if re.fullmatch(r"\d{1,3}(?:[,.]\d{3})+", compact):
        value = float(re.sub(r"[,.]", "", compact))
    else:
        value = float(compact.replace(",", ""))
    return value * 1000 if thousands else value


def _currency(token: str) -> str:
    """Map a currency symbol or code to ISO 4217.

    Args:
        token: ``$``, ``€``, ``usd``...

    Returns:
        The code.
    """
    return _SYMBOLS.get(token.upper() if len(token) > 1 else token, token.upper())


def _period(context: str, high: float) -> SalaryPeriod:
    """Guess the period from the words after a range, else from its magnitude.

    Args:
        context: Text that follows the range.
        high: Upper bound of the range.

    Returns:
        The period.
    """
    for period, pattern in _PERIODS:
        if pattern.search(context):
            return period
    if high >= 10_000:
        return "year"
    return "hour" if high < 500 else "unknown"


def find_salaries(text: str) -> list[Salary]:
    """Find salary ranges written with a currency, e.g. ``$150,000 - $200,000``, ``€60k–80k``.

    A range counts only if at least one side carries a currency and both sides parse; ranges
    whose figures look like years or small counts (upper bound < 15 without ``k``) are ignored.

    Args:
        text: Posting text.

    Returns:
        The ranges in reading order.
    """
    found = []
    for m in _RANGE.finditer(text):
        cur = m["acur1"] or m["acur2"] or m["bcur1"] or m["bcur2"]
        if not cur:
            continue
        high = _number(m["bnum"], bool(m["bk"]))
        low = _number(m["anum"], bool(m["ak"]))
        if m["bk"] and not m["ak"] and low < 1000:  # "$150-200k": the k applies to both
            low *= 1000
        if high < 15 or low > high or (1900 <= low <= 2100 and 1900 <= high <= 2100):
            continue
        found.append(
            Salary(min=low, max=high, currency=_currency(cur), period=_period(m["period"], high))
        )
    return found


def first_salary(*texts: str) -> Salary | None:
    """The first salary range found in the given texts, in order.

    Args:
        *texts: e.g. the board's compensation summary, then the description.

    Returns:
        The first range, or None.
    """
    for text in texts:
        salaries = find_salaries(text)
        if salaries:
            return salaries[0]
    return None


_SINGLE = re.compile(_amount("a"), re.IGNORECASE)


def find_amounts(text: str) -> list[float]:
    """Every money amount written with a currency, alone or inside a range.

    Args:
        text: Posting text.

    Returns:
        The amounts (``k`` applied), in reading order; range bounds included.
    """
    amounts = [b for s in find_salaries(text) for b in (s.min, s.max) if b is not None]
    for m in _SINGLE.finditer(text):
        if m["acur1"] or m["acur2"]:
            amounts.append(_number(m["anum"], bool(m["ak"])))
    return amounts


def salary_is_grounded(salary: Salary, text: str, tolerance: float = 0.01) -> bool:
    """Whether every figure of an extracted salary appears in the source text.

    Guards against an LLM inventing or being talked into a salary: each bound must match an
    amount written with a currency in the text (within ``tolerance``, relative), either alone
    (``$11,000 monthly``) or as a bound of a range.

    Args:
        salary: Extracted salary.
        text: Text the extraction was made from.
        tolerance: Relative difference allowed between figures.

    Returns:
        True if both bounds (when present) match amounts in the text.
    """

    def close(a: float, b: float) -> bool:
        """Compare two figures within the tolerance.

        Args:
            a: Extracted figure.
            b: Figure found in the text.

        Returns:
            True when they are close.
        """
        return abs(a - b) <= tolerance * max(a, b, 1.0)

    amounts = find_amounts(text)
    return all(
        bound is None or any(close(bound, amount) for amount in amounts)
        for bound in (salary.min, salary.max)
    )
