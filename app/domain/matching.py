"""Candidate profile, hard filters and ranking metrics (pure logic, no I/O)."""

import math
from collections.abc import Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.domain.extraction import JobExtractionV1, RoleFamily, Seniority

PROFILE_VERSION: Final = "candidate_profile.v1"

# Approximate USD value of one unit, used only to compare a posted salary with the profile's floor.
FX_TO_USD: Final[dict[str, float]] = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "CHF": 1.13,
    "CAD": 0.73,
    "AUD": 0.66,
    "SEK": 0.095,
    "NOK": 0.093,
    "DKK": 0.145,
    "PLN": 0.25,
    "INR": 0.012,
    "SGD": 0.74,
    "JPY": 0.0067,
}
_PER_YEAR: Final[dict[str, float]] = {"year": 1, "month": 12, "day": 220, "hour": 1760}


class CandidateProfile(BaseModel):
    """What the candidate wants and offers, distilled from the CV.

    Attributes:
        headline: One line summary of the candidate.
        role_families: Role families the candidate would accept.
        seniority: Levels the candidate would accept.
        years_experience: Total professional years.
        skills: Key skills and technologies.
        languages: Human languages spoken at working level.
        work_countries: ISO alpha-2 codes where the candidate can work or would relocate.
        remote_ok: Whether fully remote roles are acceptable.
        min_salary: Minimum yearly base salary, or None.
        min_salary_currency: ISO 4217 code of ``min_salary``.
    """

    model_config = ConfigDict(extra="forbid")

    headline: str = ""
    role_families: list[RoleFamily] = Field(default_factory=list)
    seniority: list[Seniority] = Field(default_factory=list)
    years_experience: int | None = Field(default=None, ge=0, le=60)
    skills: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    work_countries: list[str] = Field(default_factory=list)
    remote_ok: bool = True
    min_salary: float | None = Field(default=None, ge=0)
    min_salary_currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")

    @field_validator("work_countries", mode="before")
    @classmethod
    def _countries(cls, value: object) -> object:
        """Upper-case country codes and drop anything that is not two letters.

        Args:
            value: Raw value.

        Returns:
            The cleaned list (other values untouched for validation to reject).
        """
        if not isinstance(value, list):
            return value
        return [str(v).strip().upper() for v in value if len(str(v).strip()) == 2]

    @field_validator("min_salary_currency", mode="before")
    @classmethod
    def _currency(cls, value: object) -> object:
        """Upper-case the currency code.

        Args:
            value: Raw value.

        Returns:
            The value upper-cased when it is a string.
        """
        return value.upper() if isinstance(value, str) else value


class RankedJob(BaseModel):
    """One ranked posting.

    Attributes:
        posting_id: Global posting id.
        title: Job title.
        company: Company name.
        url: Public page.
        similarity: Cosine similarity between CV and posting embeddings.
        passed_filters: Whether the posting meets the hard requirements.
        filter_reasons: Why it does not, if so.
        grade: LLM grade 0-3 (None when not reranked).
        reason: The LLM's short reason (links and addresses removed).
        flags: Instruction-like text found in the posting (``injection_signals``); a flagged
            posting is not sent to the LLM rerank.
    """

    posting_id: str
    title: str
    company: str
    url: str
    similarity: float
    passed_filters: bool
    filter_reasons: list[str] = Field(default_factory=list)
    grade: int | None = None
    reason: str = ""
    flags: list[str] = Field(default_factory=list)


# Individual-contributor ladder: a level passes when it is within one step of an accepted level,
# because extracted levels are noisy (often inferred from required years).
_LADDER: Final[dict[str, int]] = {
    "intern": 0,
    "junior": 1,
    "mid": 2,
    "senior": 3,
    "staff": 4,
    "lead": 4,
    "principal": 5,
}


def seniority_fits(level: str, accepted: list[str]) -> bool:
    """Whether a posting's level is compatible with the accepted levels.

    ``manager`` matches only ``manager``; ladder levels match when within one step of an accepted
    ladder level; ``unknown`` always matches.

    Args:
        level: Extracted seniority.
        accepted: Levels the candidate accepts (empty: any).

    Returns:
        True if compatible.
    """
    if not accepted or level == "unknown" or level in accepted:
        return True
    if level not in _LADDER:
        return False
    steps = [_LADDER[a] for a in accepted if a in _LADDER]
    return any(abs(_LADDER[level] - step) <= 1 for step in steps)


def yearly_usd(amount: float, currency: str | None, period: str) -> float | None:
    """Convert an amount to approximate USD per year.

    Args:
        amount: Amount.
        currency: ISO 4217 code.
        period: ``year``, ``month``, ``day``, ``hour`` (anything else: unknown).

    Returns:
        USD per year, or None when the currency or period is unknown.
    """
    if currency not in FX_TO_USD or period not in _PER_YEAR:
        return None
    return amount * FX_TO_USD[currency] * _PER_YEAR[period]


def filter_reasons(extraction: JobExtractionV1, profile: CandidateProfile) -> list[str]:
    """Why a posting fails the candidate's hard requirements (empty list: it passes).

    Unknown facts never fail a filter: a posting without a salary passes the salary floor.

    Args:
        extraction: Structured posting.
        profile: Candidate profile.

    Returns:
        Human-readable reasons.
    """
    reasons: list[str] = []
    if profile.role_families and extraction.role_family not in profile.role_families:
        reasons.append(f"role family {extraction.role_family}")
    if not seniority_fits(extraction.seniority, list(profile.seniority)):
        reasons.append(f"seniority {extraction.seniority}")
    spoken = {lang.lower() for lang in profile.languages}
    missing = [lang for lang in extraction.languages if spoken and lang.lower() not in spoken]
    if missing:
        reasons.append(f"requires {', '.join(missing)}")
    remote_fine = extraction.remote == "remote" and profile.remote_ok and not extraction.countries
    allowed = set(profile.work_countries)
    if (
        allowed
        and extraction.countries
        and not remote_fine
        and not allowed.intersection(extraction.countries)
    ):
        reasons.append(f"location {', '.join(extraction.countries)}")
    salary = extraction.salary
    if profile.min_salary is not None and salary is not None and salary.max is not None:
        posted = yearly_usd(salary.max, salary.currency, salary.period)
        floor = yearly_usd(profile.min_salary, profile.min_salary_currency, "year")
        if posted is not None and floor is not None and posted < floor:
            reasons.append(f"salary below {profile.min_salary:,.0f} {profile.min_salary_currency}")
    return reasons


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Similarity in [-1, 1] (0 when either vector is zero).
    """
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def dcg(gains: Sequence[float], k: int) -> float:
    """Discounted cumulative gain of the first ``k`` gains (exponential gain ``2^g - 1``).

    Args:
        gains: Graded relevance in ranked order.
        k: Cut-off.

    Returns:
        DCG@k.
    """
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(ranked_gains: Sequence[float], all_gains: Sequence[float], k: int = 10) -> float:
    """Normalized DCG@k of a ranking against the best possible ordering.

    Args:
        ranked_gains: Graded relevance of the ranked items, in ranked order.
        all_gains: Graded relevance of every candidate (defines the ideal ranking).
        k: Cut-off.

    Returns:
        nDCG@k in [0, 1] (1.0 when no candidate is relevant).
    """
    ideal = dcg(sorted(all_gains, reverse=True), k)
    return dcg(ranked_gains, k) / ideal if ideal else 1.0


def precision_at_k(ranked_gains: Sequence[float], k: int, threshold: float = 2) -> float:
    """Share of the first ``k`` items whose grade reaches ``threshold``.

    Args:
        ranked_gains: Graded relevance in ranked order.
        k: Cut-off.
        threshold: Minimum grade counted as relevant.

    Returns:
        Precision@k.
    """
    top = list(ranked_gains[:k])
    return sum(g >= threshold for g in top) / k if k else 0.0
