"""Versioned extraction schema (``job_extraction.v1``) and the dataset row that records it.

The schema is a public contract: distill-extract fine-tunes a small model on rows of this exact
shape. A breaking change means a new ``JobExtractionV2`` next to this one, never an edit in place.
"""

from datetime import datetime
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_VERSION: Final = "job_extraction.v1"

RoleFamily = Literal[
    "ai_ml_engineering",
    "data_science",
    "data_engineering",
    "software_engineering",
    "research",
    "product",
    "design",
    "sales_marketing",
    "operations",
    "other",
]
Seniority = Literal[
    "intern", "junior", "mid", "senior", "staff", "principal", "lead", "manager", "unknown"
]
RemotePolicy = Literal["remote", "hybrid", "onsite", "unknown"]
SalaryPeriod = Literal["year", "month", "day", "hour", "unknown"]
YesNoUnknown = Literal["yes", "no", "unknown"]


class Salary(BaseModel):
    """A pay range as published in the posting.

    Attributes:
        min: Lower bound (same as ``max`` for a single figure).
        max: Upper bound.
        currency: ISO 4217 code (``USD``, ``EUR``, ``GBP``...).
        period: What one figure pays for.
    """

    model_config = ConfigDict(extra="forbid")

    min: float | None = Field(default=None, ge=0)
    max: float | None = Field(default=None, ge=0)
    currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    period: SalaryPeriod = "unknown"

    @field_validator("currency", mode="before")
    @classmethod
    def _upper(cls, value: object) -> object:
        """Accept lower-case currency codes.

        Args:
            value: Raw value.

        Returns:
            The value upper-cased when it is a string.
        """
        return value.upper() if isinstance(value, str) else value


class JobExtractionV1(BaseModel):
    """Structured facts extracted from one posting (schema ``job_extraction.v1``).

    Attributes:
        schema_version: Always ``job_extraction.v1``.
        role_title: The job title, cleaned (no location or req id).
        role_family: Coarse function of the role.
        seniority: Level stated or clearly implied by the posting.
        locations: Cities or regions where the job can be done.
        countries: ISO 3166-1 alpha-2 codes of those locations.
        remote: Workplace policy.
        salary: Published pay range, or None when the posting gives none.
        years_experience_min: Minimum years of experience required, if stated.
        must_have_skills: Required skills and technologies.
        nice_to_have_skills: Preferred or bonus skills.
        languages: Human languages required (``English``, ``German``...).
        visa_sponsorship: Whether the posting says it sponsors visas.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["job_extraction.v1"] = SCHEMA_VERSION
    role_title: str
    role_family: RoleFamily
    seniority: Seniority
    locations: list[str] = Field(default_factory=list)
    countries: list[str] = Field(default_factory=list)
    remote: RemotePolicy
    salary: Salary | None = None
    years_experience_min: int | None = Field(default=None, ge=0, le=40)
    must_have_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    visa_sponsorship: YesNoUnknown = "unknown"

    @field_validator("countries", mode="before")
    @classmethod
    def _country_codes(cls, value: object) -> object:
        """Upper-case country codes and keep only two-letter ones, without duplicates.

        Args:
            value: Raw value.

        Returns:
            The cleaned list, or the value unchanged when it is not a list.
        """
        if not isinstance(value, list):
            return value
        codes = [str(v).strip().upper() for v in value]
        return list(dict.fromkeys(c for c in codes if len(c) == 2 and c.isalpha()))


class Usage(BaseModel):
    """Tokens and list-price cost of the LLM calls behind one result.

    Attributes:
        prompt_tokens: Prompt tokens billed.
        completion_tokens: Completion tokens billed (reasoning included).
        cost_usd: Cost at list price; None when the model has no known price.
        calls: LLM calls made (a repair retry counts).
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float | None = 0.0
    calls: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        """Sum two usages; an unknown cost makes the sum unknown.

        Args:
            other: Usage to add.

        Returns:
            The sum.
        """
        cost = (
            None
            if self.cost_usd is None or other.cost_usd is None
            else self.cost_usd + other.cost_usd
        )
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            cost_usd=cost,
            calls=self.calls + other.calls,
        )

    @property
    def total_tokens(self) -> int:
        """Prompt plus completion tokens.

        Returns:
            The total.
        """
        return self.prompt_tokens + self.completion_tokens


class DatasetRow(BaseModel):
    """One supervised example for distill-extract: the exact model input and its extraction.

    Attributes:
        posting_id: Global posting id.
        board: Board provider.
        company: Catalog slug.
        url: Public posting page.
        input_text: The posting text exactly as given to the model (inside the data block).
        input_sha256: SHA-256 of ``input_text`` (dedup key with model and prompt version).
        output: The validated extraction.
        schema_version: Schema of ``output``.
        prompt_version: Version of the extraction prompt.
        model: Model that produced ``output``.
        usage: Tokens and cost of producing it.
        created_at: When the row was produced (UTC).
    """

    posting_id: str
    board: str
    company: str
    url: str
    input_text: str
    input_sha256: str
    output: JobExtractionV1
    schema_version: str = SCHEMA_VERSION
    prompt_version: str
    model: str
    usage: Usage
    created_at: datetime
