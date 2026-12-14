from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from app.domain.extraction import SCHEMA_VERSION, DatasetRow, JobExtractionV1, Salary, Usage
from tests.fakes import VALID_EXTRACTION


def test_valid_extraction_normalizes_codes_and_sets_the_version():
    e = JobExtractionV1.model_validate(VALID_EXTRACTION)

    assert e.schema_version == SCHEMA_VERSION == "job_extraction.v1"
    assert e.countries == ["DE"] and e.salary.currency == "EUR"


def test_countries_keep_only_two_letter_codes_once():
    e = JobExtractionV1.model_validate(VALID_EXTRACTION | {"countries": ["us", "US", "USA", 1]})

    assert e.countries == ["US"]


@pytest.mark.parametrize(
    "patch",
    [
        {"seniority": "godlike"},
        {"remote": "sometimes"},
        {"unexpected": 1},
        {"years_experience_min": -1},
        {"schema_version": "job_extraction.v2"},
        {"salary": {"min": 1, "currency": "EURO"}},
        {"countries": "US"},
    ],
)
def test_invalid_extractions_are_rejected(patch):
    with pytest.raises(ValidationError):
        JobExtractionV1.model_validate(VALID_EXTRACTION | patch)


def test_salary_defaults_and_currency_passthrough():
    assert Salary().model_dump() == {
        "min": None,
        "max": None,
        "currency": None,
        "period": "unknown",
    }
    assert Salary.model_validate({"currency": None}).currency is None


def test_usage_sums_and_unknown_cost_propagates():
    a = Usage(prompt_tokens=10, completion_tokens=5, cost_usd=0.5, calls=1)
    b = Usage(prompt_tokens=1, completion_tokens=1, cost_usd=0.25, calls=1)

    total = a + b
    assert (total.prompt_tokens, total.completion_tokens, total.cost_usd, total.calls) == (
        11,
        6,
        0.75,
        2,
    )
    assert total.total_tokens == 17
    assert (a + Usage(cost_usd=None)).cost_usd is None


def test_dataset_row_round_trips_through_json():
    row = DatasetRow(
        posting_id="lever:x:1",
        board="lever",
        company="x",
        url="https://x",
        input_text="Title: T",
        input_sha256="0" * 64,
        output=JobExtractionV1.model_validate(VALID_EXTRACTION),
        prompt_version="extract.v1",
        model="m",
        usage=Usage(calls=1),
        created_at=datetime(2026, 12, 13, tzinfo=UTC),
    )

    assert DatasetRow.model_validate_json(row.model_dump_json()) == row
    assert row.schema_version == SCHEMA_VERSION
