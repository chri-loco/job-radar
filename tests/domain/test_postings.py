import pytest
from pydantic import ValidationError

from app.domain.postings import (
    company_matches,
    make_posting_id,
    normalize_workplace,
    parse_posting_id,
    posting_matches,
)
from tests.fakes import company, posting


def test_posting_id_round_trips_and_keeps_colons_in_the_external_id():
    pid = make_posting_id("lever", "acme", "a:b")

    assert pid == "lever:acme:a:b"
    assert parse_posting_id(pid) == ("lever", "acme", "a:b")


@pytest.mark.parametrize("bad", ["", "lever:acme", "lever::1", "monster:acme:1"])
def test_parse_posting_id_rejects_malformed_or_unknown_board(bad):
    with pytest.raises(ValueError):
        parse_posting_id(bad)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Remote", "remote"),
        ("Remote - EU", "remote"),
        ("OnSite", "onsite"),
        ("on-site", "onsite"),
        ("In Office", "onsite"),
        ("hybrid", "hybrid"),
        ("unspecified", ""),
        (None, ""),
    ],
)
def test_normalize_workplace(raw, expected):
    assert normalize_workplace(raw) == expected


def test_company_slug_must_be_lowercase():
    with pytest.raises(ValidationError):
        company(slug="Acme")


def test_posting_matches_query_words_in_title_or_department():
    p = posting(title="Senior ML Engineer", department="AI Platform")

    assert posting_matches(p, "ml engineer")
    assert posting_matches(p, "platform senior")
    assert not posting_matches(p, "ml designer")


def test_posting_matches_location_words_and_remote():
    remote = posting(location="Berlin", workplace="remote")
    office = posting(location="Milan, Italy")

    assert posting_matches(remote, location="remote")
    assert posting_matches(office, location="milan")
    assert not posting_matches(office, location="remote")
    assert not posting_matches(office, remote_only=True)
    assert posting_matches(remote, remote_only=True)


def test_company_matches_query_board_and_tag():
    c = company(slug="anthropic", board="greenhouse", tags=["ai", "llm"])

    assert company_matches(c, "anthrop")
    assert company_matches(c, "llm", board="greenhouse", tag="AI")
    assert not company_matches(c, board="lever")
    assert not company_matches(c, tag="fintech")
    assert not company_matches(c, "openai")
