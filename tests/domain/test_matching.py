import pytest

from app.domain.extraction import JobExtractionV1, Salary
from app.domain.matching import (
    CandidateProfile,
    cosine,
    dcg,
    filter_reasons,
    ndcg_at_k,
    precision_at_k,
    seniority_fits,
    yearly_usd,
)
from tests.fakes import PROFILE


def _profile(**changes):
    return CandidateProfile.model_validate({**PROFILE, **changes})


def _job(**changes):
    base = {
        "role_title": "AI Engineer",
        "role_family": "ai_ml_engineering",
        "seniority": "senior",
        "countries": ["US"],
        "remote": "hybrid",
        "languages": ["English"],
    }
    return JobExtractionV1.model_validate({**base, **changes})


def test_profile_cleans_countries_and_currency():
    profile = _profile()
    assert profile.work_countries == ["IT", "US", "GB"]
    assert profile.min_salary_currency == "EUR"
    assert CandidateProfile(min_salary_currency=None).min_salary_currency is None
    with pytest.raises(ValueError):
        CandidateProfile.model_validate({"work_countries": "US"})


def test_yearly_usd():
    assert yearly_usd(100, "EUR", "year") == pytest.approx(108)
    assert yearly_usd(10, "USD", "month") == 120
    assert yearly_usd(10, "XXX", "year") is None
    assert yearly_usd(10, "USD", "unknown") is None
    assert yearly_usd(10, None, "year") is None


def test_a_matching_posting_passes():
    assert filter_reasons(_job(), _profile()) == []


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"role_family": "sales_marketing"}, "role family sales_marketing"),
        ({"seniority": "manager"}, "seniority manager"),
        ({"seniority": "intern"}, "seniority intern"),
        ({"languages": ["German"]}, "requires German"),
        ({"countries": ["BR"]}, "location BR"),
        (
            {"salary": Salary(min=50000, max=60000, currency="USD", period="year")},
            "salary below 90,000 EUR",
        ),
    ],
)
def test_each_hard_filter(changes, reason):
    assert filter_reasons(_job(**changes), _profile()) == [reason]


def test_unknown_facts_never_fail_a_filter():
    job = _job(
        seniority="unknown",
        countries=[],
        languages=[],
        salary=Salary(min=None, max=None, currency=None, period="unknown"),
    )
    assert filter_reasons(job, _profile()) == []
    odd_salary = _job(salary=Salary(min=1, max=2, currency="XXX", period="year"))
    assert filter_reasons(odd_salary, _profile()) == []


def test_remote_anywhere_and_empty_profile_lists_pass():
    remote = _job(remote="remote", countries=[])
    assert filter_reasons(remote, _profile(work_countries=["IT"])) == []
    open_profile = CandidateProfile()
    assert filter_reasons(_job(role_family="other", countries=["BR"]), open_profile) == []


def test_remote_in_a_foreign_country_is_still_a_location_mismatch():
    assert filter_reasons(_job(remote="remote", countries=["BR"]), _profile()) == ["location BR"]


def test_cosine():
    assert cosine([1, 0], [1, 0]) == 1
    assert cosine([1, 0], [0, 1]) == 0
    assert cosine([0, 0], [1, 1]) == 0


def test_ndcg_and_precision():
    assert dcg([3, 0], 2) == pytest.approx(7)
    assert ndcg_at_k([3, 2, 0], [0, 2, 3], k=10) == 1
    assert ndcg_at_k([0, 2, 3], [0, 2, 3], k=10) < 1
    assert ndcg_at_k([0, 0], [0, 0]) == 1.0
    assert precision_at_k([3, 1, 2, 0], 4) == 0.5
    assert precision_at_k([3], 0) == 0.0


def test_seniority_ladder_accepts_adjacent_levels():
    accepted = ["senior", "staff"]
    assert seniority_fits("mid", accepted) and seniority_fits("lead", accepted)
    assert seniority_fits("principal", accepted)
    assert not seniority_fits("junior", accepted) and not seniority_fits("manager", accepted)
    assert seniority_fits("manager", ["manager"]) and seniority_fits("unknown", accepted)
    assert seniority_fits("intern", []) and not seniority_fits("mid", ["manager"])
