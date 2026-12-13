"""Shared test doubles (not a mirrored module)."""

import json
from datetime import UTC, datetime
from pathlib import Path

from app.domain.postings import BoardError, Company, JobPosting, make_posting_id

FIXTURES = Path(__file__).parent / "fixtures"


def fixture(name: str):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def company(slug="acme", board="greenhouse", token=None, name=None, tags=()):
    return Company(
        slug=slug, name=name or slug.title(), board=board, token=token or slug, tags=list(tags)
    )


def posting(
    external_id="1",
    co=None,
    title="ML Engineer",
    day=1,
    description="",
    workplace="",
    location="Berlin",
    department="Engineering",
    **extra,
):
    co = co or company()
    return JobPosting(
        id=make_posting_id(co.board, co.token, external_id),
        board=co.board,
        company=co.slug,
        company_name=co.name,
        external_id=external_id,
        title=title,
        location=location,
        locations=[location] if location else [],
        department=department,
        workplace=workplace,
        url=f"https://example.test/{external_id}",
        published_at=datetime(2026, 12, day, tzinfo=UTC) if day else None,
        description=description,
        **extra,
    )


class FakeBoard:
    def __init__(self, board="greenhouse", jobs=None, details=None, fail=None):
        self.board = board
        self.jobs = jobs or {}
        self.details = details or {}
        self.fail = set(fail or ())
        self.list_calls = []
        self.get_calls = []

    async def list_jobs(self, company):
        self.list_calls.append(company.slug)
        if company.slug in self.fail:
            raise BoardError("boom")
        return list(self.jobs.get(company.slug, []))

    async def get_job(self, company, external_id):
        self.get_calls.append((company.slug, external_id))
        if company.slug in self.fail:
            raise BoardError("boom")
        return self.details.get(external_id)


class Clock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now
