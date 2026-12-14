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


class FakeLLM:
    """Scripted LLM: returns replies in order; a reply may be an exception to raise."""

    def __init__(self, *replies, model="openai/gpt-oss-120b"):
        self.replies = list(replies)
        self.model = model
        self.calls = []

    async def complete(
        self, messages, *, model, feature, max_tokens, json_mode=False, prompt_version=""
    ):
        from app.domain.ports import LLMReply

        self.calls.append(
            {
                "messages": messages,
                "model": model,
                "feature": feature,
                "max_tokens": max_tokens,
                "json_mode": json_mode,
                "prompt_version": prompt_version,
            }
        )
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, LLMReply):
            return reply
        return LLMReply(
            text=reply, model=self.model, prompt_tokens=100, completion_tokens=50, cache="miss"
        )


class MemoryCache:
    def __init__(self):
        self.rows = {}

    def get(self, posting_id, input_sha256, model, prompt_version):
        return self.rows.get((posting_id, input_sha256, model, prompt_version))

    def append(self, row):
        key = (row.posting_id, row.input_sha256, row.model, row.prompt_version)
        if key in self.rows:
            return False
        self.rows[key] = row
        return True


VALID_EXTRACTION = {
    "role_title": "ML Engineer",
    "role_family": "ai_ml_engineering",
    "seniority": "senior",
    "locations": ["Berlin"],
    "countries": ["de"],
    "remote": "hybrid",
    "salary": {"min": 80000, "max": 100000, "currency": "eur", "period": "year"},
    "years_experience_min": 5,
    "must_have_skills": ["Python", "PyTorch"],
    "nice_to_have_skills": ["Rust"],
    "languages": ["English"],
    "visa_sponsorship": "unknown",
}


class FakeEmbedder:
    """Bag-of-keywords vectors: texts sharing keywords are similar."""

    KEYWORDS = ("llm", "agent", "python", "ml", "sales", "backend", "data", "rag")

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return [[float(t.lower().count(k)) for k in self.KEYWORDS] + [0.01] for t in texts]


PROFILE = {
    "headline": "Senior AI engineer",
    "role_families": ["ai_ml_engineering", "software_engineering"],
    "seniority": ["mid", "senior", "staff"],
    "years_experience": 6,
    "skills": ["Python", "LLM"],
    "languages": ["English", "Italian"],
    "work_countries": ["it", "US", "GB", "Italy"],
    "remote_ok": True,
    "min_salary": 90000,
    "min_salary_currency": "eur",
}
