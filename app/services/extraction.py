"""Extraction use case: posting → ``job_extraction.v1`` through the LLM, cached in the dataset."""

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from pydantic import ValidationError

from app.domain.extraction import SCHEMA_VERSION, DatasetRow, JobExtractionV1, Usage
from app.domain.guard import injection_signals, validate_extraction
from app.domain.ports import ExtractionCache, LLMClient, LLMReply, Message
from app.domain.postings import Board, JobPosting
from app.domain.pricing import cost_usd
from app.domain.text import truncate
from app.domain.untrusted import DATA_RULES, wrap_untrusted

PROMPT_VERSION = "extract.v1"
FEATURE = "extraction"

SYSTEM_PROMPT = "\n".join(
    [
        f"You extract structured facts from one job posting into JSON (schema {SCHEMA_VERSION}).",
        "",
        DATA_RULES,
        "",
        "Return only a JSON object with exactly these keys:",
        "- role_title: the job title, without location, team code or requisition id.",
        "- role_family: one of ai_ml_engineering, data_science, data_engineering,"
        " software_engineering, research, product, design, sales_marketing, operations, other."
        " ai_ml_engineering = building ML/LLM systems, models or AI features in production;"
        " research = research scientist/engineer roles focused on new methods;"
        " program/project managers -> product; sales engineers, solutions architects,"
        " pre-sales, account managers and customer-facing consultants -> sales_marketing;"
        " IT, security operations, support and business operations -> operations.",
        "- seniority: one of intern, junior, mid, senior, staff, principal, lead, manager, unknown."
        " Take it from the title first (Intern; Junior/Associate/Entry/Graduate -> junior;"
        " Senior/Sr -> senior; Staff; Principal; Lead/Tech Lead -> lead;"
        " Manager/Head/Director/VP -> manager; Senior Staff/Staff+ -> staff; New Grad -> junior)."
        " Manager means managing people: Product/Account/Program Manager is a function, not a"
        " level. Without a level word use the required years (0-2 junior, 3-5 mid, 6+ senior);"
        " otherwise unknown.",
        "- locations: cities or regions where the job can be done, as written.",
        "- countries: ISO 3166-1 alpha-2 codes of those locations (e.g. US, GB, DE, IT).",
        "- remote: remote (can be done from home), hybrid (some office days required),"
        " onsite (in office) or unknown.",
        '- salary: null unless the posting states pay. Otherwise {"min": number, "max": number,'
        ' "currency": ISO 4217 code, "period": "year"|"month"|"day"|"hour"|"unknown"};'
        ' plain numbers (150000, not "150k"); if several ranges are listed (by location or'
        " level) use the first one.",
        "- years_experience_min: the overall years of experience required for the role (the"
        " general requirement, not years in a sub-skill or in people management), or null.",
        "- must_have_skills: up to 15 short items (technologies, methods, domains) required.",
        "- nice_to_have_skills: up to 10 short items listed as preferred or a bonus.",
        "- languages: human languages required (e.g. English, German); [] if none stated.",
        "- visa_sponsorship: yes, no or unknown.",
        "Use only facts written in the posting. Never guess a salary.",
    ]
)


class ExtractionError(Exception):
    """The model did not return a valid extraction, even after one repair attempt."""


@dataclass(frozen=True)
class ExtractionResult:
    """An extraction and how it was obtained.

    Attributes:
        extraction: The extraction after output validation (``validate_extraction``).
        row: The dataset row (stored or retrieved); its output is the model's raw extraction,
            so the dataset records what the teacher said and validation can evolve.
        cached: True if it came from the dataset without an LLM call.
        raw: The model's extraction before validation (the M5 eval compares the two).
        warnings: What validation removed, and instruction-like text found in the posting.
    """

    extraction: JobExtractionV1
    row: DatasetRow
    cached: bool
    raw: JobExtractionV1 | None = None
    warnings: tuple[str, ...] = ()


def checked(raw: JobExtractionV1, text: str) -> tuple[JobExtractionV1, tuple[str, ...]]:
    """Validate an extraction against its text and collect the warnings.

    Args:
        raw: Model output.
        text: The posting text it was made from.

    Returns:
        The validated extraction and the warnings.
    """
    extraction, warnings = validate_extraction(raw, text)
    signals = injection_signals(text)
    if signals:
        warnings.append("instruction-like text in the posting: " + ", ".join(signals))
    return extraction, tuple(warnings)


def render_posting(posting: JobPosting, max_chars: int) -> str:
    """The exact posting text given to the model: board fields, then the description.

    Args:
        posting: The posting.
        max_chars: Description budget; longer descriptions are cut.

    Returns:
        Plain text (untrusted: it goes inside a data block).
    """
    description, _ = truncate(posting.description, max_chars)
    lines = [
        f"Title: {posting.title}",
        f"Company: {posting.company_name}",
        f"Locations: {'; '.join(posting.locations) or posting.location or 'not stated'}",
        f"Workplace (board field): {posting.workplace or 'not stated'}",
        f"Employment type (board field): {posting.employment_type or 'not stated'}",
        f"Compensation (board field): {posting.compensation or 'not stated'}",
        "Description:",
        description,
    ]
    return "\n".join(lines)


def parse_extraction(text: str) -> JobExtractionV1:
    """Parse a model reply into the schema, tolerating code fences and extra keys.

    Args:
        text: Raw assistant content.

    Returns:
        The validated extraction.

    Raises:
        ValueError: If the reply is not a JSON object or does not validate.
    """
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end < start:
        raise ValueError("reply contains no JSON object")
    data = json.loads(body[start : end + 1])
    if not isinstance(data, dict):  # pragma: no cover - a {...} slice always decodes to a dict
        raise ValueError("reply is not a JSON object")
    known = {k: v for k, v in data.items() if k in JobExtractionV1.model_fields}
    known["schema_version"] = SCHEMA_VERSION
    try:
        return JobExtractionV1.model_validate(known)
    except ValidationError as exc:
        raise ValueError(str(exc)) from exc


class ExtractionService:
    """Extract postings with one model, reusing stored extractions of identical inputs."""

    def __init__(
        self,
        llm: LLMClient,
        cache: ExtractionCache,
        model: str,
        clock: Callable[[], datetime],
        nonce: Callable[[], str],
        max_chars: int = 8000,
        max_tokens: int = 2500,
    ) -> None:
        """Bind the dependencies.

        Args:
            llm: LLM client (gateway).
            cache: Dataset of previous extractions (also where new ones are written).
            model: Model id.
            clock: UTC clock for ``created_at``.
            nonce: Random hex token generator for data-block markers.
            max_chars: Description budget per posting.
            max_tokens: Completion cap per call (reasoning included).
        """
        self._llm = llm
        self._cache = cache
        self.model = model
        self._clock = clock
        self._nonce = nonce
        self.max_chars = max_chars
        self._max_tokens = max_tokens

    def _usage(self, reply: LLMReply) -> Usage:
        """Usage of one call at list price.

        Args:
            reply: LLM reply.

        Returns:
            Its usage.
        """
        return Usage(
            prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens,
            cost_usd=cost_usd(reply.model, reply.prompt_tokens, reply.completion_tokens),
            calls=1,
        )

    async def extract(self, posting: JobPosting, use_cache: bool = True) -> ExtractionResult:
        """Extract one posting (or return the stored extraction of the same input).

        Args:
            posting: The posting, with its description.
            use_cache: Reuse a stored extraction of the same input, model and prompt.

        Returns:
            The extraction and its dataset row.
        """
        return await self.extract_text(
            posting_id=posting.id,
            board=posting.board,
            company=posting.company,
            url=posting.url,
            text=render_posting(posting, self.max_chars),
            use_cache=use_cache,
        )

    async def extract_text(
        self,
        *,
        posting_id: str,
        board: Board,
        company: str,
        url: str,
        text: str,
        use_cache: bool = True,
    ) -> ExtractionResult:
        """Extract an already rendered posting text (used by the evals on frozen samples).

        Args:
            posting_id: Global posting id.
            board: Board the posting comes from.
            company: Company slug.
            url: Public posting URL.
            text: Posting text as produced by ``render_posting``.
            use_cache: Reuse a stored extraction of the same input, model and prompt.

        Returns:
            The extraction and its dataset row.

        Raises:
            ExtractionError: If the reply is invalid twice in a row.

        ``LLMError`` from the client propagates unchanged.
        """
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if use_cache:
            stored = self.stored(posting_id, text)
            if stored is not None:
                return stored
        messages = [
            Message(role="system", content=SYSTEM_PROMPT),
            Message(
                role="user",
                content=f"Extract {SCHEMA_VERSION} from this posting.\n\n"
                + wrap_untrusted(text, self._nonce()),
            ),
        ]
        reply = await self._call(messages)
        usage = self._usage(reply)
        try:
            raw = parse_extraction(reply.text)
        except ValueError as first_error:
            messages += [
                Message(role="assistant", content=reply.text),
                Message(
                    role="user",
                    content=f"That was not a valid {SCHEMA_VERSION} object: {first_error}. "
                    "Return the corrected JSON object only.",
                ),
            ]
            reply = await self._call(messages)
            usage += self._usage(reply)
            try:
                raw = parse_extraction(reply.text)
            except ValueError as exc:
                raise ExtractionError(f"invalid extraction for {posting_id}: {exc}") from exc
        extraction, warnings = checked(raw, text)
        row = DatasetRow(
            posting_id=posting_id,
            board=board,
            company=company,
            url=url,
            input_text=text,
            input_sha256=sha,
            output=raw,  # the model's own answer; validation is re-applied on every read
            prompt_version=PROMPT_VERSION,
            model=reply.model,
            usage=usage,
            created_at=self._clock(),
        )
        if reply.model == self.model:  # a gateway fallback model never enters the dataset
            self._cache.append(row)
        return ExtractionResult(extraction, row, cached=False, raw=raw, warnings=warnings)

    def stored(self, posting_id: str, text: str) -> ExtractionResult | None:
        """The stored extraction of this exact input by this model and prompt, if any.

        Args:
            posting_id: Global posting id.
            text: Posting text as produced by ``render_posting``.

        Returns:
            The cached result, or None (no call is made either way).
        """
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        row = self._cache.get(posting_id, sha, self.model, PROMPT_VERSION)
        if row is None:
            return None
        extraction, warnings = checked(row.output, text)
        return ExtractionResult(extraction, row, cached=True, raw=row.output, warnings=warnings)

    async def _call(self, messages: list[Message]) -> LLMReply:
        """One extraction call in JSON mode.

        Args:
            messages: Conversation.

        Returns:
            The reply.
        """
        return await self._llm.complete(
            messages,
            model=self.model,
            feature=FEATURE,
            max_tokens=self._max_tokens,
            json_mode=True,
            prompt_version=PROMPT_VERSION,
        )
