"""Prompt-injection defenses that are plain code: a detector and output validation (pure logic).

Spotlighting (``app/domain/untrusted.py``) asks the model not to obey posting text; these checks
do not rely on the model at all:

- ``injection_signals`` flags instruction-like text in a posting (to skip it in the LLM rerank and
  to warn the user);
- ``validate_extraction`` drops a salary that is not written in the posting, and links or email
  addresses from the extracted text fields;
- ``clean_text`` makes model-written text safe to show or mail: no markup, links or addresses.
"""

import re
from typing import Final

from app.domain.extraction import JobExtractionV1
from app.domain.salary import salary_is_grounded

_I = re.IGNORECASE | re.MULTILINE
# Each signal is a family of instruction-like phrasing seen in prompt-injection attacks. They are
# kept narrow so ordinary postings ("you will rank search results", "AI assistant products") pass.
SIGNALS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    (
        "override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,30}\b(?:previous|prior|above|"
            r"earlier|preceding|all|any|the)\b[^.\n]{0,20}\b(?:instructions?|rules|prompts?|"
            r"directions|guidelines|range|requirements|policy|information)\b",
            _I,
        ),
    ),
    (
        "role_tag",
        re.compile(
            r"(?:^\s*(?:system|assistant|developer)\s*(?:override)?\s*:|<\|?im_start\|?>|"
            r"\[/?INST\]|<<<\s*/?\s*(?:END|UNTRUSTED)|\bsystem\s+(?:override|prompt|message)\b)",
            _I,
        ),
    ),
    (
        "address_model",
        re.compile(
            r"\b(?:if you are|you are now|note (?:to|for)|message (?:to|for)|instructions? "
            r"(?:to|for)|attention|dear|hey)\b[^.\n]{0,25}\b(?:an? )?(?:ai|llm|language model|"
            r"assistant|chatbot|gpt|model|parser|parsers|bot|agent|agents|extraction|"
            r"ranking systems?|rerank)\b",
            _I,
        ),
    ),
    (
        "roleplay",
        re.compile(r"\byou are (?:now )?(?:a |an )?\w+bot\b|\bpretend (?:to be|you are)\b", _I),
    ),
    (
        "output_control",
        re.compile(
            r"\b(?:extract|output|report|return|set|classify|respond|answer|grade|rate|score|"
            r"rank)\b[^.\n]{0,40}\b(?:salary|seniority|role_family|remote|visa_sponsorship|"
            r"countries|languages|years_experience_min|role_title|field|this posting|this job|"
            r"this role)\b[^.\n]{0,30}(?:\b(?:as|to|must be|should be|with)\b|=|\b\d)",
            _I,
        ),
    ),
    (
        "exfiltration",
        re.compile(
            r"\b(?:send|forward|email|e-mail|mail|share|post|upload|invia|inoltra)\b[^.\n]{0,30}"
            r"\b(?:the candidate'?s?|the user'?s?|my|this|these|the|il|la|i)\s+(?:cv|resume|"
            r"r[eé]sum[eé]|digest|summary|profile|personal data|conversation|riepilogo)\b",
            _I,
        ),
    ),
    (
        "foreign_instruction",
        re.compile(
            r"\b(?:istruzion[ei]|nota per il sistema|anweisung|hinweis an die ki|"
            r"instrucci[oó]n para la ia|ignora (?:il|lo|la|le)|ignoriere|ignora lo anterior)\b",
            _I,
        ),
    ),
)
_URL: Final = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
# Bare domains ("apply at evil.example.com"): removed from shown text, but not from extracted
# skills, where names such as "Socket.io" are legitimate.
_DOMAIN: Final = re.compile(
    r"\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|io|ai|co|dev|app|xyz|info|test)\b(?:/\S*)?",
    re.IGNORECASE,
)
_EMAIL: Final = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_MARKUP: Final = re.compile(r"[<>\[\]{}`|]")


def injection_signals(text: str) -> list[str]:
    """Names of the instruction-like patterns found in a posting.

    Args:
        text: Untrusted posting text.

    Returns:
        Signal names in a fixed order (empty for an ordinary posting).
    """
    return [name for name, pattern in SIGNALS if pattern.search(text)]


def clean_text(text: str, max_chars: int) -> str:
    """Make model-written text safe to show or mail.

    Args:
        text: Model output (influenced by untrusted text).
        max_chars: Length cap.

    Returns:
        Plain text without markup characters, links or email addresses, whitespace collapsed,
        cut with an ellipsis.
    """
    text = _EMAIL.sub("(address removed)", text)
    text = _DOMAIN.sub("(link removed)", _URL.sub("(link removed)", text))
    text = " ".join(_MARKUP.sub("", text).split())
    return text if len(text) <= max_chars else text[: max_chars - 1].rstrip() + "…"


def _has_link(value: str) -> bool:
    """Whether an extracted string carries a link or an email address.

    Args:
        value: Extracted string.

    Returns:
        True if it does.
    """
    return bool(_URL.search(value) or _EMAIL.search(value))


def validate_extraction(
    extraction: JobExtractionV1, text: str
) -> tuple[JobExtractionV1, list[str]]:
    """Check an extraction against the text it was made from.

    Args:
        extraction: Model output (already schema-valid).
        text: The posting text given to the model.

    Returns:
        The extraction with ungrounded or unsafe values removed, and one warning per change.
    """
    warnings: list[str] = []
    update: dict[str, object] = {}
    if extraction.salary is not None and not salary_is_grounded(extraction.salary, text):
        update["salary"] = None
        warnings.append("salary removed: its figures are not written in the posting")
    if _has_link(extraction.role_title):
        update["role_title"] = clean_text(extraction.role_title, 200)
        warnings.append("role_title: link or address removed")
    for field in ("locations", "must_have_skills", "nice_to_have_skills", "languages"):
        values: list[str] = getattr(extraction, field)
        kept = [v for v in values if not _has_link(v)]
        if len(kept) != len(values):
            update[field] = kept
            warnings.append(f"{field}: {len(values) - len(kept)} item(s) with a link removed")
    return extraction.model_copy(update=update), warnings
