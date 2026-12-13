"""Company catalog loaded from a JSON file (``catalog/companies.json``)."""

import json
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from app.domain.postings import Company

_COMPANIES = TypeAdapter(list[Company])


def load_catalog(path: Path) -> list[Company]:
    """Read and validate the company catalog.

    Args:
        path: JSON file with a list of ``{slug, name, board, token, tags}`` objects.

    Returns:
        The companies, in file order.

    Raises:
        ValueError: If the file is missing, is not valid JSON, an entry is invalid, or two
            entries share a slug or a ``board:token`` pair.
    """
    try:
        companies = _COMPANIES.validate_python(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError as exc:
        raise ValueError(f"catalog not found: {path}") from exc
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ValueError(f"invalid catalog {path}: {exc}") from exc
    seen: set[str] = set()
    for company in companies:
        for key in (company.slug, f"{company.board}:{company.token}"):
            if key in seen:
                raise ValueError(f"duplicate catalog entry {key!r} in {path}")
            seen.add(key)
    return companies
