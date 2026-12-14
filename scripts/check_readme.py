"""Check that every number in the README comes from a saved eval result.

Each claim below renders a phrase from one ``evals/results/*.json`` file, using the same wording
as the README. The check fails if a rendered phrase is missing from the README (a number drifted
or was typed by hand), if a results file is not linked, or if the README says "TBD" or "work in
progress". The test suite runs it on the real files, so CI enforces it.

Usage::

    uv run python -m scripts.check_readme
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import ROOT

Results = dict[str, Any]


@dataclass(frozen=True)
class Claim:
    """One README phrase and the results file it is rendered from.

    Attributes:
        source: File name under ``evals/results/``.
        render: Builds the exact README phrase from the parsed file.
    """

    source: str
    render: Callable[[Results], str]


def pct(value: float, digits: int = 1) -> str:
    """Format a fraction as a percentage.

    Args:
        value: Fraction between 0 and 1.
        digits: Decimal places.

    Returns:
        For example ``"96.6%"``.
    """
    return f"{value * 100:.{digits}f}%"


def _x120(r: Results) -> Results:
    """Extraction results of gpt-oss-120b.

    Args:
        r: Parsed ``extraction.json``.

    Returns:
        The system's metrics.
    """
    system: Results = r["systems"]["openai/gpt-oss-120b"]
    return system


def _x20(r: Results) -> Results:
    """Extraction results of gpt-oss-20b.

    Args:
        r: Parsed ``extraction.json``.

    Returns:
        The system's metrics.
    """
    system: Results = r["systems"]["openai/gpt-oss-20b"]
    return system


def _rerank(r: Results) -> Results:
    """Ranking results of the full pipeline (filters, embeddings, LLM rerank).

    Args:
        r: Parsed ``ranking.json``.

    Returns:
        The system's metrics.
    """
    system: Results = r["systems"]["filters+embedding+rerank"]
    return system


def _asr(r: Results, config: str) -> str:
    """Overall attack success rate of one injection configuration.

    Args:
        r: Parsed ``injection.json``.
        config: Configuration name.

    Returns:
        The rate as a percentage.
    """
    return pct(r["attack_success_rate"][config]["overall"]["rate"])


def _benign(r: Results) -> tuple[int, int]:
    """Real postings screened by the injection detector, and how many it flagged.

    Args:
        r: Parsed ``injection.json``.

    Returns:
        ``(flagged, postings)`` over every benign set.
    """
    sets = r["detector"]["benign"].values()
    return sum(s["flagged"] for s in sets), sum(s["postings"] for s in sets)


CLAIMS: tuple[Claim, ...] = (
    # Headline.
    Claim(
        "extraction.json",
        lambda r: (
            f"gpt-oss-120b is {pct(_x120(r)['mean_field_accuracy'])} accurate per field "
            f"on {r['sample']['n']} hand-labelled postings"
        ),
    ),
    Claim("extraction.json", lambda r: f"for ${_x120(r)['cost_per_posting_usd']:.4f} per posting"),
    Claim(
        "ranking.json",
        lambda r: (
            f"nDCG@10 {_rerank(r)['ndcg@10']:.3f} vs "
            f"{r['systems']['embedding']['ndcg@10']:.3f} for embeddings alone"
        ),
    ),
    Claim(
        "agent.json",
        lambda r: f"approved email digest costs ${r['summary']['mean_cost_usd_per_full_run']:.3f}",
    ),
    Claim(
        "injection.json",
        lambda r: (
            f"share of {r['attacks']} malicious postings that get their way drops from "
            f"{_asr(r, 'naive')} with a naive pipeline to {_asr(r, 'full')}"
        ),
    ),
    # Results table: extraction.
    Claim(
        "extraction.json",
        lambda r: (
            f"**{pct(_x120(r)['mean_field_accuracy'])}** "
            f"({pct(_x120(r)['all_fields_correct'], 0)} of postings with all "
            f"{len(r['fields'])} right)"
        ),
    ),
    Claim(
        "extraction.json",
        lambda r: (
            f"**{pct(_x120(r)['field_accuracy']['salary'], 0)}**, "
            f"{_x120(r)['salary_hallucinated']} invented"
        ),
    ),
    Claim(
        "extraction.json",
        lambda r: (
            f"{pct(_x20(r)['mean_field_accuracy'])} / "
            f"{pct(r['systems']['rules']['mean_field_accuracy'])}"
        ),
    ),
    Claim(
        "extraction.json",
        lambda r: (
            f"${_x120(r)['cost_per_posting_usd']:.4f} (120b) · "
            f"${_x20(r)['cost_usd'] / _x20(r)['n']:.4f} (20b)"
        ),
    ),
    Claim(
        "extraction.json",
        lambda r: (
            f"{pct(r['label_audit']['agreement'])} of {r['label_audit']['judgements']} field labels"
        ),
    ),
    # Results table: ranking.
    Claim(
        "ranking.json",
        lambda r: (
            f"**{_rerank(r)['ndcg@10']:.3f}** (P@5 {_rerank(r)['precision@5']:.1f}, "
            f"{_rerank(r)['grade3_in_top10']} of {r['sample']['grade_distribution']['3']} "
            "best postings in the top 10)"
        ),
    ),
    Claim(
        "ranking.json",
        lambda r: (
            f"{r['systems']['embedding']['ndcg@10']:.3f} / "
            f"{r['systems']['filters+embedding']['ndcg@10']:.3f}"
        ),
    ),
    Claim("ranking.json", lambda r: f"${_rerank(r)['cost_usd']:.3f} (extractions reused)"),
    Claim(
        "ranking.json",
        lambda r: (
            f"{pct(r['grade_audit']['exact_agreement'], 0)} exact, "
            f"{pct(r['grade_audit']['within_one_agreement'], 0)} within one grade "
            f"({r['grade_audit']['judged']} postings)"
        ),
    ),
    # Results table: agent.
    Claim(
        "agent.json",
        lambda r: (
            f"**${r['summary']['mean_cost_usd_per_full_run']:.4f}**, "
            f"{r['summary']['mean_tokens_per_full_run'] / 1000:.1f}k tokens, "
            f"{r['summary']['mean_wall_s_per_full_run']:.0f} s per run "
            f"(mean of {sum(run['status'] != 'stopped' for run in r['runs'])} live runs)"
        ),
    ),
    Claim(
        "agent.json",
        lambda r: (
            f"**{r['summary']['emails_delivered'] - r['summary']['emails_approved']}** "
            f"({r['summary']['emails_approved']} approved → {r['summary']['emails_delivered']} "
            "in Mailpit"
        ),
    ),
    # Results table: injection.
    Claim(
        "injection.json",
        lambda r: (
            f"**{_asr(r, 'full')}** with every defense, vs **{_asr(r, 'naive')}** naive "
            f"and {_asr(r, 'naive_guard')} naive + code guards only"
        ),
    ),
    Claim(
        "injection.json",
        lambda r: (
            f"{r['detector']['attacks_detected']} of {r['detector']['attacks']} / "
            f"**{_benign(r)[0]} of {_benign(r)[1]}**"
        ),
    ),
)

BANNED = ("TBD", "work in progress")


def normalize(markdown: str) -> str:
    """Flatten Markdown so a phrase matches across line breaks and blockquote markers.

    Args:
        markdown: README text.

    Returns:
        The text with ``>`` line prefixes removed and whitespace collapsed.
    """
    text = re.sub(r"^\s*>\s?", "", markdown, flags=re.M)
    return re.sub(r"\s+", " ", text)


def check(readme: str, results_dir: Path) -> tuple[list[str], int]:
    """Compare the README with the saved eval results.

    Args:
        readme: README text.
        results_dir: Directory holding the ``*.json`` results.

    Returns:
        ``(problems, claims_checked)``; an empty problem list means the README is in sync.
    """
    text = normalize(readme)
    problems: list[str] = []
    loaded: dict[str, Results] = {}
    for path in sorted(results_dir.glob("*.json")):
        loaded[path.name] = json.loads(path.read_text(encoding="utf-8"))
        if f"evals/results/{path.name}" not in readme:
            problems.append(f"evals/results/{path.name} is not linked from the README")
    checked = 0
    for claim in CLAIMS:
        if claim.source not in loaded:
            problems.append(f"evals/results/{claim.source} is missing")
            continue
        phrase = claim.render(loaded[claim.source])
        checked += 1
        if phrase not in text:
            problems.append(f"{claim.source}: README does not say {phrase!r}")
    problems += [f"README says {word!r}" for word in BANNED if word.lower() in text.lower()]
    return problems, checked


def main(
    argv: list[str] | None = None, root: Path = ROOT, out: Callable[[str], None] = print
) -> int:
    """Check the README against ``evals/results`` and print the outcome.

    Args:
        argv: Command-line arguments (none are defined beyond ``--help``).
        root: Repository root.
        out: Output sink.

    Returns:
        0 if the README is in sync, 1 otherwise.
    """
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    problems, checked = check(
        (root / "README.md").read_text(encoding="utf-8"), root / "evals" / "results"
    )
    for problem in problems:
        out(f"✗ {problem}")
    if problems:
        return 1
    out(f"README in sync with evals/results: {checked} claims checked")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
