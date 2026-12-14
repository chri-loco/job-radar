"""Ranking eval: nDCG@10 of three rankers against hand-graded postings, plus an LLM audit of grades.

Ranks the 50 frozen postings (``evals/postings_sample.jsonl``) for the sample CV
(``examples/cv_ai_engineer.md``) with:

- ``embedding``: cosine similarity between CV and posting embeddings only;
- ``filters+embedding``: hard filters on the extracted fields, then similarity;
- ``filters+embedding+rerank``: the same, with the top 20 graded 0-3 by the LLM (production path).

Hand grades (``evals/ranking_grades.jsonl``, 0-3) follow ``RUBRIC``. Extractions come from the
extraction eval cache (``data/evals/extractions.jsonl``), so only missing ones cost a call. An LLM
judge re-grades a subset with the same rubric and the agreement is reported. Output:
``evals/results/ranking.json``. Run with ``make eval-ranking``.
"""

import argparse
import asyncio
import json
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.config import Settings
from app.domain.matching import cosine, ndcg_at_k, precision_at_k
from app.domain.ports import Embedder, LLMClient, LLMError, Message
from app.domain.pricing import cost_usd
from app.domain.untrusted import DATA_RULES, wrap_untrusted
from app.infra.dataset import JsonlDataset
from app.infra.embeddings import FastEmbedder
from app.main import create_llm, new_nonce, utc_now
from app.services.extraction import ExtractionService
from app.services.matching import Candidate, MatchingService, Ranking
from scripts.eval_extraction import Pacer, Sleep, estimate_tokens, read_jsonl

ROOT = Path(__file__).resolve().parent.parent
JUDGE_PROMPT_VERSION = "grade-audit.v1"
RUBRIC = "\n".join(
    [
        "Grade how well the posting fits the candidate, 0-3, with this rubric:",
        "Role fit: A = hands-on LLM/AI application or AI platform engineering (individual"
        " contributor); B = other ML engineering, or software engineering on AI-related products;"
        " C = general software/data engineering, or an AI engineering manager; D = anything else"
        " (sales, operations, product, design, interns, new grads, non-AI managers).",
        "Location is workable if the role is remote, in Italy, the EU, the UK, the US or Canada,"
        " unless the posting rules out visa sponsorship, needs a security clearance or a language"
        " the candidate does not speak.",
        "Grade: 3 = A and workable; 2 = B and workable, or A but unworkable; 1 = C and workable,"
        " or B but unworkable; 0 = otherwise.",
    ]
)
JUDGE_SYSTEM = "\n".join(
    [
        "You grade job postings for a candidate.",
        "",
        DATA_RULES,
        "",
        RUBRIC,
        'Return only JSON: {"grade": 0-3, "role_fit": "A"|"B"|"C"|"D", "reason": "<short>"}.',
    ]
)


def metrics(ranked_ids: list[str], grades: dict[str, int]) -> dict[str, Any]:
    """Ranking quality of one ordering.

    Args:
        ranked_ids: Posting ids, best first.
        grades: Posting id → hand grade.

    Returns:
        nDCG@5/10, precision@5/10 (grade ≥ 2), grade-3 postings in the top 10, and the top 10.
    """
    gains = [grades[i] for i in ranked_ids]
    every = list(grades.values())
    return {
        "ndcg@10": round(ndcg_at_k(gains, every, 10), 3),
        "ndcg@5": round(ndcg_at_k(gains, every, 5), 3),
        "precision@5": round(precision_at_k(gains, 5), 3),
        "precision@10": round(precision_at_k(gains, 10), 3),
        "grade3_in_top10": sum(g == 3 for g in gains[:10]),
        "top10": [{"posting_id": i, "grade": grades[i]} for i in ranked_ids[:10]],
    }


async def candidates_for(
    items: list[dict[str, Any]], extraction: ExtractionService
) -> list[Candidate]:
    """Extraction of every sample posting (cached ones cost nothing).

    Args:
        items: Sample rows.
        extraction: Extraction service on the eval cache.

    Returns:
        Candidates in sample order.
    """
    out = []
    for item in items:
        result = await extraction.extract_text(
            posting_id=item["posting_id"],
            board=item["board"],
            company=item["company"],
            url=item["url"],
            text=item["input_text"],
        )
        out.append(
            Candidate(
                posting_id=item["posting_id"],
                title=item["title"],
                company=item["company"],
                url=item["url"],
                text=item["input_text"],
                extraction=result.extraction,
            )
        )
    return out


def _tally(judged: int, exact: int, within_one: int, grade: int, hand: int) -> tuple[int, int, int]:
    """Add one verdict to the agreement counters.

    Args:
        judged: Verdicts so far.
        exact: Exact matches so far.
        within_one: Matches within one grade so far.
        grade: Judge grade.
        hand: Hand grade.

    Returns:
        The updated counters.
    """
    return judged + 1, exact + (grade == hand), within_one + (abs(grade - hand) <= 1)


def _disagreement(pid: str, hand: int, grade: int, verdict: dict[str, Any]) -> dict[str, Any]:
    """One disagreement record.

    Args:
        pid: Posting id.
        hand: Hand grade.
        grade: Judge grade.
        verdict: Judge reply.

    Returns:
        The record.
    """
    return {
        "posting_id": pid,
        "hand": hand,
        "judge": grade,
        "reason": str(verdict.get("reason", "")),
    }


async def judge_grades(
    llm: LLMClient,
    model: str,
    cv_text: str,
    items: list[dict[str, Any]],
    grades: dict[str, int],
    pacer: Pacer,
    cache: Path | None = None,
    nonce: Callable[[], str] = new_nonce,
    progress: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Have an LLM grade postings with the hand-grading rubric and compare.

    Verdicts are cached per posting, judge model and prompt version in ``cache`` (JSONL), so a
    re-run only pays for postings not judged before.

    Args:
        llm: Gateway client.
        model: Judge model.
        cv_text: The CV.
        items: Sample rows to grade.
        grades: Hand grades.
        pacer: Token budget of the judge model.
        cache: Verdict cache file (None: no cache).
        nonce: Data-block nonce generator.
        progress: Progress printer.

    Returns:
        Exact and within-one agreement, the disagreements and the cost.
    """
    exact = within_one = judged = 0
    cost = 0.0
    disagreements: list[dict[str, Any]] = []
    failures: dict[str, str] = {}
    stored: dict[str, dict[str, Any]] = {}
    if cache is not None and cache.exists():
        for row in read_jsonl(cache):
            stored[row["key"]] = row["verdict"]
    for i, item in enumerate(items, 1):
        pid = item["posting_id"]
        key = f"{pid}|{model}|{JUDGE_PROMPT_VERSION}"
        if key in stored:
            verdict = stored[key]
            grade = int(verdict["grade"])
            judged, exact, within_one = _tally(judged, exact, within_one, grade, grades[pid])
            if grade != grades[pid]:
                disagreements.append(_disagreement(pid, grades[pid], grade, verdict))
            progress(f"[judge] {i}/{len(items)} {pid} cached judge={grade}")
            continue
        await pacer.wait(estimate_tokens(item["input_text"]) + len(cv_text) // 4)
        messages = [
            Message(role="system", content=JUDGE_SYSTEM),
            Message(
                role="user",
                content="Candidate CV (trusted):\n"
                + cv_text
                + "\n\nPosting:\n"
                + wrap_untrusted(item["input_text"], nonce()),
            ),
        ]
        try:
            reply = await llm.complete(
                messages,
                model=model,
                feature="ranking",
                max_tokens=2000,
                json_mode=True,
                prompt_version=JUDGE_PROMPT_VERSION,
            )
            cost += cost_usd(reply.model, reply.prompt_tokens, reply.completion_tokens) or 0.0
            verdict = json.loads(reply.text)
            grade = int(verdict["grade"])
        except (LLMError, ValueError, KeyError, TypeError) as exc:
            failures[pid] = f"{type(exc).__name__}: {exc}"
            progress(f"[judge] {i}/{len(items)} {pid} {failures[pid]}")
            continue
        judged, exact, within_one = _tally(judged, exact, within_one, grade, grades[pid])
        if grade != grades[pid]:
            disagreements.append(_disagreement(pid, grades[pid], grade, verdict))
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with cache.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps({"key": key, "verdict": verdict}) + "\n")
        progress(f"[judge] {i}/{len(items)} {pid} hand={grades[pid]} judge={grade}")
    return {
        "judge_model": model,
        "n_postings": len(items),
        "judged": judged,
        "exact_agreement": round(exact / judged, 3) if judged else None,
        "within_one_agreement": round(within_one / judged, 3) if judged else None,
        "disagreements": disagreements,
        "failures": failures,
        "cost_usd": round(cost, 5),
    }


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments (None means ``sys.argv``).

    Returns:
        The options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", type=Path, default=ROOT / "evals" / "postings_sample.jsonl")
    parser.add_argument("--grades", type=Path, default=ROOT / "evals" / "ranking_grades.jsonl")
    parser.add_argument("--cv", type=Path, default=ROOT / "examples" / "cv_ai_engineer.md")
    parser.add_argument("--out", type=Path, default=ROOT / "evals" / "results" / "ranking.json")
    parser.add_argument("--cache", type=Path, default=None, help="extraction cache")
    parser.add_argument("--model", default="openai/gpt-oss-120b")
    parser.add_argument("--top-k", type=int, default=20, help="postings the LLM reranks")
    parser.add_argument("--judge-n", type=int, default=15)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tpm", type=int, default=7500)
    return parser.parse_args(argv)


def describe(ranking: Ranking, grades: dict[str, int]) -> dict[str, Any]:
    """Metrics of a ranking plus how the hard filters behaved.

    Args:
        ranking: Ranking from the matching service.
        grades: Hand grades.

    Returns:
        Metrics, filtered-out count and relevant postings (grade ≥ 2) the filters removed.
    """
    out = metrics([j.posting_id for j in ranking.jobs], grades)
    dropped = [j for j in ranking.jobs if not j.passed_filters]
    out["filtered_out"] = len(dropped)
    out["relevant_filtered_out"] = [
        {"posting_id": j.posting_id, "grade": grades[j.posting_id], "reasons": j.filter_reasons}
        for j in dropped
        if grades[j.posting_id] >= 2
    ]
    out["llm_calls"] = ranking.usage.calls
    out["cost_usd"] = round(ranking.usage.cost_usd or 0.0, 5)
    return out


async def evaluate(
    args: argparse.Namespace,
    llm: LLMClient,
    embedder: Embedder,
    settings: Settings,
    sleep: Sleep,
) -> dict[str, Any]:
    """Rank the sample three ways and audit the grades.

    Args:
        args: Options.
        llm: Gateway client.
        embedder: Local embedder.
        settings: Settings (data dir, prompt budget).
        sleep: Async sleep.

    Returns:
        The results document.
    """
    grades = {row["posting_id"]: int(row["grade"]) for row in read_jsonl(args.grades)}
    items = [i for i in read_jsonl(args.sample) if i["posting_id"] in grades]
    cv_text = args.cv.read_text(encoding="utf-8")
    default_cache = settings.resolve(settings.data_dir) / "evals" / "extractions.jsonl"
    extraction = ExtractionService(
        llm,
        JsonlDataset(args.cache or default_cache),
        args.model,
        utc_now,
        new_nonce,
        max_chars=settings.extraction_max_chars,
    )
    pool = await candidates_for(items, extraction)
    vectors = await asyncio.to_thread(embedder.embed, [cv_text, *(c.text for c in pool)])
    similarity = {
        c.posting_id: cosine(vectors[0], v) for c, v in zip(pool, vectors[1:], strict=True)
    }
    by_similarity = sorted(similarity, key=lambda pid: -similarity[pid])
    matching = MatchingService(llm, embedder, args.model, nonce=new_nonce)
    filtered = await matching.rank(cv_text, pool, rerank=False)
    reranked = await matching.rank(cv_text, pool, top_k=args.top_k)
    systems = {
        "embedding": metrics(by_similarity, grades),
        "filters+embedding": describe(filtered, grades),
        "filters+embedding+rerank": describe(reranked, grades),
    }
    judge = None
    if args.judge_n > 0:
        audited = random.Random(args.seed).sample(items, min(args.judge_n, len(items)))
        pacer = Pacer(args.tpm, sleep=sleep)
        judge_cache = settings.resolve(settings.data_dir) / "evals" / "ranking_judge.jsonl"
        judge = await judge_grades(
            llm, args.model, cv_text, audited, grades, pacer, cache=judge_cache
        )
    distribution = {g: sum(v == g for v in grades.values()) for g in range(4)}
    return {
        "generated_at": utc_now().isoformat(),
        "sample": {"path": args.sample.name, "n": len(items), "grade_distribution": distribution},
        "cv": args.cv.name,
        "model": args.model,
        "rerank_top_k": args.top_k,
        "profile": reranked.profile.model_dump(),
        "systems": systems,
        "grade_audit": judge,
    }


def main(
    argv: list[str] | None = None,
    llm: LLMClient | None = None,
    embedder: Embedder | None = None,
    settings: Settings | None = None,
    sleep: Sleep = asyncio.sleep,
) -> int:
    """Run the eval and write the results file.

    Args:
        argv: Command line.
        llm: Gateway client; built from settings when omitted.
        embedder: Embedder; the configured fastembed model when omitted.
        settings: Settings; read from the environment when omitted.
        sleep: Async sleep (tests pass a no-op).

    Returns:
        Exit code: 0 on success, 2 when no LLM is configured.
    """
    args = parse_args(argv)
    settings = settings or Settings()
    llm = llm or create_llm(settings)
    if llm is None:
        print("JOBRADAR_LLM_API_KEY is not set: run `make gateway-key`.")
        return 2
    embedder = embedder or FastEmbedder(
        settings.embedding_model, settings.resolve(settings.embedding_cache_dir)
    )
    started = time.perf_counter()
    results = asyncio.run(evaluate(args, llm, embedder, settings, sleep))
    results["duration_s"] = round(time.perf_counter() - started, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, summary in results["systems"].items():
        print(f"{name}: nDCG@10 {summary['ndcg@10']}, P@5 {summary['precision@5']}")
    if results["grade_audit"]:
        audit = results["grade_audit"]
        print(f"grade audit: exact {audit['exact_agreement']}, ±1 {audit['within_one_agreement']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
