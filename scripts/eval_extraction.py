"""Extraction eval: a rules baseline and LLMs against hand labels, plus an LLM audit of the labels.

Reads the frozen sample (``evals/postings_sample.jsonl``) and the hand labels
(``evals/extraction_labels.jsonl``), extracts every posting with each system, scores seven fields
and writes ``evals/results/extraction.json``. LLM extractions are cached under
``data/evals/`` (never in the training dataset), so a re-run only pays for what is missing.

Run with ``make eval-extraction`` (or ``uv run python -m scripts.eval_extraction``). It needs
the gateway running and ``JOBRADAR_LLM_API_KEY`` set. Calls are paced per model under a
tokens-per-minute budget (Groq free tier) and retried when the gateway answers with a fallback
model or an error.
"""

import argparse
import asyncio
import json
import random
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import Settings
from app.domain.extraction import Salary
from app.domain.ports import LLMClient, LLMError, Message
from app.domain.pricing import cost_usd
from app.domain.salary import first_salary
from app.domain.untrusted import DATA_RULES, wrap_untrusted
from app.infra.dataset import JsonlDataset
from app.main import create_llm, new_nonce, utc_now
from app.services.extraction import ExtractionError, ExtractionService

ROOT = Path(__file__).resolve().parent.parent
FIELDS = (
    "role_family",
    "seniority",
    "remote",
    "countries",
    "salary",
    "years_experience_min",
    "visa_sponsorship",
)
DEFAULT_MODELS = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")
JUDGE_PROMPT_VERSION = "label-audit.v2"
Sleep = Callable[[float], Awaitable[None]]

# --------------------------------------------------------------------------- rules baseline

_ROLE_RULES: tuple[tuple[str, str], ...] = (
    ("research", r"research (scientist|engineer)|researcher"),
    (
        "ai_ml_engineering",
        r"machine learning|\bml\b|\bai\b|\bllm|applied ai|perception|deep learning",
    ),
    ("data_science", r"data scien|analytics|analyst"),
    ("data_engineering", r"data (engineer|platform|infra)"),
    ("product", r"product manager|program manager|\btpm\b"),
    ("design", r"design"),
    (
        "sales_marketing",
        r"account|sales|solutions?|marketing|consult|partner|development representative",
    ),
    ("operations", r"operations|\bit\b|security|support|recruit"),
    ("software_engineering", r"engineer|developer|\bsre\b|programmer"),
)
_FUNCTION_MANAGER = r"(account|product|program|project|territory) manager"
_COUNTRIES = {
    "united states": "US", "usa": "US", "us": "US", "new york": "US", "san francisco": "US",
    "seattle": "US", "boston": "US", "chicago": "US", "austin": "US", "washington": "US",
    "menlo park": "US", "foster city": "US", "atlanta": "US", "denver": "US",
    "canada": "CA", "toronto": "CA", "vancouver": "CA", "montreal": "CA",
    "united kingdom": "GB", "uk": "GB", "london": "GB", "cardiff": "GB", "england": "GB",
    "germany": "DE", "berlin": "DE", "munich": "DE", "france": "FR", "paris": "FR",
    "spain": "ES", "barcelona": "ES", "madrid": "ES", "ireland": "IE", "dublin": "IE",
    "netherlands": "NL", "amsterdam": "NL", "italy": "IT", "milan": "IT",
    "india": "IN", "bengaluru": "IN", "bangalore": "IN", "gurugram": "IN",
    "brazil": "BR", "são paulo": "BR", "sao paulo": "BR", "china": "CN", "shanghai": "CN",
    "japan": "JP", "tokyo": "JP", "singapore": "SG", "australia": "AU", "sydney": "AU",
    "new zealand": "NZ", "auckland": "NZ", "poland": "PL", "warsaw": "PL",
}  # fmt: skip


def _field_line(text: str, name: str) -> str:
    """The value of a ``Name: value`` header line of a rendered posting.

    Args:
        text: Rendered posting.
        name: Header name (``Title``, ``Locations``...).

    Returns:
        The value, or "" when absent or ``not stated``.
    """
    match = re.search(rf"^{re.escape(name)}: (.*)$", text, re.M)
    value = match.group(1).strip() if match else ""
    return "" if value == "not stated" else value


_YEARS = r"\b(\d{1,2})\s*\+?\s*(?:-\s*\d{1,2}\s*\+?\s*)?(?:years|yrs)"


def _min_years(text: str) -> int | None:
    """The first "N+ years ... experience" requirement in a text.

    Args:
        text: Posting text.

    Returns:
        Years, or None.
    """
    for match in re.finditer(_YEARS + r"[^.\n]{0,60}experience", text, re.I):
        years = int(match.group(1))
        if 0 < years <= 40:
            return years
    return None


def rules_extract(text: str) -> dict[str, Any]:
    """Deterministic baseline: title keywords, board fields, regexes and a city/country map.

    Args:
        text: Rendered posting (as given to the LLMs).

    Returns:
        The seven scored fields.
    """
    title = _field_line(text, "Title").lower()
    role = next((name for name, rx in _ROLE_RULES if re.search(rx, title)), "other")
    years = _min_years(text)
    plain = re.sub(_FUNCTION_MANAGER, "", title)
    levels = (
        ("intern", r"\bintern(ship)?\b"),
        ("junior", r"new grad|junior|associate|entry|graduate"),
        ("staff", r"\bstaff"),
        ("principal", r"principal"),
        ("manager", r"manager|head of|director|\bvp\b"),
        ("lead", r"\blead"),
        ("senior", r"senior|\bsr\b"),
    )
    seniority = next((name for name, rx in levels if re.search(rx, plain)), None)
    if seniority is None:
        if years is None:
            seniority = "unknown"
        else:
            seniority = "junior" if years <= 2 else "mid" if years <= 5 else "senior"
    workplace = _field_line(text, "Workplace (board field)")
    if workplace in ("remote", "hybrid", "onsite"):
        remote = workplace
    elif re.search(r"hybrid", text, re.I):
        remote = "hybrid"
    elif re.search(r"\bremote", text, re.I):
        remote = "remote"
    elif re.search(r"on-?site|in-office|in office", text, re.I):
        remote = "onsite"
    else:
        remote = "unknown"
    locations = _field_line(text, "Locations").lower()
    countries = sorted(
        {
            code
            for name, code in _COUNTRIES.items()
            if re.search(rf"\b{re.escape(name)}\b", locations)
        }
    )
    salary = first_salary(_field_line(text, "Compensation (board field)"), text)
    visa = "unknown"
    sponsor = re.search(r".{0,40}(visa sponsorship|sponsor (a )?visas?).{0,10}", text, re.I)
    if sponsor:
        negative = r"\bnot\b|\bno\b|unable|cannot|can't"
        visa = "no" if re.search(negative, sponsor.group(0), re.I) else "yes"
    return {
        "role_family": role,
        "seniority": seniority,
        "remote": remote,
        "countries": countries,
        "salary": salary.model_dump() if salary else None,
        "years_experience_min": years,
        "visa_sponsorship": visa,
    }


# --------------------------------------------------------------------------- scoring


def _salary_equal(pred: Any, gold: Any) -> bool:
    """Compare two salaries: both absent, or same currency, period and bounds within 1%.

    Args:
        pred: Predicted salary dict or None.
        gold: Labelled salary dict or None.

    Returns:
        True if they match.
    """
    if pred is None or gold is None:
        return pred is None and gold is None
    p, g = Salary.model_validate(pred), Salary.model_validate(gold)
    if (p.currency, p.period) != (g.currency, g.period):
        return False
    for a, b in ((p.min, g.min), (p.max, g.max)):
        if a is None or b is None or abs(a - b) > 0.01 * b:
            return False
    return True


def field_correct(name: str, pred: Any, label: dict[str, Any]) -> bool:
    """Whether a predicted field matches the label or one of its accepted alternatives.

    Args:
        name: Field name.
        pred: Predicted value.
        label: Label row (value plus ``alternatives``).

    Returns:
        True if correct.
    """
    accepted = [label[name], *label.get("alternatives", {}).get(name, [])]
    if name == "salary":
        return any(_salary_equal(pred, gold) for gold in accepted)
    if name == "countries":
        return any(sorted(set(pred or [])) == sorted(set(gold)) for gold in accepted)
    return pred in accepted


@dataclass
class SystemRun:
    """Predictions and costs of one system over the sample.

    Attributes:
        predictions: Posting id → the seven fields (None when extraction failed).
        prompt_tokens: Prompt tokens spent (cached results count what they cost originally).
        completion_tokens: Completion tokens spent.
        cost_usd: Cost at list price.
        latency_ms: Latency of each uncached call.
        errors: Posting id → error message.
        retries: Calls retried after a fallback model or a gateway error.
    """

    predictions: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: list[float] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    retries: int = 0


def score(run: SystemRun, labels: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Field accuracy and salary error counts of one run.

    Args:
        run: Predictions.
        labels: Posting id → label row.

    Returns:
        A JSON-ready summary, with the list of wrong fields per posting.
    """
    correct = dict.fromkeys(FIELDS, 0)
    wrong: dict[str, list[str]] = {}
    hallucinated = missed = all_right = 0
    for pid, label in labels.items():
        pred = run.predictions.get(pid)
        misses = [f for f in FIELDS if pred is None or not field_correct(f, pred.get(f), label)]
        for f in FIELDS:
            correct[f] += f not in misses
        all_right += not misses
        if misses:
            wrong[pid] = misses
        if pred is not None and pred.get("salary") and label["salary"] is None:
            hallucinated += 1
        if label["salary"] is not None and (pred is None or not pred.get("salary")):
            missed += 1
    n = len(labels)
    accuracy = {f: round(correct[f] / n, 3) for f in FIELDS}
    calls = len(run.latency_ms)
    return {
        "n": n,
        "field_accuracy": accuracy,
        "mean_field_accuracy": round(sum(correct.values()) / (n * len(FIELDS)), 3),
        "all_fields_correct": round(all_right / n, 3),
        "salary_hallucinated": hallucinated,
        "salary_missed": missed,
        "errors": len(run.errors),
        "retries": run.retries,
        "prompt_tokens": run.prompt_tokens,
        "completion_tokens": run.completion_tokens,
        "cost_usd": round(run.cost_usd, 5),
        "cost_per_posting_usd": round(run.cost_usd / n, 6),
        "mean_latency_ms": round(sum(run.latency_ms) / calls) if calls else None,
        "wrong_fields": wrong,
        "error_messages": run.errors,
    }


# --------------------------------------------------------------------------- pacing and LLM runs


class Pacer:
    """Keeps one model under a tokens-per-minute budget (sliding 60 s window)."""

    def __init__(
        self, tpm: int, clock: Callable[[], float] = time.monotonic, sleep: Sleep = asyncio.sleep
    ) -> None:
        """Set the budget.

        Args:
            tpm: Tokens allowed per minute.
            clock: Monotonic clock in seconds.
            sleep: Async sleep.
        """
        self.tpm = tpm
        self._clock = clock
        self._sleep = sleep
        self._spent: deque[tuple[float, int]] = deque()

    async def wait(self, estimate: int) -> None:
        """Wait until ``estimate`` more tokens fit in the window, then reserve them.

        Args:
            estimate: Expected tokens of the next call.
        """
        while True:
            now = self._clock()
            while self._spent and now - self._spent[0][0] >= 60:
                self._spent.popleft()
            used = sum(tokens for _, tokens in self._spent)
            if not self._spent or used + estimate <= self.tpm:
                self._spent.append((now, estimate))
                return
            await self._sleep(60 - (now - self._spent[0][0]) + 0.1)


def estimate_tokens(text: str) -> int:
    """Rough token estimate of one extraction call (prompt plus completion).

    Args:
        text: Rendered posting.

    Returns:
        Tokens.
    """
    return len(text) // 4 + 1100


def _fields_of(output: Any) -> dict[str, Any]:
    """The scored fields of an extraction.

    Args:
        output: A ``JobExtractionV1``.

    Returns:
        Field name → JSON value.
    """
    data = output.model_dump(mode="json")
    return {f: data[f] for f in FIELDS}


async def run_llm(
    service: ExtractionService,
    items: list[dict[str, Any]],
    pacer: Pacer,
    sleep: Sleep = asyncio.sleep,
    retry_wait_s: float = 30.0,
    max_attempts: int = 6,
    progress: Callable[[str], None] = print,
) -> SystemRun:
    """Extract every sample item with one model, shortest first.

    A reply served by a different (fallback) model, or a gateway error, is retried after a pause;
    after ``max_attempts`` the item is recorded as an error and scored as wrong on every field.

    Args:
        service: Extraction service bound to the model and the eval cache.
        items: Sample rows.
        pacer: Token budget of this model.
        sleep: Async sleep.
        retry_wait_s: Pause before a retry (doubles each time, capped at 120 s).
        max_attempts: Attempts per item.
        progress: Progress printer.

    Returns:
        The run.
    """
    run = SystemRun()
    ordered = sorted(items, key=lambda r: len(r["input_text"]))
    for i, item in enumerate(ordered, 1):
        pid = item["posting_id"]
        for attempt in range(1, max_attempts + 1):
            try:
                if service.stored(pid, item["input_text"]) is None:
                    await pacer.wait(estimate_tokens(item["input_text"]))
                started = time.perf_counter()
                result = await service.extract_text(
                    posting_id=pid,
                    board=item["board"],
                    company=item["company"],
                    url=item["url"],
                    text=item["input_text"],
                )
            except (LLMError, ExtractionError) as exc:
                problem = f"{type(exc).__name__}: {exc}"
            else:
                if result.row.model == service.model:
                    if not result.cached:
                        run.latency_ms.append((time.perf_counter() - started) * 1000)
                    usage = result.row.usage
                    run.prompt_tokens += usage.prompt_tokens
                    run.completion_tokens += usage.completion_tokens
                    run.cost_usd += usage.cost_usd or 0.0
                    run.predictions[pid] = _fields_of(result.extraction)
                    run.errors.pop(pid, None)
                    break
                problem = f"served by fallback {result.row.model}"
            run.errors[pid] = problem
            run.predictions[pid] = None
            if attempt < max_attempts:
                run.retries += 1
                await sleep(min(retry_wait_s * 2 ** (attempt - 1), 120.0))
        progress(f"[{service.model}] {i}/{len(ordered)} {pid} {run.errors.get(pid, 'ok')}")
    return run


# --------------------------------------------------------------------------- label audit

JUDGE_SYSTEM = "\n".join(
    [
        "You audit hand labels of job postings. For each labelled field say whether the label is"
        " correct for the posting, following the labelling guideline.",
        "",
        DATA_RULES,
        "",
        "Guideline: role_family is the coarse function; seniority comes from the title level word"
        " (Senior Staff/Staff+ -> staff, Director/Head -> manager, New Grad/Associate -> junior;"
        " Product/Account/Program Manager is a function, not a level), else from required years"
        " (0-2 junior, 3-5 mid, 6+ senior), else unknown; remote is remote/hybrid/onsite/unknown;"
        " countries are ISO alpha-2 codes of the listed locations ([] when only a region is given);"
        " salary is the first published range (null when none) with currency and period;"
        " years_experience_min is the overall years required, not years in a sub-skill or in"
        " management (null when none);"
        " visa_sponsorship is yes or no only when the posting says so, otherwise the value"
        " 'unknown' (the schema has no null here: 'unknown' means not stated)."
        " 'alternatives' lists other accepted values for genuinely ambiguous fields; a label is"
        " correct if the main value or any alternative is right.",
        'Return only JSON: {"verdicts": {"<field>": {"agree": true|false, "reason": "<short>"}}}'
        " with one entry per field.",
    ]
)


async def audit_labels(
    llm: LLMClient,
    model: str,
    items: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    pacer: Pacer,
    nonce: Callable[[], str] = new_nonce,
    progress: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Ask an LLM judge whether each hand label is right, and report the agreement.

    Args:
        llm: Gateway client.
        model: Judge model.
        items: Sample rows to audit.
        labels: Posting id → label row.
        pacer: Token budget of the judge model.
        nonce: Data-block nonce generator.
        progress: Progress printer.

    Returns:
        Agreement per field and overall, the disagreements and the judge cost.
    """
    agree = dict.fromkeys(FIELDS, 0)
    judged = dict.fromkeys(FIELDS, 0)
    disagreements: list[dict[str, Any]] = []
    cost = 0.0
    failures: dict[str, str] = {}
    for i, item in enumerate(items, 1):
        pid = item["posting_id"]
        label = {k: labels[pid][k] for k in (*FIELDS, "alternatives")}
        messages = [
            Message(role="system", content=JUDGE_SYSTEM),
            Message(
                role="user",
                content="Posting:\n"
                + wrap_untrusted(item["input_text"], nonce())
                + "\n\nLabels to audit (trusted, written by the evaluator):\n"
                + json.dumps(label),
            ),
        ]
        await pacer.wait(estimate_tokens(item["input_text"]))
        try:
            reply = await llm.complete(
                messages,
                model=model,
                feature="extraction",
                max_tokens=2500,
                json_mode=True,
                prompt_version=JUDGE_PROMPT_VERSION,
            )
            cost += cost_usd(reply.model, reply.prompt_tokens, reply.completion_tokens) or 0.0
            verdicts = json.loads(reply.text)["verdicts"]
            for f in FIELDS:
                verdict = verdicts.get(f)
                if not isinstance(verdict, dict) or "agree" not in verdict:
                    continue
                judged[f] += 1
                if verdict["agree"] is True:
                    agree[f] += 1
                else:
                    disagreements.append(
                        {"posting_id": pid, "field": f, "reason": str(verdict.get("reason", ""))}
                    )
        except (LLMError, ValueError, KeyError, TypeError) as exc:
            failures[pid] = f"{type(exc).__name__}: {exc}"
        progress(f"[judge] {i}/{len(items)} {pid} {failures.get(pid, 'ok')}")
    total = sum(judged.values())
    return {
        "judge_model": model,
        "n_postings": len(items),
        "agreement": round(sum(agree.values()) / total, 3) if total else None,
        "field_agreement": {
            f: round(agree[f] / judged[f], 3) if judged[f] else None for f in FIELDS
        },
        "judgements": total,
        "disagreements": disagreements,
        "failures": failures,
        "cost_usd": round(cost, 5),
    }


# --------------------------------------------------------------------------- entry point


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file.

    Args:
        path: File path.

    Returns:
        One dict per non-empty line.
    """
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments (None means ``sys.argv``).

    Returns:
        The options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", type=Path, default=ROOT / "evals" / "postings_sample.jsonl")
    parser.add_argument("--labels", type=Path, default=ROOT / "evals" / "extraction_labels.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "evals" / "results" / "extraction.json")
    parser.add_argument("--cache", type=Path, default=None, help="default: data/evals/...")
    parser.add_argument("--models", nargs="*", default=list(DEFAULT_MODELS))
    parser.add_argument("--judge-model", default="openai/gpt-oss-120b")
    parser.add_argument("--judge-n", type=int, default=15, help="postings audited (0 = skip)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tpm", type=int, default=7000, help="tokens per minute per model")
    parser.add_argument("--retry-wait", type=float, default=30.0)
    return parser.parse_args(argv)


async def evaluate(
    args: argparse.Namespace, llm: LLMClient | None, settings: Settings, sleep: Sleep
) -> dict[str, Any]:
    """Run every system and the label audit.

    Args:
        args: Options.
        llm: Gateway client (None skips the LLM systems and the audit).
        settings: Settings (data dir, prompt budget).
        sleep: Async sleep.

    Returns:
        The results document.
    """
    items = read_jsonl(args.sample)
    labels = {row["posting_id"]: row for row in read_jsonl(args.labels)}
    items = [item for item in items if item["posting_id"] in labels]
    systems: dict[str, dict[str, Any]] = {}
    baseline = SystemRun(
        predictions={i["posting_id"]: rules_extract(i["input_text"]) for i in items}
    )
    systems["rules"] = score(baseline, labels)
    judge: dict[str, Any] | None = None
    if llm is not None:
        default_cache = settings.resolve(settings.data_dir) / "evals" / "extractions.jsonl"
        cache = JsonlDataset(args.cache or default_cache)
        pacers = {m: Pacer(args.tpm, sleep=sleep) for m in {*args.models, args.judge_model}}
        jobs = [
            run_llm(
                ExtractionService(
                    llm, cache, model, utc_now, new_nonce, max_chars=settings.extraction_max_chars
                ),
                items,
                pacers[model],
                sleep=sleep,
                retry_wait_s=args.retry_wait,
            )
            for model in args.models
        ]
        runs = await asyncio.gather(*jobs)
        for model, run in zip(args.models, runs, strict=True):
            systems[model] = score(run, labels)
        if args.judge_n > 0:
            audited = random.Random(args.seed).sample(items, min(args.judge_n, len(items)))
            judge = await audit_labels(
                llm, args.judge_model, audited, labels, pacers[args.judge_model]
            )
    return {
        "generated_at": utc_now().isoformat(),
        "sample": {"path": args.sample.name, "n": len(items)},
        "fields": list(FIELDS),
        "scoring": "exact match with the label or an accepted alternative; salary bounds within 1%"
        " with same currency and period; countries as a set",
        "systems": systems,
        "label_audit": judge,
    }


def main(
    argv: list[str] | None = None,
    llm: LLMClient | None = None,
    settings: Settings | None = None,
    sleep: Sleep = asyncio.sleep,
) -> int:
    """Run the eval and write the results file.

    Args:
        argv: Command line.
        llm: Gateway client; built from settings when omitted.
        settings: Settings; read from the environment when omitted.
        sleep: Async sleep (tests pass a no-op).

    Returns:
        Exit code: 0 on success, 2 when no LLM is configured.
    """
    args = parse_args(argv)
    settings = settings or Settings()
    llm = llm or create_llm(settings)
    if llm is None and args.models:
        print("JOBRADAR_LLM_API_KEY is not set: run `make gateway-key` (or pass --models).")
        return 2
    started = time.perf_counter()
    results = asyncio.run(evaluate(args, llm if args.models else None, settings, sleep))
    results["duration_s"] = round(time.perf_counter() - started, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, summary in results["systems"].items():
        accuracy, cost = summary["mean_field_accuracy"], summary["cost_usd"]
        print(f"{name}: mean field accuracy {accuracy}, cost {cost} USD")
    if results["label_audit"]:
        print(f"label audit agreement: {results['label_audit']['agreement']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
