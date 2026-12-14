# UAT — M6 evals and README

## 1. What changed
Every measured number in the README (headline and Results table) is now re-rendered from
`evals/results/*.json` by `scripts/check_readme.py`. `make check-readme` and the test suite both fail
when the README and the saved results disagree, so CI catches a number typed by hand or a stale copy.

## 2. Prerequisites
- Environment: `uv sync`. No services, no LLM and no network needed.
- Start: nothing to start.
- Test data: the committed `README.md` and `evals/results/*.json`.

## 3. Scenarios
| # | Type | Action (exact) | Expected result (verifiable) | ✅/❌ |
|---|---|---|---|---|
| 1 | Happy path | `uv run python -m scripts.check_readme` (or `make check-readme`) | Prints `README in sync with evals/results: 18 claims checked`, exit code 0 | |
| 2 | Error | In `README.md` change `**0.898**` to `**0.900**`, then run `uv run python -m scripts.check_readme` | Prints a line starting `✗ ranking.json: README does not say '**0.898** (P@5 1.0, ...`, exit code 1. Revert the edit. | |
| 3 | Error | Add the line `Latency: TBD` to `README.md`, then run the check | Prints `✗ README says 'TBD'`, exit code 1. Revert the edit. | |
| 4 | Edge case | Copy `evals/results/agent.json` to `evals/results/extra.json`, then run the check | Prints `✗ evals/results/extra.json is not linked from the README`, exit code 1. Delete `extra.json`. | |
| 5 | CI enforcement | Repeat the edit from scenario 2, then `uv run pytest tests/scripts/test_check_readme.py -q` | `test_the_real_readme_matches_the_saved_results` fails. Revert, re-run: all pass. | |
| 6 | Regression | `make test` | Lint, mypy and every test green, coverage 100% | |
| 7 | Regression | Open `docs/roadmap.md` | M0–M6 all ticked `[x]` | |

## 4. Not covered / known limits
- The check covers the measured phrases listed in `CLAIMS`. A new number added to the README needs
  a new claim, otherwise it is not checked. Re-running an eval with live data (boards, LLM) can
  change the JSON; the check then asks for the README to be updated rather than updating it.
- It does not re-run the evals: their reproducibility relies on the scripts and the frozen samples
  under `evals/` (live calls are paid only once thanks to the local caches in `data/evals/`).
