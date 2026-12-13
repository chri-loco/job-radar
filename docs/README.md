# job-radar documentation

How job-radar works, part by part. The root [README](../README.md) is the project pitch and quickstart;
these pages explain the logic.

| Page | What it covers |
|---|---|
| [architecture.md](architecture.md) | Layers, dependency rules, composition root, module map |
| [configuration.md](configuration.md) | Every environment variable and where it is read |
| [development.md](development.md) | Workflow, tooling, quality gates, scripts, Claude Code hooks and skills |
| [design-decisions.md](design-decisions.md) | Design decisions with their trade-offs; what was tried and replaced |
| [roadmap.md](roadmap.md) | Milestones M0–M6 and what each one measures |
| [uat/](uat/) | Manual acceptance checklists, one per milestone or change |

## Features

| Page | Milestone |
|---|---|
| — | Feature pages are added from M1 (one `features/<name>.md` per feature) |

## Rule

Every module in `app/` and `scripts/` is described in at least one page here, by its path
(e.g. `app/main.py`). `tests/test_conventions.py` fails if a module is missing.
When code changes behaviour, the page describing it changes in the same commit.
