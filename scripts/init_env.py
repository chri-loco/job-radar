"""Create or complete the local ``.env`` from ``.env.example``, filling secrets with random values.

Existing values are never changed and secret values are never printed. Run with ``make env``.
"""

import secrets
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

# Variables that get a random value when they are empty in .env.example.
SECRET_KEYS = ("SMTP_PASSWORD",)


def random_secret() -> str:
    """Generate a URL-safe random secret.

    Returns:
        A random string of 32 characters (24 bytes of entropy).
    """
    return secrets.token_urlsafe(24)


def render_env(
    example: str,
    secret_keys: Iterable[str] = SECRET_KEYS,
    make_secret: Callable[[], str] = random_secret,
) -> str:
    """Render ``.env`` content from the ``.env.example`` text.

    Args:
        example: Content of ``.env.example``.
        secret_keys: Variables that get a random value when left empty in the example.
        make_secret: Factory for secret values (injectable for tests).

    Returns:
        The ``.env`` content; every other line is copied unchanged.
    """
    keys = set(secret_keys)
    lines = []
    for line in example.splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() in keys and not value.strip():
            line = f"{key.strip()}={make_secret()}"
        lines.append(line)
    return "\n".join(lines) + "\n"


def assigned_keys(content: str) -> set[str]:
    """Collect the variable names assigned in env-file content.

    Args:
        content: Text in ``KEY=value`` format; comments and blank lines are ignored.

    Returns:
        The set of variable names.
    """
    keys = set()
    for line in content.splitlines():
        key, sep, _ = line.partition("=")
        if sep and not key.lstrip().startswith("#"):
            keys.add(key.strip())
    return keys


def missing_lines(
    example: str, current: str, make_secret: Callable[[], str] = random_secret
) -> list[str]:
    """Rendered ``.env.example`` assignments whose variable is not yet in ``current``.

    Args:
        example: Content of ``.env.example``.
        current: Content of the existing ``.env``.
        make_secret: Factory for secret values (injectable for tests).

    Returns:
        ``KEY=value`` lines to append, secrets already filled with random values.
    """
    present = assigned_keys(current)
    rendered = render_env(example, make_secret=make_secret).splitlines()
    return [
        line
        for line in rendered
        if "=" in line
        and not line.lstrip().startswith("#")
        and line.partition("=")[0].strip() not in present
    ]


def init_env(root: Path, make_secret: Callable[[], str] = random_secret) -> int:
    """Create ``root/.env``, or append the variables added to ``.env.example`` since.

    Args:
        root: Repository root containing ``.env.example``.
        make_secret: Factory for secret values (injectable for tests).

    Returns:
        -1 if ``.env`` was created, otherwise the number of variables appended (0 = untouched).
    """
    target = root / ".env"
    example = (root / ".env.example").read_text(encoding="utf-8")
    if not target.exists():
        target.write_text(render_env(example, make_secret=make_secret), encoding="utf-8")
        return -1
    current = target.read_text(encoding="utf-8")
    added = missing_lines(example, current, make_secret)
    if added:
        separator = "" if current.endswith("\n") or not current else "\n"
        block = "\n# --- added by make env ---\n" + "\n".join(added) + "\n"
        target.write_text(current + separator + block, encoding="utf-8")
    return len(added)


def main(root: Path | None = None) -> int:
    """Entry point: create or complete ``.env`` at the repository root.

    Args:
        root: Repository root; defaults to the parent of ``scripts/``.

    Returns:
        Process exit code.
    """
    result = init_env(root or Path(__file__).resolve().parent.parent)
    if result < 0:
        print(".env created with random local secrets")
    elif result:
        print(f".env exists, added {result} new variable(s) from .env.example")
    else:
        print(".env exists, left untouched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
