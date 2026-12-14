"""Create job-radar's virtual key on llm-gateway and store it in ``.env``, never printing it.

Usage (``make gateway-key``)::

    uv run python scripts/create_gateway_key.py [--gateway-env ../llm-gateway/.env]
        [--gateway-url http://127.0.0.1:8000] [--budget-usd 5] [--force]

Reads the gateway's admin token from the gateway's ``.env`` (in memory only), creates a key for
tenant ``job-radar`` through the admin API, sets the tenant's monthly budget (a second cost cap on
top of job-radar's own per-run caps) and writes ``JOBRADAR_LLM_API_KEY`` into job-radar's ``.env``.
Only lengths and ids are printed.
"""

import argparse
import sys
from pathlib import Path

import httpx

from scripts.init_env import assigned_keys
from scripts.set_secret import upsert_env_line

TENANT = "job-radar"
ENV_KEY = "JOBRADAR_LLM_API_KEY"
ROOT = Path(__file__).resolve().parent.parent


def read_env_value(path: Path, key: str) -> str:
    """Read one value from an env file without echoing anything.

    Args:
        path: Env file.
        key: Variable name.

    Returns:
        The value (surrounding quotes removed).

    Raises:
        ValueError: If the file or the variable is missing or empty.
    """
    if not path.exists():
        raise ValueError(f"{path} not found")
    for line in path.read_text(encoding="utf-8").splitlines():
        name, sep, value = line.partition("=")
        if sep and name.strip() == key and not name.lstrip().startswith("#"):
            value = value.strip().strip("'\"")
            if value:
                return value
    raise ValueError(f"{key} is not set in {path}")


def create_key(
    client: httpx.Client, gateway_url: str, admin_token: str, budget_usd: float | None
) -> tuple[str, str]:
    """Create the tenant's key and set its monthly budget.

    Args:
        client: HTTP client.
        gateway_url: Gateway root, e.g. ``http://127.0.0.1:8000``.
        admin_token: ``X-LLMGW-Admin-Token``.
        budget_usd: Monthly budget at list price; None leaves it unchanged.

    Returns:
        ``(key, key_id)``.

    Raises:
        ValueError: If the gateway refuses or is unreachable.
    """
    headers = {"X-LLMGW-Admin-Token": admin_token}
    base = gateway_url.rstrip("/")
    try:
        created = client.post(
            f"{base}/admin/keys", headers=headers, json={"tenant": TENANT, "name": TENANT}
        )
        if created.status_code != 201:
            raise ValueError(f"gateway refused to create the key: HTTP {created.status_code}")
        if budget_usd is not None:
            budget = client.put(
                f"{base}/admin/tenants/{TENANT}/budget",
                headers=headers,
                json={"monthly_budget_usd": budget_usd},
            )
            if budget.status_code != 200:
                raise ValueError(f"gateway refused the budget: HTTP {budget.status_code}")
    except httpx.HTTPError as exc:
        raise ValueError(f"gateway unreachable at {base}: {type(exc).__name__}") from exc
    body = created.json()
    return str(body["key"]), str(body["id"])


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> int:
    """Parse arguments, create the key and store it.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.
        client: HTTP client (injectable for tests).

    Returns:
        Process exit code: 0 on success (or already configured), 1 on error.
    """
    parser = argparse.ArgumentParser(description="Create job-radar's llm-gateway key.")
    parser.add_argument("--gateway-env", type=Path, default=ROOT.parent / "llm-gateway" / ".env")
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8000")
    parser.add_argument("--budget-usd", type=float, default=5.0)
    parser.add_argument("--env", type=Path, default=ROOT / ".env", help="job-radar .env")
    parser.add_argument("--force", action="store_true", help="replace an existing key")
    args = parser.parse_args(argv)
    current = args.env.read_text(encoding="utf-8") if args.env.exists() else ""
    if ENV_KEY in assigned_keys(current) and not args.force:
        has_value = any(
            line.split("=", 1)[1].strip()
            for line in current.splitlines()
            if line.startswith(f"{ENV_KEY}=")
        )
        if has_value:
            print(f"{ENV_KEY} already set in .env (use --force to replace it)")
            return 0
    try:
        token = read_env_value(args.gateway_env, "LLMGW_ADMIN_TOKEN")
        with client or httpx.Client(timeout=30) as http:
            key, key_id = create_key(http, args.gateway_url, token, args.budget_usd)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.env.write_text(upsert_env_line(current, ENV_KEY, key), encoding="utf-8")
    print(
        f"{ENV_KEY} set in .env (key id {key_id}, {len(key)} characters, value not shown); "
        f"tenant {TENANT} monthly budget: {args.budget_usd} USD"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
