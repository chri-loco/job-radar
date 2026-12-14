import json

import httpx
import pytest

from scripts import create_gateway_key as cgk


def _gateway_env(tmp_path, token="admintok"):
    path = tmp_path / "gw.env"
    path.write_text(f"# c\nLLMGW_ADMIN_TOKEN='{token}'\nOTHER=1\n", encoding="utf-8")
    return path


def _client(seen, key_status=201, budget_status=200):
    def handler(request):
        seen.append(
            (
                request.method,
                request.url.path,
                request.headers.get("x-llmgw-admin-token"),
                request.content,
            )
        )
        if request.url.path == "/admin/keys":
            return httpx.Response(key_status, json={"key": "llmgw_" + "k" * 43, "id": 63})
        return httpx.Response(budget_status, json={})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_read_env_value(tmp_path):
    env = _gateway_env(tmp_path)

    assert cgk.read_env_value(env, "LLMGW_ADMIN_TOKEN") == "admintok"
    with pytest.raises(ValueError, match="not set"):
        cgk.read_env_value(env, "MISSING")
    empty = tmp_path / "empty.env"
    empty.write_text("LLMGW_ADMIN_TOKEN=\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not set"):
        cgk.read_env_value(empty, "LLMGW_ADMIN_TOKEN")
    with pytest.raises(ValueError, match="not found"):
        cgk.read_env_value(tmp_path / "nope", "X")


def test_main_creates_the_key_sets_the_budget_and_never_prints_secrets(tmp_path, capsys):
    seen = []
    env = tmp_path / ".env"
    env.write_text("A=1\nJOBRADAR_LLM_API_KEY=\n", encoding="utf-8")

    code = cgk.main(
        ["--gateway-env", str(_gateway_env(tmp_path)), "--env", str(env), "--budget-usd", "3"],
        client=_client(seen),
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "key id 63" in out and "admintok" not in out and "kkkk" not in out
    assert env.read_text(encoding="utf-8") == "A=1\nJOBRADAR_LLM_API_KEY=llmgw_" + "k" * 43 + "\n"
    assert [(m, p, t) for m, p, t, _ in seen] == [
        ("POST", "/admin/keys", "admintok"),
        ("PUT", "/admin/tenants/job-radar/budget", "admintok"),
    ]
    assert json.loads(seen[0][3]) == {"tenant": "job-radar", "name": "job-radar"}
    assert json.loads(seen[1][3]) == {"monthly_budget_usd": 3.0}


def test_existing_key_is_kept_unless_forced(tmp_path, capsys):
    env = tmp_path / ".env"
    env.write_text("JOBRADAR_LLM_API_KEY=llmgw_old\n", encoding="utf-8")
    seen = []

    assert cgk.main(["--env", str(env)], client=_client(seen)) == 0
    assert seen == [] and "already set" in capsys.readouterr().out

    forced = cgk.main(
        ["--env", str(env), "--force", "--gateway-env", str(_gateway_env(tmp_path))],
        client=_client(seen),
    )
    assert forced == 0 and "llmgw_old" not in env.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "key_status,budget_status,match", [(401, 200, "create the key"), (201, 422, "budget")]
)
def test_gateway_refusals_are_reported(tmp_path, capsys, key_status, budget_status, match):
    env = tmp_path / ".env"

    code = cgk.main(
        ["--env", str(env), "--gateway-env", str(_gateway_env(tmp_path))],
        client=_client([], key_status, budget_status),
    )

    assert code == 1 and match in capsys.readouterr().err and not env.exists()


def test_unreachable_gateway_and_missing_gateway_env(tmp_path, capsys):
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    env = tmp_path / ".env"
    down = cgk.main(
        ["--env", str(env), "--gateway-env", str(_gateway_env(tmp_path))],
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    missing = cgk.main(["--env", str(env), "--gateway-env", str(tmp_path / "none")])

    err = capsys.readouterr().err
    assert down == 1 and missing == 1 and "unreachable" in err and "not found" in err


def test_budget_can_be_left_unchanged():
    seen = []

    key, key_id = cgk.create_key(_client(seen), "http://gw/", "t", None)

    assert key_id == "63" and len(seen) == 1
