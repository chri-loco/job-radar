import io
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import set_secret


def test_upsert_appends_a_new_key():
    assert set_secret.upsert_env_line("A=1", "B", "x") == "A=1\nB=x\n"


def test_upsert_replaces_every_existing_assignment():
    content = "B=old\nA=1\n  B = older\n"

    assert set_secret.upsert_env_line(content, "B", "new") == "B=new\nA=1\nB=new\n"


def test_upsert_does_not_touch_a_key_with_the_same_prefix():
    assert set_secret.upsert_env_line("BB=1\n", "B", "x") == "BB=1\nB=x\n"


@pytest.mark.parametrize(
    "key,value", [("lower", "x"), ("1A", "x"), ("A", ""), ("A", "a\nb"), ("A", "a\rb")]
)
def test_upsert_rejects_bad_keys_and_values(key, value):
    with pytest.raises(ValueError):
        set_secret.upsert_env_line("", key, value)


def test_set_secret_creates_the_file_and_returns_only_the_length(tmp_path):
    env = tmp_path / ".env"

    length = set_secret.set_secret(env, "KEY", lambda: "  llmgw_abc \n", "llmgw_")

    assert length == 9
    assert env.read_text(encoding="utf-8") == "KEY=llmgw_abc\n"


def test_set_secret_refuses_a_value_without_the_expected_prefix(tmp_path):
    env = tmp_path / ".env"

    with pytest.raises(ValueError, match="nothing written"):
        set_secret.set_secret(env, "KEY", lambda: "something else", "llmgw_")
    assert not env.exists()


@pytest.mark.parametrize(
    "platform,program", [("win32", "powershell"), ("darwin", "pbpaste"), ("linux", "xclip")]
)
def test_read_clipboard_uses_the_platform_tool(monkeypatch, platform, program):
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append(cmd[0])
        return subprocess.CompletedProcess(cmd, 0, stdout=" value \n")

    monkeypatch.setattr(set_secret.sys, "platform", platform)
    monkeypatch.setattr(set_secret.subprocess, "run", fake_run)

    assert set_secret.read_clipboard() == "value"
    assert seen == [program]


def test_main_reads_stdin_and_never_prints_the_value(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("llmgw_topsecret"))
    env = tmp_path / ".env"

    code = set_secret.main(["KEY", "--stdin", "--expect-prefix", "llmgw_"], env_path=env)

    out = capsys.readouterr()
    assert code == 0
    assert out.out == "KEY set in .env (15 characters, value not shown)\n"
    assert "topsecret" not in out.out + out.err


def test_main_uses_the_clipboard_by_default_and_reports_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(set_secret, "read_clipboard", lambda: "not-a-key")

    code = set_secret.main(["KEY", "--expect-prefix", "llmgw_"], env_path=tmp_path / ".env")

    assert code == 1
    assert "nothing written" in capsys.readouterr().err


def test_main_defaults_to_the_repository_env(monkeypatch):
    written = []
    monkeypatch.setattr(set_secret, "read_clipboard", lambda: "v")
    monkeypatch.setattr(set_secret, "set_secret", lambda path, *a: written.append(path) or 1)

    assert set_secret.main(["KEY"]) == 0
    assert written == [Path(set_secret.__file__).resolve().parent.parent / ".env"]
