from scripts import init_env

EXAMPLE = "# comment\nSMTP_PASSWORD=\nJOBRADAR_PORT=8100\nSMTP_USER=jobradar\n"


def _fixed():
    return "s3cret"


def test_render_fills_only_empty_secret_keys():
    rendered = init_env.render_env(EXAMPLE, make_secret=_fixed)

    assert rendered == "# comment\nSMTP_PASSWORD=s3cret\nJOBRADAR_PORT=8100\nSMTP_USER=jobradar\n"


def test_render_keeps_a_secret_that_already_has_a_value():
    rendered = init_env.render_env("SMTP_PASSWORD=given\n", make_secret=_fixed)

    assert rendered == "SMTP_PASSWORD=given\n"


def test_random_secret_is_long_and_different_each_time():
    a, b = init_env.random_secret(), init_env.random_secret()

    assert len(a) == 32 and a != b


def test_assigned_keys_ignores_comments_and_blank_lines():
    assert init_env.assigned_keys("# X=1\n\nA=1\n B = 2\n") == {"A", "B"}


def test_init_env_creates_env_when_missing(tmp_path):
    (tmp_path / ".env.example").write_text(EXAMPLE, encoding="utf-8")

    assert init_env.init_env(tmp_path, make_secret=_fixed) == -1
    assert "SMTP_PASSWORD=s3cret" in (tmp_path / ".env").read_text(encoding="utf-8")


def test_init_env_appends_only_new_variables_and_keeps_values(tmp_path):
    (tmp_path / ".env.example").write_text(EXAMPLE, encoding="utf-8")
    (tmp_path / ".env").write_text("SMTP_PASSWORD=mine\nJOBRADAR_PORT=9000", encoding="utf-8")

    assert init_env.init_env(tmp_path, make_secret=_fixed) == 1
    content = (tmp_path / ".env").read_text(encoding="utf-8")
    assert content.startswith("SMTP_PASSWORD=mine\nJOBRADAR_PORT=9000\n")
    assert content.endswith("# --- added by make env ---\nSMTP_USER=jobradar\n")


def test_init_env_appends_to_an_empty_env_without_leading_newline_issue(tmp_path):
    (tmp_path / ".env.example").write_text("A=1\n", encoding="utf-8")
    (tmp_path / ".env").write_text("", encoding="utf-8")

    assert init_env.init_env(tmp_path) == 1
    assert (tmp_path / ".env").read_text(encoding="utf-8") == "\n# --- added by make env ---\nA=1\n"


def test_init_env_leaves_a_complete_env_untouched(tmp_path):
    (tmp_path / ".env.example").write_text("A=1\n", encoding="utf-8")
    (tmp_path / ".env").write_text("A=2\n", encoding="utf-8")

    assert init_env.init_env(tmp_path) == 0
    assert (tmp_path / ".env").read_text(encoding="utf-8") == "A=2\n"


def test_main_reports_each_outcome_without_printing_secrets(tmp_path, capsys):
    (tmp_path / ".env.example").write_text("SMTP_PASSWORD=\n", encoding="utf-8")

    init_env.main(tmp_path)
    (tmp_path / ".env.example").write_text("SMTP_PASSWORD=\nB=1\n", encoding="utf-8")
    init_env.main(tmp_path)
    assert init_env.main(tmp_path) == 0

    out = capsys.readouterr().out
    secret = (tmp_path / ".env").read_text(encoding="utf-8").splitlines()[0].split("=")[1]
    assert out.splitlines() == [
        ".env created with random local secrets",
        ".env exists, added 1 new variable(s) from .env.example",
        ".env exists, left untouched",
    ]
    assert secret not in out
