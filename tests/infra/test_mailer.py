import smtplib

import pytest

from app.domain.agent import EmailMessage
from app.infra import mailer as mailer_module
from app.infra.mailer import SmtpMailer


class FakeSMTP:
    instances: list["FakeSMTP"] = []
    fail_login = False

    def __init__(self, host, port, timeout):
        self.args = (host, port, timeout)
        self.logins = []
        self.sent = []
        FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def login(self, user, password):
        if FakeSMTP.fail_login:
            raise smtplib.SMTPAuthenticationError(535, b"bad credentials")
        self.logins.append((user, password))

    def send_message(self, message):
        self.sent.append(message)


@pytest.fixture
def smtp(monkeypatch):
    FakeSMTP.instances = []
    FakeSMTP.fail_login = False
    monkeypatch.setattr(mailer_module.smtplib, "SMTP", FakeSMTP)
    return FakeSMTP


MESSAGE = EmailMessage(to="me@example.test", subject="digest", body="# Hello\n")


async def test_send_logs_in_and_delivers(smtp):
    mailer = SmtpMailer("127.0.0.1", 1025, "jobradar", "pw", "job-radar@localhost", timeout_s=5)

    message_id = await mailer.send(MESSAGE)

    (conn,) = smtp.instances
    assert conn.args == ("127.0.0.1", 1025, 5)
    assert conn.logins == [("jobradar", "pw")]
    (mime,) = conn.sent
    assert (mime["From"], mime["To"], mime["Subject"]) == (
        "job-radar@localhost",
        "me@example.test",
        "digest",
    )
    assert mime.get_content() == "# Hello\n"
    assert message_id == mime["Message-ID"] and message_id.endswith("@job-radar.local>")


async def test_login_failure_is_an_os_error(smtp):
    smtp.fail_login = True
    mailer = SmtpMailer("127.0.0.1", 1025, "jobradar", "wrong", "job-radar@localhost")

    with pytest.raises(OSError):
        await mailer.send(MESSAGE)
