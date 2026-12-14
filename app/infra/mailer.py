"""SMTP mailer (Mailpit locally): the one component whose effect leaves the process."""

import asyncio
import smtplib
from email.message import EmailMessage as MimeMessage
from email.utils import make_msgid

from app.domain.agent import EmailMessage


class SmtpMailer:
    """``Mailer`` port over SMTP with login (plain connection: meant for the local Mailpit)."""

    def __init__(
        self, host: str, port: int, user: str, password: str, sender: str, timeout_s: float = 10.0
    ) -> None:
        """Remember the server.

        Args:
            host: SMTP host.
            port: SMTP port.
            user: SMTP user.
            password: SMTP password (never logged).
            sender: ``From`` address.
            timeout_s: Connection timeout.
        """
        self._host = host
        self._port = port
        self._user = user
        self._password = password
        self._sender = sender
        self._timeout_s = timeout_s

    def _send_sync(self, message: EmailMessage) -> str:
        """Send in a worker thread (``smtplib`` is blocking).

        Args:
            message: The approved message.

        Returns:
            The ``Message-ID``.
        """
        mime = MimeMessage()
        mime["From"] = self._sender
        mime["To"] = message.to
        mime["Subject"] = message.subject
        mime["Message-ID"] = make_msgid(domain="job-radar.local")
        mime.set_content(message.body)
        with smtplib.SMTP(self._host, self._port, timeout=self._timeout_s) as smtp:
            smtp.login(self._user, self._password)
            smtp.send_message(mime)
        return str(mime["Message-ID"])

    async def send(self, message: EmailMessage) -> str:
        """Send one message.

        Args:
            message: The approved message.

        Returns:
            The ``Message-ID``.
        """
        return await asyncio.to_thread(self._send_sync, message)
