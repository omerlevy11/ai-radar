"""Email the briefing over SMTP with STARTTLS. Credentials come from environment variables."""

import smtplib
import ssl
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from email.message import EmailMessage
from typing import Any

DEFAULT_PORT = 587
TIMEOUT_SECONDS = 30.0
PLAIN_TEXT = "This briefing is an HTML email. Open it in a mail client that shows HTML.\n"

SmtpFactory = Callable[..., Any]


class MailError(Exception):
    """Email could not be built or sent. The message never contains the password."""


@dataclass(frozen=True)
class SmtpSettings:
    host: str
    port: int
    user: str
    password: str = field(repr=False)
    sender: str

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "SmtpSettings":
        def required(name: str) -> str:
            value = env.get(name, "").strip()
            if not value:
                raise MailError(f"missing environment variable {name}")
            return value

        host = required("AI_RADAR_SMTP_HOST")
        user = required("AI_RADAR_SMTP_USER")
        password = required("AI_RADAR_SMTP_PASSWORD")
        raw_port = env.get("AI_RADAR_SMTP_PORT", "").strip() or str(DEFAULT_PORT)
        if not raw_port.isdigit():
            raise MailError("AI_RADAR_SMTP_PORT must be a number")
        sender = env.get("AI_RADAR_EMAIL_FROM", "").strip() or user
        return cls(host=host, port=int(raw_port), user=user, password=password, sender=sender)


def build_message(html: str, day: date, sender: str, recipients: Sequence[str]) -> EmailMessage:
    message = EmailMessage()
    try:
        message["Subject"] = f"AI Radar briefing for {day.isoformat()}"
        message["From"] = sender
        message["To"] = ", ".join(recipients)
    except ValueError as exc:
        raise MailError(f"invalid email header: {exc}") from None
    message.set_content(PLAIN_TEXT)
    message.add_alternative(html, subtype="html")
    return message


def send(
    message: EmailMessage, settings: SmtpSettings, smtp_factory: SmtpFactory = smtplib.SMTP
) -> None:
    try:
        with smtp_factory(settings.host, settings.port, timeout=TIMEOUT_SECONDS) as smtp:
            smtp.starttls(context=ssl.create_default_context())
            smtp.login(settings.user, settings.password)
            smtp.send_message(message)
    except (smtplib.SMTPException, OSError) as exc:
        # Report only the error type: some servers echo credentials back in error text.
        raise MailError(
            f"could not send email via {settings.host}:{settings.port} ({type(exc).__name__})"
        ) from None
