import ssl
from datetime import date
from email.message import EmailMessage

import pytest

from ai_radar.mailer import MailError, SmtpSettings, build_message, send

ENV = {
    "AI_RADAR_SMTP_HOST": "smtp.example.com",
    "AI_RADAR_SMTP_USER": "me@example.com",
    "AI_RADAR_SMTP_PASSWORD": "app-password",
}


class FakeSMTP:
    instances: list["FakeSMTP"] = []

    def __init__(self, host: str, port: int, timeout: float) -> None:
        self.host, self.port, self.timeout = host, port, timeout
        self.events: list[str] = []
        self.sent: list[EmailMessage] = []
        FakeSMTP.instances.append(self)

    def __enter__(self) -> "FakeSMTP":
        return self

    def __exit__(self, *exc: object) -> None:
        self.events.append("quit")

    def starttls(self, context: ssl.SSLContext) -> None:
        assert context.verify_mode == ssl.CERT_REQUIRED
        assert context.check_hostname
        self.events.append("starttls")

    def login(self, user: str, password: str) -> None:
        self.events.append(f"login {user}")

    def send_message(self, message: EmailMessage) -> dict[str, tuple[int, bytes]]:
        self.events.append("send")
        self.sent.append(message)
        return {}


@pytest.fixture(autouse=True)
def reset_fake() -> None:
    FakeSMTP.instances.clear()


def test_settings_from_env_defaults_port_and_sender() -> None:
    settings = SmtpSettings.from_env(ENV)

    assert settings.host == "smtp.example.com"
    assert settings.port == 587
    assert settings.sender == "me@example.com"


def test_settings_from_env_reads_port_and_sender() -> None:
    env = {**ENV, "AI_RADAR_SMTP_PORT": "2525", "AI_RADAR_EMAIL_FROM": "radar@example.com"}

    settings = SmtpSettings.from_env(env)

    assert settings.port == 2525
    assert settings.sender == "radar@example.com"


@pytest.mark.parametrize("missing", sorted(ENV))
def test_settings_from_env_names_missing_variable(missing: str) -> None:
    env = {k: v for k, v in ENV.items() if k != missing}

    with pytest.raises(MailError, match=missing):
        SmtpSettings.from_env(env)


@pytest.mark.parametrize("port", ["smtp", "\u00b2", "0", "70000", "-1", "9" * 5000])
def test_settings_from_env_rejects_bad_port(port: str) -> None:
    with pytest.raises(MailError, match="AI_RADAR_SMTP_PORT"):
        SmtpSettings.from_env({**ENV, "AI_RADAR_SMTP_PORT": port})


def test_settings_keep_password_spaces() -> None:
    settings = SmtpSettings.from_env({**ENV, "AI_RADAR_SMTP_PASSWORD": " pass word "})

    assert settings.password == " pass word "  # noqa: S105 - test value


@pytest.mark.parametrize("name", ["AI_RADAR_SMTP_USER", "AI_RADAR_SMTP_PASSWORD"])
def test_settings_reject_non_ascii_credentials_without_echoing_them(name: str) -> None:
    with pytest.raises(MailError, match=name) as info:
        SmtpSettings.from_env({**ENV, name: "s\u00e9cret"})

    assert "s\u00e9cret" not in str(info.value)


def test_settings_repr_hides_password() -> None:
    assert "app-password" not in repr(SmtpSettings.from_env(ENV))


def test_build_message_has_html_and_plain_text_parts() -> None:
    html = "<html><body><h1>AI Radar</h1></body></html>"

    message = build_message(html, date(2026, 12, 24), "me@example.com", ["you@example.com"])

    assert message["Subject"] == "AI Radar briefing for 2026-12-24"
    assert message["From"] == "me@example.com"
    assert message["To"] == "you@example.com"
    html_part = message.get_body(("html",))
    text_part = message.get_body(("plain",))
    assert html_part is not None and "<h1>AI Radar</h1>" in html_part.get_content()
    assert text_part is not None and "HTML" in text_part.get_content()


def test_build_message_rejects_header_injection_in_recipient() -> None:
    with pytest.raises(MailError):
        build_message("<p></p>", date(2026, 12, 24), "me@example.com", ["a@x.com\nBcc: b@y.com"])


def test_send_uses_starttls_before_login() -> None:
    settings = SmtpSettings.from_env(ENV)
    message = build_message("<p></p>", date(2026, 12, 24), settings.sender, ["you@example.com"])

    send(message, settings, smtp_factory=FakeSMTP)

    (smtp,) = FakeSMTP.instances
    assert (smtp.host, smtp.port) == ("smtp.example.com", 587)
    assert smtp.events == ["starttls", "login me@example.com", "send", "quit"]
    assert smtp.sent == [message]


def test_send_wraps_smtp_errors_without_leaking_password() -> None:
    class Failing(FakeSMTP):
        def login(self, user: str, password: str) -> None:
            raise OSError(f"auth failed for {password}")

    settings = SmtpSettings.from_env(ENV)
    message = build_message("<p></p>", date(2026, 12, 24), settings.sender, ["you@example.com"])

    with pytest.raises(MailError) as info:
        send(message, settings, smtp_factory=Failing)

    assert "app-password" not in str(info.value)
    assert "OSError" in str(info.value)


def test_send_never_logs_in_when_server_lacks_starttls() -> None:
    import smtplib

    class NoTLS(FakeSMTP):
        def starttls(self, context: ssl.SSLContext) -> None:
            raise smtplib.SMTPNotSupportedError("STARTTLS extension not supported by server.")

    settings = SmtpSettings.from_env(ENV)
    message = build_message("<p></p>", date(2026, 12, 24), settings.sender, ["you@example.com"])

    with pytest.raises(MailError):
        send(message, settings, smtp_factory=NoTLS)

    assert not any(e.startswith("login") for e in FakeSMTP.instances[0].events)


def test_send_wraps_unicode_errors_without_leaking_password() -> None:
    class Unicode(FakeSMTP):
        def login(self, user: str, password: str) -> None:
            password.encode("ascii")
            raise UnicodeEncodeError("ascii", password, 0, 1, "ordinal not in range")

    settings = SmtpSettings.from_env(ENV)
    message = build_message("<p></p>", date(2026, 12, 24), settings.sender, ["you@example.com"])

    with pytest.raises(MailError) as info:
        send(message, settings, smtp_factory=Unicode)

    assert "app-password" not in str(info.value)


def test_send_reports_refused_recipients() -> None:
    class Refusing(FakeSMTP):
        def send_message(self, message: EmailMessage) -> dict[str, tuple[int, bytes]]:
            return {"b@example.com": (550, b"no such user")}

    settings = SmtpSettings.from_env(ENV)
    message = build_message(
        "<p></p>", date(2026, 12, 24), settings.sender, ["a@example.com", "b@example.com"]
    )

    with pytest.raises(MailError, match="b@example.com"):
        send(message, settings, smtp_factory=Refusing)
