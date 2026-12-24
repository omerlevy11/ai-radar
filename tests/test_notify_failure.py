from datetime import date
from email.message import EmailMessage

import pytest

from ai_radar import notify_failure
from ai_radar.mailer import MailError

ENV = {
    "AI_RADAR_SMTP_HOST": "smtp.example.com",
    "AI_RADAR_SMTP_USER": "me@example.com",
    "AI_RADAR_SMTP_PASSWORD": "app-password",
    "AI_RADAR_EMAIL_TO": "me@example.com",
    "RUN_URL": "https://github.com/o/r/actions/runs/1",
}


def test_builds_failure_notice_with_run_link() -> None:
    message = notify_failure.build_notice(ENV, date(2026, 12, 25))

    assert message["Subject"] == "AI Radar: briefing failed (2026-12-25)"
    assert message["To"] == "me@example.com"
    body = message.get_body(("html",))
    assert body is not None and "https://github.com/o/r/actions/runs/1" in body.get_content()


def test_link_is_escaped() -> None:
    env = {**ENV, "RUN_URL": "https://x/<script>"}

    body = notify_failure.build_notice(env, date(2026, 12, 25)).get_body(("html",))

    assert body is not None and "<script>" not in body.get_content()


def test_main_sends_notice_and_never_prints_address(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent: list[EmailMessage] = []
    monkeypatch.setattr(notify_failure, "send", lambda message, settings: sent.append(message))

    code = notify_failure.main(ENV)

    assert code == 0
    assert len(sent) == 1
    assert "me@example.com" not in capsys.readouterr().out


def test_main_reports_missing_settings(capsys: pytest.CaptureFixture[str]) -> None:
    env = {k: v for k, v in ENV.items() if k != "AI_RADAR_EMAIL_TO"}

    assert notify_failure.main(env) == 1
    assert "AI_RADAR_EMAIL_TO" in capsys.readouterr().err


def test_main_reports_send_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(message: EmailMessage, settings: object) -> None:
        raise MailError("could not send email via smtp.example.com:587 (OSError)")

    monkeypatch.setattr(notify_failure, "send", fail)

    assert notify_failure.main(ENV) == 1
    assert "could not send" in capsys.readouterr().err
