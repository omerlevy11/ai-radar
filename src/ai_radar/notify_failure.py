"""Email a short notice when the scheduled briefing run fails.

Run as `python -m ai_radar.notify_failure`. Reads the same SMTP settings as
`ai-radar run`, plus AI_RADAR_EMAIL_TO and an optional RUN_URL.
"""

import html
import os
import sys
from collections.abc import Mapping
from datetime import UTC, date, datetime
from email.message import EmailMessage

from ai_radar.mailer import MailError, SmtpSettings, send


def build_notice(env: Mapping[str, str], day: date) -> EmailMessage:
    settings = SmtpSettings.from_env(env)
    recipient = env.get("AI_RADAR_EMAIL_TO", "").strip()
    if not recipient:
        raise MailError("missing environment variable AI_RADAR_EMAIL_TO")
    run_url = env.get("RUN_URL", "").strip()
    message = EmailMessage()
    try:
        message["Subject"] = f"AI Radar: briefing failed ({day.isoformat()})"
        message["From"] = settings.sender
        message["To"] = recipient
    except ValueError as exc:
        raise MailError(f"invalid email header: {exc}") from None
    text = "Today's AI Radar run failed. If no briefing arrived, its stories come tomorrow."
    link = f"Details: {run_url}" if run_url else ""
    message.set_content(f"{text}\n{link}\n")
    message.add_alternative(f"<p>{html.escape(text)}</p><p>{html.escape(link)}</p>", subtype="html")
    return message


def main(env: Mapping[str, str] | None = None) -> int:
    env = os.environ if env is None else env
    try:
        message = build_notice(env, datetime.now(UTC).date())
        send(message, SmtpSettings.from_env(env))
    except MailError as exc:
        print(f"error: failure notice not sent: {exc}", file=sys.stderr)
        return 1
    print("Failure notice emailed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
