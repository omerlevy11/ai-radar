import json
from collections.abc import Callable
from pathlib import Path

import pytest

from ai_radar.classify import LLMProvider, LLMResponse, ProviderError
from ai_radar.cli import main

FIXTURES = Path(__file__).parent / "fixtures"

VALID = json.dumps(
    {
        "label": "new_release",
        "importance": 7,
        "reason": "A model was released.",
        "sector": None,
        "company": None,
    }
)


@pytest.fixture(autouse=True)
def no_real_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pacing and backoff must never slow the test suite down."""
    monkeypatch.setattr("ai_radar.classify.time.sleep", lambda seconds: None)


class FakeProvider:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system: str, user: str, schema: dict[str, object]) -> LLMResponse:
        self.calls += 1
        return LLMResponse(text=VALID, input_tokens=1000, output_tokens=200)


def _factory(provider: FakeProvider) -> Callable[[str], LLMProvider]:
    return lambda model: provider


def _args(tmp_path: Path, input_path: Path, *extra: str) -> list[str]:
    return [
        "run",
        "--input",
        str(input_path),
        "--db",
        str(tmp_path / "history.sqlite"),
        "--out",
        str(tmp_path / "briefing.html"),
        *extra,
    ]


def test_run_writes_briefing_and_prints_usage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    provider = FakeProvider()

    code = main(_args(tmp_path, FIXTURES / "items.jsonl"), provider_factory=_factory(provider))

    html = (tmp_path / "briefing.html").read_text(encoding="utf-8")
    out = capsys.readouterr().out
    assert code == 0
    assert provider.calls == 2
    assert "Example Lab releases open-weight model" in html
    assert "Tokens: 2000 in, 400 out, 2400 total (2 calls)" in out
    assert "Estimated cost: $0.0000" in out


def test_cost_uses_configured_prices(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(
        _args(
            tmp_path,
            FIXTURES / "items.jsonl",
            "--price-in-per-million",
            "1.0",
            "--price-out-per-million",
            "5.0",
        ),
        provider_factory=_factory(FakeProvider()),
    )

    assert "Estimated cost: $0.0040" in capsys.readouterr().out


def test_second_run_on_same_items_is_a_quiet_day_with_no_calls(tmp_path: Path) -> None:
    main(_args(tmp_path, FIXTURES / "items.jsonl"), provider_factory=_factory(FakeProvider()))
    provider = FakeProvider()

    main(_args(tmp_path, FIXTURES / "items.jsonl"), provider_factory=_factory(provider))

    assert provider.calls == 0
    assert "Quiet day" in (tmp_path / "briefing.html").read_text(encoding="utf-8")


def test_empty_day_needs_no_provider(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")

    def no_provider(model: str) -> LLMProvider:
        raise AssertionError("provider must not be created")

    code = main(_args(tmp_path, empty), provider_factory=no_provider)

    assert code == 0
    assert "Quiet day" in (tmp_path / "briefing.html").read_text(encoding="utf-8")


def test_token_limit_stops_calls_and_skipped_items_are_retried_next_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    provider = FakeProvider()
    main(
        _args(tmp_path, FIXTURES / "items.jsonl", "--max-tokens", "1000"),
        provider_factory=_factory(provider),
    )
    assert provider.calls == 1
    assert "token limit reached" in capsys.readouterr().err

    retry = FakeProvider()
    main(_args(tmp_path, FIXTURES / "items.jsonl"), provider_factory=_factory(retry))

    # Only the skipped item: compared with the reported headline, then classified.
    assert retry.calls == 2


def test_missing_api_key_exits_with_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing(model: str) -> LLMProvider:
        raise ProviderError("set the GEMINI_API_KEY environment variable")

    code = main(_args(tmp_path, FIXTURES / "items.jsonl"), provider_factory=failing)

    assert code == 1
    assert "GEMINI_API_KEY" in capsys.readouterr().err


def test_invalid_input_lines_are_reported_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n", encoding="utf-8")

    code = main(_args(tmp_path, bad), provider_factory=_factory(FakeProvider()))

    # Every line invalid: fail rather than write an empty briefing.
    assert code == 1
    assert "skipped 1 invalid input line" in capsys.readouterr().err


def test_eval_command_prints_scores(capsys: pytest.CaptureFixture[str]) -> None:
    root = FIXTURES.parent.parent

    code = main(
        [
            "eval",
            "--items",
            str(root / "eval" / "items.jsonl"),
            "--labels",
            str(root / "eval" / "labels.jsonl"),
        ],
        provider_factory=_factory(FakeProvider()),
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "Items: 50" in out
    # 10 gold new_release items, plus 4 vendor customer stories forced to irrelevant.
    assert "Accuracy (scored items): 28.0%" in out


class RateLimitedProvider:
    def complete(self, system: str, user: str, schema: dict[str, object]) -> LLMResponse:
        raise ProviderError("Gemini API error 429", retryable=True)


def test_eval_reports_rate_limit_failures_separately(capsys: pytest.CaptureFixture[str]) -> None:
    root = FIXTURES.parent.parent

    code = main(
        [
            "eval",
            "--items",
            str(root / "eval" / "items.jsonl"),
            "--labels",
            str(root / "eval" / "labels.jsonl"),
            "--requests-per-minute",
            "0",
        ],
        provider_factory=lambda model: RateLimitedProvider(),
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "Scored: 0" in out
    assert "x provider error: Gemini API error 429" in out
    assert "x skipped: rate limited" in out


def test_run_warns_when_rate_limited(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(
        _args(tmp_path, FIXTURES / "items.jsonl", "--requests-per-minute", "0"),
        provider_factory=lambda model: RateLimitedProvider(),
    )

    assert "rate limit" in capsys.readouterr().err


class RecordingMailer:
    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[tuple[str, list[str]]] = []
        self.error = error

    def __call__(self, html: str, recipients: list[str], day: object) -> None:
        self.calls.append((html, recipients))
        if self.error is not None:
            raise self.error

    def factory(self) -> "RecordingMailer":
        return self


def test_run_emails_briefing_when_recipients_given(tmp_path: Path) -> None:
    mailer = RecordingMailer()
    argv = _args(
        tmp_path, FIXTURES / "items.jsonl", "--email-to", "a@example.com", "--email-to", "b@x.com"
    )

    code = main(argv, provider_factory=_factory(FakeProvider()), mailer_factory=mailer.factory)

    assert code == 0
    ((html, recipients),) = mailer.calls
    assert recipients == ["a@example.com", "b@x.com"]
    assert html == (tmp_path / "briefing.html").read_text(encoding="utf-8")


def test_run_does_not_load_mail_settings_without_recipients(tmp_path: Path) -> None:
    def factory() -> RecordingMailer:
        raise AssertionError("mail settings must not be loaded")

    code = main(
        _args(tmp_path, FIXTURES / "items.jsonl"),
        provider_factory=_factory(FakeProvider()),
        mailer_factory=factory,
    )

    assert code == 0


def test_run_fails_fast_on_bad_mail_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from ai_radar.mailer import MailError

    def factory() -> RecordingMailer:
        raise MailError("missing environment variable AI_RADAR_SMTP_HOST")

    provider = FakeProvider()
    argv = _args(tmp_path, FIXTURES / "items.jsonl", "--email-to", "a@example.com")

    code = main(argv, provider_factory=_factory(provider), mailer_factory=factory)

    assert code == 1
    assert provider.calls == 0
    assert not (tmp_path / "history.sqlite").exists()
    assert not (tmp_path / "briefing.html").exists()
    assert "AI_RADAR_SMTP_HOST" in capsys.readouterr().err


def test_run_reports_send_failure_but_keeps_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from ai_radar.mailer import MailError

    mailer = RecordingMailer(MailError("could not send email via smtp.example.com:587"))
    argv = _args(tmp_path, FIXTURES / "items.jsonl", "--email-to", "a@example.com")

    code = main(argv, provider_factory=_factory(FakeProvider()), mailer_factory=mailer.factory)

    assert code == 1
    assert (tmp_path / "briefing.html").exists()
    assert "could not send email" in capsys.readouterr().err


def test_stories_from_a_failed_send_are_emailed_by_the_next_run(tmp_path: Path) -> None:
    from ai_radar.mailer import MailError

    argv = _args(tmp_path, FIXTURES / "items.jsonl", "--email-to", "a@example.com")
    failing = RecordingMailer(MailError("could not send email via smtp.example.com:587"))
    main(argv, provider_factory=_factory(FakeProvider()), mailer_factory=failing.factory)
    working = RecordingMailer()

    code = main(argv, provider_factory=_factory(FakeProvider()), mailer_factory=working.factory)

    assert code == 0
    ((html, _),) = working.calls
    assert "Example Lab releases open-weight model" in html


def test_stories_are_not_emailed_again_after_a_successful_send(tmp_path: Path) -> None:
    argv = _args(tmp_path, FIXTURES / "items.jsonl", "--email-to", "a@example.com")
    mailer = RecordingMailer()
    main(argv, provider_factory=_factory(FakeProvider()), mailer_factory=mailer.factory)
    provider = FakeProvider()

    main(argv, provider_factory=_factory(provider), mailer_factory=mailer.factory)

    assert provider.calls == 0
    assert "Quiet day" in mailer.calls[1][0]


def test_stories_are_reported_again_when_the_briefing_file_cannot_be_written(
    tmp_path: Path,
) -> None:
    argv = _args(tmp_path, FIXTURES / "items.jsonl")
    unwritable = [*argv, "--out", str(tmp_path / "missing" / "briefing.html")]
    with pytest.raises(FileNotFoundError):
        main(unwritable, provider_factory=_factory(FakeProvider()))

    main(argv, provider_factory=_factory(FakeProvider()))

    html = (tmp_path / "briefing.html").read_text(encoding="utf-8")
    assert "Example Lab releases open-weight model" in html


@pytest.mark.parametrize("address", ["", "   ", "not-an-address"])
def test_run_rejects_blank_or_invalid_recipient(tmp_path: Path, address: str) -> None:
    provider = FakeProvider()
    argv = _args(tmp_path, FIXTURES / "items.jsonl", "--email-to", address)

    with pytest.raises(SystemExit) as info:
        main(argv, provider_factory=_factory(provider), mailer_factory=RecordingMailer().factory)

    assert info.value.code == 2
    assert provider.calls == 0


class FailingProvider:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system: str, user: str, schema: dict[str, object]) -> LLMResponse:
        self.calls += 1
        raise ProviderError("429 quota exceeded", retryable=True)


def test_run_fails_and_does_not_email_when_no_item_could_be_classified(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A broken model call must not go out as a false 'Quiet day'."""
    mailer = RecordingMailer()
    argv = _args(tmp_path, FIXTURES / "items.jsonl", "--email-to", "a@example.com")

    failing = FailingProvider()
    code = main(argv, provider_factory=lambda model: failing, mailer_factory=mailer.factory)

    assert code == 1
    assert mailer.calls == []
    assert "could not be classified" in capsys.readouterr().err


def test_run_success_message_does_not_print_recipient_addresses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Scheduled runs print to public CI logs."""
    mailer = RecordingMailer()
    argv = _args(tmp_path, FIXTURES / "items.jsonl", "--email-to", "secret@example.com")

    code = main(argv, provider_factory=_factory(FakeProvider()), mailer_factory=mailer.factory)

    captured = capsys.readouterr()
    assert code == 0
    assert "secret@example.com" not in captured.out + captured.err
    assert "Briefing emailed to 1 recipient(s)" in captured.out


class InvalidOutputProvider:
    def complete(self, system: str, user: str, schema: dict[str, object]) -> LLMResponse:
        return LLMResponse(text="not json", input_tokens=10, output_tokens=1)


def test_run_fails_when_every_model_answer_is_invalid(tmp_path: Path) -> None:
    mailer = RecordingMailer()
    argv = _args(tmp_path, FIXTURES / "items.jsonl", "--email-to", "a@example.com")
    provider = InvalidOutputProvider()

    code = main(argv, provider_factory=lambda model: provider, mailer_factory=mailer.factory)

    assert code == 1
    assert mailer.calls == []


IRRELEVANT = json.dumps(
    {"label": "irrelevant", "importance": 1, "reason": "", "sector": None, "company": None}
)


class FirstIrrelevantThenFailing:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system: str, user: str, schema: dict[str, object]) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(text=IRRELEVANT, input_tokens=10, output_tokens=1)
        raise ProviderError("500 server error", retryable=False)


def test_run_fails_when_briefing_would_be_quiet_but_items_are_unclassified(
    tmp_path: Path,
) -> None:
    mailer = RecordingMailer()
    argv = _args(tmp_path, FIXTURES / "items.jsonl", "--email-to", "a@example.com")
    provider = FirstIrrelevantThenFailing()

    code = main(argv, provider_factory=lambda model: provider, mailer_factory=mailer.factory)

    assert code == 1
    assert mailer.calls == []


def test_irrelevant_items_are_not_classified_again_after_an_incomplete_run(
    tmp_path: Path,
) -> None:
    """Otherwise a run cut short by the token limit could never get past them."""
    argv = _args(tmp_path, FIXTURES / "items.jsonl")
    incomplete = FirstIrrelevantThenFailing()
    main(argv, provider_factory=lambda model: incomplete)
    retry = FakeProvider()

    main(argv, provider_factory=_factory(retry))

    assert retry.calls == 1


def test_run_fails_when_every_input_line_is_invalid(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x"}\n{"id": "y"}\n', encoding="utf-8")
    mailer = RecordingMailer()

    code = main(
        _args(tmp_path, bad, "--email-to", "a@example.com"),
        provider_factory=_factory(FakeProvider()),
        mailer_factory=mailer.factory,
    )

    assert code == 1
    assert mailer.calls == []


class IrrelevantProvider:
    def complete(self, system: str, user: str, schema: dict[str, object]) -> LLMResponse:
        return LLMResponse(text=IRRELEVANT, input_tokens=10, output_tokens=1)


def test_real_quiet_day_is_still_emailed(tmp_path: Path) -> None:
    mailer = RecordingMailer()
    argv = _args(tmp_path, FIXTURES / "items.jsonl", "--email-to", "a@example.com")
    provider = IrrelevantProvider()

    code = main(argv, provider_factory=lambda model: provider, mailer_factory=mailer.factory)

    assert code == 0
    ((html, _),) = mailer.calls
    assert "Quiet day" in html
