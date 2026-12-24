"""The footer that says what went wrong in a run that still produced a briefing."""

import json
from datetime import date
from pathlib import Path

import pytest

from ai_radar.briefing import Briefing, RunNotes, render_html
from ai_radar.classify import LLMResponse
from ai_radar.cli import main
from ai_radar.feed_errors import failed_feeds

FIXTURES = Path(__file__).parent / "fixtures"
EMPTY = Briefing(day=date(2026, 12, 18))


def test_footer_names_failed_feeds_even_on_a_quiet_day() -> None:
    html = render_html(EMPTY, RunNotes(failed_feeds=["OpenAI", "Mistral"]))

    footer = html.split('<footer class="run-notes">')[1]
    assert "Quiet day" in html
    assert "2 feeds could not be read: OpenAI, Mistral." in footer


def test_footer_counts_unclassified_stories() -> None:
    assert "1 story could not be classified" in render_html(EMPTY, RunNotes(unclassified=1))
    assert "3 stories could not be classified" in render_html(EMPTY, RunNotes(unclassified=3))


def test_no_footer_when_nothing_went_wrong() -> None:
    assert "<footer" not in render_html(EMPTY)
    assert "<footer" not in render_html(EMPTY, RunNotes())


def test_feed_names_are_escaped() -> None:
    html = render_html(EMPTY, RunNotes(failed_feeds=["<script>x</script>"]))

    assert "&lt;script&gt;x&lt;/script&gt;" in html
    assert "<script>" not in html


def test_failed_feeds_are_read_from_feedbrief_stderr() -> None:
    log = (
        'feedbrief: feed "OpenAI": Get "https://openai.com/news/rss.xml": timeout\n'
        "some other line\n"
        'feedbrief: feed "The \\"Daily\\" AI": unexpected status 503\n'
        'feedbrief: feed "OpenAI": again\n'
    )

    assert failed_feeds(log) == ["OpenAI", 'The "Daily" AI']


class SecondCallInvalid:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system: str, user: str, schema: dict[str, object]) -> LLMResponse:
        self.calls += 1
        answer = {
            "label": "new_release",
            "importance": 7,
            "reason": "",
            "sector": None,
            "company": None,
        }
        text = json.dumps(answer) if self.calls == 1 else "not json"
        return LLMResponse(text=text, input_tokens=1, output_tokens=1)


def _run(tmp_path: Path, log: Path) -> int:
    return main(
        [
            "run",
            "--input",
            str(FIXTURES / "items.jsonl"),
            "--db",
            str(tmp_path / "history.sqlite"),
            "--out",
            str(tmp_path / "briefing.html"),
            "--feed-errors",
            str(log),
        ],
        provider_factory=lambda model: SecondCallInvalid(),
    )


def test_run_reports_failed_feeds_and_unclassified_stories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ai_radar.classify.time.sleep", lambda seconds: None)
    log = tmp_path / "feed-errors.log"
    log.write_text('feedbrief: feed "OpenAI": timeout\n', encoding="utf-8")

    assert _run(tmp_path, log) == 0

    html = (tmp_path / "briefing.html").read_text(encoding="utf-8")
    assert "1 feed could not be read: OpenAI." in html
    assert "1 story could not be classified" in html


def test_unreadable_feed_error_log_does_not_stop_the_briefing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("ai_radar.classify.time.sleep", lambda seconds: None)

    assert _run(tmp_path, tmp_path / "missing.log") == 0

    assert "could not read feed error log" in capsys.readouterr().err
