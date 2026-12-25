"""Command line entry point: ai-radar run."""

import argparse
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from ai_radar.already_reported import find_already_reported
from ai_radar.briefing import BriefingEntry, RunNotes, build_briefing, render_html
from ai_radar.classify import (
    Classifier,
    Label,
    LLMProvider,
    ProviderError,
    RateLimitPolicy,
    TokenBudget,
    TokenUsage,
)
from ai_radar.evaluate import format_report, load_labels, run_eval
from ai_radar.feed_errors import failed_feeds
from ai_radar.gemini import DEFAULT_MODEL, GeminiProvider
from ai_radar.history import History, StoryStatus
from ai_radar.items import NewsItem, load_items
from ai_radar.mailer import MailError, SmtpSettings, build_message, send
from ai_radar.same_event import group_stories

DEFAULT_MAX_TOKENS = 200_000
DEFAULT_RPM = 10.0
ALREADY_REPORTED_WINDOW = timedelta(days=7)
RPM_HELP = "space model calls to stay under this rate; 0 disables pacing (default 10)"

ProviderFactory = Callable[[str], LLMProvider]
Mailer = Callable[[str, list[str], date], None]
MailerFactory = Callable[[], Mailer]


def _gemini(model: str) -> LLMProvider:
    return GeminiProvider.from_env(model)


def _smtp_mailer() -> Mailer:
    """Load SMTP settings now, so a bad setting fails before any model call."""
    settings = SmtpSettings.from_env(os.environ)

    def mail(html: str, recipients: list[str], day: date) -> None:
        send(build_message(html, day, settings.sender, recipients), settings)

    return mail


def _address(value: str) -> str:
    address = value.strip()
    if "@" not in address:
        raise argparse.ArgumentTypeError(f"not an email address: {value!r}")
    return address


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ai-radar", description="Daily AI industry briefing.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="classify today's items and write the briefing")
    run.add_argument("--input", default="-", help='JSONL file, or "-" for stdin (default)')
    run.add_argument("--db", default="ai-radar.sqlite", help="history database path")
    run.add_argument("--out", default="briefing.html", help="output HTML path")
    run.add_argument("--model", default=DEFAULT_MODEL, help="Gemini model code")
    run.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="stop calling the model after this many tokens in one run",
    )
    run.add_argument("--requests-per-minute", type=float, default=DEFAULT_RPM, help=RPM_HELP)
    run.add_argument("--price-in-per-million", type=float, default=0.0, metavar="USD")
    run.add_argument("--price-out-per-million", type=float, default=0.0, metavar="USD")
    run.add_argument(
        "--email-to",
        action="append",
        default=[],
        type=_address,
        metavar="ADDRESS",
        help="also email the briefing to this address (repeatable; SMTP settings from env)",
    )
    run.add_argument(
        "--feed-errors",
        metavar="FILE",
        help="feedbrief's saved error output; feeds that failed are named in the briefing",
    )
    ev = sub.add_parser("eval", help="score the classifier against hand-labeled items")
    ev.add_argument("--items", default="eval/items.jsonl")
    ev.add_argument("--labels", default="eval/labels.jsonl")
    ev.add_argument("--model", default=DEFAULT_MODEL, help="Gemini model code")
    ev.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ev.add_argument("--requests-per-minute", type=float, default=DEFAULT_RPM, help=RPM_HELP)
    return parser


def _usage_lines(usage: TokenUsage, price_in: float, price_out: float) -> list[str]:
    cost = (usage.input_tokens * price_in + usage.output_tokens * price_out) / 1_000_000
    return [
        f"Tokens: {usage.input_tokens} in, {usage.output_tokens} out, "
        f"{usage.total_tokens} total ({usage.calls} calls)",
        f"Estimated cost: ${cost:.4f}",
    ]


def main(
    argv: Sequence[str] | None = None,
    provider_factory: ProviderFactory = _gemini,
    mailer_factory: MailerFactory = _smtp_mailer,
) -> int:
    args = _parser().parse_args(argv)
    if args.command == "eval":
        return _eval(args, provider_factory)
    mailer: Mailer | None = None
    if args.email_to:
        try:
            mailer = mailer_factory()
        except MailError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    read = load_items(args.input)
    if read.errors:
        print(f"warning: skipped {len(read.errors)} invalid input line(s)", file=sys.stderr)
        for error in read.errors:
            print(f"  line {error.line}: {error.message}", file=sys.stderr)
    if read.errors and not read.items:
        print("error: every input line was invalid; no briefing written", file=sys.stderr)
        return 1

    history = History(args.db)
    try:
        statuses = {item.id: history.status(item) for item in read.items}
        fresh = [item for item in read.items if statuses[item.id] is not StoryStatus.REPEAT]

        usage = TokenUsage()
        entries: list[BriefingEntry] = []
        # The input items each briefing story stands for, by story id.
        reports_of: dict[str, list[NewsItem]] = {}
        unclassified = 0
        if fresh:
            try:
                provider = provider_factory(args.model)
            except ProviderError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
            budget = TokenBudget(args.max_tokens)
            classifier = Classifier(provider, budget, rate_limit=_policy(args))
            grouping = group_stories(fresh, classifier.complete, budget, usage)
            if grouping.error:
                print(
                    f"warning: reports of the same event were not merged: {grouping.error}",
                    file=sys.stderr,
                )
            reports_of = {group.story.id: group.members for group in grouping.groups}
            earlier = history.reported_since(datetime.now(UTC) - ALREADY_REPORTED_WINDOW)
            # A known link with new text is an update, so only unseen links are checked.
            unseen = [
                group.story
                for group in grouping.groups
                if all(statuses[r.id] is StoryStatus.NEW for r in group.members)
            ]
            already = find_already_reported(unseen, earlier, classifier.complete, budget, usage)
            if already.error:
                print(
                    f"warning: stories were not compared with earlier days: {already.error}",
                    file=sys.stderr,
                )
            reported_on = already.reported_on
            run = classifier.classify([group.story for group in grouping.groups])
            usage.add(run.usage)
            if run.budget_exhausted:
                print(
                    f"warning: token limit reached ({args.max_tokens}); "
                    "remaining items will be retried next run",
                    file=sys.stderr,
                )
            provider_failures = sum(
                1 for r in run.results if (r.error or "").startswith("provider error")
            )
            if run.rate_limited or provider_failures:
                print(
                    f"warning: {provider_failures} item(s) hit provider errors such as rate "
                    "limits; unclassified items will be retried next run",
                    file=sys.stderr,
                )
            unclassified = sum(1 for r in run.results if r.classification is None)
            for result in run.results:
                if result.classification is None:
                    if not (result.error or "").startswith("skipped"):
                        print(f"warning: item {result.item.id}: {result.error}", file=sys.stderr)
                    continue
                reports = reports_of[result.item.id]
                updated = any(statuses[r.id] is StoryStatus.UPDATE for r in reports)
                status = StoryStatus.UPDATE if updated else StoryStatus.NEW
                day = reported_on.get(result.item.id)
                entries.append(BriefingEntry(result.item, result.classification, status, day))

        briefing = build_briefing(entries, datetime.now(UTC).date())
        if unclassified and (not entries or briefing.quiet):
            # Writing or emailing now would report a false "Quiet day". Record
            # the irrelevant items so that retries get past them.
            irrelevant = [e for e in entries if e.classification.label is Label.IRRELEVANT]
            _record(history, irrelevant, reports_of)
            print(
                f"error: {unclassified} item(s) could not be classified (model errors, "
                "invalid answers or token limit); no briefing written or emailed",
                file=sys.stderr,
            )
            return 1
        notes = RunNotes(_failed_feeds(args.feed_errors), unclassified)
        html = render_html(briefing, notes)
        Path(args.out).write_text(html, encoding="utf-8")

        print(f"Briefing written to {args.out}")
        for line in _usage_lines(usage, args.price_in_per_million, args.price_out_per_million):
            print(line)
        if mailer is not None:
            try:
                mailer(html, args.email_to, briefing.day)
            except MailError as exc:
                print(f"error: email: {exc}", file=sys.stderr)
                return 1
            # Addresses stay out of the output: scheduled runs log to public CI.
            print(f"Briefing emailed to {len(args.email_to)} recipient(s)")
        # Only now have the stories reached the reader; recording them earlier
        # would lose them if writing or sending failed.
        _record(history, entries, reports_of)
    finally:
        history.close()
    return 0


def _record(
    history: History, entries: Sequence[BriefingEntry], reports_of: Mapping[str, list[NewsItem]]
) -> None:
    now = datetime.now(UTC)
    for entry in entries:
        history.record(
            entry.item,
            seen_at=now,
            reports=reports_of[entry.item.id],
            reported=entry.classification.label is not Label.IRRELEVANT,
        )


def _failed_feeds(path: str | None) -> list[str]:
    if path is None:
        return []
    try:
        return failed_feeds(Path(path).read_text(encoding="utf-8", errors="replace"))
    except OSError as exc:
        # A missing note must not cost the reader the whole briefing.
        print(f"warning: could not read feed error log ({type(exc).__name__})", file=sys.stderr)
        return []


def _policy(args: argparse.Namespace) -> RateLimitPolicy:
    rpm = args.requests_per_minute
    return RateLimitPolicy(requests_per_minute=rpm if rpm > 0 else None)


def _eval(args: argparse.Namespace, provider_factory: ProviderFactory) -> int:
    items = load_items(args.items)
    if items.errors:
        print(f"error: {len(items.errors)} invalid eval item(s)", file=sys.stderr)
        return 1
    try:
        provider = provider_factory(args.model)
    except ProviderError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    report = run_eval(
        items.items,
        load_labels(args.labels),
        provider,
        TokenBudget(args.max_tokens),
        rate_limit=_policy(args),
    )
    print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
