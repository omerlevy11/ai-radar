# AI Radar

A short daily briefing on the AI industry: what is new, emerging risks, companies to watch, and news by sector.

AI Radar reads news items as JSON Lines, classifies them with an LLM, keeps a local SQLite history so stories are not repeated, and writes a briefing that takes under five minutes to read. Every claim links to its source.

Status: early development, not usable yet.

## Usage

```sh
pip install -e .
export GEMINI_API_KEY=...   # free key from Google AI Studio
<your digest command> | ai-radar run --out briefing.html
```

Run `ai-radar run --help` for all options. See [docs/schedule.md](docs/schedule.md)
for a daily schedule.

## Development

Requires Python 3.12 or later.

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check . && ruff format --check .
mypy
pytest
```

## License

MIT. See [LICENSE](LICENSE).
