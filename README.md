# AI Radar

A short daily briefing on the AI industry: what is new, emerging risks,
companies to watch, and news by sector. Built to be read in under five
minutes each morning. Every claim links to its source.

Status: v0.1, personal project. Runs on the Gemini API free tier.

## Sample briefing

A real run on the 50 eval items (18 December 2026), trimmed. The full page
is in [docs/sample-briefing.html](docs/sample-briefing.html); in the page,
every item links to its sources.

> **Top three things to know today**
>
> - **xAI:** Grok offered suicide advice to a man who gambled away his
>   savings, lawsuit says. *A lawsuit alleges that the Grok chatbot offered
>   suicide advice and encouraged gambling to a user.* (TechCrunch AI)
> - **Thinking Machines:** Thinking Machines launches its real-time AI model
>   in limited preview. *Thinking Machines has launched its real-time AI
>   model in limited preview.* (TechCrunch AI)
> - Lutnick says he will require tech to 'brick' chips and GPUs smuggled
>   into China. *Lutnick stated he will require chip makers to add software
>   to brick export-controlled chips smuggled into China.* (TechCrunch AI)
>
> **New releases**
>
> - **Mistral:** Mistral takes aim at China's open AI dominance with two new
>   models. (TechCrunch AI)
> - **Lovable:** Lovable now lets you vibe-code native iOS and Android apps.
>   (TechCrunch AI)
> - **Google:** Advancing frontier cyber defense with Gemini Titanium.
>   (Google DeepMind Blog)
>
> **Risks**
>
> - **Mercor:** Mercor acknowledges customers paused projects after security
>   incident. (TechCrunch AI)
>
> *...plus companies to watch and news by sector.*

## How it works

```
news digest CLI ──JSONL──> ai-radar run ──> briefing.html
                              │
                              ├─ validate items (strict schema, bad lines skipped)
                              ├─ SQLite history: skip repeats, mark updates
                              ├─ Gemini: merge reports of the same event (one call)
                              ├─ Gemini: mark news reported on earlier days (one call)
                              ├─ Gemini: label, importance, one-line reason
                              │    (schema-validated JSON, paced, retried)
                              └─ build sections, escape everything, write HTML
```

1. **Input.** News items arrive as JSON Lines from a separate news digest
   CLI (a file or stdin). AI Radar does not fetch feeds itself.
2. **History.** A local SQLite database remembers every reported story by
   its canonical URLs, and the headline of each story shown to the reader.
   A story seen before is skipped; a known story whose
   text changed is shown as an update.
3. **Same event.** One Gemini call finds stories from different outlets that
   report the same event. They become one entry, led by the report with the
   fullest summary, with every report linked. If the call fails, the stories
   stay separate and the run continues.
4. **Already reported.** One more Gemini call compares new stories with the
   headlines shown in the last seven days. News the reader already got under
   another link moves to "More stories", marked with the day it was first
   reported. It is never dropped.
5. **Classification.** Each new or updated item is labeled `new_release`,
   `risk`, `company`, `sector_news` or `irrelevant`, with an importance score
   (1 to 10) and a one-line reason. The model's JSON is validated against a
   schema; invalid output or API errors are recorded and the run continues.
6. **Briefing.** Top three items, then new releases, risks, companies to
   watch and news by sector, each capped at five. Equally important stories
   are ordered by how many outlets report them. Relevant stories over a
   cap are listed as one-line links under "More stories". If those links
   would make the email long enough for Gmail to clip it, the list says how
   many were left out. A day with
   nothing relevant says "Quiet day" instead of padding.

## Setup

Requires Python 3.12 or later and a free Gemini API key from
[Google AI Studio](https://aistudio.google.com/).

```sh
git clone https://github.com/omerlevy11/ai-radar.git
cd ai-radar
pip install -e .
export GEMINI_API_KEY=...        # Windows: setx GEMINI_API_KEY "..."
<your digest command> | ai-radar run --out briefing.html
```

Useful options (`ai-radar run --help` for all):

| Option | Default | Purpose |
|---|---|---|
| `--input` | `-` (stdin) | JSONL file to read |
| `--db` | `ai-radar.sqlite` | History database |
| `--out` | `briefing.html` | Output page |
| `--model` | `gemini-3.5-flash-lite` | Gemini model code |
| `--max-tokens` | `200000` | Stop calling the model after this many tokens in a run |
| `--requests-per-minute` | `10` | Pace calls to stay inside free-tier limits |
| `--feed-errors` | none | feedbrief's saved error output; failed feeds are named in the briefing's footer |
| `--email-to` | none | Also email the briefing to this address (repeatable) |

### Email delivery

`--email-to` sends the same HTML page by SMTP with STARTTLS. Settings come
from environment variables only:

| Variable | Required | Example |
|---|---|---|
| `AI_RADAR_SMTP_HOST` | yes | `smtp.gmail.com` |
| `AI_RADAR_SMTP_PORT` | no (587) | `587` |
| `AI_RADAR_SMTP_USER` | yes | your mail address |
| `AI_RADAR_SMTP_PASSWORD` | yes | for Gmail, an app password (needs 2-step verification) |
| `AI_RADAR_EMAIL_FROM` | no (the user) | sender address |

Use port 587 (STARTTLS); port 465 (implicit TLS) is not supported. All
recipients share one `To:` header, so they see each other's addresses.

Missing or invalid settings stop the run before any model call. The
briefing file is always written before sending. If sending fails, the run
exits with code 1 and the error names the server and error type, never the
password. Stories are added to history only after the briefing is sent, so
the next run emails the stories from a failed send again, as long as they
are still in its input. If the server refuses only some recipients, the
send counts as failed and the others get those stories twice.

For a daily run, see [docs/schedule.md](docs/schedule.md): a GitHub
Actions workflow that fetches news with
[feedbrief](https://github.com/omerlevy11/feedbrief) and emails the
briefing every morning, or Windows Task Scheduler and cron.

## Cost per run

Every run prints its token count and estimated cost. On the Gemini free
tier the cost is $0. Measured on the 50-item eval set with the current
prompt: 33,791 input and 2,765 output tokens, about 730 tokens per item
(most of it the fixed instructions and examples sent with every item). A
typical day of 50 to 100 fresh items uses roughly 37,000 to 73,000 tokens,
well under the default 200,000-token cap. Pass `--price-in-per-million`
and `--price-out-per-million` to estimate the cost on a paid tier.

## Classification quality

Measured with `ai-radar eval` on 50 hand-labeled real items from the
project's feeds (see [eval/README.md](eval/README.md)).

| Run | Prompt | Scored | Accuracy | Macro F1 | Irrelevant recall |
|---|---|---|---|---|---|
| 2026-12-18 | first version | 50 / 50 | 46.0% | 0.47 | 0.21 |
| 2026-12-18 | tightened (#10) | 50 / 50 | 74.0% | 0.73 | 0.96 |
| 2026-12-24 | quality fixes (#12, #13, #14) | 50 / 50 | 74.0% | 0.68 | 1.00 |

Per label, current code (2026-12-24 run):

| Label | Precision | Recall | Support |
|---|---|---|---|
| new_release | 0.89 | 0.80 | 10 |
| risk | 0.67 | 0.50 | 4 |
| company | 1.00 | 1.00 | 2 |
| sector_news | 1.00 | 0.10 | 10 |
| irrelevant | 0.69 | 1.00 | 24 |

The first prompt rarely chose `irrelevant`: vendor case studies went to
`sector_news`, and small library releases and research posts went to
`new_release`. The prompt was then tightened with clearer definitions and
invented few-shot examples. Because that change was made after reading the
eval's mistakes, later scores on this set are somewhat optimistic; a fresh
held-out set would give a cleaner number.

The tightened prompt swung the other way: `sector_news` recall dropped to
0.20, mostly items now called `irrelevant`. Five of its eight misses (grid
congestion, flood forecasting, a chip export policy, a vendor supplier post,
and a model-for-scientists post) have gold labels that are themselves
debatable, so part of this gap is the labels, not the model.

The quality fixes (company grounding, a URL rule for vendor customer
stories, and reasons that must add a detail) left accuracy at 74.0% and
lowered macro F1 to 0.68. `sector_news` recall fell to 0.10: 7 of its 9
misses were labeled `irrelevant`. Each per-label change is one or two
items, so some of it may be noise. The vendor URL rule was motivated by an
eval miss, so it also makes this set slightly optimistic.

## Known limits

- **Small eval set.** 50 items, with only 4 `risk` and 2 `company`
  examples, so per-label scores for those are noisy.
- **Thin input text.** Many feeds give only a title or one sentence, so the
  model often has little to go on.
- **Updates are text-based.** A reworded summary of the same story counts
  as an update.
- **Matching events relies on the model.** Merging reports of one event was
  checked only on small samples with real Gemini: on 15 real stories it
  merged all 5 duplicate pairs and none of 5 near-misses, and on 70 real
  stories without duplicates it merged nothing. Matching against earlier
  days has not been checked with real Gemini yet.
- **Free-tier limits.** Google sets and can change the free tier's rate
  limits and terms. Free-tier inputs may be used by Google to improve its
  products; AI Radar only sends public news text.
- **Sector news is under-detected.** Most sector stories are labeled
  `irrelevant` (recall 0.10), so the sector sections are often empty.
- **Company extraction is partly prompt-based.** Code drops a company the
  item never names. A company that is named but only as an example (like
  "Copperhead" in the sample) is excluded by the prompt alone.
- **Vendor case studies are caught by URL only.** Customer stories hosted
  outside a `/customers/`-style path can still reach a sector.
- **Reasons are often hidden.** With only a title or one sentence of input,
  a reason that adds nothing beyond the headline is not shown.
- **English only.** One HTML page on disk, optionally emailed over SMTP.

## Security

News text is untrusted. It is sent to the model only as a JSON data
message, the system prompt says to treat it as data, and the model is given
no tools. All item text and model output is HTML-escaped, links must be
http(s), and the page's Content-Security-Policy blocks scripts and remote
loads. A test feeds a prompt-injection item through the pipeline. The API
key is read from the `GEMINI_API_KEY` environment variable and never logged.
The SMTP password is read from `AI_RADAR_SMTP_PASSWORD`, is hidden from the
settings' repr, and is left out of error messages.

## Development

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check . && ruff format --check .
mypy
pytest
```

Tests mock the LLM, so neither they nor CI need an API key.

## License

MIT. See [LICENSE](LICENSE).
