# Running AI Radar every morning

AI Radar reads the news digest CLI's JSON Lines output and writes
`briefing.html`. The steps below run it once a day.

## 1. Set the API key once

Get a free Gemini API key in Google AI Studio and store it as a user
environment variable. Never put the key in a script or in the scheduled
task's command line.

Windows (Command Prompt, applies to new sessions):

```bat
setx GEMINI_API_KEY "your-key"
```

macOS or Linux: add `export GEMINI_API_KEY=...` to your shell profile, or
to a file that only your user can read and that the cron job sources.

## 2. Check one manual run

```sh
<your digest command> | ai-radar run --db %USERPROFILE%\ai-radar\history.sqlite --out %USERPROFILE%\ai-radar\briefing.html
```

The last two lines show the token count and estimated cost. On the Gemini
free tier the cost is $0. `--max-tokens` (default 200000) stops model
calls for the run once spent; skipped items are retried next run.

To also get the briefing by email, set the `AI_RADAR_SMTP_*` variables
from the README the same way as the API key (`setx` on Windows), then add
`--email-to you@example.com` to the command.

## 3. Schedule it

### Windows Task Scheduler

Save the command from step 2 in `%USERPROFILE%\ai-radar\run.bat`, then:

```bat
schtasks /Create /SC DAILY /ST 07:00 /TN "AI Radar" /TR "%USERPROFILE%\ai-radar\run.bat"
```

Open `%USERPROFILE%\ai-radar\briefing.html` in your browser each morning.
To remove the task: `schtasks /Delete /TN "AI Radar"`.

### cron (macOS or Linux)

```cron
0 7 * * * . "$HOME/.ai-radar-env" && <your digest command> | ai-radar run --db "$HOME/ai-radar/history.sqlite" --out "$HOME/ai-radar/briefing.html" >> "$HOME/ai-radar/run.log" 2>&1
```

## Run it daily in GitHub Actions (no computer needed)

`.github/workflows/daily-briefing.yml` runs every day at 07:17 Israel time
(GitHub's `timezone: Asia/Jerusalem`). It installs feedbrief at a pinned
commit, fetches the last 100 hours from `.github/briefing/feeds.json`,
classifies new stories and emails the briefing.

### Secrets

The repository is public, so its Actions logs are public too. Keys and
addresses live only in repository secrets, which GitHub masks in logs.
Add these in Settings > Secrets and variables > Actions > New repository
secret, or with `gh secret set NAME --repo omerlevy11/ai-radar`, which
prompts for the value so it never lands in your shell history:

| Secret | Value |
|---|---|
| `GEMINI_API_KEY` | your Gemini API key |
| `AI_RADAR_SMTP_HOST` | e.g. `smtp.gmail.com` |
| `AI_RADAR_SMTP_USER` | the mail account that sends |
| `AI_RADAR_SMTP_PASSWORD` | for Gmail, an app password |
| `AI_RADAR_EMAIL_TO` | where the briefing goes |

Then start one run by hand from the Actions tab (Daily briefing > Run
workflow) to check it.

### How it behaves

- **History:** `history.sqlite` is kept in the Actions cache between runs,
  so stories don't repeat. GitHub removes cache entries unused for 7 days,
  so after a week of failed or skipped runs the next briefing may repeat
  recent stories once.
- **Failures:** if any step fails or the job times out, the run emails a
  short notice with a link to the run, and GitHub also emails the person
  who last changed the schedule. If installing AI Radar itself fails, only
  GitHub's email is sent. History is saved only after a successful run, so a
  failed run's stories are reported by the next one: the backup run the same
  morning, or the next day's run. The window is 100 hours, so
  stories survive three failed days in a row; after a fourth, the first
  day's stories are lost.
- **No false quiet days:** if every input line is invalid, or stories
  could not be classified (Gemini errors, invalid answers or the token
  limit) and the briefing would otherwise be empty or quiet, the run fails
  instead of emailing "Quiet day". feedbrief fails the run only when every
  feed fails; single failing feeds are named in the briefing's footer, along
  with the number of stories that could not be classified.
- **Timing:** GitHub can start scheduled runs late under load, and can
  drop them at busy times; the odd minute (:17) reduces that. On
  2026-12-25 GitHub created no 07:17 run at all, so a backup schedule runs
  at 06:47 UTC (08:47 Israel in winter, 09:47 in summer). A scheduled run
  first checks whether a briefing already succeeded today (Israel date) and
  sends nothing if so; if that check errors, the briefing runs anyway.
- **60 days:** GitHub disables scheduled workflows in a public repository
  after 60 days without repository activity (commits, merges). A disabled
  schedule sends no notice and no briefing. To prevent that without filler
  commits, a small `keepalive` job re-enables the workflow through the API
  on every scheduled run. GitHub does not document that this resets the
  60-day counter; community keep-alive tools rely on it. If the schedule is
  ever disabled anyway, re-enable it from the Actions tab or with
  `gh workflow enable daily-briefing.yml`.
- **Main only:** the job runs only on `main`, whose cache holds the history.
