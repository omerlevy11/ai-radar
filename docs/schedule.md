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
