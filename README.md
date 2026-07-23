# Prompt History — itsm_health_report.py

--------------------------------------------------------------

### Prompt 1 — Initial build

"Build a Python script that generates a weekly ITSM health report from
Freshservice ticket data. It should compute SLA compliance, MTTR, recurring
issues/root causes, change success rate, and service availability, then
output a PDF and email it out."

--------------------------------------------------------------

### Prompt 2 — Freshservice-specific scoping and conventions

"This needs to match our actual Freshservice setup not generic assumptions.
Scope tickets to one client via the Freshservice Department and also filter
by our internal team's Group (CloudFalcons) — combine both with AND when
they're set. Use the real `issue_bucket` custom field for issue
classification when it's present instead of guessing from keywords and use
`effort_required_to_resolve_in_mins` for MTTR when it's tracked, falling
back to created, resolved wall-clock time otherwise."

--------------------------------------------------------------

### Prompt 3 — Timezone correctness

"Date filters need to match local calendar days as seen in the Freshservice
UI (Asia/Kolkata) not UTC — convert local day boundaries to UTC instants
before querying, and convert all ticket timestamps to IST for display."

--------------------------------------------------------------

### Prompt 4 — Excluded bucket handling

"Tickets tagged `issue_bucket = Merged` should be excluded from every total
in the report, but still show up as a line item in the raw bucket
breakdown so we're not hiding data, just not double-counting it."

--------------------------------------------------------------

### Prompt 5 — Match the original report template

"Split the issue-bucket breakdown into two tables like our original Weekly
Health Report template — one for Infrastructure buckets and one for
Application Support (Incident / SR)."

--------------------------------------------------------------

### Prompt 6 — Multi-source support

"Add support for ServiceNow and Jira Service Management as alternate/
additional data sources, selectable with a `--source` flag
(freshservice / servicenow / jira / all), each with its own connector and
normalized ticket shape."

--------------------------------------------------------------

### Prompt 7 — Demo mode and safe testing

"Add a `--demo` mode that generates realistic synthetic ticket data so the
script can be run and tested without real credentials, and a
`--skip-email` flag so it can be tested without actually sending mail."

--------------------------------------------------------------

### Prompt 8 — Trend history and week-over-week comparison

"Persist each week's metrics locally so we can show a weekly comparison —
track ticket volume, resolution counts, MTTR, priority mix, and bucket
counts over the last several weeks, and compute a week-over-week trend."

--------------------------------------------------------------

### Prompt 9 — Never overwrite report files

"Make sure re-running the script for the same week never silently
overwrites a previous PDF. if the output
file already exists."

--------------------------------------------------------------

### Prompt 10 — Better API error messages

"When the Freshservice API call fails, don't just print the status code —
give a useful message. Especially for 401 vs 403: 403 usually means IP
allowlisting, an agent role/permission issue, or a plan-level restriction,
so say that explicitly."

--------------------------------------------------------------

### Prompt 11 — Add an AI-polished executive summary

"On top of the rule-based summary add an optional AI layer using the
Anthropic API that rewrites it in business-friendly prose for a
non-technical executive audience. Keep the rule-based version as the
fallback if there's no API key or the call fails, and add
`--anthropic-key` / `--no-ai-summary` flags."

--------------------------------------------------------------

### Prompt 12 — Expand the AI layer

"Add more AI features on top of the summary: statistical anomaly detection
against the historical baseline, AI root-cause reasoning for anything
flagged as anomalous, a short predictive forecast for next week, and
AI-augmented recommendations shown alongside.

--------------------------------------------------------------

### Prompt 13 — Turn AI on by default + document cost

"Switch all the AI features to be ON by default now fully AI-powered
out of the box since each one already degrades without a key."

--------------------------------------------------------------


### Prompt 14 — Make email send by default

"Flip the email behavior it should send by default now instead of
requiring an opt-in flag. Rename the flag to `--skip-email` for people who
just want to generate the PDF without sending it."

--------------------------------------------------------------

### Prompt 15 — PDF polish

"Improve the PDF output — add charts for priority breakdown, bucket
breakdown, MTTR by bucket, week-over-week comparison, and bucket trend
over time. Add RAG (red/amber/green) color coding on the priority table,
section banners, our logo in the header, and consistent styled tables
throughout."

--------------------------------------------------------------

### Prompt 16 — Documentation pass

"Add a full module covering install steps, all the config env
vars (Freshservice, ServiceNow, Jira, AI, email), and example usage for
`--demo`, `--skip-email`, `--client`, and the AI flags so anyone on the
team can pick this up without reading the whole script."

--------------------------------------------------------------
