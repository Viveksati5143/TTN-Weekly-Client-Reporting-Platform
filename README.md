# ITSM Weekly Health Report Generator - AI-Powered Edition
==========================================================
Fetches ticket/incident/change data from Freshservice, ServiceNow, and/or
Jira Service Management, computes SLA compliance, MTTR, recurring issues /
root causes, change success rate, and service availability, then layers
AI analysis on top: a business-friendly executive summary, statistical
anomaly detection (compared against prior weeks - not itself), AI root-cause
reasoning for anything flagged, a short predictive forecast, and AI-augmented
recommendations - alongside the deterministic rule-based risk/action-item
list, which always runs regardless of AI availability so action items never
silently disappear if a key is missing or an API call fails.

Produces a PDF (charts, risk areas, recommendations, action items) and
emails it out. No file this script writes will ever silently overwrite a
previous report - see `safe_path()`.

Freshservice-specific behavior (matches ttnmssupport's own reporting
conventions, not generic guesses):
  - Tickets are scoped to one client via Freshservice Department lookup.
  - Issue-bucket classification uses the real `issue_bucket` custom field
    when present, falling back to keyword-guessing only if it's missing.
  - MTTR uses the tracked `effort_required_to_resolve_in_mins` custom field
    when present, falling back to created->resolved wall-clock time otherwise.
  - Tickets tagged issue_bucket="Merged" are excluded from every total
    (but still shown as a line item in the raw bucket breakdown).
  - Date filters are converted from local calendar days (Asia/Kolkata by
    default) to UTC instants, matching what you'd see in the Freshservice UI
    - see FRESHSERVICE_TIMEZONE below.

Anomaly detection note: baselines are computed from PRIOR weeks only, never
including the current week being evaluated. (An earlier draft of this AI
layer compared the current week against a history list that already
included itself, which made every anomaly check structurally unable to
fire - verified broken with a reproduction case: a 95%->60% SLA crash went
undetected. That bug is fixed here.)

------------------------------------------------------------------------
INSTALL
------------------------------------------------------------------------
pip install requests matplotlib reportlab pytz numpy

------------------------------------------------------------------------
CONFIG  (env vars, or edit the defaults below)
------------------------------------------------------------------------
# Freshservice
FRESHSERVICE_DOMAIN, FRESHSERVICE_API_KEY   defaults already set to ttnmssupport

# Tickets are scoped by BOTH of the two independent dimensions below,
# combined with AND when both resolve - Department identifies the CLIENT,
# Group identifies the internal TEAM handling their tickets (e.g. CloudFalcons).
# Either alone still works if that's all you configure.
FRESHSERVICE_COMPANY_NAME    optional - client/Department name; if unset, falls
                              back to whatever --client you pass
FRESHSERVICE_DEPARTMENT_ID   optional - set directly once you know it, to skip
                              the Department name lookup entirely
FRESHSERVICE_GROUP_NAME      optional - internal team/Group name, default "CloudFalcons"
FRESHSERVICE_GROUP_ID        optional - set directly once you know it (default
                              already set to CloudFalcons's ID, 6000189254), to
                              skip the Group name lookup entirely
FRESHSERVICE_TIMEZONE        local timezone for day-boundary conversion, default
                              "Asia/Kolkata"

# ServiceNow
SERVICENOW_INSTANCE      e.g. "acmecorp"  -> https://acmecorp.service-now.com
SERVICENOW_USER, SERVICENOW_PASSWORD

# Jira Service Management
JIRA_BASE_URL             e.g. "https://acmecorp.atlassian.net"
JIRA_EMAIL, JIRA_API_TOKEN
JIRA_PROJECT_KEY           e.g. "ITSM"

# AI - all ON by default now (fully AI-powered per your request). Each is
# independently toggleable and each gracefully falls back to non-AI behavior
# if ANTHROPIC_API_KEY is missing or a call fails - nothing crashes, nothing
# is silently overclaimed in the email (it only mentions what actually ran).
AI_SUMMARY_ENABLED        executive summary rewritten in business prose
AI_ANOMALY_DETECTION      statistical checks vs prior-week baseline (free -
                          pure math, no API call; only the explanation below
                          costs anything)
AI_ROOT_CAUSE_ANALYSIS    AI explanation of *why*, only runs if an anomaly
                          was actually found
AI_PREDICTIVE_INSIGHTS    short next-week forecast from the trend line
AI_RECOMMENDATIONS        AI-augmented recommendations, shown alongside
                          (not instead of) the deterministic rule-based list
ANTHROPIC_API_KEY         defaults to the key you provided. Get a new one at
                          https://platform.claude.com if you need to rotate.
ANTHROPIC_MODEL           defaults to claude-sonnet-5
AI_TIMEOUT                seconds before an AI call gives up, default 30

Rough cost with everything on: a handful of small API calls per run
(summary + up to 3 more only when there's something to analyze) - a few
cents per run at current Sonnet 5 pricing, at the very most.

# Email - defaults already set (Gmail SMTP, xyz@tothenew.com both ends)
SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD
REPORT_FROM_EMAIL, REPORT_TO_EMAILS, REPORT_CC_EMAILS (optional, comma-separated)

------------------------------------------------------------------------
USAGE
------------------------------------------------------------------------
python itsm_health_report.py                               # prompts for company name, then runs last week + emails
python itsm_health_report.py --demo                        # no credentials, generates + tries to email
python itsm_health_report.py --demo --skip-email           # generate only, no email (safe for testing)
python itsm_health_report.py --client "TataPlay Pulse"     # non-interactive, for cron/automation
python itsm_health_report.py --anthropic-key sk-ant-...    # turns on the AI-polished executive summary
python itsm_health_report.py --no-ai-summary                # explicitly stay on the free rule-based summary
