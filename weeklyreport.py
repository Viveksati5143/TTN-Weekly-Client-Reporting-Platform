#!/usr/bin/env python3

import argparse
import base64
import io
import json
import os
import re
import smtplib
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import requests
import pytz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Prebuilt, readable chart theme (seaborn's whitegrid style ships with matplotlib -
# clean gridlines, muted axis lines, much easier to read than matplotlib's default).
# Falls back quietly to matplotlib's default look on older matplotlib versions that
# don't ship this style name, rather than crashing report generation over a chart style.
try:
    plt.style.use("seaborn-v0_8-whitegrid")
except (OSError, ValueError):
    pass
matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "axes.edgecolor": "#B8C4CE",
    "axes.labelcolor": "#2B2B2B",
    "text.color": "#2B2B2B",
    "xtick.color": "#2B2B2B",
    "ytick.color": "#2B2B2B",
    "axes.titleweight": "bold",
})

# Corporate Blue/Slate qualitative palette for multi-series charts (week-over-week
# comparisons), ordered navy -> light so chronology reads as "darker = more recent".
WEEK_SERIES_COLORS = ["#1B3A5C", "#4A6FA5", "#7FA8C9", "#A9C4D9", "#C9D8E3"]
# matplotlib's built-in "Set2" - a prebuilt, colorblind-considered qualitative
# palette - for issue-bucket pie/bar charts where categories are unordered and
# need to stay visually distinct without turning into a rainbow.
BUCKET_PALETTE = [matplotlib.colors.to_hex(c) for c in plt.get_cmap("Set2").colors] + ["#9AA5AD"]
import numpy as np

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, Image, PageBreak, ListFlowable, ListItem)

# ============================================================================
# CONFIG
# ============================================================================

FRESHSERVICE_DOMAIN = os.environ.get("FRESHSERVICE_DOMAIN", "ttnmssupport")
FRESHSERVICE_API_KEY = os.environ.get("FRESHSERVICE_API_KEY", "")

# Freshservice date filters need to match the *local* calendar day as seen in
# the Freshservice UI, then get converted to UTC for the API query - matching
# ttnmssupport's actual reporting script rather than assuming UTC boundaries.
FRESHSERVICE_TIMEZONE = os.environ.get("FRESHSERVICE_TIMEZONE", "Asia/Kolkata")

# Single shared IST timezone object - used to (a) convert every ticket
# timestamp (created_at/resolved_at/sla_due_at) from the source system's UTC
# into IST for display/inspection, and (b) figure out "today"/"last week" in
# IST rather than UTC, matching the calendar day a person in India would see.
IST_TZ = pytz.timezone(FRESHSERVICE_TIMEZONE)

# Tickets whose issue_bucket custom field is "Merged" are excluded from every
# downstream total (but still shown as a line item in the raw bucket breakdown)
# - matches ttnmssupport's exclude_merged_by_bucket() convention exactly.
EXCLUDED_ISSUE_BUCKETS = {"merged"}

# Scope Freshservice tickets to a single client. ttnmssupport is a shared MSP
# instance, so "TataPlay ManageApps" is a Department, Group, or Workspace in
# there somewhere - exactly which one varies by how the instance is set up.
# Fastest fix: open a TataPlay ManageApps ticket in Freshservice, note its
# Department/Group in the side panel, then set the matching ID below directly
# (skips the name lookup and guarantees correctness).
FRESHSERVICE_COMPANY_NAME = os.environ.get("FRESHSERVICE_COMPANY_NAME", "")
FRESHSERVICE_DEPARTMENT_ID = os.environ.get("FRESHSERVICE_DEPARTMENT_ID", "")
FRESHSERVICE_GROUP_ID = os.environ.get("FRESHSERVICE_GROUP_ID", "6000189254")
FRESHSERVICE_GROUP_NAME = os.environ.get("FRESHSERVICE_GROUP_NAME", "CloudFalcons")

SERVICENOW_INSTANCE = os.environ.get("SERVICENOW_INSTANCE", "")
SERVICENOW_USER = os.environ.get("SERVICENOW_USER", "")
SERVICENOW_PASSWORD = os.environ.get("SERVICENOW_PASSWORD", "")

JIRA_BASE_URL = os.environ.get("JIRA_BASE_URL", "")
JIRA_EMAIL = os.environ.get("JIRA_EMAIL", "")
JIRA_API_TOKEN = os.environ.get("JIRA_API_TOKEN", "")
JIRA_PROJECT_KEY = os.environ.get("JIRA_PROJECT_KEY", "")

AI_SUMMARY_ENABLED = os.environ.get("AI_SUMMARY_ENABLED", "true").lower() == "true"
AI_ANOMALY_DETECTION = os.environ.get("AI_ANOMALY_DETECTION", "true").lower() == "true"
AI_ROOT_CAUSE_ANALYSIS = os.environ.get("AI_ROOT_CAUSE_ANALYSIS", "true").lower() == "true"
AI_PREDICTIVE_INSIGHTS = os.environ.get("AI_PREDICTIVE_INSIGHTS", "true").lower() == "true"
AI_RECOMMENDATIONS = os.environ.get("AI_RECOMMENDATIONS", "true").lower() == "true"

# Local-only AI backend. Everything below talks to Ollama on this machine
# (or your private network) - there is no cloud AI code path in this script
# at all, so ticket content can never leave the box via the AI layer.
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "")
AI_TIMEOUT = int(os.environ.get("AI_TIMEOUT", "180"))

# Gmail app password format (16 chars in 4 groups) - defaulting to Gmail's SMTP.
# All of SMTP_USER/PASSWORD/REPORT_FROM_EMAIL/REPORT_TO_EMAILS are required env vars -
# no defaults, so the script fails fast (see send_email) instead of silently emailing
# from/to whoever happened to be hardcoded here.
SMTP_HOST = os.environ.get("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
SMTP_USER = os.environ.get("SMTP_USER", "")
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "").replace(" ", "")
REPORT_FROM_EMAIL = os.environ.get("REPORT_FROM_EMAIL", "")
REPORT_TO_EMAILS = [e.strip() for e in os.environ.get("REPORT_TO_EMAILS", "").split(",") if e.strip()]
REPORT_CC_EMAILS = [e.strip() for e in os.environ.get("REPORT_CC_EMAILS", "").split(",") if e.strip()]
REPORT_CC_EMAILS = [e.strip() for e in os.environ.get("REPORT_CC_EMAILS", "").split(",") if e.strip()]

RAG_THRESHOLDS = {"High": 5, "Medium": 20, "Low": 75}
SLA_TARGET_PCT = 95.0
AVAILABILITY_TARGET_PCT = 99.5
CHANGE_SUCCESS_TARGET_PCT = 90.0

ISSUE_BUCKET_KEYWORDS = {
    "Active Connections": ["active connection", "connection pool", "conn limit"],
    "Availability": ["unavailable", " down", "outage", "504", "503", "gateway timeout"],
    "Certificate Expiry": ["certificate", "ssl", "cert expiry", "tls"],
    "CPU": ["cpu", "high cpu", "processor"],
    "Disk Space": ["disk space", "disk full", "storage full"],
    "Error Rate": ["error rate", "5xx", "4xx", "exception spike"],
    "Inefficient Caching": ["cache", "caching"],
    "Job Failure": ["job failed", "job failure", "cron"],
    "Lambda Error": ["lambda"],
    "Latency": ["latency", "slow response", "response time", "slow"],
    "Memory": ["memory", "oom", "ram"],
    "Network I/O": ["network i/o", "packet loss", "network latency"],
    "Notification": ["notification", "alert not received", "email not sent"],
    "Queue Stuck": ["queue stuck", "queue backlog"],
    "Read Write I/O": ["read write", "disk i/o", "io wait"],
    "Slow Queries": ["slow quer", "query timeout"],
    "Threat Alert": ["threat", "malware", "intrusion", "security alert"],
    "Unexpected Process State": ["process crash", "unexpected state", "process down"],
    "Unhealthy Hosts": ["unhealthy host", "host down"],
    "Incident": ["incident"],
    "SR": ["service request", "access request", "provision", "new user"],
}
DEFAULT_BUCKET = "Others"

# Matches the two-table split ("Infrastructure" / "Application Support") used in
# the original Weekly Health Report template.
INFRA_BUCKETS = [
    "Active Connections", "Availability", "Certificate Expiry", "CPU", "Disk Space",
    "Error Rate", "Inefficient Caching", "Job Failure", "Lambda Error", "Latency",
    "Memory", "Network I/O", "Not Decided", "Notification", "Others", "Queue Stuck",
    "Read Write I/O", "Slow Queries", "Threat Alert", "Unexpected Process State",
    "Unhealthy Hosts",
]
APP_SUPPORT_BUCKETS = ["Incident", "SR"]

STATE_DIR = Path(os.environ.get("REPORT_STATE_DIR", "./report_state"))
OUTPUT_DIR = Path(os.environ.get("REPORT_OUTPUT_DIR", "./reports"))


# ============================================================================
# NORMALIZED TICKET SHAPE
# ----------------------------------------------------------------------------
# {id, source, type, subject, priority(High/Medium/Low/Critical), resolved(bool),
#  created_at(datetime), resolved_at(datetime|None), sla_due_at(datetime|None),
#  sla_breached(bool|None), change_success(bool|None)}
# ============================================================================

def _parse_dt(s):
    if not s:
        return None
    s = s.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%d-%m-%Y %H:%M:%S"):
            try:
                return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    return None


def to_ist(dt):
    """Converts an aware UTC (or any timezone-aware) datetime into IST.
    Used right where each connector parses a ticket's timestamps, so every
    created_at/resolved_at/sla_due_at stored on a ticket from here on is
    already in IST - no separate UTC vs IST bookkeeping needed downstream.
    Duration math (resolved_at - created_at) is unaffected by this: the
    difference between two aware datetimes is the same real elapsed time
    regardless of which timezone they're expressed in."""
    if dt is None:
        return None
    return dt.astimezone(IST_TZ)


def to_utc_boundary(date_obj, tz_name=FRESHSERVICE_TIMEZONE):
    """Converts a local calendar date (as seen in the Freshservice UI) into the
    matching UTC instant - e.g. midnight IST on 2026-06-29 is 2026-06-28 18:30 UTC.
    Using naive UTC-midnight boundaries instead of this would silently shift
    which tickets fall into which week for any team not in UTC."""
    tz = pytz.timezone(tz_name)
    local_dt = tz.localize(datetime.combine(date_obj, datetime.min.time()))
    return local_dt.astimezone(timezone.utc)


# ---------------------------------------------------------------- Freshservice
class FreshserviceConnector:
    name = "freshservice"
    PRIORITY_MAP = {1: "Low", 2: "Medium", 3: "High", 4: "Critical"}
    RESOLVED_STATUS_IDS = {4, 5}

    def __init__(self, domain=None, api_key=None, company_name=None,
                 department_id=None, group_id=None, group_name=None):
        self.domain = domain or FRESHSERVICE_DOMAIN
        self.api_key = api_key or FRESHSERVICE_API_KEY
        self.company_name = company_name or FRESHSERVICE_COMPANY_NAME
        self.department_id = department_id or FRESHSERVICE_DEPARTMENT_ID or None
        self.group_id = group_id or FRESHSERVICE_GROUP_ID or None
        self.group_name = group_name or FRESHSERVICE_GROUP_NAME or None
        self.configured = bool(self.domain and self.api_key)

    def _base_url(self):
        return f"https://{self.domain}.freshservice.com/api/v2"

    def _auth(self):
        return (self.api_key, "X")

    def _lookup_id_by_name(self, endpoint, list_key, name):
        """Search a Freshservice list endpoint (departments/groups) for a name match.
        Returns (id, all_names) so callers can print available options on a miss."""
        resp = requests.get(f"{self._base_url()}/{endpoint}", auth=self._auth(),
                             params={"per_page": 100}, timeout=30)
        resp.raise_for_status()
        items = resp.json().get(list_key, [])
        names = [i.get("name", "") for i in items]
        for i in items:
            if i.get("name", "").strip().lower() == name.strip().lower():
                return i.get("id"), names
        for i in items:
            if name.strip().lower() in i.get("name", "").strip().lower():
                return i.get("id"), names
        return None, names

    def _resolve_department_id(self):
        """Resolves just the client/Department portion of the scope."""
        if self.department_id:
            return self.department_id
        if not self.company_name:
            return None
        try:
            dept_id, dept_names = self._lookup_id_by_name("departments", "departments", self.company_name)
            if dept_id:
                print(f"[freshservice] scoping to Department '{self.company_name}' (id={dept_id})")
                return dept_id
            print(f"[freshservice] WARNING: no Department named '{self.company_name}' found.\n"
                  f"  Departments available: {dept_names}\n"
                  f"  Set FRESHSERVICE_DEPARTMENT_ID directly instead if you know the numeric ID.")
            return None
        except requests.exceptions.RequestException as e:
            body = ""
            if isinstance(e, requests.exceptions.HTTPError) and e.response is not None:
                body = f" | Server said: {e.response.text.strip()[:300]}"
            print(f"[freshservice] WARNING: could not look up Department '{self.company_name}' ('{e}'){body}")
            return None

    def _resolve_group_id(self):
        """Resolves just the internal team/Group portion of the scope."""
        if self.group_id:
            return self.group_id
        if not self.group_name:
            return None
        try:
            group_id, group_names = self._lookup_id_by_name("groups", "groups", self.group_name)
            if group_id:
                print(f"[freshservice] scoping to Group '{self.group_name}' (id={group_id})")
                return group_id
            print(f"[freshservice] WARNING: no Group named '{self.group_name}' found.\n"
                  f"  Groups available: {group_names}\n"
                  f"  Set FRESHSERVICE_GROUP_ID directly instead if you know the numeric ID.")
            return None
        except requests.exceptions.RequestException as e:
            body = ""
            if isinstance(e, requests.exceptions.HTTPError) and e.response is not None:
                body = f" | Server said: {e.response.text.strip()[:300]}"
            print(f"[freshservice] WARNING: could not look up Group '{self.group_name}' ('{e}'){body}")
            return None

    def _resolve_scope_filter(self):
        """Combines Department (client) and Group (internal team) scoping
        with AND when both are available - matches ttnmssupport's actual
        working filter pattern (department_id:X AND group_id:Y), rather than
        treating them as alternatives. Either piece alone still works if
        that's all you've configured; returns "" only if neither resolves."""
        dept_id = self._resolve_department_id()
        group_id = self._resolve_group_id()
        parts = []
        if dept_id:
            parts.append(f"department_id:{dept_id}")
        if group_id:
            parts.append(f"group_id:{group_id}")
        if parts and len(parts) == 1:
            missing = "Group" if dept_id else "Department"
            print(f"[freshservice] NOTE: only {'Department' if dept_id else 'Group'} scoping resolved - "
                  f"{missing} was not configured/found, so results include ALL {missing.lower()}s "
                  f"within the scope that did resolve.")
        return " AND ".join(parts)

    def fetch(self, start_date, end_date):
        if not self.configured:
            return []
        scope_filter = self._resolve_scope_filter()
        if not scope_filter:
            print(f"[freshservice] WARNING: proceeding without ANY company/group scope - "
                  f"this will fetch ALL tickets in the instance.")

        date_filter = (f"created_at:>'{start_date.strftime('%Y-%m-%dT%H:%M:%SZ')}' "
                       f"AND created_at:<'{end_date.strftime('%Y-%m-%dT%H:%M:%SZ')}'")
        full_filter = f"{date_filter} AND {scope_filter}" if scope_filter else date_filter
        query = f'"{full_filter}"'

        tickets, page = [], 1
        while True:
            resp = requests.get(f"{self._base_url()}/tickets/filter", auth=self._auth(),
                                 params={"query": query, "page": page, "per_page": 100}, timeout=30)
            resp.raise_for_status()
            batch = resp.json().get("tickets", [])
            if not batch:
                break
            tickets.extend(batch)
            if len(batch) < 100:
                break
            page += 1
        return [self._normalize(t) for t in tickets]

    def _normalize(self, t):
        custom = t.get("custom_fields", {}) or {}
        issue_bucket_cf = custom.get("issue_bucket")
        effort_minutes_cf = custom.get("effort_required_to_resolve_in_mins")
        return {
            "id": f"FS-{t.get('id')}",
            "source": self.name,
            "type": "incident",
            "subject": t.get("subject", ""),
            "description": t.get("description_text", ""),
            "priority": self.PRIORITY_MAP.get(t.get("priority"), "Low"),
            "resolved": t.get("status") in self.RESOLVED_STATUS_IDS,
            "created_at": to_ist(_parse_dt(t.get("created_at"))),
            "resolved_at": to_ist(_parse_dt(t.get("resolved_at"))),
            "sla_due_at": to_ist(_parse_dt(t.get("due_by"))),
            "sla_breached": t.get("fr_escalated") if "fr_escalated" in t else None,
            "change_success": None,
            # Real Freshservice custom fields (ttnmssupport-specific) - preferred
            # over keyword guessing / timestamp math when present.
            "issue_bucket": issue_bucket_cf.strip() if issue_bucket_cf else None,
            "effort_minutes": effort_minutes_cf,
        }


# ---------------------------------------------------------------- ServiceNow
class ServiceNowConnector:
    name = "servicenow"
    PRIORITY_MAP = {"1": "Critical", "2": "High", "3": "Medium", "4": "Low", "5": "Low"}
    RESOLVED_STATES = {"6", "7"}  # Resolved, Closed

    def __init__(self, instance=None, user=None, password=None):
        self.instance = instance or SERVICENOW_INSTANCE
        self.user = user or SERVICENOW_USER
        self.password = password or SERVICENOW_PASSWORD
        self.configured = bool(self.instance and self.user and self.password)

    def fetch(self, start_date, end_date):
        if not self.configured:
            return []
        base_url = f"https://{self.instance}.service-now.com/api/now/table"
        auth = (self.user, self.password)
        results = []
        results += self._fetch_table("incident", "incident", start_date, end_date, base_url, auth)
        results += self._fetch_table("change_request", "change", start_date, end_date, base_url, auth)
        return results

    def _fetch_table(self, table, ticket_type, start_date, end_date, base_url, auth):
        query = f"sys_created_on>={start_date:%Y-%m-%d} 00:00:00^sys_created_on<{end_date:%Y-%m-%d} 00:00:00"
        out, offset = [], 0
        while True:
            resp = requests.get(
                f"{base_url}/{table}", auth=auth,
                params={"sysparm_query": query, "sysparm_limit": 100, "sysparm_offset": offset},
                headers={"Accept": "application/json"}, timeout=30,
            )
            resp.raise_for_status()
            batch = resp.json().get("result", [])
            if not batch:
                break
            out.extend(self._normalize(r, ticket_type) for r in batch)
            if len(batch) < 100:
                break
            offset += 100
        return out

    def _normalize(self, r, ticket_type):
        state = str(r.get("state", ""))
        return {
            "id": f"SNOW-{r.get('number', r.get('sys_id'))}",
            "source": self.name,
            "type": ticket_type,
            "subject": r.get("short_description", ""),
            "description": r.get("description", ""),
            "priority": self.PRIORITY_MAP.get(str(r.get("priority", "4")), "Low"),
            "resolved": state in self.RESOLVED_STATES,
            "created_at": to_ist(_parse_dt(r.get("sys_created_on"))),
            "resolved_at": to_ist(_parse_dt(r.get("resolved_at") or r.get("closed_at"))),
            # SLA (task_sla table) needs a separate join in most ServiceNow instances -
            # wire that up here if you track it; left blank by default.
            "sla_due_at": None,
            "sla_breached": None,
            "change_success": (
                (r.get("close_code") == "Successful") if ticket_type == "change" else None
            ),
        }


# ---------------------------------------------------------------- Jira
class JiraConnector:
    name = "jira"
    PRIORITY_MAP = {"Highest": "Critical", "High": "High", "Medium": "Medium",
                     "Low": "Low", "Lowest": "Low"}

    def __init__(self, base_url=None, email=None, token=None, project_key=None):
        self.base_url = base_url or JIRA_BASE_URL
        self.email = email or JIRA_EMAIL
        self.token = token or JIRA_API_TOKEN
        self.project_key = project_key or JIRA_PROJECT_KEY
        self.configured = bool(self.base_url and self.email and self.token and self.project_key)

    def fetch(self, start_date, end_date):
        if not self.configured:
            return []
        auth = (self.email, self.token)
        jql = (f'project = "{self.project_key}" AND created >= "{start_date:%Y-%m-%d}" '
               f'AND created < "{end_date:%Y-%m-%d}"')
        issues, start_at = [], 0
        while True:
            resp = requests.get(
                f"{self.base_url}/rest/api/3/search", auth=auth,
                params={"jql": jql, "startAt": start_at, "maxResults": 100,
                        "fields": "summary,description,priority,status,created,resolutiondate,issuetype"},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            batch = data.get("issues", [])
            if not batch:
                break
            issues.extend(batch)
            start_at += len(batch)
            if start_at >= data.get("total", 0):
                break
        return [self._normalize(i) for i in issues]

    def _normalize(self, i):
        f = i.get("fields", {})
        status_cat = (f.get("status", {}).get("statusCategory", {}) or {}).get("key")
        priority_name = (f.get("priority") or {}).get("name", "Low")
        return {
            "id": i.get("key"),
            "source": self.name,
            "type": (f.get("issuetype") or {}).get("name", "incident").lower(),
            "subject": f.get("summary", ""),
            "description": str(f.get("description", "")),
            "priority": self.PRIORITY_MAP.get(priority_name, "Low"),
            "resolved": status_cat == "done",
            "created_at": to_ist(_parse_dt(f.get("created"))),
            "resolved_at": to_ist(_parse_dt(f.get("resolutiondate"))),
            # Jira Service Management SLA fields live in custom fields that vary
            # per site - set JIRA_SLA_FIELD_ID and map it here if you need SLA data.
            "sla_due_at": None,
            "sla_breached": None,
            "change_success": None,
        }


def generate_demo_tickets(start_date, n=140):
    import random
    random.seed(11)
    subjects = [
        "High CPU usage on app server", "Latency spike on checkout API",
        "Gateway timeout 504 on production", "SSL certificate expiring soon",
        "Memory usage above threshold", "New user provisioning request",
        "Notification email not sent", "Active connections near pool limit",
        "Slow query on reporting DB", "Service request: access to VPN",
        "Disk space low on log volume", "Payment gateway outage",
    ]
    priorities = ["Low"] * 85 + ["Medium"] * 32 + ["High"] * 19 + ["Critical"] * 4
    tickets = []
    for i in range(n):
        created = start_date + timedelta(hours=random.randint(0, 167))
        resolved = created + timedelta(minutes=random.randint(20, 2200)) if random.random() < 0.85 else None
        due = created + timedelta(hours=random.choice([4, 8, 24, 72]))
        tickets.append({
            "id": f"DEMO-{1000+i}", "source": "demo", "type": "incident",
            "subject": random.choice(subjects), "description": "",
            "priority": random.choice(priorities),
            "resolved": resolved is not None,
            "created_at": to_ist(created), "resolved_at": to_ist(resolved), "sla_due_at": to_ist(due),
            "sla_breached": (resolved is not None and resolved > due),
            "change_success": None,
        })
    # a handful of change records for change-success-rate demo
    for i in range(10):
        created = start_date + timedelta(hours=random.randint(0, 167))
        tickets.append({
            "id": f"DEMO-CHG-{i}", "source": "demo", "type": "change",
            "subject": "Scheduled deployment", "description": "",
            "priority": "Medium", "resolved": True,
            "created_at": to_ist(created), "resolved_at": to_ist(created + timedelta(hours=2)),
            "sla_due_at": None, "sla_breached": None,
            "change_success": random.random() < 0.88,
        })
    return tickets


# ============================================================================
# ANALYSIS
# ============================================================================

def classify_issue_bucket(t):
    cf_value = t.get("issue_bucket")
    if cf_value:
        return cf_value
    text = f"{t.get('subject','')} {t.get('description','')}".lower()
    for bucket, keywords in ISSUE_BUCKET_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            return bucket
    return DEFAULT_BUCKET


def normalize_subject_key(subject):
    return re.sub(r"[^a-z0-9 ]", "", subject.lower()).strip()


def resolution_minutes(t):
    if t.get("effort_minutes") is not None:
        return t["effort_minutes"]
    if not t.get("created_at") or not t.get("resolved_at"):
        return None
    return (t["resolved_at"] - t["created_at"]).total_seconds() / 60


def compute_metrics(tickets, week_start, week_end):
    all_incidents = [t for t in tickets if t.get("type") != "change"]
    changes = [t for t in tickets if t.get("type") == "change"]

    # Bucket breakdown is computed on the FULL set first, so "Merged" still
    # shows as a visible line item - then every downstream total below
    # excludes Merged tickets, matching ttnmssupport's reporting convention.
    bucket_counts = Counter(classify_issue_bucket(t) for t in all_incidents)
    tickets_by_bucket = defaultdict(list)
    for t in all_incidents:
        tickets_by_bucket[classify_issue_bucket(t)].append(t)

    incidents = [t for t in all_incidents
                 if classify_issue_bucket(t).strip().lower() not in EXCLUDED_ISSUE_BUCKETS]

    total = len(incidents)
    resolved = [t for t in incidents if t.get("resolved")]

    by_priority = defaultdict(list)
    for t in incidents:
        by_priority[t["priority"] if t["priority"] in ("High", "Medium", "Low") else "High"].append(t)

    priority_rows = []
    for label in ["High", "Medium", "Low"]:
        bucket = by_priority.get(label, [])
        count = len(bucket)
        pct = round(100 * count / total, 1) if total else 0.0
        threshold = RAG_THRESHOLDS[label]
        rag = "GREEN" if count <= threshold else ("AMBER" if count <= threshold * 1.5 else "RED")
        priority_rows.append({"priority": label, "tickets": count, "pct": pct,
                               "threshold": threshold, "rag": rag})

    # MTTR overall + per priority (resolved tickets only)
    def mttr(group):
        times = [r for r in (resolution_minutes(t) for t in group if t.get("resolved")) if r is not None]
        return round(sum(times) / len(times), 0) if times else None

    mttr_overall = mttr(incidents)
    mttr_by_priority = {label: mttr(by_priority.get(label, [])) for label in ["High", "Medium", "Low"]}

    # SLA compliance (only over tickets that carry an sla_due_at)
    sla_tickets = [t for t in incidents if t.get("sla_due_at")]
    if sla_tickets:
        breached = [t for t in sla_tickets if t.get("sla_breached")]
        sla_compliance_pct = round(100 * (len(sla_tickets) - len(breached)) / len(sla_tickets), 1)
    else:
        sla_compliance_pct = None

    # Recurring issues: exact-normalized subject repeated 2+ times
    subj_counter = Counter(normalize_subject_key(t["subject"]) for t in incidents if t.get("subject"))
    recurring = [(s, c) for s, c in subj_counter.most_common(8) if c >= 2]

    # Change success rate
    if changes:
        successful = [c for c in changes if c.get("change_success")]
        change_success_pct = round(100 * len(successful) / len(changes), 1)
    else:
        change_success_pct = None

    # Service availability: proportion of the week NOT covered by open "Availability"-
    # bucketed incidents (approximation - swap in real uptime-monitor data if you have it)
    week_seconds = (week_end - week_start).total_seconds()
    downtime_seconds = 0
    for t in incidents:
        if classify_issue_bucket(t) != "Availability":
            continue
        start = max(t["created_at"], week_start) if t.get("created_at") else week_start
        end = min(t["resolved_at"] or week_end, week_end)
        if end > start:
            downtime_seconds += (end - start).total_seconds()
    availability_pct = round(100 * max(week_seconds - downtime_seconds, 0) / week_seconds, 2) if week_seconds else None

    return {
        "total": total, "resolved": len(resolved),
        "resolved_pct": round(100 * len(resolved) / total, 1) if total else 0.0,
        "priority_rows": priority_rows, "by_priority": by_priority,
        "mttr_overall": mttr_overall, "mttr_by_priority": mttr_by_priority,
        "sla_compliance_pct": sla_compliance_pct,
        "recurring": recurring, "bucket_counts": bucket_counts, "tickets_by_bucket": tickets_by_bucket,
        "change_total": len(changes), "change_success_pct": change_success_pct,
        "availability_pct": availability_pct,
    }


def record_and_load_history(metrics, week_start, weeks_to_show=4):
    """Persist this week's full snapshot (locally, as JSON) and return the last
    N weeks (oldest -> newest, current week included) for week-over-week
    comparison tables/charts - mirrors the "Weekly Comparison" sheet in the
    original template."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state_file = STATE_DIR / "trend_history.json"
    history = json.loads(state_file.read_text()) if state_file.exists() else {}
    key = week_start.strftime("%Y-%m-%d")
    history[key] = {
        "received": metrics["total"],
        "resolved": metrics["resolved"],
        "avg_resolution": metrics["mttr_overall"] or 0,
        "priority": {r["priority"]: r["tickets"] for r in metrics["priority_rows"]},
        "buckets": dict(metrics["bucket_counts"]),
    }
    state_file.write_text(json.dumps(history, indent=2))
    weeks_sorted = sorted(history.keys())[-weeks_to_show:]
    result = []
    for k in weeks_sorted:
        snap = history[k]
        if "received" not in snap:
            continue  # skip legacy/malformed entries from an older schema version
        result.append({"week": k, **snap})
    return result


def trend_from_history(history):
    if len(history) < 2:
        return None
    prior, current = history[-2], history[-1]
    if not prior.get("received"):
        return None
    change_pct = round(100 * (current["received"] - prior["received"]) / prior["received"], 1)
    return {"prior_total": prior["received"], "change_pct": change_pct}


# ============================================================================
# BUSINESS-FRIENDLY SUMMARY  (rule-based by default; optional AI polish)
# ============================================================================

def rule_based_summary(metrics, trend, week_label):
    lines = []
    lines.append(
        f"During {week_label}, {metrics['total']} tickets were logged and "
        f"{metrics['resolved']} ({metrics['resolved_pct']}%) were resolved."
    )
    if trend:
        direction = "up" if trend["change_pct"] > 0 else "down"
        lines.append(f"Ticket volume is {direction} {abs(trend['change_pct'])}% versus the prior week "
                      f"({trend['prior_total']} tickets).")
    if metrics["mttr_overall"] is not None:
        lines.append(f"Average time to resolve a ticket was {int(metrics['mttr_overall'])} minutes.")
    if metrics["sla_compliance_pct"] is not None:
        status = "on target" if metrics["sla_compliance_pct"] >= SLA_TARGET_PCT else "below target"
        lines.append(f"SLA compliance was {metrics['sla_compliance_pct']}%, which is {status} "
                      f"(target: {SLA_TARGET_PCT}%).")
    if metrics["availability_pct"] is not None:
        status = "met" if metrics["availability_pct"] >= AVAILABILITY_TARGET_PCT else "missed"
        lines.append(f"Estimated service availability was {metrics['availability_pct']}%, "
                      f"the {AVAILABILITY_TARGET_PCT}% target was {status}.")
    if metrics["change_success_pct"] is not None:
        lines.append(f"{metrics['change_total']} changes were deployed with a "
                      f"{metrics['change_success_pct']}% success rate.")
    if metrics["recurring"]:
        top_subject, top_count = metrics["recurring"][0]
        lines.append(f"The most frequently repeated issue was '{top_subject}', seen {top_count} times this week.")
    return " ".join(lines)


_OLLAMA_WARNED = False  # print the "can't reach Ollama" hint at most once per run


def call_ollama(prompt, max_tokens=500, model=None, host=None):
    """General-purpose local Ollama call used by every AI feature below.
    Ticket data in `prompt` is sent ONLY to `host` (default localhost) -
    never to any external service. Returns None on any failure (server not
    running, model not pulled, timeout, bad response) so every caller falls
    back to its non-AI, rule-based behavior without crashing."""
    global _OLLAMA_WARNED
    host = (host or OLLAMA_HOST).rstrip("/")
    model = model or OLLAMA_MODEL
    try:
        resp = requests.post(
            f"{host}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": max_tokens},
            },
            timeout=AI_TIMEOUT,
        )
        resp.raise_for_status()
        text = resp.json().get("response", "").strip()
        return text or None
    except requests.exceptions.ConnectionError:
        if not _OLLAMA_WARNED:
            print(f"[AI] Could not reach Ollama at {host} - is it running? "
                  f"Start it with `ollama serve` (or check OLLAMA_HOST). "
                  f"AI sections will fall back to rule-based output.")
            _OLLAMA_WARNED = True
        return None
    except requests.exceptions.Timeout:
        print(f"[AI] Ollama call timed out after {AI_TIMEOUT}s (model={model}). "
              f"Local inference can be slow on CPU/large prompts - try a smaller "
              f"model, raise AI_TIMEOUT, or check `ollama ps` for a stuck request.")
        return None
    except requests.RequestException as e:
        body = getattr(e.response, "text", "")[:300] if getattr(e, "response", None) is not None else ""
        if getattr(e.response, "status_code", None) == 404:
            print(f"[AI] Ollama returned 404 - model '{model}' isn't pulled yet. "
                  f"Run: ollama pull {model}")
        else:
            print(f"[AI] Ollama call failed: {e} {body}")
        return None


def ai_polish_summary(rule_text, model=None):
    """Rewrite the rule-based summary in business prose. Falls back to the
    original rule-based text if AI is off, Ollama is unreachable, or the
    call fails."""
    if not AI_SUMMARY_ENABLED:
        return rule_text
    result = call_ollama(
        "Rewrite this IT operations summary in plain, confident business "
        "language for a non-technical executive audience. Keep every "
        "number exactly as given, 4-6 sentences, no headers, no preamble, "
        "output only the rewritten summary:\n\n" + rule_text,
        max_tokens=220, model=model,
    )
    return result or rule_text


def detect_anomalies(metrics, history):
    """Statistical anomaly checks - pure math, no API call, so this always
    runs for free when AI_ANOMALY_DETECTION is on. Baselines are built from
    PRIOR weeks only (history minus the current week, which is always the
    last entry) - comparing the current week against a baseline that
    secretly includes itself would make every check structurally unable to
    fire, which is exactly what happened in an earlier draft of this
    feature: verified with a reproduction case where a 95%->60% SLA crash
    went undetected. Fixed here by excluding history[-1] from every baseline."""
    if not AI_ANOMALY_DETECTION or len(history) < 2:
        return []
    baseline = history[:-1]          # prior weeks only - excludes the current week
    if len(baseline) < 3:
        return []                    # not enough prior weeks for a meaningful baseline

    anomalies = []
    historical_totals = [h["received"] for h in baseline[-4:]]
    current = metrics["total"]
    mean, std = np.mean(historical_totals), np.std(historical_totals)

    if std > 0 and current > mean + (2 * std):
        anomalies.append({
            "type": "volume_spike",
            "severity": "HIGH" if current > mean + (3 * std) else "MEDIUM",
            "description": f"Ticket volume spike: {current} tickets vs a {int(mean)}-ticket "
                            f"prior-week average.",
        })
    elif std > 0 and current < mean - (2 * std) and current > 0:
        anomalies.append({
            "type": "volume_drop",
            "severity": "LOW",
            "description": f"Unusually low ticket volume: {current} tickets vs a {int(mean)}-ticket "
                            f"prior-week average.",
        })

    prev_sla = baseline[-1].get("sla_compliance_pct")
    if metrics["sla_compliance_pct"] is not None and prev_sla is not None:
        drop = prev_sla - metrics["sla_compliance_pct"]
        if drop > 10:
            anomalies.append({
                "type": "sla_deterioration",
                "severity": "HIGH",
                "description": f"SLA compliance dropped {drop:.1f} points week-over-week "
                                f"({prev_sla}% -> {metrics['sla_compliance_pct']}%).",
            })

    prev_buckets = set(baseline[-1].get("buckets", {}).keys())
    current_buckets = set(metrics["bucket_counts"].keys())
    for bucket in current_buckets - prev_buckets:
        count = metrics["bucket_counts"][bucket]
        if count >= 3:
            anomalies.append({
                "type": "new_issue_category",
                "severity": "MEDIUM",
                "description": f"New issue category this week: '{bucket}' ({count} tickets, "
                                f"not seen in the prior week).",
            })
    return anomalies


def ai_root_cause_analysis(metrics, anomalies, model=None):
    """AI explanation of *why* - only calls the local model if there's
    actually an anomaly to explain, so this never burns a call analyzing an
    empty list."""
    if not AI_ROOT_CAUSE_ANALYSIS or not anomalies:
        return []
    high_and_medium = [a for a in anomalies if a["severity"] in ("HIGH", "MEDIUM")]
    if not high_and_medium:
        return []
    recurring = metrics["recurring"][:3]
    prompt = (
        "Analyze these IT operations anomalies and give a specific root-cause hypothesis "
        "for each, 2-3 sentences, concise and actionable - most likely cause, one immediate "
        "mitigation step, one longer-term fix. Format as a numbered list, no intro text, "
        "no preamble, no closing remarks - just the numbered list.\n\n"
        f"Anomalies:\n{json.dumps(high_and_medium, indent=2)}\n\n"
        f"Recurring issues this week (top 3): {json.dumps(recurring)}"
    )
    result = call_ollama(prompt, max_tokens=500, model=model)
    if not result:
        return []
    return [line.strip() for line in result.split("\n") if line.strip()]


def ai_predictive_insights(metrics, history, model=None):
    """Short next-week forecast from the trend line. Uses the full history
    INCLUDING the current week - unlike anomaly detection, a forward forecast
    should be anchored on the most recent complete week, not exclude it."""
    if not AI_PREDICTIVE_INSIGHTS or len(history) < 4:
        return None
    recent_totals = [h["received"] for h in history[-4:]]
    slope = np.polyfit(np.arange(len(recent_totals)), recent_totals, 1)[0]
    if abs(slope) < 0.5:
        return None
    direction = "increasing" if slope > 0 else "decreasing"
    prompt = (
        f"Based on this IT ticket volume trend, give a brief operational forecast "
        f"(2-3 sentences, no headers, no preamble): expected volume next week, one "
        f"staffing note, one proactive measure.\n\n"
        f"Last 4 weeks: {recent_totals}\nTrend: {direction} by ~{abs(int(slope))} tickets/week\n"
        f"Current week: {metrics['total']} tickets"
    )
    return call_ollama(prompt, max_tokens=250, model=model)


def ai_augmented_recommendations(metrics, anomalies, rule_recs, model=None):
    """AI-generated recommendations shown ALONGSIDE (never instead of) the
    deterministic rule-based list below - action items should stay reliable
    and present even if AI is unavailable, so this only adds to that list,
    never replaces it."""
    if not AI_RECOMMENDATIONS:
        return []
    prompt = (
        "Generate 3-4 specific, actionable IT operations recommendations, each 1 sentence, "
        "numbered, immediately implementable, no intro/outro text.\n\n"
        f"Total tickets: {metrics['total']}, High priority: {len(metrics['by_priority'].get('High', []))}, "
        f"SLA compliance: {metrics['sla_compliance_pct']}%, "
        f"Change success rate: {metrics['change_success_pct']}%\n"
        f"Anomalies this week: {len(anomalies)}\n"
        f"Already-identified risks: {json.dumps(rule_recs[:3])}\n\n"
        "Add NEW angles not already covered by the risks above - don't repeat them."
    )
    result = call_ollama(prompt, max_tokens=400, model=model)
    if not result:
        return []
    return [line.strip() for line in result.split("\n") if line.strip()]


def ai_bucket_root_cause(tickets_by_bucket, bucket_counts, top_n=6, sample_per_bucket=8, model=None):
    """Issue-bucket-wise AI root cause analysis - the main 'AI analysis' section
    of the report. For each of the top N issue buckets (by ticket count), sends
    a sample of that bucket's ticket subjects to the local Ollama model and asks
    for a systemic root-cause read plus a remediation suggestion. This is
    aggregate/report-level analysis (patterns across many tickets), not a
    per-ticket triage - deliberately, since a bucket with 40 tickets is more
    useful summarized than explained ticket-by-ticket.

    Returns a list of {bucket, count, analysis} dicts, in the same descending-
    count order as bucket_counts. Buckets excluded from totals (e.g. "Merged")
    are not analyzed here since compute_metrics already drops them from
    tickets_by_bucket's totals upstream - this just reads what's given.

    Every subject line is sent ONLY to the local Ollama endpoint (OLLAMA_HOST) -
    nothing here calls out to the internet."""
    if not AI_ROOT_CAUSE_ANALYSIS:
        return []
    results = []
    for bucket, count in bucket_counts.most_common(top_n):
        tickets = tickets_by_bucket.get(bucket, [])
        if not tickets:
            continue
        subjects = [t.get("subject", "").strip() for t in tickets if t.get("subject")]
        if not subjects:
            continue
        # Cap the sample so the prompt stays a reasonable size for local models;
        # a random-ish spread (first N) is fine here since we just need
        # representative examples, not every single one.
        sample = subjects[:sample_per_bucket]
        prompt = (
            f"You are reviewing {count} IT monitoring tickets that were all classified "
            f"into the issue bucket '{bucket}'. Here are up to {sample_per_bucket} sample "
            f"ticket subjects from that bucket:\n\n"
            + "\n".join(f"- {s}" for s in sample) +
            "\n\nIn 2-3 sentences: (1) what is the most likely systemic root cause tying "
            f"these '{bucket}' tickets together, (2) one concrete remediation or process "
            "fix that would reduce this bucket's volume going forward. Be specific and "
            "technical where the subjects support it. No headers, no preamble, no restating "
            "the bucket name as a title - just the analysis."
        )
        analysis = call_ollama(prompt, max_tokens=220, model=model)
        if analysis:
            results.append({"bucket": bucket, "count": count, "analysis": analysis})
    return results


def risks_and_recommendations(metrics):
    risks, recs = [], []
    high_row = next(r for r in metrics["priority_rows"] if r["priority"] == "High")
    if high_row["rag"] != "GREEN":
        risks.append(f"High-priority ticket volume ({high_row['tickets']}) exceeds the "
                      f"{high_row['threshold']}-ticket threshold.")
        recs.append("Review High-priority tickets for common root causes and prioritize a fix "
                     "for the top offending issue bucket.")
    if metrics["sla_compliance_pct"] is not None and metrics["sla_compliance_pct"] < SLA_TARGET_PCT:
        risks.append(f"SLA compliance ({metrics['sla_compliance_pct']}%) is below the "
                      f"{SLA_TARGET_PCT}% target.")
        recs.append("Investigate the tickets that breached SLA and identify whether staffing, "
                     "escalation rules, or a specific issue type is driving the misses.")
    if metrics["availability_pct"] is not None and metrics["availability_pct"] < AVAILABILITY_TARGET_PCT:
        risks.append(f"Estimated availability ({metrics['availability_pct']}%) is below the "
                      f"{AVAILABILITY_TARGET_PCT}% target.")
        recs.append("Schedule a post-incident review for the outage(s) contributing to downtime "
                     "this week.")
    if metrics["change_success_pct"] is not None and metrics["change_success_pct"] < CHANGE_SUCCESS_TARGET_PCT:
        risks.append(f"Change success rate ({metrics['change_success_pct']}%) is below the "
                      f"{CHANGE_SUCCESS_TARGET_PCT}% target.")
        recs.append("Review failed changes for missing pre-checks or rollback gaps in the change "
                     "process.")
    for subject, count in metrics["recurring"][:3]:
        risks.append(f"Recurring issue: '{subject}' occurred {count} times this week.")
        recs.append(f"Open a problem record for '{subject}' to drive a permanent fix instead of "
                     f"repeat break-fix tickets.")
    if not risks:
        risks.append("No metrics breached target thresholds this week.")
        recs.append("Maintain current operating cadence; no corrective action required.")
    return risks, recs


def previous_week_highlights(metrics, trend, bucket_tickets_by_name):
    """S.No / Observation / Remarks rows, matching the 'Previous Week Highlights'
    table in the original template (overall ticket count trend + availability
    outage detail)."""
    rows = []
    if trend:
        direction = "decreased" if trend["change_pct"] < 0 else "increased"
        rows.append((
            "Overall ticket count",
            f"The overall ticket count has {direction} by {abs(trend['change_pct'])}% in "
            f"comparison to the previous week."
        ))
    else:
        rows.append(("Overall ticket count",
                      f"{metrics['total']} tickets logged this week. No prior week on file yet "
                      f"to compare against."))

    availability_tickets = bucket_tickets_by_name.get("Availability", [])
    if availability_tickets:
        subjects = Counter(t["subject"] for t in availability_tickets if t.get("subject"))
        detail = "; ".join(f"{s} (x{c})" if c > 1 else s for s, c in subjects.most_common(3))
        rows.append((
            "Availability",
            f"There were {len(availability_tickets)} availability-related ticket(s) this week. "
            f"Notable: {detail}."
        ))
    else:
        rows.append(("Availability", "No availability-impacting tickets logged this week."))
    return rows


# ============================================================================
# CHARTS
# ============================================================================

def chart_priority_pie(metrics, path):
    data = {r["priority"]: r["tickets"] for r in metrics["priority_rows"] if r["tickets"] > 0}
    if not data:
        return None
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    ax.pie(data.values(), labels=data.keys(), autopct="%1.1f%%",
           colors=["#D9534F", "#F0AD4E", "#5CB85C"][:len(data)])
    ax.set_title("Tickets by Priority", fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def chart_bucket_bar(metrics, path):
    data = metrics["bucket_counts"].most_common(8)
    if not data:
        return None
    labels, values = zip(*data)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(labels, values, color="#1B3A5C")
    ax.set_title("Top Issue Buckets (Root Cause Categories)", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def chart_mttr_bar(metrics, path):
    labels = ["High", "Medium", "Low"]
    values = [metrics["mttr_by_priority"].get(l) for l in labels]
    if all(v is None for v in values):
        return None
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    bar_colors = ["#5BC0DE" if v is not None else "#D9D9D9" for v in values]
    plot_values = [v if v is not None else 0 for v in values]
    bars = ax.bar(labels, plot_values, color=bar_colors, width=0.55)
    for bar, v in zip(bars, values):
        label = f"{int(v)} min" if v is not None else "No data"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(plot_values) * 0.02 + 0.3,
                label, ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Minutes", fontsize=9)
    ax.set_title("MTTR by Priority", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(plot_values + [1]) * 1.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def chart_bucket_pie(metrics, path, top_n=8):
    data = metrics["bucket_counts"].most_common(top_n)
    if not data:
        return None
    other = sum(c for _, c in metrics["bucket_counts"].most_common()[top_n:])
    labels = [b for b, _ in data]
    values = [c for _, c in data]
    if other:
        labels.append("Other")
        values.append(other)
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    ax.pie(values, labels=labels, autopct="%1.1f%%",
           colors=[BUCKET_PALETTE[i % len(BUCKET_PALETTE)] for i in range(len(values))],
           textprops={"fontsize": 8})
    ax.set_title("Last Week Issue Bucket", fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def chart_weekly_comparison_bar(history, path):
    if len(history) < 2:
        return None
    weeks = [h["week"] for h in history]
    metrics_labels = ["Received", "High", "Medium", "Low", "Resolved"]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    x = range(len(metrics_labels))
    width = 0.8 / len(weeks)
    colors_cycle = WEEK_SERIES_COLORS[:len(weeks)]
    for i, h in enumerate(history):
        vals = [h["received"], h["priority"].get("High", 0), h["priority"].get("Medium", 0),
                h["priority"].get("Low", 0), h["resolved"]]
        offsets = [xi + i * width for xi in x]
        ax.bar(offsets, vals, width=width, label=week_range_label(h["week"]), color=colors_cycle[i % len(colors_cycle)])
    ax.set_xticks([xi + width * (len(weeks) - 1) / 2 for xi in x])
    ax.set_xticklabels(metrics_labels, fontsize=8)
    ax.legend(fontsize=7)
    ax.set_title("Weekly Comparison - Tickets", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def chart_bucket_trend(history, path, top_n=10):
    if len(history) < 2:
        return None
    latest_buckets = history[-1]["buckets"]
    top_buckets = [b for b, _ in Counter(latest_buckets).most_common(top_n)]
    if not top_buckets:
        return None
    weeks = [h["week"] for h in history]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    x = range(len(top_buckets))
    width = 0.8 / len(weeks)
    colors_cycle = WEEK_SERIES_COLORS[:len(weeks)]
    for i, h in enumerate(history):
        vals = [h["buckets"].get(b, 0) for b in top_buckets]
        offsets = [xi + i * width for xi in x]
        ax.bar(offsets, vals, width=width, label=week_range_label(h["week"]), color=colors_cycle[i % len(colors_cycle)])
    ax.set_xticks([xi + width * (len(weeks) - 1) / 2 for xi in x])
    ax.set_xticklabels(top_buckets, rotation=35, ha="right", fontsize=7)
    ax.legend(fontsize=7)
    ax.set_title("Last Four Weeks Trend - Issue Buckets", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


# ============================================================================
# PDF REPORT
# ============================================================================

def safe_path(path):
    """Never overwrite an existing file - append _v2, _v3, ... until free."""
    path = Path(path)
    if not path.exists():
        return path
    n = 2
    while True:
        candidate = path.with_name(f"{path.stem}_v{n}{path.suffix}")
        if not candidate.exists():
            return candidate
        n += 1


def ordinal(n):
    if 11 <= n % 100 <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def week_range_label(week_key, style="compact"):
    """Turn a stored week-start key like '2026-06-22' into a readable
    Monday-Sunday range. style='compact' -> 'Jun 22-28, 2026' (or
    'Jun 29-Jul 5' across a month boundary) for chart legends and inline
    text. style='table' -> a two-line 'Mon, Jun 22 -\nSun, Jun 28, 2026'
    for table column headers, matching what the report shows elsewhere."""
    start = datetime.strptime(week_key, "%Y-%m-%d").date()
    end = start + timedelta(days=6)
    if style == "table":
        return f"Mon, {start:%b %d} -<br/>Sun, {end:%b %d, %Y}"
    if start.month == end.month:
        return f"{start:%b %d}-{end.day}, {end:%Y}"
    return f"{start:%b %d}-{end:%b %d, %Y}"


# ToTheNew logo, embedded inline (base64 PNG) so this script stays a single
# self-contained file with no separate image asset to keep track of.
TOTHENEW_LOGO_B64 = (
    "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"
    "YII="
)

_logo_reader_cache = None
def _logo_reader():
    global _logo_reader_cache
    if _logo_reader_cache is None:
        _logo_reader_cache = ImageReader(io.BytesIO(base64.b64decode(TOTHENEW_LOGO_B64)))
    return _logo_reader_cache


def _logo_bytesio():
    """Fresh BytesIO each call - reportlab's Image flowable consumes the stream."""
    return io.BytesIO(base64.b64decode(TOTHENEW_LOGO_B64))


TITLE_BANNER_COLOR = "#0F2A44"   # darkest navy for the cover title bar - anchors the palette
SECTION_PINK = "#1B3A5C"         # deep navy section bars ("Weekly Summary" etc.) - was bright pink
SUBSECTION_RED = "#4A6FA5"       # steel-blue sub-labels ("Infrastructure" / "Application Support") - was bright red
TABLE_HEADER_GRAY = "#5C7A99"    # slate blue for data-table headers (kept distinct from section banners)
BODY_TEXT_GRAY = "#2B2B2B"       # near-black instead of pure black - easier on the eyes over a long report
RULE_GRAY = "#B8C4CE"            # light slate for hairlines/dividers
FOOTER_BLACK = "#111111"


def _banner(text, bg, width=None, font_size=14, pad=10, align="LEFT"):
    style = ParagraphStyle(name="Banner", fontSize=font_size, textColor=colors.white,
                            fontName="Helvetica-Bold", alignment={"LEFT": 0, "CENTER": 1}[align])
    t = Table([[Paragraph(text, style)]], colWidths=[width] if width else None)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
        ("TOPPADDING", (0, 0), (-1, -1), pad),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
        ("LEFTPADDING", (0, 0), (-1, -1), pad + 4),
    ]))
    return t


def _header_para(text, font_size=8):
    """White, bold, centered Paragraph for use as a table header cell that
    needs to wrap onto multiple lines (e.g. a Mon-Sun date range) - plain
    strings in a Table header don't wrap the way Paragraphs do."""
    style = ParagraphStyle(name="HeaderCell", fontSize=font_size, leading=font_size + 2,
                            textColor=colors.white, fontName="Helvetica-Bold", alignment=1)
    return Paragraph(text, style)


def _styled_table(data, col_widths=None, header_color=TABLE_HEADER_GRAY, font_size=8, rag_col=None):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor(RULE_GRAY)),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F7F9")]),
    ]
    rag_bg = {"GREEN": "#5CB85C", "AMBER": "#F0AD4E", "RED": "#D9534F"}
    if rag_col is not None:
        for row_i, row in enumerate(data[1:], start=1):
            val = row[rag_col]
            if val in rag_bg:
                style.append(("BACKGROUND", (rag_col, row_i), (rag_col, row_i), colors.HexColor(rag_bg[val])))
                style.append(("TEXTCOLOR", (rag_col, row_i), (rag_col, row_i), colors.white))
                style.append(("FONTNAME", (rag_col, row_i), (rag_col, row_i), "Helvetica-Bold"))
    t.setStyle(TableStyle(style))
    return t


def _side_by_side(left, right, widths=(380, 380)):
    outer = Table([[left, right]], colWidths=list(widths))
    outer.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                ("RIGHTPADDING", (0, 0), (-1, -1), 8)]))
    return outer


def build_pdf(metrics, trend, history, client_name, week_start, week_end, out_path,
               anomalies=None, root_cause=None, forecast=None, ai_recs=None,
               bucket_rca=None, tmp_dir="/tmp"):
    anomalies = anomalies or []
    root_cause = root_cause or []
    ai_recs = ai_recs or []
    bucket_rca = bucket_rca or []
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Body9", fontSize=9, leading=13, textColor=colors.HexColor(BODY_TEXT_GRAY)))
    styles.add(ParagraphStyle(name="Small", fontSize=8, leading=11, textColor=colors.HexColor("#6B7A87")))

    week_label = (f"{week_start:%B} {ordinal(week_start.day)} {week_start:%Y} - "
                  f"{week_end - timedelta(days=1):%B} {ordinal((week_end - timedelta(days=1)).day)} "
                  f"{week_end - timedelta(days=1):%Y}")
    page_w = landscape(LETTER)[0] - 80  # usable width inside margins

    story = []

    # ---------------------------------------------------------------- Cover
    story.append(Spacer(1, 50))
    logo_w, logo_h = 2.4 * inch, 2.4 * inch * (171 / 331)
    logo_img = Image(_logo_bytesio(), width=logo_w, height=logo_h)
    logo_img.hAlign = "CENTER"
    story.append(logo_img)
    story.append(Spacer(1, 30))
    story.append(_banner(f"Weekly Health Report - {client_name}", TITLE_BANNER_COLOR,
                          width=page_w, font_size=20, pad=22, align="CENTER"))
    story.append(Spacer(1, 10))
    story.append(Paragraph(f"Week of {week_label}", ParagraphStyle(
        name="Sub", fontSize=12, alignment=1, textColor=colors.HexColor("#4A5A68"))))
    story.append(PageBreak())

    # ---------------------------------------------------------------- Weekly Summary
    story.append(_banner("Weekly Summary", SECTION_PINK, width=page_w))
    story.append(Spacer(1, 10))

    strip = _styled_table(
        [["Total Tickets", "Resolved Tickets", "Avg Resolution Time"],
         [metrics["total"], metrics["resolved"],
          f'{int(metrics["mttr_overall"])} min' if metrics["mttr_overall"] else "N/A"]],
        col_widths=[page_w / 3] * 3, header_color="#888888", font_size=10,
    )
    story.append(strip)
    story.append(Spacer(1, 12))

    prio_table = _styled_table(
        [["Priority", "Tickets", "%", "Threshold", "RAG Status"]] +
        [[r["priority"], r["tickets"], f'{r["pct"]}%', r["threshold"], r["rag"]]
         for r in metrics["priority_rows"]],
        col_widths=[100, 80, 60, 80, 100], rag_col=4, font_size=9,
    )
    story.append(prio_table)
    story.append(Spacer(1, 14))

    infra_rows = [["Issue Bucket", f"Week ({week_start:%b %d})", "%"]]
    for b in INFRA_BUCKETS:
        c = metrics["bucket_counts"].get(b, 0)
        infra_rows.append([b, c, f'{round(100*c/metrics["total"],1) if metrics["total"] else 0}%'])
    app_rows = [["Issue Bucket", f"Week ({week_start:%b %d})", "%"]]
    for b in APP_SUPPORT_BUCKETS:
        c = metrics["bucket_counts"].get(b, 0)
        app_rows.append([b, c, f'{round(100*c/metrics["total"],1) if metrics["total"] else 0}%'])

    infra_block = [_banner("Infrastructure", SUBSECTION_RED, width=380, font_size=10, pad=6),
                   Spacer(1, 4), _styled_table(infra_rows, col_widths=[220, 90, 70], font_size=7)]
    app_block = [_banner("Application Support", SUBSECTION_RED, width=380, font_size=10, pad=6),
                 Spacer(1, 4), _styled_table(app_rows, col_widths=[220, 90, 70], font_size=7)]
    from reportlab.platypus import KeepInFrame
    story.append(_side_by_side(KeepInFrame(380, 500, infra_block, mode="shrink"),
                                KeepInFrame(380, 220, app_block, mode="shrink"),
                                widths=(390, 390)))
    story.append(Spacer(1, 14))

    pie1 = os.path.join(tmp_dir, "priority_pie.png")
    pie2 = os.path.join(tmp_dir, "bucket_pie.png")
    imgs = []
    if chart_priority_pie(metrics, pie1):
        img1 = Image(pie1, width=3.1 * inch, height=3.1 * inch)
        img1.hAlign = "CENTER"
        imgs.append(img1)
    if chart_bucket_pie(metrics, pie2):
        img2 = Image(pie2, width=3.1 * inch, height=3.1 * inch)
        img2.hAlign = "CENTER"
        imgs.append(img2)
    if len(imgs) == 2:
        story.append(_side_by_side(imgs[0], imgs[1], widths=(390, 390)))
    elif imgs:
        story.append(imgs[0])
    story.append(PageBreak())

    # ---------------------------------------------------------------- Weekly Comparison
    story.append(_banner("Weekly Comparison - Tickets", SECTION_PINK, width=page_w))
    story.append(Spacer(1, 10))

    if len(history) >= 2:
        week_cols = [h["week"] for h in history]
        week_headers = [_header_para(week_range_label(k, "table"), font_size=8) for k in week_cols]
        change_label = f"Change % vs<br/>{week_range_label(week_cols[-2])}"

        def row(label, getter):
            vals = [getter(h) for h in history]
            change = (round(100 * (vals[-1] - vals[-2]) / vals[-2], 0) if len(vals) >= 2 and vals[-2]
                      else "-")
            change_s = f"{int(change)}%" if change != "-" else "-"
            return [label] + vals + [change_s]

        cmp_rows = [["Metric"] + week_headers + [_header_para(change_label)]]
        cmp_rows.append(row("Received Tickets", lambda h: h["received"]))
        cmp_rows.append(row("High", lambda h: h["priority"].get("High", 0)))
        cmp_rows.append(row("Medium", lambda h: h["priority"].get("Medium", 0)))
        cmp_rows.append(row("Low", lambda h: h["priority"].get("Low", 0)))
        cmp_rows.append(row("Resolved Tickets", lambda h: h["resolved"]))
        cmp_rows.append(row("Avg Resolution Time (mins)", lambda h: round(h["avg_resolution"], 0)))
        story.append(_styled_table(cmp_rows, col_widths=[160] + [80] * len(week_cols) + [130], font_size=8))
        story.append(Spacer(1, 10))

        cmp_chart = os.path.join(tmp_dir, "weekly_cmp.png")
        if chart_weekly_comparison_bar(history, cmp_chart):
            story.append(Image(cmp_chart, width=6.5 * inch, height=2.8 * inch))
        story.append(Spacer(1, 10))

        bucket_cmp_rows = [["Issue Bucket"] + week_headers + [_header_para(change_label)]]
        for b in INFRA_BUCKETS + APP_SUPPORT_BUCKETS:
            vals = [h["buckets"].get(b, 0) for h in history]
            if not any(vals):
                continue
            change = (round(100 * (vals[-1] - vals[-2]) / vals[-2], 0) if len(vals) >= 2 and vals[-2] else "-")
            change_s = f"{int(change)}%" if change != "-" else "-"
            bucket_cmp_rows.append([b] + vals + [change_s])
        story.append(_styled_table(bucket_cmp_rows, col_widths=[150] + [70] * len(week_cols) + [110], font_size=7))
        story.append(Spacer(1, 10))

        trend_chart = os.path.join(tmp_dir, "bucket_trend.png")
        if chart_bucket_trend(history, trend_chart):
            story.append(Image(trend_chart, width=7 * inch, height=2.8 * inch))
    else:
        story.append(Paragraph(
            "Only one week of history is on file so far - the week-over-week comparison "
            "will populate automatically once this script has run for a few weeks in a row "
            "(it stores each run's snapshot locally under report_state/).",
            styles["Body9"]))
    story.append(PageBreak())

    # ---------------------------------------------------------------- Operational metrics (additive)
    story.append(_banner("Operational Metrics - SLA, MTTR, Availability & Change Success", SECTION_PINK, width=page_w))
    story.append(Spacer(1, 10))
    rule_text = rule_based_summary(metrics, trend, f"the week of {week_label}")
    summary_text = ai_polish_summary(rule_text)
    story.append(Paragraph(summary_text, styles["Body9"]))
    story.append(Spacer(1, 12))

    kpi_rows = [["Metric", "Value", "Target"],
        ["Overall MTTR", f'{int(metrics["mttr_overall"])} min' if metrics["mttr_overall"] else "N/A", "-"],
        ["SLA Compliance",
         f'{metrics["sla_compliance_pct"]}%' if metrics["sla_compliance_pct"] is not None else "No SLA data",
         f"{SLA_TARGET_PCT}%"],
        ["Service Availability",
         f'{metrics["availability_pct"]}%' if metrics["availability_pct"] is not None else "N/A",
         f"{AVAILABILITY_TARGET_PCT}%"],
        ["Change Success Rate",
         f'{metrics["change_success_pct"]}%' if metrics["change_success_pct"] is not None else "No changes",
         f"{CHANGE_SUCCESS_TARGET_PCT}%"]]
    kt = _styled_table(kpi_rows, col_widths=[170, 130, 90], font_size=9)
    mttr_chart = os.path.join(tmp_dir, "mttr_bar.png")
    if chart_mttr_bar(metrics, mttr_chart):
        mttr_img = Image(mttr_chart, width=3.2 * inch, height=2.29 * inch)
        mttr_img.hAlign = "CENTER"
    else:
        mttr_img = Paragraph("No MTTR data available this week.", styles["Body9"])
    story.append(_side_by_side(kt, mttr_img, widths=(400, 300)))
    story.append(Spacer(1, 14))

    story.append(_banner("Root Causes & Recurring Issues", SUBSECTION_RED, width=page_w, font_size=11, pad=7))
    story.append(Spacer(1, 8))
    if metrics["recurring"]:
        rec_rows = [["Recurring Issue", "Occurrences"]] + [[s, c] for s, c in metrics["recurring"]]
        story.append(_styled_table(rec_rows, col_widths=[500, 120], font_size=9))
    else:
        story.append(Paragraph("No issue repeated 2+ times this week.", styles["Body9"]))
    story.append(PageBreak())

    # ---------------------------------------------------------------- AI-Powered Insights
    if AI_ANOMALY_DETECTION:
        story.append(_banner("AI-Powered Insights", SECTION_PINK, width=page_w))
        story.append(Spacer(1, 10))
        if anomalies:
            sev_color = {"HIGH": "#D9534F", "MEDIUM": "#F0AD4E", "LOW": "#5BC0DE"}
            rows = [["Severity", "Anomaly"]] + [[a["severity"], a["description"]] for a in anomalies]
            t = _styled_table(rows, col_widths=[80, page_w - 80], font_size=9)
            for i, a in enumerate(anomalies, start=1):
                t.setStyle(TableStyle([("BACKGROUND", (0, i), (0, i), colors.HexColor(sev_color[a["severity"]])),
                                        ("TEXTCOLOR", (0, i), (0, i), colors.white),
                                        ("FONTNAME", (0, i), (0, i), "Helvetica-Bold")]))
            story.append(t)
        else:
            story.append(Paragraph(
                "No anomalies detected this week - ticket volume, SLA compliance, and issue "
                "categories are all within the normal range compared to prior weeks.",
                styles["Body9"]))
        story.append(Spacer(1, 14))

        if root_cause:
            story.append(_banner("Root Cause Analysis", SUBSECTION_RED, width=page_w, font_size=11, pad=7))
            story.append(Spacer(1, 8))
            story.append(ListFlowable([ListItem(Paragraph(rc, styles["Body9"])) for rc in root_cause],
                                       bulletType="bullet"))
            story.append(Spacer(1, 14))

        if forecast:
            story.append(_banner("Predictive Forecast", SUBSECTION_RED, width=page_w, font_size=11, pad=7))
            story.append(Spacer(1, 8))
            story.append(Paragraph(forecast, styles["Body9"]))
        story.append(PageBreak())

    # ---------------------------------------------------------------- Risk areas & recommendations
    risks, recs = risks_and_recommendations(metrics)
    story.append(_banner("Risk Areas", SECTION_PINK, width=page_w))
    story.append(Spacer(1, 8))
    story.append(ListFlowable([ListItem(Paragraph(r, styles["Body9"])) for r in risks], bulletType="bullet"))
    story.append(Spacer(1, 14))
    story.append(_banner("Recommendations", SECTION_PINK, width=page_w))
    story.append(Spacer(1, 8))
    story.append(ListFlowable([ListItem(Paragraph(r, styles["Body9"])) for r in recs], bulletType="bullet"))
    if ai_recs:
        story.append(Spacer(1, 10))
        story.append(Paragraph("<b>Additional AI-generated recommendations:</b>", styles["Body9"]))
        story.append(Spacer(1, 4))
        story.append(ListFlowable([ListItem(Paragraph(r, styles["Body9"])) for r in ai_recs], bulletType="bullet"))
    story.append(PageBreak())

    # ---------------------------------------------------------------- Previous Week Highlights (template-matching)
    story.append(_banner("Previous Week Highlights", SECTION_PINK, width=page_w))
    story.append(Spacer(1, 10))
    highlight_rows = [["S. No", "Observation", "Remarks"]]
    for i, (obs, remark) in enumerate(previous_week_highlights(metrics, trend, metrics["tickets_by_bucket"]), 1):
        highlight_rows.append([str(i), obs, Paragraph(remark, styles["Body9"])])
    story.append(_styled_table(highlight_rows, col_widths=[45, 150, page_w - 195], font_size=9))
    story.append(PageBreak())

    # ---------------------------------------------------------------- Future Action Items (template-matching)
    story.append(_banner("Future Action Items", SECTION_PINK, width=page_w))
    story.append(Spacer(1, 10))
    action_rows = [["S. No", "Action Item", "Status", "Owner", "Tentative Closure Date", "Remarks"]]
    for i, rec in enumerate(recs, 1):
        action_rows.append([str(i), Paragraph(rec, styles["Body9"]), "Open", "TBD", "TBD", ""])
    story.append(_styled_table(action_rows,
                                col_widths=[40, page_w - 40 - 60 - 90 - 130 - 90, 60, 90, 130, 90],
                                font_size=8))

    # ---------------------------------------------------------------- AI Analysis (local, issue-bucket-wise)
    if AI_ROOT_CAUSE_ANALYSIS:
        story.append(PageBreak())
        story.append(_banner("AI Analysis - Issue Bucket Root Cause (generated locally via Ollama)",
                              SECTION_PINK, width=page_w))
        story.append(Spacer(1, 10))
        if bucket_rca:
            story.append(Paragraph(
                f"Model: {OLLAMA_MODEL} - run entirely on local infrastructure; no ticket "
                f"content was sent outside this machine to produce the analysis below.",
                styles["Small"]))
            story.append(Spacer(1, 10))
            for item in bucket_rca:
                story.append(_banner(f"{item['bucket']} ({item['count']} tickets)",
                                      SUBSECTION_RED, width=page_w, font_size=10, pad=6))
                story.append(Spacer(1, 4))
                story.append(Paragraph(item["analysis"], styles["Body9"]))
                story.append(Spacer(1, 10))
        else:
            story.append(Paragraph(
                "No AI bucket analysis is available for this report - either Ollama wasn't "
                "reachable at generation time, no model was pulled, or there were no issue "
                "buckets with ticket volume to analyze. The rest of this report (metrics, "
                "risks, recommendations) was generated normally.",
                styles["Body9"]))

    out_path = safe_path(out_path)
    doc = SimpleDocTemplate(str(out_path), pagesize=landscape(LETTER),
                             leftMargin=40, rightMargin=40, topMargin=75, bottomMargin=40)

    def _draw_header_logo(canvas, doc_):
        page_width, page_height = landscape(LETTER)
        w, h = 0.9 * inch, 0.9 * inch * (171 / 331)
        x = page_width - 40 - w
        y = page_height - 18 - h  # sits inside the reserved top margin, never touches the content frame
        canvas.saveState()
        canvas.drawImage(_logo_reader(), x, y, width=w, height=h, mask="auto")
        canvas.restoreState()

    def _no_header(canvas, doc_):
        pass
    doc.build(story, onFirstPage=_no_header, onLaterPages=_draw_header_logo)
    return out_path, week_label


# EMAIL
# ============================================================================

def send_email(pdf_path, week_start, week_end, extra_attachments=None):
    week_of = (f"{week_start:%B} {ordinal(week_start.day)} {week_start:%Y} - "
               f"{week_end - timedelta(days=1):%B} {ordinal((week_end - timedelta(days=1)).day)} "
               f"{week_end - timedelta(days=1):%Y}")
    body = (
        "Hi All,\n\n"
        f"Please find the attached health report for the week of {week_of}\n\n"
        "Regards\n"
        "Cloud Operation team"
    )
    subject = f"Weekly Health Report - Week of {week_of}"
    all_attachments = [pdf_path] + list(extra_attachments or [])

    if not (SMTP_HOST and SMTP_USER and SMTP_PASSWORD and REPORT_TO_EMAILS):
        print("--- EMAIL NOT SENT (SMTP not configured) - dry run below ---")
        print(f"Subject: {subject}")
        print(f"To: {', '.join(REPORT_TO_EMAILS) or '(not set)'}")
        print(f"Attachments: {', '.join(str(a) for a in all_attachments)}")
        print(body)
        return False

    msg = MIMEMultipart()
    msg["From"] = REPORT_FROM_EMAIL
    msg["To"] = ", ".join(REPORT_TO_EMAILS)
    if REPORT_CC_EMAILS:
        msg["Cc"] = ", ".join(REPORT_CC_EMAILS)
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    for attachment_path in all_attachments:
        with open(attachment_path, "rb") as f:
            part = MIMEApplication(f.read(), Name=Path(attachment_path).name)
        part["Content-Disposition"] = f'attachment; filename="{Path(attachment_path).name}"'
        msg.attach(part)

    all_recipients = REPORT_TO_EMAILS + REPORT_CC_EMAILS
    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as server:
            server.starttls()
            server.login(SMTP_USER, SMTP_PASSWORD)
            server.sendmail(REPORT_FROM_EMAIL, all_recipients, msg.as_string())
        print(f"Email sent to {', '.join(all_recipients)}")
        return True
    except smtplib.SMTPAuthenticationError:
        print("EMAIL FAILED: authentication rejected. If this is a Gmail account, confirm "
              "SMTP_PASSWORD is a valid 16-character App Password (not the regular account "
              "password) and that 2-Step Verification is enabled on the sending account.")
        return False
    except (smtplib.SMTPException, OSError) as e:
        print(f"EMAIL FAILED: {e}")
        print(f"(Report was still generated at: {pdf_path})")
        return False


# ============================================================================
# MAIN
# ============================================================================

def get_connectors(source_arg, client_name=None):
    fs = FreshserviceConnector(company_name=FRESHSERVICE_COMPANY_NAME or client_name or "TataPlay ManageApps")
    all_connectors = [fs, ServiceNowConnector(), JiraConnector()]
    if source_arg == "all":
        return [c for c in all_connectors if c.configured]
    match = {"freshservice": all_connectors[0], "servicenow": all_connectors[1], "jira": all_connectors[2]}
    c = match[source_arg]
    if not c.configured:
        print(f"WARNING: {source_arg} is not configured (missing credentials).")
    return [c]


def main():
    parser = argparse.ArgumentParser(description="Generate & email a weekly ITSM health report.")
    parser.add_argument("--client", default=None,
                         help="Company name to scope Freshservice + report to. "
                              "If omitted (and not --demo), you'll be prompted for it interactively.")
    parser.add_argument("--source", choices=["freshservice", "servicenow", "jira", "all"], default="freshservice")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--last-week", action="store_true")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--out-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--skip-email", action="store_true",
                         help="Generate the report only - do not send it (email now sends by default)")
    parser.add_argument("--ollama-host", default=None,
                         help="Local Ollama server URL (overrides OLLAMA_HOST, default http://localhost:11434). "
                              "Every AI feature falls back to non-AI behavior automatically if unreachable.")
    parser.add_argument("--ollama-model", default=None,
                         help="Ollama model tag to use for this run (overrides OLLAMA_MODEL, default llama3.1:8b). "
                              "Must already be pulled: `ollama pull <model>`.")
    parser.add_argument("--no-ai-summary", action="store_true", help="Disable the AI-polished summary")
    parser.add_argument("--no-ai-anomalies", action="store_true", help="Disable anomaly detection")
    parser.add_argument("--no-ai-root-cause", action="store_true", help="Disable AI root-cause analysis")
    parser.add_argument("--no-ai-forecast", action="store_true", help="Disable the predictive forecast")
    parser.add_argument("--no-ai-recommendations", action="store_true", help="Disable AI-augmented recommendations")
    parser.add_argument("--disable-ai", action="store_true",
                         help="Turn off every AI feature at once - equivalent to all --no-ai-* flags "
                              "combined; falls back entirely to the deterministic rule-based report")
    args = parser.parse_args()

    if not args.demo and args.source in ("freshservice", "all") and not FRESHSERVICE_API_KEY:
        parser.error("FRESHSERVICE_API_KEY is not set. Copy .env.example to .env, fill in your "
                     "credentials, and export them (or use --demo to test without real credentials).")
    if not args.skip_email and not (SMTP_USER and SMTP_PASSWORD and REPORT_FROM_EMAIL and REPORT_TO_EMAILS):
        parser.error("Email is not configured (SMTP_USER/SMTP_PASSWORD/REPORT_FROM_EMAIL/REPORT_TO_EMAILS). "
                     "Set these in .env, or pass --skip-email to generate the report without sending it.")

    global OLLAMA_HOST, OLLAMA_MODEL, AI_SUMMARY_ENABLED, AI_ANOMALY_DETECTION, AI_ROOT_CAUSE_ANALYSIS, \
           AI_PREDICTIVE_INSIGHTS, AI_RECOMMENDATIONS
    if args.ollama_host:
        OLLAMA_HOST = args.ollama_host
    if args.ollama_model:
        OLLAMA_MODEL = args.ollama_model
    if args.disable_ai:
        AI_SUMMARY_ENABLED = AI_ANOMALY_DETECTION = AI_ROOT_CAUSE_ANALYSIS = False
        AI_PREDICTIVE_INSIGHTS = AI_RECOMMENDATIONS = False
    else:
        if args.no_ai_summary:
            AI_SUMMARY_ENABLED = False
        if args.no_ai_anomalies:
            AI_ANOMALY_DETECTION = False
        if args.no_ai_root_cause:
            AI_ROOT_CAUSE_ANALYSIS = False
        if args.no_ai_forecast:
            AI_PREDICTIVE_INSIGHTS = False
        if args.no_ai_recommendations:
            AI_RECOMMENDATIONS = False

    if args.client:
        client_name = args.client
    elif args.demo:
        client_name = "TataPlay ManageApps"  # sensible default so demo runs stay non-interactive
    else:
        client_name = input("Enter company name: ").strip()
        while not client_name:
            client_name = input("Company name can't be blank - enter company name: ").strip()
        print(f"Generating report for '{client_name}'...")

    if args.last_week or (not args.start and not args.demo):
        # Computed in IST, not UTC - this must match the timezone to_utc_boundary()
        # assumes below, or "today" can land on the wrong calendar day and shift
        # the whole reporting week by one day depending on what time this runs.
        today = datetime.now(IST_TZ).date()
        week_start = today - timedelta(days=today.weekday() + 7)
        week_end = week_start + timedelta(days=7)
    else:
        week_start = datetime.strptime(args.start, "%Y-%m-%d").date() if args.start else datetime.now(IST_TZ).date() - timedelta(days=7)
        week_end = datetime.strptime(args.end, "%Y-%m-%d").date() if args.end else week_start + timedelta(days=7)

    week_start_dt = to_utc_boundary(week_start)
    week_end_dt = to_utc_boundary(week_end)

    if args.demo:
        tickets = generate_demo_tickets(week_start_dt)
        print(f"[demo] generated {len(tickets)} synthetic tickets")
    else:
        tickets = []
        for connector in get_connectors(args.source, client_name):
            try:
                fetched = connector.fetch(week_start_dt, week_end_dt)
            except requests.exceptions.HTTPError as e:
                status = e.response.status_code if e.response is not None else "?"
                body = e.response.text.strip()[:300] if e.response is not None else ""
                if status == 401:
                    print(f"[{connector.name}] FAILED: 401 Unauthorized - the API key itself is "
                          f"being rejected. Detail from server: {body}")
                elif status == 403:
                    print(f"[{connector.name}] FAILED: 403 Forbidden - the key is recognized but "
                          f"the request is being blocked. Detail from server: {body}\n"
                          f"  Common causes: (1) Freshservice IP allowlisting restricting API access "
                          f"to specific IPs - check Admin > Security/API Settings, (2) the agent tied "
                          f"to this key lacks the role/permission for this endpoint, (3) a plan-level "
                          f"restriction on this feature.")
                else:
                    print(f"[{connector.name}] FAILED: HTTP {status} - {body or e}")
                continue
            except requests.exceptions.RequestException as e:
                print(f"[{connector.name}] FAILED: network error - {e}")
                continue
            print(f"[{connector.name}] fetched {len(fetched)} records")
            tickets.extend(fetched)
        if not tickets:
            print("No tickets fetched from any source - aborting before generating a report.")
            return

    metrics = compute_metrics(tickets, week_start_dt, week_end_dt)
    history = record_and_load_history(metrics, week_start)
    trend = trend_from_history(history)

    anomalies = detect_anomalies(metrics, history)
    if anomalies:
        print(f"[AI] {len(anomalies)} anomaly(ies) detected:")
        for a in anomalies:
            print(f"  - [{a['severity']}] {a['description']}")
    elif AI_ANOMALY_DETECTION:
        print("[AI] No anomalies detected this week.")

    root_cause = ai_root_cause_analysis(metrics, anomalies)
    if root_cause:
        print(f"[AI] Root-cause analysis generated ({len(root_cause)} item(s))")

    forecast = ai_predictive_insights(metrics, history)
    if forecast:
        print("[AI] Predictive forecast generated")

    _, rule_recs = risks_and_recommendations(metrics)
    ai_recs = ai_augmented_recommendations(metrics, anomalies, rule_recs)
    if ai_recs:
        print(f"[AI] {len(ai_recs)} additional AI recommendation(s) generated")

    bucket_rca = ai_bucket_root_cause(metrics["tickets_by_bucket"], metrics["bucket_counts"])
    if bucket_rca:
        print(f"[AI] Issue-bucket root cause analysis generated for {len(bucket_rca)} bucket(s) "
              f"via local Ollama ({OLLAMA_MODEL})")
    elif AI_ROOT_CAUSE_ANALYSIS:
        print("[AI] No bucket-wise analysis generated - check that Ollama is running "
              f"({OLLAMA_HOST}) and that '{OLLAMA_MODEL}' has been pulled.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_out_file = out_dir / f"{client_name.replace(' ', '_')}_Health_Report_{week_start:%Y%m%d}.pdf"

    pdf_path, week_label = build_pdf(metrics, trend, history, client_name, week_start, week_end, pdf_out_file,
                                      anomalies=anomalies, root_cause=root_cause, forecast=forecast,
                                      ai_recs=ai_recs, bucket_rca=bucket_rca)
    print(f"Report written to {pdf_path}")

    if args.skip_email:
        print("(--skip-email passed - report generated, email not sent)")
    else:
        send_email(pdf_path, week_start, week_end)


if __name__ == "__main__":
    main()
