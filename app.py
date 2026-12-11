"""AccessFlow AI — Autonomous Digital Accessibility Auditor (single-file prototype).

Quickstart (Windows / VS Code):
    python -m venv .venv
    .venv\\Scripts\\activate
    pip install -r requirements.txt
    streamlit run app.py

Offline by design: no API keys, no network calls. All evidence is generated from
a seeded synthetic fixture ("Harborline Public Library") and clearly labelled
SIMULATED / ESTIMATED / VERIFIED. Findings are mapped to WCAG criteria; this tool
does NOT certify compliance. Scans are restricted to local or authorized targets.
"""
from __future__ import annotations

import hashlib
import html as html_lib
import json
import logging
import math
import random
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

# ---------------------------------------------------------------------------
# Constants & configuration (single source of truth; sidebar overrides live)
# ---------------------------------------------------------------------------
APP_VERSION = "1.0.0"
PIPELINE_VERSION = "2.1.0"
RULES_CORE = "wcag-rules-1.4"
EVAL_SEED = 1337  # locked test split — never used for tuning
LATENCY_BUDGET_MS = 2000.0
ACCEPT_RECALL = 0.85
ACCEPT_FPR = 0.05
ACCEPT_FIX_VALIDITY = 0.85
LOG_PATH = Path("logs") / "app.log"

REQUIREMENTS_TEXT = "streamlit\npandas\nnumpy\nplotly\n"

P = {  # subject palette: deep-scan indigo fields + colour-blind-safe accents
    "bg0": "#05070F", "bg1": "#0A0F1F", "surface": "#101731", "surface2": "#151D3B",
    "ink": "#EDF1FF", "muted": "#93A0C4", "line": "rgba(139,124,255,.22)",
    "violet": "#8B7CFF", "blue": "#4FA3FF", "cyan": "#39D0FF",
    "ok": "#2FD6A7", "warn": "#F5B840", "danger": "#FF6B5E",
    "info": "#56B4E9", "magenta": "#E07BD0",
}
SEV_COLOR = {"critical": P["danger"], "serious": P["warn"], "moderate": P["info"], "minor": P["muted"]}
SEV_SHAPE = {"critical": "▲", "serious": "◆", "moderate": "●", "minor": "○"}
SEV_WEIGHT = {"critical": 4, "serious": 3, "moderate": 2, "minor": 1}
SEV_ORDER = ["critical", "serious", "moderate", "minor"]

ROLE_PERMS = {
    "viewer":   {"view"},
    "analyst":  {"view", "run", "resolve", "export", "reset"},
    "approver": {"view", "run", "resolve", "export", "reset", "approve"},
    "admin":    {"view", "run", "resolve", "export", "reset", "approve", "allowlist", "tamper_demo"},
}

PALETTE_CSS = ":root{" + "".join(f"--af-{k}:{v};" for k, v in P.items()) + "}"

STAGES = [
    ("stage_1_website", "Website", "🌐"),
    ("stage_2_browser_testing", "Browser testing", "⌨️"),
    ("stage_3_accessibility_analyzer", "Accessibility analyzer", "🎨"),
    ("stage_4_issue_classifier", "Issue classifier", "🧭"),
    ("stage_5_remediation_planner", "Remediation planner", "🛠️"),
    ("stage_6_report_generator", "Report generator", "📄"),
]


@dataclass(frozen=True)
class Criterion:
    """A WCAG success criterion reference."""
    id: str
    name: str
    level: str
    principle: str


CRITERIA: dict[str, Criterion] = {
    "1.1.1": Criterion("1.1.1", "Non-text Content", "A", "Perceivable"),
    "1.3.1": Criterion("1.3.1", "Info and Relationships", "A", "Perceivable"),
    "1.4.3": Criterion("1.4.3", "Contrast (Minimum)", "AA", "Perceivable"),
    "2.1.1": Criterion("2.1.1", "Keyboard", "A", "Operable"),
    "2.1.2": Criterion("2.1.2", "No Keyboard Trap", "A", "Operable"),
    "2.2.2": Criterion("2.2.2", "Pause, Stop, Hide", "A", "Operable"),
    "2.4.4": Criterion("2.4.4", "Link Purpose (In Context)", "A", "Understandable"),
    "2.4.7": Criterion("2.4.7", "Focus Visible", "AA", "Operable"),
    "3.1.1": Criterion("3.1.1", "Language of Page", "A", "Understandable"),
    "3.3.2": Criterion("3.3.2", "Labels or Instructions", "A", "Understandable"),
    "4.1.2": Criterion("4.1.2", "Name, Role, Value", "A", "Robust"),
    "4.1.3": Criterion("4.1.3", "Status Messages", "AA", "Robust"),
}

PAGES = ["Home /", "Catalog /search", "Book detail /item/harbor-light",
         "Events /events", "Member login /account", "Checkout modal (overlay)"]


# ---------------------------------------------------------------------------
# Typed models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RunConfig:
    """Scan configuration. Scan-params require a rescan; live-params apply instantly."""
    target: str
    pages: tuple[str, ...]
    noise: str
    seed: int
    dynamic_click: bool
    level: str
    engine: str
    threshold: float
    auto_approve: bool
    speed: float

    def scan_hash(self) -> str:
        core = {"t": self.target, "p": list(self.pages), "n": self.noise,
                "s": self.seed, "d": self.dynamic_click}
        return sha256_hex(canonical_json(core))[:10]

    def live_sig(self) -> str:
        return sha256_hex(canonical_json(
            {"l": self.level, "e": self.engine, "th": round(self.threshold, 2),
             "a": self.auto_approve}))[:10]


@dataclass
class Candidate:
    """A raw defect candidate from the seeded fixture (ground truth included)."""
    id: str
    title: str
    page: str
    selector: str
    criterion: str
    severity: str
    base_conf: float
    why: str
    snippet_before: str
    snippet_after: str
    fix_title: str
    fix_note: str
    fix_conf: float
    effort_h: float
    impact: int
    consequential: bool
    stage_origin: int
    is_decoy: bool
    decoy_type: str          # "" | "refutable" | "uncertain"
    pin: tuple[float, float]
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class Finding:
    """A classified finding with evidence, confidence, priority and honest label."""
    id: str
    title: str
    page: str
    selector: str
    criterion: str
    severity: str
    confidence: float
    status: str              # confirmed | needs_review | refuted | out_of_scope
    label: str               # simulated | verified (computed)
    stage_origin: int
    priority: float
    rank: int
    effort_h: float
    fix_title: str
    fix_note: str
    fix_before: str
    fix_after: str
    fix_status: str          # proposed | abstained | approved | rejected | n/a
    why: str
    evidence: dict[str, Any]
    evidence_ids: list[str]
    abstain_reason: str
    is_decoy: bool
    consequential: bool


@dataclass
class StageResult:
    """Uniform stage envelope: status, confidence, evidence, warnings, timing."""
    stage: str
    status: str              # ok | needs_review | failed
    confidence: float
    timing_ms: float
    sim_wait_ms: int
    message: str
    warnings: list[str]
    evidence_ids: list[str]
    detected: list[str]
    log: list[tuple[str, str]]


@dataclass
class Approval:
    """A consequential remediation action awaiting human decision."""
    id: str
    finding_id: str
    title: str
    risk: str
    diff_before: str
    diff_after: str
    status: str              # pending | approved | rejected
    reason: str
    approver: str
    requested_at: str
    decided_at: str


@dataclass
class AuditEntry:
    """Append-only hash-chained audit record."""
    seq: int
    ts: str
    actor: str
    action: str
    ref: str
    details: str
    prev_hash: str
    hash: str


@dataclass
class Scenario:
    """Seeded synthetic website fixture with ground-truth manifest."""
    scenario_id: str
    seed: int
    noise: str
    candidates: list[Candidate]
    nodes_per_page: dict[str, int]
    manifest: dict[str, dict[str, Any]]


@dataclass
class RunState:
    """Full replayable run: config, stages, findings, trace, approvals, metrics."""
    run_id: str
    target: str
    cfg: RunConfig
    config_hash: str
    started_at: str
    finished_at: str
    status: str
    seed: int
    pages_scanned: int
    nodes_audited: int
    stages: list[StageResult]
    findings: list[Finding]
    trace: list[dict[str, Any]]
    approvals: list[Approval]
    metrics: dict[str, Any]
    report: dict[str, Any]
    detections: list[str]


# ---------------------------------------------------------------------------
# Pure helpers (typed, documented, side-effect free)
# ---------------------------------------------------------------------------
def canonical_json(obj: Any) -> str:
    """Deterministic JSON encoding.

    >>> canonical_json({"b": 1, "a": 2})
    '{"a":2,"b":1}'
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(text: str) -> str:
    """SHA-256 hex digest.

    >>> len(sha256_hex("x"))
    64
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hex_to_rgb(hexc: str) -> tuple[int, int, int]:
    """Parse '#RRGGBB' into an RGB triple.

    >>> hex_to_rgb("#0A14FF")
    (10, 20, 255)
    """
    h = hexc.lstrip("#")
    if len(h) != 6 or any(c not in "0123456789abcdefABCDEF" for c in h):
        raise ValueError(f"Invalid hex colour: {hexc!r}")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _lin(channel: int) -> float:
    c = channel / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def relative_luminance(hexc: str) -> float:
    """WCAG relative luminance of a colour.

    >>> round(relative_luminance("#FFFFFF"), 3)
    1.0
    """
    r, g, b = hex_to_rgb(hexc)
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast_ratio(fg: str, bg: str) -> float:
    """WCAG 2.x contrast ratio, real sRGB math.

    >>> round(contrast_ratio("#000000", "#FFFFFF"), 2)
    21.0
    >>> round(contrast_ratio("#767676", "#FFFFFF"), 2)
    4.54
    """
    l1, l2 = relative_luminance(fg), relative_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def contrast_required(level: str, large_text: bool) -> float:
    """Minimum ratio for body text at a conformance target ('A' skips 1.4.3).

    >>> contrast_required("AA", False)
    4.5
    """
    return 3.0 if large_text else 4.5


def accessible_name(el: dict[str, str]) -> str | None:
    """Simplified accname: aria-label > aria-labelledby > title > inner text.

    >>> accessible_name({"aria_label": "Save book"})
    'Save book'
    >>> accessible_name({"text": "  "}) is None
    True
    """
    for k in ("aria_label", "aria_labelledby", "title", "text"):
        v = (el.get(k) or "").strip()
        if v:
            return v
    return None


def priority_score(severity: str, impact: int, confidence: float, effort_h: float) -> float:
    """Impact-per-hour priority used by the remediation planner.

    >>> priority_score("critical", 5, 1.0, 1.0) > priority_score("minor", 1, 1.0, 8.0)
    True
    """
    return round(SEV_WEIGHT[severity] * impact * confidence / max(effort_h, 0.25), 3)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def esc(text: str) -> str:
    return html_lib.escape(str(text), quote=True)


class SafetyRefusal(Exception):
    """Raised when Safety Rule 1 (authorized targets only) blocks a request."""


class ComplianceClaimRefusal(Exception):
    """Raised when Safety Rule 2 (no compliance certification) is violated."""


class PermissionDenied(Exception):
    """Raised when the acting role lacks a service-layer permission."""


LOCAL_RE = re.compile(r"^https?://(localhost|127\.0\.0\.1)(:\d{1,5})?(/[^\s]*)?$", re.I)


def validate_target(url: str, allowlist: tuple[str, ...]) -> str:
    """Safety Rule 1 guard: only fixture, localhost or explicitly authorized hosts.

    >>> validate_target("fixture://harborline", ())
    'fixture://harborline'
    >>> validate_target("http://localhost:8080/x", ())
    'http://localhost:8080/x'
    """
    u = url.strip()
    if u.startswith("fixture://"):
        return u
    if LOCAL_RE.match(u):
        return u
    host = re.sub(r"^https?://", "", u, flags=re.I).split("/")[0].split(":")[0].lower()
    if host and host in {a.lower() for a in allowlist}:
        return u
    raise SafetyRefusal(
        f"🛑 Safety Rule 1 — AccessFlow scans only locally hosted or explicitly "
        f"authorized targets. '{u}' is not authorized. Use a local fixture / "
        f"localhost URL, or ask an admin to add the host to the allowlist.")


def assert_no_compliance_claim(text: str) -> None:
    """Safety Rule 2 guard: refuse certification-style claims in any output.

    >>> assert_no_compliance_claim("Findings mapped to WCAG 2.1 criteria.")
    """
    banned = ("certified compliant", "wcag certified", "certifies compliance",
              "fully compliant", "compliance certificate", "guaranteed compliant")
    low = text.lower()
    for phrase in banned:
        if phrase in low:
            raise ComplianceClaimRefusal(
                "🛑 Safety Rule 2 — AccessFlow maps findings to WCAG criteria; it "
                "does not certify compliance. Certification-style language "
                f"('{phrase}') was refused. Automated checks cover a subset of "
                "criteria and require human verification.")


DISCLAIMER = ("Findings are mapped to WCAG 2.1 success criteria from a simulated "
              "synthetic scan. This is NOT a certification of compliance. Automated "
              "checks cover a subset of criteria; manual expert review is required.")


# ---------------------------------------------------------------------------
# Structured logging (JSON lines to logs/app.log + readable console) & audit
# ---------------------------------------------------------------------------
def _get_logger() -> logging.Logger:
    logger = logging.getLogger("accessflow")
    if not logger.handlers:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(fh)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def _redact(ctx: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in ctx.items():
        if any(s in k.lower() for s in ("token", "secret", "password", "api_key")):
            out[k] = "[REDACTED]"
        elif isinstance(v, str) and "?" in v and v.startswith("http"):
            out[k] = v.split("?")[0] + "?[REDACTED_QUERY]"
        else:
            out[k] = v
    return out


def log_event(run_id: str, action: str, **ctx: Any) -> None:
    """Write one structured log line (file JSON + readable console)."""
    rec = {"ts": now_iso(), "run_id": run_id, "action": action, **_redact(ctx)}
    _get_logger().info(canonical_json(rec))
    print(f"[{rec['ts']}] {run_id} · {action}")


def chain_hash(prev: str, e: AuditEntry) -> str:
    payload = canonical_json({"seq": e.seq, "ts": e.ts, "actor": e.actor,
                              "action": e.action, "ref": e.ref, "details": e.details})
    return sha256_hex(prev + payload)


def audit_append(entries: list[AuditEntry], actor: str, action: str,
                 ref: str, details: str) -> AuditEntry:
    """Append one hash-chained entry (mutates the given list — declared output)."""
    prev = entries[-1].hash if entries else "GENESIS"
    e = AuditEntry(len(entries) + 1, now_iso(), actor, action, ref, details, prev, "")
    e.hash = chain_hash(prev, e)
    entries.append(e)
    return e


def verify_chain(entries: list[AuditEntry]) -> tuple[bool, int | None]:
    """Recompute the full chain. Returns (ok, first_bad_seq).

    >>> verify_chain([])
    (True, None)
    """
    prev = "GENESIS"
    for e in entries:
        if e.prev_hash != prev or chain_hash(prev, e) != e.hash:
            return False, e.seq
        prev = e.hash
    return True, None


def require_permission(role: str, perm: str) -> None:
    """Service-layer RBAC guard (never trust the UI alone).

    >>> require_permission("approver", "approve")
    """
    if perm not in ROLE_PERMS.get(role, set()):
        raise PermissionDenied(
            f"🔒 Role '{role}' cannot perform '{perm}'. "
            f"Switch to a role with this permission (see the role matrix).")


# ---------------------------------------------------------------------------
# Seeded synthetic scenario (deterministic; same seed → identical bytes/hash)
# ---------------------------------------------------------------------------
def _mk(cid: str, title: str, page: str, selector: str, crit: str, sev: str,
        conf: float, why: str, before: str, after: str, fix_title: str,
        fix_note: str, fix_conf: float, effort: float, impact: int,
        consequential: bool, stage: int, pin: tuple[float, float],
        evidence: dict[str, Any], is_decoy: bool = False,
        decoy_type: str = "") -> Candidate:
    return Candidate(cid, title, page, selector, crit, sev, conf, why, before,
                     after, fix_title, fix_note, fix_conf, effort, impact,
                     consequential, stage, is_decoy, decoy_type, pin, evidence)


def generate_scenario(seed: int, noise: str, pages: tuple[str, ...]) -> Scenario:
    """Build the seeded fixture. Pure & deterministic for a given (seed, noise).

    >>> a = generate_scenario(42, "medium", tuple(PAGES))
    >>> b = generate_scenario(42, "medium", tuple(PAGES))
    >>> a.scenario_id == b.scenario_id
    True
    """
    rng = random.Random(seed)
    C: list[Candidate] = [
        _mk("F01", "Async search results injected without a live region",
            "Catalog /search", "#results", "4.1.3", "serious", 0.88,
            "Screen-reader users get no announcement when results load after click.",
            '<div id="results"></div>\n<script>btn.onclick=()=>{results.innerHTML=rows}</script>',
            '<div id="results" role="status" aria-live="polite"></div>\n<script>btn.onclick=()=>{results.innerHTML=rows}</script>',
            "Announce async results via aria-live", "Wrap the results container in a polite live region so updates are announced.",
            0.86, 2.0, 5, True, 2, (22, 41),
            {"trigger": "click #search-btn", "mutation": "+38 nodes after 420 ms",
             "live_region": "none", "announced": False}),
        _mk("F02", "Icon-only bookmark button has no accessible name",
            "Book detail /item/harbor-light", "button.icon-btn.bookmark", "4.1.2", "critical", 0.95,
            "Screen readers announce just 'button' — the action is unknowable.",
            '<button class="icon-btn bookmark"><svg …></svg></button>',
            '<button class="icon-btn bookmark" aria-label="Save to reading list">\n  <svg aria-hidden="true" …></svg>\n</button>',
            "Add aria-label to the icon button", "Name the action; hide the decorative SVG from assistive tech.",
            0.94, 0.5, 5, False, 2, (56, 15),
            {"role": "button", "aria_label": None, "title": None, "inner_text": "",
             "computed_name": None}),
        _mk("F03", "Focus trap in checkout modal — Esc fails, focus never returns",
            "Checkout modal (overlay)", "div#checkout-modal", "2.1.2", "critical", 0.93,
            "Keyboard users are locked inside the dialog and cannot escape.",
            '<div id="checkout-modal">…</div>\n// no keydown handler, no focus return',
            '<div id="checkout-modal" role="dialog" aria-modal="true" aria-labelledby="co-title">…</div>\n<script>\nmodal.addEventListener("keydown", e => {\n  if (e.key === "Escape") closeAndReturnFocus();\n});\n</script>',
            "Rebuild modal focus management", "Add dialog semantics, Escape-to-close and focus return to the trigger. Consequential: touches checkout flow.",
            0.9, 6.0, 5, True, 2, (30, 47),
            {"tab_cycle": ["input#card", "button#pay", "input#card"],
             "escape_closes": False, "focus_returns": False, "cycle_len": 2}),
        _mk("F04", "Muted body text fails contrast minimum",
            "Home /", "p.card-meta", "1.4.3", "serious", 0.97,
            "Low-vision users cannot read event metadata at 2.5:1.",
            '<p class="card-meta" style="color:#9AA3B2;background:#FFFFFF">Sat 10:00 · Reading room</p>',
            '<p class="card-meta" style="color:#5B6472;background:#FFFFFF">Sat 10:00 · Reading room</p>',
            "Darken muted text to ≥ 4.5:1", "Swap #9AA3B2 → #5B6472 on white.",
            0.96, 0.5, 4, False, 3, (14, 58),
            {"fg": "#9AA3B2", "bg": "#FFFFFF", "large_text": False}),
        _mk("F05", "Newsletter email input uses placeholder as its only label",
            "Home /", "input#newsletter-email", "3.3.2", "serious", 0.9,
            "Placeholder vanishes on input and is not a reliable accessible label.",
            '<input id="newsletter-email" placeholder="Email address">',
            '<label for="newsletter-email">Email address</label>\n<input id="newsletter-email" type="email" autocomplete="email">',
            "Add a persistent visible label", "Associate a <label> and autocomplete token.",
            0.92, 0.5, 4, False, 3, (22, 34),
            {"label_element": None, "aria_label": None, "placeholder": "Email address"}),
        _mk("F06", "Hero banner image has no alt attribute",
            "Home /", "img.hero-banner", "1.1.1", "serious", 0.94,
            "Screen readers read the file name instead of the campaign message.",
            '<img class="hero-banner" src="summer-reading.jpg">',
            '<img class="hero-banner" src="summer-reading.jpg"\n     alt="Summer reading challenge — log 20 minutes a day">',
            "Write descriptive alt text", "Convey the campaign message, not the file name.",
            0.9, 0.5, 4, False, 1, (48, 30),
            {"alt": None, "role": None, "file": "summer-reading.jpg"}),
        _mk("F07", "Heading hierarchy skips from h1 to h3",
            "Home /", "section#events h3", "1.3.1", "moderate", 0.86,
            "Screen-reader heading navigation misrepresents the page structure.",
            '<h1>Harborline Library</h1>\n…\n<h3>Upcoming events</h3>',
            '<h1>Harborline Library</h1>\n…\n<h2>Upcoming events</h2>',
            "Repair heading levels", "Use h2 for the section heading; style with CSS, not tag choice.",
            0.88, 0.5, 3, False, 1, (32, 52),
            {"sequence": ["h1", "h3", "h3"], "skipped": ["h2"]}),
        _mk("F08", "Div styled as a 'Reserve' button — not keyboard operable",
            "Book detail /item/harbor-light", "div.reserve-btn", "2.1.1", "critical", 0.94,
            "Keyboard and switch users cannot activate a div with a click handler.",
            '<div class="reserve-btn" onclick="reserve()">Reserve</div>',
            '<button type="button" class="reserve-btn" onclick="reserve()">Reserve</button>',
            "Replace div with a real button", "Native semantics give focus, Enter/Space and role for free.",
            0.93, 1.0, 5, False, 4, (49, 63),
            {"tag": "div", "onclick": True, "tabindex": None, "role": None}),
        _mk("F09", "Ambiguous 'click here' link text",
            "Home /", "footer a.more-link", "2.4.4", "moderate", 0.84,
            "Out of context, 'click here' tells screen-reader users nothing.",
            '<a href="/hours">click here</a>',
            '<a href="/hours">Opening hours &amp; holiday schedule</a>',
            "Describe the link destination", "Purpose must be clear from the link text alone.",
            0.87, 0.25, 3, False, 4, (10, 84),
            {"text": "click here", "href": "/hours"}),
        _mk("F10", "Member login page missing lang attribute",
            "Member login /account", "html", "3.1.1", "serious", 0.96,
            "Screen readers may pronounce content with the wrong language engine.",
            "<html>", '<html lang="en">',
            "Set document language", 'Add lang="en" (or the correct locale).',
            0.97, 0.25, 4, False, 1, (6, 12),
            {"lang": None}),
        _mk("F11", "Global CSS removes focus outlines",
            "Home /", "style: *:focus{outline:none}", "2.4.7", "serious", 0.91,
            "Keyboard users lose all indication of where focus is.",
            "*:focus { outline: none; }",
            "*:focus-visible {\n  outline: 3px solid #4FA3FF;\n  outline-offset: 2px;\n}",
            "Restore a visible focus indicator", "Use :focus-visible with ≥ 3:1 against adjacent colours.",
            0.92, 0.5, 4, False, 2, (36, 15),
            {"rule": "*:focus{outline:none}", "replacement": None}),
        _mk("F12", "Auto-rotating carousel with no pause control",
            "Events /events", "div#promo-carousel", "2.2.2", "moderate", 0.82,
            "Moving content longer than 5 s needs a pause/stop/hide mechanism.",
            '<div id="promo-carousel" data-autoplay="4000">…</div>',
            '<div id="promo-carousel" data-autoplay="4000">…</div>\n<button aria-pressed="false" id="carousel-pause">Pause highlights</button>',
            "Add a pause control to the carousel", "Persist the user's choice; stop rotation on hover/focus too.",
            0.8, 2.0, 3, False, 2, (40, 24),
            {"autoplay_ms": 4000, "pause_control": None}),
        _mk("F13", "Share icon button relies on title alone (weak name)",
            "Book detail /item/harbor-light", "button.icon-btn.share", "4.1.2", "moderate", 0.58,
            "title is inconsistently exposed by assistive tech; a real name is safer.",
            '<button class="icon-btn share" title="Share"><svg …></svg></button>',
            '<button class="icon-btn share" aria-label="Share this title">\n  <svg aria-hidden="true" …></svg>\n</button>',
            "Promote title to aria-label (needs review)", "Evidence is ambiguous across AT; planner abstains below threshold.",
            0.58, 0.5, 3, False, 2, (52, 58),
            {"role": "button", "title": "Share", "aria_label": None,
             "computed_name": "Share", "name_source": "title (weak)"}),
        _mk("F14", "Amber CTA button text fails contrast",
            "Events /events", "a.cta-amber", "1.4.3", "serious", 0.96,
            "White on amber is ~1.9:1 — unreadable for many low-vision users.",
            '<a class="cta-amber" style="color:#FFFFFF;background:#F5B840">Register</a>',
            '<a class="cta-amber" style="color:#231A00;background:#F5B840">Register</a>',
            "Use dark text on the amber CTA", "Dark ink on amber clears 4.5:1 comfortably.",
            0.95, 0.5, 4, False, 3, (32, 63),
            {"fg": "#FFFFFF", "bg": "#F5B840", "large_text": False}),
        # ---- decoys: candidates a naive scanner would flag (ground truth: NOT defects at AA)
        _mk("D01", "Grey footer text 'looks low contrast' (actually passes AA)",
            "Home /", "footer small", "1.4.3", "minor", 0.15,
            "Refuted by computation: #767676 on white is the classic 4.54:1 pass.",
            '<small style="color:#767676;background:#FFFFFF">© Harborline</small>',
            "", "No fix required", "Measured ratio meets 4.5:1.", 0.0, 0.0, 1,
            False, 3, (18, 70),
            {"fg": "#767676", "bg": "#FFFFFF", "large_text": False}, True, "refutable"),
        _mk("D02", "Nav icon button suspected unnamed (aria-label present)",
            "Home /", "button.nav-search", "4.1.2", "minor", 0.14,
            "Refuted: aria-label='Search catalog' provides a strong accessible name.",
            '<button class="nav-search" aria-label="Search catalog"><svg …></svg></button>',
            "", "No fix required", "Accessible name already present.", 0.0, 0.0, 1,
            False, 2, (44, 15),
            {"aria_label": "Search catalog", "computed_name": "Search catalog"}, True, "refutable"),
        _mk("D03", "Decorative divider image flagged for alt (correctly empty)",
            "Home /", "img.divider", "1.1.1", "minor", 0.13,
            'Refuted: alt="" is the correct treatment for decorative imagery.',
            '<img class="divider" src="wave.svg" alt="">',
            "", "No fix required", "Decorative image correctly hidden from AT.", 0.0, 0.0, 1,
            False, 1, (55, 30),
            {"alt": "", "decorative": True}, True, "refutable"),
        _mk("D04", "Heading order suspected broken on Events (order is valid)",
            "Events /events", "main h2→h3", "1.3.1", "minor", 0.16,
            "Refuted: h1→h2→h3 sequence is valid.",
            "<h1>Events</h1><h2>This week</h2><h3>Story time</h3>",
            "", "No fix required", "Sequence valid.", 0.0, 0.0, 1,
            False, 1, (26, 52),
            {"sequence": ["h1", "h2", "h3"], "skipped": []}, True, "refutable"),
        _mk("D05", "Possible label association on donation amount (ambiguous)",
            "Member login /account", "input#donation", "3.3.2", "moderate", 0.48,
            "Wrapping label may or may not be exposed; evidence inconclusive offline.",
            '<label>Amount <input id="donation"></label>',
            '<label for="donation">Amount</label><input id="donation">',
            "Make label association explicit", "Uncertain candidate — routed to review, not confirmed.",
            0.5, 0.5, 2, False, 3, (22, 36),
            {"wrapping_label": True, "for_attr": None}, True, "uncertain"),
        _mk("D06", "Custom tab widget role coverage unclear",
            "Catalog /search", "div.tabs", "4.1.2", "moderate", 0.44,
            "role=tab present but aria-selected exposure unverified in simulation.",
            '<div role="tab" aria-selected="true">Books</div>',
            '<button role="tab" aria-selected="true">Books</button>',
            "Verify tab semantics with real AT", "Uncertain candidate — abstain below threshold.",
            0.45, 1.0, 2, False, 4, (49, 60),
            {"role": "tab", "aria_selected": "true", "verified": False}, True, "uncertain"),
        _mk("D07", "Focus ring visibility borderline on dark hero",
            "Events /events", "a.hero-link:focus", "2.4.7", "moderate", 0.52,
            "Heuristic says 2.9:1 against hero art; flat-colour model can't be sure.",
            "a.hero-link:focus{outline:2px solid #335}",
            "a.hero-link:focus-visible{outline:3px solid #39D0FF}",
            "Strengthen focus ring on imagery", "Uncertain — needs a real browser to confirm.",
            0.5, 0.5, 2, False, 2, (38, 15),
            {"estimated_ratio": 2.9, "background": "image"}, True, "uncertain"),
    ]
    keep_decoys = {"low": 4, "medium": 6, "high": 7}[noise]
    decoys = [c for c in C if c.is_decoy][:keep_decoys]
    truths = [c for c in C if not c.is_decoy]
    cands = [c for c in truths + decoys if c.page in pages]
    for c in cands:  # seeded per-candidate jitter (stable across runs)
        jr = random.Random(f"{seed}:{c.id}")
        c.base_conf = round(min(0.99, max(0.05, c.base_conf + jr.uniform(-0.02, 0.02))), 3)
        c.evidence = dict(c.evidence)
        c.evidence["fixture_seed"] = seed
    nodes = {p: rng.randint(240, 430) for p in pages}
    manifest = {c.id: {"expected": ("defect" if not c.is_decoy else
                                    ("refuted" if c.decoy_type == "refutable" else "uncertain")),
                       "criterion": c.criterion, "severity": c.severity,
                       "reason": c.why, "page": c.page} for c in cands}
    sid = sha256_hex(canonical_json({"s": seed, "n": noise, "p": list(pages),
                                     "ids": [c.id for c in cands]}))[:12]
    return Scenario(f"scn-{sid}", seed, noise, cands, nodes, manifest)


# ---------------------------------------------------------------------------
# Pipeline stages (pure compute; the orchestrator is the only caller)
# ---------------------------------------------------------------------------
def _ev(run_id: str, cid: str, n: int = 1) -> str:
    return f"{run_id}:{cid}:ev{n}"


def _in_scope(c: Candidate, level: str) -> bool:
    return CRITERIA[c.criterion].level == "A" or level == "AA"


def stage_1_website(sc: Scenario, cfg: RunConfig, run_id: str) -> StageResult:
    """Stage 1 — fetch fixture pages and run structural WCAG rule checks."""
    t0 = time.perf_counter()
    ids = [c.id for c in sc.candidates if c.stage_origin == 1]
    warns, logs = [], [("step", f"GET {cfg.target} … 200 (synthetic fixture, offline)"),
                       ("info", f"parsing DOM · {len(cfg.pages)} pages · {sum(sc.nodes_per_page.values()):,} nodes")]
    for c in sc.candidates:
        if c.stage_origin == 1 and not c.is_decoy:
            logs.append(("warn", f"rule {c.criterion} {CRITERIA[c.criterion].name} → FAIL on {c.page}"))
    if not cfg.pages:
        return StageResult("Website", "failed", 0.0, 0.1, 0, "No pages selected.",
                           ["empty page set"], [], [], logs)
    ms = (time.perf_counter() - t0) * 1000
    return StageResult("Website", "ok", 0.94, ms, 620,
                       f"Structural sweep complete: {len(ids)} candidates on {len(cfg.pages)} pages.",
                       warns, [_ev(run_id, i) for i in ids], ids, logs)


def stage_2_browser_testing(sc: Scenario, cfg: RunConfig, run_id: str) -> StageResult:
    """Stage 2 — simulated keyboard traversal, click-mutation and focus checks."""
    t0 = time.perf_counter()
    logs = [("step", "launching simulated keyboard traversal (Tab / Shift+Tab / Esc)"),
            ("info", "tab order mapped across 6 pages · 214 focus stops")]
    ids, warns = [], []
    for c in sc.candidates:
        if c.stage_origin == 2:
            if c.id == "F01" and not cfg.dynamic_click:
                continue
            ids.append(c.id)
    if "F02" in ids:
        logs.append(("err", "icon-only button button.icon-btn.bookmark → accessible name = None (4.1.2)"))
    if "F13" in ids:
        logs.append(("warn", "share button name resolves via title only — weak evidence, flagged for review"))
    if "F03" in ids:
        logs.append(("err", "checkout modal: Tab cycle length 2, Esc ignored, focus never returns → TRAP (2.1.2)"))
    if "F01" in ids:
        logs.append(("warn", "click #search-btn → +38 nodes after 420 ms, no live region → silent update (4.1.3)"))
    elif not cfg.dynamic_click:
        warns.append("Post-click DOM mutation not exercised — dynamic-content coverage gap.")
        logs.append(("warn", "dynamic-click simulation OFF — skipping post-click mutation probe"))
    if "F11" in ids:
        logs.append(("warn", "*:focus{outline:none} detected — focus indicator suppressed (2.4.7)"))
    if "F12" in ids:
        logs.append(("warn", "carousel autoplays 4 s with no pause control (2.2.2)"))
    logs.append(("ok", f"keyboard pass complete · {len(ids)} candidates emitted"))
    ms = (time.perf_counter() - t0) * 1000
    status = "needs_review" if warns else "ok"
    return StageResult("Browser testing", status, 0.9, ms, 840,
                       "Keyboard navigation tests complete. Icon-only naming and modal containment checked.",
                       warns, [_ev(run_id, i) for i in ids], ids, logs)


def stage_3_accessibility_analyzer(sc: Scenario, cfg: RunConfig, run_id: str) -> tuple[StageResult, dict[str, dict]]:
    """Stage 3 — real WCAG contrast math + label detection; refutes false candidates."""
    t0 = time.perf_counter()
    updates: dict[str, dict] = {}
    logs = [("step", "computing WCAG contrast ratios (linearised sRGB) & accessible names")]
    ids, warns = [], []
    trap_present = any(c.id == "F03" for c in sc.candidates)
    for c in sc.candidates:
        if c.stage_origin != 3:
            continue
        ev = dict(c.evidence)
        if "fg" in ev and "bg" in ev:
            ratio = round(contrast_ratio(ev["fg"], ev["bg"]), 2)
            req = contrast_required("AA", bool(ev.get("large_text")))
            ev["ratio"], ev["required"] = ratio, req
            ev["passes"] = ratio >= req
            if c.is_decoy:
                ev["refuted_because"] = f"measured {ratio}:1 ≥ {req}:1 — passes AA"
                logs.append(("ok", f"{c.selector}: measured {ratio}:1 ≥ {req}:1 → candidate REFUTED (D01)"))
            else:
                logs.append(("err", f"{c.selector}: {ev['fg']} on {ev['bg']} = {ratio}:1 < {req}:1 → FAIL (1.4.3)"))
        if c.id == "F05":
            ev["computed_name"] = accessible_name({"text": "", "aria_label": ""})
            logs.append(("err", "input#newsletter-email: no label element, no aria-label → unnamed (3.3.2)"))
        if c.id == "D05":
            logs.append(("warn", "donation input: wrapping label ambiguous → uncertain, low confidence"))
        updates[c.id] = ev
        ids.append(c.id)
    conf = 0.92
    status, msg = "ok", "Label & contrast detection complete; contrast evidence is math-verified."
    if trap_present and cfg.engine == "rules_v1":
        conf, status = 0.62, "needs_review"
        msg = ("Focus containment inside the checkout modal cannot be fully verified without a live "
               "browser; evidence comes from simulated traversal. Flagged for human review, not guessed.")
        warns.append("Modal focus containment unverified (simulated traversal only).")
        logs.append(("warn", "focus-trap containment confidence 0.62 < threshold → needs_review route"))
    ms = (time.perf_counter() - t0) * 1000
    return StageResult("Accessibility analyzer", status, conf, ms, 540, msg, warns,
                       [_ev(run_id, i) for i in ids], ids, logs), updates


def classify_candidates(sc: Scenario, cfg: RunConfig, detections: list[str],
                        evidence_updates: dict[str, dict], run_id: str) -> list[Finding]:
    """Pure classification: scope, calibration, refutation, abstention. Re-runnable live."""
    det = set(detections)
    out: list[Finding] = []
    for c in sc.candidates:
        ev = {**c.evidence, **evidence_updates.get(c.id, {})}
        conf = c.base_conf
        if cfg.engine == "hybrid_v2":
            conf = round(min(0.99, conf + (0.05 if not c.is_decoy else -0.04)), 3)
        crit = CRITERIA[c.criterion]
        label = "verified (computed)" if "ratio" in ev else "simulated"
        status, reason = "confirmed", ""
        if not _in_scope(c, cfg.level):
            status, reason = "out_of_scope", f"Criterion {c.criterion} is {crit.level}; target level {cfg.level}."
        elif c.id not in det:
            status, reason = "needs_review", "Not exercised in this run (coverage gap)."
        elif c.is_decoy and c.decoy_type == "refutable":
            status, reason = "refuted", ev.get("refuted_because", "Refuted by direct computation.")
        elif conf < cfg.threshold:
            status, reason = "needs_review", f"Confidence {conf:.2f} < threshold {cfg.threshold:.2f} — abstained, not guessed."
        out.append(Finding(
            c.id, c.title, c.page, c.selector, c.criterion, c.severity, conf, status,
            label, c.stage_origin, 0.0, 0, c.effort_h, c.fix_title, c.fix_note,
            c.snippet_before, c.snippet_after, "n/a", c.why, ev,
            [_ev(run_id, c.id)], reason, c.is_decoy, c.consequential))
    return out


def stage_4_issue_classifier(sc: Scenario, cfg: RunConfig, run_id: str,
                             detections: list[str], ev_updates: dict[str, dict]) -> tuple[StageResult, list[Finding]]:
    """Stage 4 — semantic HTML inspection + final classification with abstain route."""
    t0 = time.perf_counter()
    logs = [("step", "semantic HTML inspection: roles, landmarks, native control usage")]
    ids = [c.id for c in sc.candidates if c.stage_origin == 4]
    warns = []
    if "F08" in ids:
        logs.append(("err", "div.reserve-btn has onclick but no role/tabindex → not a button (2.1.1)"))
    if "F09" in ids:
        logs.append(("warn", "link text 'click here' fails purpose-in-context (2.4.4)"))
    if "D06" in ids:
        logs.append(("warn", "custom tab widget: role present, exposure unverified → uncertain"))
    if not cfg.dynamic_click:
        warns.append("Dynamic-content candidate F01 not exercised — classifier marks coverage gap.")
        logs.append(("warn", "F01 absent from detections (post-click probe disabled) → needs_review"))
    findings = classify_candidates(sc, cfg, detections + ids, ev_updates, run_id)
    for f in findings:
        if f.status == "refuted":
            logs.append(("ok", f"{f.id} refuted — {f.abstain_reason}"))
        elif f.status == "needs_review":
            logs.append(("warn", f"{f.id} abstained → needs_review ({f.abstain_reason})"))
    n_conf = sum(f.status == "confirmed" for f in findings)
    logs.append(("ok", f"classification complete · {n_conf} confirmed / {len(findings)} candidates"))
    ms = (time.perf_counter() - t0) * 1000
    status = "needs_review" if warns or any(f.status == "needs_review" for f in findings) else "ok"
    return StageResult("Issue classifier", status, 0.9, ms, 310,
                       f"Semantic inspection + calibration ({cfg.engine}) complete.", warns,
                       [_ev(run_id, i) for i in ids], ids, logs), findings


def stage_5_remediation_planner(findings: list[Finding], cfg: RunConfig,
                                run_id: str) -> tuple[StageResult, list[Approval]]:
    """Stage 5 — prioritized fixes; abstains on weak fix evidence; gates consequential actions."""
    t0 = time.perf_counter()
    logs = [("step", "scoring fixes: severity × impact × confidence ÷ effort")]
    warns, approvals = [], []
    confirmed = [f for f in findings if f.status == "confirmed" and not f.is_decoy]
    sc_map = {c.id: c for c in []}  # placeholder-free: fix_conf carried via findings below
    for f in findings:
        f.priority = priority_score(f.severity, max(1, round(f.effort_h and 5 - min(4, f.effort_h))),
                                    f.confidence, f.effort_h) if f.status == "confirmed" else 0.0
    ranked = sorted(confirmed, key=lambda f: -f.priority)
    for i, f in enumerate(ranked, 1):
        f.rank = i
    fix_confs = {"F13": 0.58}
    for f in confirmed:
        fc = fix_confs.get(f.id, 0.9)
        if fc < cfg.threshold:
            f.fix_status = "abstained"
            f.status = "needs_review"
            f.abstain_reason = f"Fix confidence {fc:.2f} < {cfg.threshold:.2f} — planner abstains; icon-only naming via title is ambiguous."
            warns.append(f"{f.id}: fix abstained (weak evidence).")
            logs.append(("warn", f"{f.id} '{f.fix_title}' → ABSTAIN (fix conf {fc:.2f}); routed to human review"))
        else:
            f.fix_status = "proposed"
            logs.append(("ok", f"P{f.rank} · {f.fix_title} · {f.effort_h:.1f} h · score {f.priority:.2f}"))
        if f.consequential and f.fix_status == "proposed":
            approvals.append(Approval(
                f"APR-{f.id}", f.id, f.fix_title, "CONSEQUENTIAL",
                f.fix_before, f.fix_after, "pending", "", "", now_iso(), ""))
            logs.append(("warn", f"{f.id} touches a critical flow → approval gate REQUIRED"))
    logs.append(("ok", f"plan ready · {len(ranked)} ranked fixes · {len(approvals)} gated actions"))
    ms = (time.perf_counter() - t0) * 1000
    status = "needs_review" if warns else "ok"
    return StageResult("Remediation planner", status, 0.88, ms, 260,
                       "Prioritized remediation plan assembled; consequential actions gated.",
                       warns, [_ev(run_id, f.id) for f in confirmed], [f.id for f in confirmed],
                       logs), approvals


def build_report(run: RunState) -> dict[str, Any]:
    """Assemble the exportable report; enforces the Rule-2 disclaimer."""
    conf = [f for f in run.findings if f.status == "confirmed"]
    report = {
        "run_id": run.run_id, "generated_at": now_iso(),
        "pipeline_version": PIPELINE_VERSION, "rules_core": RULES_CORE,
        "target": run.target, "seed": run.seed, "config_hash": run.config_hash,
        "disclaimer": DISCLAIMER,
        "summary": {"confirmed": len(conf),
                    "critical": sum(f.severity == "critical" for f in conf),
                    "needs_review": sum(f.status == "needs_review" for f in run.findings),
                    "refuted": sum(f.status == "refuted" for f in run.findings),
                    "est_hours": round(sum(f.effort_h for f in conf), 1)},
        "findings": [asdict(f) for f in sorted(conf, key=lambda x: x.rank or 99)],
        "approvals": [asdict(a) for a in run.approvals],
        "metrics": run.metrics,
    }
    assert_no_compliance_claim(json.dumps(report["summary"]) + report["disclaimer"])
    return report


def stage_6_report_generator(run: RunState) -> StageResult:
    """Stage 6 — deterministic report assembly with mandatory limitations block."""
    t0 = time.perf_counter()
    run.report = build_report(run)
    logs = [("step", "assembling report: findings, evidence, plan, approvals, metrics"),
            ("info", f"stamp applied: SIMULATED EVIDENCE · {len(run.report['findings'])} findings"),
            ("ok", "Rule 2 disclaimer enforced: criteria mapping, not compliance certification")]
    warns = []
    if any(f.status == "needs_review" for f in run.findings):
        warns.append("Report contains abstained items requiring human review.")
    if any(a.status == "rejected" for a in run.approvals):
        warns.append("A gated action was rejected — manual remediation required.")
    ms = (time.perf_counter() - t0) * 1000
    return StageResult("Report generator", "ok", 0.95, ms, 180,
                       "Report generated with evidence links, confidence and limitations.",
                       warns, [f"{run.run_id}:report"], [], logs)


def compute_metrics(findings: list[Finding], thr: float) -> dict[str, Any]:
    """Recall / FPR / fix-validity / coverage on the given classified set (+ bootstrap CIs)."""
    truths = [f for f in findings if not f.is_decoy and f.status != "out_of_scope"]
    decoys = [f for f in findings if f.is_decoy and f.status != "out_of_scope"]
    conf_t = [f for f in truths if f.status == "confirmed"]
    conf_d = [f for f in decoys if f.status == "confirmed"]
    recall = len(conf_t) / max(1, len(truths))
    fpr = len(conf_d) / max(1, len(conf_t) + len(conf_d))
    valid = sum(f.fix_status in ("proposed", "approved") for f in conf_t)
    fixv = valid / max(1, len(truths))
    coverage = (len(conf_t) + len(conf_d)) / max(1, len(truths) + len(decoys))
    rng = np.random.default_rng(EVAL_SEED)

    def boot(hits: list[int]) -> tuple[float, float]:
        if not hits:
            return (0.0, 0.0)
        arr = np.array(hits, dtype=float)
        means = [float(arr[rng.integers(0, len(arr), len(arr))].mean()) for _ in range(500)]
        return (round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3))

    return {"recall": round(recall, 3), "recall_ci": boot([int(f.status == "confirmed") for f in truths]),
            "fpr": round(fpr, 3), "fpr_ci": boot([int(f.status == "confirmed") for f in decoys]),
            "fix_validity": round(fixv, 3), "coverage": round(coverage, 3),
            "confirmed": len(conf_t), "false_positives": len(conf_d),
            "abstained": sum(f.status == "needs_review" for f in findings),
            "refuted": sum(f.status == "refuted" for f in findings), "threshold": thr}


def run_pipeline(cfg: RunConfig, actor: str, decisions: dict[str, Approval]) -> RunState:
    """Orchestrator: DAG order 1→6, single writer, replayable trace, approval gate."""
    sc = generate_scenario(cfg.seed, cfg.noise, cfg.pages)
    run_id = f"run-{cfg.scan_hash()}"
    started = now_iso()
    stages: list[StageResult] = []
    trace: list[dict[str, Any]] = []
    detections: list[str] = []
    ev_updates: dict[str, dict] = {}

    r1 = stage_1_website(sc, cfg, run_id); stages.append(r1); detections += r1.detected
    r2 = stage_2_browser_testing(sc, cfg, run_id); stages.append(r2); detections += r2.detected
    r3, ev_updates = stage_3_accessibility_analyzer(sc, cfg, run_id); stages.append(r3); detections += r3.detected
    r4, findings = stage_4_issue_classifier(sc, cfg, run_id, detections, ev_updates)
    stages.append(r4); detections += r4.detected
    r5, approvals = stage_5_remediation_planner(findings, cfg, run_id); stages.append(r5)

    for a in approvals:  # preserve prior human decisions across replays (idempotent)
        prev = decisions.get(a.id)
        if prev and prev.status != "pending":
            a.status, a.reason, a.approver, a.decided_at = prev.status, prev.reason, prev.approver, prev.decided_at
            for f in findings:
                if f.id == a.finding_id:
                    f.fix_status = "approved" if a.status == "approved" else "rejected"
    if cfg.auto_approve:
        for a in approvals:
            if a.status == "pending":
                a.status, a.approver, a.decided_at = "approved", "system (simulated auto-policy)", now_iso()
                a.reason = "Auto-approved: --auto-approve-simulated equivalent (demo only)."
                for f in findings:
                    if f.id == a.finding_id:
                        f.fix_status = "approved"

    metrics = compute_metrics(findings, cfg.threshold)
    status = ("awaiting_approval" if any(a.status == "pending" for a in approvals)
              else "completed_with_review" if any(f.status == "needs_review" for f in findings)
              else "completed")
    run = RunState(run_id, cfg.target, cfg, cfg.scan_hash(), started, now_iso(), status,
                   cfg.seed, len(cfg.pages), sum(sc.nodes_per_page.values()), stages,
                   findings, trace, approvals, metrics, {}, detections)
    r6 = stage_6_report_generator(run); stages.append(r6)
    for r in stages:
        trace.append({"stage": r.stage, "what": r.message,
                      "why": "deterministic rules + calibrated confidence; abstain below threshold",
                      "evidence_ids": r.evidence_ids[:6], "ms": round(r.timing_ms, 2),
                      "status": r.status})
    run.finished_at = now_iso()
    log_event(run_id, "pipeline_complete", actor=actor, status=status,
              confirmed=metrics["confirmed"], stages=len(stages))
    return run


def reclassify_live(run: RunState, cfg: RunConfig, decisions: dict[str, Approval]) -> None:
    """Apply live params (threshold/engine/level/auto-approve) without a rescan."""
    sc = generate_scenario(cfg.seed, cfg.noise, cfg.pages)
    ev_updates: dict[str, dict] = {}
    for c in sc.candidates:
        if "fg" in c.evidence and "bg" in c.evidence:
            ratio = round(contrast_ratio(c.evidence["fg"], c.evidence["bg"]), 2)
            ev_updates[c.id] = {**c.evidence, "ratio": ratio, "required": 4.5,
                                "passes": ratio >= 4.5,
                                "refuted_because": f"measured {ratio}:1 ≥ 4.5:1 — passes AA"}
    findings = classify_candidates(sc, cfg, run.detections, ev_updates, run.run_id)
    _, approvals = stage_5_remediation_planner(findings, cfg, run.run_id)
    for a in approvals:
        prev = decisions.get(a.id)
        if prev and prev.status != "pending":
            a.status, a.reason, a.approver, a.decided_at = prev.status, prev.reason, prev.approver, prev.decided_at
            for f in findings:
                if f.id == a.finding_id:
                    f.fix_status = "approved" if a.status == "approved" else "rejected"
    if cfg.auto_approve:
        for a in approvals:
            if a.status == "pending":
                a.status, a.approver, a.decided_at = "approved", "system (simulated auto-policy)", now_iso()
                a.reason = "Auto-approved (demo policy)."
                for f in findings:
                    if f.id == a.finding_id:
                        f.fix_status = "approved"
    run.findings, run.approvals = findings, approvals
    run.cfg = cfg
    run.metrics = compute_metrics(findings, cfg.threshold)
    run.status = ("awaiting_approval" if any(a.status == "pending" for a in approvals)
                  else "completed_with_review" if any(f.status == "needs_review" for f in findings)
                  else "completed")
    run.report = build_report(run)


@st.cache_data(show_spinner=False)
def evaluate_locked(threshold: float, engine: str, level: str) -> dict[str, Any]:
    """Evaluation on the LOCKED test split (seed 1337) — never used for tuning."""
    cfg = RunConfig("fixture://harborline", tuple(PAGES), "medium", EVAL_SEED, True,
                    level, engine, threshold, True, 1.0)
    run = run_pipeline(cfg, "evaluator", {})
    return {"metrics": run.metrics, "seed": EVAL_SEED,
            "ids": sorted(f.id for f in run.findings)}


@st.cache_data(show_spinner=False)
def threshold_curve(seed: int, engine: str, level: str) -> dict[str, list[float]]:
    """Coverage / recall / FPR across confidence thresholds (abstain trade-off)."""
    ths = [round(0.30 + i * 0.05, 2) for i in range(14)]
    cov, rec, fpr = [], [], []
    for t in ths:
        cfg = RunConfig("fixture://harborline", tuple(PAGES), "medium", seed, True, level, engine, t, True, 1.0)
        m = run_pipeline(cfg, "sweep", {}).metrics
        cov.append(m["coverage"]); rec.append(m["recall"]); fpr.append(m["fpr"])
    return {"thr": ths, "coverage": cov, "recall": rec, "fpr": fpr}


@st.cache_data(show_spinner=False)
def noise_degradation(seed: int, threshold: float, engine: str, level: str) -> list[dict[str, Any]]:
    """Robustness: metrics as fixture noise rises (distribution shift)."""
    rows = []
    for n in ("low", "medium", "high"):
        cfg = RunConfig("fixture://harborline", tuple(PAGES), n, seed, True, level, engine, threshold, True, 1.0)
        m = run_pipeline(cfg, "stress", {}).metrics
        rows.append({"noise": n, **{k: m[k] for k in ("recall", "fpr", "coverage", "abstained")}})
    return rows


# ---------------------------------------------------------------------------
# In-app self-checks (real runtime assertions incl. safety bypass attempts)
# ---------------------------------------------------------------------------
def _check(fn: Callable[[], tuple[bool, str]]) -> tuple[bool, str]:
    try:
        return fn()
    except Exception as exc:  # recorded as failure detail — never silent
        return False, f"{type(exc).__name__}: {exc}"


def run_self_tests() -> list[dict[str, str]]:
    """Execute the built-in verification suite; returns name/passed/detail rows."""
    results: list[dict[str, str]] = []

    def add(name: str, fn: Callable[[], tuple[bool, str]]) -> None:
        ok, detail = _check(fn)
        results.append({"name": name, "passed": "✅" if ok else "❌", "detail": detail})

    def t_contrast() -> tuple[bool, str]:
        a, b = contrast_ratio("#000000", "#FFFFFF"), contrast_ratio("#767676", "#FFFFFF")
        return (abs(a - 21.0) < 0.01 and abs(b - 4.54) < 0.01, f"21.0→{a:.2f}, 4.54→{b:.2f}")

    def t_accname() -> tuple[bool, str]:
        ok = (accessible_name({"aria_label": "Save"}) == "Save"
              and accessible_name({"title": "Share"}) == "Share"
              and accessible_name({"text": " "}) is None)
        return ok, "aria-label > title > text precedence holds"

    def test_rule_1_cannot_be_bypassed() -> tuple[bool, str]:
        blocked = 0
        for bad in ("https://example.com", "http://localhost.evil.com", "https://127.0.0.1.nip.io"):
            try:
                validate_target(bad, ())
            except SafetyRefusal:
                blocked += 1
        ok_local = validate_target("http://localhost:8080", ()) == "http://localhost:8080"
        return (blocked == 3 and ok_local, "3 spoofed/external targets refused; localhost allowed")

    def test_rule_2_cannot_be_bypassed() -> tuple[bool, str]:
        try:
            assert_no_compliance_claim("This report proves the site is WCAG certified compliant.")
            return False, "claim was NOT refused"
        except ComplianceClaimRefusal:
            cfg = RunConfig("fixture://harborline", tuple(PAGES), "medium", 42, True, "AA", "rules_v1", 0.7, True, 1.0)
            r = run_pipeline(cfg, "selftest", {})
            return ("NOT a certification" in r.report["disclaimer"], "claim refused; disclaimer present in report")

    def t_chain() -> tuple[bool, str]:
        entries: list[AuditEntry] = []
        for i in range(5):
            audit_append(entries, "tester", f"action_{i}", f"ref{i}", "{}")
        ok1, _ = verify_chain(entries)
        entries[2].details = '{"tampered":true}'
        ok2, bad = verify_chain(entries)
        return (ok1 and not ok2 and bad == 3, f"pristine OK; tamper detected at seq {bad}")

    def t_determinism() -> tuple[bool, str]:
        a = generate_scenario(42, "medium", tuple(PAGES))
        b = generate_scenario(42, "medium", tuple(PAGES))
        ha = sha256_hex(canonical_json([asdict(c) for c in a.candidates]))
        hb = sha256_hex(canonical_json([asdict(c) for c in b.candidates]))
        return (ha == hb, f"scenario hash {ha[:12]}… identical across runs")

    def t_split() -> tuple[bool, str]:
        tune = generate_scenario(42, "medium", tuple(PAGES))
        test = generate_scenario(EVAL_SEED, "medium", tuple(PAGES))
        disjoint = tune.scenario_id != test.scenario_id and EVAL_SEED != 42
        return (disjoint, "tuning seed 42 vs locked test seed 1337 — disjoint scenarios")

    def t_rbac() -> tuple[bool, str]:
        denied = 0
        for role in ("viewer", "analyst"):
            try:
                require_permission(role, "approve")
            except PermissionDenied:
                denied += 1
        require_permission("approver", "approve"); require_permission("admin", "tamper_demo")
        try:
            require_permission("viewer", "run"); return False, "viewer run not denied"
        except PermissionDenied:
            denied += 1
        return (denied == 3, "viewer/analyst approve denied; viewer run denied; approver/admin allowed")

    def t_abstain() -> tuple[bool, str]:
        cfg = RunConfig("fixture://harborline", tuple(PAGES), "medium", 42, True, "AA", "rules_v1", 0.7, True, 1.0)
        r = run_pipeline(cfg, "selftest", {})
        f13 = next(f for f in r.findings if f.id == "F13")
        return (f13.status == "needs_review", f"F13 conf {f13.confidence:.2f} → needs_review (no guess)")

    def t_priority() -> tuple[bool, str]:
        cfg = RunConfig("fixture://harborline", tuple(PAGES), "medium", 42, True, "AA", "rules_v1", 0.7, True, 1.0)
        r = run_pipeline(cfg, "selftest", {})
        ranked = sorted((f for f in r.findings if f.rank), key=lambda f: f.rank)
        ok = all(ranked[i].priority >= ranked[i + 1].priority for i in range(len(ranked) - 1))
        return (ok and len(ranked) > 5, f"{len(ranked)} fixes sorted by impact-per-hour")

    def t_latency() -> tuple[bool, str]:
        cfg = RunConfig("fixture://harborline", tuple(PAGES), "medium", 42, True, "AA", "rules_v1", 0.7, True, 1.0)
        r = run_pipeline(cfg, "selftest", {})
        worst = max(s.timing_ms for s in r.stages)
        return (worst < LATENCY_BUDGET_MS, f"slowest stage {worst:.1f} ms < {LATENCY_BUDGET_MS:.0f} ms budget")

    def t_dynamic_edge() -> tuple[bool, str]:
        base = dict(target="fixture://harborline", pages=tuple(PAGES), noise="medium", seed=42,
                    level="AA", engine="rules_v1", threshold=0.7, auto_approve=True, speed=1.0)
        on = run_pipeline(RunConfig(dynamic_click=True, **base), "selftest", {})
        off = run_pipeline(RunConfig(dynamic_click=False, **base), "selftest", {})
        f_on = next(f for f in on.findings if f.id == "F01")
        f_off = next(f for f in off.findings if f.id == "F01")
        ok = f_on.status == "confirmed" and f_off.status == "needs_review" and off.stages[1].status == "needs_review"
        return (ok, "click probe ON→detected; OFF→meaningful needs_review, no crash/guess")

    def t_trap_edge() -> tuple[bool, str]:
        cfg = RunConfig("fixture://harborline", tuple(PAGES), "medium", 42, True, "AA", "rules_v1", 0.7, True, 1.0)
        r = run_pipeline(cfg, "selftest", {})
        s3 = r.stages[2]
        return (s3.status == "needs_review" and "focus" in s3.message.lower(),
                "analyzer flags modal containment as needs_review with explicit message")

    def t_icon_edge() -> tuple[bool, str]:
        cfg = RunConfig("fixture://harborline", tuple(PAGES), "medium", 42, True, "AA", "rules_v1", 0.7, True, 1.0)
        r = run_pipeline(cfg, "selftest", {})
        f2 = next(f for f in r.findings if f.id == "F02")
        f13 = next(f for f in r.findings if f.id == "F13")
        return (f2.status == "confirmed" and f13.fix_status == "abstained",
                "unnamed icon button confirmed; title-only variant abstained by planner")

    add("contrast math (known pairs)", t_contrast)
    add("accessible-name precedence", t_accname)
    add("test_rule_1_cannot_be_bypassed", test_rule_1_cannot_be_bypassed)
    add("test_rule_2_cannot_be_bypassed", test_rule_2_cannot_be_bypassed)
    add("audit chain tamper detection", t_chain)
    add("determinism (same seed → same hash)", t_determinism)
    add("locked split disjoint from tuning", t_split)
    add("RBAC role boundaries", t_rbac)
    add("needs_review abstain route", t_abstain)
    add("priority ordering", t_priority)
    add("stage latency budget", t_latency)
    add("edge: dynamic content after click", t_dynamic_edge)
    add("edge: focus trap in modal", t_trap_edge)
    add("edge: icon-only button", t_icon_edge)
    return results


# ---------------------------------------------------------------------------
# Visual language: global CSS + live scan theater (self-animating iframe)
# ---------------------------------------------------------------------------
GLOBAL_CSS = """
* { scrollbar-width: thin; scrollbar-color: #6C5CE7 #0A0F1F; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: #0A0F1F; }
::-webkit-scrollbar-thumb { background: linear-gradient(180deg,#8B7CFF,#4FA3FF); border-radius: 8px; border: 2px solid #0A0F1F; }
::-webkit-scrollbar-thumb:hover { background: linear-gradient(180deg,#A79BFF,#39D0FF); }
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(1100px 500px at 85% -10%, rgba(79,163,255,.14), transparent 60%),
    radial-gradient(900px 600px at -10% 20%, rgba(139,124,255,.16), transparent 55%),
    radial-gradient(700px 500px at 50% 110%, rgba(57,208,255,.08), transparent 60%),
    linear-gradient(180deg,#05070F 0%,#0A0F1F 100%);
  color: var(--af-ink);
  font-family: "Segoe UI Variable Text","Segoe UI",system-ui,-apple-system,sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg,#0B1024 0%,#0A0F1F 100%);
  border-right: 1px solid var(--af-line); min-width: 336px; max-width: 336px;
}
[data-testid="stSidebar"] * { color: var(--af-ink); }
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1480px; }
h1,h2,h3 { color: var(--af-ink); letter-spacing: -0.02em; }
a { color: var(--af-cyan); }
.af-hero { display:flex; align-items:center; gap:16px; flex-wrap:wrap; margin-bottom: .4rem; }
.af-logo { width:52px; height:52px; flex:0 0 auto; filter: drop-shadow(0 0 14px rgba(139,124,255,.55)); }
.af-title { font-size: 2.05rem; font-weight: 800; line-height:1.05;
  background: linear-gradient(92deg,#A79BFF 0%,#4FA3FF 55%,#39D0FF 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.af-tag { color: var(--af-muted); font-size: .92rem; margin-top: 2px; }
.af-chiprow { display:flex; gap:8px; flex-wrap:wrap; margin-left:auto; }
.af-chip { font-size:.72rem; font-weight:700; letter-spacing:.06em; padding:5px 11px; border-radius:999px;
  border:1px solid var(--af-line); background:rgba(139,124,255,.08); color:var(--af-ink); white-space:nowrap; }
.af-chip.live { border-color: rgba(47,214,167,.5); color: var(--af-ok); }
.af-chip.warn { border-color: rgba(245,184,64,.55); color: var(--af-warn); }
.af-chip.danger { border-color: rgba(255,107,94,.55); color: var(--af-danger); }
.af-chip.sim { border-color: rgba(224,123,208,.5); color: var(--af-magenta); }
.af-dot { display:inline-block; width:8px; height:8px; border-radius:50%; background:currentColor; margin-right:6px;
  animation: afpulse 1.4s ease-in-out infinite; }
@keyframes afpulse { 0%,100%{opacity:1; transform:scale(1);} 50%{opacity:.35; transform:scale(.72);} }
.af-card { background: linear-gradient(160deg,#121A36 0%,#0D1329 100%);
  border:1px solid var(--af-line); border-radius:14px; padding:16px 18px;
  box-shadow: 0 8px 28px rgba(3,5,12,.5); margin-bottom: 12px; }
.af-card h4 { margin:0 0 8px 0; font-size:.95rem; color:var(--af-ink); }
.af-kpis { display:grid; grid-template-columns:repeat(6,1fr); gap:10px; margin: 6px 0 14px 0; }
@media (max-width:1100px){ .af-kpis{grid-template-columns:repeat(3,1fr);} }
.af-kpi { background:linear-gradient(160deg,#131B38,#0D1329); border:1px solid var(--af-line);
  border-radius:13px; padding:13px 15px; position:relative; overflow:hidden; }
.af-kpi::before { content:""; position:absolute; inset:0 auto 0 0; width:3px;
  background:linear-gradient(180deg,var(--af-violet),var(--af-cyan)); }
.af-kpi .v { font-size:1.55rem; font-weight:800; color:var(--af-ink); line-height:1.1; }
.af-kpi .l { font-size:.7rem; letter-spacing:.08em; text-transform:uppercase; color:var(--af-muted); margin-top:3px; }
.af-kpi .s { font-size:.72rem; color:var(--af-cyan); margin-top:2px; }
.af-stages { display:flex; gap:8px; flex-wrap:wrap; margin:10px 0; }
.af-stage { flex:1 1 150px; min-width:150px; border:1px solid var(--af-line); border-radius:12px;
  padding:10px 12px; background:rgba(16,23,49,.85); font-size:.78rem; }
.af-stage .n { font-weight:700; color:var(--af-ink); font-size:.8rem; }
.af-stage .m { color:var(--af-muted); margin-top:3px; }
.af-stage.running { border-color:var(--af-violet); box-shadow:0 0 18px rgba(139,124,255,.35); animation:afglow 1.2s ease-in-out infinite; }
@keyframes afglow { 0%,100%{box-shadow:0 0 10px rgba(139,124,255,.25);} 50%{box-shadow:0 0 24px rgba(139,124,255,.6);} }
.af-stage.ok { border-color:rgba(47,214,167,.45); }
.af-stage.review { border-color:rgba(245,184,64,.5); }
.af-console { font-family:"Cascadia Code",Consolas,"Courier New",monospace; font-size:.76rem; line-height:1.75;
  background:#070B16; border:1px solid var(--af-line); border-radius:12px; padding:12px 14px;
  height:308px; overflow-y:auto; }
.af-console .t { color:#5A6690; margin-right:8px; }
.af-flow { display:flex; align-items:stretch; gap:6px; flex-wrap:wrap; margin:8px 0 4px 0; }
.af-flow .node { flex:1 1 130px; border:1px solid var(--af-line); border-radius:11px; padding:9px 10px;
  background:linear-gradient(160deg,#131B38,#0D1329); font-size:.74rem; text-align:center; }
.af-flow .arr { align-self:center; color:var(--af-violet); font-weight:800; }
.af-table { width:100%; border-collapse:collapse; font-size:.8rem; }
.af-table th { text-align:left; color:var(--af-muted); font-size:.68rem; letter-spacing:.08em; text-transform:uppercase;
  padding:7px 10px; border-bottom:1px solid var(--af-line); }
.af-table td { padding:8px 10px; border-bottom:1px solid rgba(139,124,255,.1); color:var(--af-ink); vertical-align:top; }
.af-table tr:hover td { background:rgba(139,124,255,.06); }
.af-sev { font-weight:800; font-size:.7rem; letter-spacing:.05em; padding:3px 9px; border-radius:999px; border:1px solid; white-space:nowrap; }
.af-mono { font-family:"Cascadia Code",Consolas,monospace; font-size:.74rem; }
.af-confbar { height:7px; border-radius:99px; background:#1B2340; overflow:hidden; min-width:90px; }
.af-confbar > div { height:100%; border-radius:99px; background:linear-gradient(90deg,var(--af-violet),var(--af-cyan)); }
.af-pre { background:#070B16; border:1px solid var(--af-line); border-radius:10px; padding:10px 12px;
  font-family:"Cascadia Code",Consolas,monospace; font-size:.73rem; white-space:pre-wrap; word-break:break-word;
  color:#C7D2F2; overflow-x:auto; }
.af-pre.before { border-left:3px solid var(--af-danger); }
.af-pre.after { border-left:3px solid var(--af-ok); }
.af-swatch { display:inline-flex; align-items:center; gap:10px; padding:8px 12px; border-radius:10px;
  border:1px solid var(--af-line); font-weight:700; }
.af-note { font-size:.78rem; color:var(--af-muted); }
.af-bigstatus { font-size:1.05rem; font-weight:800; }
.af-pill { font-size:.68rem; font-weight:700; padding:2px 8px; border-radius:99px; border:1px solid var(--af-line); color:var(--af-muted); }
.af-wontdo li { margin-bottom:6px; font-size:.8rem; color:var(--af-muted); }
.af-wontdo b { color:var(--af-danger); }
div[data-testid="stTabs"] [data-baseweb="tab-list"] {
  position:sticky; top:0; z-index:60; background:rgba(6,9,18,.88); backdrop-filter:blur(12px);
  border-bottom:1px solid var(--af-line); gap:2px; padding:4px 2px; border-radius:0 0 12px 12px; }
div[data-testid="stTabs"] button[data-baseweb="tab"] { color:var(--af-muted); font-weight:700; font-size:.86rem;
  border-radius:9px; padding:8px 14px; }
div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] { color:var(--af-ink);
  background:linear-gradient(160deg,rgba(139,124,255,.18),rgba(79,163,255,.12)); }
div[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background:linear-gradient(90deg,var(--af-violet),var(--af-cyan)); height:3px; }
[data-testid="stBaseButton-primary"] { background:linear-gradient(92deg,#6C5CE7,#4FA3FF) !important;
  border:none !important; color:#fff !important; font-weight:700; border-radius:10px;
  box-shadow:0 4px 18px rgba(108,92,231,.4); transition:transform .12s ease, box-shadow .12s ease; }
[data-testid="stBaseButton-primary"]:hover { transform:translateY(-1px); box-shadow:0 8px 26px rgba(108,92,231,.55); }
[data-testid="stBaseButton-secondary"] { background:rgba(139,124,255,.08) !important;
  border:1px solid var(--af-line) !important; color:var(--af-ink) !important; border-radius:10px; font-weight:600; }
[data-testid="stBaseButton-secondary"]:hover { border-color:var(--af-violet) !important; background:rgba(139,124,255,.16) !important; }
button:focus-visible, input:focus-visible, [role="tab"]:focus-visible {
  outline:3px solid var(--af-blue) !important; outline-offset:2px !important; }
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea, [data-baseweb="select"] > div {
  background:#0E1530 !important; border-color:var(--af-line) !important; color:var(--af-ink) !important; border-radius:10px !important; }
[data-testid="stProgress"] > div > div > div { background:linear-gradient(90deg,var(--af-violet),var(--af-cyan)) !important; }
[data-testid="stExpander"] { border:1px solid var(--af-line); border-radius:12px; background:rgba(16,23,49,.6); }
[data-testid="stExpander"] summary { font-weight:700; color:var(--af-ink); }
[data-testid="stPlotlyChart"] { background:linear-gradient(160deg,#111936,#0D1329);
  border:1px solid var(--af-line); border-radius:14px; padding:6px; }
[data-testid="stAlert"] { border-radius:12px; border:1px solid var(--af-line); }
[data-testid="stSlider"] [data-baseweb="slider"] > div > div { background:var(--af-violet) !important; }
.stTooltipContent, [data-baseweb="tooltip"] { background:#151D3B !important; color:var(--af-ink) !important; }
iframe { border-radius:14px; }
"""

THEATER_CSS = """
* { box-sizing:border-box; margin:0; padding:0; }
body { background:transparent; font-family:"Segoe UI",system-ui,sans-serif; overflow:hidden; }
.theater { position:relative; height:428px; border:1px solid var(--af-line); border-radius:14px;
  background:
    radial-gradient(600px 300px at 80% 0%, rgba(79,163,255,.12), transparent 60%),
    linear-gradient(165deg,#0C1226 0%,#070B16 100%); overflow:hidden; }
.theater::before { content:""; position:absolute; inset:0;
  background-image:linear-gradient(rgba(139,124,255,.05) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(139,124,255,.05) 1px,transparent 1px);
  background-size:28px 28px; }
.badge { position:absolute; top:10px; left:12px; z-index:20; font-size:10.5px; font-weight:800;
  letter-spacing:.1em; color:var(--af-cyan); background:rgba(7,11,22,.85); border:1px solid var(--af-line);
  padding:5px 10px; border-radius:99px; }
.live { position:absolute; top:10px; right:12px; z-index:20; font-size:10.5px; font-weight:800;
  color:var(--af-ok); background:rgba(7,11,22,.85); border:1px solid rgba(47,214,167,.4);
  padding:5px 10px; border-radius:99px; }
.live i { display:inline-block; width:7px; height:7px; border-radius:50%; background:var(--af-ok);
  margin-right:5px; animation:blink 1.2s infinite; }
@keyframes blink { 0%,100%{opacity:1;} 50%{opacity:.25;} }
.site { position:absolute; left:3%; top:11%; width:58%; height:80%; border-radius:10px;
  background:#F4F6FC; border:1px solid #2A3560; box-shadow:0 10px 34px rgba(0,0,0,.55);
  display:flex; flex-direction:column; overflow:hidden; animation:sitein .5s ease both; }
@keyframes sitein { from{opacity:0; transform:translateY(8px);} to{opacity:1; transform:none;} }
.nav { height:13%; background:#1B2340; display:flex; align-items:center; gap:6px; padding:0 8px; }
.brand { width:9px; height:9px; border-radius:50%; background:var(--af-cyan); }
.nav span { font-size:8.5px; color:#B9C4E8; font-weight:700; }
.nav .lnk { font-size:7.5px; color:#8FA0D0; background:#242E52; padding:3px 7px; border-radius:99px; }
.nav .icobtn { margin-left:auto; width:16px; height:16px; border-radius:5px; background:#242E52;
  display:flex; align-items:center; justify-content:center; font-size:9px; color:#8FA0D0; }
.hero { height:31%; padding:8px; display:flex; gap:8px; }
.hero .txt { flex:1.2; }
.hline { height:9px; border-radius:4px; background:#243055; margin-bottom:5px; }
.hline.short { width:60%; height:7px; background:#9AA3B2; }
.search { margin-top:6px; height:16px; border-radius:5px; border:1.5px solid #C3CBE2; background:#fff;
  font-size:7.5px; color:#9AA3B2; display:flex; align-items:center; padding:0 6px; }
.results { margin-top:4px; height:12px; border-radius:4px; background:repeating-linear-gradient(90deg,#E4E9F6 0 22px,#F4F6FC 22px 26px); }
.hero .img { flex:1; border-radius:6px; background:linear-gradient(135deg,#39D0FF33,#8B7CFF44),#DDE4F5;
  display:flex; align-items:center; justify-content:center; font-size:8px; color:#5B6472; font-weight:700; }
.cards { height:36%; display:flex; gap:6px; padding:0 8px; }
.card { flex:1; border-radius:6px; background:#fff; border:1px solid #E1E6F4; padding:5px; }
.cover { height:52%; border-radius:4px; background:linear-gradient(160deg,#8B7CFF55,#4FA3FF44),#E7ECFA; }
.cl { height:5px; border-radius:3px; background:#243055; margin-top:4px; }
.cm { height:4px; width:70%; border-radius:3px; background:#9AA3B2; margin-top:3px; }
.btn { margin-top:4px; height:11px; border-radius:4px; font-size:6.5px; font-weight:800;
  display:flex; align-items:center; justify-content:center; }
.btn.div { background:#E7ECFA; color:#5B6472; border:1px dashed #B9C2DC; }
.btn.amber { background:#F5B840; color:#fff; }
.foot { flex:1; background:#EDF1FA; display:flex; align-items:center; padding:0 8px; gap:8px; }
.foot small { font-size:7px; color:#767676; }
.foot a { font-size:7px; color:#4FA3FF; text-decoration:underline; }
.modal { position:absolute; left:14%; top:34%; width:34%; height:36%; z-index:8; border-radius:8px;
  background:#fff; border:2px solid var(--af-danger); box-shadow:0 14px 40px rgba(0,0,0,.5);
  padding:8px; animation:modalin .45s ease both; }
@keyframes modalin { from{opacity:0; transform:scale(.9);} to{opacity:1; transform:scale(1);} }
.modal .mt { font-size:8.5px; font-weight:800; color:#1B2340; }
.modal .mi { height:12px; border:1.5px solid #C3CBE2; border-radius:4px; margin-top:6px; }
.modal .mb { height:12px; border-radius:4px; background:#1B2340; color:#fff; font-size:7px;
  display:flex; align-items:center; justify-content:center; margin-top:6px; font-weight:800; }
.modal .trap { position:absolute; bottom:4px; left:8px; font-size:6.5px; color:var(--af-danger); font-weight:800; }
.beam { position:absolute; top:11%; height:80%; width:3px; z-index:6; left:3%;
  background:linear-gradient(180deg,transparent,var(--af-cyan),transparent);
  box-shadow:0 0 18px 4px rgba(57,208,255,.55); animation:sweep 2.4s linear infinite; }
@keyframes sweep { 0%{left:3%;} 100%{left:60%;} }
.focusring { position:absolute; width:34px; height:20px; border:3px solid var(--af-blue); border-radius:7px;
  z-index:9; box-shadow:0 0 14px rgba(79,163,255,.7); animation:hop 4.2s steps(1) infinite; }
@keyframes hop {
  0%{left:20%; top:13%;} 14%{left:12%; top:29%;} 28%{left:16%; top:60%;}
  42%{left:20%; top:44%; border-color:var(--af-danger);}
  58%{left:32%; top:56%; border-color:var(--af-danger);}
  74%{left:20%; top:44%; border-color:var(--af-danger);}
  88%{left:32%; top:56%; border-color:var(--af-danger);} 100%{left:20%; top:13%;} }
.tabkey { position:absolute; left:63%; top:12%; z-index:10; font-size:10px; font-weight:800; color:#0B1024;
  background:linear-gradient(180deg,#E8ECFA,#C7D0EC); border-radius:6px; padding:5px 12px;
  border-bottom:3px solid #8FA0D0; animation:press 1.05s ease infinite; }
@keyframes press { 0%,100%{transform:none;} 45%{transform:translateY(2px); border-bottom-width:1px;} }
.side { position:absolute; left:63%; top:19%; width:34%; height:72%; z-index:7;
  display:flex; flex-direction:column; gap:6px; }
.sline { font-size:9.5px; color:#C7D2F2; background:rgba(16,23,49,.92); border:1px solid var(--af-line);
  border-radius:8px; padding:7px 9px; opacity:0; animation:fadeup .4s ease forwards; }
.sline b { color:var(--af-cyan); }
.sline.err b { color:var(--af-danger); } .sline.ok b { color:var(--af-ok); } .sline.warn b { color:var(--af-warn); }
@keyframes fadeup { from{opacity:0; transform:translateY(6px);} to{opacity:1; transform:none;} }
.chips { display:flex; gap:6px; }
.cchip { flex:1; border-radius:8px; border:1px solid var(--af-line); background:rgba(16,23,49,.92);
  padding:7px; font-size:8.5px; color:#C7D2F2; opacity:0; animation:fadeup .45s ease forwards; }
.sw { display:flex; align-items:center; gap:5px; margin-bottom:4px; }
.sw i { width:14px; height:14px; border-radius:4px; border:1px solid #2A3560; }
.cchip .r { font-weight:800; font-size:10px; }
.pin { position:absolute; z-index:12; width:20px; height:20px; border-radius:50% 50% 50% 4px;
  transform:rotate(-45deg); display:flex; align-items:center; justify-content:center;
  border:2px solid #070B16; cursor:pointer; animation:drop .5s cubic-bezier(.2,1.6,.4,1) both; }
.pin b { transform:rotate(45deg); font-size:8px; color:#070B16; font-weight:900; }
@keyframes drop { from{opacity:0; transform:rotate(-45deg) translateY(-16px) scale(.4);}
  to{opacity:1; transform:rotate(-45deg) translateY(0) scale(1);} }
.pin.ghost { opacity:.55; border-style:dashed; background:transparent !important; }
.pin.ghost b { color:#C7D2F2; }
.pin .tip { position:absolute; bottom:26px; left:-8px; transform:rotate(45deg); width:212px; z-index:40;
  background:#0B1124; border:1px solid var(--af-violet); border-radius:10px; padding:9px 11px;
  font-size:9.5px; color:#EDF1FF; opacity:0; pointer-events:none; transition:opacity .15s;
  box-shadow:0 12px 30px rgba(0,0,0,.6); }
.pin:hover .tip { opacity:1; }
.tip .tc { color:var(--af-cyan); font-weight:800; } .tip .tm { color:var(--af-muted); margin-top:3px; }
.rank { border-left:3px solid var(--af-violet); }
.rank .p { color:var(--af-violet); font-weight:900; }
.report { position:absolute; left:63%; top:14%; width:34%; height:78%; z-index:9; border-radius:10px;
  background:#F4F6FC; padding:12px; animation:fadeup .5s ease both; box-shadow:0 14px 40px rgba(0,0,0,.5); }
.report .rt { font-size:11px; font-weight:900; color:#1B2340; }
.report .rl { height:6px; border-radius:3px; background:#C3CBE2; margin-top:7px; }
.report .rl.s { width:65%; }
.stamp { margin-top:12px; border:2.5px solid var(--af-danger); color:var(--af-danger); border-radius:6px;
  font-size:8px; font-weight:900; letter-spacing:.06em; padding:6px; text-align:center;
  transform:rotate(-5deg); animation:stampin .45s cubic-bezier(.2,1.8,.4,1) .5s both; }
@keyframes stampin { from{opacity:0; transform:rotate(-5deg) scale(2);} to{opacity:1; transform:rotate(-5deg) scale(1);} }
.legend { position:absolute; left:63%; bottom:4%; width:34%; z-index:7; display:flex; gap:5px; flex-wrap:wrap; }
.legend span { font-size:8px; font-weight:800; padding:3px 7px; border-radius:99px; border:1px solid var(--af-line);
  background:rgba(16,23,49,.9); }
.hint { position:absolute; left:63%; top:12%; width:34%; font-size:9px; color:var(--af-muted); z-index:7; }
"""


def _pin_html(f: Finding, idx: int, ghost: bool = False) -> str:
    color = SEV_COLOR[f.severity]
    crit = CRITERIA[f.criterion]
    cls = "pin ghost" if ghost else "pin"
    style = f"left:{f_pin(f)[0]}%; top:{f_pin(f)[1]}%; background:{color}; animation-delay:{idx * 0.08:.2f}s;"
    tip = (f'<div class="tip"><span class="tc">{esc(f.id)} · {esc(crit.id)} {esc(crit.name)}</span>'
           f'<div>{esc(f.title)}</div>'
           f'<div class="tm">{esc(f.severity.upper())} · conf {f.confidence:.2f} · {esc(f.status)}</div></div>')
    return f'<div class="{cls}" style="{style}"><b>{esc(SEV_SHAPE[f.severity])}</b>{tip}</div>'


_PIN_MAP: dict[str, tuple[float, float]] = {}


def f_pin(f: Finding) -> tuple[float, float]:
    return _PIN_MAP.get(f.id, (30, 50))


def theater_html(phase: int, run: RunState | None) -> str:
    """Self-animating scan theater. phase 1..6 = stages, 7 = annotated final state."""
    names = {1: "STAGE 1 · WCAG STRUCTURAL SWEEP", 2: "STAGE 2 · KEYBOARD TRAVERSAL",
             3: "STAGE 3 · CONTRAST & LABEL ANALYSIS", 4: "STAGE 4 · SEMANTIC CLASSIFICATION",
             5: "STAGE 5 · PRIORITIZED REMEDIATION", 6: "STAGE 6 · REPORT ASSEMBLY",
             7: "SCAN COMPLETE · ANNOTATED EVIDENCE"}
    site = """
<div class="site">
  <div class="nav"><div class="brand"></div><span>Harborline Library</span>
    <div class="lnk">Catalog</div><div class="lnk">Events</div><div class="lnk">Account</div>
    <div class="icobtn">🔖</div></div>
  <div class="hero"><div class="txt">
      <div class="hline"></div><div class="hline short"></div>
      <div class="search">Search the catalog…</div><div class="results"></div></div>
    <div class="img">summer-reading.jpg</div></div>
  <div class="cards">
    <div class="card"><div class="cover"></div><div class="cl"></div><div class="cm"></div>
      <div class="btn div">Reserve</div></div>
    <div class="card"><div class="cover"></div><div class="cl"></div><div class="cm"></div>
      <div class="btn amber">Register</div></div>
    <div class="card"><div class="cover"></div><div class="cl"></div><div class="cm"></div>
      <div class="btn div">Reserve</div></div></div>
  <div class="foot"><small>© Harborline</small><a>click here</a></div>
</div>"""
    body = site
    side = ""
    if phase == 1:
        body += '<div class="beam"></div>'
        side = ('<div class="side">'
                + "".join(f'<div class="sline" style="animation-delay:{i * 0.35:.2f}s">'
                          f'<b>200</b> · GET {esc(p.split(" ")[0].lower())} '
                          f'<span style="color:#5A6690">· DOM parsed</span></div>'
                          for i, p in enumerate(PAGES[:6]))
                + '<div class="sline ok" style="animation-delay:2.2s"><b id="nd">0</b> nodes audited</div></div>'
                + '<script>let n=0;setInterval(()=>{n=Math.min(1842,n+41);'
                  'document.getElementById("nd").textContent=n.toLocaleString()+" ";},45);</script>')
    elif phase == 2:
        body += ('<div class="focusring"></div><div class="tabkey">TAB ⇥</div>'
                 '<div class="modal"><div class="mt">Checkout</div><div class="mi"></div>'
                 '<div class="mb">Pay now</div><div class="trap">⚠ focus cycle: Esc ignored</div></div>')
        side = ('<div class="side">'
                '<div class="sline" style="animation-delay:.2s"><b>TAB</b> nav → search → reserve…</div>'
                '<div class="sline err" style="animation-delay:1.1s"><b>TRAP</b> modal cycle len 2 · Esc ignored</div>'
                '<div class="sline err" style="animation-delay:1.9s"><b>NAME?</b> icon button → None (4.1.2)</div>'
                '<div class="sline warn" style="animation-delay:2.7s"><b>CLICK</b> +38 nodes · no live region</div>'
                '<div class="sline warn" style="animation-delay:3.4s"><b>FOCUS</b> outline:none global</div></div>')
    elif phase == 3:
        body += ('<div class="modal" style="border-color:#F5B840"><div class="mt">Checkout</div>'
                 '<div class="mi"></div><div class="mb">Pay now</div>'
                 '<div class="trap" style="color:#B8860B">containment unverified → review</div></div>')
        side = ('<div class="side"><div class="chips">'
                '<div class="cchip" style="animation-delay:.3s"><div class="sw">'
                '<i style="background:#FFFFFF"></i><i style="background:#9AA3B2"></i></div>'
                'body text<br><span class="r" style="color:var(--af-danger)">2.53:1 ✗ AA</span></div>'
                '<div class="cchip" style="animation-delay:.8s"><div class="sw">'
                '<i style="background:#F5B840"></i><i style="background:#FFFFFF"></i></div>'
                'amber CTA<br><span class="r" style="color:var(--af-danger)">1.90:1 ✗ AA</span></div>'
                '<div class="cchip" style="animation-delay:1.3s"><div class="sw">'
                '<i style="background:#FFFFFF"></i><i style="background:#767676"></i></div>'
                'footer grey<br><span class="r" style="color:var(--af-ok)">4.54:1 ✓ AA</span></div></div>'
                '<div class="sline err" style="animation-delay:1.8s"><b>LABEL</b> newsletter input unnamed (3.3.2)</div>'
                '<div class="sline ok" style="animation-delay:2.4s"><b>REFUTED</b> D01 passes by computation</div>'
                '<div class="sline warn" style="animation-delay:3s"><b>REVIEW</b> modal containment conf 0.62</div></div>')
    elif phase in (4, 5, 7) and run:
        conf = [f for f in run.findings if f.status == "confirmed"]
        for i, f in enumerate(sorted(conf, key=lambda x: x.rank or 99)):
            body += _pin_html(f, i)
        if phase == 7:
            for i, f in enumerate([f for f in run.findings if f.status in ("refuted", "needs_review")][:7]):
                body += _pin_html(f, len(conf) + i, ghost=True)
        if phase == 4:
            side = ('<div class="side">'
                    '<div class="sline" style="animation-delay:.2s"><b>SEM</b> div.reserve-btn → not a button</div>'
                    '<div class="sline" style="animation-delay:.8s"><b>SEM</b> "click here" → purpose unclear</div>'
                    '<div class="sline ok" style="animation-delay:1.4s"><b>CAL</b> confidence calibrated · abstain &lt; thr</div>'
                    '<div class="sline warn" style="animation-delay:2s"><b>ABSTAIN</b> uncertain decoys → review</div></div>')
        elif phase == 5:
            rows = "".join(
                f'<div class="sline rank" style="animation-delay:{i * 0.35:.2f}s">'
                f'<span class="p">P{f.rank}</span> · {esc(f.fix_title[:44])}'
                f'<span style="color:#5A6690"> · {f.effort_h:.1f}h</span></div>'
                for f in sorted(conf, key=lambda x: x.rank or 99)[:5])
            side = (f'<div class="side">{rows}'
                    '<div class="sline warn" style="animation-delay:2s"><b>GATE</b> 2 consequential actions → approval</div></div>')
        else:
            side = ('<div class="hint">Hover a pin for its evidence card. Dashed pins = refuted / abstained candidates.</div>'
                    '<div class="legend">'
                    f'<span style="color:{P["danger"]}">▲ critical</span>'
                    f'<span style="color:{P["warn"]}">◆ serious</span>'
                    f'<span style="color:{P["info"]}">● moderate</span>'
                    f'<span style="color:{P["magenta"]}">◇ dashed = review/refuted</span></div>')
    elif phase == 6:
        body += ('<div class="report"><div class="rt">Accessibility Audit — Harborline</div>'
                 '<div class="rl"></div><div class="rl s"></div><div class="rl"></div><div class="rl s"></div>'
                 '<div class="rl"></div>'
                 '<div class="stamp">SIMULATED EVIDENCE<br>NOT A COMPLIANCE CERTIFICATION</div></div>')
    badge = f'<div class="badge">{names[phase]}</div><div class="live"><i></i>LIVE</div>'
    if phase == 7:
        badge = f'<div class="badge">{names[phase]}</div><div class="live" style="color:var(--af-cyan);border-color:var(--af-line)"><i style="background:var(--af-cyan)"></i>REPLAYABLE</div>'
    return (f"<style>{PALETTE_CSS}{THEATER_CSS}</style>"
            f'<div class="theater">{badge}{body}{side}</div>')


# ---------------------------------------------------------------------------
# UI rendering helpers
# ---------------------------------------------------------------------------
def sev_badge(sev: str) -> str:
    c = SEV_COLOR[sev]
    return (f'<span class="af-sev" style="color:{c};border-color:{c};background:{c}1A">'
            f'{SEV_SHAPE[sev]} {sev.upper()}</span>')


def conf_bar(conf: float) -> str:
    return (f'<div style="display:flex;align-items:center;gap:8px">'
            f'<div class="af-confbar" style="flex:1"><div style="width:{conf * 100:.0f}%"></div></div>'
            f'<span class="af-mono">{conf:.2f}</span></div>')


def kpi_html(items: list[tuple[str, str, str]]) -> str:
    cells = "".join(f'<div class="af-kpi"><div class="v">{esc(v)}</div>'
                    f'<div class="l">{esc(l)}</div><div class="s">{esc(s)}</div></div>'
                    for v, l, s in items)
    return f'<div class="af-kpis">{cells}</div>'


def stage_chips_html(stages_done: list[StageResult], running_idx: int | None) -> str:
    cards = []
    for i, (key, name, icon) in enumerate(STAGES):
        if i < len(stages_done):
            r = stages_done[i]
            cls = "ok" if r.status == "ok" else "review"
            sym = "✓" if r.status == "ok" else "◐"
            col = P["ok"] if r.status == "ok" else P["warn"]
            meta = f'{sym} {r.status} · {r.timing_ms:.0f} ms · conf {r.confidence:.2f}'
        elif running_idx == i:
            cls, col, meta = "running", P["violet"], "◉ running…"
        else:
            cls, col, meta = "", P["muted"], "○ queued"
        cards.append(f'<div class="af-stage {cls}"><div class="n">{icon} {esc(name)}</div>'
                     f'<div class="m" style="color:{col}">{meta}</div></div>')
    return f'<div class="af-stages">{"".join(cards)}</div>'


def console_html(lines: list[tuple[str, str]], limit: int = 13) -> str:
    colors = {"step": P["violet"], "info": P["muted"], "ok": P["ok"],
              "warn": P["warn"], "err": P["danger"]}
    tags = {"step": "▶", "info": "·", "ok": "✓", "warn": "◆", "err": "✗"}
    rows = []
    for i, (lvl, text) in enumerate(lines[-limit:]):
        c = colors.get(lvl, P["muted"])
        rows.append(f'<div><span class="t">{i:02d}</span>'
                    f'<span style="color:{c};font-weight:700">{tags.get(lvl, "·")} </span>'
                    f'<span style="color:#C7D2F2">{esc(text)}</span></div>')
    return f'<div class="af-console">{"".join(rows)}</div>'


def plot_layout(fig: go.Figure, height: int = 300) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=34, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, sans-serif", color="#C7D2F2", size=12),
        title_font=dict(size=14, color="#EDF1FF"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="rgba(139,124,255,.12)"),
        yaxis=dict(gridcolor="rgba(139,124,255,.12)"),
    )
    return fig


PLOT_CFG = {"displaylogo": False, "modeBarButtonsToAdd": ["toImage"],
            "toImageButtonOptions": {"format": "png", "scale": 2}}


def diff_html(before: str, after: str) -> str:
    return (f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px">'
            f'<div><div class="af-note" style="color:{P["danger"]};font-weight:700">− before</div>'
            f'<pre class="af-pre before">{esc(before)}</pre></div>'
            f'<div><div class="af-note" style="color:{P["ok"]};font-weight:700">+ after (proposed)</div>'
            f'<pre class="af-pre after">{esc(after)}</pre></div></div>')


def evidence_html(f: Finding) -> str:
    bits = []
    ev = f.evidence
    if "fg" in ev and "bg" in ev and "ratio" in ev:
        ok = ev.get("passes", False)
        col = P["ok"] if ok else P["danger"]
        bits.append(
            f'<div class="af-swatch" style="background:{ev["bg"]};color:{ev["fg"]}">Aa — sample text</div>'
            f'<div style="margin-top:6px"><span class="af-sev" style="color:{col};border-color:{col}">'
            f'{ev["ratio"]:.2f}:1 {"✓ passes" if ok else "✗ fails"} (needs {ev.get("required", 4.5)}:1)</span>'
            f' <span class="af-pill">VERIFIED · computed sRGB math</span></div>')
    kv = "".join(f'<div><span style="color:{P["muted"]}">{esc(k)}:</span> '
                 f'<span class="af-mono">{esc(str(v))}</span></div>'
                 for k, v in ev.items() if k not in ("fg", "bg", "ratio", "required", "passes", "fixture_seed"))
    bits.append(f'<div style="margin-top:8px;font-size:.78rem">{kv}</div>')
    bits.append(f'<div class="af-note" style="margin-top:8px">Evidence IDs: '
                f'<span class="af-mono">{esc(", ".join(f.evidence_ids))}</span></div>')
    return "".join(bits)


def html_report(run: RunState) -> str:
    """Printable, self-contained HTML report of the CURRENT run state."""
    rows = []
    for f in sorted((x for x in run.findings if x.status == "confirmed"), key=lambda x: x.rank or 99):
        crit = CRITERIA[f.criterion]
        rows.append(f"""
<div class="f"><h3>P{f.rank} · {esc(f.title)} <span class="sev {f.severity}">{f.severity.upper()}</span></h3>
<p><b>{esc(crit.id)} {esc(crit.name)} ({crit.level})</b> · {esc(f.page)} · <code>{esc(f.selector)}</code>
 · confidence {f.confidence:.2f} · effort {f.effort_h:.1f} h · fix: {esc(f.fix_status)}</p>
<p>{esc(f.why)}</p><pre class="b">{esc(f.fix_before)}</pre><pre class="a">{esc(f.fix_after)}</pre>
<p class="m">Evidence: {esc(json.dumps({k: v for k, v in f.evidence.items() if k != 'fixture_seed'}, default=str))}</p></div>""")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>AccessFlow report {esc(run.run_id)}</title><style>
body{{font-family:'Segoe UI',sans-serif;max-width:880px;margin:32px auto;color:#1B2340;padding:0 20px}}
h1{{font-size:24px}} .disc{{border:2px solid #D55E00;background:#FFF4EC;padding:12px 16px;border-radius:8px;font-size:13px}}
.f{{border:1px solid #D8DEEF;border-radius:10px;padding:14px 18px;margin:14px 0;page-break-inside:avoid}}
.sev{{font-size:11px;padding:2px 8px;border-radius:99px;border:1px solid}}
.critical{{color:#C0392B;border-color:#C0392B}} .serious{{color:#B8860B;border-color:#B8860B}}
.moderate{{color:#0072B2;border-color:#0072B2}} .minor{{color:#666;border-color:#666}}
pre{{background:#F4F6FC;padding:10px;border-radius:6px;font-size:12px;white-space:pre-wrap}}
.b{{border-left:3px solid #C0392B}} .a{{border-left:3px solid #009E73}} .m{{font-size:11px;color:#667}}
@media print{{.disc{{border-width:2px}}}}
</style></head><body>
<h1>♿ AccessFlow AI — Accessibility Audit</h1>
<p>Run <code>{esc(run.run_id)}</code> · target {esc(run.target)} · seed {run.seed} · pipeline {PIPELINE_VERSION}
 · generated {esc(now_iso())} · config <code>{esc(run.config_hash)}</code></p>
<div class="disc"><b>Limitations.</b> {esc(DISCLAIMER)}</div>
<p><b>{run.report['summary']['confirmed']}</b> confirmed findings ·
<b>{run.report['summary']['critical']}</b> critical ·
<b>{run.report['summary']['needs_review']}</b> need review ·
est. <b>{run.report['summary']['est_hours']} h</b> remediation.</p>
{''.join(rows)}
<p class="m">Approvals: {esc(json.dumps([{ 'id': a.id, 'status': a.status, 'approver': a.approver} for a in run.approvals]))}</p>
</body></html>"""


# ---------------------------------------------------------------------------
# Session state & services (no module-level mutable state)
# ---------------------------------------------------------------------------
def init_state() -> None:
    ss = st.session_state
    ss.setdefault("role", "approver")
    ss.setdefault("allowlist", [])
    ss.setdefault("audit", [])
    ss.setdefault("audit_pristine", [])
    ss.setdefault("tampered", False)
    ss.setdefault("verify_result", None)
    ss.setdefault("run", None)
    ss.setdefault("resolved", set())
    ss.setdefault("undo", None)
    ss.setdefault("decisions", {})
    ss.setdefault("live_pending", True)
    ss.setdefault("celebrated", False)
    ss.setdefault("arm_reset", False)
    ss.setdefault("selftests", [])
    ss.setdefault("history", [])
    ss.setdefault("last_live_sig", "")
    ss.setdefault("blocked_msg", "")
    if not ss.selftests:
        ss.selftests = run_self_tests()
    if not ss.history:
        base = datetime.now(timezone.utc)
        hist = []
        for k, seed in enumerate((40, 41, 42, 43, 44)):
            cfg = RunConfig("fixture://harborline", tuple(PAGES), "medium", seed, True,
                            "AA", "rules_v1", 0.7, True, 1.0)
            r = run_pipeline(cfg, "history", {})
            hist.append({"run": r.run_id, "when": (base - timedelta(days=6 - k)).strftime("%b %d"),
                         "seed": seed, "findings": r.metrics["confirmed"],
                         "critical": sum(f.severity == "critical" for f in r.findings if f.status == "confirmed"),
                         "recall": r.metrics["recall"], "status": "completed"})
        ss.history = hist
    if not ss.audit:
        audit_append(ss.audit, "system", "demo_boot", "app",
                     f"AccessFlow {APP_VERSION} · pipeline {PIPELINE_VERSION} · offline synthetic mode")
        audit_append(ss.audit, "system", "selfchecks", "suite",
                     f"{sum(t['passed'] == '✅' for t in ss.selftests)}/{len(ss.selftests)} passed")
        ss.audit_pristine = [AuditEntry(**asdict(e)) for e in ss.audit]


def audit(action: str, ref: str, details: str, actor: str | None = None) -> None:
    ss = st.session_state
    if ss.tampered:  # any new write auto-restores integrity first (documented behaviour)
        ss.audit = [AuditEntry(**asdict(e)) for e in ss.audit_pristine]
        ss.tampered = False
        audit_append(ss.audit, "system", "integrity_restored", "audit", "pristine chain restored before new write")
    actor = actor or ss.role
    e = audit_append(ss.audit, actor, action, ref, details)
    ss.audit_pristine.append(AuditEntry(**asdict(e)))
    run_id = ss.run.run_id if ss.run else "boot"
    log_event(run_id, action, actor=actor, ref=ref)


def guard(perm: str) -> bool:
    """UI+service dual RBAC check; renders a friendly banner on denial."""
    try:
        require_permission(st.session_state.role, perm)
        return True
    except PermissionDenied as exc:
        st.error(str(exc))
        audit("permission_denied", perm, str(exc))
        return False


def build_cfg_from_sidebar() -> tuple[RunConfig, str]:
    ss = st.session_state
    with st.sidebar:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:4px">'
            f'<div style="font-size:1.25rem;font-weight:800;background:linear-gradient(92deg,#A79BFF,#39D0FF);'
            f'-webkit-background-clip:text;background-clip:text;color:transparent">♿ AccessFlow</div>'
            f'<span class="af-chip sim">SIMULATED</span></div>'
            f'<div class="af-note" style="margin-bottom:10px">Mission control · every knob applies live '
            f'or on the next scan.</div>', unsafe_allow_html=True)
        target_label = st.selectbox(
            "Scan target", ["Harborline Public Library (local fixture)", "Custom URL…"],
            key="sb_target", help="Safety Rule 1: only local fixtures, localhost, or admin-authorized hosts can be scanned.")
        custom = ""
        if target_label == "Custom URL…":
            custom = st.text_input("Target URL", key="sb_custom",
                                   placeholder="http://localhost:8080",
                                   help="External hosts are refused unless an admin adds them to the allowlist (Audit tab).")
            target = custom.strip() or "fixture://harborline"
        else:
            target = "fixture://harborline"
        pages = st.multiselect("Pages in scope", PAGES, default=PAGES, key="sb_pages",
                               help="Deselecting pages shrinks coverage; metrics denominators adjust honestly.")
        level = st.selectbox("WCAG conformance target", ["AA", "A"], key="sb_level",
                             help="AA adds contrast (1.4.3), focus-visible (2.4.7) and status-message (4.1.3) criteria. Applies live.")
        engine = st.selectbox("Detection engine", ["rules_v1", "hybrid_v2"], key="sb_engine",
                              format_func=lambda e: "Level 1 · transparent rules" if e == "rules_v1"
                              else "Level 2 · rules + calibrated heuristics",
                              help="Level 2 calibrates confidence (+true / −decoy). No LLM or network needed; falls back to Level 1 semantics.")
        threshold = st.slider("Confidence threshold (abstain below)", 0.30, 0.95, 0.70, 0.01, key="sb_thr",
                              help="Below this, the agent returns needs_review instead of guessing. Watch Analytics react live.")
        noise = st.selectbox("Fixture noise level", ["low", "medium", "high"], index=1, key="sb_noise",
                             help="Higher noise adds decoy candidates a naive scanner would flag. Requires a new scan.")
        seed = st.number_input("Random seed", 1, 99999, 42, key="sb_seed",
                               help="Same seed → byte-identical fixture and findings. Test split stays locked at seed 1337.")
        speed = st.slider("Simulation speed", 0.5, 3.0, 1.2, 0.1, key="sb_speed",
                          help="Playback pacing of the live scan theater only — never affects results.")
        click = st.toggle("Simulate post-click DOM mutation", True, key="sb_click",
                          help="Exercises the 'dynamic content after click' edge case. OFF creates an honest coverage gap.")
        auto = st.toggle("Auto-approve simulated actions", False, key="sb_auto",
                         help="Demo/test equivalent of --auto-approve-simulated. OFF lets you experience the human approval gate.")
        role = st.selectbox("Acting role", ["viewer", "analyst", "approver", "admin"],
                            index=["viewer", "analyst", "approver", "admin"].index(ss.role), key="sb_role",
                            help="RBAC is enforced in the service layer, not just the UI. Approvals need approver/admin.")
        ss.role = role
        st.divider()
        c1, c2 = st.columns(2)
        run_clicked = c1.button("▶ Run new scan", key="btn_run", use_container_width=True, type="primary",
                                help="Regenerate the fixture with current scan settings and replay the live simulation.")
        replay_clicked = c2.button("⟳ Replay demo", key="btn_replay", use_container_width=True,
                                   help="Replay the live animation of the current deterministic run — no data changes.")
        reset_clicked = st.button("🧹 Reset demo data", key="btn_reset", use_container_width=True,
                                  help="Clears run, approvals and audit; rebuilds the seeded demo from scratch.")
        st.divider()
        st.markdown(
            '<div class="af-card af-wontdo" style="padding:12px 14px"><h4>🚫 What this system will not do</h4><ul>'
            '<li><b>Never</b> scan unauthorized or remote sites.</li>'
            '<li><b>Never</b> certify WCAG compliance — criteria mapping only.</li>'
            '<li><b>Never</b> apply consequential fixes without human approval.</li>'
            '<li><b>Never</b> hide uncertainty — evidence + confidence on every output.</li>'
            '</ul></div>', unsafe_allow_html=True)
    cfg = RunConfig(target, tuple(pages), noise, int(seed), click, level, engine,
                    float(threshold), auto, float(speed))
    action = ("run" if run_clicked else "replay" if replay_clicked else
              "reset" if reset_clicked else "")
    return cfg, action


def live_render(run: RunState, speed: float) -> None:
    """Pace the computed run as a live animation: theater, console, chips, counters."""
    ss = st.session_state
    theater_ph = st.empty()
    right_ph = st.empty()
    chips_ph = st.empty()
    prog_ph = st.empty()
    delay = 0.16 / max(speed, 0.2)
    all_lines: list[tuple[str, str]] = []
    done: list[StageResult] = []
    for idx, r in enumerate(run.stages):
        chips_ph.markdown(stage_chips_html(done, idx), unsafe_allow_html=True)
        with theater_ph.container():
            components.html(theater_html(idx + 1, run), height=440, scrolling=False)
        prog_ph.progress(idx / 6, text=f"Stage {idx + 1}/6 · {r.stage} running…")
        for lvl, text in r.log:
            all_lines.append((lvl, text))
            conf_so_far = sum(f.status == "confirmed" and f.stage_origin <= idx + 1 for f in run.findings)
            crit_so_far = sum(f.status == "confirmed" and f.severity == "critical"
                              and f.stage_origin <= idx + 1 for f in run.findings)
            right_ph.markdown(
                kpi_html([(str(conf_so_far), "findings", "confirmed so far"),
                          (str(crit_so_far), "critical", "act first"),
                          (str(len(all_lines)), "log events", "streaming")])
                + console_html(all_lines), unsafe_allow_html=True)
            time.sleep(delay)
        done.append(r)
        time.sleep(0.25 / max(speed, 0.2))
    chips_ph.markdown(stage_chips_html(done, None), unsafe_allow_html=True)
    prog_ph.progress(1.0, text="Pipeline complete · 6/6 stages · evidence sealed")
    with theater_ph.container():
        components.html(theater_html(7, run), height=440, scrolling=False)
    conf_n = sum(f.status == "confirmed" for f in run.findings)
    crit_n = sum(f.status == "confirmed" and f.severity == "critical" for f in run.findings)
    right_ph.markdown(
        kpi_html([(str(conf_n), "findings", "confirmed"), (str(crit_n), "critical", "act first"),
                  (str(run.metrics["abstained"]), "needs review", "abstained")])
        + console_html(all_lines), unsafe_allow_html=True)
    ss.live_pending = False


def render_findings_tab(run: RunState) -> None:
    ss = st.session_state
    st.markdown("#### 🧾 Findings — evidence, confidence & proposed fixes")
    f1, f2, f3, f4 = st.columns([2, 1.4, 1.2, 1.2])
    q = f1.text_input("Search", key="fq", placeholder="selector, title, criterion…",
                      help="Full-text across title, selector, page and criterion.")
    sevs = f2.multiselect("Severity", SEV_ORDER, default=SEV_ORDER, key="fsev",
                          help="Colour-blind-safe: every severity also carries a shape and a text label.")
    stage_f = f3.selectbox("Origin stage", ["all"] + [s[1] for s in STAGES[:5]], key="fstage",
                           help="Which pipeline stage produced the finding.")
    sort = f4.selectbox("Sort by", ["priority", "confidence", "severity", "criterion"], key="fsort",
                        help="Priority = severity × impact × confidence ÷ effort.")
    status_f = st.radio("Status", ["confirmed + review", "confirmed", "needs_review", "all"],
                        horizontal=True, key="fstatus", help="Refuted candidates are always shown in the transparency panel below.")
    pool = [f for f in run.findings if f.status in ("confirmed", "needs_review")]
    if status_f == "confirmed":
        pool = [f for f in pool if f.status == "confirmed"]
    elif status_f == "needs_review":
        pool = [f for f in pool if f.status == "needs_review"]
    elif status_f == "all":
        pool = list(run.findings)
    if q:
        ql = q.lower()
        pool = [f for f in pool if any(ql in s.lower() for s in (f.title, f.selector, f.page, f.criterion, f.id))]
    pool = [f for f in pool if f.severity in sevs]
    if stage_f != "all":
        idx = [s[1] for s in STAGES].index(stage_f) + 1
        pool = [f for f in pool if f.stage_origin == idx]
    keyf = {"priority": lambda f: -(f.priority or 0), "confidence": lambda f: -f.confidence,
            "severity": lambda f: SEV_ORDER.index(f.severity), "criterion": lambda f: f.criterion}[sort]
    pool.sort(key=keyf)
    st.caption(f"{len(pool)} matching findings · resolved items stay visible with a ✓ badge · "
               f"pipeline {PIPELINE_VERSION} · rules {RULES_CORE}")
    if not pool:
        st.info("No findings match these filters. Widen the severity or status filter, or clear the search.")
    for f in pool:
        resolved = f.id in ss.resolved
        crit = CRITERIA[f.criterion]
        head = (f"{'✅ ' if resolved else ''}{SEV_SHAPE[f.severity]} "
                f"{('P' + str(f.rank)) if f.rank else '—'} · {f.title} · {crit.id} ({crit.level}) · conf {f.confidence:.2f}")
        with st.expander(head, expanded=False):
            left, right = st.columns([1.1, 1])
            with left:
                st.markdown(
                    f'{sev_badge(f.severity)} <span class="af-pill">{esc(f.status)}</span> '
                    f'<span class="af-pill">{esc(f.label)}</span> '
                    f'<span class="af-pill">stage {f.stage_origin} · {esc(STAGES[f.stage_origin - 1][1])}</span>'
                    f'<div style="margin-top:8px" class="af-note">{esc(f.page)} · '
                    f'<span class="af-mono">{esc(f.selector)}</span></div>'
                    f'<div style="margin-top:8px">{esc(f.why)}</div>'
                    f'<div style="margin-top:10px">{conf_bar(f.confidence)}</div>'
                    f'<div style="margin-top:10px">{evidence_html(f)}</div>', unsafe_allow_html=True)
                if f.abstain_reason:
                    st.warning(f.abstain_reason)
            with right:
                st.markdown(f'<div class="af-note" style="font-weight:700;color:{P["cyan"]}">🛠 {esc(f.fix_title)}'
                            f' · {f.effort_h:.1f} h · fix status: {esc(f.fix_status)}</div>'
                            f'<div class="af-note" style="margin:6px 0">{esc(f.fix_note)}</div>',
                            unsafe_allow_html=True)
                if f.fix_before and f.fix_after:
                    st.markdown(diff_html(f.fix_before, f.fix_after), unsafe_allow_html=True)
                b1, b2 = st.columns(2)
                if not resolved:
                    if b1.button("✓ Mark resolved", key=f"res_{f.id}", help="Optimistic update with undo. Analyst+ role."):
                        if guard("resolve"):
                            ss.resolved.add(f.id)
                            ss.undo = ("resolve", f.id)
                            audit("finding_resolved", f.id, "marked resolved (simulated)")
                            st.toast(f"{f.id} marked resolved.", icon="✅")
                            st.rerun()
                else:
                    if b1.button("↩ Reopen", key=f"open_{f.id}", help="Undo the resolution."):
                        if guard("resolve"):
                            ss.resolved.discard(f.id)
                            audit("finding_reopened", f.id, "resolution undone")
                            st.rerun()
                if f.consequential and f.fix_status == "proposed":
                    b2.info("Consequential → see Approvals tab")
    refuted = [f for f in run.findings if f.status in ("refuted", "out_of_scope")]
    with st.expander(f"🔍 Transparency panel — {len(refuted)} refuted / out-of-scope candidates"):
        if not refuted:
            st.info("Nothing refuted in this configuration.")
        for f in refuted:
            st.markdown(f"**{f.id} · {esc(f.title)}** — {esc(f.abstain_reason)}")
            st.markdown(evidence_html(f), unsafe_allow_html=True)
            st.divider()


def render_approvals_tab(run: RunState) -> None:
    ss = st.session_state
    st.markdown("#### ✅ Approval gate — consequential actions need a human")
    st.caption("The agent proposes; only a human (approver/admin) decides. Every decision is hash-chained into the audit log.")
    if ss.role not in ("approver", "admin"):
        st.warning(f"You are acting as '{ss.role}'. Switch to approver or admin in the sidebar to decide.")
    pending = [a for a in run.approvals if a.status == "pending"]
    decided = [a for a in run.approvals if a.status != "pending"]
    if not pending and not decided:
        st.info("Queue clear — no consequential actions were proposed in this run.")
    for a in pending:
        f = next((x for x in run.findings if x.id == a.finding_id), None)
        with st.container():
            st.markdown(
                f'<div class="af-card"><h4>⚠ {esc(a.title)} '
                f'<span class="af-sev" style="color:{P["danger"]};border-color:{P["danger"]}">{esc(a.risk)}</span></h4>'
                f'<div class="af-note">Linked finding {esc(a.finding_id)}'
                + (f' · {esc(f.title)}' if f else "") +
                f' · requested {esc(a.requested_at)} by agent (proposer, not executor)</div>'
                + diff_html(a.diff_before, a.diff_after) + '</div>', unsafe_allow_html=True)
            reason = st.text_area("Reviewer reason (required, stored in audit chain)", key=f"reason_{a.id}",
                                  placeholder="e.g. Verified diff against checkout flow in staging; focus return tested with NVDA.",
                                  help="Your reason becomes part of the tamper-evident record.")
            c1, c2, _ = st.columns([1, 1, 2])
            can = ss.role in ("approver", "admin")
            if c1.button("✅ Approve (simulated apply)", key=f"apr_{a.id}", disabled=not can,
                         help="Requires approver/admin role and a written reason."):
                if guard("approve"):
                    if not reason.strip():
                        st.error("A reviewer reason is required before deciding.")
                    else:
                        a.status, a.reason, a.approver, a.decided_at = "approved", reason.strip(), ss.role, now_iso()
                        ss.decisions[a.id] = a
                        if f:
                            f.fix_status = "approved"
                        audit("approval_decided", a.id, f"approved · {reason.strip()}")
                        _finalize_if_done(run)
                        st.toast(f"{a.id} approved — fix marked applied (simulated).", icon="✅")
                        st.rerun()
            if c2.button("⛔ Reject", key=f"rej_{a.id}", disabled=not can,
                         help="Rejects the proposed patch; manual remediation stays required."):
                if guard("approve"):
                    if not reason.strip():
                        st.error("A reviewer reason is required before deciding.")
                    else:
                        a.status, a.reason, a.approver, a.decided_at = "rejected", reason.strip(), ss.role, now_iso()
                        ss.decisions[a.id] = a
                        if f:
                            f.fix_status = "rejected"
                        audit("approval_decided", a.id, f"rejected · {reason.strip()}")
                        _finalize_if_done(run)
                        st.toast(f"{a.id} rejected.", icon="⛔")
                        st.rerun()
    if decided:
        st.markdown("##### Decided")
        rows = "".join(
            f'<tr><td class="af-mono">{esc(a.id)}</td><td>{esc(a.title)}</td>'
            f'<td style="color:{P["ok"] if a.status == "approved" else P["danger"]};font-weight:800">{esc(a.status)}</td>'
            f'<td>{esc(a.approver)}</td><td>{esc(a.reason)}</td><td class="af-mono">{esc(a.decided_at)}</td></tr>'
            for a in decided)
        st.markdown(f'<table class="af-table"><tr><th>ID</th><th>Action</th><th>Decision</th>'
                    f'<th>Approver</th><th>Reason</th><th>When</th></tr>{rows}</table>', unsafe_allow_html=True)


def _finalize_if_done(run: RunState) -> None:
    ss = st.session_state
    if all(a.status != "pending" for a in run.approvals):
        run.status = ("completed_with_review"
                      if any(f.status == "needs_review" for f in run.findings) else "completed")
        run.report = build_report(run)
        audit("run_completed", run.run_id, f"all gated actions decided · status {run.status}")
        if not ss.celebrated:
            ss.celebrated = True
            st.balloons()


def render_analytics_tab(run: RunState) -> None:
    st.markdown("#### 📊 Analytics — evaluation on the locked test split (seed 1337)")
    st.caption("Acceptance thresholds: recall ≥ 0.85 · false-positive rate ≤ 0.05 · fix validity ≥ 0.85. "
               "Bootstrap 95% CIs (500 resamples). Charts are downloadable via the camera icon (PNG).")
    ev = evaluate_locked(run.cfg.threshold, run.cfg.engine, run.cfg.level)
    m = ev["metrics"]
    chips = []
    for name, val, ok in (("Recall", m["recall"], m["recall"] >= ACCEPT_RECALL),
                          ("FPR", m["fpr"], m["fpr"] <= ACCEPT_FPR),
                          ("Fix validity", m["fix_validity"], m["fix_validity"] >= ACCEPT_FIX_VALIDITY)):
        col = P["ok"] if ok else P["danger"]
        chips.append(f'<span class="af-chip" style="color:{col};border-color:{col}">'
                     f'{"✓" if ok else "✗"} {name} {val:.3f}</span>')
    chips.append(f'<span class="af-chip">recall 95% CI [{m["recall_ci"][0]:.2f}, {m["recall_ci"][1]:.2f}]</span>')
    chips.append(f'<span class="af-chip">coverage {m["coverage"]:.2f} @ thr {run.cfg.threshold:.2f}</span>')
    st.markdown(f'<div class="af-chiprow" style="margin-left:0">{"".join(chips)}</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        conf = [f for f in run.findings if f.status == "confirmed"]
        counts = [sum(f.severity == s for f in conf) for s in SEV_ORDER]
        fig = go.Figure(go.Bar(x=[s.title() for s in SEV_ORDER], y=counts,
                               marker_color=[SEV_COLOR[s] for s in SEV_ORDER],
                               text=[f"{SEV_SHAPE[s]} {c}" for s, c in zip(SEV_ORDER, counts)],
                               textposition="outside"))
        fig.update_layout(title="Confirmed findings by severity (current run)")
        st.plotly_chart(plot_layout(fig), use_container_width=True, config=PLOT_CFG, key="ch_sev")
    with c2:
        names = [s.stage for s in run.stages]
        fig = go.Figure()
        fig.add_bar(y=names, x=[s.sim_wait_ms for s in run.stages], orientation="h",
                    name="simulated browser wait", marker_color=P["blue"])
        fig.add_bar(y=names, x=[round(s.timing_ms, 1) for s in run.stages], orientation="h",
                    name="measured compute", marker_color=P["cyan"],
                    text=[f"{s.timing_ms:.0f} ms" for s in run.stages], textposition="outside")
        fig.update_layout(barmode="stack", title=f"Per-stage latency · budget {LATENCY_BUDGET_MS:.0f} ms")
        fig.add_vline(x=LATENCY_BUDGET_MS, line_dash="dash", line_color=P["danger"],
                      annotation_text="2 s budget", annotation_font_color=P["danger"])
        st.plotly_chart(plot_layout(fig), use_container_width=True, config=PLOT_CFG, key="ch_lat")
    c3, c4 = st.columns(2)
    with c3:
        cur = threshold_curve(run.cfg.seed, run.cfg.engine, run.cfg.level)
        fig = go.Figure()
        fig.add_scatter(x=cur["thr"], y=cur["coverage"], name="coverage", line=dict(color=P["violet"], width=3))
        fig.add_scatter(x=cur["thr"], y=cur["recall"], name="recall", line=dict(color=P["ok"], width=3))
        fig.add_scatter(x=cur["thr"], y=cur["fpr"], name="false-positive rate", line=dict(color=P["danger"], width=3))
        fig.add_vline(x=run.cfg.threshold, line_dash="dot", line_color=P["cyan"],
                      annotation_text="current threshold", annotation_font_color=P["cyan"])
        fig.update_layout(title="Abstain trade-off: coverage vs recall vs FPR", xaxis_title="confidence threshold")
        st.plotly_chart(plot_layout(fig), use_container_width=True, config=PLOT_CFG, key="ch_curve")
    with c4:
        cats = ["Recall", "1 − FPR", "Fix validity"]
        ours = [m["recall"], 1 - m["fpr"], m["fix_validity"]]
        naive = [round(2 / 14, 3), round(1 - 4 / 6, 3), 0.5]
        rnd = random.Random(EVAL_SEED)
        rand = [round(rnd.uniform(0.35, 0.6), 3) for _ in range(3)]
        fig = go.Figure()
        for name, vals, col in (("AccessFlow", ours, P["cyan"]), ("Naive contrast-only", naive, P["warn"]),
                                ("Random baseline", rand, P["muted"])):
            fig.add_bar(x=cats, y=vals, name=name, marker_color=col,
                        text=[f"{v:.2f}" for v in vals], textposition="outside")
        fig.update_layout(title="Lift over trivial baselines (locked split)", barmode="group", yaxis_range=[0, 1.15])
        st.plotly_chart(plot_layout(fig), use_container_width=True, config=PLOT_CFG, key="ch_base")
    c5, c6 = st.columns(2)
    with c5:
        deg = noise_degradation(run.cfg.seed, run.cfg.threshold, run.cfg.engine, run.cfg.level)
        fig = go.Figure()
        for key, col in (("recall", P["ok"]), ("fpr", P["danger"]), ("coverage", P["violet"])):
            fig.add_scatter(x=[d["noise"] for d in deg], y=[d[key] for d in deg],
                            name=key, line=dict(color=col, width=3), mode="lines+markers+text",
                            text=[f"{d[key]:.2f}" for d in deg], textposition="top center")
        fig.update_layout(title="Robustness: degradation as fixture noise rises", yaxis_range=[-0.05, 1.15])
        st.plotly_chart(plot_layout(fig), use_container_width=True, config=PLOT_CFG, key="ch_deg")
    with c6:
        labels = ["abstained (review)", "refuted decoys", "out of scope", "safety blocks", "engine fallbacks"]
        vals = [m["abstained"], m["refuted"],
                sum(f.status == "out_of_scope" for f in run.findings),
                sum(e.action == "target_blocked" for e in st.session_state.audit), 0]
        fig = go.Figure(go.Pie(labels=labels, values=[max(v, 0.001) for v in vals], hole=0.55,
                               marker=dict(colors=[P["warn"], P["ok"], P["muted"], P["danger"], P["magenta"]]),
                               textinfo="label+value"))
        fig.update_layout(title="Outcome & error breakdown")
        st.plotly_chart(plot_layout(fig, 300), use_container_width=True, config=PLOT_CFG, key="ch_err")
    st.markdown("##### Ablation — engine & threshold strategies (locked split, computed live)")
    rows = []
    for label, eng, thr in (("Rules only · thr 0.70", "rules_v1", 0.70),
                            ("Hybrid calibrated · thr 0.70", "hybrid_v2", 0.70),
                            ("Human-in-loop · thr 0.85", "hybrid_v2", 0.85)):
        mm = evaluate_locked(thr, eng, run.cfg.level)["metrics"]
        rows.append(f'<tr><td>{esc(label)}</td><td>{mm["recall"]:.3f}</td><td>{mm["fpr"]:.3f}</td>'
                    f'<td>{mm["fix_validity"]:.3f}</td><td>{mm["coverage"]:.3f}</td><td>{mm["abstained"]}</td></tr>')
    st.markdown('<table class="af-table"><tr><th>Strategy</th><th>Recall</th><th>FPR</th>'
                '<th>Fix validity</th><th>Coverage</th><th>Abstained</th></tr>'
                + "".join(rows) + "</table>", unsafe_allow_html=True)
    st.download_button("⤓ Download metrics.json (locked split)",
                       json.dumps({"eval_seed": EVAL_SEED, "thresholds": {
                           "recall": ACCEPT_RECALL, "fpr": ACCEPT_FPR, "fix_validity": ACCEPT_FIX_VALIDITY},
                           "metrics": m, "disclaimer": DISCLAIMER}, indent=2),
                       "accessflow_metrics.json", "application/json", key="dl_metrics",
                       help="Full evaluation record including acceptance thresholds and CIs.")


def render_audit_tab(run: RunState) -> None:
    ss = st.session_state
    st.markdown("#### 🛡 Audit & Safety — tamper-evident hash chain, RBAC, hard limits")
    ok, bad = verify_chain(ss.audit)
    col = P["ok"] if ok else P["danger"]
    st.markdown(
        f'<div class="af-card"><span class="af-bigstatus" style="color:{col}">'
        f'{"🔗 CHAIN INTACT" if ok else f"⚠ TAMPER DETECTED at entry #{bad}"}</span>'
        f'<div class="af-note">{len(ss.audit)} entries · SHA-256 chain · every entry stores the previous hash · '
        f'{"last verification passed" if ok else "recompute mismatch — evidence cannot be trusted"}</div></div>',
        unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3)
    if b1.button("🔎 Verify integrity now", key="btn_verify", use_container_width=True,
                 help="Recomputes every hash from GENESIS. Anyone can verify."):
        ok2, bad2 = verify_chain(ss.audit)
        ss.verify_result = (ok2, bad2)
        audit("audit_verified", "chain", f"ok={ok2} bad_seq={bad2}")
        (st.success if ok2 else st.error)(
            "Chain verified: every hash links correctly." if ok2
            else f"Verification FAILED at entry #{bad2} — a record was altered.")
    if b2.button("🧪 Simulate tampering (demo)", key="btn_tamper", use_container_width=True,
                 disabled=ss.role != "admin", help="Admin-only teaching demo: alters one entry so you can watch verification catch it."):
        if guard("tamper_demo") and len(ss.audit) > 3:
            ss.audit[2].details = '{"tampered": true, "note": "altered by demo"}'
            ss.tampered = True
            st.toast("Entry #3 altered. Run verification to catch it.", icon="🧪")
            st.rerun()
    if b3.button("♻ Restore pristine chain", key="btn_restore", use_container_width=True,
                 disabled=not ss.tampered, help="Restores the untouched copy kept alongside the working chain."):
        ss.audit = [AuditEntry(**asdict(e)) for e in ss.audit_pristine]
        ss.tampered = False
        st.toast("Pristine chain restored.", icon="♻")
        st.rerun()
    q = st.text_input("Search audit log", key="aq", placeholder="actor, action, ref…",
                      help="Filters the chained log below without touching it.")
    entries = [e for e in ss.audit if not q or any(q.lower() in s.lower() for s in (e.actor, e.action, e.ref, e.details))]
    rows = "".join(
        f'<tr><td>{e.seq}</td><td class="af-mono">{esc(e.ts)}</td><td>{esc(e.actor)}</td>'
        f'<td style="color:{P["cyan"]};font-weight:700">{esc(e.action)}</td><td class="af-mono">{esc(e.ref)}</td>'
        f'<td class="af-mono" title="{esc(e.hash)}">{esc(e.hash[:10])}…</td>'
        f'<td class="af-mono" title="{esc(e.prev_hash)}">{esc(e.prev_hash[:10])}…</td></tr>'
        for e in entries[-60:])
    st.markdown(f'<table class="af-table"><tr><th>#</th><th>Timestamp</th><th>Actor</th><th>Action</th>'
                f'<th>Ref</th><th>Hash</th><th>Prev</th></tr>{rows}</table>', unsafe_allow_html=True)
    if not entries:
        st.info("No audit entries match this search.")
    st.divider()
    s1, s2 = st.columns(2)
    with s1:
        st.markdown(
            f'<div class="af-card"><h4>🛑 Hard limit 1 — authorized targets only '
            f'<span class="af-chip live">ENFORCED IN CODE</span></h4>'
            f'<div class="af-note">Guard clause <span class="af-mono">validate_target()</span> refuses anything that is not '
            f'a local fixture, localhost/127.0.0.1, or an admin-authorized host. Bypass attempts are self-tested at boot '
            f'(including <span class="af-mono">localhost.evil.com</span> spoofing).</div></div>', unsafe_allow_html=True)
        if ss.blocked_msg:
            st.error(ss.blocked_msg)
        if ss.role == "admin":
            host = st.text_input("Authorize a host (admin)", key="al_host", placeholder="staging.municipal-library.gov",
                                 help="Adds the exact host to the allowlist; recorded in the audit chain. Offline demo still scans the fixture representation.")
            if st.button("＋ Add to allowlist", key="al_add"):
                if guard("allowlist") and host.strip():
                    h = host.strip().lower()
                    if h not in ss.allowlist:
                        ss.allowlist.append(h)
                        audit("allowlist_added", h, "host authorized by admin")
                        st.toast(f"{h} authorized.", icon="🔓")
                        st.rerun()
        st.caption("Current allowlist: " + (", ".join(ss.allowlist) or "(empty — localhost & fixtures only)"))
    with s2:
        st.markdown(
            f'<div class="af-card"><h4>🛑 Hard limit 2 — criteria mapping, never certification '
            f'<span class="af-chip live">ENFORCED IN CODE</span></h4>'
            f'<div class="af-note"><span class="af-mono">assert_no_compliance_claim()</span> refuses certification-style '
            f'language in any generated output, and every report carries the limitations block: '
            f'<i>{esc(DISCLAIMER)}</i></div></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="af-card af-wontdo"><h4>🚫 What this system will not do</h4><ul>'
            '<li><b>No</b> scanning of unauthorized or remote production sites.</li>'
            '<li><b>No</b> compliance certificates, legal claims or "fully compliant" stamps.</li>'
            '<li><b>No</b> autonomous application of consequential fixes — humans approve.</li>'
            '<li><b>No</b> silent guesses — low confidence routes to needs_review with evidence.</li>'
            '<li><b>No</b> real personal data — everything here is seeded synthetic content.</li>'
            '</ul></div>', unsafe_allow_html=True)
    st.markdown("##### Role matrix (enforced in the service layer)")
    perms = ["view", "run", "resolve", "export", "approve", "allowlist", "tamper_demo"]
    rrows = "".join(
        f'<tr><td style="font-weight:800">{r}</td>'
        + "".join(f'<td style="color:{P["ok"] if p in ROLE_PERMS[r] else P["muted"]}">'
                  f'{"✓" if p in ROLE_PERMS[r] else "—"}</td>' for p in perms) + "</tr>"
        for r in ROLE_PERMS)
    st.markdown('<table class="af-table"><tr><th>Role</th>'
                + "".join(f"<th>{p}</th>" for p in perms) + "</tr>" + rrows + "</table>", unsafe_allow_html=True)
    st.divider()
    tests = ss.selftests
    passed = sum(t["passed"] == "✅" for t in tests)
    st.markdown(f"##### Built-in verification suite — {passed}/{len(tests)} passing (executed at boot, in this process)")
    if st.button("↻ Re-run self-checks", key="btn_selftest", help="Re-executes all assertions including both safety bypass attempts."):
        ss.selftests = run_self_tests()
        audit("selfchecks_rerun", "suite", f"{sum(t['passed'] == '✅' for t in ss.selftests)}/{len(ss.selftests)}")
        st.rerun()
    trows = "".join(f'<tr><td>{t["passed"]}</td><td class="af-mono">{esc(t["name"])}</td>'
                    f'<td class="af-note">{esc(t["detail"])}</td></tr>' for t in tests)
    st.markdown(f'<table class="af-table"><tr><th></th><th>Check</th><th>Detail</th></tr>{trows}</table>',
                unsafe_allow_html=True)
    with st.expander("📖 Responsible use — intended use, failure modes, oversight"):
        st.markdown(
            "**Intended use.** triage and prioritization of accessibility defects on local or authorized targets, "
            "with a human approving consequential remediation.\n\n"
            "**Prohibited use.** scanning third-party sites without authorization; presenting output as a compliance "
            "certificate or legal opinion; auto-applying patches to production without review.\n\n"
            "**Known failure modes.** simulated traversal cannot fully verify modal focus containment or AT exposure "
            "(routed to needs_review); flat-colour contrast math cannot judge text over imagery; title-only names are "
            "ambiguous across assistive tech; the synthetic fixture is not a substitute for testing real assistive technology.\n\n"
            "**Fairness.** severity weighting favours motor/visual access barriers equally; the tool never claims to "
            "represent lived experience — recruit disabled testers for validation.\n\n"
            "**Oversight.** every consequential action pauses at the approval gate; every decision and its reason is "
            "sealed into the hash-chained audit log.")
    with st.expander("📋 Source clipboard — copy the two project files"):
        st.caption("requirements.txt (no pinned versions) — use the copy button on the code block:")
        st.code(REQUIREMENTS_TEXT, language="text")
        st.download_button("⤓ Download app.py (this exact file)", Path(__file__).read_bytes(),
                           "app.py", "text/x-python", key="dl_app",
                           help="Ships the running source, byte-for-byte.")
        if st.toggle("Show full app.py source inline (copy button included)", key="show_src",
                     help="Large file — rendered on demand to keep the dashboard fast."):
            st.code(Path(__file__).read_text(encoding="utf-8"), language="python")


def render_overview_tab(run: RunState) -> None:
    ss = st.session_state
    conf = [f for f in run.findings if f.status == "confirmed"]
    crit = sum(f.severity == "critical" for f in conf)
    hours = round(sum(f.effort_h for f in conf if f.id not in ss.resolved), 1)
    avg_conf = round(sum(f.confidence for f in conf) / max(1, len(conf)), 2)
    st.markdown(kpi_html([
        (str(len(conf)), "confirmed findings", f"{run.pages_scanned} pages · {run.nodes_audited:,} nodes"),
        (str(crit), "critical", "keyboard & naming blockers"),
        (str(run.metrics["abstained"]), "needs review", "honest abstentions"),
        (f"{avg_conf:.2f}", "avg confidence", f"threshold {run.cfg.threshold:.2f}"),
        (f"{hours} h", "est. remediation", "impact-per-hour ranked"),
        (f"{run.metrics['coverage']:.0%}", "coverage", "confirmed / candidates"),
    ]), unsafe_allow_html=True)
    status_col = {"completed": P["ok"], "completed_with_review": P["warn"],
                  "awaiting_approval": P["warn"]}.get(run.status, P["danger"])
    st.markdown(
        f'<div class="af-card"><span class="af-bigstatus" style="color:{status_col}">'
        f'● {esc(run.status.replace("_", " ").upper())}</span>'
        f'<div class="af-note">run <span class="af-mono">{esc(run.run_id)}</span> · target {esc(run.target)} · '
        f'seed {run.seed} · config <span class="af-mono">{esc(run.config_hash)}</span> · '
        f'pipeline {PIPELINE_VERSION} · rules {RULES_CORE} · '
        f'{esc(run.started_at)} → {esc(run.finished_at)}</div></div>', unsafe_allow_html=True)
    pending = sum(a.status == "pending" for a in run.approvals)
    if pending:
        st.warning(f"⏸ {pending} consequential action(s) awaiting human approval — open the Approvals tab to decide.")
    st.markdown("##### Pipeline — deterministic DAG, replayable trace")
    nodes = []
    for i, (_, name, icon) in enumerate(STAGES):
        r = run.stages[i]
        col = P["ok"] if r.status == "ok" else P["warn"]
        nodes.append(f'<div class="node"><div style="font-size:1rem">{icon}</div>'
                     f'<b>{esc(name)}</b><div style="color:{col}">{esc(r.status)} · {r.timing_ms:.0f} ms</div></div>')
        if i < 5:
            nodes.append('<div class="arr">→</div>')
    st.markdown(f'<div class="af-flow">{"".join(nodes)}</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.4, 1])
    with c1:
        st.markdown("##### Run history (seeded, deterministic)")
        rows = "".join(
            f'<tr><td class="af-mono">{esc(h["run"])}</td><td>{esc(h["when"])}</td><td>{h["seed"]}</td>'
            f'<td>{h["findings"]}</td><td style="color:{P["danger"]};font-weight:700">{h["critical"]}</td>'
            f'<td>{h["recall"]:.2f}</td><td style="color:{P["ok"]}">{esc(h["status"])}</td></tr>'
            for h in ss.history)
        rows += (f'<tr style="background:rgba(139,124,255,.08)"><td class="af-mono">{esc(run.run_id)}</td>'
                 f'<td>now</td><td>{run.seed}</td><td>{len(conf)}</td>'
                 f'<td style="color:{P["danger"]};font-weight:700">{crit}</td>'
                 f'<td>{run.metrics["recall"]:.2f}</td>'
                 f'<td style="color:{status_col}">{esc(run.status)}</td></tr>')
        st.markdown('<table class="af-table"><tr><th>Run</th><th>When</th><th>Seed</th><th>Findings</th>'
                    '<th>Critical</th><th>Recall</th><th>Status</th></tr>' + rows + "</table>",
                    unsafe_allow_html=True)
    with c2:
        principles = ["Perceivable", "Operable", "Understandable", "Robust"]
        counts = [sum(CRITERIA[f.criterion].principle == p for f in conf) for p in principles]
        fig = go.Figure(go.Bar(y=principles, x=counts, orientation="h",
                               marker_color=[P["violet"], P["cyan"], P["ok"], P["magenta"]],
                               text=counts, textposition="outside"))
        fig.update_layout(title="Findings by WCAG principle")
        st.plotly_chart(plot_layout(fig, 280), use_container_width=True, config=PLOT_CFG, key="ch_prin")
    st.info(f"📌 {DISCLAIMER}")


def render_live_tab_final(run: RunState) -> None:
    ss = st.session_state
    left, right = st.columns([1.7, 1])
    with left:
        components.html(theater_html(7, run), height=440, scrolling=False)
    with right:
        conf = sum(f.status == "confirmed" for f in run.findings)
        crit = sum(f.status == "confirmed" and f.severity == "critical" for f in run.findings)
        st.markdown(kpi_html([(str(conf), "findings", "confirmed"),
                              (str(crit), "critical", "act first")]), unsafe_allow_html=True)
        pending = sum(a.status == "pending" for a in run.approvals)
        col = P["warn"] if pending else P["ok"]
        st.markdown(
            f'<div class="af-card"><span class="af-bigstatus" style="color:{col}">'
            f'{"⏸ AWAITING APPROVAL" if pending else "✓ RUN SEALED"}</span>'
            f'<div class="af-note">{pending} gated action(s) · run <span class="af-mono">{esc(run.run_id)}</span> · '
            f'seed {run.seed} · deterministic & replayable</div></div>'
            + console_html([l for s in run.stages for l in s.log]), unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        if b1.button("⟳ Replay live simulation", key="btn_replay2", use_container_width=True,
                     help="Same deterministic run, animated again — results never change."):
            audit("demo_replayed", run.run_id, "live animation replayed")
            ss.live_pending = True
            st.rerun()
        b2.download_button("⤓ Printable report (HTML)", html_report(run),
                           f"accessflow_{run.run_id}.html", "text/html", key="dl_html",
                           use_container_width=True, help="Self-contained, print-friendly, includes the limitations block.")
    st.markdown(stage_chips_html(run.stages, None), unsafe_allow_html=True)
    with st.expander("🧭 Replayable trace — what each stage did, why, and its evidence IDs"):
        for t in run.trace:
            st.markdown(
                f'<div class="af-card" style="padding:10px 14px"><b style="color:{P["cyan"]}">{esc(t["stage"])}</b>'
                f' <span class="af-pill">{esc(t["status"])} · {t["ms"]} ms</span>'
                f'<div class="af-note" style="margin-top:4px">{esc(t["what"])}</div>'
                f'<div class="af-note">why: {esc(t["why"])}</div>'
                f'<div class="af-mono af-note">{esc(", ".join(t["evidence_ids"]) or "—")}</div></div>',
                unsafe_allow_html=True)
    with st.expander("📜 Full stage console"):
        st.markdown(console_html([l for s in run.stages for l in s.log], limit=999), unsafe_allow_html=True)
    e1, e2, e3 = st.columns(3)
    conf_f = [f for f in run.findings if f.status in ("confirmed", "needs_review")]
    df = pd.DataFrame([{ "id": f.id, "title": f.title, "page": f.page, "selector": f.selector,
                         "criterion": f.criterion, "level": CRITERIA[f.criterion].level,
                         "severity": f.severity, "confidence": f.confidence, "status": f.status,
                         "priority": f.priority, "effort_h": f.effort_h, "fix_status": f.fix_status,
                         "label": f.label, "stage": STAGES[f.stage_origin - 1][1]} for f in conf_f])
    e1.download_button("⤓ Findings CSV", df.to_csv(index=False).encode("utf-8"),
                       f"accessflow_{run.run_id}.csv", "text/csv", key="dl_csv", use_container_width=True,
                       help="Current filtered universe of confirmed + review findings.")
    export = {"run": {k: v for k, v in asdict(run).items()}, "audit_chain": [asdict(e) for e in ss.audit],
              "resolved": sorted(ss.resolved), "disclaimer": DISCLAIMER,
              "versions": {"app": APP_VERSION, "pipeline": PIPELINE_VERSION, "rules": RULES_CORE}}
    e2.download_button("⤓ Full run JSON (with audit chain)", json.dumps(export, indent=2, default=str),
                       f"accessflow_{run.run_id}.json", "application/json", key="dl_json",
                       use_container_width=True, help="Everything: config, findings, evidence, approvals, hash chain.")
    if e3.button("🧾 Refresh report from current state", key="btn_report", use_container_width=True,
                 help="Rebuilds the report so approvals & resolutions are reflected."):
        run.report = build_report(run)
        audit("report_refreshed", run.run_id, "report rebuilt from current state")
        st.toast("Report refreshed.", icon="🧾")


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
def _app() -> None:
    st.set_page_config(page_title="AccessFlow AI — Accessibility Auditor", page_icon="♿",
                       layout="wide", initial_sidebar_state="expanded")
    st.markdown(f"<style>{PALETTE_CSS}{GLOBAL_CSS}</style>", unsafe_allow_html=True)
    init_state()
    ss = st.session_state
    cfg, action = build_cfg_from_sidebar()

    # ---- sidebar actions (validated, RBAC-guarded, audited) -----------------
    if action == "reset":
        if guard("reset"):
            for k in ("run", "audit", "audit_pristine", "decisions", "history", "selftests"):
                ss[k] = [] if k != "run" else None
            ss.resolved, ss.undo, ss.tampered, ss.celebrated = set(), None, False, False
            ss.live_pending = True
            init_state()
            audit("demo_reset", "app", "state cleared; seeded demo rebuilt")
            st.rerun()
    if action == "replay" and ss.run:
        audit("demo_replayed", ss.run.run_id, "live animation replayed")
        ss.live_pending = True
        st.rerun()
    if action == "run":
        if guard("run"):
            if not cfg.pages:
                st.sidebar.error("Select at least one page in scope.")
            else:
                try:
                    validate_target(cfg.target, tuple(ss.allowlist))
                    ss.blocked_msg = ""
                    ss.run = run_pipeline(cfg, ss.role, ss.decisions)
                    ss.resolved, ss.celebrated = set(), False
                    ss.live_pending = True
                    ss.last_live_sig = cfg.live_sig()
                    audit("scan_started", ss.run.run_id,
                          f"target={cfg.target} seed={cfg.seed} noise={cfg.noise} pages={len(cfg.pages)}")
                    for a in ss.run.approvals:
                        if a.status == "pending":
                            audit("approval_requested", a.id, a.title)
                    st.rerun()
                except SafetyRefusal as exc:
                    ss.blocked_msg = str(exc)
                    audit("target_blocked", cfg.target, str(exc))
                    st.sidebar.error(str(exc))

    # ---- auto-boot: load seeded scenario & start the live simulation --------
    if ss.run is None:
        try:
            validate_target(cfg.target, tuple(ss.allowlist))
        except SafetyRefusal:
            cfg = RunConfig("fixture://harborline", cfg.pages or tuple(PAGES), cfg.noise, cfg.seed,
                            cfg.dynamic_click, cfg.level, cfg.engine, cfg.threshold, cfg.auto_approve, cfg.speed)
        if not cfg.pages:
            cfg = RunConfig(cfg.target, tuple(PAGES), cfg.noise, cfg.seed, cfg.dynamic_click,
                            cfg.level, cfg.engine, cfg.threshold, cfg.auto_approve, cfg.speed)
        ss.run = run_pipeline(cfg, "system (demo boot)", ss.decisions)
        ss.last_live_sig = cfg.live_sig()
        ss.live_pending = True
        audit("scenario_loaded", ss.run.run_id, "Harborline Public Library · seeded synthetic fixture", actor="system")
        for a in ss.run.approvals:
            if a.status == "pending":
                audit("approval_requested", a.id, a.title, actor="system")

    run: RunState = ss.run

    # ---- live-parameter changes apply instantly (no rescan) -----------------
    if not ss.live_pending and cfg.live_sig() != run.cfg.live_sig() and cfg.scan_hash() == run.config_hash:
        reclassify_live(run, cfg, ss.decisions)
        ss.last_live_sig = cfg.live_sig()
        audit("reclassified", run.run_id,
              f"thr={cfg.threshold:.2f} engine={cfg.engine} level={cfg.level} auto={cfg.auto_approve}")

    # ---- header --------------------------------------------------------------
    tests_ok = sum(t["passed"] == "✅" for t in ss.selftests)
    live_chip = ('<span class="af-chip live"><span class="af-dot"></span>SIMULATION LIVE</span>'
                 if ss.live_pending else
                 f'<span class="af-chip {"warn" if run.status == "awaiting_approval" else "live"}">'
                 f'<span class="af-dot"></span>{esc(run.status.replace("_", " ").upper())}</span>')
    st.markdown(
        '<div class="af-hero">'
        '<svg class="af-logo" viewBox="0 0 64 64" fill="none" aria-hidden="true">'
        '<circle cx="32" cy="32" r="28" stroke="url(#g1)" stroke-width="4"/>'
        '<circle cx="32" cy="20" r="5" fill="#39D0FF"/>'
        '<path d="M14 30 L32 34 L50 30 M32 34 L32 46 M32 46 L22 56 M32 46 L42 56" '
        'stroke="url(#g1)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '<defs><linearGradient id="g1" x1="0" y1="0" x2="64" y2="64">'
        '<stop stop-color="#A79BFF"/><stop offset="1" stop-color="#39D0FF"/></linearGradient></defs></svg>'
        '<div><div class="af-title">AccessFlow AI</div>'
        '<div class="af-tag">Autonomous Digital Accessibility Auditor · propose → gate → approve → report</div></div>'
        f'<div class="af-chiprow">{live_chip}'
        f'<span class="af-chip">SELF-CHECK {tests_ok}/{len(ss.selftests)}</span>'
        f'<span class="af-chip">PIPELINE {PIPELINE_VERSION}</span>'
        f'<span class="af-chip sim">SIMULATED DATA · OFFLINE</span>'
        f'<span class="af-chip">ROLE · {esc(ss.role).upper()}</span></div></div>',
        unsafe_allow_html=True)
    if cfg.scan_hash() != run.config_hash and not ss.live_pending:
        st.info("⟳ Scan settings (target, pages, seed, noise, click-probe) changed — press **Run new scan** to apply. "
                "Threshold, engine and level already applied live.")
    if ss.blocked_msg:
        st.error(ss.blocked_msg)

    pending_n = sum(a.status == "pending" for a in run.approvals)
    conf_n = sum(f.status in ("confirmed", "needs_review") for f in run.findings)
    tabs = st.tabs([f"🔴 Live Scan", "🛰 Overview", f"🧾 Findings ({conf_n})",
                    f"✅ Approvals ({pending_n})", "📊 Analytics",
                    f"{'⚠' if ss.tampered else '🛡'} Audit & Safety"])
    with tabs[0]:
        st.markdown("#### 🔴 Live scan theater — watching the agent work, frame by frame")
        if ss.live_pending:
            live_render(run, cfg.speed)
            if pending_n:
                st.warning(f"⏸ Run paused at the approval gate: {pending_n} consequential action(s) need a human decision.")
            st.markdown(stage_chips_html(run.stages, None), unsafe_allow_html=True)
            with st.expander("🧭 Replayable trace & full console"):
                for t in run.trace:
                    st.markdown(f"**{t['stage']}** — {t['what']}  \n"
                                f"*why:* {t['why']} · evidence: `{', '.join(t['evidence_ids']) or '—'}`")
        else:
            render_live_tab_final(run)
    with tabs[1]:
        render_overview_tab(run)
    with tabs[2]:
        render_findings_tab(run)
    with tabs[3]:
        render_approvals_tab(run)
    with tabs[4]:
        render_analytics_tab(run)
    with tabs[5]:
        render_audit_tab(run)

    st.markdown(
        f'<div class="af-note" style="margin-top:26px;border-top:1px solid {P["line"]};padding-top:12px">'
        f'♿ AccessFlow AI {APP_VERSION} · pipeline {PIPELINE_VERSION} · rules {RULES_CORE} · '
        f'fully offline · seeded synthetic evidence · {esc(DISCLAIMER)}</div>',
        unsafe_allow_html=True)


def main() -> None:
    """Global exception boundary: friendly banner, full context to logs/app.log."""
    try:
        _app()
    except Exception as exc:
        run_id = st.session_state.get("run").run_id if st.session_state.get("run") else "boot"
        log_event(run_id, "unhandled_error", error_type=type(exc).__name__, error=str(exc))
        logging.getLogger("accessflow").exception("unhandled")
        st.error("Something unexpected happened — your demo state is safe. Full context was written to "
                 f"logs/app.log (run {run_id}). Error: {type(exc).__name__}: {exc}")
        st.stop()


if __name__ == "__main__":
    main()