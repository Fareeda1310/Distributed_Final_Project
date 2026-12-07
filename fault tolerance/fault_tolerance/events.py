"""
Common event schema (Phase 3 / P1).

Every event keeps its historical ``event`` name and ``time`` field (so existing
tests, reports and saved JSON files still work) and gets two extra fields:
``category`` and ``schema``.
"""

SCHEMA_VERSION = 1

INJECTION = "injection"
DETECTION = "detection"
FAILURE = "failure"
RECOVERY = "recovery"
RETRY = "retry"
CONTROL = "control"          # user actions (cancel) - neither failure nor recovery

CATEGORIES = (INJECTION, DETECTION, FAILURE, RECOVERY, RETRY, CONTROL)

# One fixed table for every producer (fault_tolerance engine and Monte Carlo).
EVENT_CATEGORY = {
    "worker_killed": INJECTION,
    "kill_skipped": INJECTION,
    "worker_lost": DETECTION,
    "worker_joined": DETECTION,
    "task_failed": FAILURE,
    "task_gave_up": FAILURE,
    "timeout": FAILURE,
    "task_rescheduled": RETRY,
    "recovery_summary": RECOVERY,
    "fault_injection_error": FAILURE,      # Monte Carlo: the kill itself failed
    "cancelled": CONTROL,
}


def category_of(event):
    """Category of an event name; unknown names fall back to ``control``."""
    return EVENT_CATEGORY.get(event, CONTROL)


def make_event(event, t, category=None, **info):
    """Build one event dict. Old names and fields are unchanged; additive only."""
    return {"event": event, "time": t,
            "category": category or category_of(event),
            "schema": SCHEMA_VERSION, **info}


def count_by_category(events):
    """{category: n} with every category present (0 when absent)."""
    counts = {c: 0 for c in CATEGORIES}
    for e in events:
        c = e.get("category") or category_of(e.get("event"))
        counts[c] = counts.get(c, 0) + 1
    return counts
