"""Fault-event handling of an experiment (Phase 3 / P2).

Every repetition produces its own fault events. They are all kept (tagged with ``repetition``), capped at
``MAX_FAULT_EVENTS`` per experiment so the JSON file stays small, and summarised by event category (P1 schema):

    retries        events of category ``retry``
    recoveries     events of category ``recovery``  (one ``recovery_summary`` per recovered run)
    failures       events of category ``failure``
    workers_lost   ``worker_lost`` events
    recovered_tasks   sum of ``recovered`` over the recovery events

The summary is computed from ALL events, also from the ones cut off by the cap.
"""

import sys
import os

MAX_FAULT_EVENTS = 500


def _category_of(event):
    """The event's own ``category``; older files (no category) fall back to the P1 name table."""
    category = event.get("category")
    if category:
        return category
    try:
        from .runners import _ensure_fault_tolerance_importable
        _ensure_fault_tolerance_importable()
        from fault_tolerance.events import category_of
        return category_of(event.get("event"))
    except ImportError:
        return "control"


def tag_events(events, repetition):
    """Copies of ``events`` with ``repetition`` added. The engine's own dicts are never modified."""
    return [{**e, "repetition": repetition} for e in (events or []) if isinstance(e, dict)]


def _counts(events):
    out = {"retries": 0, "recoveries": 0, "failures": 0, "workers_lost": 0, "recovered_tasks": 0}
    for e in events:
        category = _category_of(e)
        if category == "retry":
            out["retries"] += 1
        elif category == "failure":
            out["failures"] += 1
        elif category == "recovery":
            out["recoveries"] += 1
            recovered = e.get("recovered")
            if isinstance(recovered, (int, float)) and not isinstance(recovered, bool):
                out["recovered_tasks"] += int(recovered)
        if e.get("event") == "worker_lost":
            out["workers_lost"] += 1
    return out


def summarize_events(events):
    """Totals over all repetitions plus ``by_repetition``; None when there are no events at all."""
    events = [e for e in (events or []) if isinstance(e, dict)]
    if not events:
        return None
    summary = _counts(events)
    by_rep = {}
    for e in events:
        rep = e.get("repetition")
        by_rep.setdefault(rep if isinstance(rep, int) and not isinstance(rep, bool) else 1, []).append(e)
    summary["by_repetition"] = [{"repetition": rep, "events": len(evs), **_counts(evs)}
                                for rep, evs in sorted(by_rep.items())]
    summary["events"] = len(events)
    return summary


def cap_events(events):
    """``(kept, truncated_count)``: at most ``MAX_FAULT_EVENTS`` events are stored."""
    limit = MAX_FAULT_EVENTS
    return events[:limit], max(0, len(events) - limit)
