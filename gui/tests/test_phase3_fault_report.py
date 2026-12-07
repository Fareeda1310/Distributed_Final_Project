"""Phase 3 / P4: the GUI PDF report shows fault-tolerance indicators (counted over ALL repetitions)."""

import pytest

from gui.reports import pdf_report as P
from gui.reports import report_data as D
from gui.tests.test_reports import make_exp, pdf_text, seq_exp

EVENTS = [
    {"event": "task_failed", "time": 0.1, "category": "failure", "repetition": 1, "task_id": 1},
    {"event": "task_rescheduled", "time": 0.2, "category": "retry", "repetition": 1, "task_id": 1},
    {"event": "worker_lost", "time": 0.3, "category": "detection", "repetition": 3},
    {"event": "recovery_summary", "time": 0.9, "category": "recovery", "repetition": 3, "recovered": 4},
]
SUMMARY = {"retries": 1, "recoveries": 1, "failures": 1, "workers_lost": 1, "recovered_tasks": 4,
           "by_repetition": [], "events": 4}


def _row(exp):
    return D.build_report([exp]).experiments[0] if hasattr(D, "build_report") else None


def test_row_carries_stored_summary_and_truncation():
    exp = make_exp(1, fault_events=EVENTS)
    exp["fault_summary"], exp["events_truncated"] = SUMMARY, 7
    row = _row(exp)
    assert row.fault_summary["retries"] == 1 and row.events_truncated == 7


def test_old_file_without_summary_gets_it_counted_from_events():
    row = _row(make_exp(1, fault_events=EVENTS))
    assert row.fault_summary["retries"] == 1 and row.fault_summary["workers_lost"] == 1
    assert row.fault_summary["recovered_tasks"] == 4


def test_no_events_means_no_summary():
    assert _row(make_exp(1)).fault_summary is None


def test_pdf_has_indicators_table_and_categories(tmp_path):
    exp = make_exp(1, fault_events=EVENTS)
    exp["fault_summary"] = SUMMARY
    out = tmp_path / "r.pdf"
    P.export_pdf_report([exp, seq_exp(2)], str(out))
    text = "\n".join(pdf_text(out))
    assert "Fault tolerance indicators" in text and "Recovered tasks" in text
    assert "recovery" in text and "retry" in text            # category column of the event table


def test_pdf_without_fault_data_has_no_indicator_section(tmp_path):
    out = tmp_path / "r.pdf"
    P.export_pdf_report([make_exp(1)], str(out))
    assert "Fault tolerance indicators" not in "\n".join(pdf_text(out))


def test_pdf_says_how_many_events_were_cut(tmp_path):
    many = [{"event": "task_failed", "time": i * 0.01, "category": "failure", "repetition": 1} for i in range(45)]
    exp = make_exp(1, fault_events=many)
    exp["events_truncated"] = 10
    out = tmp_path / "r.pdf"
    P.export_pdf_report([exp], str(out))
    assert "15 more events" in "\n".join(pdf_text(out))
