# Phase 3 - P4 / P5 + small P1/P2 items (additive; nothing deleted, no API changed)

Copy these files over the same paths in Distributed_Final_Project_MERGED.

| File | Change |
|---|---|
| gui/reports/report_data.py | ExperimentRow gets `fault_summary` and `events_truncated` (older files: counted from events) |
| gui/reports/pdf_report.py | GUI PDF: "Fault tolerance indicators" table (N/A when missing); event table with Rep + Category; note counts cut events |
| experiment_manager/runners.py | fault_tolerance runner: `retry_base_delay` param (default 0.0 = old behaviour); `event_counts` in the record extra |
| monte_carlo/engine.py | `_log` adds `category` + `schema` from the shared P1 table (falls back to nothing if package missing) |
| fault tolerance/fault_tolerance/events.py | `fault_injection_error` -> failure |
| conftest.py | registers the `slow` marker |
| gui/tests/test_phase3_fault_report.py (new) | 6 tests for the GUI PDF indicators |
| experiment_manager/tests/test_phase3_integration.py (new) | 4 slow tests: real kill x 3 repetitions via ExperimentManager -> events/summary/CSV/both PDFs; SIGTERM fallback |

Not touched: "unify filters" (left exactly as it was), P6 documentation.
