"""Performance PDF report of the GUI.

report_data.py  data layer   stored experiments -> ReportModel (no reportlab / matplotlib / Tk; unit-testable)
charts.py       charts       matplotlib object API (thread-safe), PNG bytes at the size they occupy on the page
pdf_report.py   PDF builder  ReportModel -> A4 PDF (reportlab); ``export_pdf_report`` is the single entry point

The GUI reaches this package through ``ExperimentManagerAdapter.export_pdf``; nothing else builds a PDF.
"""

from .pdf_report import ReportDependencyError, export_pdf_report, prepare_export
from .report_data import build_report

__all__ = ["ReportDependencyError", "build_report", "export_pdf_report", "prepare_export"]
