"""P1: the headline speedup must not hide a separately recorded start-up."""
from gui.reports import report_data as D
from gui.reports import pdf_report as P
from gui.tests.test_reports import make_exp, seq_exp, pdf_text


def _model(startup):
    seq = seq_exp(1, engine="kmeans", t=0.401, size=1000)
    par = make_exp(2, engine="kmeans", mode="multiprocessing", workers=5, t=0.140, size=1000,
                   startup_time=startup)
    return D.build_report([seq, par])


def _compared(model):
    return next(r for g in model.groups for r in g.rows if r.role == "compared")


def test_end_to_end_uses_stored_startup_plus_exec():
    m = _model(13.496)
    e = D.end_to_end(m, _compared(m))
    assert e is not None
    assert abs(e["time"] - (13.496 + _compared(m).data["execution_time"])) < 1e-9
    assert e["speedup"] < 1.0
    assert abs(e["speedup"] - _compared(m).baseline_time / e["time"]) < 1e-9


def test_no_end_to_end_without_recorded_startup():
    m = _model(None)
    assert D.end_to_end(m, _compared(m)) is None


def test_compute_phase_speedup_is_unchanged():
    m = _model(13.496)
    r = _compared(m)
    assert abs(r.data["speedup"] - r.baseline_time / r.data["execution_time"]) < 1e-9


def test_kpi_and_pdf_mention_end_to_end(tmp_path):
    m = _model(13.496)
    kpi = next(k for k in D.headline_kpis(m) if k.label == "Best speedup")
    assert "End-to-end" in kpi.sub
    out = tmp_path / "r.pdf"
    P.export_pdf_report([seq_exp(1, engine="kmeans", t=0.401, size=1000),
                         make_exp(2, engine="kmeans", mode="multiprocessing", workers=5, t=0.140, size=1000,
                                  startup_time=13.496)], str(out))
    text = " ".join(pdf_text(out))
    assert "end-to-end" in text.lower()
