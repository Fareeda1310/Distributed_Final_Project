"""P4 (chart labels), P5 (short unique ids), P6 (scaling curve honesty), P10 (idle clause)."""
import re
from gui.reports import charts as C
from gui.reports import report_data as D
from gui.reports import pdf_report as P
from gui.tests.test_reports import make_exp, seq_exp, pdf_text

PNG = b"\x89PNG"


# ---------------------------------------------------------------- P4
def test_wrap_tick_breaks_long_lines_only():
    assert C._wrap_tick("chunk 33,334") == "chunk\n33,334"
    assert C._wrap_tick("mp\n\u00d75\nchunk 20,000") == "mp\n\u00d75\nchunk\n20,000"
    assert C._wrap_tick("seq") == "seq"


def test_title_wrap_breaks_only_at_separators():
    out = C._wrap_title("cf7461 \u00b7 Multiprocessing \u00d75 \u00b7 rep 1/2", 30)
    assert out == "cf7461 \u00b7 Multiprocessing \u00d75\nrep 1/2"
    assert C._wrap_title("short", 30) == "short"


def test_charts_still_return_png_for_long_labels():
    labels = ["seq\nchunk 100,000", "mp\n\u00d75\nchunk 20,000", "dask\n\u00d73\nchunk 33,334"]
    png = C.comparison_dashboard(labels, ["sequential", "multiprocessing", "distributed"], [0.4, 0.14, 1.0],
                                 [None, None, None], [1, 5, 3], [None, 2.86, 0.4], [None, 0.57, 0.13])
    assert png[:4] == PNG
    panels = [("cf7461 \u00b7 Multiprocessing \u00d75 \u00b7 rep 1/2", ["W1", "W2"], [0.1, 0.2], [3, 4])] * 3
    png, height, _ = C.utilization_grid(panels)
    assert png[:4] == PNG and height > 0


# ---------------------------------------------------------------- P5
FULL_A = "exp_20261207_033651_cf7461b0a90e44e78205cbdfd5f969b6"
FULL_B = "exp_20261207_033651_cf7461ffffffffffffffffffffffffff"


def test_short_id_cuts_long_hex_and_keeps_short_ids():
    assert D.short_id(FULL_A) == "20261207_033651_cf7461"
    assert D.short_id("exp_20261205_223537_7279") == "20261205_223537_7279"


def test_short_ids_are_made_unique_on_collision():
    out = D.unique_short_ids([FULL_A, FULL_B, FULL_A])
    assert len(set(out.values())) == 2
    assert out[FULL_A].startswith("20261207_033651_cf7461") and out[FULL_A] != out[FULL_B]


def test_report_uses_unique_short_ids_and_keeps_r_id():
    a = seq_exp(1, engine="kmeans", t=0.4, size=1000)
    b = make_exp(2, engine="kmeans", mode="multiprocessing", workers=2, t=0.2, size=1000)
    a["id"], b["id"] = FULL_A, FULL_B
    m = D.build_report([a, b])
    assert {r.id for r in m.experiments} == {FULL_A, FULL_B}
    assert len({r.short_id for r in m.experiments}) == 2
    assert all(len(r.short_id) < len(r.id) for r in m.experiments)
    assert {rr.data["short_id"] for g in m.groups for rr in g.rows} == {r.short_id for r in m.experiments}


def test_pdf_has_short_ids_in_tables_and_full_ids_once(tmp_path):
    a = seq_exp(1, engine="kmeans", t=0.4, size=1000)
    b = make_exp(2, engine="kmeans", mode="multiprocessing", workers=2, t=0.2, size=1000)
    a["id"], b["id"] = FULL_A, "exp_20261207_033700_0123456789abcdef0123456789abcdef"
    out = tmp_path / "r.pdf"
    P.export_pdf_report([a, b], str(out))
    text = "".join(pdf_text(out)).replace("\n", "")
    assert text.count(FULL_A[4:]) == 1                    # the full id appears once (reference note)
    assert "20261207_033651_cf7461" in text


# ---------------------------------------------------------------- P6
def _scaling(*exps):
    return D.worker_scaling(D.build_report(list(exps)))


def test_no_curve_when_each_mode_has_one_parallel_count():
    charts, notes = _scaling(seq_exp(1, t=1.0), make_exp(2, mode="multiprocessing", workers=5, t=0.4),
                             make_exp(3, mode="distributed", workers=3, t=0.6))
    assert charts == [] and notes and "no single execution mode" in notes[0]


def test_curve_when_one_mode_has_three_counts_with_baseline():
    charts, notes = _scaling(seq_exp(1, t=1.0), make_exp(2, mode="multiprocessing", workers=2, t=0.6),
                             make_exp(3, mode="multiprocessing", workers=4, t=0.4))
    assert len(charts) == 1 and set(charts[0]["series"]) == {"multiprocessing"}
    assert [w for w, _ in charts[0]["series"]["multiprocessing"]] == [1, 2, 4]


def test_mixed_modes_do_not_pool_their_counts():
    charts, _ = _scaling(seq_exp(1, t=1.0), make_exp(2, mode="multiprocessing", workers=2, t=0.6),
                         make_exp(3, mode="distributed", workers=4, t=0.4))
    assert charts == []


# ---------------------------------------------------------------- P10
def _insights_text(exps):
    items = P._insights(P._Kit(17), D.build_report(exps))
    return " ".join(getattr(i, "text", "") or str(getattr(i, "getPlainText", lambda: "")()) for i in items)


def test_even_spread_bullet_adds_idle_clause_only_when_idle(tmp_path):
    idle = [seq_exp(1, t=1.0), make_exp(2, workers=2, t=0.5, util={"pid-1": 0.1, "pid-2": 0.12},
                                        busy={"pid-1": 0.05, "pid-2": 0.06}, imbalance=1.03)]
    busy = [seq_exp(1, t=1.0), make_exp(2, workers=2, t=0.5, util={"pid-1": 0.8, "pid-2": 0.82},
                                        busy={"pid-1": 0.4, "pid-2": 0.41}, imbalance=1.03)]
    for exps, expect in ((idle, True), (busy, False)):
        out = tmp_path / f"{int(expect)}.pdf"
        P.export_pdf_report(exps, str(out))
        text = " ".join(pdf_text(out)).replace("\n", " ")
        assert "Work was evenly spread" in text
        assert ("but workers were mostly idle (see above)" in text) is expect
