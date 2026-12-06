"""Tests of the Performance PDF report (gui/reports): data layer, charts, PDF file, adapter wiring.

No display needed. Experiments are built with the project's own ``performance.adapters.make_record`` so the
synthetic records have exactly the stored schema; the numbers are chosen so every expected value can be
computed by hand (shown next to each assertion). Nothing here is a benchmark: everything runs in milliseconds.
"""

import json
import os
import subprocess
import sys
import threading

import pytest

import experiment_manager  # noqa: F401  (must be imported before numpy/pandas; see gui/tests/conftest.py)
from performance.adapters import make_record
from performance.metrics import load_imbalance

from gui import reports
from gui.adapters.experiment_manager_adapter import AdapterError
from gui.reports import charts as C
from gui.reports import pdf_report as P
from gui.reports import report_data as D

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# ====================================================================== synthetic stored experiments
def make_exp(n, engine="graph_degree", mode="multiprocessing", workers=2, size=5000, t=1.0, chunk=2500, util=None,
             busy=None, imbalance=None, task_times=None, status="completed", error=None, reps=1, fault_injected=False,
             fault_events=None, scheduling="dynamic", created="2026-12-05T10:00:00", **extra):
    cfg_engine = "graph" if engine.startswith("graph_") else engine
    algorithm = engine[6:] if engine.startswith("graph_") else None
    records = [make_record(engine, mode, workers, size, t * (1 + 0.05 * i), chunk_size=chunk, scheduling=scheduling,
                           worker_utilization=util, worker_busy=busy, load_imbalance=imbalance,
                           task_times=task_times, n_tasks=len(task_times) if task_times else None,
                           completed_tasks=len(task_times) if task_times else None, failed_tasks=0,
                           peak_memory_mb=120.0, avg_cpu_percent=35.0, peak_cpu_percent=60.0,
                           status="completed" if status in ("completed", "partial") else status,
                           fault_injected=fault_injected, **extra) for i in range(reps)]
    return {"id": f"exp_20261205_1000{n:02d}_{n:04x}", "name": f"experiment {n}", "created_at": created,
            "status": status, "error": error, "wall_time": t * reps, "fault_events": fault_events or [],
            "config": {"engine": cfg_engine, "algorithm": algorithm, "mode": mode, "n_workers": workers,
                       "data_size": size, "chunk_size": chunk, "scheduling": scheduling, "repetitions": reps,
                       "seed": 42},
            "records": records}


def seq_exp(n, **kw):
    return make_exp(n, mode="sequential", workers=1, **kw)


def pdf_text(path):
    pypdf = pytest.importorskip("pypdf")
    reader = pypdf.PdfReader(str(path))
    return [page.extract_text() for page in reader.pages]


# ====================================================================== imports / packaging
def test_package_exposes_the_report_api_and_modules_are_the_ones_used():
    assert callable(reports.export_pdf_report) and callable(reports.build_report)
    assert issubclass(reports.ReportDependencyError, RuntimeError)
    assert P.D is D and P.C is C          # pdf_report really builds on report_data and charts (no private copies)


def test_report_modules_import_without_tk_or_reportlab_side_effects():
    """Data/chart/PDF layers must stay Tk-free: the PDF is built on a background thread."""
    code = ("import experiment_manager, sys; import gui.reports.report_data, gui.reports.charts, gui.reports; "
            "bad = [m for m in ('tkinter', 'customtkinter', 'reportlab', 'matplotlib.pyplot') if m in sys.modules]; "
            "sys.exit('unexpected imports: %s' % bad if bad else 0)")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr + done.stdout


# ====================================================================== worker identifiers
def test_worker_labels_are_never_truncated_or_negative():
    assert D.worker_label("pid-16460") == "PID 16460"
    assert D.worker_label("pid-7") == "PID 7"
    assert D.worker_label(3) == "W3" and D.worker_label("3") == "W3"
    assert D.worker_label("tcp://127.0.0.1:5000") == "tcp://127.0.0.1:5000"
    assert not D.worker_label("pid-16460").startswith("-")      # the legacy chart produced '-16460'


# ====================================================================== load imbalance
def _workers(util, busy, workers=2, mode="multiprocessing", imbalance=None):
    exp = make_exp(1, workers=workers, mode=mode, util=util, busy=busy, imbalance=imbalance)
    return D.summarize_experiment_for_report(exp).workers


def test_load_imbalance_is_max_over_mean_of_busy_times():
    w = _workers({"pid-1": 0.9, "pid-2": 0.3}, {"pid-1": 0.9, "pid-2": 0.3})
    assert w.imbalance == pytest.approx(0.9 / 0.6) == pytest.approx(load_imbalance([0.9, 0.3]))
    assert w.imbalance_status == "derived" and w.observed_workers == 2
    assert [r.label for r in w.rows] == ["PID 1", "PID 2"]


def test_balanced_workers_give_exactly_one():
    assert _workers({"pid-1": 0.5, "pid-2": 0.5}, {"pid-1": 0.5, "pid-2": 0.5}).imbalance == pytest.approx(1.0)


def test_recomputed_imbalance_wins_over_a_wrong_stored_value_and_says_so():
    w = _workers({"pid-1": 0.9, "pid-2": 0.3}, {"pid-1": 0.9, "pid-2": 0.3}, imbalance=1.0)
    assert w.imbalance == pytest.approx(1.5)
    assert any("differs" in n for n in w.notes)


def test_one_observed_worker_out_of_four_gives_no_imbalance_and_a_reason():
    w = _workers({"pid-1": 0.8}, {"pid-1": 0.8}, workers=4)
    assert w.imbalance is None and w.imbalance_status == "unavailable"
    assert "only 1 of 4" in w.imbalance_reason
    assert w.observed_workers == 1 and w.configured_workers == 4      # configured workers are NOT invented as bars


def test_sequential_run_has_no_imbalance_because_there_is_nothing_to_balance():
    w = D.summarize_experiment_for_report(seq_exp(1, util={"pid-1": 0.7}, busy={"pid-1": 0.7})).workers
    assert w.imbalance is None and w.imbalance_status == "not_applicable"


def test_missing_worker_data_is_unavailable_not_zero():
    w = _workers(None, None)
    assert not w.available and w.rows == [] and "did not record" in w.reason
    assert w.imbalance is None


def test_invalid_utilization_values_are_dropped_not_clamped_into_the_report():
    w = _workers({"pid-1": 0.5, "pid-2": -0.2, "pid-3": 1.7, "pid-4": "x"}, {"pid-1": 0.5}, workers=4)
    assert [r.key for r in w.rows] == ["pid-1"]
    assert any("3 stored utilization value(s)" in n for n in w.notes)
    all_bad = _workers({"pid-1": -1, "pid-2": 5}, None)
    assert not all_bad.available and "invalid" in all_bad.reason


def test_workers_are_never_averaged_across_repetitions():
    exp = make_exp(1, reps=3, util={"pid-1": 0.5, "pid-2": 0.5}, busy={"pid-1": 0.5, "pid-2": 0.5})
    for i, rec in enumerate(exp["records"]):                          # every repetition used different processes
        rec["worker_utilization"] = {f"pid-{10 * i + 1}": 0.5, f"pid-{10 * i + 2}": 0.5}
        rec["worker_busy"] = dict(rec["worker_utilization"])
    w = D.summarize_experiment_for_report(exp).workers
    # times are t, 1.05t, 1.10t -> the median-time repetition is no. 2; its own two workers are shown, not all 6
    assert w.rep_total == 3 and w.rep_index == 2 and w.observed_workers == 2
    assert [r.key for r in w.rows] == ["pid-11", "pid-12"]


# ====================================================================== speedup / efficiency baselines
def _groups(*experiments):
    return D.build_report(list(experiments)).groups


def test_speedup_and_efficiency_come_from_a_matching_sequential_run():
    (g,) = _groups(seq_exp(1, t=1.0, chunk=2500), make_exp(2, workers=2, t=0.6, chunk=2500))
    compared = [r for r in g.rows if r.role == "compared"]
    assert len(compared) == 1
    d = compared[0]
    assert d.data["speedup"] == pytest.approx(1.0 / 0.6)             # S = T_seq / T_par
    assert d.data["efficiency"] == pytest.approx((1.0 / 0.6) / 2)    # E = S / p
    assert d.baseline_time == pytest.approx(1.0) and d.baseline_match == "same chunk size"


def test_baseline_with_a_different_chunk_size_is_labelled_as_such():
    (g,) = _groups(seq_exp(1, t=1.0, chunk=1000), make_exp(2, workers=2, t=0.6, chunk=2500))
    d = next(r for r in g.rows if r.role == "compared")
    assert d.baseline_match.startswith("fastest sequential run")


def test_no_speedup_without_a_sequential_run():
    (g,) = _groups(make_exp(1, workers=2, t=0.6))
    row = g.rows[0]
    assert row.role == "no_baseline" and row.data["speedup"] is None and row.data["efficiency"] is None
    assert "no sequential run" in row.reason


def test_a_sequential_run_of_another_data_size_is_not_a_baseline():
    groups = _groups(seq_exp(1, size=1000, t=0.1), make_exp(2, size=5000, workers=2, t=0.6))
    parallel = next(r for g in groups for r in g.rows if r.data["mode"] == "multiprocessing")
    assert parallel.role == "no_baseline" and parallel.data["speedup"] is None


def test_a_sequential_run_of_another_algorithm_is_not_a_baseline():
    groups = _groups(seq_exp(1, engine="graph_pagerank", t=0.1), make_exp(2, engine="graph_degree", workers=2, t=0.6))
    parallel = next(r for g in groups for r in g.rows if r.data["mode"] == "multiprocessing")
    assert parallel.role == "no_baseline"


def test_fault_injected_and_failed_runs_never_enter_a_comparison_and_are_listed():
    exps = [seq_exp(1, t=1.0), make_exp(2, workers=2, t=0.5, fault_injected=True),
            make_exp(3, workers=2, t=0.4, status="failed", error="boom")]
    model = D.build_report(exps)
    assert all(r.role != "compared" for g in model.groups for r in g.rows)
    reasons = {(sid, reason) for sid, _rep, reason in model.excluded}
    assert any("fault injection" in reason for _sid, reason in reasons)
    assert any("status 'failed'" in reason for _sid, reason in reasons)


# ====================================================================== other metrics are not invented
def test_sequential_runs_have_no_communication_overhead_or_startup_cost():
    row = D.summarize_experiment_for_report(seq_exp(1, communication_overhead=0.5))
    assert row.overhead is None and "not applicable" in row.overhead_note
    assert row.startup_median is None and "not applicable" in row.startup_note


def test_unrecorded_metrics_stay_none():
    row = D.summarize_experiment_for_report(make_exp(1, workers=2))
    assert row.overhead is None and row.startup_median is None and row.task_stats == {}
    assert D.f_num(row.overhead) == D.NA and D.f_seconds(None) == D.NA and D.f_mb(None) == D.NA


def test_cpu_basis_follows_the_engine_that_produced_the_record():
    assert D.cpu_basis("monte_carlo") == D.CPU_BASIS_SYSTEM
    assert D.cpu_basis("graph_degree") == D.CPU_BASIS_TREE
    assert D.cpu_basis("something_new") == D.CPU_BASIS_UNKNOWN


# ====================================================================== charts
@pytest.mark.parametrize("make_png", [
    lambda: C.bar_chart(["a", "b"], [1.0, 2.0], ["#2563eb", "#ea580c"], "t", "y", whiskers=[(0.8, 1.2), None]),
    lambda: C.line_chart({"multiprocessing": [(1, 1.0), (2, 1.7), (4, 2.5)]}, "t", "x", "y", ideal=[1, 2, 4]),
    lambda: C.line_chart({"multiprocessing": [(1, 1.0), (2, 0.9)]}, "t", "x", "y", baseline=1.0),
    lambda: C.scalability_chart({"sequential": [(1e3, 0.1), (1e4, 1.0)], "multiprocessing": [(1e3, 0.2), (1e4, 0.7)]},
                                "t"),
    lambda: C.worker_utilization_chart(["PID 1", "PID 2", "PID 3"], [0.9, 0.5, 0.1], "t"),
    lambda: C.histogram_chart([0.1, 0.2, 0.2, 0.3, 0.9], "t", "x"),
    lambda: C.histogram_chart([0.5] * 5, "t", "x"),                     # all-equal values must not crash
])
def test_every_chart_returns_a_png(make_png):
    png = make_png()
    assert png.startswith(PNG_SIGNATURE) and len(png) > 2000


def test_worker_chart_has_one_bar_per_real_worker_and_a_fixed_percent_axis():
    import io
    from matplotlib.figure import Figure
    captured = {}
    original = C._png
    C._png = lambda fig: captured.setdefault("fig", fig) and original(fig)
    try:
        C.worker_utilization_chart(["PID 16460", "PID 16461"], [0.9, 0.4], "t")
    finally:
        C._png = original
    ax = captured["fig"].axes[0]
    assert isinstance(captured["fig"], Figure)                            # object API, not pyplot (thread-safe)
    assert len(ax.patches) == 2 and ax.get_ylim() == (0, 115)
    assert ax.get_xlim()[0] < 0 < 1 < ax.get_xlim()[1] and [t.get_text() for t in ax.get_xticklabels()] == [
        "PID 16460", "PID 16461"]
    io.BytesIO()


# ====================================================================== the PDF itself
def test_pdf_with_baseline_workers_and_tasks_contains_the_computed_numbers(tmp_path):
    out = tmp_path / "r.pdf"
    exps = [seq_exp(1, t=1.0, chunk=2500, task_times=[0.2, 0.3, 0.25, 0.25]),
            make_exp(2, workers=2, t=0.6, chunk=2500, task_times=[0.2, 0.3, 0.25, 0.25],
                     util={"pid-16460": 0.9, "pid-16461": 0.3}, busy={"pid-16460": 0.9, "pid-16461": 0.3})]
    assert P.export_pdf_report(exps, str(out)) == str(out)
    pages = pdf_text(out)
    text = "\n".join(pages)
    assert out.read_bytes().startswith(b"%PDF")
    assert "1.67" in text and "83%" in text                  # speedup 1.0/0.6, efficiency 0.833
    assert "1.50" in text                                    # load imbalance max/mean = 0.9/0.6
    assert "PID 16460" in text and "PID 16461" in text
    assert "max(busy)" in text and "T_seq / T_par" in text   # formulas are documented
    assert "90.0%" in text and "30.0%" in text               # per-worker values are printed, not only drawn
    assert all(f"Page {i} of {len(pages)}" in p.replace("\n", " ") for i, p in enumerate(pages, 1))


def test_pdf_without_baseline_says_na_and_never_prints_a_speedup(tmp_path):
    out = tmp_path / "r.pdf"
    P.export_pdf_report([make_exp(1, workers=2, t=0.6)], str(out))
    text = "\n".join(pdf_text(out))
    assert "no baseline" in text and "N/A" in text
    import re
    assert not re.search(r"\d\.\d\d\s*×", text)                       # no 'x.xx×' speedup figure anywhere


def test_empty_selection_produces_a_readable_pdf(tmp_path):
    out = tmp_path / "empty.pdf"
    P.export_pdf_report([], str(out))
    text = "\n".join(pdf_text(out))
    assert "No experiments were selected" in text
    assert len(pdf_text(out)) == 1


def test_partial_and_garbage_records_do_not_crash_the_report(tmp_path):
    broken = [
        {"id": "exp_x", "config": {}, "records": []},                                       # nothing at all
        {"id": "exp_y", "name": "n", "config": {"engine": "graph", "mode": "multiprocessing", "n_workers": "?"},
         "records": [None, {"execution_time": "fast", "worker_utilization": "oops", "task_times": [None, "a"]}],
         "status": "failed", "error": "x" * 5000},
        make_exp(3, util={"pid-1": float("nan"), "pid-2": 0.5}, busy={"pid-2": float("inf")}),
        "not a dict",
    ]
    out = tmp_path / "broken.pdf"
    P.export_pdf_report(broken, str(out))
    text = "\n".join(pdf_text(out))
    assert "x" * 700 not in text                                     # long error messages are truncated


def test_special_characters_in_names_and_errors_do_not_break_the_markup(tmp_path):
    exp = make_exp(1, status="failed", error="<b>bad</b> & <unclosed ‹tag› 100%")
    exp["name"] = "A&B <test>"
    out = tmp_path / "markup.pdf"
    P.export_pdf_report([exp], str(out))
    assert "<unclosed" in "\n".join(pdf_text(out))


def test_many_experiments_paginate_dynamically_and_charts_are_capped(tmp_path):
    exps = []
    for i in range(1, 61):
        engine = ("graph_degree", "graph_pagerank", "monte_carlo")[i % 3]
        size = (2000, 5000)[i % 2]
        if i % 6 == 0:
            exps.append(seq_exp(i, engine=engine, size=size, t=1.0 + i / 100))
        else:
            n = 2 + i % 4
            util = {f"pid-{1000 + 10 * i + k}": 0.4 + 0.1 * k for k in range(n)}
            exps.append(make_exp(i, engine=engine, size=size, workers=n, t=0.5 + i / 100, util=util, busy=dict(util),
                                 task_times=[0.1 + 0.01 * k for k in range(8)]))
    out = tmp_path / "many.pdf"
    P.export_pdf_report(exps, str(out))
    pages = pdf_text(out)
    assert len(pages) >= 6
    assert all(f"Page {i} of {len(pages)}" in p.replace("\n", " ") for i, p in enumerate(pages, 1))
    text = "\n".join(pages)
    assert f"shown for {P.MAX_UTILIZATION_CHARTS} of" in text.replace("\n", " ")
    assert text.count("Figure ") >= 1


def test_a_single_worker_experiment_gets_no_one_bar_chart(tmp_path):
    """Sequential run with one measured worker: the value is in the table, there is no chart of one bar."""
    import re
    out = tmp_path / "seq.pdf"
    P.export_pdf_report([seq_exp(1, util={"pid-5": 0.7}, busy={"pid-5": 0.7})], str(out))
    text = "\n".join(pdf_text(out))
    assert "70%" in text and "no utilization chart" in text
    assert not re.search(r"Figure \d+\. .*utilization of each of the", text, re.S)


def test_failed_build_leaves_an_existing_report_untouched_and_no_temp_files(tmp_path, monkeypatch):
    out = tmp_path / "keep.pdf"
    out.write_bytes(b"%PDF-old")
    monkeypatch.setattr(P, "_build", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disk on fire")))
    with pytest.raises(RuntimeError, match="disk on fire"):
        P.export_pdf_report([seq_exp(1)], str(out))
    assert out.read_bytes() == b"%PDF-old" and [p.name for p in tmp_path.iterdir()] == ["keep.pdf"]


def test_exporting_to_a_folder_path_is_a_clear_error(tmp_path):
    with pytest.raises(IsADirectoryError):
        P.export_pdf_report([seq_exp(1)], str(tmp_path))


def test_missing_reportlab_gives_an_install_hint(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "reportlab", None)               # makes `import reportlab` raise ImportError
    with pytest.raises(P.ReportDependencyError, match="pip install reportlab"):
        P.export_pdf_report([seq_exp(1)], str(tmp_path / "x.pdf"))


def test_concurrent_exports_from_several_threads_all_succeed(tmp_path):
    errors, paths = [], [tmp_path / f"t{i}.pdf" for i in range(4)]

    def work(path, i):
        try:
            util = {"pid-1": 0.9, "pid-2": 0.4}
            P.export_pdf_report([seq_exp(1, t=1.0), make_exp(i + 2, workers=2, t=0.7, util=util, busy=dict(util),
                                                             task_times=[0.1, 0.2, 0.3, 0.4])], str(path))
        except BaseException as exc:            # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(p, i)) for i, p in enumerate(paths)]
    [t.start() for t in threads]
    [t.join(120) for t in threads]
    assert not errors
    assert all(p.read_bytes().startswith(b"%PDF") and p.stat().st_size > 5000 for p in paths)


# ====================================================================== adapter wiring (what the GUI buttons call)
def _store(adapter, *experiments):
    for exp in experiments:
        adapter.manager._save(exp)
    return [e["id"] for e in experiments]


def test_adapter_export_pdf_uses_the_gui_report_not_the_legacy_exporter(adapter, tmp_path, monkeypatch):
    ids = _store(adapter, seq_exp(1, t=1.0), make_exp(2, workers=2, t=0.6, util={"pid-16460": 0.9, "pid-16461": 0.3},
                                                      busy={"pid-16460": 0.9, "pid-16461": 0.3}))
    monkeypatch.setattr(adapter.manager, "export_pdf",
                        lambda *a, **k: pytest.fail("the legacy experiment_manager PDF exporter was used"))
    out = tmp_path / "gui.pdf"
    assert adapter.export_pdf(str(out), ids) == str(out)
    text = "\n".join(pdf_text(out))
    assert "PID 16460" in text and "-16460" not in text.replace("PID 16460", "")


def test_adapter_export_pdf_without_ids_exports_everything_stored(adapter, tmp_path):
    _store(adapter, seq_exp(1), make_exp(2, workers=2), make_exp(3, workers=4))
    out = tmp_path / "all.pdf"
    adapter.export_pdf(str(out))
    assert "3 experiment(s)" in "\n".join(pdf_text(out))


def test_adapter_export_pdf_with_an_empty_id_list_gives_the_empty_report(adapter, tmp_path):
    adapter.export_pdf(str(tmp_path / "e.pdf"), [])
    assert "No experiments were selected" in "\n".join(pdf_text(tmp_path / "e.pdf"))


def test_adapter_export_pdf_reports_a_missing_experiment(adapter, tmp_path):
    with pytest.raises(AdapterError, match="not found"):
        adapter.export_pdf(str(tmp_path / "x.pdf"), ["exp_does_not_exist"])
    assert not (tmp_path / "x.pdf").exists()


def test_adapter_export_pdf_reports_an_unreadable_experiment_file(adapter, tmp_path):
    (exp_id,) = _store(adapter, seq_exp(1))
    path = adapter.manager._path(exp_id)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("{ truncated")
    with pytest.raises(AdapterError, match="cannot read"):
        adapter.export_pdf(str(tmp_path / "x.pdf"), [exp_id])
    with pytest.raises(AdapterError, match="cannot read"):
        adapter.export_pdf(str(tmp_path / "y.pdf"))                    # ids=None also reads the corrupt file


def test_adapter_passes_the_engine_catalogue_so_labels_are_friendly(adapter, tmp_path):
    ids = _store(adapter, make_exp(1, engine="graph_degree"), seq_exp(2, engine="monte_carlo", size=100000))
    adapter.export_pdf(str(tmp_path / "n.pdf"), ids)
    text = "\n".join(pdf_text(tmp_path / "n.pdf"))
    assert "Graph Analytics" in text and "Monte Carlo" in text
    json.dumps({"ok": True})


# ====================================================================== pandas fillna regression
def _mixed_chunk_experiments():
    """A sequential run without a chunk size and a parallel run with one: pandas makes that column float64+NaN,
    which ``analysis.build_comparison`` used to fill with the string '-' (Pandas4Warning on pandas 3.1)."""
    return [seq_exp(1, t=8.0, chunk=None), make_exp(2, workers=4, t=2.0, chunk=2500)]


def test_report_with_missing_and_present_chunk_sizes_raises_no_pandas_warning(tmp_path):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")           # the 'str is not supported as a fill value for float64' warning
        model = D.build_report(_mixed_chunk_experiments())
        reports.export_pdf_report(_mixed_chunk_experiments(), str(tmp_path / "mixed.pdf"))
    assert (tmp_path / "mixed.pdf").read_bytes().startswith(b"%PDF")
    df = model.comparison_df
    times = dict(zip(df["mode"], df["execution_time"]))
    assert times == {"sequential": pytest.approx(8.0), "multiprocessing": pytest.approx(2.0)}
    assert df.loc[df["mode"] == "multiprocessing", "speedup"].iloc[0] == pytest.approx(4.0)     # 8.0 / 2.0, unchanged


def test_adapter_compare_has_the_same_rows_without_the_warning(tmp_path):
    import warnings
    from gui.adapters.experiment_manager_adapter import ExperimentManagerAdapter
    adapter = ExperimentManagerAdapter(results_dir=tmp_path / "results")
    exps = _mixed_chunk_experiments()
    adapter.manager.records = lambda ids=None: [r for e in exps for r in e["records"]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        df = adapter.compare([e["id"] for e in exps])
    assert len(df) == 2 and set(df["mode"]) == {"sequential", "multiprocessing"}
    assert set(df["chunk_size"]) <= {"-", 2500, 2500.0}
    assert adapter.compare([]).empty
