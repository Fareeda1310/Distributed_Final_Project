"""Regression tests for the PDF report audit (gui/reports).

The fixtures use the stored values of two real graph-degree experiments (sequential vs multiprocessing x2, 50,000
nodes, 5 repetitions each): the sequential engine has no chunk size, the multiprocessing engine uses 25,000 and does
not report pool start-up, and the multiprocessing run is ~41x slower than the sequential one.
"""

import warnings

import pytest

import experiment_manager  # noqa: F401  (must be imported before numpy/pandas; see gui/tests/conftest.py)
from performance.adapters import make_record

from gui import reports
from gui.reports import charts as C
from gui.reports import pdf_report as P
from gui.reports import report_data as D

SEQ_T = [0.0080097, 0.0081561, 0.0082598, 0.0086077, 0.0091068]
MP_T = [0.3334, 0.3373, 0.33987, 0.3409, 0.4818]


def graph_exp(n, mode, times, workers=1, chunk=None, scale=1.0, cpu_seconds=None, cores=None, created="2026-12-06T03:53:35"):
    recs = []
    for t in times:
        t = t * scale
        recs.append(make_record(
            "graph_degree", mode, workers, 50000, t, chunk_size=chunk, scheduling=None, startup_time=None,
            n_tasks=workers, completed_tasks=workers, failed_tasks=0, peak_memory_mb=200.0 if workers > 1 else 111.0,
            memory_increase_mb=90.0 if workers > 1 else 6.0, avg_cpu_percent=11.4, peak_cpu_percent=17.6,
            cpu_seconds=cpu_seconds if cpu_seconds is not None else (0.65625 if workers > 1 else 0.046875),
            cores_used=cores if cores is not None else (1.83 if workers > 1 else 1.44)))
    return {"id": f"exp_20261206_0353{n:02d}_{n:04x}", "name": f"e{n}", "created_at": created, "status": "completed",
            "error": None, "wall_time": sum(times), "fault_events": [],
            "config": {"engine": "graph", "algorithm": "degree", "mode": mode, "n_workers": workers,
                       "data_size": 50000, "chunk_size": None, "scheduling": "dynamic", "repetitions": len(times),
                       "seed": 42},
            "records": recs}


def seq(n=1, **kw):
    return graph_exp(n, "sequential", SEQ_T, **kw)


def mp(n=2, **kw):
    return graph_exp(n, "multiprocessing", MP_T, workers=2, chunk=25000, **kw)


def pdf_text(path):
    pypdf = pytest.importorskip("pypdf")
    return [p.extract_text() for p in pypdf.PdfReader(str(path)).pages]


def export(tmp_path, *exps):
    out = tmp_path / "r.pdf"
    reports.export_pdf_report(list(exps), str(out))
    return pdf_text(out)


def rows_of(model):
    return [r for g in model.groups for r in g.rows]


# ------------------------------------------------------------------ F2: no "best" for a slowdown
def test_parallel_slower_than_sequential_is_not_called_best(tmp_path):
    model = D.build_report([seq(), mp()])
    kpi = next(k for k in D.headline_kpis(model) if k.label == "Best speedup")
    assert kpi.value.endswith("\u00d7") and kpi.value[:-1] == f"{float(kpi.value[:-1]):.2f}" and kpi.tone == "warn"
    assert "41" in kpi.sub and "slower" in kpi.sub
    text = " ".join(export(tmp_path, seq(), mp()))
    assert "no parallel configuration beat the sequential baseline" in text
    assert "best configuration" not in text


def test_a_real_speedup_is_still_reported_as_best():
    model = D.build_report([seq(), mp(scale=0.01)])           # 0.0034 s vs 0.0083 s -> 2.4x
    kpi = next(k for k in D.headline_kpis(model) if k.label == "Best speedup")
    assert kpi.available and kpi.value.endswith("\u00d7") and float(kpi.value[:-1]) > 1.0


# ------------------------------------------------------------------ F1: timing includes pool start-up
def test_graph_multiprocessing_is_flagged_as_including_pool_startup(tmp_path):
    model = D.build_report([seq(), mp()])
    by_mode = {r.mode: r for r in model.experiments}
    assert by_mode["multiprocessing"].timing_includes_startup and not by_mode["sequential"].timing_includes_startup
    text = " ".join(export(tmp_path, seq(), mp()))
    assert "compute phase only" not in text
    assert "end-to-end" in text and "worker pool" in text


# ------------------------------------------------------------------ F3: experiments are never pooled
def test_two_experiments_with_the_same_configuration_are_two_rows():
    slow = mp(3, scale=3.0, created="2026-12-06T04:00:00")
    model = D.build_report([seq(), mp(), slow])
    compared = [r for r in rows_of(model) if r.role == "compared"]
    assert len(compared) == 2
    assert sorted(round(r.data["execution_time"], 3) for r in compared) == [0.340, 1.02]
    assert all(r.data["repetitions"] == 5 for r in compared)
    assert {round(r.data["speedup"], 4) for r in compared} == {round(SEQ_T[2] / MP_T[2], 4),
                                                                round(SEQ_T[2] / (MP_T[2] * 3), 4)}
    df = model.comparison_df                                # the DataFrame carries the same speedups
    assert df["speedup"].notna().sum() == 2


# ------------------------------------------------------------------ F5: baseline provenance
def test_unchunked_sequential_baseline_is_not_called_a_chunk_size_mismatch():
    model = D.build_report([seq(), mp()])
    (row,) = [r for r in rows_of(model) if r.role == "compared"]
    assert row.baseline_time == pytest.approx(SEQ_T[2], rel=1e-6)          # carried, not reconstructed
    assert "different chunk size" not in row.baseline_match
    assert row.baseline_match.startswith("fastest sequential run") and "not chunked" in row.baseline_match


# ------------------------------------------------------------------ F4 / F9: CPU of very short runs
def test_cpu_is_withheld_for_a_run_shorter_than_the_cpu_timer_resolution(tmp_path):
    model = D.build_report([seq(), mp()])
    s = next(r for r in model.experiments if r.is_sequential)
    m = next(r for r in model.experiments if not r.is_sequential)
    assert s.cpu_avg is None and s.cpu_peak is None and s.cpu_cores is None and "too short" in s.cpu_note
    assert m.cpu_avg == pytest.approx(11.4) and m.cpu_peak == pytest.approx(17.6) and m.cpu_cores == pytest.approx(1.83)
    assert dict(D.coverage_row(s))["CPU"] == "short" and dict(D.coverage_row(m))["CPU"] == "yes"
    assert "10.2%" not in " ".join(export(tmp_path, seq(), mp()))


def test_cpu_window_much_longer_than_the_run_is_withheld():
    # 0.5 s runs but cpu_seconds / cores_used = 2 s of monitored time -> the % describes something else
    slow = graph_exp(5, "multiprocessing", [0.5] * 5, workers=2, chunk=25000, cpu_seconds=2.0, cores=1.0)
    (row,) = D.build_report([slow]).experiments
    assert row.cpu_avg is None and "longer than the execution time" in row.cpu_note


# ------------------------------------------------------------------ F6 / F7: memory and task counts
def test_memory_increase_and_tasks_per_repetition_are_reported():
    model = D.build_report([seq(), mp()])
    m = next(r for r in model.experiments if not r.is_sequential)
    s = next(r for r in model.experiments if r.is_sequential)
    assert m.memory_increase_mb == pytest.approx(90.0) and s.memory_increase_mb == pytest.approx(6.0)
    assert (s.tasks_per_rep, m.tasks_per_rep, m.failed_per_rep) == (1, 2, 0)
    kpis = {k.label: k for k in D.headline_kpis(model)}
    assert kpis["Repetitions recorded"].value == "10"                      # 5 + 5, not "15 tasks"
    assert "+90" in kpis["Highest peak memory"].sub and "Multiprocessing" in kpis["Highest peak memory"].sub
    assert "Tasks executed" not in kpis


# ------------------------------------------------------------------ F8: scheduling shown only if the run used it
def test_scheduling_default_of_the_config_is_not_shown_for_an_engine_that_ignores_it(tmp_path):
    model = D.build_report([seq(), mp()])
    assert all(r.scheduling is None for r in model.experiments)            # config says "dynamic", records say None
    assert "dynamic" not in " ".join(export(tmp_path, seq(), mp()))


# ------------------------------------------------------------------ F15 / F16 / F17 / F18 / F14
def test_representative_repetition_is_the_one_closest_to_the_median():
    recs = [{"execution_time": t} for t in (1.0, 2.0, 3.0, 10.0)]
    rec, idx = D.representative_record(recs)
    assert D._median([r["execution_time"] for r in recs]) == 2.5 and (rec["execution_time"], idx) == (2.0, 1)
    odd, i = D.representative_record([{"execution_time": t} for t in (5.0, 1.0, 3.0)])
    assert (odd["execution_time"], i) == (3.0, 2)


def test_sequential_run_has_no_worker_data_cell_marked_missing():
    s = next(r for r in D.build_report([seq(), mp()]).experiments if r.is_sequential)
    assert dict(D.coverage_row(s))["Worker data"] == "na" and dict(D.coverage_row(s))["Start-up"] == "na"


def test_group_label_does_not_read_number_of_nodes():
    model = D.build_report([seq(), mp()])
    assert model.groups[0].label.endswith("50,000 nodes") and "number of" not in model.groups[0].label


def test_chart_labels_spell_out_the_chunk_size():
    label = P._chart_label("multiprocessing", 2, None, 25000, False, True)
    assert "chunk 25,000" in label and "c25" not in label


def test_boxplot_does_not_use_deprecated_arguments():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert C.task_box_chart(["a", "b"], [[0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.5]])[0][:4] == b"\x89PNG"


def test_dashboard_labels_use_the_same_time_unit_as_the_tables():
    png = C.comparison_dashboard(["seq", "mp", "mp4"], ["sequential", "multiprocessing", "multiprocessing"],
                                 [0.00826, 0.34, 0.3], [None, (0.333, 0.482), None], [1, 2, 4],
                                 [None, 0.02, 0.03], [None, 0.01, 0.01])
    assert png[:4] == b"\x89PNG" and D.f_seconds(0.00826) == "8.26 ms"


# ------------------------------------------------------------------ F11 / F12: layout and redundancy
def test_two_experiment_report_is_short_and_has_no_nearly_empty_page(tmp_path):
    # Charts are drawn even with only two experiments (comparison dashboard + resource usage), so the report
    # runs a little longer than the old chart-suppressed version; it must still have no near-empty page.
    pages = export(tmp_path, seq(), mp())
    assert len(pages) <= 4
    assert all(len(p.strip()) > 600 for p in pages), [len(p) for p in pages]


def test_charts_are_drawn_even_with_only_two_experiments(tmp_path):
    text = " ".join(export(tmp_path, seq(), mp()))
    assert "Figure 1" in text and "Figure 2" in text


def test_definitions_section_is_restored_as_a_dedicated_reference(tmp_path):
    text = " ".join(export(tmp_path, seq(), mp()))
    assert "Definitions and Measurement Notes" in text
    # The same formulas are also explained inline next to the tables that use them, so each appears twice: once
    # where it is first needed, and once more in the consolidated reference section at the end of the report.
    assert text.count("T_seq / T_par") == 2 and text.count("max(busy)") == 2
