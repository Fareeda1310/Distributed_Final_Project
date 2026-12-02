"""
Tests for the scaling runner's output handling (Member 3): automatic directory creation, a fresh
subfolder per run, no overwriting, refusal of the archived results, the three report files, and the
printed paths. ``unittest`` style: runs under pytest and plain ``python -m unittest``.

The end-to-end test runs the real runner on a 300-node graph (multiprocessing only, 1 repeat) - small
on purpose. The report-format tests feed hand-made rows to the report builders: they test formatting
and ranking only and are never presented as measurements. Everything is written under a temp directory.
"""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from graph_analytics.benchmarks import scaling_benchmark as sb
from graph_analytics.benchmarks.scaling_report import build_comparison_md, build_summary_md


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_main(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = sb.main(argv)
    return rc, out.getvalue()


class PrepareRunDir(unittest.TestCase):
    def test_default_directory_is_results_new(self):
        expected = Path(sb.__file__).resolve().parent / "results" / "new"
        self.assertEqual(Path(sb.DEFAULT_OUTPUT_DIR), expected)
        self.assertEqual(Path(sb.build_parser().parse_args([]).output_dir), expected)

    def test_creates_missing_parents_and_a_fresh_subfolder(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "deep" / "er" / "new"
            self.assertFalse(base.exists())
            run_dir = sb.prepare_run_dir(base, stamp="20260101_000000")
            self.assertTrue(base.is_dir())
            self.assertEqual(run_dir, base / "scaling_20260101_000000")
            self.assertTrue(run_dir.is_dir())
            self.assertEqual(list(run_dir.iterdir()), [])

    def test_existing_base_is_fine_and_nothing_is_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            first = sb.prepare_run_dir(base, stamp="S")
            sentinel = first / sb.CSV_NAME
            sentinel.write_text("earlier results\n", encoding="utf-8")
            before = _digest(sentinel)
            second = sb.prepare_run_dir(base, stamp="S")        # same timestamp: must NOT reuse `first`
            third = sb.prepare_run_dir(base, stamp="S")
            self.assertEqual(len({first, second, third}), 3)
            self.assertEqual(second.name, "scaling_S_2")
            self.assertEqual(third.name, "scaling_S_3")
            self.assertEqual(_digest(sentinel), before)
            self.assertEqual(list(second.iterdir()), [])

    def test_archived_results_are_refused_and_not_created(self):
        root = Path(sb.RESULTS_DIR)
        for target in (root, root / "old_results", root / "old_results" / "x", root / "new_results" / "y"):
            existed = target.exists()
            with self.assertRaises(ValueError, msg=str(target)):
                sb.prepare_run_dir(target)
            self.assertEqual(target.exists(), existed, f"{target} was created/removed")


class RunnerOutput(unittest.TestCase):
    ARGS = ["--sizes", "300", "--modes", "multiprocessing", "--workers", "2", "--repeats", "1",
            "--algorithms", "degree", "pagerank", "--allow-saturation"]

    def test_dry_run_creates_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "never_created"
            rc, _ = _run_main(["--dry-run", "--output-dir", str(target)] + self.ARGS)
            self.assertEqual(rc, 0)
            self.assertFalse(target.exists())
        before = Path(sb.DEFAULT_OUTPUT_DIR).exists()            # default dir: dry run must not create it either
        rc, _ = _run_main(["--dry-run"] + self.ARGS)
        self.assertEqual(rc, 0)
        self.assertEqual(Path(sb.DEFAULT_OUTPUT_DIR).exists(), before)

    def test_removed_output_prefix_is_rejected_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, text = _run_main(["--output", str(Path(tmp) / "x")] + self.ARGS)
            self.assertEqual(rc, 2)
            self.assertIn("--output", text)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_archived_output_dir_is_rejected(self):
        target = Path(sb.RESULTS_DIR) / "old_results"
        before = sorted(p.name for p in target.iterdir()) if target.exists() else None
        rc, text = _run_main(["--output-dir", str(target)] + self.ARGS)
        self.assertEqual(rc, 2)
        self.assertIn("archived", text)
        after = sorted(p.name for p in target.iterdir()) if target.exists() else None
        self.assertEqual(before, after)

    def test_end_to_end_saves_all_files_prints_paths_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "results" / "new"                 # does not exist yet
            old = Path(tmp) / "results" / "old_results"          # stand-in for archived results
            old.mkdir(parents=True)
            (old / "archived.csv").write_text("keep me\n", encoding="utf-8")
            archived_digest = _digest(old / "archived.csv")

            rc, text = _run_main(["--output-dir", str(base)] + self.ARGS)
            self.assertEqual(rc, 0, text)
            runs = sorted(p for p in base.iterdir() if p.is_dir())
            self.assertEqual(len(runs), 1)
            run = runs[0]
            self.assertTrue(run.name.startswith("scaling_"))
            names = sorted(p.name for p in run.iterdir())
            self.assertEqual(names, sorted([sb.CSV_NAME, sb.COMPARISON_NAME, sb.SUMMARY_NAME, sb.METADATA_NAME]))

            # raw measurements: sequential baseline + multiprocessing, both algorithms, all correct
            lines = (run / sb.CSV_NAME).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1 + 4)                  # header + (seq, mp) x (degree, pagerank)
            self.assertEqual(sum(l.endswith("PASS") or ",PASS," in l for l in lines[1:]), 4)

            comparison = (run / sb.COMPARISON_NAME).read_text(encoding="utf-8")
            self.assertIn("## Cold Run Comparison", comparison)
            self.assertIn("## Warm Run Comparison", comparison)
            self.assertLess(comparison.index("## Cold Run Comparison"), comparison.index("## Warm Run Comparison"))
            summary = (run / sb.SUMMARY_NAME).read_text(encoding="utf-8")
            self.assertIn("Speedup and efficiency vs Sequential", summary)
            self.assertIn("Only one graph size was measured", summary)
            meta = json.loads((run / sb.METADATA_NAME).read_text(encoding="utf-8"))
            self.assertIn("finished", meta)

            # exact directory and every generated file path are printed
            self.assertIn(str(run.resolve()), text)
            for name in names:
                self.assertIn(str((run / name).resolve()), text)

            # second run -> a NEW folder; the first run's files are byte-identical afterwards
            digests = {n: _digest(run / n) for n in names if n != sb.METADATA_NAME}
            rc2, _ = _run_main(["--output-dir", str(base)] + self.ARGS)
            self.assertEqual(rc2, 0)
            runs2 = sorted(p for p in base.iterdir() if p.is_dir())
            self.assertEqual(len(runs2), 2)
            self.assertIn(run, runs2)
            for n, d in digests.items():
                self.assertEqual(_digest(run / n), d)
            self.assertEqual(_digest(old / "archived.csv"), archived_digest)


def _row(algo, mode, workers, nodes, startup, ex, shutdown, cold_total, warm_exec, spw, spc, correct="PASS"):
    seq = mode == "sequential"
    return {"algorithm": algo, "mode": mode, "nodes": nodes, "workers": workers, "chunk_size": 100,
            "cold_startup_s": None if seq else startup, "cold_exec_s": ex,
            "cold_shutdown_s": None if seq else shutdown, "cold_total_s": cold_total,
            "warm_exec_median_s": warm_exec, "warm_total_s": warm_exec, "speedup_warm": spw,
            "speedup_cold": spc, "efficiency_warm": spw / workers, "efficiency_cold": spc / workers,
            "max_abs_diff": 0.0, "correct": correct, "status": "OK", "error": ""}


class ReportFormatting(unittest.TestCase):
    """Formatting / ranking only - synthetic rows, NOT measurements."""

    def _rows(self):
        return [
            _row("degree", "sequential", 1, 1000, 0.0, 0.5, 0.0, 0.5, 0.5, 1.0, 1.0),
            _row("degree", "multiprocessing", 2, 1000, 0.25, 0.125, 0.0625, 0.4375, 0.125, 4.0, 0.5 / 0.4375),
            _row("degree", "dask", 2, 1000, 1.0, 0.25, 0.5, 1.75, 0.25, 2.0, 0.4, correct="FAIL"),
            _row("degree", "sequential", 1, 2000, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0),
            _row("degree", "multiprocessing", 2, 2000, 0.25, 0.25, 0.0625, 0.5625, 0.25, 4.0, 1.0 / 0.5625),
        ]

    def test_comparison_has_separate_cold_and_warm_tables(self):
        md = build_comparison_md(self._rows())
        cold, warm = md.split("## Warm Run Comparison")
        self.assertIn("## Cold Run Comparison", cold)
        self.assertIn("Startup (s)", cold)
        self.assertIn("Shutdown (s)", cold)
        self.assertNotIn("Startup (s)", warm)
        self.assertNotIn("Shutdown (s)", warm)
        self.assertIn("0.2500", cold)                            # four decimals
        self.assertIn("timed_runs.py", cold)                     # the protocol is named, not hidden
        self.assertIn("n/a", cold)                               # sequential has no init
        self.assertIn("Multiprocessing *", cold)                 # best = lowest cold total among correct rows
        self.assertIn("Correctness FAILED", cold)                # failed row flagged, excluded from best
        self.assertNotIn("Distributed (Dask) *", md)

    def test_summary_sections_and_size_growth(self):
        md = build_summary_md(self._rows(), info={"python": "3.12"}, args={"sizes": [1000, 2000]})
        for heading in ("## Correctness against Sequential", "## Speedup and efficiency vs Sequential",
                        "## Best parallel configuration per graph", "## Scaling with graph size",
                        "## Scaling with worker count"):
            self.assertIn(heading, md)
        self.assertIn("1,000 -> 2,000", md)
        self.assertIn("x2.00", md)                               # 1000 -> 2000 nodes, 0.125 -> 0.25 s warm exec
        self.assertIn("4 of 5 measured configurations PASS", md)
        self.assertIn("Only one worker count was measured", md)

    def test_empty_rows_do_not_crash(self):
        self.assertIn("No measurements", build_comparison_md([]))
        self.assertIn("No measurements", build_summary_md([]))


if __name__ == "__main__":
    unittest.main()
