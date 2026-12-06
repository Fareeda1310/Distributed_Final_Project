# GUI Integration Guide (for Phase 2: Live Monitor + Results)

Phase 1 delivers the application shell, the **Configure & Run** screen, the backend adapter, the background
execution layer and the event bus. Phase 2 implements `screens/monitor_screen.py` and
`screens/results_screen.py` **without changing anything else**.

Run from the project root: `python -m gui.main`

---

## 1. Layout

```
gui/
  main.py                 entry point (python -m gui.main)
  main_window.py          MainWindow: sidebar + screen stack, toasts, event polling
  context.py              AppContext handed to every screen
  styles.py               colours / fonts / spacing  (use these, don't hard-code)
  screens/
    __init__.py           SCREENS registry (navigation order)         <- do not edit
    base_screen.py        BaseScreen contract
    configure_screen.py   Phase 1 (complete)
    monitor_screen.py     PLACEHOLDER -> Phase 2
    results_screen.py     PLACEHOLDER -> Phase 2
  components/             Sidebar, MetricCard, Card, LabeledEntry, ToastManager (reusable)
  services/
    event_bus.py          EventBus + Events names
    worker.py             ExperimentWorker thread + SystemSampler (psutil)
    controller.py         Controller (the only object screens call)
  adapters/experiment_manager_adapter.py   the only module that touches experiment_manager
  tests/
```

## 2. Screen registration and navigation

`screens/__init__.py` lists the screen classes in sidebar order. The main window builds each class **once**
as `Screen(parent, ctx)`, stacks them in one grid cell and shows one with `tkraise()`.

Phase 2 keeps the **class names** (`MonitorScreen`, `ResultsScreen`), their `key` (`"monitor"`, `"results"`),
`title`, and the constructor `(master, ctx)`. Replace only the bodies. Derive from `BaseScreen`:

```python
class MonitorScreen(BaseScreen):
    key = "monitor"; title = "Live Monitor"
    def __init__(self, master, ctx):
        super().__init__(master, ctx)
        self.subscribe(Events.EXPERIMENT_PROGRESS, self._on_progress)   # auto-unsubscribed on destroy
    def on_show(self): ...      # called each time the sidebar shows this screen (refresh data here)
    def on_hide(self): ...
```

`ctx` (`gui.context.AppContext`) provides:

| attribute | use |
|---|---|
| `ctx.controller` | start/stop, status, results, history (section 4) |
| `ctx.bus` | subscribe to events (section 5) |
| `ctx.notify(message, level)` | toast; level = `info` / `success` / `warning` / `error` |
| `ctx.navigate(key)` | e.g. `ctx.navigate("results")` |

A new screen can be added by appending a class to `SCREENS`; the sidebar builds itself from `key`/`title`.
The two placeholder bodies contain a 2-line demo subscription; delete it.

## 3. Threading rules (important)

* Experiments run on a background thread (`ExperimentWorker`). **Never touch Tk widgets from it.**
* The worker only calls `bus.publish(...)`, which enqueues. `MainWindow` drains the queue every 50 ms on the
  Tk thread, so **every subscriber callback runs on the UI thread** and may update widgets directly.
* Don't block in a subscriber (no `time.sleep`, no heavy file loads, no `compare()` over thousands of
  records). Run slow work in your own thread and bring the result back with `widget.after(0, fn)`.
* Windows: anything starting multiprocessing/Dask needs the `if __name__ == "__main__":` guard (already in `gui/main.py`).

## 4. Controller API

```python
c = ctx.controller
c.list_engines(only_available=False) -> [EngineInfo]       # adapter metadata + real availability
c.start_experiment(form: dict) -> StartResult(ok, run_id, message, errors, warnings)
c.stop_experiment() -> StopResult(ok, message)
c.state / c.is_busy / c.current_run_id                     # "idle" | "running" | "stopping"
c.get_run_status(run_id) -> dict | None                    # in-memory info for runs of THIS session
c.get_experiment_status(experiment_id) -> {id, status, error, created_at, wall_time} | None
c.get_result(experiment_id) -> full experiment dict | None  # see 6
c.get_history() -> [row, ...] newest first                 # see 7
c.last_experiment_id                                       # last stored experiment of this session
c.adapter                                                  # compare(ids), export_csv(path, ids), export_pdf(path, ids), delete_experiment(id)
```

Exactly one experiment can run at a time; `start_experiment` returns `ok=False` while busy.
`form` is the raw dict built by `ConfigureScreen.collect_form()` (strings are accepted).

## 5. Events and exact payloads

Subscribe with `bus.subscribe(Events.X, callback)` (returns an unsubscribe function) or `Events.ALL`.
Every payload also contains `event` (name) and `ts` (UNIX time). `run_id` is assigned by the GUI when a run is
submitted; `experiment_id` is the id of the stored experiment and only exists **after** the run ends
(the Experiment Manager creates it at the end).

| Event | Payload keys |
|---|---|
| `experiment_started` | `run_id`, `config` (dict of `ExperimentConfig`), `engine`, `mode`, `started_at` (ISO), `supports_progress` (bool), `supports_stop` (bool), `stop_note` (str) |
| `experiment_status_changed` | `run_id`, `status` (`submitted`/`running`/`stopping`/`completed`/`partial`/`failed`/`cancelled`), `previous_status`, `message` |
| `experiment_progress` | `run_id`, `progress` (0-1), `completed_tasks`, `failed_tasks`, `pending_tasks` (may be `None`), `total_tasks`, `elapsed` (s), `active_workers`, `raw` (the engine's untouched dict) |
| `monitoring_update` | `run_id`, `timestamp`, `source`, `cpu_percent`, `memory_mb`, `memory_percent`, `process_cpu_percent`, `process_memory_mb`, `active_workers`, `workers_seen` (unavailable values are `None`) |
| `experiment_completed` | `run_id`, `experiment_id`, `status` (`completed` or `partial`), `wall_time`, `experiment` (full dict) |
| `experiment_failed` | `run_id`, `experiment_id` (None if nothing was stored), `error` (str), `traceback` (str or None), `experiment` (dict or None) |
| `experiment_stopped` | `run_id`, `experiment_id`, `experiment` |

Ordering for a run: `experiment_started` -> `status_changed(submitted)` -> `status_changed(running)` ->
(`experiment_progress` / `monitoring_update` ...) -> `status_changed(<final>)` -> one terminal event
(`completed` / `failed` / `stopped`). The controller is already idle when the terminal event arrives, so a
screen may start a new run from that callback.

**`monitoring_update` has two sources, never mixed in one event:**
* `source="engine"`: values reported by the engine's `progress_cb` (Monte Carlo: system `cpu_percent`,
  `process_cpu_percent`, `memory_mb`, `active_workers`, `workers_seen`). Emitted with each progress report
  (max 10/s).
* `source="psutil"`: sampled once per second by `SystemSampler` for every run: system `cpu_percent`,
  system `memory_mb` / `memory_percent`, `process_memory_mb` (GUI process + children).
  This is the only live data for engines without progress (graph).

**Honesty rules baked in:** `experiment_progress` is published **only** when the engine itself reports
progress (`supports_progress` in `experiment_started` says whether to expect it). Graph runs emit none;
show an indeterminate "running" state. Do not synthesize percentages.

## 6. Experiment result structure (what `get_result` / `experiment` contains)

Stored by `ExperimentManager` as `results/experiments/<id>.json`:

```
{ id, name, created_at, status, error, wall_time,
  config: {engine, mode, data_size, n_workers, chunk_size, scheduling, repetitions, seed, algorithm, params, name},
  fault_events: [...],
  records: [ one per completed repetition: ] }
```

Each record (`performance/adapters.py: RECORD_FIELDS`): `engine, experiment, mode, scheduling, n_workers,
data_size, chunk_size, n_tasks, execution_time, startup_time, avg_cpu_percent, peak_cpu_percent,
peak_memory_mb, memory_increase_mb, completed_tasks, failed_tasks, communication_overhead,
overhead_fraction, load_imbalance, avg_task_time, min_task_time, max_task_time, task_times, worker_busy,
worker_utilization, task_records, extra`. Fields an engine does not measure are `None`
(e.g. graph runs have no task/worker data; Monte Carlo has all of it). Handle `None` in every chart.

`status` is `completed`, `partial`, `failed` or `cancelled`.

`adapter.compare(ids=None)` returns the pandas DataFrame with speedup / efficiency
(`performance.analysis.build_comparison`, needs a sequential baseline per engine/size).
`adapter.export_csv(path, ids)` and `adapter.export_pdf(path, ids)` call the manager's exporters.

## 7. History rows (`get_history`)

`{id, name, created_at, engine ("graph/degree" style), mode, n_workers, data_size, chunk_size, status, avg_time, error}`,
newest first. Refresh in `ResultsScreen.on_show()` and on `experiment_completed/failed/stopped`.

## 8. How each screen gets its data

* **Monitor:** subscribe to `experiment_started` (reset charts, read `supports_progress`),
  `experiment_progress`, `monitoring_update` (filter by `run_id`, choose by `source`), and the three terminal events.
  On `on_show()` use `controller.is_busy` / `controller.get_run_status(controller.current_run_id)` to resume if a
  run is already in progress when the screen is opened (events before the screen existed are not replayed).
* **Results:** `get_history()` for the table, `get_result(id)` for details/charts, `adapter.compare()` for
  speedup/efficiency, `adapter.export_*` for CSV/PDF. After a run, `controller.last_experiment_id` selects it.
  Import matplotlib / `performance.charts` lazily; importing numpy before `experiment_manager` is not allowed
  (see 9). By the time a screen is built `experiment_manager` is already imported.

## 9. Gotchas

* `import experiment_manager` must happen **before** numpy/pandas/matplotlib (BLAS thread limits). `gui/main.py`
  and `gui/tests/conftest.py` already do this.
* Matplotlib in Tk: use `matplotlib.backends.backend_tkagg.FigureCanvasTkAgg`; create figures with
  `matplotlib.figure.Figure` (not `pyplot`) to avoid a second GUI loop.
* Use `gui/styles.py` constants and the components in `gui/components/` so screens look consistent.
* Tests: GUI tests need a display (`xvfb-run -a python -m pytest gui/tests` on Linux); they skip otherwise.

## 10. Backend capabilities that do not exist (documented, not faked)

Also available at runtime: `controller.adapter.known_gaps()`.

1. `ExperimentConfig` has no dataset-path field. Monte Carlo always reads `data/market_*.csv`; graph always
   generates a synthetic graph. The GUI can **inspect** a local CSV but cannot pass it to a run.
2. **K-Means** is not wired: `kmeans_engine/` exists, but `experiment_manager/runners.py` still registers the
   "not connected" stub, so the GUI lists it as unavailable. When someone calls
   `register_engine("kmeans", runner)` it becomes available automatically; then confirm the K-Means
   `ParamSpec`s in the adapter (`n_clusters`, `max_iterations`, `tolerance` are provisional) match what the
   runner reads from `cfg.params`.
3. **fault_tolerance** is unavailable because the package sits in the folder `fault tolerance/fault_tolerance`
   (with a space) and is not importable from the project root. This is also why
   `experiment_manager/tests::test_fault_tolerance_engine_through_manager` already fails before the GUI.
4. Graph runs report no progress; the graph runner ignores `scheduling`; fault_tolerance ignores `chunk_size`.
5. Stop is cooperative. Monte Carlo / fault_tolerance honour it per task; the graph runner only between
   repetitions, so a single-repetition graph run cannot be stopped (the Stop request is refused with that
   explanation).
6. The manager stores an experiment only when it ends; there is no status API for a run in progress, so
   in-flight state comes from the controller / events.
7. Concurrent history reads while a run is being saved are retried once by the adapter.
