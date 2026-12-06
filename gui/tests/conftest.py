"""Import the Experiment Manager before numpy/pandas (it limits BLAS threads), as the project requires."""

import gc
import os
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import experiment_manager  # noqa: E402,F401

from gui.adapters.experiment_manager_adapter import ExperimentManagerAdapter  # noqa: E402
from gui.services.controller import Controller  # noqa: E402


@pytest.fixture
def adapter(tmp_path):
    return ExperimentManagerAdapter(results_dir=tmp_path / "results")


@pytest.fixture
def controller(adapter):
    c = Controller(adapter)
    yield c
    c.shutdown(10)


def wait_idle(controller, timeout=90):
    end = time.time() + timeout
    while controller.is_busy and time.time() < end:
        time.sleep(0.05)
    assert not controller.is_busy, "experiment did not finish in time"
    time.sleep(0.2)
    controller.bus.dispatch_pending()


GRAPH_FORM = dict(engine="graph", algorithm="degree", mode="sequential", data_size="2000", repetitions="1",
                  seed="42", scheduling="dynamic", params={})
MC_FORM = dict(engine="monte_carlo", mode="sequential", data_size="20000", chunk_size="5000", repetitions="1",
               seed="1", scheduling="dynamic", params={})


@pytest.fixture(autouse=True)
def _finalise_tk_garbage_on_the_main_thread():
    """Collect garbage on the MAIN thread before and after every test.

    A destroyed window leaves Tk objects (fonts, variables) as cyclic garbage. If the collector later runs inside
    a worker thread (any first import or allocation-heavy step of an experiment or a PDF export), their
    ``__del__`` calls Tk from that thread while the test is pumping with ``update()``, not ``mainloop()``: Tkinter
    waits ~1 s per object and then raises "main thread is not in main loop". That showed up as a ~30 s stall and
    as a controller that never became idle in the NEXT test. Finalising here, on the thread that owns Tk, removes
    the cause instead of working around it. Automatic collection is switched off while the test runs (a worker
    thread can no longer be the one that triggers it) and restored afterwards; the real application is not
    affected, because it runs ``mainloop()`` and Tk marshals such calls to the UI thread.
    """
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()
        gc.collect()
