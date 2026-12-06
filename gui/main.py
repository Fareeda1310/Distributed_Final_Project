"""Entry point:   python -m gui.main     (run from the project root)

The heavy imports are inside main() on purpose: on Windows every multiprocessing / Dask child process
re-imports the main module, and this keeps that cheap. Always keep the __main__ guard.
"""

import multiprocessing
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    import experiment_manager  # noqa: F401  - MUST be imported before numpy (limits BLAS threads)
    from gui.main_window import MainWindow

    app = MainWindow()
    app.mainloop()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
