"""Screen registry. Navigation order and the classes behind each sidebar entry live HERE.

Phase 2 only replaces the bodies of MonitorScreen / ResultsScreen; this registry does not change.
"""

from .configure_screen import ConfigureScreen
from .monitor_screen import MonitorScreen
from .results_screen import ResultsScreen

SCREENS = (ConfigureScreen, MonitorScreen, ResultsScreen)      # (class with .key and .title)
