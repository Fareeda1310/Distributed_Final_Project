"""GUI components. Importing this package installs the CTkScrollbar re-entrancy guard (see scrollbar_guard):
every screen and widget lives under here, so no widget can be built without the guard being active."""

from . import scrollbar_guard

scrollbar_guard.install()