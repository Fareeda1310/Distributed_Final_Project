"""What every screen receives: the shared services and a few UI helpers."""

from dataclasses import dataclass
from typing import Callable

from .services.controller import Controller
from .services.event_bus import EventBus


@dataclass
class AppContext:
    controller: Controller
    bus: EventBus
    notify: Callable          # notify(message, level="info")  level: info | success | warning | error
    navigate: Callable        # navigate(screen_key)
