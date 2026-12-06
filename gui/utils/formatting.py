"""Display formatting shared by the Live Monitor and Results screens (pure functions, no Tk).

Every formatter accepts ``None`` / NaN / non-numbers and returns ``NA`` instead of raising or showing
"nan": a metric that was not measured must look "not available", never like a real zero.
"""

import math

NA = "n/a"


def is_number(value):
    """True for a finite int/float (bool and NaN/inf are not numbers here)."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def fmt_int(value):
    return f"{int(value):,}" if is_number(value) else NA


def fmt_seconds(value):
    """0.00026 -> '0.26 ms', 1.2345 -> '1.234 s', 125.4 -> '125.4 s'."""
    if not is_number(value):
        return NA
    if value < 0.01:
        return f"{value * 1000:.2f} ms"
    if value < 100:
        return f"{value:.3f} s"
    return f"{value:.1f} s"


def fmt_duration(seconds):
    """Elapsed clock: '00:07.3', '12:05.0', '1:02:03'."""
    if not is_number(seconds) or seconds < 0:
        return "--:--.-"
    if seconds >= 3600:
        h, rest = divmod(int(seconds), 3600)
        m, s = divmod(rest, 60)
        return f"{h}:{m:02d}:{s:02d}"
    m, s = divmod(seconds, 60)
    return f"{int(m):02d}:{s:04.1f}"


def fmt_mb(value):
    if not is_number(value):
        return NA
    return f"{value / 1024:.2f} GB" if value >= 1024 else f"{value:.1f} MB"


def fmt_percent(value, already_percent=True, digits=0):
    """``already_percent=True``: 42.0 -> '42%'.  ``False``: 0.42 -> '42%'."""
    if not is_number(value):
        return NA
    return f"{value if already_percent else value * 100:.{digits}f}%"


def fmt_ratio(value, suffix="x"):
    return f"{value:.2f}{suffix}" if is_number(value) else NA


def fmt_float(value, digits=3):
    return f"{value:.{digits}f}" if is_number(value) else NA


def fmt_text(value):
    return NA if value is None or value == "" else str(value)


def describe_fault_event(event):
    """One readable line for an entry of ``experiment["fault_events"]`` (engine-defined dict)."""
    if not isinstance(event, dict):
        return str(event)
    name = str(event.get("event", "event")).replace("_", " ")
    when = event.get("time")
    head = f"{name} @ {when:.2f}s" if is_number(when) else name
    details = []
    for key, value in event.items():
        if key in ("event", "time", "wall_clock"):
            continue
        if isinstance(value, (list, tuple, set)):
            value = f"{len(value)} item(s)"
        elif isinstance(value, float):
            value = f"{value:.3f}"
        details.append(f"{key.replace('_', ' ')}={value}")
    return head + (": " + ", ".join(details) if details else "")