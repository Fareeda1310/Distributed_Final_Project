import threading

import pytest

from gui.services.event_bus import EventBus, Events


def test_subscribers_only_run_on_dispatch_in_calling_thread():
    bus, seen = EventBus(), []
    bus.subscribe(Events.EXPERIMENT_STARTED, lambda p: seen.append(threading.current_thread()))
    t = threading.Thread(target=lambda: bus.publish(Events.EXPERIMENT_STARTED, {"run_id": "x"}))
    t.start(); t.join()
    assert seen == []                                   # nothing delivered from the publishing thread
    assert bus.dispatch_pending() == 1
    assert seen == [threading.current_thread()]


def test_payload_gets_event_and_timestamp_and_wildcard_works():
    bus, got = EventBus(), []
    bus.subscribe(Events.ALL, got.append)
    bus.publish(Events.MONITORING_UPDATE, {"cpu_percent": 3})
    bus.dispatch_pending()
    assert got[0]["event"] == Events.MONITORING_UPDATE and "ts" in got[0] and got[0]["cpu_percent"] == 3


def test_unknown_event_rejected_and_bad_subscriber_isolated():
    bus, good = EventBus(), []
    with pytest.raises(ValueError):
        bus.publish("nope")
    with pytest.raises(ValueError):
        bus.subscribe("nope", print)
    bus.subscribe(Events.EXPERIMENT_FAILED, lambda p: 1 / 0)
    bus.subscribe(Events.EXPERIMENT_FAILED, good.append)
    bus.publish(Events.EXPERIMENT_FAILED, {})
    bus.dispatch_pending()
    assert len(good) == 1


def test_unsubscribe():
    bus, got = EventBus(), []
    off = bus.subscribe(Events.EXPERIMENT_STOPPED, got.append)
    off()
    bus.publish(Events.EXPERIMENT_STOPPED)
    bus.dispatch_pending()
    assert got == []
