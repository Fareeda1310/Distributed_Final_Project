"""P2 (x slower rounding) and P3 (one unit per range)."""
from gui.reports import report_data as D


def test_slower_factor_one_decimal_below_ten():
    assert D.f_slower(0.395) == "2.5"
    assert D.f_slower(0.5) == "2.0"
    assert D.f_slower(0.1) == "10"
    assert D.f_slower(0.101) == "9.9"
    assert D.f_slower(0.0101) == "99"


def test_slower_factor_rounding_edge_and_invalid():
    assert D.f_slower(1 / 9.96) == "10"          # would print 10.0 otherwise
    assert D.f_slower(0) == D.NA and D.f_slower(None) == D.NA


def test_range_uses_one_unit():
    assert D.f_seconds_range(0.00541, 0.020) == "5.41 \u2013 20.0 ms"
    assert D.f_seconds_range(0.0009, 0.0099) == "0.90 \u2013 9.90 ms"
    assert D.f_seconds_range(0.5, 0.999) == "500 \u2013 999 ms"


def test_range_boundary_to_seconds():
    assert D.f_seconds_range(0.005, 1.0) == "0.005 \u2013 1.000 s"
    assert D.f_seconds_range(0.2, 150.0) == "0.2 \u2013 150.0 s"


def test_range_missing_end_falls_back():
    assert D.f_seconds_range(None, 0.02) == f"{D.NA} \u2013 20.00 ms".replace("20.00 ms", D.f_seconds(0.02))
