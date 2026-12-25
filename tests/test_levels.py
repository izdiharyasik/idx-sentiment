import numpy as np
import pandas as pd
import pytest

from sentiment import levels

DAYS = pd.bdate_range("2026-12-01", periods=30)
ROW = {"day": "2026-12-01", "market": "US", "close": 100.0, "entry": 102.0, "stop": 97.0, "target": 112.0}


def bars(*ohlc):
    """The signal day, then the given (open, high, low, close) days."""
    rows = [(100, 101, 99, 100), *ohlc]
    return pd.DataFrame([(*r, 1000) for r in rows], columns=["Open", "High", "Low", "Close", "Volume"], index=DAYS[:len(rows)])


def test_levels_are_two_to_one_and_on_idx_ticks():
    c = np.full(30, 1000.0)
    df = pd.DataFrame({"Open": c, "High": c + 10, "Low": c - 10, "Close": c, "Volume": 1}, index=DAYS)
    lv = levels.make(df, "IDX")
    assert lv == {"entry": 1015.0, "stop": 985.0, "target": 1075.0}   # tick size Rp 5
    us = levels.make(df / 10, "US")
    assert us["target"] - us["entry"] == pytest.approx(2 * (us["entry"] - us["stop"]), abs=0.01)


def test_no_levels_when_the_stop_is_too_far():
    c = np.full(30, 100.0)
    df = pd.DataFrame({"Open": c, "High": c + 10, "Low": c - 10, "Close": c, "Volume": 1}, index=DAYS)
    assert levels.make(df, "US") is None


@pytest.mark.parametrize("days,result,r", [
    ([(101, 103, 100, 102), (103, 113, 102, 112)], "target", (112 - 102 - 0.306) / 5),
    ([(101, 103, 100, 102), (101, 102, 96, 97)], "stop", (97 - 102 - 0.306) / 5),
    ([(101, 103, 100, 102), (95, 96, 94, 95)], "stop", (95 - 102 - 0.306) / 5),        # gap through the stop
    ([(101, 103, 100, 102), (103, 113, 96, 100)], "stop", (97 - 102 - 0.306) / 5),     # both on one day
    ([(100, 101, 99, 100)] * 3, "expired", None),
    ([(115, 118, 111, 116)], "expired", None),                                         # opened beyond the target
])
def test_outcomes(days, result, r):
    got = levels.outcome(bars(*days), ROW)
    assert got[0] == result
    assert got[1] is None if r is None else got[1] == pytest.approx(r, abs=0.006)


def test_open_trades_and_waiting_triggers_have_no_result():
    assert levels.outcome(bars((101, 103, 100, 102)), ROW) is None
    assert levels.outcome(bars((100, 101, 99, 100)), ROW) is None


def test_a_later_split_does_not_break_tracking():
    df = bars((101, 103, 100, 102), (103, 113, 102, 112))
    df[["Open", "High", "Low", "Close"]] /= 10
    assert levels.outcome(df, ROW)[0] == "target"


def test_money():
    assert levels.money(1234.5, "NVDA") == "$1,234" and levels.money(98.5, "NVDA") == "$98.50"
    assert levels.money(5950, "BBCA.JK") == "Rp 5.950"
    assert levels.money(512.4, "BARC.L") == "512.40p" and levels.money(71000, "005930.KS") == "₩71,000"
