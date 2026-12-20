import numpy as np
import pandas as pd

from sentiment import aggregate, validate


def make(days=50, names=8, edge=True, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2026-01-05", periods=days + 6)
    tickers = [f"T{i}" for i in range(names)]
    sig = pd.DataFrame(rng.choice([-2, -1, 0, 1, 2], size=(len(idx), names)).astype(float), index=idx, columns=tickers)
    # next-day open-to-close return driven by today's signal (or pure noise)
    drift = sig.shift(1).fillna(0) * (0.004 if edge else 0.0)
    noise = rng.normal(0, 0.002, size=sig.shape)
    opens = pd.DataFrame(100.0, index=idx, columns=tickers)
    closes = opens * (1 + drift.values + noise)
    opens["^JKSE"] = 100.0
    closes["^JKSE"] = 100.0
    hist = pd.DataFrame(columns=aggregate.HISTORY_COLS)
    rows = [{"date": d.strftime("%Y-%m-%d"), "key": t, "kind": "ticker", "score": sig.loc[d, t], "n": 1, "rules": 1}
            for d in idx[:days] for t in tickers]
    hist = pd.DataFrame(rows)
    return hist, opens, closes


def test_detects_real_edge():
    res = validate.compute(*make(edge=True))
    s = res["horizons"]["1d"]["score"]
    assert s["mean_ic"] > 0.5 and s["ic_t_stat"] > 5
    assert s["positive_bucket"]["avg_excess"] > 0 > s["negative_bucket"]["avg_excess"]


def test_noise_has_no_edge_and_verdict_waits():
    res = validate.compute(*make(edge=False, seed=3))
    assert abs(res["horizons"]["1d"]["score"]["mean_ic"]) < 0.15
    short = validate.compute(*make(days=10, edge=True))
    assert "Too early" in short["verdict"]


def test_no_lookahead_entry_is_next_open():
    idx = pd.bdate_range("2026-01-05", periods=4)
    opens = pd.DataFrame({"A": [100, 110, 120, 130], "^JKSE": [1, 1, 1, 1]}, index=idx, dtype=float)
    closes = pd.DataFrame({"A": [105, 115, 125, 135], "^JKSE": [1, 1, 1, 1]}, index=idx, dtype=float)
    fwd = validate.forward_excess_returns(opens, closes, "^JKSE", 1)
    assert abs(fwd.loc[idx[0], "A"] - (115 / 110 - 1)) < 1e-12
