"""Does the sentiment signal actually lead returns? Checked honestly:

- A run happens after the IDX close, so the earliest trade is the NEXT open.
  Forward return = close[d+k] / open[d+1] - 1, measured against the IHSG.
- Rank IC (Spearman) between the signal and forward excess return, per day,
  across tickers that had news that day. Then mean IC, its t-stat, hit rate.
- Bucket test: average excess return after strong positive vs strong negative.

Until about 40 days of history exist the numbers are noise, and the page says so.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import config

HORIZONS = [1, 5]
MIN_NAMES_PER_DAY = 5
MIN_DAYS_FOR_VERDICT = 40


def forward_excess_returns(opens: pd.DataFrame, closes: pd.DataFrame, index_col: str, k: int) -> pd.DataFrame:
    """Rows = signal date d, cols = tickers. Excess over the index column."""
    entry = opens.shift(-1)
    exit_ = closes.shift(-k)
    ret = exit_ / entry - 1
    return ret.drop(columns=[index_col]).sub(ret[index_col], axis=0)


def _signal_panel(history: pd.DataFrame, field: str) -> pd.DataFrame:
    h = history[(history["kind"] == "ticker") & (history["rules"] == config.RULES_VERSION)].copy()
    wide = h.pivot_table(index="date", columns="key", values="score", aggfunc="last")
    wide.index = pd.to_datetime(wide.index)
    present = wide.notna()
    filled = wide.fillna(0.0)
    if field == "shift":
        base = filled.shift(1).rolling(config.SHIFT_BASELINE_DAYS, min_periods=1).mean().fillna(0.0)
        sig = filled - base
    else:
        sig = filled
    return sig.where(present)  # only names with news that day


def compute(history: pd.DataFrame, opens: pd.DataFrame, closes: pd.DataFrame, index_col: str = "^JKSE") -> dict:
    out = {"horizons": {}, "days_of_history": 0, "verdict": ""}
    if history.empty or opens.empty:
        out["verdict"] = "No data yet."
        return out
    out["days_of_history"] = int(history["date"].nunique())
    for k in HORIZONS:
        fwd = forward_excess_returns(opens, closes, index_col, k)
        res_k = {}
        for field in ("score", "shift"):
            sig = _signal_panel(history, field)
            ics, longs, shorts = [], [], []
            for d in sig.index:
                if d not in fwd.index:
                    continue
                s = sig.loc[d].dropna()
                r = fwd.loc[d].reindex(s.index)
                ok = r.notna()
                s, r = s[ok], r[ok]
                longs += list(r[s >= 0.5])
                shorts += list(r[s <= -0.5])
                if len(s) >= MIN_NAMES_PER_DAY and s.nunique() > 1:
                    ic = s.rank().corr(r.rank())
                    if not math.isnan(ic):
                        ics.append(ic)
            n = len(ics)
            mean_ic = float(np.mean(ics)) if ics else None
            t = (mean_ic / (np.std(ics, ddof=1) / math.sqrt(n))) if n >= 3 and np.std(ics, ddof=1) > 0 else None
            res_k[field] = {
                "days": n,
                "mean_ic": None if mean_ic is None else round(mean_ic, 4),
                "ic_t_stat": None if t is None else round(float(t), 2),
                "ic_hit_rate": round(float(np.mean([i > 0 for i in ics])), 3) if ics else None,
                "positive_bucket": {"n": len(longs), "avg_excess": _avg(longs)},
                "negative_bucket": {"n": len(shorts), "avg_excess": _avg(shorts)},
            }
        out["horizons"][f"{k}d"] = res_k
    out["verdict"] = _verdict(out)
    return out


def _avg(xs):
    return round(float(np.mean(xs)), 5) if xs else None


def _verdict(res: dict) -> str:
    days = res["days_of_history"]
    if days < MIN_DAYS_FOR_VERDICT:
        return (f"{days} days of history. Too early to judge: wait for about "
                f"{MIN_DAYS_FOR_VERDICT} trading days before trusting any of this.")
    best = res["horizons"].get("5d", {}).get("shift", {})
    t, ic = best.get("ic_t_stat"), best.get("mean_ic")
    if t is None:
        return "Not enough overlapping days with 5+ names to judge."
    if t >= 2 and ic and ic > 0.02:
        return f"Shift signal leads 5-day returns (IC {ic:.3f}, t {t:.1f}). Worth using as a filter."
    if t <= -2:
        return f"Shift signal is contrarian (IC {ic:.3f}, t {t:.1f}): good news has been followed by underperformance."
    return f"No reliable edge yet (IC {ic:.3f}, t {t:.1f}). Use it for context, not for entries."


def fetch_prices(tickers: list[str], start: str, end: str):
    import yfinance as yf
    syms = [f"{t}.JK" for t in tickers] + ["^JKSE"]
    df = yf.download(syms, start=start, end=end, auto_adjust=True, progress=False, group_by="column")
    opens = df["Open"].rename(columns=lambda c: c.replace(".JK", ""))
    closes = df["Close"].rename(columns=lambda c: c.replace(".JK", ""))
    opens.index = pd.to_datetime(opens.index).tz_localize(None)
    closes.index = pd.to_datetime(closes.index).tz_localize(None)
    return opens, closes
