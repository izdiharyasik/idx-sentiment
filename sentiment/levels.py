"""Price levels for the movers block. Fixed rules on price data, no language model.

  Buy trigger  just above the last session's high, so the move has to continue first
  Stop         1.5 average daily ranges (14-day ATR) below the trigger
  Target       twice the risk above the trigger

No levels when the stop would be more than MAX_RISK away, for stocks
that fell, or for an early sign that is down 2% or more.
The analysts' average target is separate: it's Yahoo's consensus, a 12-month view,
and it can lag behind news that is only a day old.
"""
from __future__ import annotations

import math
import sys

import pandas as pd

from swing.screen import round_down, round_up  # IDX tick sizes

ATR_DAYS, ATR_TIMES, TARGET_R = 14, 1.5, 2.0
MAX_RISK = 0.12
VALID_SESSIONS = 3    # the trigger must be hit within this many sessions
MAX_SESSIONS = 20     # then close at the market
COSTS = {"IDX": 0.004}  # buy + sell, share of price
DEFAULT_COST = 0.003
MIN_ANALYSTS = 3

SIGNS = {"": "$", "JK": "Rp ", "L": "p", "HK": "HK$", "T": "¥", "KS": "₩", "TW": "NT$", "SI": "S$",
         "SW": "CHF ", "CO": "DKK ", "AS": "€", "DE": "€", "PA": "€", "MC": "€", "MI": "€"}


def money(x: float, symbol: str, digits: int | None = None) -> str:
    suffix = symbol.rsplit(".", 1)[1] if "." in symbol else ""
    if digits is None:
        digits = 0 if x >= 1000 or suffix in ("JK", "KS", "T") else 2
    text = f"{x:,.{digits}f}"
    if suffix == "JK":
        text = text.replace(",", ".")
    return f"{text}p" if suffix == "L" else f"{SIGNS.get(suffix, '')}{text}"


def make(df: pd.DataFrame, market: str) -> dict | None:
    before = df["Close"].shift(1)
    true_range = pd.concat([df["High"] - df["Low"], (df["High"] - before).abs(), (df["Low"] - before).abs()], axis=1).max(axis=1)
    atr = float(true_range.iloc[-ATR_DAYS:].mean())
    high = float(df["High"].iloc[-1])
    entry = high * 1.001
    stop = entry - ATR_TIMES * atr
    if not atr > 0 or stop <= 0:
        return None
    if market == "IDX":
        entry = round_up(entry)
        stop = round_down(entry - ATR_TIMES * atr)
        target = round_up(entry + TARGET_R * (entry - stop))
    else:
        entry = math.ceil(entry * 100) / 100
        stop = math.floor(stop * 100) / 100
        target = round(entry + TARGET_R * (entry - stop), 2)
    if not 0 < (entry - stop) / entry <= MAX_RISK:
        return None
    return {"entry": entry, "stop": stop, "target": target}


def outcome(df: pd.DataFrame, row) -> tuple[str, float | None] | None:
    """('target' | 'stop' | 'time' | 'expired', result in R), or None while it's open.

    Daily bars don't show which came first inside a day, so a day that touches
    both the stop and the target counts as a stop.
    """
    at = df.index.get_indexer([pd.Timestamp(row["day"])])[0]
    if at < 0:
        return None
    scale = float(df["Close"].iloc[at]) / row["close"]   # a later split or dividend rescales old prices
    entry, stop, target = (row[k] * scale for k in ("entry", "stop", "target"))
    after = df.iloc[at + 1:]
    fill, held = None, 0
    for n, (_, b) in enumerate(after.iterrows(), 1):
        entered_now = False
        if fill is None:
            if b["High"] < entry:
                if n >= VALID_SESSIONS:
                    return "expired", None
                continue
            if b["Open"] >= target:
                return "expired", None   # opened beyond the target: there was no trade to take
            fill, entered_now = max(entry, b["Open"]), True
        held += 1
        exit_ = why = None
        if b["Low"] <= stop:
            exit_, why = (stop if entered_now else min(stop, b["Open"])), "stop"
        elif b["High"] >= target:
            exit_, why = (target if entered_now else max(target, b["Open"])), "target"
        elif held >= MAX_SESSIONS:
            exit_, why = b["Close"], "time"
        if why:
            cost = COSTS.get(row["market"], DEFAULT_COST) * fill
            return why, round(float((exit_ - fill - cost) / (entry - stop)), 2)
    return None


def analysts(symbol: str, close: float | None) -> dict | None:
    """Yahoo's consensus, when enough analysts cover the stock and the number is plausible."""
    if not close:
        return None
    import yfinance as yf
    try:
        info = yf.Ticker(symbol).info
    except Exception as exc:
        print(f"{symbol} analyst target failed: {exc}", file=sys.stderr)
        return None
    target, n = info.get("targetMeanPrice"), info.get("numberOfAnalystOpinions") or 0
    # Yahoo sometimes quotes the target in another currency or unit than the price
    if not target or n < MIN_ANALYSTS or not 0.4 <= target / close <= 3:
        return None
    return {"target": float(target), "n": int(n), "upside": round((target / close - 1) * 100)}
