"""The Crypto block of the daily Telegram digest: price, trend, news and mood.

If any part fails, that part is left out and the rest of the digest still goes out.

python -m sentiment.crypto   print the block without saving or sending anything
"""
from __future__ import annotations

import html
import sys
from datetime import datetime, timezone

import pandas as pd
import requests

from . import aggregate, collect, config, newsdesk

# The coins use the same shape as the stocks, so tagging, scoring and
# aggregation are shared with the IDX engine.
COINS = {
    code: collect.Stock(code, "Crypto", name, aliases)
    for code, (name, aliases) in config.CRYPTO_COINS.items()
}

SYSTEM = """You are a crypto market analyst. You read news headlines in English and \
Bahasa Indonesia and judge how each one is likely to move crypto prices over the next few days.

Scoring scale:
 +2 clearly price-positive and material (large ETF inflows, major favourable regulation)
 +1 mildly positive
  0 neutral, already known, or unclear
 -1 mildly negative
 -2 clearly price-negative and material (major exchange hack or failure, a ban, large forced selling)

Rules:
- market is the effect on the crypto market as a whole.
- Only list a ticker when the headline is about that coin or clearly moves it. The keyword hints can be wrong.
- Headlines that only report a price move (rose, fell, broke below or above a level), \
and price predictions, are event price_move_only with market 0 and ticker scores 0, \
even when the move is large. Do not chase price.
- Macro news (Fed rates, the dollar, liquidity) counts when it clearly affects crypto.
- relevant=false for promotions, presales, small tokens with no wider effect, and \
anything not about crypto or its macro drivers. Then use empty lists and 0.
- sectors: always an empty list.
- so_what: at most 18 words, in English, saying why it matters for the price.
- Return one item for every input id, in the same order."""


DESK = newsdesk.Desk(
    name="Crypto",
    universe=COINS,
    feeds=config.CRYPTO_FEEDS,
    system=SYSTEM,
    scored=config.DATA / "crypto_scored.jsonl",
    history=config.DOCS / "crypto_history.csv",
    max_headlines=config.CRYPTO_MAX_HEADLINES,
)


# ── prices and mood ──────────────────────────────────────────────────────────
def price_stats(hourly: pd.Series, daily: pd.Series) -> dict | None:
    """Latest price, 24-hour and 7-day change, and distance from the long average."""
    hourly, daily = hourly.dropna(), daily.dropna()
    if hourly.empty:
        return None
    price, last = float(hourly.iloc[-1]), hourly.index[-1]

    def change(days):
        before = hourly[hourly.index <= last - pd.Timedelta(days=days)]
        return round((price / float(before.iloc[-1]) - 1) * 100, 1) if len(before) else None

    n = config.CRYPTO_TREND_DAYS
    average = float(daily.iloc[-n:].mean()) if len(daily) >= n else None
    return {
        "price": price, "chg_24h": change(1), "chg_7d": change(7),
        "vs_average": round((price / average - 1) * 100, 1) if average else None,
    }


def prices() -> dict[str, dict]:
    import yfinance as yf
    out = {}
    for code in COINS:
        try:
            t = yf.Ticker(f"{code}-USD")
            stats = price_stats(t.history(period="10d", interval="1h")["Close"],
                                t.history(period="14mo", interval="1d")["Close"])
        except Exception as exc:
            print(f"{code} price failed: {exc}", file=sys.stderr)
            continue
        if stats:
            out[code] = stats
    return out


def trend(px: dict[str, dict]) -> str | None:
    """Risk-on when every coin is above its long average, risk-off when none is."""
    above = [p["vs_average"] > 0 for p in px.values() if p["vs_average"] is not None]
    if len(above) < len(COINS):
        return None
    return "risk-on" if all(above) else ("mixed" if any(above) else "risk-off")


def fear_greed() -> dict:
    r = requests.get(config.FEAR_GREED_URL, timeout=config.HTTP_TIMEOUT)
    r.raise_for_status()
    d = r.json()["data"][0]
    return {"value": int(d["value"]), "label": d["value_classification"]}


# ── output ───────────────────────────────────────────────────────────────────
def build(now: datetime, date: str, save=True) -> dict:
    """Every part is optional: one that fails is None or empty."""
    px = newsdesk.attempt("Crypto prices", prices) or {}
    return {
        "prices": px, "trend": trend(px),
        "fear_greed": newsdesk.attempt("Fear & Greed", fear_greed),
        "news": newsdesk.attempt("Crypto news", lambda: newsdesk.run(DESK, now, date, save=save)),
    }


def telegram_lines(c: dict | None) -> list[str]:
    if not c or not (c["prices"] or c["fear_greed"] or c["news"]):
        return []
    lines = ["\n<b>🪙 Crypto</b>" + (f" · trend {c['trend']}" if c["trend"] else "")]
    for code, p in c["prices"].items():
        bits = [f"{code} ${p['price']:,.0f}"]
        if p["chg_24h"] is not None:
            bits.append(f"24h {p['chg_24h']:+.1f}%")
        if p["chg_7d"] is not None:
            bits.append(f"7d {p['chg_7d']:+.1f}%")
        dot = "⚪"
        if p["vs_average"] is not None:
            dot = "🟢" if p["vs_average"] > 0 else "🔴"
            bits.append(f"{p['vs_average']:+.0f}% vs {config.CRYPTO_TREND_DAYS}d avg")
        lines.append(f"{dot} " + " · ".join(bits))
    n = c["news"]
    if n:
        m = n["market"]
        lines.append(f"{newsdesk.dot(m['score'])} News: {m['label']} ({m['score']:+.2f}{newsdesk.shift_text(m)})")
        top = newsdesk.top_story(m)
        if top:
            why = f" · {html.escape(top['so_what'])}" if top.get("so_what") else ""
            lines.append(f"   └ {html.escape(top['title'][:110])}{why}")
        if n["fallback"]:
            lines.append("   ⚠️ Some crypto news was scored with the word list, not Claude.")
    if c["fear_greed"]:
        f = c["fear_greed"]
        lines.append(f"Mood: {f['value']}/100, {html.escape(f['label'])} "
                     f'(<a href="{config.FEAR_GREED_SOURCE}">alternative.me</a>)')
    return lines


if __name__ == "__main__":
    _now = datetime.now(timezone.utc)
    print("\n".join(telegram_lines(build(_now, aggregate.trading_date(_now), save=False))))
