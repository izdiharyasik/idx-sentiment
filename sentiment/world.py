"""The World block of the digest: global news score, regions and prices.

It also scores big global stocks; sentiment/movers.py uses the ones whose news changed.

python -m sentiment.world   print the block without saving or sending anything
"""
from __future__ import annotations

import html
from datetime import datetime, timezone

import pandas as pd

from . import aggregate, collect, config, newsdesk

SYSTEM = """You are a global macro and equity strategist. You read news headlines and judge \
how each one is likely to move share prices around the world over the next few trading days.

In this task a "sector" is a REGION: US, Europe (including the UK), China & HK, Japan, Korea & Taiwan.

Scoring scale, used for market, tickers and sectors:
 +2 clearly price-positive and material (surprise rate cut, big earnings beat, major trade deal)
 +1 mildly positive
  0 neutral, already known, or unclear
 -1 mildly negative
 -2 clearly price-negative and material (hot inflation surprise, war escalation that hits \
energy or trade, default, fraud, large guidance cut)

Rules:
- market is the effect on global equities as a whole (think of an all-world index fund). \
Most single-company news is 0 for market. Only the very largest companies move it.
- sectors: score each region whose stock market the headline moves. Leave out the others.
- Only list a ticker when the headline is about that company or clearly moves it. \
The keyword hints can be wrong (Apple, Shell, Meta and Visa are also ordinary words).
- Judge the effect on the share price, not the tone of the words. Bad economic data can be \
positive if it makes rate cuts likely, and strong data can be negative.
- Headlines that only report that an index or stock rose or fell, price predictions, and \
"stocks to buy" lists are event price_move_only with every score 0. Do not chase price.
- relevant=false for anything with no plausible link to listed shares, and for news that only \
matters to a small local company or to local shoppers (gold prices in one city, for example). Then use empty lists and 0.
- so_what: at most 18 words, in English, saying why it matters for the price.
- Return one item for every input id, in the same order."""

DESK = newsdesk.Desk(
    name="World",
    universe=collect.load_universe(config.WORLD_UNIVERSE_CSV),
    feeds=config.WORLD_FEEDS,
    system=SYSTEM,
    scored=config.DATA / "world_scored.jsonl",
    history=config.DOCS / "world_history.csv",
    max_headlines=config.WORLD_MAX_HEADLINES,
    per_feed=config.WORLD_PER_FEED,
)


# ── prices ───────────────────────────────────────────────────────────────────
def last_change(closes: pd.Series) -> dict | None:
    """The latest close and its change on the session before."""
    c = closes.dropna()
    if len(c) < 2:
        return None
    last, before = float(c.iloc[-1]), float(c.iloc[-2])
    return {"last": last, "change": last - before, "pct": round((last / before - 1) * 100, 1),
            "day": str(c.index[-1].date())}


def prices() -> dict[str, dict]:
    import yfinance as yf
    out = {}
    for name, symbol in {**config.WORLD_INDICES, **config.WORLD_GAUGES}.items():
        row = newsdesk.attempt(f"{name} price", lambda: last_change(yf.Ticker(symbol).history(period="1mo")["Close"]))
        if row:
            out[name] = row
    return out


# ── output ───────────────────────────────────────────────────────────────────
def build(now: datetime, date: str, save=True) -> dict:
    """Both parts are optional: one that fails is left out."""
    return {
        "prices": newsdesk.attempt("World prices", prices) or {},
        "news": newsdesk.attempt("World news", lambda: newsdesk.run(DESK, now, date, save=save)),
    }


def telegram_lines(w: dict | None) -> list[str]:
    if not w or not (w["prices"] or w["news"]):
        return []
    lines = ["\n<b>🌍 World</b>"]
    n, px = w["news"], w["prices"]
    if n:
        m = n["market"]
        lines.append(f"{newsdesk.dot(m['score'])} News: {m['label']} ({m['score']:+.2f}{newsdesk.shift_text(m)})")
        top = newsdesk.top_story(m)
        if top:
            why = f" · {html.escape(top['so_what'])}" if top.get("so_what") else ""
            lines.append(f"   └ {html.escape(top['title'][:110])}{why}")
        regions = {s["name"]: s for s in n["sectors"]}
        named = [f"{newsdesk.dot(regions[r]['score'])} {html.escape(r)} {regions[r]['score']:+.2f}"
                 for r in config.WORLD_REGIONS if r in regions]
        if named:
            lines.append(" · ".join(named))
    indices = [f"{html.escape(k)} {px[k]['pct']:+.1f}%" for k in config.WORLD_INDICES if k in px]
    if indices:
        lines.append("📈 " + " · ".join(indices))
    gauges = []
    for k in config.WORLD_GAUGES:
        if k not in px:
            continue
        p = px[k]
        if k == "US 10y":      # a yield: show the move in basis points
            gauges.append(f"{k} {p['last']:.2f}% ({p['change'] * 100:+.0f}bp)")
        elif k == "VIX":       # a level: a percentage change would mislead
            gauges.append(f"{k} {p['last']:.0f} ({p['change']:+.1f})")
        else:
            gauges.append(f"{html.escape(k)} {p['pct']:+.1f}%")
    if gauges:
        lines.append("🧭 " + " · ".join(gauges))
    if n:
        if n["fallback"]:
            lines.append("⚠️ Some world news was scored with the word list, not Claude.")
    return lines


if __name__ == "__main__":
    _now = datetime.now(timezone.utc)
    print("\n".join(telegram_lines(build(_now, aggregate.trading_date(_now), save=False))))
