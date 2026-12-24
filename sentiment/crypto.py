"""The Crypto block of the daily Telegram digest: price, trend, news and mood.

It keeps its own headlines and history, so crypto news never changes the IDX
scores or uses up their headline limit. If any part fails, that part is left out
and the IDX digest still goes out.

python -m sentiment.crypto   print the block without saving or sending anything
"""
from __future__ import annotations

import html
import json
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from . import aggregate, collect, config, score

SCORED = config.DATA / "crypto_scored.jsonl"
HISTORY = config.DOCS / "crypto_history.csv"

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


# ── news ─────────────────────────────────────────────────────────────────────
def collect_news(now: datetime, fetch=collect.fetch_feed) -> list[collect.Headline]:
    tagger = collect.TickerTagger(COINS)
    seen: dict[str, collect.Headline] = {}
    ok = 0
    for name, url in config.CRYPTO_FEEDS.items():
        try:
            items = collect.parse_feed(fetch(url), name, now, theme="Crypto")
            ok += 1
        except Exception as exc:  # one bad feed must not stop the rest
            print(f"Crypto feed {name} failed: {exc}", file=sys.stderr)
            continue
        print(f"Crypto feed {name}: {len(items)} headlines")
        for h in items:
            if h.id not in seen:
                h.tickers = tagger.tag(h.title)
                seen[h.id] = h
    if not ok:
        raise RuntimeError("every crypto feed failed")
    return sorted(seen.values(), key=lambda h: h.published, reverse=True)[: config.CRYPTO_MAX_HEADLINES]


def load_scored() -> dict[str, dict]:
    if not SCORED.exists():
        return {}
    rows = (json.loads(line) for line in SCORED.read_text(encoding="utf-8").splitlines() if line.strip())
    return {h["id"]: h for h in rows}


def news(now: datetime, date: str, scorer=None, fetch=collect.fetch_feed, save=True) -> dict | None:
    """Today's crypto news score and its shift, or None when nothing was relevant."""
    stored = load_scored()
    headlines = [h.to_dict() for h in collect_news(now, fetch)]
    scorer = scorer or score.make_scorer(COINS, system=SYSTEM)
    fallback = score.LexiconScorer(COINS) if scorer.name != "lexicon" else None
    fresh = score.score_all(headlines, stored, scorer, fallback)
    todays = []
    for h in headlines:
        prior = stored.get(h["id"])
        if prior:  # keep the first time we saw it, so a re-run doesn't age it
            h["published"] = min(h["published"], prior["published"])
        h["result"] = fresh.get(h["id"]) or (prior or {}).get("result")
        if h["result"]:
            stored[h["id"]] = h
            todays.append(h)

    snap = {k: v for k, v in aggregate.snapshot(todays, COINS, now).items() if v["kind"] != "sector"}
    history = pd.read_csv(HISTORY, dtype={"date": str}) if HISTORY.exists() else pd.DataFrame(columns=aggregate.HISTORY_COLS)
    history = aggregate.update_history(history, snap, date)
    if save:
        cutoff = now - timedelta(days=config.SCORED_CACHE_DAYS)
        keep = sorted((h for h in stored.values() if datetime.fromisoformat(h["published"]) >= cutoff),
                      key=lambda h: h["published"])
        SCORED.write_text("".join(json.dumps(h, ensure_ascii=False) + "\n" for h in keep), encoding="utf-8")
        history.to_csv(HISTORY, index=False)

    usage = getattr(scorer, "usage", None)
    if usage:
        print(f"Crypto scoring: {len(fresh)} new headlines, {usage}")
    market = next((s for s in aggregate.signals(history, date, COINS) if s["key"] == "market"), None)
    if market is None or "market" not in snap:
        return None
    return {
        "score": market["score"], "shift": market["shift"], "days_of_history": market["days_of_history"],
        "label": aggregate.label(market["score"]), "n": snap["market"]["n"],
        "coins": {k: snap[k]["score"] for k in COINS if k in snap},
        "headlines": snap["market"]["headlines"],
        "fallback": any(h["result"].get("scorer") == "lexicon" for h in todays),
    }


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
    def attempt(name, fn):
        try:
            return fn()
        except Exception as exc:
            print(f"Crypto {name} failed: {exc}", file=sys.stderr)
            return None

    px = attempt("prices", prices) or {}
    return {
        "prices": px, "trend": trend(px),
        "fear_greed": attempt("Fear & Greed", fear_greed),
        "news": attempt("news", lambda: news(now, date, save=save)),
    }


def telegram_lines(c: dict | None) -> list[str]:
    if not c or not (c["prices"] or c["fear_greed"] or c["news"]):
        return []
    lines = ["\n<b>Crypto</b>" + (f" · trend {c['trend']}" if c["trend"] else "")]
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
        dot = "🟢" if n["score"] >= 0.25 else ("🔴" if n["score"] <= -0.25 else "⚪")
        shift = f", shift {n['shift']:+.2f}" if n["days_of_history"] >= config.MIN_HISTORY_FOR_SHIFT else ""
        lines.append(f"{dot} News: {n['label']} ({n['score']:+.2f}{shift})")
        # a cause, not a price report, and one that agrees with the direction of any clear score
        top = next((h for h in n["headlines"] if h["score"] and h.get("event") != "price_move_only"
                    and (abs(n["score"]) < 0.25 or h["score"] * n["score"] > 0)), None)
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
