"""IDX swing screen: the Swing Radar VCP rules, ported to the Indonesia Stock Exchange.

Runs after the IDX close, right after the sentiment run. Picks go to Telegram,
because Stockbit has no API: you place the orders by hand.

Rules (same as swing-radar, from tradermonty/claude-trading-skills, MIT):
  1. Universe: universe.csv + swing/extra_universe.txt, price >= Rp 200 (below
     that, ARB risk is high) and 20-day average traded value >= Rp 5bn.
  2. All 7 Stage-2 trend checks, and beats the IHSG over 6 months.
  3. A valid VCP from the vendored detector: 2+ contractions, the first at least
     8% deep, each about 25% tighter. Close within -5% to +3% of the pivot, stop
     no wider than 8%.
  4. Levels, rounded to IDX tick sizes: trigger = pivot + 0.1% (rounded up),
     stop = final contraction low - 1% (rounded down), target = 2R.
  5. Size in lots (100 shares) so a stop-out costs about RISK_IDR.
  6. News check: the day's sentiment for the ticker. Clearly bad news marks
     the pick as VETO. Vetoed picks are still tracked, so the scorecard shows
     whether the veto actually saves money.
  7. Tracking: every pick is followed until target, stop, or it drops off.
     R multiples include Stockbit-style costs (0.15% buy, 0.25% sell).

Educational screen output, not trade calls or financial advice.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor"))
from vcp_pattern_calculator import calculate_vcp_pattern  # noqa: E402  (MIT, tradermonty)

DOCS = ROOT / "docs"
DATA = ROOT / "data"
STATE_FILE = DATA / "swing_state.json"
OUT_FILE = DOCS / "swing.json"
HISTORY_FILE = DOCS / "swing_history.csv"
SENTIMENT_FILE = DOCS / "latest.json"
UNIVERSE_CSV = ROOT / "universe.csv"
EXTRA_FILE = Path(__file__).resolve().parent / "extra_universe.txt"

BENCH = "^JKSE"
RULES_VERSION = 1

MIN_PRICE = 200                 # Rp
MIN_AVG_VALUE = 5e9             # Rp traded per day, 20-day average
VCP_LOOKBACK = 120
DIST_MIN, DIST_MAX = -0.05, 0.03
MAX_RISK = 0.08
PIVOT_BUFFER = 0.001
STOP_BUFFER = 0.01
TARGET_R = 2.0
BREAKOUT_VOL = 1.4
DROP_AFTER_SESSIONS = 10
MAX_ROWS = 12
LOT = 100
BUY_FEE, SELL_FEE = 0.0015, 0.0025

RISK_IDR = float(os.environ.get("RISK_IDR") or 100_000)          # loss if stopped out
MAX_POSITION_IDR = float(os.environ.get("MAX_POSITION_IDR") or 0) # 0 = no cap

# Sentiment veto thresholds (scores run -2..+2)
VETO_SCORE = -0.75
VETO_SHIFT = -1.0
VETO_EVENTS = {"rights_issue", "legal_or_governance"}

HISTORY_FIELDS = ["date", "ticker", "event", "price", "trigger", "stop", "target",
                  "r_multiple", "veto", "note"]


# ── IDX tick sizes (fraksi harga) ────────────────────────────────────────────
def tick_size(price: float) -> int:
    if price < 200:
        return 1
    if price < 500:
        return 2
    if price < 2000:
        return 5
    if price < 5000:
        return 10
    return 25


def round_up(price: float) -> float:
    t = tick_size(price)
    return float(math.ceil(round(price / t, 9)) * t)


def round_down(price: float) -> float:
    t = tick_size(price)
    return float(math.floor(round(price / t, 9)) * t)


def lots_for(entry: float, stop: float, risk_idr: float = None, max_pos: float = None) -> int:
    risk_idr = RISK_IDR if risk_idr is None else risk_idr
    max_pos = MAX_POSITION_IDR if max_pos is None else max_pos
    per_lot = (entry - stop) * LOT
    if per_lot <= 0:
        return 0
    lots = int(risk_idr // per_lot)
    if max_pos:
        lots = min(lots, int(max_pos // (entry * LOT)))
    return max(lots, 0)


def r_multiple(entry: float, exit_: float, stop: float) -> float:
    net = exit_ * (1 - SELL_FEE) - entry * (1 + BUY_FEE)
    return round(net / (entry - stop), 2)


# ── universe and prices ──────────────────────────────────────────────────────
def load_universe(state: dict) -> list[str]:
    names = []
    with open(UNIVERSE_CSV, newline="", encoding="utf-8") as f:
        names += [r["ticker"] for r in csv.DictReader(f)]
    if EXTRA_FILE.exists():
        for line in EXTRA_FILE.read_text().splitlines():
            names += [t.upper() for t in line.split("#", 1)[0].split()]
    names += list(state.get("setups", {}))
    return sorted(set(names))


def clean_bars(df: pd.DataFrame, is_index: bool) -> pd.DataFrame:
    """Drop empty rows, and for stocks the suspended or holiday rows (no volume).

    Yahoo reports the IHSG's own volume as 0 or empty until the next session, so
    for the index only the close counts. Otherwise today's bar is thrown away and
    the whole screen runs one session behind.
    """
    if is_index:
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return df[df["Volume"] > 0]


def download(tickers: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out = {}
    syms = [t if t.startswith("^") else f"{t}.JK" for t in tickers]
    for i in range(0, len(syms), 100):
        chunk = syms[i:i + 100]
        data = yf.download(chunk, period="14mo", interval="1d", group_by="ticker",
                           auto_adjust=False, threads=True, progress=False)
        for s in chunk:
            try:
                df = data[s] if isinstance(data.columns, pd.MultiIndex) else data
                df = clean_bars(df, is_index=s.startswith("^"))
                if len(df) >= 210:
                    out[s.replace(".JK", "")] = df
            except KeyError:
                pass
        time.sleep(1)
    return out


# ── rules ────────────────────────────────────────────────────────────────────
def vcp_for(df: pd.DataFrame, end: int) -> dict:
    sub = df.iloc[max(0, end - VCP_LOOKBACK):end]
    bars = [{"date": str(d.date()), "open": float(r.Open), "high": float(r.High), "low": float(r.Low),
             "close": float(r.Close), "volume": float(r.Volume)} for d, r in sub.iterrows()]
    return calculate_vcp_pattern(bars[::-1], lookback_days=VCP_LOOKBACK)


def analyse(t: str, df: pd.DataFrame, bench_ret_6m: float) -> dict | None:
    h, l, c, v = (df[k].to_numpy(dtype=float) for k in ("High", "Low", "Close", "Volume"))
    n = len(c)
    last = c[-1]
    avg_value = float((c[-20:] * v[-20:]).mean())
    liquid = last >= MIN_PRICE and avg_value >= MIN_AVG_VALUE
    if not liquid:
        return None

    def sma(arr, k, back=0):
        return arr[n - k - back:n - back].mean()

    s50, s150, s200 = sma(c, 50), sma(c, 150), sma(c, 200)
    s200_prev = sma(c, 200, 21)
    hi52, lo52 = h[-252:].max(), l[-252:].min()
    checks = [last > s150 and last > s200, s150 > s200, s200 > s200_prev,
              s50 > s150 and s50 > s200, last > s50, last >= 1.3 * lo52, last >= 0.75 * hi52]
    trend = sum(checks)
    rs = (last / c[-127] - 1) - bench_ret_6m
    vol50 = v[-51:-1].mean()

    prev = vcp_for(df, n - 1)
    breakout = bool(prev.get("valid_vcp") and prev.get("pivot_price")
                    and last > prev["pivot_price"] and v[-1] >= BREAKOUT_VOL * vol50)
    vcp = prev if breakout else vcp_for(df, n)
    contractions = vcp.get("contractions") or []
    if not vcp.get("pivot_price") or not contractions:
        return None
    valid = bool(vcp.get("valid_vcp"))
    pivot = float(vcp["pivot_price"])
    final_low = float(contractions[-1]["low_price"])

    trigger = round_up(pivot * (1 + PIVOT_BUFFER))   # always at least one tick above the pivot
    stop = round_down(final_low * (1 - STOP_BUFFER))
    entry = last if breakout else trigger
    risk = (entry - stop) / entry
    target = round_up(entry + TARGET_R * (entry - stop))
    dist = last / pivot - 1

    leader = trend == 7 and rs > 0
    qualifies = leader and valid and DIST_MIN <= dist <= DIST_MAX and 0 < risk <= MAX_RISK
    why = []
    if leader and valid and not qualifies:
        if dist < DIST_MIN:
            why.append(f"{-dist * 100:.0f}% below pivot")
        if dist > DIST_MAX:
            why.append(f"{dist * 100:.0f}% above pivot (extended)")
        if risk > MAX_RISK:
            why.append(f"stop {risk * 100:.0f}% away")
    return {
        "ticker": t, "close": last, "high": float(h[-1]), "low": float(l[-1]),
        "trend": trend, "rs_6m": round(rs * 100, 1), "pivot": pivot, "dist": round(dist * 100, 1),
        "contractions": len(contractions), "base_weeks": round((vcp.get("pattern_duration_days") or 0) / 5, 1),
        "t1": round(contractions[0]["depth_pct"], 1), "depth": round(contractions[-1]["depth_pct"], 1),
        "vol_dryup": round(v[-10:].mean() / vol50, 2), "avg_value_bn": round(avg_value / 1e9, 1),
        "breakout": breakout, "trigger": trigger, "stop": stop, "target": target,
        "risk": round(risk * 100, 1), "lots": lots_for(entry, stop),
        "leader": bool(leader), "valid_vcp": valid, "qualifies": bool(qualifies), "why": "; ".join(why),
    }


# ── news check ───────────────────────────────────────────────────────────────
def load_sentiment(day: str) -> tuple[dict, str]:
    """({ticker: sentiment row}, status). status: ok, stale or missing."""
    if not SENTIMENT_FILE.exists():
        return {}, "missing"
    d = json.loads(SENTIMENT_FILE.read_text(encoding="utf-8"))
    rows = {t["key"]: t for t in d.get("tickers", [])}
    return rows, ("ok" if d.get("date") == day else "stale")


def news_check(ticker: str, sentiment: dict, covered: set[str]) -> dict:
    s = sentiment.get(ticker)
    if s is None:
        return {"veto": False, "text": "no news" if ticker in covered else "not covered", "score": None}
    reasons = []
    if s["score"] <= VETO_SCORE:
        reasons.append(f"news {s['score']:+.2f}")
    if s["shift"] <= VETO_SHIFT:
        reasons.append(f"sentiment fell {s['shift']:+.2f}")
    bad = [h for h in s.get("headlines", []) if h.get("event") in VETO_EVENTS and h["score"] <= -1]
    if bad:
        reasons.append(bad[0]["event"].replace("_", " "))
    top = s["headlines"][0] if s.get("headlines") else None
    text = f"{s['label']} {s['score']:+.2f} (shift {s['shift']:+.2f})"
    return {"veto": bool(reasons), "reasons": reasons, "text": text, "score": s["score"],
            "shift": s["shift"], "headline": top["title"] if top else None,
            "so_what": top.get("so_what") if top else None}


# ── tracking ─────────────────────────────────────────────────────────────────
def update_tracking(state: dict, results: dict[str, dict], day: str, checks: dict[str, dict]) -> list[dict]:
    events = []
    setups = state.setdefault("setups", {})

    def log(t, event, price, s, note=""):
        r = ""
        if s.get("entry") and event in ("target", "stopped"):
            r = r_multiple(s["entry"], price, s["stop"])
        events.append({"date": day, "ticker": t, "event": event, "price": price,
                       "trigger": s["trigger"], "stop": s["stop"], "target": s["target"],
                       "r_multiple": r, "veto": s.get("veto", False), "note": note})

    for t in list(setups):
        s = setups[t]
        a = results.get(t)
        if a is None:
            continue
        if s["state"] == "watching":
            if a["high"] >= s["trigger"]:
                s.update(state="triggered", entry=s["trigger"], entry_date=day)
                log(t, "triggered", s["trigger"], s)
            elif a["qualifies"]:
                s.update(trigger=a["trigger"], stop=a["stop"], target=a["target"], misses=0)
            else:
                s["misses"] = s.get("misses", 0) + 1
                if s["misses"] >= DROP_AFTER_SESSIONS or a["low"] <= s["stop"]:
                    log(t, "dropped", a["close"], s, "no longer qualifies")
                    del setups[t]
                    continue
        if s["state"] == "triggered":
            if a["low"] <= s["stop"]:
                log(t, "stopped", s["stop"], s)
                del setups[t]
            elif a["high"] >= s["target"]:
                log(t, "target", s["target"], s)
                del setups[t]

    closed_today = {e["ticker"] for e in events}
    for t, a in results.items():
        if a["qualifies"] and t not in setups and t not in closed_today:
            chk = checks.get(t, {})
            s = {"state": "watching", "first_seen": day, "trigger": a["trigger"], "stop": a["stop"],
                 "target": a["target"], "misses": 0, "veto": bool(chk.get("veto"))}
            if a["breakout"]:
                s.update(state="triggered", entry=a["close"], entry_date=day)
                log(t, "breakout", a["close"], s, "; ".join(chk.get("reasons", [])))
            else:
                log(t, "added", a["close"], s, "; ".join(chk.get("reasons", [])))
            setups[t] = s
    return events


def build_rows(state: dict, results: dict[str, dict], checks: dict[str, dict]) -> list[dict]:
    rows = []
    for t, s in state.get("setups", {}).items():
        a = results.get(t)
        if not a:
            continue
        if s["state"] == "triggered":
            status = "In play" if a["close"] >= s["entry"] else "In play, below entry"
            if s.get("entry_date") == s["first_seen"] and a["breakout"]:
                status = "Broke out"
        else:
            status = "At pivot" if a["dist"] >= -1.5 else "Near pivot"
        entry = s.get("entry") or s["trigger"]
        rows.append({**a, "status": status, "trigger": s["trigger"], "stop": s["stop"], "target": s["target"],
                     "entry": s.get("entry"), "risk": round((entry - s["stop"]) / entry * 100, 1),
                     "lots": lots_for(entry, s["stop"]), "first_seen": s["first_seen"],
                     "state": s["state"], "veto": s.get("veto", False), "news": checks.get(t, {})})
    order = {"Broke out": 0, "At pivot": 1, "Near pivot": 2, "In play": 3, "In play, below entry": 4}
    rows.sort(key=lambda r: (r["veto"], order.get(r["status"], 9), r["risk"]))
    return rows[:MAX_ROWS]


def append_history(events: list[dict]) -> None:
    new = not HISTORY_FILE.exists()
    with HISTORY_FILE.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        if new:
            w.writeheader()
        w.writerows(events)


def scorecard(path: Path = HISTORY_FILE) -> dict:
    """Hit rate and average R, split into clean picks and vetoed picks."""
    if not path.exists():
        return {"closed": 0}
    df = pd.read_csv(path)
    closed = df[df["event"].isin(["target", "stopped"])].copy()
    if closed.empty:
        return {"closed": 0}
    closed["r"] = pd.to_numeric(closed["r_multiple"], errors="coerce")
    closed["veto"] = closed["veto"].astype(str).str.lower() == "true"

    def stats(x):
        if x.empty:
            return {"closed": 0}
        wins = int((x["event"] == "target").sum())
        return {"closed": int(len(x)), "wins": wins, "win_rate": round(wins / len(x) * 100),
                "avg_r": round(float(x["r"].mean()), 2), "total_r": round(float(x["r"].sum()), 2)}

    out = stats(closed)
    out["clean"] = stats(closed[~closed["veto"]])
    out["vetoed"] = stats(closed[closed["veto"]])
    return out


# ── Telegram ─────────────────────────────────────────────────────────────────
def fmt_rp(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


def telegram_text(day, rows, events, counts, score, sent_status, page_url=None) -> str:
    label = {"added": "🆕 new setup", "breakout": "🚀 broke out", "triggered": "✅ triggered",
             "stopped": "🛑 stopped", "target": "🎯 hit target", "dropped": "➖ dropped"}
    lines = [f"<b>IDX swing screen · {day}</b>",
             f"{counts['universe']} checked → {counts['leaders']} leaders → {counts['vcp']} VCPs → {counts['qualified']} setups"]
    if events:
        lines.append("\n<b>Today</b>")
        for e in events:
            r = f" ({e['r_multiple']:+}R)" if e["r_multiple"] != "" else ""
            v = " ⚠️veto" if e.get("veto") else ""
            lines.append(f"{label.get(e['event'], e['event'])} <b>{e['ticker']}</b> @ {fmt_rp(e['price'])}{r}{v}")
    watch = [r for r in rows if r["state"] == "watching" and not r["veto"]]
    if watch:
        lines.append("\n<b>Orders for tomorrow</b> (buy stop at trigger)")
        for r in watch:
            lines.append(
                f"<b>{r['ticker']}</b> · {r['status']}\n"
                f"   Trigger {fmt_rp(r['trigger'])} · Stop {fmt_rp(r['stop'])} · Target {fmt_rp(r['target'])}\n"
                f"   Risk {r['risk']:.1f}% · {r['lots']} lot{'s' if r['lots'] != 1 else ''} "
                f"(≈ Rp {fmt_rp(r['lots'] * LOT * r['trigger'])}) · news: {r['news'].get('text', 'n/a')}")
    vetoed = [r for r in rows if r["state"] == "watching" and r["veto"]]
    if vetoed:
        lines.append("\n<b>Skipped on news</b> (tracked anyway, to test the veto)")
        for r in vetoed:
            n = r["news"]
            why = ", ".join(n.get("reasons", []))
            lines.append(f"⚠️ <b>{r['ticker']}</b> · {why}")
            if n.get("headline"):
                lines.append(f"   └ {n['headline'][:100]}")
    live = [r for r in rows if r["state"] == "triggered"]
    if live:
        lines.append("\n<b>Open positions</b> (keep the stop in)")
        for r in live:
            pnl = (r["close"] / r["entry"] - 1) * 100 if r.get("entry") else 0
            lines.append(f"{r['ticker']} · entry {fmt_rp(r['entry'])} → {fmt_rp(r['close'])} ({pnl:+.1f}%) · "
                         f"stop {fmt_rp(r['stop'])} · target {fmt_rp(r['target'])}")
    if not (events or rows):
        lines.append("\nNo setups pass the rules today. Cash is a position. 🧘")
    if score.get("closed"):
        c, v = score["clean"], score["vetoed"]
        sc = f"\n<b>Scorecard</b>: {score['closed']} closed, {score['win_rate']}% hit target, avg {score['avg_r']:+}R"
        if v.get("closed"):
            sc += f"\n   clean {c.get('avg_r', 0):+}R avg ({c['closed']}) vs vetoed {v['avg_r']:+}R avg ({v['closed']})"
        lines.append(sc)
    if sent_status != "ok":
        lines.append(f"\n⚠️ News check {sent_status}: sentiment didn't run for {day}.")
    if page_url:
        lines.append(f'\n<a href="{page_url}">Full page</a>')
    lines.append("\n<i>Rules-based screen, not advice. Gaps can jump your stop.</i>")
    return "\n".join(lines)


def send_telegram(text: str) -> bool:
    import requests
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("Telegram secrets not set: skipping.")
        return False
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      json={"chat_id": chat, "text": text, "parse_mode": "HTML",
                            "disable_web_page_preview": True}, timeout=20)
    if not r.ok:
        print(f"Telegram failed: {r.status_code} {r.text[:200]}")
    return r.ok


def to_json(x):
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


# ── main ─────────────────────────────────────────────────────────────────────
def main(argv=None, prices: dict | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    DOCS.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    if state.get("rules_version") != RULES_VERSION:
        if HISTORY_FILE.exists():
            HISTORY_FILE.rename(DOCS / f"swing_history-rules-v{state.get('rules_version', 0)}.csv")
        state = {"rules_version": RULES_VERSION}

    universe = load_universe(state)
    prices = prices if prices is not None else download([BENCH] + universe)
    bench = prices.get(BENCH)
    if bench is None:
        print("Could not download the IHSG; aborting so the run shows as failed.")
        return 1
    day = str(bench.index[-1].date())
    # Late at night Yahoo can drop the newest index bar, so a second run may see an
    # older day than the first. It must not replace newer results.
    if state.get("last_day", "") >= day and "--force" not in argv:
        print(f"Already ran for {state['last_day']}, prices are for {day} (holiday or rerun). Nothing to do.")
        return 0
    bc = bench["Close"].to_numpy(dtype=float)
    bench_ret = bc[-1] / bc[-127] - 1

    results = {}
    for t, df in prices.items():
        if t == BENCH or str(df.index[-1].date()) != day:
            continue
        try:
            a = analyse(t, df, bench_ret)
            if a:
                results[t] = a
        except Exception as e:
            print(f"{t}: {e}")

    sentiment, sent_status = load_sentiment(day)
    with open(UNIVERSE_CSV, newline="", encoding="utf-8") as f:
        covered = {r["ticker"] for r in csv.DictReader(f)}
    checks = {t: news_check(t, sentiment, covered) for t, a in results.items()
              if a["qualifies"] or t in state.get("setups", {})}

    events = update_tracking(state, results, day, checks)
    rows = build_rows(state, results, checks)
    state["last_day"] = day
    append_history(events)
    score = scorecard()
    misses = sorted((a for t, a in results.items() if a["why"] and t not in {r["ticker"] for r in rows}),
                    key=lambda a: abs(a["dist"]))[:10]
    counts = {"universe": len([t for t in prices if t != BENCH]),
              "liquid": len(results),
              "leaders": sum(a["leader"] for a in results.values()),
              "vcp": sum(a["leader"] and a["valid_vcp"] for a in results.values()),
              "qualified": sum(a["qualifies"] for a in results.values())}

    STATE_FILE.write_text(json.dumps(state, indent=1, sort_keys=True, default=to_json))
    OUT_FILE.write_text(json.dumps({
        "date": day, "generated": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "counts": counts, "scorecard": score, "rows": rows, "near_misses": misses, "events": events,
        "sentiment_status": sent_status, "risk_idr": RISK_IDR,
    }, indent=1, default=to_json))
    print(f"{day}: {counts['qualified']} setups qualify, {len(rows)} listed, {len(events)} events")
    for e in events:
        print(f"  {e['event']:>9} {e['ticker']} @ {e['price']}{' (veto)' if e['veto'] else ''}")
    if "--no-send" not in argv:
        send_telegram(telegram_text(day, rows, events, counts, score, sent_status, os.environ.get("PAGE_URL")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
