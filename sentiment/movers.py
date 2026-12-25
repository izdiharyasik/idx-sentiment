"""Movers: stocks that already moved, with the reason, and early signs of a move.

Already moved: the last finished session was at least MOVE_SIGMAS times the
  stock's own normal day, after taking out the move of its market, or the stock
  moved on several times its normal volume.
Early signs (the price has not moved yet):
  - volume far above normal while the price is still quiet
  - news sentiment that changed sharply

Early signs are a guess. So each one is logged in docs/movers.csv, and checked
five sessions later: did the stock make a big move, and how often did ANY stock
in that market make one over the same days? Only a hit rate clearly above that
base rate means the signs are worth anything.

Levels: a buy trigger, a stop and a target for stocks that are going up. They come
from fixed rules on prices (see sentiment/levels.py), never from the language
model, and each one is followed until the target or the stop is hit first.

python -m sentiment.movers   print the block without saving or sending anything
"""
from __future__ import annotations

import csv
import html
import io
import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from . import aggregate, collect, config, levels, newsdesk

LOG = config.DOCS / "movers.csv"
STATE = config.DATA / "movers_state.json"
LOG_COLS = ["date", "symbol", "name", "market", "kind", "side", "day", "ret5", "big", "base_rate",
            "close", "entry", "stop", "target", "result", "r"]
NUMBERS = ["ret5", "big", "base_rate", "close", "entry", "stop", "target", "r"]

MOVE_SIGMAS, MOVE_MIN = 2.0, 0.04   # already moved: both must hold...
BUSY_MOVE_MIN = 0.03                # ...or a smaller move on VOLUME_TIMES its normal volume
QUIET_SIGMAS, QUIET_MAX = 1.0, 0.02  # "price still quiet" for the volume sign: both must hold
VOLUME_TIMES = 3.0                  # times its 20-day average, relative to its market
NORMAL_DAYS, VOLUME_DAYS = 60, 20
MAX_MOVED, MAX_VOLUME, MAX_NEWS = 4, 2, 3   # per group (global, IDX)
CHECK_AFTER, BIG_SIGMAS = 5, 2.0    # the result of an early sign
MIN_CHECKED = 30                    # before a hit rate is shown
MIN_FOR_MEDIAN = 20                 # stocks needed to estimate a market's own move

# Hour (UTC) after which a day's bar is final. Earlier, that day is still trading.
FINAL_HOUR = {"US": 21, "Europe": 17, "Asia": 10, "IDX": 9}


# ── universe and prices ──────────────────────────────────────────────────────
def load_universe() -> pd.DataFrame:
    """symbol → name, market. The S&P 500, large global names and the IDX swing list."""
    rows = {}
    r = requests.get(config.SP500_CSV, timeout=config.HTTP_TIMEOUT)
    r.raise_for_status()
    for x in csv.DictReader(io.StringIO(r.text)):
        name = x["Security"].split(" (")[0]
        rows[x["Symbol"].replace(".", "-")] = (name, "US")
    with open(config.MOVERS_EXTRA_CSV, newline="", encoding="utf-8") as f:
        for x in csv.DictReader(f):
            rows.setdefault(x["symbol"], (x["name"], x["market"]))
    for s, stock in collect.load_universe(config.WORLD_UNIVERSE_CSV).items():
        market = "US" if "." not in s else ("Europe" if stock.sector == "Europe" else "Asia")
        rows.setdefault(s, (stock.name, market))
    named = collect.load_universe()
    codes = set(named)
    for line in config.IDX_EXTRA_FILE.read_text(encoding="utf-8").splitlines():
        codes |= {t.upper() for t in line.split("#", 1)[0].split()}
    for c in sorted(codes):
        rows[f"{c}.JK"] = (c, "IDX")
    return pd.DataFrame.from_dict(rows, orient="index", columns=["name", "market"])


def download(universe: pd.DataFrame) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out = {}
    for _, group in universe.groupby("market"):
        symbols = list(group.index)
        for i in range(0, len(symbols), 200):
            chunk = symbols[i:i + 200]
            data = yf.download(chunk, period="7mo", interval="1d", group_by="ticker",
                               auto_adjust=True, threads=True, progress=False)
            for s in chunk:
                if s in data.columns.get_level_values(0):
                    df = data[s][["Open", "High", "Low", "Close", "Volume"]].dropna()
                    if len(df) > NORMAL_DAYS + 1:
                        out[s] = df
    return out


def finished(df: pd.DataFrame, market: str, now: datetime) -> pd.DataFrame:
    """Drop a last bar that is still trading: its move and volume aren't final."""
    end = datetime.combine(df.index[-1].date(), datetime.min.time(), timezone.utc) + timedelta(hours=FINAL_HOUR[market])
    return df if now >= end else df.iloc[:-1]


def measure(universe: pd.DataFrame, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per stock for its market's last session: return, size of the move, volume."""
    rows = []
    for s, df in bars.items():
        c, v = df["Close"], df["Volume"]
        r = c.pct_change()
        normal, usual = r.iloc[-NORMAL_DAYS - 1:-1].std(), v.iloc[-VOLUME_DAYS - 1:-1].mean()
        if not normal > 0 or not usual > 0:
            continue
        rows.append({"symbol": s, "name": universe.at[s, "name"], "market": universe.at[s, "market"],
                     "day": str(df.index[-1].date()), "ret": float(r.iloc[-1]), "normal": float(normal),
                     "volume": float(v.iloc[-1] / usual),
                     "close": float(c.iloc[-1])})
    m = pd.DataFrame(rows, columns=["symbol", "name", "market", "day", "ret", "normal", "volume", "close"])
    if m.empty:
        return m.set_index("symbol")
    m = m[m["day"] == m.groupby("market")["day"].transform("max")]   # leave out suspended or stale names
    big_enough = m.groupby("market")["ret"].transform("size") >= MIN_FOR_MEDIAN
    market_move = m.groupby("market")["ret"].transform("median").where(big_enough, 0.0)
    market_volume = m.groupby("market")["volume"].transform("median").where(big_enough, 1.0).clip(lower=0.2)
    m["sigmas"] = (m["ret"] - market_move) / m["normal"]
    m["volume"] = m["volume"] / market_volume
    return m.set_index("symbol")


# ── picking ──────────────────────────────────────────────────────────────────
def pick(m: pd.DataFrame, news_signs: list[dict], fresh: set[str]) -> dict:
    """fresh: markets with a session that an earlier digest hasn't covered."""
    out = {"moved": [], "early": [], "more_moved": 0}
    now_open = m[m["market"].isin(fresh)]
    size = now_open["ret"].abs()
    unusual = (now_open["sigmas"].abs() >= MOVE_SIGMAS) & (size >= MOVE_MIN)
    moved_all = now_open[unusual | ((size >= BUSY_MOVE_MIN) & (now_open["volume"] >= VOLUME_TIMES))]
    quiet = now_open[(now_open["sigmas"].abs() < QUIET_SIGMAS) & (now_open["ret"].abs() < QUIET_MAX)
                     & (now_open["volume"] >= VOLUME_TIMES)]
    for is_idx in (False, True):
        moved = moved_all[(moved_all["market"] == "IDX") == is_idx]
        moved = moved.reindex(moved["sigmas"].abs().sort_values(ascending=False).index)
        out["moved"] += _rows(moved.head(MAX_MOVED), "moved")
        out["more_moved"] += max(0, len(moved) - MAX_MOVED)

        news = [n for n in news_signs if n["symbol"].endswith(".JK") == is_idx and n["symbol"] not in moved_all.index]
        for n in news[:MAX_NEWS]:
            row = _rows(m.loc[[n["symbol"]]], "news")[0] if n["symbol"] in m.index else {
                "symbol": n["symbol"], "name": n["name"], "market": "IDX" if is_idx else "Global",
                "day": None, "ret": None, "close": None, "kind": "news"}
            out["early"].append(dict(row, side=1 if n["shift"] > 0 else -1, shift=n["shift"], reason=n["reason"]))
        seen = {n["symbol"] for n in news[:MAX_NEWS]}
        vol = quiet[(quiet["market"] == "IDX") == is_idx].sort_values("volume", ascending=False)
        out["early"] += _rows(vol[~vol.index.isin(seen)].head(MAX_VOLUME), "volume")
    return out


def _rows(df: pd.DataFrame, kind: str) -> list[dict]:
    return [{"symbol": s, "name": r["name"], "market": r["market"], "day": r["day"], "ret": round(r["ret"] * 100, 1),
             "sigmas": round(r["sigmas"], 1), "volume": round(r["volume"], 1), "close": r["close"], "kind": kind, "reason": ""}
            for s, r in df.iterrows()]


def news_signs(idx_signals: list[dict], world_news: dict | None) -> list[dict]:
    """Stocks whose news sentiment changed sharply, in one shape for both desks."""
    out = []
    for sigs, suffix in ((idx_signals, ".JK"), ((world_news or {}).get("tickers", []), "")):
        for s in aggregate.movers(sigs):
            top = newsdesk.top_story(dict(s, headlines=s.get("headlines", [])))
            out.append({"symbol": s["key"] + suffix, "name": s["key"] if suffix else s["name"], "shift": s["shift"],
                        "reason": (top.get("so_what") or top["title"]) if top else ""})
    return out


# ── reasons ──────────────────────────────────────────────────────────────────
REASON_SYSTEM = """You explain why a stock moved, or why its volume was unusual, on a given date.
Use ONLY the headlines supplied for that stock. They come from a news search, so some may be about \
something else or from the wrong day.
- If a headline gives a likely cause, set found=true and write the cause in at most 18 plain English words.
- A headline that only says the price rose or fell is not a cause.
- If no headline gives a cause, set found=false and reason to an empty string. Never guess.
Return one item for every input id."""

REASON_SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "found": {"type": "boolean"}, "reason": {"type": "string"}},
        "required": ["id", "found", "reason"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False,
}


def headlines_for(row: dict, now: datetime, fetch=collect.fetch_feed) -> list[str]:
    if row["market"] == "IDX":
        url = config.google_news(f"saham {row['name']}", days=4)
    else:
        url = config.google_news(f'"{row["name"].split(" (")[0]}" stock', lang="us", days=4)
    items = collect.parse_feed(fetch(url), row["symbol"], now, max_age_hours=96)
    return [f"{h.published[:10]} {h.title}" for h in items[:8]]


def add_reasons(rows: list[dict], now: datetime, client=None, fetch=collect.fetch_feed) -> None:
    """Fill in 'reason' where the news explains the move. Leaves it empty when it doesn't."""
    if not rows or not (client or os.environ.get("ANTHROPIC_API_KEY")):
        return
    blocks = []
    for r in rows:
        found = newsdesk.attempt(f"{r['symbol']} news", lambda: headlines_for(r, now, fetch))
        if found:
            what = f"moved {r['ret']:+.1f}%" if r["kind"] == "moved" else f"traded {r['volume']:.1f}x its normal volume"
            blocks.append(f"id {r['symbol']}: {r['name']} ({r['market']}) {what} on {r['day']}\n"
                          + "\n".join(f"- {t}" for t in found))
    if not blocks:
        return
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    resp = client.messages.create(
        model=config.MODEL, max_tokens=8000, system=REASON_SYSTEM,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": REASON_SCHEMA}},
        messages=[{"role": "user", "content": "\n\n".join(blocks)}],
    )
    if resp.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"Claude stopped: {resp.stop_reason}")
    items = json.loads(next(b.text for b in resp.content if b.type == "text"))["items"]
    reasons = {i["id"]: i["reason"].strip() for i in items if i["found"]}
    for r in rows:
        r["reason"] = reasons.get(r["symbol"], "")


# ── did the early signs work? ────────────────────────────────────────────────
def five_day(df: pd.DataFrame, day: str) -> tuple[float, bool] | None:
    """(return over the next 5 sessions, was it big for this stock), once it's known."""
    idx = df.index.get_indexer([pd.Timestamp(day)])[0]
    if idx < NORMAL_DAYS // 2 or idx + CHECK_AFTER >= len(df):
        return None
    c = df["Close"]
    normal = c.pct_change().iloc[max(1, idx - NORMAL_DAYS):idx].std()
    ret = float(c.iloc[idx + CHECK_AFTER] / c.iloc[idx] - 1)
    return ret, bool(abs(ret) >= BIG_SIGMAS * normal * np.sqrt(CHECK_AFTER))


def check_results(log: pd.DataFrame, bars: dict[str, pd.DataFrame], universe: pd.DataFrame) -> pd.DataFrame:
    base: dict[tuple, float | None] = {}
    early = log["kind"] != "moved"
    for i, r in log[early & log["big"].isna() & log["day"].notna()].iterrows():
        res = five_day(bars[r["symbol"]], r["day"]) if r["symbol"] in bars else None
        if res is None:
            continue
        key = (r["market"], r["day"])
        if key not in base:
            same = [five_day(df, r["day"]) for s, df in bars.items() if universe.at[s, "market"] == r["market"]]
            same = [x[1] for x in same if x]
            base[key] = round(float(np.mean(same)), 4) if same else None
        log.loc[i, ["ret5", "big", "base_rate"]] = [round(res[0], 4), float(res[1]), base[key]]
    for i, r in log[log["entry"].notna() & log["result"].isna()].iterrows():
        res = levels.outcome(bars[r["symbol"]], r) if r["symbol"] in bars else None
        if res:
            log.loc[i, "result"], log.loc[i, "r"] = res
    return log


def scorecard(log: pd.DataFrame) -> dict:
    out = {"logged": int(len(log))}
    closed = log[log["result"].isin(["target", "stop", "time"])]
    out["levels"] = {"closed": int(len(closed)), "expired": int((log["result"] == "expired").sum())}
    if len(closed):
        out["levels"].update(target_first=round(float((closed["result"] == "target").mean()), 3),
                             avg_r=round(float(closed["r"].mean()), 2))
    done = log[log["big"].notna()]
    out["checked"] = int(len(done))
    for kind in ("news", "volume"):
        d = done[done["kind"] == kind]
        if len(d):
            out[kind] = {"n": int(len(d)), "hit": round(float(d["big"].mean()), 3),
                         "base": round(float(d["base_rate"].mean()), 3)}
    return out


def load_log() -> pd.DataFrame:
    if LOG.exists():
        log = pd.read_csv(LOG, dtype={"date": str, "day": str, "symbol": str})
    else:
        log = pd.DataFrame(columns=LOG_COLS)
    return typed(log)


def typed(log: pd.DataFrame) -> pd.DataFrame:
    return log.astype({**{c: float for c in NUMBERS}, "result": object})


# ── the daily run ────────────────────────────────────────────────────────────
def build(now: datetime, date: str, idx_signals: list[dict], world_news: dict | None, save=True) -> dict | None:
    return newsdesk.attempt("Movers", lambda: _build(now, date, idx_signals, world_news, save))


def _build(now, date, idx_signals, world_news, save, universe=None, bars=None, analysts=levels.analysts) -> dict:
    universe = load_universe() if universe is None else universe
    bars = download(universe) if bars is None else bars
    bars = {s: finished(df, universe.at[s, "market"], now) for s, df in bars.items()}
    m = measure(universe, bars)
    print(f"Movers: {len(m)} of {len(universe)} stocks have prices")
    if m.empty:
        raise RuntimeError("no prices")

    # On a market holiday the last session is one that an earlier digest already covered.
    days = m.groupby("market")["day"].max().to_dict()
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    earlier = state.get("before", {}) if state.get("date") == date else state.get("days", {})
    fresh = {k for k, d in days.items() if d > earlier.get(k, "")}

    out = pick(m, news_signs(idx_signals, world_news), fresh)
    explain = out["moved"] + [r for r in out["early"] if r["kind"] == "volume"]
    newsdesk.attempt("Mover reasons", lambda: add_reasons(explain, now))
    shown = out["moved"] + out["early"]
    for r in shown:
        # An early sign may be flat or slightly down: the entry trigger still needs a new high.
        up = r["ret"] is not None and (r["ret"] > 0 if r["kind"] == "moved"
                                       else r.get("side", 1) > 0 and r["ret"] > -QUIET_MAX * 100)
        r["levels"] = levels.make(bars[r["symbol"]], r["market"]) if up else None
        r["analysts"] = analysts(r["symbol"], r["close"])

    log = load_log()
    log = log[log["date"] != date]   # a re-run replaces today's entries
    new = [{"date": date, "side": r.get("side"), **{k: r[k] for k in ("symbol", "name", "market", "kind", "day", "close")},
            **(r["levels"] or {})} for r in shown]
    if new:
        new = pd.DataFrame(new).reindex(columns=LOG_COLS)
        log = new if log.empty else pd.concat([log, new], ignore_index=True)
        log = typed(log)
    log = check_results(log.reset_index(drop=True), bars, universe)
    if save:
        log.to_csv(LOG, index=False)
        STATE.write_text(json.dumps({"date": date, "days": {**earlier, **days}, "before": earlier}, indent=1))
    return {**out, "stocks_checked": int(len(m)), "days": days, "scorecard": scorecard(log)}


# ── Telegram ─────────────────────────────────────────────────────────────────
def _arrow(x) -> str:
    return "🟢" if x > 0 else ("🔴" if x < 0 else "⚪")


def telegram_lines(w: dict | None) -> list[str]:
    if not w:
        return []
    lines = [f"\n<b>🚀 Already moved</b> (of {w['stocks_checked']} stocks, last session)"]
    for r in w["moved"]:
        lines.append(f"{_arrow(r['ret'])} <b>{html.escape(r['name'])}</b> ({r['market']}) "
                     f"{levels.money(r['close'], r['symbol'])}, {r['ret']:+.1f}% · "
                     f"{abs(r['sigmas']):.1f}x its normal day · volume {r['volume']:.1f}x")
        lines.append(f"   └ {html.escape(r['reason']) if r['reason'] else 'No clear news found'}")
        lines += _level_lines(r)
    if not w["moved"]:
        lines.append("Nothing unusual.")
    elif w["more_moved"]:
        lines.append(f"…and {w['more_moved']} more.")

    lines.append("\n<b>👀 Early signs</b> (price hasn't moved much yet)")
    for r in w["early"]:
        price = f", price {r['ret']:+.1f}%" if r["ret"] is not None else ""
        if r["kind"] == "news":
            turned = "better" if r["side"] > 0 else "worse"
            lines.append(f"{_arrow(r['side'])} <b>{html.escape(r['name'])}</b> ({r['market']}): "
                         f"news turned {turned} ({r['shift']:+.2f}){price}")
        else:
            lines.append(f"🔊 <b>{html.escape(r['name'])}</b> ({r['market']}): {r['volume']:.1f}x normal volume{price}")
        if r["reason"] or r["kind"] == "volume":
            lines.append(f"   └ {html.escape(r['reason']) if r['reason'] else 'No clear news found'}")
        lines += _level_lines(r)
    if not w["early"]:
        lines.append("None today.")
    sc = w["scorecard"]
    if sc["checked"] < MIN_CHECKED:
        lines.append(f"<i>Unproven: {sc['checked']} of {MIN_CHECKED} signs checked so far.</i>")
    else:
        parts = [f"{k} {sc[k]['hit']:.0%} vs {sc[k]['base']:.0%} for any stock ({sc[k]['n']})"
                 for k in ("news", "volume") if k in sc]
        lines.append("<i>Became a big move within 5 days: " + " · ".join(parts) + "</i>")
    lv = sc["levels"]
    if lv["closed"] < MIN_CHECKED:
        lines.append(f"<i>Levels are untested rules, not advice: {lv['closed']} of {MIN_CHECKED} finished so far.</i>")
    else:
        lines.append(f"<i>Levels so far: {lv['target_first']:.0%} hit target, average {lv['avg_r']:+.2f}R "
                     f"after costs ({lv['closed']} finished). Not advice.</i>")
    return lines


def _level_lines(r: dict) -> list[str]:
    def money(x):
        return levels.money(x, r["symbol"])

    out, lv, a = [], r.get("levels"), r.get("analysts")
    if lv:
        out.append(f"   🎯 Entry above {money(lv['entry'])} · stop {money(lv['stop'])} · target {money(lv['target'])} "
                   f"(risk {(1 - lv['stop'] / lv['entry']) * 100:.1f}%)")
    if a:
        out.append(f"   🏦 Analysts' average target {money(a['target'])} ({a['upside']:+.0f}%, {a['n']} analysts)")
    return out


if __name__ == "__main__":
    _now = datetime.now(timezone.utc)
    print("\n".join(telegram_lines(build(_now, aggregate.trading_date(_now), [], None, save=False))))
